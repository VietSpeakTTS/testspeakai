#!/usr/bin/env python3
"""Thong ke chat luong dataset TTS tren Hugging Face (mac dinh: VieNeu-TTS-140h).

Tra loi 5 cau hoi:
  1. Phan bo gio theo nguoi noi (co ai >= 5h?)
  2. Chat luong audio (SNR uoc luong, clipping, silence, sample rate)
  3. Do tin cay transcript (toc do noi bat thuong -> nghi lech transcript) + xuat mau de nghe
  4. Phan bo thanh dieu tieng Viet trong text + van de chuan hoa (so, viet tat, tu ngoai)
  5. Metadata (gender/dialect) neu dataset co

Chay:
  pip install -r tools/requirements.txt
  huggingface-cli login          # dataset gated: phai chap nhan dieu khoan tren web truoc
  python tools/dataset_stats.py --max-samples 2000      # chay thu nhanh
  python tools/dataset_stats.py                         # chay toan bo
"""
import argparse
import csv
import io
import json
import os
import random
import re
import unicodedata
from collections import Counter, defaultdict

import numpy as np
import soundfile as sf
from datasets import Audio, load_dataset, load_from_disk
from tqdm import tqdm

TEXT_KEYS = ["text", "transcript", "transcription", "sentence", "normalized_text", "content", "raw_text"]
SPK_KEYS = ["speaker", "speaker_id", "spk", "spk_id", "speaker_name", "voice"]
ID_KEYS = ["id", "file", "file_name", "filename", "utt_id", "audio_id", "path"]
GENDER_KEYS = ["gender", "sex"]
DIALECT_KEYS = ["dialect", "region", "accent", "province"]

# Dau thanh sau NFD (circumflex/breve/horn KHONG phai thanh dieu)
TONE_MARKS = {"̀": "huyen", "́": "sac", "̉": "hoi", "̃": "nga", "̣": "nang"}
FOREIGN_LETTERS = set("fjwz")


def pick(cols, keys):
    low = {c.lower(): c for c in cols}
    for k in keys:
        if k in low:
            return low[k]
    return None


def detect_audio_col(example):
    for k, v in example.items():
        if isinstance(v, dict) and ({"bytes", "path"} & v.keys() or "array" in v):
            return k
        if hasattr(v, "get_all_samples"):  # datasets>=4 AudioDecoder
            return k
    return None


def decode_audio(v):
    """Tra ve (mono float32, sr). Ho tro dict bytes/path, dict array, AudioDecoder."""
    if hasattr(v, "get_all_samples"):
        s = v.get_all_samples()
        x = s.data.numpy()
        x = x.mean(axis=0) if x.ndim == 2 else x
        return x.astype(np.float32), int(s.sample_rate), (s.data.shape[0] if s.data.ndim == 2 else 1)
    if "array" in v:
        x = np.asarray(v["array"], dtype=np.float32)
        ch = 1 if x.ndim == 1 else x.shape[-1]
        return (x if x.ndim == 1 else x.mean(axis=-1)), int(v["sampling_rate"]), ch
    if v.get("bytes"):
        x, sr = sf.read(io.BytesIO(v["bytes"]), dtype="float32", always_2d=True)
    else:
        x, sr = sf.read(v["path"], dtype="float32", always_2d=True)
    return x.mean(axis=1), int(sr), x.shape[1]


def audio_metrics(x, sr):
    dur = len(x) / sr
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    clip = float(np.mean(np.abs(x) >= 0.999)) if len(x) else 0.0
    rms = float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0
    eps = 1e-10
    # SNR uoc luong: nang luong frame 25ms/hop 10ms, P90 (tieng) vs P10 (nen)
    fl, hop = int(0.025 * sr), int(0.010 * sr)
    snr, lead, trail = float("nan"), 0.0, 0.0
    if len(x) > fl:
        n = 1 + (len(x) - fl) // hop
        idx = np.arange(fl)[None, :] + hop * np.arange(n)[:, None]
        e = np.mean(x[idx] ** 2, axis=1) + eps
        noise, sig = np.percentile(e, 10), np.percentile(e, 90)
        snr = float(10 * np.log10(max(sig - noise, eps) / noise))
        thr = max(noise * 10, np.max(e) * 1e-3)  # nguong silence
        active = np.where(e > thr)[0]
        if len(active):
            lead = active[0] * hop / sr
            trail = max(0.0, dur - (active[-1] * hop + fl) / sr)
    return dict(duration=dur, sr=sr, peak=peak, clip_ratio=clip,
                rms_dbfs=20 * np.log10(rms + eps), snr_db=snr,
                lead_sil=lead, trail_sil=trail, dc=float(np.mean(x)) if len(x) else 0.0)


def text_metrics(t):
    t = t or ""
    nfc = unicodedata.normalize("NFC", t)
    toks = re.findall(r"\w+", nfc, flags=re.UNICODE)
    syl = [w for w in toks if any(ch.isalpha() for ch in w)]
    tones = Counter()
    foreign = 0
    for w in syl:
        d = unicodedata.normalize("NFD", w.lower())
        tone = next((TONE_MARKS[c] for c in d if c in TONE_MARKS), "ngang")
        tones[tone] += 1
        base = "".join(c for c in d if not unicodedata.combining(c))
        if FOREIGN_LETTERS & set(base):
            foreign += 1
    return dict(
        n_syl=len(syl),
        not_nfc=int(t != nfc),
        has_digit=int(bool(re.search(r"\d", t))),
        n_abbrev=sum(1 for w in toks if len(w) >= 2 and w.isupper()),
        n_foreign=foreign,
        has_symbol=int(bool(re.search(r"[%$&@#/+=€₫]", t))),
    ), tones


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="pnnbao-ump/VieNeu-TTS-140h")
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="train")
    ap.add_argument("--max-samples", type=int, default=0, help="0 = toan bo")
    ap.add_argument("--review", type=int, default=200, help="so mau xuat ra de nghe kiem tra")
    ap.add_argument("--out", default="dataset_report")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    random.seed(a.seed)
    os.makedirs(os.path.join(a.out, "review"), exist_ok=True)
    if os.path.isfile(os.path.join(a.dataset, "state.json")):  # thu muc save_to_disk
        ds = load_from_disk(a.dataset)
    else:
        ds = load_dataset(a.dataset, a.config, split=a.split, streaming=True)
    if ds.features:  # doc bytes tho, tu decode bang soundfile (tranh phu thuoc torchcodec)
        for k, f in ds.features.items():
            if isinstance(f, Audio):
                ds = ds.cast_column(k, Audio(decode=False))

    it = iter(ds)
    first = next(it)
    cols = list(first.keys())
    c_audio = detect_audio_col(first)
    c_text, c_spk = pick(cols, TEXT_KEYS), pick(cols, SPK_KEYS)
    c_id, c_gender, c_dialect = pick(cols, ID_KEYS), pick(cols, GENDER_KEYS), pick(cols, DIALECT_KEYS)
    print(f"Cot: {cols}\naudio={c_audio} text={c_text} speaker={c_spk} id={c_id} "
          f"gender={c_gender} dialect={c_dialect}")
    if not c_audio:
        raise SystemExit("Khong tim thay cot audio.")

    def speaker_of(ex):
        if c_spk:
            return str(ex[c_spk])
        if c_id:  # vd "jellyfish1010_0041" -> "jellyfish1010"
            m = re.match(r"^(.*?)[_-]\d+$", os.path.splitext(os.path.basename(str(ex[c_id])))[0])
            if m:
                return m.group(1)
        return "UNKNOWN"

    rows, tones_all = [], Counter()
    spk_tones = defaultdict(Counter)
    reservoir, seen = [], 0
    fcsv = open(os.path.join(a.out, "samples.csv"), "w", newline="", encoding="utf-8")
    w = None

    def examples():
        yield first
        yield from it

    for i, ex in enumerate(tqdm(examples(), total=a.max_samples or None, unit="utt")):
        if a.max_samples and i >= a.max_samples:
            break
        try:
            x, sr, ch = decode_audio(ex[c_audio])
        except Exception as e:  # noqa: BLE001
            print(f"[loi decode #{i}] {e}")
            continue
        am = audio_metrics(x, sr)
        text = str(ex[c_text]) if c_text else ""
        tm, tones = text_metrics(text)
        spk = speaker_of(ex)
        tones_all.update(tones)
        rate = tm["n_syl"] / am["duration"] if am["duration"] > 0 else 0.0
        flags = []
        if am["duration"] < 1.0: flags.append("too_short")
        if am["duration"] > 30.0: flags.append("too_long")
        if am["clip_ratio"] > 0.001: flags.append("clipping")
        if not np.isnan(am["snr_db"]) and am["snr_db"] < 20: flags.append("low_snr")
        if tm["n_syl"] and not (2.0 <= rate <= 8.0): flags.append("rate_outlier")  # nghi lech transcript
        if not tm["n_syl"]: flags.append("empty_text")
        row = dict(idx=i, speaker=spk, id=str(ex[c_id]) if c_id else "", channels=ch,
                   gender=str(ex[c_gender]) if c_gender else "",
                   dialect=str(ex[c_dialect]) if c_dialect else "",
                   **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in am.items()},
                   **tm, syl_per_sec=round(rate, 3), flags="|".join(flags), text=text)
        if w is None:
            w = csv.DictWriter(fcsv, fieldnames=list(row.keys()))
            w.writeheader()
        w.writerow(row)
        rows.append({k: v for k, v in row.items() if k != "text"})
        # reservoir sampling de xuat mau nghe
        seen += 1
        item = (i, spk, text, (np.clip(x, -1, 1) * 32767).astype(np.int16), sr)
        if len(reservoir) < a.review:
            reservoir.append(item)
        else:
            j = random.randrange(seen)
            if j < a.review:
                reservoir[j] = item
    fcsv.close()
    if not rows:
        raise SystemExit("Khong co mau nao.")

    # ---- Tong hop theo speaker ----
    spk = defaultdict(lambda: dict(n=0, sec=0.0, snr=[], rate=[], gender=Counter(), dialect=Counter(), flagged=0))
    for r in rows:
        s = spk[r["speaker"]]
        s["n"] += 1; s["sec"] += r["duration"]
        if not np.isnan(r["snr_db"]): s["snr"].append(r["snr_db"])
        if r["syl_per_sec"]: s["rate"].append(r["syl_per_sec"])
        if r["gender"]: s["gender"][r["gender"]] += 1
        if r["dialect"]: s["dialect"][r["dialect"]] += 1
        if r["flags"]: s["flagged"] += 1
    spk_rows = sorted(({
        "speaker": k, "utts": v["n"], "hours": round(v["sec"] / 3600, 3),
        "snr_median": round(float(np.median(v["snr"])), 1) if v["snr"] else "",
        "rate_median": round(float(np.median(v["rate"])), 2) if v["rate"] else "",
        "gender": v["gender"].most_common(1)[0][0] if v["gender"] else "",
        "dialect": v["dialect"].most_common(1)[0][0] if v["dialect"] else "",
        "flagged_pct": round(100 * v["flagged"] / v["n"], 1)} for k, v in spk.items()),
        key=lambda r: -r["hours"])
    with open(os.path.join(a.out, "speakers.csv"), "w", newline="", encoding="utf-8") as f:
        sw = csv.DictWriter(f, fieldnames=list(spk_rows[0].keys())); sw.writeheader(); sw.writerows(spk_rows)

    # ---- Xuat mau nghe ----
    with open(os.path.join(a.out, "review", "review.csv"), "w", newline="", encoding="utf-8") as f:
        rw = csv.writer(f)
        rw.writerow(["file", "speaker", "text", "transcript_ok(Y/N)", "dialect(B/T/N)", "noise/music(Y/N)", "note"])
        for i, s, t, pcm, sr in sorted(reservoir):
            fn = f"{i:07d}.wav"
            sf.write(os.path.join(a.out, "review", fn), pcm, sr, subtype="PCM_16")
            rw.writerow([fn, s, t, "", "", "", ""])

    # ---- Summary ----
    dur = np.array([r["duration"] for r in rows])
    snr = np.array([r["snr_db"] for r in rows if not np.isnan(r["snr_db"])])
    hrs = np.array([r["hours"] for r in spk_rows])
    flags = Counter(f for r in rows for f in r["flags"].split("|") if f)
    buckets = {"<0.5h": (0, .5), "0.5-1h": (.5, 1), "1-2h": (1, 2), "2-5h": (2, 5), "5-10h": (5, 10), ">=10h": (10, 1e9)}
    gender_hours = defaultdict(float)
    for r in rows:
        gender_hours[r["gender"] or "n/a"] += r["duration"] / 3600
    pct = lambda a_, q: round(float(np.percentile(a_, q)), 2) if len(a_) else None  # noqa: E731
    summary = {
        "dataset": a.dataset, "split": a.split, "samples": len(rows),
        "total_hours": round(dur.sum() / 3600, 2), "speakers": len(spk_rows),
        "speakers_ge_5h": int((hrs >= 5).sum()), "speakers_ge_1h": int((hrs >= 1).sum()),
        "hours_per_speaker": {"median": pct(hrs, 50), "p90": pct(hrs, 90), "max": round(float(hrs.max()), 2)},
        "speaker_hour_buckets": {k: int(((hrs >= lo) & (hrs < hi)).sum()) for k, (lo, hi) in buckets.items()},
        "duration_sec": {"p5": pct(dur, 5), "median": pct(dur, 50), "p95": pct(dur, 95)},
        "snr_db": {"p10": pct(snr, 10), "median": pct(snr, 50), "p90": pct(snr, 90)},
        "sample_rates": dict(Counter(r["sr"] for r in rows)),
        "channels": dict(Counter(r["channels"] for r in rows)),
        "flags": dict(flags), "flags_pct": {k: round(100 * v / len(rows), 2) for k, v in flags.items()},
        "text_issues_pct": {k: round(100 * sum(1 for r in rows if r[k]) / len(rows), 2)
                            for k in ["not_nfc", "has_digit", "n_abbrev", "n_foreign", "has_symbol"]},
        "tone_distribution_pct": {k: round(100 * v / max(1, sum(tones_all.values())), 2)
                                  for k, v in tones_all.most_common()},
        "hours_by_gender": {k: round(v, 2) for k, v in gender_hours.items()},
        "dialect_metadata": bool(c_dialect),
    }
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # ---- Report.md ----
    L = [f"# Bao cao dataset: {a.dataset}", "",
         f"- Mau: **{summary['samples']}**, tong **{summary['total_hours']} h**, nguoi noi: **{summary['speakers']}**",
         f"- Nguoi noi >= 5h: **{summary['speakers_ge_5h']}** | >= 1h: **{summary['speakers_ge_1h']}**",
         f"- Gio/nguoi noi: {summary['hours_per_speaker']}",
         f"- Phan bo: {summary['speaker_hour_buckets']}",
         f"- Do dai cau (s): {summary['duration_sec']}",
         f"- SNR uoc luong (dB): {summary['snr_db']}",
         f"- Sample rate: {summary['sample_rates']} | Kenh: {summary['channels']}",
         f"- Gio theo gioi tinh: {summary['hours_by_gender']}",
         f"- Co metadata phuong ngu: {summary['dialect_metadata']} (neu False -> nghe thu cong trong review/)",
         "", "## Canh bao (% mau)", "", json.dumps(summary["flags_pct"], ensure_ascii=False),
         "", "## Van de text (% mau)", "", json.dumps(summary["text_issues_pct"], ensure_ascii=False),
         "", "## Phan bo thanh dieu (% am tiet)", "", json.dumps(summary["tone_distribution_pct"], ensure_ascii=False),
         "", "## Top 20 nguoi noi theo gio", "", "| speaker | gio | utts | SNR | rate | gender | flagged% |",
         "|---|---|---|---|---|---|---|"]
    L += [f"| {r['speaker']} | {r['hours']} | {r['utts']} | {r['snr_median']} | {r['rate_median']} | "
          f"{r['gender']} | {r['flagged_pct']} |" for r in spk_rows[:20]]
    L += ["", "## Ghi chu", "",
          "- SNR la uoc luong tu phan vi nang luong frame, chi dung de so sanh tuong doi.",
          "- rate_outlier (ngoai 2-8 am tiet/giay) la dau hieu transcript co the lech audio.",
          f"- Nghe {len(reservoir)} mau trong review/ va dien review.csv de danh gia transcript + phuong ngu."]
    with open(os.path.join(a.out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nXong. Ket qua trong: {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
