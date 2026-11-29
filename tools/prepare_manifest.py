#!/usr/bin/env python3
"""Tao manifest + chia tap train/val/test cho dataset TTS (VieNeu-TTS-140h ban local).

Dau ra (--out):
  wavs/<speaker>/<id>.wav      audio 24 kHz mono PCM16
  all.jsonl                    1 dong / mau: id, path, text, phonemes, tones, speaker, sid, gender, duration
  train.jsonl / val.jsonl / test.jsonl
  train.txt / val.txt / test.txt   dang VITS: path|sid|phonemes
  speakers.json                speaker -> sid, gender, so gio, split
  prep_report.json             so mau bi loai va ly do

Chia tap:
  test  = N nguoi noi KHONG xuat hien khi train (do kha nang clone giong chua gap), can bang gioi tinh
  val   = K cau / nguoi noi con lai (do chat luong tren giong da gap)
  train = phan con lai

Chay:
  python tools/prepare_manifest.py --src D:/datasets/VieNeu-TTS-140h --out D:/datasets/vieneu140h_prepared
"""
import argparse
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

# 1=ngang 2=huyen 3=sac 4=hoi 5=nga 6=nang
TONE_MARKS = {"\u0300": 2, "\u0301": 3, "\u0309": 4, "\u0303": 5, "\u0323": 6}


def syllable_tones(text):
    toks = [w for w in re.findall(r"\w+", unicodedata.normalize("NFC", text)) if any(c.isalpha() for c in w)]
    out = []
    for w in toks:
        d = unicodedata.normalize("NFD", w.lower())
        out.append(next((TONE_MARKS[c] for c in d if c in TONE_MARKS), 1))
    return out


def phoneme_words(ph):
    return [w for w in re.split(r"\s+", ph.strip()) if re.search(r"\w", w)]


def decode(v):
    if v.get("bytes"):
        x, sr = sf.read(io.BytesIO(v["bytes"]), dtype="float32", always_2d=True)
    else:
        x, sr = sf.read(v["path"], dtype="float32", always_2d=True)
    return x.mean(axis=1), sr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="thu muc dataset local hoac HF id")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--sr", type=int, default=24000, help="sample rate bat buoc")
    ap.add_argument("--min-dur", type=float, default=1.0)
    ap.add_argument("--max-dur", type=float, default=20.0)
    ap.add_argument("--min-rate", type=float, default=2.0, help="am tiet/giay")
    ap.add_argument("--max-rate", type=float, default=8.0)
    ap.add_argument("--test-speakers", type=int, default=10)
    ap.add_argument("--val-per-speaker", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--max-samples", type=int, default=0, help="0 = toan bo (dung de chay thu)")
    a = ap.parse_args()

    rng = random.Random(a.seed)
    wav_root = os.path.join(a.out, "wavs")
    os.makedirs(wav_root, exist_ok=True)

    if os.path.isfile(os.path.join(a.src, "state.json")):  # thu muc save_to_disk
        ds = load_from_disk(a.src)
    else:
        ds = load_dataset(a.src, split=a.split, streaming=True)
    if ds.features:
        for k, f in ds.features.items():
            if isinstance(f, Audio):
                ds = ds.cast_column(k, Audio(decode=False))

    rows, drop = [], Counter()
    tone_mismatch = 0
    for i, ex in enumerate(tqdm(ds, total=a.max_samples or None, unit="utt")):
        if a.max_samples and i >= a.max_samples:
            break
        uid, spk = str(ex["_id"]), str(ex["speaker"])
        text, ph = str(ex.get("text") or ""), str(ex.get("phonemized_text") or "")
        if not text.strip() or not ph.strip():
            drop["empty_text"] += 1
            continue
        try:
            x, sr = decode(ex["audio"])
        except Exception:  # noqa: BLE001
            drop["decode_error"] += 1
            continue
        if sr != a.sr:
            drop[f"sr_{sr}"] += 1
            continue
        dur = len(x) / sr
        tones = syllable_tones(text)
        rate = len(tones) / dur if dur else 0
        if not (a.min_dur <= dur <= a.max_dur):
            drop["duration"] += 1
            continue
        if not (a.min_rate <= rate <= a.max_rate):
            drop["rate_outlier"] += 1
            continue
        if np.max(np.abs(x)) >= 0.999:
            drop["clipping"] += 1
            continue
        # so am tiet text vs so tu phoneme: lech -> text co so/viet tat chua chuan hoa
        if len(tones) != len(phoneme_words(ph)):
            tone_mismatch += 1
        rel = os.path.join("wavs", spk, f"{uid}.wav")
        dst = os.path.join(a.out, rel)
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            sf.write(dst, x, sr, subtype="PCM_16")
        rows.append(dict(id=uid, path=rel.replace("\\", "/"), text=text, phonemes=ph.strip(),
                         tones=" ".join(map(str, tones)), speaker=spk,
                         gender=str(ex.get("gender") or ""), duration=round(dur, 3)))

    if not rows:
        raise SystemExit("Khong co mau hop le.")

    # ---- speaker map + chia tap ----
    by_spk = defaultdict(list)
    for r in rows:
        by_spk[r["speaker"]].append(r)
    spk_gender = {s: Counter(r["gender"] for r in rs).most_common(1)[0][0] for s, rs in by_spk.items()}
    speakers = sorted(by_spk)
    pools = defaultdict(list)
    for s in speakers:
        pools[spk_gender[s]].append(s)
    test_spk = set()
    genders = sorted(pools)
    for s_list in pools.values():
        rng.shuffle(s_list)
    k = 0
    while len(test_spk) < min(a.test_speakers, len(speakers) - 1):
        g = genders[k % len(genders)]
        if pools[g]:
            test_spk.add(pools[g].pop())
        k += 1
        if not any(pools.values()):
            break

    train_spk = [s for s in speakers if s not in test_spk]
    sid = {s: i for i, s in enumerate(train_spk)}  # sid chi cho speaker train; test dung reference audio
    splits = {"train": [], "val": [], "test": []}
    for s in speakers:
        rs = by_spk[s]
        if s in test_spk:
            for r in rs:
                splits["test"].append({**r, "sid": -1})
            continue
        rng.shuffle(rs)
        nv = min(a.val_per_speaker, max(0, len(rs) - 1))
        for j, r in enumerate(rs):
            splits["val" if j < nv else "train"].append({**r, "sid": sid[s]})

    def dump(name, items):
        with open(os.path.join(a.out, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in items:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(os.path.join(a.out, f"{name}.txt"), "w", encoding="utf-8") as f:
            for r in items:
                f.write(f"{r['path']}|{r['sid']}|{r['phonemes']}\n")

    for name, items in splits.items():
        dump(name, items)
    dump("all", [r for items in splits.values() for r in items])

    spk_info = {s: dict(sid=sid.get(s, -1), gender=spk_gender[s],
                        hours=round(sum(r["duration"] for r in by_spk[s]) / 3600, 3),
                        split="test" if s in test_spk else "train")
                for s in speakers}
    with open(os.path.join(a.out, "speakers.json"), "w", encoding="utf-8") as f:
        json.dump(spk_info, f, ensure_ascii=False, indent=1)

    hours = {n: round(sum(r["duration"] for r in it) / 3600, 2) for n, it in splits.items()}
    report = dict(kept=len(rows), dropped=dict(drop), dropped_total=sum(drop.values()),
                  syllable_phoneme_count_mismatch=tone_mismatch,
                  samples={n: len(it) for n, it in splits.items()}, hours=hours,
                  speakers=dict(train=len(train_spk), test=len(test_spk)),
                  test_speakers=sorted(test_spk))
    with open(os.path.join(a.out, "prep_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
