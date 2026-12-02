"""So sánh 2 (hoặc nhiều) bộ dữ liệu giọng cùng lời thoại: thư mục *.wav + *.txt trùng tên.

  .venv-tts/Scripts/python tools/so_sanh_bo_du_lieu.py data/ngochuyen/raw data/ngochuyen/raw_saymeai -o data/ngochuyen/so_sanh_raw
Mỗi câu: CER/WER (Whisper medium GPU, so với lời thoại đã chuẩn hoá), độ dài, âm tiết/giây, lặng đầu/cuối,
độ to (LUFS gần đúng), SQUIM MOS/STOI, độ giống giọng (x-vector so với TRUNG BÌNH bộ THỨ NHẤT), độ rộng cao độ.
Ra: <o>/chi_tiet.csv (từng câu) + <o>/tong_hop.json + in bảng.
"""
import argparse, csv, json, pathlib, re, sys, unicodedata
import numpy as np, librosa, torch
sys.stdout.reconfigure(encoding="utf-8")
sys.path[:0] = ["D:/phanmem/claude/LearningAI/shared", "D:/phanmem/claude/LearningAI/tools",
                "D:/phanmem/claude/SaymeAI-Flash"]
from vietspeak.frontend.normalizer.normalizer import Normalizer       # noqa: E402
import audio_core as ac                                                # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("thu_muc", nargs="+"); ap.add_argument("-o", "--ra", required=True)
ap.add_argument("--whisper", default="medium"); ap.add_argument("--gioi-han", type=int, default=0)
ap.add_argument("--song-song", type=int, default=4, help="so cau cham cung luc")
a = ap.parse_args()
O = pathlib.Path(a.ra); O.mkdir(parents=True, exist_ok=True)
N = Normalizer()
DS = [pathlib.Path(d) for d in a.thu_muc]
ten = sorted({p.stem for p in DS[0].glob("*.wav")} & set.intersection(*[{p.stem for p in d.glob("*.wav")} for d in DS]),
             key=lambda s: (len(s), s))
if a.gioi_han:
    ten = ten[: a.gioi_han]
print(f"{len(ten)} câu có ở cả {len(DS)} bộ", flush=True)

# faster-whisper GPU can cuBLAS 12 + cuDNN 9; .venv-tts chi co CUDA 11 -> muon DLL cua torch cu121 (venv viXTTS)
import os                                                               # noqa: E402
_CU12 = "D:/models/vixtts/venv/Lib/site-packages/torch/lib"
if os.path.isdir(_CU12):
    os.add_dll_directory(_CU12); os.environ["PATH"] = _CU12 + os.pathsep + os.environ["PATH"]
from faster_whisper import WhisperModel                                 # noqa: E402
W = WhisperModel(a.whisper, device="cuda", compute_type="int8_float16", num_workers=a.song_song)
from torchaudio.pipelines import SQUIM_OBJECTIVE, SQUIM_SUBJECTIVE      # noqa: E402
dev = "cuda"
SO = SQUIM_OBJECTIVE.get_model().to(dev).eval(); SS = SQUIM_SUBJECTIVE.get_model().to(dev).eval()
REF = [torch.from_numpy(librosa.load(f, sr=16000)[0])[None].to(dev) for f in sorted(DS[0].glob("*.wav"))[200:203]]   # MOS: tham chieu = cau that KHAC
from saymeai_flash import speaker                                       # noqa: E402


def chuan(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", unicodedata.normalize("NFC", s.lower()))).strip()


def ed(x, y):
    p = list(range(len(y) + 1))
    for i, u in enumerate(x, 1):
        q = [i]
        for j, v in enumerate(y, 1):
            q.append(min(p[j] + 1, q[j - 1] + 1, p[j - 1] + (u != v)))
        p = q
    return p[-1]


def lang_dau_cuoi(y, sr):
    h = int(sr * 0.01); f = np.array([np.sqrt(np.mean(y[i:i + h] ** 2) + 1e-12) for i in range(0, len(y) - h, h)])
    db = 20 * np.log10(f / (f.max() + 1e-12)); am = np.where(db > -40)[0]
    return (am[0] * 10, (len(f) - 1 - am[-1]) * 10) if len(am) else (0, 0)


import threading                                                       # noqa: E402
from concurrent.futures import ThreadPoolExecutor                       # noqa: E402
KHOA_GPU = threading.Lock()                                             # SQUIM (torch) chay tuan tu tren GPU


def mot_cau(t):
    """Cham MOT cau o moi bo -> list (bo, hang, xvector). Chay song song nhieu cau (Whisper nhieu luong)."""
    loi = chuan(N.to_text((DS[0] / f"{t}.txt").read_text(encoding="utf-8")))
    n_am = len(loi.split()); ra = []
    for d in DS:
        y, sr = librosa.load(d / f"{t}.wav", sr=None, mono=True)
        y16 = librosa.resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y
        seg, _ = W.transcribe(y16, language="vi", beam_size=5, vad_filter=False)
        h = chuan(" ".join(s.text for s in seg))
        cer = ed(loi, h) / max(1, len(loi)); wer = ed(loi.split(), h.split()) / max(1, n_am)
        with KHOA_GPU, torch.no_grad():
            x = torch.from_numpy(y16)[None].to(dev)
            stoi, pesq, _ = SO(x); mos = float(np.mean([SS(x, r).item() for r in REF]))
        v = speaker.xvector(y16)
        f0 = librosa.yin(y16, fmin=70, fmax=500, sr=16000, frame_length=1024)
        f0 = f0[(f0 > 75) & (f0 < 480)]
        rong = float(1200 * np.log2(np.percentile(f0, 95) / np.percentile(f0, 5))) if len(f0) > 20 else np.nan
        dau, cuoi = lang_dau_cuoi(y, sr)
        dai = len(y) / sr
        ra.append((d.name, {"cau": t, "bo": d.name, "cer": cer, "wer": wer, "dai_s": dai,
                            "am_tiet_s": n_am / max(0.1, dai - (dau + cuoi) / 1000), "lang_dau_ms": dau,
                            "lang_cuoi_ms": cuoi, "lufs": float(ac.lufs_like(y.astype(np.float32))), "mos": mos,
                            "stoi": float(stoi), "pesq": float(pesq), "rong_cent": rong, "nghe": h, "loi": loi}, v))
    return ra


hang, xv, dem = [], {d.name: [] for d in DS}, 0
with ThreadPoolExecutor(a.song_song) as ex:
    for ra in ex.map(mot_cau, ten):                                      # map giu dung THU TU cau
        for bo, r, v in ra:
            hang.append(r); xv[bo].append(v)
        dem += 1
        if dem % 100 == 0:
            print(f"{dem}/{len(ten)}", flush=True)

# do giong: so voi TRUNG BINH x-vector bo THU NHAT (giong that)
tam = np.mean(xv[DS[0].name], 0); tam /= np.linalg.norm(tam)
for d in DS:
    for r, v in zip([r for r in hang if r["bo"] == d.name], xv[d.name]):
        r["giong"] = float(np.dot(v / np.linalg.norm(v), tam))
with open(O / "chi_tiet.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(hang[0])); w.writeheader(); w.writerows(hang)

TH = {}
for d in DS:
    R = [r for r in hang if r["bo"] == d.name]
    g = lambda k: float(np.nanmean([r[k] for r in R]))
    TH[d.name] = {"cau": len(R), "CER_%": 100 * g("cer"), "WER_%": 100 * g("wer"),
                  "cau_loi_nang_CER>20%": sum(r["cer"] > 0.2 for r in R), "cau_CER=0": sum(r["cer"] == 0 for r in R),
                  "tong_phut": sum(r["dai_s"] for r in R) / 60, "am_tiet_moi_giay": g("am_tiet_s"),
                  "lang_dau_ms": g("lang_dau_ms"), "lang_cuoi_ms": g("lang_cuoi_ms"), "LUFS": g("lufs"),
                  "MOS": g("mos"), "STOI": g("stoi"), "PESQ": g("pesq"), "giong_voi_that": g("giong"),
                  "rong_cao_do_cent": g("rong_cent")}
# cau nao bo nao doc dung hon
A, B = DS[0].name, DS[-1].name
ca = {(r["cau"], r["bo"]): r["cer"] for r in hang}
TH["doi_dau"] = {f"{A}_tot_hon": sum(ca[(t, A)] < ca[(t, B)] for t in ten),
                 f"{B}_tot_hon": sum(ca[(t, B)] < ca[(t, A)] for t in ten), "bang_nhau": sum(ca[(t, A)] == ca[(t, B)] for t in ten)}
json.dump(TH, open(O / "tong_hop.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for k, v in TH.items():
    print(k, json.dumps({kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()}, ensure_ascii=False))
