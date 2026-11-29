"""Soát lỗi file audio sinh ra: vỡ tiếng, lặng bất thường, cao độ nhảy quãng tám, độ dài, Whisper nghe được gì.
  .venv-tts\Scripts\python research\moss_vietspeak\check_audio.py <thư mục> [mẫu glob]
"""
import glob, os, sys
import numpy as np, librosa, soundfile as sf
from faster_whisper import WhisperModel
sys.stdout.reconfigure(encoding="utf-8")
D = sys.argv[1]; pat = sys.argv[2] if len(sys.argv) > 2 else "*.wav"
wm = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=8)
for f in sorted(glob.glob(os.path.join(D, pat))):
    y, sr = sf.read(f, dtype="float32"); n = os.path.basename(f)
    bad = []
    if not np.isfinite(y).all(): bad.append("NaN/Inf")
    clip = np.mean(np.abs(y) > 0.99) * 100
    if clip > 0.01: bad.append(f"vỡ tiếng {clip:.2f}% mẫu")
    if abs(y.mean()) > 0.01: bad.append(f"lệch DC {y.mean():.3f}")
    env = librosa.feature.rms(y=y, frame_length=960, hop_length=480)[0]; db = 20 * np.log10(env + 1e-9)
    sil = db < db.max() - 45
    runs, cur = [], 0
    for s in sil:
        cur = cur + 1 if s else (runs.append(cur) or 0)
    runs.append(cur); inner = runs[1:-1] if len(runs) > 2 else []
    longest = max(inner) * 10 if inner else 0
    jump = np.abs(np.diff(env)) / (env[:-1] + 1e-4); clicks = int(np.sum((jump > 8) & (env[1:] > env.max() * 0.3)))
    if clicks: bad.append(f"{clicks} chỗ nhảy âm lượng đột ngột")
    f0, v, _ = librosa.pyin(y, fmin=70, fmax=600, sr=sr, frame_length=2048, hop_length=480)
    c = 1200 * np.log2(f0); d = np.abs(np.diff(c)); oct_ = int(np.nansum((d > 900) & v[1:] & v[:-1]))
    if oct_: bad.append(f"{oct_} chỗ cao độ nhảy ~quãng tám")
    rng = np.nanstd(c[v]) if v.sum() > 5 else np.nan
    txt = " ".join(s.text for s in wm.transcribe(librosa.resample(y, orig_sr=sr, target_sr=16000), language="vi", beam_size=5)[0]).strip()
    print(f"{n:48s} {len(y)/sr:5.2f}s đỉnh {np.abs(y).max():.2f} | lặng giữa dài nhất {longest:4d} ms | cao độ {np.nanmedian(f0):3.0f} Hz ±{rng:3.0f} cent")
    print(f"    {'⚠ ' + '; '.join(bad) if bad else 'OK'} | Whisper: {txt}")
