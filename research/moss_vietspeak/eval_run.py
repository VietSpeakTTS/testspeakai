"""Chấm độ RUN + phép thử dịch cao độ cho các checkpoint (đọc bằng độ dài G1, như dùng thật).
  .venv-tts\Scripts\python research\moss_vietspeak\eval_run.py data\nho_ngot_ngao ckpt_v1_cfg/step20000.pt ckpt_v1_f0/step20000.pt
Ra out_v1/run/<tag>_cau8.wav
"""
import os, sys
import numpy as np, soundfile as sf, torch, librosa
from scipy.ndimage import median_filter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from synth_v1 import ReaderV1        # noqa: E402
from eval_asr import NOVEL           # noqa: E402
sys.stdout.reconfigure(encoding="utf-8")
DATA = sys.argv[1]; SR, HOP = 48000, 480; OUT = os.path.join(HERE, "out_v1", "run"); os.makedirs(OUT, exist_ok=True)
CAU8 = "Em đã thanh toán hóa đơn giúp bạn từ sáng sớm."

def pitch(y):
    f, v, _ = librosa.pyin(y, fmin=70, fmax=600, sr=SR, frame_length=2048, hop_length=HOP); return np.where(v, f, np.nan)

def run(y):
    c = 1200 * np.log2(pitch(y)); out = []; i = 0
    while i < len(c):
        if np.isnan(c[i]): i += 1; continue
        j = i
        while j < len(c) and not np.isnan(c[j]): j += 1
        if j - i >= 9: seg = c[i:j]; out += list(np.abs(seg - median_filter(seg, 9, mode="nearest")))
        i = j
    return np.mean(out)

yr, _ = librosa.load(os.path.join(DATA, "raw", "8.wav"), sr=SR)
print(f"GỐC câu 8: run {run(yr):.1f} cent")
for ck in sys.argv[2:]:
    r = ReaderV1(os.path.join(DATA, ck)); tag = ck.replace("/", "_").replace(".pt", "")
    runs = []
    for k, c in enumerate([CAU8] + NOVEL[:5]):
        torch.manual_seed(0); y = r.say(c, cfg=2.0); runs.append(run(y))
        if k == 0: sf.write(os.path.join(OUT, tag + "_cau8.wav"), y, SR)
    torch.manual_seed(0); a = np.nanmedian(pitch(r.say(CAU8, cfg=2.0, f0_shift=0)))
    torch.manual_seed(0); b = np.nanmedian(pitch(r.say(CAU8, cfg=2.0, f0_shift=5)))
    print(f"{tag:28s} run câu8 {runs[0]:5.1f} | TB 6 câu {np.mean(runs):5.1f} cent | dịch +5 nửa cung -> thực tế {12*np.log2(b/a):+.1f}")
    del r; torch.cuda.empty_cache()
