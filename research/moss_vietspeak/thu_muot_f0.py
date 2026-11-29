"""Thử chống run: làm mượt đường cao độ G2 (75 khung/s) trước khi đưa vào đầu MOSS. Không cần train lại.
  .venv-tts\Scripts\python research\moss_vietspeak\thu_muot_f0.py data\nho_ngot_ngao 8
"""
import os, sys
import numpy as np, soundfile as sf, torch, torch.nn.functional as F, librosa
from scipy.ndimage import median_filter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import model_v1                                                     # noqa: E402
from synth_v1 import ReaderV1                                       # noqa: E402
sys.stdout.reconfigure(encoding="utf-8")
DATA, UID = sys.argv[1], sys.argv[2]; SR, HOP = 48000, 480; OUT = os.path.join(HERE, "out_v1", "cau_thu")
r = ReaderV1(os.path.join(DATA, "ckpt_v1_cfg/step20000.pt"))
text = str(np.load(os.path.join(DATA, "v1", UID + ".npz"))["text"])

def smooth(f0, sigma):              # f0 [1,1,T] log Hz; Gauss sigma theo khung 75/s (13,3 ms)
    if sigma <= 0: return f0
    k = int(3 * sigma) * 2 + 1; g = torch.exp(-0.5 * ((torch.arange(k, device=f0.device) - k // 2) / sigma) ** 2); g = (g / g.sum())[None, None]
    return F.conv1d(F.pad(f0, (k // 2, k // 2), mode="replicate"), g)

g2_orig = r.vs.g2.forward
def make(sigma):
    def fwd(*a, **kw):
        o = g2_orig(*a, **kw); return (o[0], smooth(o[1], sigma), o[2])
    return fwd

def run(y):
    f, v, _ = librosa.pyin(y, fmin=70, fmax=500, sr=SR, frame_length=2048, hop_length=HOP)
    c = 1200 * np.log2(np.where(v, f, np.nan)); out = []; i = 0
    while i < len(c):
        if np.isnan(c[i]): i += 1; continue
        j = i
        while j < len(c) and not np.isnan(c[j]): j += 1
        if j - i >= 9: seg = c[i:j]; out += list(np.abs(seg - median_filter(seg, 9, mode="nearest")))
        i = j
    return np.mean(out), np.percentile(out, 90)

yr, _ = librosa.load(os.path.join(DATA, "raw", UID + ".wav"), sr=SR)
print(f"gốc        run {run(yr)[0]:5.1f} / {run(yr)[1]:5.1f} cent")
for sg in (0, 1.5, 3, 5):
    r.vs.g2.forward = make(sg); torch.manual_seed(0); y = r.say(text, cfg=2.0)
    m, p = run(y); print(f"mượt σ={sg:<3} run {m:5.1f} / {p:5.1f} cent"); sf.write(os.path.join(OUT, f"{UID}_muot{sg}.wav"), y, SR)
