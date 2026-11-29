"""Thử chống rung: "nắn" vector model sinh về lưới mã MOSS (RLFQ) trước khi giải mã.
  .venv-tts\Scripts\python research\moss_vietspeak\thu_snap.py data\nho_ngot_ngao 8
Ra out_v1/cau_thu/<uid>_{model,snap16,snap12,snap8}.wav + số đo run cao độ.
"""
import os, sys
import numpy as np, soundfile as sf, torch, librosa
from scipy.ndimage import median_filter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from synth_v1 import ReaderV1, fx, RATIO, fit_frames, MIN_FRAMES   # noqa: E402
from train_utils import codes_to_lat                               # noqa: E402
sys.stdout.reconfigure(encoding="utf-8")
DATA, UID = sys.argv[1], sys.argv[2]; SR, HOP = 48000, 480; OUT = os.path.join(HERE, "out_v1", "cau_thu")
r = ReaderV1(os.path.join(DATA, "ckpt_v1_cfg/step20000.pt")); Q = r.moss.quantizer
z = np.load(os.path.join(DATA, "v1", UID + ".npz")); text = str(z["text"])

@torch.no_grad()
def snap(s, nq):                    # s (1,512,T) không gian RVQ -> tổng vector mã gần nhất của nq tầng
    res, out = s.clone().float(), torch.zeros_like(s).float()
    for qi in Q.quantizers[:nq]:
        zq, _, _ = qi(res); out += zq; res -= zq
    return out

@torch.no_grad()
def decode(s):
    a = Q.output_proj(s).float(); L = torch.tensor([a.shape[-1]], device="cuda")
    for m in r.moss.decoder: a, L = m(a, L)
    a, L = r.moss._restore_channels_from_codec(a, L); return a[0].mean(0).cpu().numpy()

with torch.no_grad():
    ph, tone, pos, bnd, cls = r.tokens(text)
    _, dl, _, _ = r.vs.g1(ph, tone, pos, bnd, cls)
    d75 = (torch.exp(dl[0, 0]) - 1).round().long().clamp_min(MIN_FRAMES)
    d100 = torch.from_numpy(fx.dur75_to_dur100(d75.cpu().numpy())).cuda()
    x, *_ = r.vs.backbone(ph, tone, pos, bnd, cls, d75[None], d100[None])
    torch.manual_seed(0); zz = r.head.generate(fit_frames(x.transpose(1, 2), -(-x.shape[-1] // RATIO)), cfg=2.0)
    s = (zz[0] * r.std + r.mean).T[None]
    real = codes_to_lat(z["codes"]).T[None]
print(f"khoảng cách tới lưới mã (càng nhỏ càng 'quen' với codec): thật {((real-snap(real,16))**2).mean():.4f} | model {((s-snap(s,16))**2).mean():.4f}")

def run(y):                         # run cao độ: lệch (cent) so với đường cao độ đã làm mượt 90 ms
    f, v, _ = librosa.pyin(y, fmin=70, fmax=500, sr=SR, frame_length=2048, hop_length=HOP)
    c = 1200 * np.log2(np.where(v, f, np.nan)); out = []
    i = 0
    while i < len(c):               # từng đoạn có thanh liên tục
        if np.isnan(c[i]): i += 1; continue
        j = i
        while j < len(c) and not np.isnan(c[j]): j += 1
        if j - i >= 9: seg = c[i:j]; out += list(np.abs(seg - median_filter(seg, 9, mode="nearest")))
        i = j
    return np.mean(out), np.percentile(out, 90)

yr, _ = librosa.load(os.path.join(DATA, "raw", UID + ".wav"), sr=SR)
V = {"gốc": yr, "codec": decode(real), "model": decode(s), "snap16": decode(snap(s, 16)), "snap12": decode(snap(s, 12)), "snap8": decode(snap(s, 8))}
print(f"{'bản':8s} | run cao độ TB / p90 (cent)")
for k, y in V.items():
    m, p = run(y); print(f"{k:8s} | {m:5.1f} / {p:5.1f}")
    if k not in ("gốc",): sf.write(os.path.join(OUT, f"{UID}_{k}.wav"), y, SR)
