"""Đo độ RUNG/RUN: gốc vs MOSS khứ hồi vs model (cùng độ dài MFA).
 - jitter cao độ: chênh F0 giữa các khung 10 ms liền nhau (cent)
 - rung biên độ: phổ điều biến của đường bao năng lượng, đặc biệt ở 12,5 Hz (= nhịp khung MOSS 80 ms)
  .venv-tts\Scripts\python research\moss_vietspeak\diag_rung.py data\nho_ngot_ngao [ckpt] [n câu]
"""
import os, sys, glob
import numpy as np, soundfile as sf, torch, librosa
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from synth_v1 import ReaderV1, RATIO, fit_frames      # noqa: E402
from train_utils import codes_to_lat                  # noqa: E402
import audio_core as ac                               # noqa: E402
sys.stdout.reconfigure(encoding="utf-8")
DATA = sys.argv[1]; CK = sys.argv[2] if len(sys.argv) > 2 else "ckpt_v1_cfg/step20000.pt"; N = int(sys.argv[3]) if len(sys.argv) > 3 else 12
SR, HOP = 48000, 480
r = ReaderV1(os.path.join(DATA, CK))

def real48(uid):
    x, sr = sf.read(os.path.join(DATA, "raw", uid + ".wav"), dtype="float32", always_2d=True); x = x[:, 0]
    x24 = ac.resample_fft(x, sr, ac.SR); s_, e_ = ac.speech_span(x24); pad = int(0.1 * ac.SR)
    s0, e0 = max(0, s_ - pad), min(len(x24), e_ + pad); seg = x24[s0:e0]
    g = float(np.dot(ac.apply_gain(seg, -23.0), seg) / max(np.dot(seg, seg), 1e-12))
    return x[int(s0 * 2): int(e0 * 2)] * g

@torch.no_grad()
def dec(zn):
    s = (zn[0] * r.std + r.mean).T[None]; y = r.moss.quantizer.output_proj(s).float(); L = torch.tensor([y.shape[-1]], device="cuda")
    for m in r.moss.decoder: y, L = m(y, L)
    y, L = r.moss._restore_channels_from_codec(y, L); return y[0].mean(0).cpu().numpy()

def jitter(y):                      # cent, trung vị |ΔF0| giữa khung liền kề có thanh
    f, v, _ = librosa.pyin(y, fmin=70, fmax=500, sr=SR, frame_length=2048, hop_length=HOP)
    c = 1200 * np.log2(f); d = np.abs(np.diff(c)); ok = v[1:] & v[:-1]
    return np.nanmean(d[ok]), np.nanpercentile(d[ok], 90)

def am(y):                          # phổ điều biến biên độ trong vùng có tiếng; trả về tỉ lệ năng lượng 10-15 Hz, 12.5 Hz đỉnh, 4-8 Hz
    e = librosa.feature.rms(y=y, frame_length=960, hop_length=96)[0]          # 2 ms
    le = 20 * np.log10(e + 1e-5); m = le > le.max() - 35
    le = np.where(m, le, np.nan); le = le - np.nanmean(le); le = np.nan_to_num(le)
    le = le - np.convolve(le, np.ones(150) / 150, "same")                     # bỏ biến thiên chậm (>300 ms)
    S = np.abs(np.fft.rfft(le * np.hanning(len(le)))) ** 2; f = np.fft.rfftfreq(len(le), 0.002)
    band = lambda a, b: S[(f >= a) & (f < b)].sum()
    tot = band(2, 40)
    return band(11.5, 13.5) / tot * 100, band(4, 8) / tot * 100

files = sorted(glob.glob(os.path.join(DATA, "v1", "*.npz")))[::97][:N]
R = {k: [] for k in ("gốc", "codec", "t0.8", "t0.5", "t0.3", "t0.5 16b")}
for f in files:
    z = np.load(f); uid = os.path.basename(f)[:-4]
    t = lambda k: torch.from_numpy(np.asarray(z[k], np.int64))[None].cuda()
    with torch.no_grad():
        x, *_ = r.vs.backbone(t("ph"), t("tone"), t("pos"), t("bnd"), t("cls"), t("dur75"), t("dur100"))
        c = fit_frames(x.transpose(1, 2), -(-x.shape[-1] // RATIO))
        G = []
        for tp, st in ((0.8, 8), (0.5, 8), (0.3, 8), (0.5, 16)):
            torch.manual_seed(0); G.append(dec(r.head.generate(c, steps=st, temp=tp, cfg=2.0)))
    ys = [real48(uid), dec(((codes_to_lat(z["codes"]) - r.mean) / r.std)[None]), *G]
    n = min(len(y) for y in ys)
    for k, y in zip(R, ys): R[k].append((*jitter(y[:n]), *am(y[:n])))
print(f"{len(files)} câu (độ dài MFA, cùng nhịp với gốc)\n")
print(f"{'bản':12s} | {'jitter TB (cent)':>16s} {'jitter p90':>10s} | {'rung 12,5Hz %':>13s} {'rung 4-8Hz %':>12s}")
for k, v in R.items():
    v = np.array(v); print(f"{k:12s} | {v[:,0].mean():16.1f} {v[:,1].mean():10.1f} | {v[:,2].mean():13.1f} {v[:,3].mean():12.1f}")
