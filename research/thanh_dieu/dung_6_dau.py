"""Thử: từ 1 tiếng "a" thật -> dựng 6 thanh (a á à ả ã ạ) bằng WORLD (giữ âm sắc, vẽ lại cao độ/độ dài/độ to/rè).

  .venv-tts/Scripts/python research/thanh_dieu/dung_6_dau.py data/ngochuyen/raw/2686.wav 1.22 1.50 -o <thư mục>
Cao độ tính theo bán cung so với cao độ gốc của tiếng "a"; t = thời gian chuẩn hoá 0..1.
"""
import argparse, pathlib
import numpy as np, soundfile as sf, librosa, pyworld as pw

ap = argparse.ArgumentParser(); ap.add_argument("wav"); ap.add_argument("dau", type=float); ap.add_argument("cuoi", type=float)
ap.add_argument("-o", "--ra", required=True); a = ap.parse_args()
SR = 24000; FP = 5.0                                                   # khung WORLD 5 ms
y, _ = librosa.load(a.wav, sr=SR, offset=a.dau, duration=a.cuoi - a.dau); y = y.astype(np.float64)
f0, t = pw.harvest(y, SR, f0_floor=120, f0_ceil=400, frame_period=FP)
sp = pw.cheaptrick(y, f0, t, SR); apr = pw.d4c(y, f0, t, SR)
v = f0 > 0; i0, i1 = np.argmax(v), len(v) - np.argmax(v[::-1])        # chỉ lấy phần hữu thanh
sp, apr, f0 = sp[i0:i1], apr[i0:i1], f0[i0:i1]
F = float(np.median(f0)); n0 = len(f0)
print(f"tiếng 'a' gốc: {n0 * FP / 1000:.2f}s, cao độ {F:.0f} Hz")

# phần giữa ổn định -> kéo dài không bị "lặp méo"
lo, hi = int(n0 * 0.2), int(n0 * 0.8)


def keo(n):
    """chỉ số khung nguồn cho n khung đích: đầu 20% + giữa (giãn) + cuối 20%."""
    a_ = np.arange(lo); c_ = np.arange(hi, n0); m = max(n - len(a_) - len(c_), 2)
    return np.concatenate([a_, np.linspace(lo, hi - 1, m), c_]).round().astype(int)


def noi(diem, t):
    x, yv = zip(*diem); return np.interp(t, x, yv)


THANH = {   # tên: (giây, đường cao độ [(t, bán cung)], đường độ to [(t, dB)], vùng rè [(t0, t1, mức)])
    "a_ngang": (0.42, [(0, 0), (1, -0.6)], [(0, 0), (0.85, 0), (1, -12)], []),
    "a_sac":   (0.40, [(0, -0.5), (0.35, 0), (1, 6.0)], [(0, 0), (0.85, 0), (1, -10)], []),
    "a_huyen": (0.44, [(0, -2.5), (1, -6.0)], [(0, -1), (0.8, -3), (1, -14)], [(0.0, 1.0, 0.15)]),
    "a_hoi":   (0.46, [(0, -1.5), (0.55, -6.0), (0.75, -5.5), (1, -2.0)], [(0, 0), (0.6, -4), (0.85, -2), (1, -12)], [(0.45, 0.65, 0.35)]),
    "a_nga":   (0.46, [(0, -0.5), (0.4, -1.5), (0.5, -3.0), (0.6, 2.0), (1, 6.5)], [(0, 0), (0.42, -2), (0.52, -16), (0.62, -3), (0.88, 0), (1, -10)], [(0.40, 0.62, 0.8)]),
    "a_nang":  (0.20, [(0, -1.5), (0.6, -5.0), (1, -8.0)], [(0, 0), (0.7, -3), (0.85, -10), (1, -30)], [(0.55, 1.0, 0.8)]),
}
O = pathlib.Path(a.ra); O.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0); tat = []
for ten, (giay, cao, to, re_) in THANH.items():
    n = int(giay * 1000 / FP); idx = keo(n); tt = np.linspace(0, 1, n)
    f = F * 2 ** (noi(cao, tt) / 12)
    s = sp[idx].copy(); ap_ = apr[idx].copy()
    g = 10 ** (noi(to, tt) / 10); s *= g[:, None]                        # sp là công suất -> dB/10
    for t0, t1, muc in re_:                                             # rè: jitter cao độ + tăng phi tuần hoàn
        k = (tt >= t0) & (tt <= t1)
        f[k] *= 1 + rng.normal(0, 0.06 * muc, k.sum()); f[k] *= 1 - 0.25 * muc * (rng.random(k.sum()) < 0.3)
        ap_[k] = np.clip(ap_[k] + 0.35 * muc, 0, 0.999)
    out = pw.synthesize(np.ascontiguousarray(f), np.ascontiguousarray(s), np.ascontiguousarray(ap_), SR, FP)
    m = int(0.008 * SR); out[:m] *= np.linspace(0, 1, m); out[-m:] *= np.linspace(1, 0, m)
    out = 0.5 * out / (np.abs(out).max() + 1e-9)
    sf.write(O / f"{ten}.wav", out.astype(np.float32), SR); tat += [out, np.zeros(int(0.35 * SR))]
    print(f"{ten}: {len(out) / SR:.2f}s")
sf.write(O / "ca_6_dau_world.wav", np.concatenate(tat).astype(np.float32), SR)
sf.write(O / "a_goc_cat_ra.wav", y.astype(np.float32), SR)
