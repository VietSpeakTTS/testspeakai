"""Hàm đo âm tiết dùng chung (tách từ so_am_tiet.py)."""
import numpy as np, librosa


def dac_trung(y, sr, a, b, ref_hz):
    s = y[int(a * sr):int(b * sr)]
    f0, vf, _ = librosa.pyin(s, fmin=80, fmax=450, sr=sr, frame_length=int(0.04 * sr), hop_length=int(0.005 * sr))
    t = np.linspace(0, 1, len(f0)); ok = vf & ~np.isnan(f0)
    st = 12 * np.log2(f0 / ref_hz)
    diem = [float(np.nanmedian(st[(t >= lo) & (t < lo + 0.2) & ok])) if np.any((t >= lo) & (t < lo + 0.2) & ok) else np.nan for lo in np.arange(0, 1, 0.2)]
    rms = librosa.feature.rms(y=s, frame_length=int(0.02 * sr), hop_length=int(0.005 * sr))[0]; db = 20 * np.log10(rms + 1e-6); k = len(db)
    gay = float(np.min(db[k // 4: 3 * k // 4]) - max(np.median(db[: k // 4]), np.median(db[3 * k // 4:]))) if k > 8 else np.nan
    m = (t > 0.3) & (t < 0.7); ro = float(1 - ok[m].mean()) if m.any() else np.nan
    return b - a, diem, gay, ro


def ref(y, sr):
    f0, vf, _ = librosa.pyin(y, fmin=80, fmax=450, sr=sr); return float(np.nanmedian(f0[vf]))


