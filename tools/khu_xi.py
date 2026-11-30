"""Khử xì (de-esser) cho đầu ra TTS: chỉ ở khung ĐANG XÌ (s/x/ch, năng lượng dồn 4–11 kHz) mới hạ dải 5–11 kHz,
mức hạ tỉ lệ với độ "dư" so với mức xì mục tiêu (giọng thật Ngọc Huyền: tiếng xì ~ −9 dB so với nguyên âm). Âm khác giữ nguyên.

  python tools/khu_xi.py vao.wav ra.wav [--muc -9] [--toi-da 8]
  from khu_xi import khu_xi; y2 = khu_xi(y, sr)
Rất nhẹ: ~0,02 s xử lý cho 10 s âm thanh.
"""
import numpy as np


def khu_xi(y, sr, muc=-9.0, toi_da=8.0, lo=5000, hi=11000, choi=2.7):
    import librosa
    n_fft, hop = 512, max(1, sr // 200)
    D = librosa.stft(y, n_fft=n_fft, hop_length=hop); S = np.abs(D) ** 2
    fr = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    tot = S.sum(0) + 1e-12; hf = S[(fr > 4000) & (fr < hi)].sum(0); thap = S[fr < 2500].sum(0)
    db = 10 * np.log10(tot); pk = np.percentile(db, 95)
    nguyen_am = np.median(db[(thap / tot > 0.7) & (db > pk - 20)]) if np.any((thap / tot > 0.7) & (db > pk - 20)) else pk
    xi = (hf / tot > 0.5) & (db > pk - 40)
    du = np.clip(10 * np.log10(hf + 1e-12) - nguyen_am - muc, 0, toi_da) * xi       # dB cần hạ ở mỗi khung
    du = np.convolve(du, np.hanning(7) / np.hanning(7).sum(), mode="same")          # mượt ~15 ms, tránh lụp bụp
    # hạ NGHIÊNG: 0 ở 4,5 kHz -> 1 ở 7 kHz -> 1,5 ở ≥9 kHz (dải chói "xì" bị hạ mạnh nhất)
    band = np.interp(fr, [lo - 500, 7000, 9000, hi, hi + 1], [0, 1, 1.5, 1.5, 0]).astype(np.float32)[:, None]
    g = 10 ** (-(du[None] * band) / 20)
    # (2) CHÓI: ở khung xì, nếu 8–11 kHz trội hơn 4–8 kHz quá mức giọng thật (+2,7 dB) -> hạ riêng 8–11 kHz phần dư
    e_cao = S[(fr > 8000) & (fr < hi)].sum(0) + 1e-12; e_giua = S[(fr > 4000) & (fr <= 8000)].sum(0) + 1e-12
    du2 = np.clip(10 * np.log10(e_cao / e_giua) - choi, 0, toi_da) * xi
    du2 = np.convolve(du2, np.hanning(7) / np.hanning(7).sum(), mode="same")
    band2 = np.interp(fr, [7000, 8500, hi, hi + 1], [0, 1, 1, 0]).astype(np.float32)[:, None]
    g = g * 10 ** (-(du2[None] * band2) / 20)
    return librosa.istft(D * g, hop_length=hop, length=len(y)).astype(np.float32)


if __name__ == "__main__":
    import argparse, time, soundfile as sf
    ap = argparse.ArgumentParser(); ap.add_argument("vao"); ap.add_argument("ra")
    ap.add_argument("--muc", type=float, default=-9.0); ap.add_argument("--toi-da", type=float, default=8.0)
    a = ap.parse_args()
    y, sr = sf.read(a.vao, dtype="float32", always_2d=True); y = y.mean(1)
    t = time.perf_counter(); z = khu_xi(y, sr, a.muc, a.toi_da); el = time.perf_counter() - t
    sf.write(a.ra, z, sr); print(f"{a.ra}: {len(y)/sr:.1f}s, xử lý {el:.3f}s")
