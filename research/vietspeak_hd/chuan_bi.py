"""VietSpeak-HD — bước 1: phổ mel 24 kHz (100 dải, hop 240 = 100 khung/s, KHỚP khung VietSpeak) + sóng 24 kHz cho từng câu.

  .venv-tts\\Scripts\\python research\\vietspeak_hd\\chuan_bi.py data\\ngochuyen [-n 8]

Vào : data/<giọng>/raw/*.wav, data/<giọng>/lpcnet/*.npz (đã có từ train_giong_nhanh.sh: ph/tone/.../dur75/dur100/n_frame)
Ra  : data/<giọng>/hd/<id>.npz  {mel [100,T] float16 (log-mel kiểu Vocos), wav [T*240] float16, + nhãn VietSpeak}
Âm thanh lấy bằng features.wav_to_vietspeak_24k (cắt lặng + chuẩn −23 LUFS) — ĐÚNG tín hiệu mà nhãn MFA đã gióng,
nên khung mel thứ t trùng khung VietSpeak thứ t.
"""
import glob, os, sys, pathlib, time
import numpy as np
from multiprocessing import Pool
LA = pathlib.Path("D:/phanmem/claude/LearningAI")
HOP, SR = 240, 24000


def lam(args):
    f, raw, out = args
    sys.path[:0] = [str(LA / "training/lpcnet"), str(LA / "tools"), str(LA / "shared")]
    import torch, features as fx
    from vocos.feature_extractors import MelSpectrogramFeatures
    mf = MelSpectrogramFeatures(sample_rate=SR, n_fft=1024, hop_length=HOP, n_mels=100, padding="center")
    stem = pathlib.Path(f).stem; o = pathlib.Path(out) / f"{stem}.npz"
    if o.exists(): return 0
    z = dict(np.load(f, allow_pickle=True))
    x = fx.wav_to_vietspeak_24k(pathlib.Path(raw) / f"{stem}.wav")
    T = int(z["n_frame"]); x = np.pad(x, (0, max(0, T * HOP - len(x))))[: T * HOP].astype(np.float32)
    with torch.no_grad():
        mel = mf(torch.from_numpy(x)[None])[0].numpy()[:, :T]               # [100, T]
    if mel.shape[1] < T: mel = np.pad(mel, ((0, 0), (0, T - mel.shape[1])), mode="edge")
    keep = {k: z[k] for k in ("ph", "tone", "pos", "bnd", "cls", "dur75", "dur100", "text")}
    np.savez(o, mel=mel.astype(np.float16), wav=x.astype(np.float16), **keep)
    return 1


if __name__ == "__main__":
    D = pathlib.Path(sys.argv[1]).resolve(); n = int(sys.argv[sys.argv.index("-n") + 1]) if "-n" in sys.argv else 8
    out = D / "hd"; out.mkdir(exist_ok=True)
    fs = sorted(glob.glob(str(D / "lpcnet" / "*.npz"))); t = time.time()
    with Pool(n) as p:
        k = sum(p.map(lam, [(f, str(D / "raw"), str(out)) for f in fs], chunksize=16))
    print(f"chuẩn bị {k} câu mới ({len(fs)} tổng) trong {time.time()-t:.0f}s -> {out}")
