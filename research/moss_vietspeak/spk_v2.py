"""Vector giọng cho v2 (cách A): mỗi giọng -> data/<giọng>/spk.npz
   emb  (K,10,768): K vector ZeroTTS voice_encoder từ K đoạn 30 s KHÁC NHAU (K=1 với giọng test) — đa dạng để model không học thuộc
   f0_mu, f0_sd   : thống kê logF0 có thanh của đoạn mẫu (để đặt mức cao độ khi clone)
  .venv-zerotts\Scripts\python research\moss_vietspeak\spk_v2.py data\v2\dang_quan [--k 3]
"""
import argparse, glob, os, re, sys
import numpy as np, librosa
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
from clone_voice import encode_voice, SR      # noqa: E402

def ref_audio(wavs, sec=30.0):
    parts, tot = [], 0
    for f in wavs:
        w, _ = librosa.load(f, sr=SR); w, _ = librosa.effects.trim(w, top_db=35)
        parts += [w, np.zeros(int(0.2 * SR), np.float32)]; tot += len(w) / SR
        if tot >= sec: break
    w = np.concatenate(parts)[: int(sec * SR)]
    w = w * (10 ** (-20 / 20) / (np.sqrt(np.mean(w ** 2)) + 1e-9)); pk = np.abs(w).max()
    return (w * (0.95 / pk) if pk > 0.95 else w).astype(np.float32)

def f0_stats(w):
    f, v, _ = librosa.pyin(librosa.resample(w, orig_sr=SR, target_sr=16000), fmin=60, fmax=600, sr=16000, frame_length=1024, hop_length=160)
    lf = np.log(f[v]); return float(lf.mean()), float(lf.std())

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("dirs", nargs="+"); ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args()
    for d in a.dirs:
        wavs = sorted(glob.glob(os.path.join(d, "raw", "*.wav")), key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[0]))
        k = a.k if len(wavs) > 60 else 1
        chunk = len(wavs) // k; E, M, S = [], [], []
        for i in range(k):
            w = ref_audio(wavs[i * chunk:(i + 1) * chunk]); e, _ = encode_voice(w); E.append(e[0]); m, s = f0_stats(w); M.append(m); S.append(s)
        np.savez(os.path.join(d, "spk.npz"), emb=np.stack(E), f0_mu=np.float32(np.mean(M)), f0_sd=np.float32(np.mean(S)))
        print(f"{os.path.basename(d)}: {k} vector, cao độ TB {np.exp(np.mean(M)):.0f} Hz", flush=True)
