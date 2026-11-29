"""Kiểm chứng: preview.wav của giọng có sẵn -> MOSS encode -> voice_encoder.onnx -> so với voice.npz gốc."""
import numpy as np, torch, torchaudio, onnxruntime as ort, soundfile as sf
from transformers import AutoModel

ZT = r"D:\models\zerotts"
moss = AutoModel.from_pretrained(r"D:\models\moss-audio-tokenizer-nano", trust_remote_code=True).eval()
venc = ort.InferenceSession(ZT + r"\onnx\voice_encoder.onnx", providers=["CPUExecutionProvider"])
MAXF = 375

def codes_of(path):
    w, sr = sf.read(path, dtype="float32", always_2d=True)
    w = torch.from_numpy(w.T)
    if sr != 48000:
        w = torchaudio.functional.resample(w, sr, 48000)
    w = w.repeat(2, 1) if w.shape[0] == 1 else w[:2]
    with torch.no_grad():
        enc = moss.encode(w.unsqueeze(0), return_dict=True)
    c = enc.audio_codes[:, 0, : int(enc.audio_codes_lengths[0])]  # (16, T)
    return c.T.numpy().astype(np.int64), sr, w.shape[-1] / 48000

def emb_of(codes, pad=0):
    T = min(len(codes), MAXF)
    ref = np.full((1, MAXF, 16), pad, dtype=np.int64)
    ref[0, :T] = codes[:T]
    return venc.run(None, {"ref_codes": ref, "ref_lengths": np.array([T], dtype=np.int64)})[0]

def cos(a, b):
    a, b = a.reshape(-1), b.reshape(-1)
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))

names = ["maichi", "baotrang", "kimoanh", "hamy", "giahuy", "huuduc", "quangminh", "tiendat"]
gt = {n: np.load(f"{ZT}\\voices\\{n}\\voice.npz")["voice_emb"] for n in names}
for n in names:
    codes, sr, dur = codes_of(f"{ZT}/voices/{n}/preview.wav")
    e = emb_of(codes)
    best_other = max(cos(e, gt[m]) for m in names if m != n)
    print(f"{n:10s} preview {dur:4.1f}s sr={sr} frames={len(codes)} | cos(gt)={cos(e, gt[n]):.3f} | best other={best_other:.3f}")

print("--- sai số tương đối sau khi trừ vector trung bình (thấp = khớp) ---")
mu = np.mean([gt[n] for n in names], axis=0)
for n in names:
    e = emb_of(codes_of(f"{ZT}/voices/{n}/preview.wav")[0]) - mu
    errs = {m: np.linalg.norm(e - (gt[m] - mu)) / np.linalg.norm(gt[m] - mu) for m in names}
    closest = min(errs, key=errs.get)
    print(f"{n:10s} err(own)={errs[n]:.2f} | closest={closest} {'OK' if closest == n else 'SAI'}")
