"""Chấm thư mục ra của eval_liq.py: CER Whisper + giống giọng nho (x-vector, L-019). cham_liq.py <thư mục> ..."""
import re, sys, numpy as np, librosa, jiwer, torch, onnxruntime as ort, torchaudio.compliance.kaldi as K
from faster_whisper import WhisperModel
sys.stdout.reconfigure(encoding="utf-8")
SO = {str(i): w for i, w in enumerate("không một hai ba bốn năm sáu bảy tám chín".split())}
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", re.sub(r"\d", lambda m: " " + SO[m.group()] + " ", s.lower()))).strip()
sess = ort.InferenceSession(r"D:\models\vieneu-spk\speaker_encoder.onnx", providers=["CPUExecutionProvider"])
def emb(y):
    f = K.fbank(torch.from_numpy(y)[None], num_mel_bins=80, sample_frequency=16000, dither=0.0); f = (f - f.mean(0, keepdim=True)).numpy()[None]
    e = sess.run(None, {"input": f})[0][0]; return e / np.linalg.norm(e)
L = lambda p: librosa.effects.trim(librosa.load(p, sr=16000)[0], top_db=35)[0]
ref = emb(np.concatenate([L(f"data/nho_ngot_ngao/raw/{i}.wav") for i in range(100, 112)]))
wm = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=8)
for D in sys.argv[1:]:
    T = open(D + "/text.txt", encoding="utf-8").read().split("\n"); R = {}
    for i, t in enumerate(T):
        k = ("hoc" if i < 5 else "moi" if i < 15 else "ss") + f"_{i:02d}"; y = L(f"{D}/{k}.wav")
        h = " ".join(s.text for s in wm.transcribe(y, language="vi", beam_size=5)[0])
        R.setdefault(k.split("_")[0], []).append((jiwer.cer(norm(t), norm(h) or "-"), float(emb(y) @ ref)))
    print(D.split("/")[-1], " | ".join(f"{k}: CER {np.mean([a for a, _ in v])*100:4.1f}% giống {np.mean([b for _, b in v]):.3f}" for k, v in R.items()))
