"""So chất lượng các thư mục wav (10 câu NOVEL): CER Whisper + độ giống âm sắc x-vector với nho thật. eval_q.py <dir1> <dir2> ..."""
import sys, os, re, glob, numpy as np, librosa, torch, jiwer, onnxruntime as ort
import torchaudio.compliance.kaldi as K
from faster_whisper import WhisperModel
sys.stdout.reconfigure(encoding="utf-8")
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "moss_vietspeak"); sys.path.insert(0, H)
from eval_asr import NOVEL
SO = {str(i): w for i, w in enumerate("không một hai ba bốn năm sáu bảy tám chín".split())}
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", re.sub(r"\d", lambda m: " " + SO[m.group()] + " ", s.lower()))).strip()
sess = ort.InferenceSession(r"D:\models\vieneu-spk\speaker_encoder.onnx", providers=["CPUExecutionProvider"])
def emb(y):
    y = librosa.resample(y, orig_sr=48000, target_sr=16000)[:16000 * 20]
    f = K.fbank(torch.from_numpy(y)[None], num_mel_bins=80, sample_frequency=16000, dither=0.0); f = (f - f.mean(0, keepdim=True)).numpy()[None]
    e = sess.run(None, {"input": f})[0][0]; return e / np.linalg.norm(e)
L = lambda p: librosa.effects.trim(librosa.load(p, sr=48000)[0], top_db=35)[0]
ref = emb(np.concatenate([L(f"data/nho_ngot_ngao/raw/{i}.wav") for i in range(100, 112)]))
wm = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=8)
for d in sys.argv[1:]:
    cers, sims = [], []
    for i, c in enumerate(NOVEL):
        y = L(f"{d}/{i}.wav"); sims.append(float(emb(y) @ ref))
        h = " ".join(s.text for s in wm.transcribe(librosa.resample(y, orig_sr=48000, target_sr=16000), language="vi", beam_size=5)[0])
        cers.append(jiwer.cer(norm(c), norm(h) or "-"))
    print(f"{os.path.basename(d):14s} CER {np.mean(cers)*100:5.1f}% | giống nho {np.mean(sims):.3f}")
