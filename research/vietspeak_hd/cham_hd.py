"""Chấm bản Sơn Tinh VietSpeak-HD: CER (Whisper), giống Ngọc Huyền thật (x-vector), tỉ lệ năng lượng >8 kHz (so bản thu thật).
  .venv-tts\Scripts\python research\vietspeak_hd\cham_hd.py file1.wav file2.wav ..."""
import re, sys, glob, numpy as np, librosa, jiwer, torch, onnxruntime as ort, torchaudio.compliance.kaldi as K
from faster_whisper import WhisperModel
sys.stdout.reconfigure(encoding="utf-8")
CS = "không một hai ba bốn năm sáu bảy tám chín".split()
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", re.sub(r"\d", lambda m: " " + CS[int(m.group())] + " ", s.lower()))).strip()
r = norm(open("research/so_sanh_vieneu/son_tinh_dai.txt", encoding="utf-8").read())
sess = ort.InferenceSession(r"D:\models\vieneu-spk\speaker_encoder.onnx", providers=["CPUExecutionProvider"])
def emb(y):
    f = K.fbank(torch.from_numpy(y)[None], num_mel_bins=80, sample_frequency=16000, dither=0.0); f = (f - f.mean(0, keepdim=True)).numpy()[None]
    e = sess.run(None, {"input": f})[0][0]; return e / np.linalg.norm(e)
def hf(p):                                                   # % năng lượng phổ trên 8 kHz (chỉ đoạn có tiếng)
    y, sr = librosa.load(p, sr=24000); S = np.abs(librosa.stft(y, n_fft=2048)) ** 2; e = S.sum(0); S = S[:, e > np.percentile(e, 30)]
    f = librosa.fft_frequencies(sr=sr, n_fft=2048); return S[f > 8000].sum() / S.sum() * 100
ref = emb(np.concatenate([librosa.effects.trim(librosa.load(f"data/ngochuyen/raw/{i}.wav", sr=16000)[0], top_db=35)[0] for i in range(2000, 2012)]))
hf_that = np.mean([hf(f"data/ngochuyen/raw/{i}.wav") for i in range(2000, 2020)])
wm = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=8)
print(f"bản thu thật: năng lượng >8 kHz {hf_that:.2f}%")
for p in sys.argv[1:]:
    y = librosa.load(p, sr=16000)[0]; h = norm(" ".join(s.text for s in wm.transcribe(y, language="vi", beam_size=5)[0]))
    print(f"{p.split('/')[-1]:38s} CER {jiwer.cer(r, h)*100:4.1f}% | giống {float(emb(y) @ ref):.3f} | >8 kHz {hf(p):.2f}%", flush=True)
