"""Chấm 6 hệ: CER (Whisper) trên 19 câu + Sơn Tinh dài; giống Ngọc Huyền thật (x-vector) trên 19 câu."""
import re, sys, numpy as np, librosa, jiwer, torch, onnxruntime as ort, torchaudio.compliance.kaldi as K
from faster_whisper import WhisperModel
sys.stdout.reconfigure(encoding="utf-8")
O = "research/so_sanh_vieneu/"; T = open("research/so_sanh_vietspeak_liquid/cau.txt", encoding="utf-8").read().split("\n")
ST = open(O + "son_tinh_dai.txt", encoding="utf-8").read()
CS = "không một hai ba bốn năm sáu bảy tám chín".split()
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", re.sub(r"\d", lambda m: " " + CS[int(m.group())] + " ", s.lower()))).strip()
sess = ort.InferenceSession(r"D:\models\vieneu-spk\speaker_encoder.onnx", providers=["CPUExecutionProvider"])
def emb(y):
    f = K.fbank(torch.from_numpy(y)[None], num_mel_bins=80, sample_frequency=16000, dither=0.0); f = (f - f.mean(0, keepdim=True)).numpy()[None]
    e = sess.run(None, {"input": f})[0][0]; return e / np.linalg.norm(e)
L = lambda p: librosa.effects.trim(librosa.load(p, sr=16000)[0], top_db=35)[0]
ref = emb(np.concatenate([L(f"data/ngochuyen/raw/{i}.wav") for i in range(2000, 2012)]))
wm = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=8)
nghe = lambda y: " ".join(s.text for s in wm.transcribe(y, language="vi", beam_size=5)[0])
HE = [("saymeai", "saymeai", "sontinh_saymeai"), ("vietspeak", "vietspeak", "sontinh_vietspeak_goc"), ("vieneu_turbo", "vieneu_turbo", "sontinh_vieneu_turbo"),
      ("vieneu_turbo_int8", "vieneu_turbo_int8", "sontinh_vieneu_turbo_int8"), ("vieneu_nano16", "vieneu_nano16", "sontinh_vieneu_nano16"), ("vieneu_nano8", "vieneu_nano8", "sontinh_vieneu_nano8")]
for ten, suf, st in HE:
    c = []; s = []
    for i, t in enumerate(T):
        y = L(f"{O}{('hoc' if i < 5 else 'moi' if i < 15 else 'ss')}_{i:02d}_{suf}.wav"); c.append(jiwer.cer(norm(t), norm(nghe(y)) or "-")); s.append(float(emb(y) @ ref))
    ys = librosa.load(f"{O}{st}.wav", sr=16000)[0]; h = norm(nghe(ys)); r = norm(ST); o = jiwer.process_words(r, h)
    print(f"{ten:18s} 19 câu: CER {np.mean(c)*100:4.1f}% giống {np.mean(s):.3f} | Sơn Tinh: CER {jiwer.cer(r, h)*100:4.1f}%, thiếu {o.deletions}/{len(r.split())} chữ", flush=True)
