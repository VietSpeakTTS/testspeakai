"""Phân tích + clone hàng loạt giọng caudai (mỗi giọng 1.wav.wav + 2.wav.wav, cùng đoạn văn mẫu).

  .venv-tts\\Scripts\\python research\\caudai\\phan_tich.py            (GPU; chạy lại được, bỏ qua giọng đã xong)

Mỗi giọng ra data/caudai/feat/<ma>.npz:
  emb      (1,10,768)  vector giọng ZeroTTS (MOSS-Nano GPU -> voice_encoder.onnx), y hệt tools/clone_voice.py
  xvec     (192,)      x-vector VieNeu (đầu vào bộ phân loại vùng miền)
  f0_med, f0_rong     cao độ trung vị (Hz), độ rộng cao độ (cent, std)
  toc_do              âm tiết / giây nói (bỏ khoảng lặng > 0,2 s) — cùng văn bản nên so được giữa các giọng
  ty_le_nghi          phần trăm thời gian lặng
  sang                trọng tâm phổ (Hz) — giọng sáng/trầm
  tuoi, nam_prob      ước đoán tuổi + xác suất nam (audeering wav2vec2 age-gender, CC-BY-NC-SA: chỉ dùng nội bộ)
  mau_wav             đoạn 30 s đã chuẩn hoá (để clone) -> data/caudai/mau/<ma>.wav
"""
import glob, os, sys, re, time
import numpy as np, soundfile as sf, librosa, torch
import onnxruntime as ort
import torchaudio.compliance.kaldi as K
sys.stdout.reconfigure(encoding="utf-8")
P = "D:/phanmem/claude/doctiengviet"; D = f"{P}/data/caudai"
os.makedirs(f"{D}/feat", exist_ok=True); os.makedirs(f"{D}/mau", exist_ok=True)
SR = 48000; MAX_FRAMES = 375
dev = "cuda"

from transformers import AutoModel
moss = AutoModel.from_pretrained("D:/models/moss-audio-tokenizer-nano", trust_remote_code=True).eval().to(dev)
venc = ort.InferenceSession("D:/models/zerotts/onnx/voice_encoder.onnx", providers=["CPUExecutionProvider"])
xv = ort.InferenceSession("D:/models/vieneu-spk/speaker_encoder.onnx", providers=["CPUExecutionProvider"])

# --- mô hình tuổi/giới (audeering) ---
import torch.nn as nn
from transformers import Wav2Vec2Processor
from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model, Wav2Vec2PreTrainedModel


class ModelHead(nn.Module):
    def __init__(self, config, num_labels):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size); self.dropout = nn.Dropout(config.final_dropout)
        self.out_proj = nn.Linear(config.hidden_size, num_labels)

    def forward(self, x):
        return self.out_proj(self.dropout(torch.tanh(self.dense(self.dropout(x)))))


class AgeGenderModel(Wav2Vec2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.config = config; self.wav2vec2 = Wav2Vec2Model(config)
        self.age = ModelHead(config, 1); self.gender = ModelHead(config, 3); self.init_weights()

    def forward(self, x):
        h = self.wav2vec2(x)[0].mean(1)
        return self.age(h), torch.softmax(self.gender(h), -1)


AG = "D:/models/age-gender"
CO_TUOI = os.path.exists(f"{AG}/model.safetensors") or os.path.exists(f"{AG}/pytorch_model.bin")
if CO_TUOI:
    ag_proc = Wav2Vec2Processor.from_pretrained(AG); ag = AgeGenderModel.from_pretrained(AG).eval().to(dev)
else:
    print("chưa có mô hình tuổi -> bỏ qua tuổi (chạy lại sau bằng --tuoi)", flush=True)
CHI_TUOI = "--tuoi" in sys.argv


def chuan(w):
    rms = np.sqrt(np.mean(w ** 2)) + 1e-9; w = w * (10 ** (-20 / 20) / rms)
    pk = np.abs(w).max(); w = w * (0.95 / pk) if pk > 0.95 else w
    return w.astype(np.float32)


def am_tiet(t):
    return len(re.findall(r"\w+", t))


done = 0; t0 = time.time()
for d in sorted(glob.glob(f"{D}/raw/*")):
    ma = os.path.basename(d); out = f"{D}/feat/{ma}.npz"
    if os.path.exists(out) and not (CHI_TUOI and CO_TUOI and float(np.load(out)["tuoi"]) < 0): continue
    if os.path.exists(out) and CHI_TUOI:                                   # chỉ bổ sung tuổi cho giọng đã phân tích
        z = dict(np.load(out)); y16 = librosa.resample(librosa.load(f"{D}/mau/{ma}.wav", sr=SR)[0], orig_sr=SR, target_sr=16000)
        with torch.no_grad():
            a, g = ag(ag_proc(y16[: 16000 * 15], sampling_rate=16000, return_tensors="pt").input_values.to(dev))
        z.update(tuoi=float(a[0, 0]) * 100, nam_prob=float(g[0, 1]), tre_em=float(g[0, 2])); np.savez(out, **z); done += 1; continue
    if not (os.path.getsize(f"{d}/1.wav.wav") if os.path.exists(f"{d}/1.wav.wav") else 0) or not os.path.exists(f"{d}/2.wav.wav"): continue
    try:
        ys = [librosa.effects.trim(librosa.load(f"{d}/{i}.wav.wav", sr=SR)[0], top_db=35)[0] for i in (1, 2)]
        txt = " ".join(open(f"{d}/{i}.wav.txt", encoding="utf-8").read() for i in (1, 2) if os.path.exists(f"{d}/{i}.wav.txt"))
    except Exception as e:
        print("lỗi đọc", ma, e, flush=True); continue
    full = np.concatenate([ys[0], np.zeros(SR // 4, np.float32), ys[1]])
    mau = chuan(full[: SR * 30]); sf.write(f"{D}/mau/{ma}.wav", mau, SR)
    # vector giọng ZeroTTS
    with torch.no_grad():
        enc = moss.encode(torch.from_numpy(mau)[None].repeat(2, 1)[None].to(dev), return_dict=True)
    codes = enc.audio_codes[:, 0, : int(enc.audio_codes_lengths[0])].T.cpu().numpy().astype(np.int64)
    T = min(len(codes), MAX_FRAMES); ref = np.zeros((1, MAX_FRAMES, 16), np.int64); ref[0, :T] = codes[:T]
    emb = venc.run(None, {"ref_codes": ref, "ref_lengths": np.array([T], np.int64)})[0].astype(np.float32)
    # x-vector (16 kHz, 20 s)
    y16 = librosa.resample(full, orig_sr=SR, target_sr=16000)
    f = K.fbank(torch.from_numpy(y16[: 16000 * 20])[None], num_mel_bins=80, sample_frequency=16000, dither=0.0)
    xvec = xv.run(None, {"input": (f - f.mean(0, keepdim=True)).numpy()[None].astype(np.float32)})[0][0]
    # cao độ, tốc độ, nghỉ, độ sáng
    f0, vv, _ = librosa.pyin(y16, fmin=60, fmax=500, sr=16000, frame_length=1024, hop_length=160)
    f0v = f0[vv] if vv is not None else np.array([])
    f0_med = float(np.median(f0v)) if len(f0v) > 10 else 0.0
    f0_rong = float(np.std(1200 * np.log2(f0v / f0_med))) if f0_med else 0.0
    rms = librosa.feature.rms(y=y16, frame_length=400, hop_length=160)[0]; lang = rms < 0.1 * np.median(rms[rms > 0])
    noi_s = (~lang).sum() * 0.01; toc_do = am_tiet(txt) / max(noi_s, 1e-3) if txt else 0.0
    sang = float(np.mean(librosa.feature.spectral_centroid(y=y16, sr=16000)))
    # tuổi / giới
    tuoi, nam_prob, tre_em = -1.0, -1.0, -1.0                           # -1 = chưa có
    if CO_TUOI:
        with torch.no_grad():
            a, g = ag(ag_proc(y16[: 16000 * 15], sampling_rate=16000, return_tensors="pt").input_values.to(dev))
        tuoi, nam_prob, tre_em = float(a[0, 0]) * 100, float(g[0, 1]), float(g[0, 2])   # nhãn: [female, male, child]
    np.savez(out, emb=emb, xvec=xvec, f0_med=f0_med, f0_rong=f0_rong, toc_do=toc_do, ty_le_nghi=float(lang.mean()),
             sang=sang, tuoi=tuoi, nam_prob=nam_prob, tre_em=tre_em, giay=len(full) / SR, am_tiet=am_tiet(txt))
    done += 1
    if done % 20 == 0 or done <= 3:
        print(f"{done} giọng ({time.time()-t0:.0f}s) | {ma}: F0 {f0_med:.0f} Hz, tuổi ~{tuoi:.0f}, nam {nam_prob:.2f}, {toc_do:.1f} âm tiết/s", flush=True)
print(f"XONG {done} giọng mới, {time.time()-t0:.0f}s")
