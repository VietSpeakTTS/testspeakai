"""Phép thử KHỨ HỒI: gốc vs MOSS-Nano vs WavTokenizer (large-speech-75token, 24 kHz) — trần chất lượng codec.
Đo: độ giống giọng (cosine vector giọng ZeroTTS), sai số log-mel, run cao độ, thiếu trầm/ấm.

  .venv-tts\\Scripts\\python research\\moss_vietspeak\\thu_wavtok.py
Ra out_v1/wavtok/<giọng>_<id>_{goc,moss,wavtok}.wav
"""
import os, sys, glob
import numpy as np, torch, librosa, soundfile as sf, yaml
from scipy.ndimage import median_filter
HERE = os.path.dirname(os.path.abspath(__file__)); P = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, r"D:\models\wavtokenizer-src")
from decoder.pretrained import WavTokenizer                 # noqa: E402
from transformers import AutoModel                          # noqa: E402
sys.stdout.reconfigure(encoding="utf-8")
OUT = os.path.join(HERE, "out_v1", "wavtok"); os.makedirs(OUT, exist_ok=True)
dev = "cuda"

# --- WavTokenizer: tự nạp, weights_only=True (không chạy mã trong pickle) ---
CFG = r"D:\models\wavtokenizer-src\configs\wavtokenizer_smalldata_frame75_3s_nq1_code4096_dim512_kmeans200_attn.yaml"
CK = glob.glob(r"D:\models\wavtokenizer-large-75\*.ckpt")[0]
wt = WavTokenizer.from_hparams0802(CFG)
sd = torch.load(CK, map_location="cpu", weights_only=True)["state_dict"]
wt.load_state_dict({k: v for k, v in sd.items() if k.split(".")[0] in ("backbone", "head", "feature_extractor")}); wt = wt.to(dev).eval()
sys.path.insert(0, r"D:\models\qwen3-tts-vi\vendor")
from qwen_tts.inference.qwen3_tts_tokenizer import Qwen3TTSTokenizer     # noqa: E402
qtok = Qwen3TTSTokenizer.from_pretrained(r"D:\models\qwen3-tts-vi\checkpoint-epoch-4\speech_tokenizer", device_map="cuda:0")
moss = AutoModel.from_pretrained(r"D:\models\moss-audio-tokenizer-nano", trust_remote_code=True).eval().to(dev)


@torch.no_grad()
def rt_wavtok(y48):
    y = torch.from_numpy(librosa.resample(y48, orig_sr=48000, target_sr=24000))[None].to(dev)
    feat, codes = wt.encode_infer(y, bandwidth_id=torch.tensor([0], device=dev))
    out = wt.decode(feat, bandwidth_id=torch.tensor([0], device=dev))[0].cpu().numpy()
    return librosa.resample(out, orig_sr=24000, target_sr=48000), codes.shape[-1] / (len(y48) / 48000)


@torch.no_grad()
def rt_moss(y48):
    x = torch.from_numpy(y48)[None].repeat(2, 1)[None].to(dev)
    enc = moss.encode(x, return_dict=True)
    dec = moss.decode(enc.audio_codes, return_dict=True)
    return dec.audio[0].mean(0).cpu().numpy()


@torch.no_grad()
def rt_qwen(y48):
    y = librosa.resample(y48, orig_sr=48000, target_sr=24000)
    wavs, sr = qtok.decode(qtok.encode(y, sr=24000))
    return librosa.resample(np.asarray(wavs[0], np.float32), orig_sr=sr, target_sr=48000)


# --- độ giống giọng: vector giọng ZeroTTS (onnx) của từng bản ---
import onnxruntime as ort                                    # noqa: E402
sess = ort.InferenceSession(r"D:\models\zerotts\onnx\voice_encoder.onnx", providers=["CPUExecutionProvider"])
@torch.no_grad()
def vemb(y48):
    x = torch.from_numpy(y48.astype(np.float32))[None].repeat(2, 1)[None].to(dev)
    enc = moss.encode(x, return_dict=True)
    c = enc.audio_codes[:, 0, : int(enc.audio_codes_lengths[0])].T.cpu().numpy().astype(np.int64)
    T = min(len(c), 375); ref = np.zeros((1, 375, 16), np.int64); ref[0, :T] = c[:T]
    e = sess.run(None, {"ref_codes": ref, "ref_lengths": np.array([T], np.int64)})[0][0].mean(0)
    return e / np.linalg.norm(e)

mel = lambda y: np.log(librosa.feature.melspectrogram(y=y, sr=48000, n_fft=2048, hop_length=480, n_mels=80, fmax=12000) + 1e-5)
def run(y):
    f, v, _ = librosa.pyin(y, fmin=70, fmax=500, sr=48000, frame_length=2048, hop_length=480)
    c = 1200 * np.log2(np.where(v, f, np.nan)); out = []; i = 0
    while i < len(c):
        if np.isnan(c[i]): i += 1; continue
        j = i
        while j < len(c) and not np.isnan(c[j]): j += 1
        if j - i >= 9: s = c[i:j]; out += list(np.abs(s - median_filter(s, 9, mode="nearest")))
        i = j
    return np.mean(out) if out else np.nan
def bands(y):
    P_ = np.abs(np.fft.rfft(y)) ** 2; f = np.fft.rfftfreq(len(y), 1 / 48000); tot = P_[(f >= 60) & (f < 12000)].sum()
    return [10 * np.log10(P_[(f >= a) & (f < b)].sum() / tot) for a, b in ((60, 200), (200, 500), (1000, 4000))]

CASES = [("nho", f"{P}/data/nho_ngot_ngao/raw/{i}.wav") for i in (8, 1, 100, 500)] + \
        [(g, f"{P}/data/v2/{g}/raw/{i}.wav") for g in ("adam_top_top", "duyen_ha_my", "tuong_vy") for i in (1, 2)]
R = {"moss": [], "wavtok": [], "qwen3": []}
for g, path in CASES:
    y, _ = librosa.load(path, sr=48000); y, _ = librosa.effects.trim(y, top_db=35)
    ym = rt_moss(y); yw, fps = rt_wavtok(y); yq = rt_qwen(y)
    n = min(len(y), len(ym), len(yw), len(yq)); y, ym, yw, yq = y[:n], ym[:n], yw[:n], yq[:n]
    tag = f"{g}_{os.path.basename(path)[:-4]}"
    for k, v in (("goc", y), ("moss", ym), ("wavtok", yw), ("qwen3", yq)): sf.write(os.path.join(OUT, f"{tag}_{k}.wav"), v, 48000)
    e0, M0, b0 = vemb(y), mel(y), bands(y)
    for k, v in (("moss", ym), ("wavtok", yw), ("qwen3", yq)):
        M = mel(v); T = min(M.shape[1], M0.shape[1]); b = bands(v)
        R[k].append((float(vemb(v) @ e0), np.abs(M[:, :T] - M0[:, :T]).mean(), run(v), b[0] - b0[0], b[1] - b0[1], b[2] - b0[2]))
    print(f"{tag:18s} giống giọng: MOSS {R['moss'][-1][0]:.3f}  WavTok {R['wavtok'][-1][0]:.3f}  Qwen3 {R['qwen3'][-1][0]:.3f}   (run gốc {run(y):.1f})", flush=True)
print(f"\nWavTokenizer: {fps:.1f} khung/s")
print(f"{'codec':8s} | {'giống giọng':>11s} {'sai mel':>8s} {'run cent':>9s} | {'trầm dB':>8s} {'ấm dB':>6s} {'1-4k dB':>8s}")
for k, v in R.items():
    v = np.array(v); m = np.nanmean(v, 0)
    print(f"{k:8s} | {m[0]:11.3f} {m[1]:8.3f} {m[2]:9.1f} | {m[3]:+8.1f} {m[4]:+6.1f} {m[5]:+8.1f}")
print(f"File nghe: {OUT}")
