"""Giai đoạn 0 — kiểm tra khả thi: giải mã MOSS từ vector LIÊN TỤC thay vì 16 tầng mã.

Các phép thử trên cùng 1 đoạn audio thật (ZeroTTS maichi, 48 kHz):
  A  codes16      : mã hoá -> 16 tầng mã -> giải mã             (mốc chuẩn)
  B  codes4/8     : chỉ giữ 4 / 8 tầng mã đầu                     (phần "thô" mang bao nhiêu?)
  C  continuous   : vector trước lượng tử, bỏ qua lượng tử        (mục tiêu dự đoán khả dĩ)
  D  smooth3/5    : làm mượt theo thời gian (mô phỏng mô hình không tuần tự bị "trung bình hoá")
  E  shrink       : kéo vector về trung bình (mô phỏng hồi quy L1/L2 khi không chắc)
Đo: sai khác log-mel so với gốc, tỉ lệ năng lượng dải cao 4-16 kHz (thấp = "đục"), tốc độ giải mã.
"""
import os, sys, time
import numpy as np, torch, soundfile as sf, librosa
from transformers import AutoModel

SRC = sys.argv[1] if len(sys.argv) > 1 else r"D:\phanmem\claude\doctiengviet\tts_output\zerotts_son_tinh_maichi.wav"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out_phase0")
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(8)

m = AutoModel.from_pretrained(r"D:\models\moss-audio-tokenizer-nano", trust_remote_code=True).eval()
q = m.quantizer

w, sr = sf.read(SRC, dtype="float32", always_2d=True)
w = w.mean(1)[: 48000 * 10]                      # 10 giây đầu
x = torch.from_numpy(w)[None, None].repeat(1, 2, 1)

with torch.no_grad():
    enc = m._encode_frame(x)
    h = enc.encoder_hidden_states                # (1, 768, T) trước lượng tử
    codes = enc.audio_codes                      # (16, 1, T)
    T = codes.shape[-1]

def decode_latent(z):
    """z: (1, 768, T) vector đầu vào của bộ giải mã (sau output_proj)."""
    with torch.no_grad():
        a, L = z.float(), torch.tensor([z.shape[-1]])
        for mod in m.decoder:
            a, L = mod(a, L)
        a, L = m._restore_channels_from_codec(a, L)
    return a[0].mean(0).numpy()

def lat_from_codes(nq):
    with torch.no_grad():
        return q.decode_codes(codes[:nq])

def lat_continuous():
    with torch.no_grad():
        return q.output_proj(q.input_proj(h).float()).float()

def smooth(z, k):
    pad = k // 2
    zp = torch.nn.functional.pad(z, (pad, pad), mode="replicate")
    return torch.nn.functional.avg_pool1d(zp, k, stride=1)

def logmel(y):
    S = librosa.feature.melspectrogram(y=y, sr=48000, n_fft=2048, hop_length=480, n_mels=128)
    return np.log(S + 1e-6)

def hf_ratio(y):
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=480)) ** 2
    f = librosa.fft_frequencies(sr=48000, n_fft=2048)
    return S[(f >= 4000) & (f < 16000)].sum() / (S.sum() + 1e-9)

ref = w
ref_mel, ref_hf = logmel(ref), hf_ratio(ref)
z16 = lat_from_codes(16)
mu = z16.mean(-1, keepdim=True)
tests = {
    "A_codes16": z16,
    "B_codes8": lat_from_codes(8),
    "B_codes4": lat_from_codes(4),
    "C_continuous": lat_continuous(),
    "D_smooth3": smooth(z16, 3),
    "D_smooth5": smooth(z16, 5),
    "E_shrink30": mu + 0.7 * (z16 - mu),
}
print(f"Audio gốc: {len(w)/48000:.1f}s, {T} khung | HF(4-16k) gốc = {ref_hf*100:.2f}%")
print(f"{'phép thử':14s} {'mel-dist':>9s} {'HF %':>7s} {'HF/gốc':>7s} {'giải mã':>8s}")
sf.write(os.path.join(OUT, "0_goc.wav"), ref, 48000)
for name, z in tests.items():
    t0 = time.time(); y = decode_latent(z); el = time.time() - t0
    n = min(len(y), len(ref)); y = y[:n]
    md = np.abs(logmel(y)[:, : ref_mel.shape[1]] - ref_mel[:, : logmel(y).shape[1]]).mean()
    hf = hf_ratio(y)
    sf.write(os.path.join(OUT, f"{name}.wav"), y, 48000)
    print(f"{name:14s} {md:9.3f} {hf*100:7.2f} {hf/ref_hf:7.2f} {el:7.2f}s")

# ---- F: lượng tử hoá lại (snap về codebook) sau khi làm mờ, trong không gian RVQ 512 chiều ----
def rvq_space_from_codes(nq=16):
    with torch.no_grad():
        s = torch.zeros(1, q.rvq_dim, T)
        for i, qi in enumerate(q.quantizers[:nq]):
            s += qi.decode_code(codes[i]).float()
    return s

def requantize(s, nq=16):
    with torch.no_grad():
        out = torch.zeros_like(s); res = s.clone()
        for qi in q.quantizers[:nq]:
            zq, _, _ = qi(res); out += zq; res -= zq
        return q.output_proj(out).float()

s16 = rvq_space_from_codes()
smu = s16.mean(-1, keepdim=True)
print("--- F: làm mờ trong không gian RVQ, rồi snap về codebook ---")
for name, s in {"F_smooth3_raw": smooth(s16, 3), "F_shrink30_raw": smu + 0.7 * (s16 - smu)}.items():
    for snap in (False, True):
        z = requantize(s) if snap else q.output_proj(s).float()
        y = decode_latent(z); n = min(len(y), len(ref)); y = y[:n]
        md = np.abs(logmel(y)[:, : ref_mel.shape[1]] - ref_mel[:, : logmel(y).shape[1]]).mean()
        tag = name.replace("_raw", "_snap" if snap else "_raw")
        sf.write(os.path.join(OUT, f"{tag}.wav"), y, 48000)
        print(f"{tag:18s} mel-dist {md:6.3f}  HF/gốc {hf_ratio(y)/ref_hf:5.2f}")
