"""So sánh TỪNG ÂM TIẾT giữa câu gốc (dataset, độ dài MFA) và câu model tạo (độ dài G1): độ dài, cao độ, độ sáng.

  .venv-tts\Scripts\python research\moss_vietspeak\so_sanh_cau.py data\nho_ngot_ngao 8
Ra out_v1/cau_thu/: <uid>_goc_cat.wav, <uid>_model.wav, <uid>_so_sanh.png
"""
import os, sys
import numpy as np, soundfile as sf, torch, librosa
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from synth_v1 import ReaderV1, fx, RATIO, fit_frames, MIN_FRAMES   # noqa: E402
from vietspeak.frontend.phonemizer import phoneme_set as ps        # noqa: E402
import audio_core as ac                                            # noqa: E402
from faster_whisper import WhisperModel                            # noqa: E402
sys.stdout.reconfigure(encoding="utf-8")
DATA, UID = sys.argv[1], sys.argv[2]; CK = sys.argv[3] if len(sys.argv) > 3 else "ckpt_v1_cfg/step20000.pt"
SR, HOP = 48000, 480; OUT = os.path.join(HERE, "out_v1", "cau_thu")
r = ReaderV1(os.path.join(DATA, CK))
z = np.load(os.path.join(DATA, "v1", UID + ".npz")); text = str(z["text"])

def real48(uid):
    x, sr = sf.read(os.path.join(DATA, "raw", uid + ".wav"), dtype="float32", always_2d=True); x = x[:, 0]
    x24 = ac.resample_fft(x, sr, ac.SR); s_, e_ = ac.speech_span(x24); pad = int(0.1 * ac.SR)
    s0, e0 = max(0, s_ - pad), min(len(x24), e_ + pad); seg = x24[s0:e0]
    g = float(np.dot(ac.apply_gain(seg, -23.0), seg) / max(np.dot(seg, seg), 1e-12))
    return x[int(s0 * 2): int(e0 * 2)] * g

# model: chạy y như say() nhưng giữ lại độ dài G1 để biết ranh giới
ph, tone, pos, bnd, cls = r.tokens(text)
with torch.no_grad():
    _, dl, _, _ = r.vs.g1(ph, tone, pos, bnd, cls)
    d75 = (torch.exp(dl[0, 0]) - 1).round().long().clamp_min(MIN_FRAMES)
    d100g = fx.dur75_to_dur100(d75.cpu().numpy())
    x, *_ = r.vs.backbone(ph, tone, pos, bnd, cls, d75[None], torch.from_numpy(d100g).cuda()[None])
    torch.manual_seed(0); zz = r.head.generate(fit_frames(x.transpose(1, 2), -(-x.shape[-1] // RATIO)), cfg=2.0)
    s = (zz[0] * r.std + r.mean).T[None]; a = r.moss.quantizer.output_proj(s).float(); L = torch.tensor([a.shape[-1]], device="cuda")
    for m in r.moss.decoder: a, L = m(a, L)
    a, L = r.moss._restore_channels_from_codec(a, L); yg = a[0].mean(0).cpu().numpy()
yr = real48(UID)
phg = [ps.PHONEMES[p] for p in ph[0].tolist()]; bndg = bnd[0].tolist(); tong = tone[0].tolist()
phr = [ps.PHONEMES[p] for p in z["ph"]]; bndr = list(z["bnd"]); d100r = np.asarray(z["dur100"])

def syl(phs, bnds, d100):          # gom âm vị thành âm tiết: (chuỗi âm vị, khung đầu, khung cuối)
    b = np.concatenate([[0], np.cumsum(d100)]); out, cur = [], None
    for i, p in enumerate(phs):
        if p.startswith("<"): cur = None; continue
        if bnds[i] >= 1 or cur is None: cur = [p, int(b[i]), int(b[i + 1])]; out.append(cur)
        else: cur[0] += " " + p; cur[2] = int(b[i + 1])
    return out
Sr, Sg = syl(phr, bndr, d100r), syl(phg, bndg, d100g)
words = text.rstrip(".").split()

def f0c(y):
    f, v, _ = librosa.pyin(y, fmin=70, fmax=500, sr=SR, frame_length=2048, hop_length=HOP); return np.where(v, f, np.nan)
Fr, Fg = f0c(yr), f0c(yg)
def desc(F, s0, e0):
    seg = F[s0:e0]; seg = seg[~np.isnan(seg)]
    if len(seg) < 3: return "  (vô thanh)  "
    k = max(1, len(seg) // 4); a, b = np.median(seg[:k]), np.median(seg[-k:])
    return f"{a:4.0f}→{b:4.0f} ({12*np.log2(b/a):+5.1f}st)"
print(f"Câu: {text}  | gốc {len(yr)/SR:.2f}s, model {len(yg)/SR:.2f}s")
print(f"{'chữ':8s} | {'ms gốc':>6s} {'model':>6s} | {'cao độ gốc (Hz, đầu→cuối)':>26s} | {'cao độ model':>22s}")
for w, a_, b_ in zip(words, Sr, Sg):
    print(f"{w:8s} | {(a_[2]-a_[1])*10:6d} {(b_[2]-b_[1])*10:6d} | {desc(Fr, a_[1], a_[2]):>26s} | {desc(Fg, b_[1], b_[2]):>22s}")
if len(Sr) != len(Sg) or len(Sr) != len(words): print(f"(lệch số âm tiết: gốc {len(Sr)}, model {len(Sg)}, chữ {len(words)})")
hf = lambda y: (lambda S, f: S[(f >= 4000) & (f < 16000)].sum() / S.sum())(np.abs(np.fft.rfft(y)) ** 2, np.fft.rfftfreq(len(y), 1 / SR))
print(f"Độ sáng HF: gốc {hf(yr)*100:.2f}%  model {hf(yg)*100:.2f}%")
wm = WhisperModel("small", device="cpu", compute_type="int8")
for nm, y in (("gốc", yr), ("model", yg)):
    print(f"Whisper {nm}: " + " ".join(s.text for s in wm.transcribe(librosa.resample(y, orig_sr=SR, target_sr=16000), language="vi", beam_size=5)[0]).strip())
sf.write(os.path.join(OUT, f"{UID}_goc_cat.wav"), yr, SR); sf.write(os.path.join(OUT, f"{UID}_model.wav"), yg, SR)

fig, ax = plt.subplots(2, 1, figsize=(12, 7))
for axi, nm, y, F, S in ((ax[0], "GỐC (độ dài MFA)", yr, Fr, Sr), (ax[1], "MODEL v1.1 cfg2 (độ dài G1)", yg, Fg, Sg)):
    D = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=2048, hop_length=HOP)), ref=np.max)
    axi.imshow(D[:342], origin="lower", aspect="auto", cmap="magma", vmin=-80, extent=[0, len(y) / SR, 0, 8000])
    t = np.arange(len(F)) * HOP / SR; axi.plot(t, F * 10, color="cyan", lw=2)       # F0 ×10 cho dễ nhìn
    for w, s_ in zip(words, S):
        axi.axvline(s_[1] / 100, color="white", lw=0.6); axi.text(s_[1] / 100 + 0.005, 7300, w, color="white", fontsize=10)
    axi.set_title(nm + "  — đường xanh = cao độ ×10"); axi.set_ylabel("Hz"); axi.set_xlim(0, max(len(yr), len(yg)) / SR)
plt.tight_layout(); plt.savefig(os.path.join(OUT, f"{UID}_so_sanh.png"), dpi=100)
print(f"File: {OUT}")
