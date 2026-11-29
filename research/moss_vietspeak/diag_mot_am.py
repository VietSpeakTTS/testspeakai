"""So sánh MỘT âm tiết: bản gốc vs MOSS khứ hồi (trần codec) vs model tái tạo (cùng độ dài MFA -> khớp từng 10 ms).

  .venv-tts\\Scripts\\python research\\moss_vietspeak\\diag_mot_am.py data\\nho_ngot_ngao --uid 1 --ph d
Ra out_v1/so_sanh_am/: 1_goc.wav 2_codec.wav 3_model.wav, ghep.wav (gốc→codec→model, lặp 2 lần), pho.png, số đo.
"""
import argparse, os, sys
import numpy as np, soundfile as sf, torch, librosa
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from synth_v1 import ReaderV1, RATIO, fit_frames               # noqa: E402
from train_utils import codes_to_lat                          # noqa: E402
from vietspeak.frontend.phonemizer import phoneme_set as ps   # noqa: E402
import audio_core as ac                                       # noqa: E402
sys.stdout.reconfigure(encoding="utf-8")

ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("--uid", default="1")
ap.add_argument("--ph", default="d", help="âm vị cần soi (d = đ); lấy cả âm tiết chứa nó")
ap.add_argument("--ck", default="ckpt_v1_cfg/step20000.pt"); ap.add_argument("--cfg", type=float, default=2.0)
a = ap.parse_args()
OUT = os.path.join(HERE, "out_v1", "so_sanh_am"); os.makedirs(OUT, exist_ok=True)
SR, HOP = 48000, 480                                          # 10 ms/khung
r = ReaderV1(os.path.join(a.data, a.ck))


def real48(uid):                     # y hệt prep_v1: cắt + khuếch đại như VietSpeak
    x, sr = sf.read(os.path.join(a.data, "raw", uid + ".wav"), dtype="float32", always_2d=True); x = x[:, 0]
    x24 = ac.resample_fft(x, sr, ac.SR); s_, e_ = ac.speech_span(x24); pad = int(0.1 * ac.SR)
    s0, e0 = max(0, s_ - pad), min(len(x24), e_ + pad); seg = x24[s0:e0]
    g = float(np.dot(ac.apply_gain(seg, -23.0), seg) / max(np.dot(seg, seg), 1e-12))
    return x[int(s0 * 2): int(e0 * 2)] * g


@torch.no_grad()
def dec(zn):
    s = (zn[0] * r.std + r.mean).T[None]
    y = r.moss.quantizer.output_proj(s).float(); L = torch.tensor([y.shape[-1]], device="cuda")
    for m in r.moss.decoder: y, L = m(y, L)
    y, L = r.moss._restore_channels_from_codec(y, L); return y[0].mean(0).cpu().numpy()


z = np.load(os.path.join(a.data, "v1", a.uid + ".npz"))
t = lambda k: torch.from_numpy(np.asarray(z[k], np.int64))[None].cuda()
d100 = np.asarray(z["dur100"]); b = np.concatenate([[0], np.cumsum(d100)])
with torch.no_grad():
    x, *_ = r.vs.backbone(t("ph"), t("tone"), t("pos"), t("bnd"), t("cls"), t("dur75"), torch.from_numpy(d100).cuda()[None])
    T12 = -(-x.shape[-1] // RATIO); torch.manual_seed(0)
    gen = dec(r.head.generate(fit_frames(x.transpose(1, 2), T12), steps=8, temp=0.8, cfg=a.cfg))
rt = dec(((codes_to_lat(z["codes"]) - r.mean) / r.std)[None])
ys = [real48(a.uid), rt, gen]
n = min(len(y) for y in ys); ys = [y[:n] for y in ys]

# âm tiết chứa âm vị cần soi: từ chỗ bnd>=1 trước nó tới trước chỗ bnd>=1 kế tiếp
ph = [ps.PHONEMES[p] for p in z["ph"]]; bnd = list(z["bnd"])
i = ph.index(a.ph); s_i = i
while s_i > 0 and bnd[s_i] == 0: s_i -= 1
e_i = i + 1
while e_i < len(ph) and bnd[e_i] == 0: e_i += 1
pad = 3                                                       # 30 ms đệm hai bên
fs, fe = max(0, int(b[s_i]) - pad), int(b[e_i]) + pad
seg = [y[fs * HOP: fe * HOP] for y in ys]
words = str(z["text"]).split()
print(f"Câu: {z['text']}\nÂm tiết soi: {' '.join(ph[s_i:e_i])}  (khung {b[s_i]}–{b[e_i]}, {(b[e_i]-b[s_i])*10} ms)")

names = ["1_goc", "2_codec", "3_model"]
for nm, y in zip(names, seg):
    sf.write(os.path.join(OUT, nm + ".wav"), y, SR)
gap = np.zeros(int(0.4 * SR), np.float32)
sf.write(os.path.join(OUT, "ghep.wav"), np.concatenate([p for _ in range(2) for y in seg for p in (y, gap)]), SR)

# ---- số đo từng âm vị trong âm tiết ----
mel = lambda y: np.log(librosa.feature.melspectrogram(y=y, sr=SR, n_fft=2048, hop_length=HOP, n_mels=80) + 1e-5)
M = [mel(y) for y in ys]; T = min(m.shape[1] for m in M); M = [m[:, :T] for m in M]
def hf(y):
    S = np.abs(np.fft.rfft(y)) ** 2; f = np.fft.rfftfreq(len(y), 1 / SR)
    return S[(f >= 4000) & (f < 16000)].sum() / max(S.sum(), 1e-12)
def f0(y):
    f, v, _ = librosa.pyin(y, fmin=70, fmax=500, sr=SR, frame_length=2048, hop_length=HOP)
    return np.nanmean(f) if np.any(v) else float("nan")
print(f"\n{'âm vị':6s} {'ms':>4s} | {'năng lượng dB (gốc/codec/model)':>32s} | {'HF% (gốc/codec/model)':>24s} | {'sai mel codec':>13s} {'model':>6s}")
for k in range(s_i, e_i):
    s0, e0 = int(b[k]), int(b[k + 1]); pieces = [y[s0 * HOP: e0 * HOP] for y in ys]
    db = [10 * np.log10(np.mean(p ** 2) + 1e-10) for p in pieces]; h = [hf(p) * 100 for p in pieces]
    ec = np.abs(M[1][:, s0:e0] - M[0][:, s0:e0]).mean(); em = np.abs(M[2][:, s0:e0] - M[0][:, s0:e0]).mean()
    print(f"{ph[k]:6s} {(e0-s0)*10:4d} | {db[0]:9.1f} {db[1]:9.1f} {db[2]:9.1f}      | {h[0]:7.2f} {h[1]:7.2f} {h[2]:7.2f} | {ec:13.3f} {em:6.3f}")
print("cao độ TB (Hz) gốc/codec/model: " + " / ".join(f"{f0(p):.0f}" for p in seg))

# ---- ảnh phổ 3 tầng, vạch ranh giới âm vị ----
fig, ax = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
for axi, nm, y in zip(ax, ["GỐC", "MOSS khứ hồi (trần codec)", f"MODEL v1.1 (cfg {a.cfg})"], seg):
    S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=2048, hop_length=120)), ref=1.0)
    axi.imshow(S[:683], origin="lower", aspect="auto", cmap="magma", vmin=-80, vmax=10,
               extent=[0, len(y) / SR * 1000, 0, 16])
    for k in range(s_i, e_i + 1):
        xm = (b[k] - fs) * 10; axi.axvline(xm, color="cyan", lw=0.8)
        if k < e_i: axi.text(xm + 2, 14.5, ph[k], color="cyan", fontsize=11)
    axi.set_title(nm, fontsize=10); axi.set_ylabel("kHz")
ax[-1].set_xlabel("ms")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "pho.png"), dpi=110)
print(f"\nFile: {OUT}")
