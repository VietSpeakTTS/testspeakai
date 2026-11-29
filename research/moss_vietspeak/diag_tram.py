"""Đo âm TRẦM/ẤM: phổ trung bình dài hạn (LTAS) theo dải tần — gốc vs codec vs model (cùng độ dài MFA).
  .venv-tts\Scripts\python research\moss_vietspeak\diag_tram.py data\nho_ngot_ngao <ckpt> [n]
In chênh dB từng dải so với gốc + lưu đường cong chênh (dùng làm EQ bù) vào out_v1/tram_eq.npy
"""
import os, sys, glob
import numpy as np, soundfile as sf, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from synth_v1 import ReaderV1, RATIO, fit_frames, f0_feat     # noqa: E402
from train_utils import codes_to_lat                          # noqa: E402
import audio_core as ac                                       # noqa: E402
sys.stdout.reconfigure(encoding="utf-8")
DATA, CK = sys.argv[1], sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 15; SR = 48000
r = ReaderV1(os.path.join(DATA, CK))

def real48(uid):
    x, sr = sf.read(os.path.join(DATA, "raw", uid + ".wav"), dtype="float32", always_2d=True); x = x[:, 0]
    x24 = ac.resample_fft(x, sr, ac.SR); s_, e_ = ac.speech_span(x24); pad = int(0.1 * ac.SR)
    s0, e0 = max(0, s_ - pad), min(len(x24), e_ + pad); seg = x24[s0:e0]
    g = float(np.dot(ac.apply_gain(seg, -23.0), seg) / max(np.dot(seg, seg), 1e-12))
    return x[int(s0 * 2): int(e0 * 2)] * g

@torch.no_grad()
def dec(s):
    a = r.moss.quantizer.output_proj(s).float(); L = torch.tensor([a.shape[-1]], device="cuda")
    for m in r.moss.decoder: a, L = m(a, L)
    a, L = r.moss._restore_channels_from_codec(a, L); return a[0].mean(0).cpu().numpy()

def ltas(y, n=4096):                 # công suất TB mỗi bin, chỉ khung có tiếng
    fr = np.lib.stride_tricks.sliding_window_view(y, n)[:: n // 2] * np.hanning(n)
    P = np.abs(np.fft.rfft(fr, axis=1)) ** 2; e = P.sum(1); P = P[e > e.max() * 1e-3]
    return P.mean(0)

acc = {k: 0 for k in ("gốc", "codec", "model")}
for f in sorted(glob.glob(os.path.join(DATA, "v1", "*.npz")))[5::211][:N]:
    z = np.load(f); uid = os.path.basename(f)[:-4]
    t = lambda k: torch.from_numpy(np.asarray(z[k], np.int64))[None].cuda()
    with torch.no_grad():
        x, _, f0, vuv = r.vs.backbone(t("ph"), t("tone"), t("pos"), t("bnd"), t("cls"), t("dur75"), t("dur100"))
        T12 = -(-x.shape[-1] // RATIO); F0 = None
        if r.use_f0: F0 = f0_feat(f0[0, 0].cpu().numpy(), vuv[0, 0].cpu().numpy(), x.shape[-1], T12, r.f0_mu, r.f0_sd, fill=False).cuda()
        torch.manual_seed(0); zz = r.head.generate(fit_frames(x.transpose(1, 2), T12), cfg=2.0, f0=F0)
        g = dec((zz[0] * r.std + r.mean).T[None])
    c = dec(codes_to_lat(z["codes"]).T[None]); y = real48(uid); n = min(len(y), len(c), len(g))
    for k, v in zip(acc, (y, c, g)): acc[k] = acc[k] + ltas(v[:n])
fq = np.fft.rfftfreq(4096, 1 / SR)
ref = acc["gốc"]; tot = lambda P: P[(fq >= 60) & (fq < 16000)].sum()
BANDS = [("trầm 60–200", 60, 200), ("ấm 200–500", 200, 500), ("thân 500–1k", 500, 1000), ("1–2k", 1000, 2000),
         ("2–4k", 2000, 4000), ("sáng 4–8k", 4000, 8000), ("8–16k", 8000, 16000)]
print(f"{N} câu. Chênh năng lượng so với GỐC (dB, đã cân tổng âm lượng; âm = thiếu)\n{'dải (Hz)':14s} {'codec':>7s} {'model':>7s}")
for nm, lo, hi in BANDS:
    m = (fq >= lo) & (fq < hi)
    d = [10 * np.log10((acc[k][m].sum() / tot(acc[k])) / (ref[m].sum() / tot(ref))) for k in ("codec", "model")]
    print(f"{nm:14s} {d[0]:+7.1f} {d[1]:+7.1f}")
eq = 10 * np.log10((ref / tot(ref) + 1e-20) / (acc["model"] / tot(acc["model"]) + 1e-20))
np.save(os.path.join(HERE, "out_v1", "tram_eq.npy"), np.stack([fq, eq]))
