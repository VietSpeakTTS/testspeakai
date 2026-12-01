"""VietSpeak-HD — TINH CHỈNH MelHead có GAN để hết tiếng "thều thào / nhại lại".

MelHead train bằng L1 đoán phổ MỜ (chi tiết theo tần số chỉ ~1/1,8 phổ thật) -> Vocos lấp bằng tiếng hơi.
Thêm BỘ GIÁM KHẢO (discriminator 2D trên đoạn phổ mel) phân biệt phổ thật / phổ MelHead -> MelHead buộc đoán SẮC NÉT.
Loss G = L1 + w_delta·L1(delta) + w_adv·LSGAN + w_fm·khớp đặc trưng. Khởi đầu từ mel_head_f0.pt (không train lại từ đầu).

  .venv-tts\\Scripts\\python research\\vietspeak_hd\\train_mel_gan.py data\\ngochuyen [--steps 4000]
Ra: data/<giọng>/ckpt_hd/mel_head_f0_gan.pt (+ mốc mel_head_f0_gan_s<bước>_l1<..>_net<..>.pt mỗi 500 bước)
    "net" = tỉ lệ chi tiết theo tần số thật/model trên tập val (1,8 lúc đầu; càng gần 1,0 càng hết mờ).
Dùng: synth_hd.py ... --head mel_head_f0_gan.pt
"""
import argparse, glob, pathlib, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.ndimage import uniform_filter1d
LA = pathlib.Path("D:/phanmem/claude/LearningAI")
sys.path[:0] = [str(LA / "training/lpcnet"), str(LA / "tools"), str(LA / "shared"), str(pathlib.Path(__file__).parent)]
sys.stdout.reconfigure(encoding="utf-8")
from model import VietSpeakLPCNet                                     # noqa: E402
from mel_head import MelHead, f0_dac_trung                             # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("data")
ap.add_argument("--steps", type=int, default=4000); ap.add_argument("--batch", type=int, default=12)
ap.add_argument("--crop", type=int, default=128, help="số khung mỗi đoạn đưa cho giám khảo")
ap.add_argument("--lr-g", type=float, default=1e-4); ap.add_argument("--lr-d", type=float, default=2e-4)
ap.add_argument("--w-adv", type=float, default=0.1); ap.add_argument("--w-fm", type=float, default=1.0)
ap.add_argument("--w-delta", type=float, default=1.0); ap.add_argument("--p-g2", type=float, default=0.3)
ap.add_argument("--khoi-dau", default="mel_head_f0.pt"); ap.add_argument("--ra", default="mel_head_f0_gan.pt")
a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0)
D = pathlib.Path(a.data); OUT = D / "ckpt_hd"
ck = torch.load(OUT / a.khoi_dau, map_location="cpu", weights_only=False)
MU, SD, F0MU, F0SD = ck["mu"].to(dev), ck["sd"].to(dev), ck["f0_mu"], ck["f0_sd"]

# ---- dữ liệu: y hệt train_mel.py --f0 ----
vs = VietSpeakLPCNet(pitch_mode="reg"); vs.load_state_dict(torch.load(ck["bb"], map_location="cpu", weights_only=False)["model"]); vs = vs.to(dev).eval()
data = []; t0 = time.time()
with torch.no_grad():
    for f in sorted(glob.glob(str(D / "hd" / "*.npz"))):
        z = np.load(f); g = {k: torch.from_numpy(np.asarray(z[k], np.int64))[None].to(dev) for k in ("ph", "tone", "pos", "bnd", "cls", "dur75", "dur100")}
        x, _, f0g, vg = vs.backbone(g["ph"], g["tone"], g["pos"], g["bnd"], g["cls"], g["dur75"], g["dur100"])
        mel = torch.from_numpy(z["mel"].astype(np.float32)).to(dev); T = min(x.shape[2], mel.shape[1])
        y = np.load(D / "vs_feats" / pathlib.Path(f).name)
        data.append({"x": x[0, :, :T].half(), "y": ((mel[:, :T] - MU) / SD).half(), "T": T,
                     "fr": f0_dac_trung(y["logf0"], y["vuv"], T, F0MU, F0SD).to(dev),
                     "fg": f0_dac_trung(f0g[0, 0].cpu().numpy(), vg[0, 0].cpu().numpy(), T, F0MU, F0SD, dien=False).to(dev)})
rng = np.random.default_rng(20261122); perm = rng.permutation(len(data)); nv = len(data) // 20
val = [data[i] for i in perm[:nv]]; train = [data[i] for i in perm[nv:] if data[i]["T"] >= a.crop]
print(f"{len(train)} train / {len(val)} val | tính trước {time.time()-t0:.0f}s | {dev}", flush=True)


class GiamKhao(nn.Module):
    """Discriminator 2D trên đoạn phổ [B,1,100,crop]: chấm từng ô (patch) thật/giả. Trả về đặc trưng các lớp để khớp đặc trưng."""
    def __init__(self, c=32):
        super().__init__()
        ch = [1, c, 2 * c, 4 * c, 8 * c, 8 * c]
        self.lop = nn.ModuleList([nn.utils.parametrizations.spectral_norm(nn.Conv2d(ch[i], ch[i + 1], (5, 5), (2 if i < 3 else 1, 2 if i < 4 else 1), 2))
                                  for i in range(5)])
        self.ra = nn.utils.parametrizations.spectral_norm(nn.Conv2d(ch[-1], 1, 3, 1, 1))

    def forward(self, x):
        dt = []
        for l in self.lop:
            x = F.leaky_relu(l(x), 0.2); dt.append(x)
        return self.ra(x), dt


G = MelHead(ck["dim"], use_f0=True).to(dev); G.load_state_dict(ck["head"]); Dk = GiamKhao().to(dev)
oG = torch.optim.AdamW(G.parameters(), lr=a.lr_g, betas=(0.8, 0.99), weight_decay=0.01)
oD = torch.optim.AdamW(Dk.parameters(), lr=a.lr_d, betas=(0.8, 0.99))


def pad(xs, T):
    o = torch.zeros(len(xs), xs[0].shape[0], T, device=dev)
    for i, x in enumerate(xs): o[i, :, : x.shape[-1]] = x.float()
    return o


def chay(b, hoc=True):
    T = max(d["T"] for d in b); Tn = torch.tensor([d["T"] for d in b], device=dev, dtype=torch.float32)
    mk = (torch.arange(T, device=dev)[None] < Tn[:, None]).float()[:, None]
    f0 = pad([(d["fg"] if (hoc and np.random.rand() < a.p_g2) else d["fr"]) for d in b], T)
    if hoc: f0[:, 0] += torch.randn_like(f0[:, 0]) * 0.05
    p = G(pad([d["x"] for d in b], T), mk, f0); y = pad([d["y"] for d in b], T)
    l1 = (((p - y).abs() * mk).sum((1, 2)) / (100 * Tn)).mean()
    md = mk[..., 1:] * mk[..., :-1]
    ld = (((torch.diff(p, dim=2) - torch.diff(y, dim=2)).abs() * md).sum((1, 2)) / (100 * (Tn - 1))).mean()
    return p, y, Tn, l1, ld


def cat_doan(p, y, Tn):
    """Cắt CÙNG một đoạn crop khung (trong phần thật của câu) từ phổ giả và phổ thật."""
    gi, th = [], []
    for i in range(p.shape[0]):
        s = np.random.randint(0, int(Tn[i]) - a.crop + 1)
        gi.append(p[i, :, s:s + a.crop]); th.append(y[i, :, s:s + a.crop])
    return torch.stack(gi)[:, None], torch.stack(th)[:, None]


@torch.no_grad()
def danh_gia():
    G.eval(); l1s, rt, rg = [], [], []
    for i in range(0, len(val), 8):
        b = val[i:i + 8]; p, y, Tn, l1, _ = chay(b, hoc=False); l1s.append(l1.item())
        for k, d in enumerate(b):
            for m, L in ((y[k, :, :d["T"]], rt), (p[k, :, :d["T"]], rg)):
                m = m.float().cpu().numpy(); e = m.mean(0); noi = e > np.percentile(e, 30)
                L.append((m - uniform_filter1d(m, 5, axis=0))[:, noi].std(1))
    G.train(); return float(np.mean(l1s)), float((np.mean(rt, 0) / np.mean(rg, 0)).mean())


l1_0, net_0 = danh_gia(); print(f"bắt đầu: val L1 {l1_0:.4f} | tỉ lệ chi tiết thật/model {net_0:.2f} (1,0 = nét như thật)", flush=True)
t0 = time.time()
for st in range(1, a.steps + 1):
    b = [train[i] for i in np.random.randint(0, len(train), a.batch)]
    p, y, Tn, l1, ld = chay(b)
    gi, th = cat_doan(p, y, Tn)
    # --- giám khảo ---
    sr, _ = Dk(th); sf, _ = Dk(gi.detach())
    lD = ((sr - 1) ** 2).mean() + (sf ** 2).mean()
    oD.zero_grad(); lD.backward(); oD.step()
    # --- MelHead ---
    sf, df = Dk(gi); _, dr = Dk(th)
    ladv = ((sf - 1) ** 2).mean()
    lfm = sum((u - v.detach()).abs().mean() for u, v in zip(df, dr)) / len(df)
    lG = l1 + a.w_delta * ld + a.w_adv * ladv + a.w_fm * lfm
    oG.zero_grad(); lG.backward(); torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0); oG.step()
    if st % 100 == 0:
        print(f"bước {st:5d} | L1 {l1.item():.4f} adv {ladv.item():.3f} fm {lfm.item():.3f} | D {lD.item():.3f} | {(time.time()-t0)/60:.1f} phút", flush=True)
    if st % 500 == 0:
        v, net = danh_gia()
        luu = {**ck, "head": G.state_dict(), "gan_buoc": st, "val_l1": v, "net": net}
        torch.save(luu, OUT / f"mel_head_f0_gan_s{st}_l1{v:.4f}_net{net:.2f}.pt"); torch.save(luu, OUT / a.ra)
        print(f"  [lưu] bước {st} | val L1 {v:.4f} (gốc {l1_0:.4f}) | tỉ lệ chi tiết {net:.2f} (gốc {net_0:.2f})", flush=True)
print("XONG ->", OUT / a.ra)
