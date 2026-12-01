"""THÍ NGHIỆM NHỎ trước khi làm thật: nhánh nào chữa được "kéo lê / lịm dần" của MelHead VietSpeak-HD?

  .venv-tts\\Scripts\\python research\\vietspeak_hd\\thu_duoi.py --chay K|E1|E2|E3 [--steps 1000]
    K  : đối chứng — GAN chạy tiếp y như cũ
    E1 : + loss BAO NĂNG LƯỢNG (L1 trên năng lượng tổng từng khung)
    E2 : + NHÁNH NĂNG LƯỢNG theo khung (bản thử: năng lượng THẬT cả lúc train lẫn đo -> TRẦN lợi ích)
    E3 : + giám khảo chú ý CHỖ DỨT TIẾNG (50% đoạn cắt đặt quanh điểm dứt tiếng)
Khởi đầu chung: mel_head_f0_gan_s1000 (MelHead-GAN tốt nhất). Dữ liệu/seed/bước như nhau. Không ghi đè model nào.
Đo trên 154 câu VAL, ÉP nhịp + F0 thật (khung model trùng khung thật):
  trễ tắt (ms) = tại mỗi chỗ dứt tiếng của bản THẬT, model cần thêm bao nhiêu ms để tụt 25 dB so với thật  (0 = như thật)
  + L1, tỉ lệ chi tiết tần số (thật/model), độ dính khung t~t+3 (model / thật)
"""
import argparse, glob, json, pathlib, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.ndimage import uniform_filter1d
LA = pathlib.Path("D:/phanmem/claude/LearningAI")
sys.path[:0] = [str(LA / "training/lpcnet"), str(LA / "tools"), str(LA / "shared"), str(pathlib.Path(__file__).parent)]
sys.stdout.reconfigure(encoding="utf-8")
from model import VietSpeakLPCNet                                     # noqa: E402
from mel_head import MelHead, f0_dac_trung                             # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--chay", required=True, choices=["K", "E1", "E2", "E3"])
ap.add_argument("--steps", type=int, default=1000); ap.add_argument("--batch", type=int, default=12); ap.add_argument("--crop", type=int, default=128)
ap.add_argument("--w-env", type=float, default=1.0)
a = ap.parse_args(); dev = "cuda"; torch.manual_seed(0); np.random.seed(0)
D = pathlib.Path("D:/phanmem/claude/doctiengviet/data/ngochuyen"); OUT = D / "ckpt_hd" / "thu_duoi"; OUT.mkdir(exist_ok=True)
ck = torch.load(D / "ckpt_hd" / "mel_head_f0_gan_s1000_l10.1649_net1.08.pt", map_location="cpu", weights_only=False)
MU, SD = ck["mu"].to(dev), ck["sd"].to(dev)


def nang_luong(mel_log):            # mel log (chưa chuẩn hoá) [.,100,T] -> log năng lượng khung [.,T]
    return torch.logsumexp(mel_log, dim=-2)


t0 = time.time()
vs = VietSpeakLPCNet(pitch_mode="reg"); vs.load_state_dict(torch.load(ck["bb"], map_location="cpu", weights_only=False)["model"]); vs = vs.to(dev).eval()
data = []
with torch.no_grad():
    for f in sorted(glob.glob(str(D / "hd" / "*.npz"))):
        z = np.load(f); y = np.load(D / "vs_feats" / pathlib.Path(f).name)
        g = {k: torch.from_numpy(np.asarray(z[k], np.int64))[None].to(dev) for k in ("ph", "tone", "pos", "bnd", "cls", "dur75", "dur100")}
        x, *_ = vs.backbone(g["ph"], g["tone"], g["pos"], g["bnd"], g["cls"], g["dur75"], g["dur100"])
        mel = torch.from_numpy(z["mel"].astype(np.float32)).to(dev); T = min(x.shape[2], mel.shape[1])
        e = nang_luong(mel[:, :T][None])[0]; e = (e - e.mean()) / (e.std() + 1e-5)      # năng lượng THẬT chuẩn hoá theo câu
        data.append({"x": x[0, :, :T].half(), "y": ((mel[:, :T] - MU) / SD).half(), "T": T, "e": e.half(),
                     "fr": f0_dac_trung(y["logf0"], y["vuv"], T, ck["f0_mu"], ck["f0_sd"]).to(dev)})
rng = np.random.default_rng(20261122); perm = rng.permutation(len(data)); nv = len(data) // 20
val = [data[i] for i in perm[:nv]]; train = [data[i] for i in perm[nv:] if data[i]["T"] >= a.crop]
print(f"[{a.chay}] {len(train)} train / {len(val)} val | nạp {time.time()-t0:.0f}s", flush=True)


class MelHeadE(MelHead):
    """MelHead + nhánh năng lượng khung (chỉ dùng ở E2). Khởi tạo lớp chiếu = 0 -> lúc đầu y hệt MelHead gốc."""
    def __init__(self, dim):
        super().__init__(dim, use_f0=True)
        self.ep = nn.Sequential(nn.Conv1d(1, dim, 3, padding=1), nn.GELU(), nn.Conv1d(dim, dim, 1)); nn.init.zeros_(self.ep[2].weight); nn.init.zeros_(self.ep[2].bias)

    def forward(self, x, mk=None, f0=None, e=None):
        z = self.inp(x) + self.f0p(f0 if mk is None else f0 * mk)
        if e is not None: z = z + self.ep(e if mk is None else e * mk)
        for b in self.blocks:
            yy = b.norm(z.transpose(1, 2)).transpose(1, 2)
            if mk is not None: yy = yy * mk
            z = b.mlp(z + b.act(b.pw(b.dw(yy))))
        return self.out(z)


G = (MelHeadE(ck["dim"]) if a.chay == "E2" else MelHead(ck["dim"], use_f0=True)).to(dev)
G.load_state_dict(ck["head"], strict=False)


class GiamKhao(nn.Module):
    def __init__(self, c=32):
        super().__init__(); ch = [1, c, 2 * c, 4 * c, 8 * c, 8 * c]; sn = nn.utils.parametrizations.spectral_norm
        self.lop = nn.ModuleList([sn(nn.Conv2d(ch[i], ch[i + 1], (5, 5), (2 if i < 3 else 1, 2 if i < 4 else 1), 2)) for i in range(5)])
        self.ra = sn(nn.Conv2d(ch[-1], 1, 3, 1, 1))

    def forward(self, x):
        dt = []
        for l in self.lop: x = F.leaky_relu(l(x), 0.2); dt.append(x)
        return self.ra(x), dt


Dk = GiamKhao().to(dev)
oG = torch.optim.AdamW(G.parameters(), lr=1e-4, betas=(0.8, 0.99), weight_decay=0.01); oD = torch.optim.AdamW(Dk.parameters(), lr=2e-4, betas=(0.8, 0.99))


def pad(xs, T):
    o = torch.zeros(len(xs), xs[0].shape[0] if xs[0].dim() > 1 else 1, T, device=dev)
    for i, x in enumerate(xs): o[i, :, : x.shape[-1]] = x.float()
    return o


def chay(b, hoc):
    T = max(d["T"] for d in b); Tn = torch.tensor([d["T"] for d in b], device=dev, dtype=torch.float32)
    mk = (torch.arange(T, device=dev)[None] < Tn[:, None]).float()[:, None]
    f0 = pad([d["fr"] for d in b], T)
    if hoc: f0[:, 0] += torch.randn_like(f0[:, 0]) * 0.05
    kw = {"e": pad([d["e"][None] for d in b], T)} if a.chay == "E2" else {}
    p = G(pad([d["x"] for d in b], T), mk, f0, **kw); y = pad([d["y"] for d in b], T)
    l1 = (((p - y).abs() * mk).sum((1, 2)) / (100 * Tn)).mean()
    md = mk[..., 1:] * mk[..., :-1]
    ld = (((torch.diff(p, dim=2) - torch.diff(y, dim=2)).abs() * md).sum((1, 2)) / (100 * (Tn - 1))).mean()
    lenv = torch.zeros((), device=dev)
    if a.chay == "E1":
        ep = nang_luong(p * SD + MU); ey = nang_luong(y * SD + MU)
        lenv = (((ep - ey).abs() * mk[:, 0]).sum(1) / Tn).mean()
    return p, y, Tn, l1, ld, lenv


def diem_dut(y_norm, T):
    """Chỉ số khung dứt tiếng trong bản THẬT: năng lượng tụt từ mức nói xuống >20 dB trong 8 khung."""
    e = nang_luong(y_norm * SD + MU)[:T].cpu().numpy() * 20 / np.log(10)        # dB (biên độ)
    pk = np.percentile(e, 95); out = []
    for t in range(1, T - 10):
        if e[t] > pk - 18 and e[t + 1] <= pk - 18 and e[t:t + 9].min() < e[t] - 20: out.append(t)
    return out


def cat_doan(p, y, Tn, b):
    gi, th = [], []
    for i in range(p.shape[0]):
        s = None
        if a.chay == "E3" and np.random.rand() < 0.5:
            dd = diem_dut(y[i], int(Tn[i]))
            if dd: c = int(np.random.choice(dd)); s = int(np.clip(c - a.crop // 2, 0, int(Tn[i]) - a.crop))
        if s is None: s = np.random.randint(0, int(Tn[i]) - a.crop + 1)
        gi.append(p[i, :, s:s + a.crop]); th.append(y[i, :, s:s + a.crop])
    return torch.stack(gi)[:, None], torch.stack(th)[:, None]


@torch.no_grad()
def danh_gia():
    G.eval(); L1, TRE, RT, RG, DM, DT = [], [], [], [], [], []
    for i in range(0, len(val), 8):
        b = val[i:i + 8]; p, y, Tn, l1, _, _ = chay(b, False); L1.append(l1.item())
        for k, d in enumerate(b):
            T = d["T"]; pm = (p[k, :, :T] * SD + MU); ym = (y[k, :, :T] * SD + MU)
            ep = nang_luong(pm).cpu().numpy() * 20 / np.log(10); ey = nang_luong(ym).cpu().numpy() * 20 / np.log(10)
            for t in diem_dut(y[k, :, :T], T):
                def tat(e):
                    for j in range(t, min(T, t + 60)):
                        if e[j] < e[t] - 25: return j - t
                    return 60
                TRE.append((tat(ep) - tat(ey)) * 10)
            for m, R, Dn in ((ym.cpu().numpy(), RT, DT), (pm.cpu().numpy(), RG, DM)):
                ee = m.mean(0); n = ee > np.percentile(ee, 30)
                R.append((m - uniform_filter1d(m, 5, axis=0))[:, n].std(1))
                A = m[:, :-3][:, n[3:]]; B = m[:, 3:][:, n[3:]]; A = A - A.mean(0); B = B - B.mean(0)
                Dn.append(((A * B).sum(0) / np.sqrt((A * A).sum(0) * (B * B).sum(0) + 1e-9)).mean())
    G.train()
    return {"L1": float(np.mean(L1)), "tre_tat_ms": float(np.mean(TRE)), "tre_tat_trung_vi_ms": float(np.median(TRE)), "so_cho_dut": len(TRE),
            "chi_tiet": float((np.mean(RT, 0) / np.mean(RG, 0)).mean()), "dinh_model": float(np.mean(DM)), "dinh_that": float(np.mean(DT))}


def bao(st, r):
    print(f"  [{a.chay} bước {st}] trễ tắt TB {r['tre_tat_ms']:+.0f} ms (trung vị {r['tre_tat_trung_vi_ms']:+.0f}, {r['so_cho_dut']} chỗ) | L1 {r['L1']:.4f} | "
          f"chi tiết {r['chi_tiet']:.2f} | dính {r['dinh_model']:.3f}/{r['dinh_that']:.3f}", flush=True)


log = []; r = danh_gia(); bao(0, r); log.append({"buoc": 0, **r}); t1 = time.time()
for st in range(1, a.steps + 1):
    b = [train[i] for i in np.random.randint(0, len(train), a.batch)]
    p, y, Tn, l1, ld, lenv = chay(b, True)
    gi, th = cat_doan(p, y, Tn, b)
    sr, _ = Dk(th); sf, _ = Dk(gi.detach()); lD = ((sr - 1) ** 2).mean() + (sf ** 2).mean()
    oD.zero_grad(); lD.backward(); oD.step()
    sf, df = Dk(gi); _, dr = Dk(th)
    lG = l1 + ld + 0.1 * ((sf - 1) ** 2).mean() + sum((u - v.detach()).abs().mean() for u, v in zip(df, dr)) / len(df) + a.w_env * lenv
    oG.zero_grad(); lG.backward(); torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0); oG.step()
    if st % 500 == 0:
        r = danh_gia(); bao(st, r); log.append({"buoc": st, **r})
        torch.save({**ck, "head": G.state_dict(), "thu_duoi": a.chay, "buoc": st, "danh_gia": r}, OUT / f"{a.chay}_s{st}.pt")
json.dump(log, open(OUT / f"{a.chay}_log.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"[{a.chay}] XONG {(time.time()-t0)/60:.1f} phút", flush=True)
