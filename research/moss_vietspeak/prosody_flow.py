"""Bộ sinh NGỮ ĐIỆU kiểu flow matching — thay phần hồi quy L1 (lấy trung bình -> phẳng) của G1.dur và G2.

  DurFlow : âm vị -> log(dur75+1) mỗi âm vị           (chuỗi N âm vị)
  F0Flow  : âm vị dàn theo độ dài -> logF0 chuẩn hoá   (chuỗi T75 khung, 13,3 ms)
Điều kiện: đặc trưng G1 (h 192 + năng lượng 1 + thanh điệu 16 = 209 kênh, đóng băng) + vị trí trong âm vị.
Sinh từ nhiễu (Euler, CFG với điều kiện rỗng) => chọn MỘT cách đọc cụ thể thay vì trung bình.

Train:  .venv-tts\\Scripts\\python research\\moss_vietspeak\\prosody_flow.py data\\nho_ngot_ngao --steps 12000
Lưu:    data/<giọng>/prosody/{dur_flow,f0_flow}.pt
"""
import argparse, glob, math, os, random, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from model_v1 import AdaBlock, sinus   # noqa: E402

PH_CH = 209


def g1_feats(vs, ph, tone, pos, bnd, cls, stress=None):
    """-> [B, N, 209] đặc trưng âm vị từ G1 (đóng băng); stress [N] (0/1/2, stress_vi) -> thêm 3 kênh one-hot = 212."""
    h, _, en, tc = vs.g1(ph, tone, pos, bnd, cls)
    f = torch.cat([h, en, tc], 1).transpose(1, 2)
    if stress is not None:
        f = torch.cat([f, F.one_hot(torch.as_tensor(stress, device=f.device).long(), 3)[None].float()], -1)
    return f


def expand(feat, dur):
    """feat [1,N,C], dur [N] (khung 75/s) -> [1,T,C] + vị trí tương đối trong âm vị [1,T,2]."""
    idx = torch.repeat_interleave(torch.arange(len(dur), device=feat.device), dur)
    starts = torch.cumsum(dur, 0) - dur
    k = torch.arange(len(idx), device=feat.device) - starts[idx]
    L = dur[idx].float()
    rel = torch.stack([(k.float() + 0.5) / L, torch.log(L) / 3], -1)
    return feat[:, idx], rel[None]


class FlowNet(nn.Module):
    """Mạng ước lượng vận tốc dùng chung cho cả DurFlow (dim=1) và F0Flow (dim=1)."""

    def __init__(self, cond_ch, dim=1, d=192, layers=4, heads=4, drop=0.1):
        super().__init__()
        self.dim = dim
        self.cond = nn.Sequential(nn.Linear(cond_ch, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, d))
        self.inp = nn.Linear(dim, d)
        self.t_emb = nn.Sequential(nn.Linear(128, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([AdaBlock(d, heads) for _ in range(layers)])
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, dim))
        nn.init.zeros_(self.out[1].weight); nn.init.zeros_(self.out[1].bias)
        self.null = nn.Parameter(torch.zeros(1, 1, d))

    def forward(self, xt, t, c, pad):
        x = self.inp(xt) + c + sinus(torch.arange(xt.shape[1], device=xt.device), c.shape[-1])[None]
        te = self.t_emb(sinus(t * 1000, 128))[:, None]
        for b in self.blocks:
            x = b(x, te, pad)
        return self.out(x)

    def loss(self, cond, y, pad, p_uncond=0.1):
        B = y.shape[0]; c = self.cond(cond)
        drop = (torch.rand(B, device=y.device) < p_uncond)[:, None, None]
        c = torch.where(drop, self.null.expand_as(c), c)
        t = torch.sigmoid(torch.randn(B, device=y.device)); tt = t[:, None, None]
        x0 = torch.randn_like(y); xt = (1 - tt) * x0 + tt * y
        m = (~pad)[..., None].float()
        return (((self.forward(xt, t, c, pad) - (y - x0)) ** 2) * m).sum() / (m.sum() * self.dim)

    @torch.no_grad()
    def sample(self, cond, steps=10, temp=1.0, cfg=1.5):
        B, T, _ = cond.shape; pad = torch.zeros(B, T, dtype=torch.bool, device=cond.device)
        c = self.cond(cond); cc = torch.cat([c, self.null.expand_as(c)]); pp = pad.repeat(2, 1)
        x = torch.randn(B, T, self.dim, device=cond.device) * temp
        for k in range(steps):
            t = torch.full((2 * B,), k / steps, device=cond.device)
            vc, vu = self.forward(x.repeat(2, 1, 1), t, cc, pp).chunk(2)
            x = x + (vu + cfg * (vc - vu)) / steps
        return x


class Prosody:
    """Dùng lúc đọc: sinh dur75 và logF0 (log Hz) cho một câu."""

    def __init__(self, folder, dev="cuda"):
        a = torch.load(os.path.join(folder, "dur_flow.pt"), map_location=dev, weights_only=False)
        b = torch.load(os.path.join(folder, "f0_flow.pt"), map_location=dev, weights_only=False)
        self.ch = a.get("ph_ch", PH_CH); self.use_stress = self.ch > PH_CH
        self.dur = FlowNet(self.ch).to(dev).eval(); self.dur.load_state_dict(a["net"]); self.dm, self.ds = a["mu"], a["sd"]
        self.f0 = FlowNet(self.ch + 3).to(dev).eval(); self.f0.load_state_dict(b["net"]); self.fm, self.fs = b["mu"], b["sd"]

    @torch.no_grad()
    def __call__(self, feat, durs_in=None, temp=0.8, cfg=1.5, steps=10, speed=1.0, f0_scale=1.0):
        """feat [1,N,209]. -> (dur75 LongTensor [N], logF0 numpy [T75])"""
        if durs_in is None:
            ld = self.dur.sample(feat, steps, temp, cfg)[0, :, 0] * self.ds + self.dm
            dur = ((torch.exp(ld) - 1) / speed).round().long().clamp_min(2)
        else:
            dur = durs_in
        fe, rel = expand(feat, dur)
        pos = (torch.arange(fe.shape[1], device=fe.device).float() / max(fe.shape[1], 1))[None, :, None]
        z = self.f0.sample(torch.cat([fe, rel, pos], -1), steps, temp, cfg)[0, :, 0]
        z = (z - z.mean()) * f0_scale + z.mean()
        return dur, (z * self.fs + self.fm).cpu().numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--bs", type=int, default=24); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--stress", action="store_true", help="thêm dấu nhấn/nhẹ sea-g2p (L-016)"); ap.add_argument("--out", default="prosody")
    ap.add_argument("--only", choices=["dur_flow", "f0_flow"], default=None); ap.add_argument("--eval", type=int, default=500)
    a = ap.parse_args(); dev = "cuda"; torch.manual_seed(0); random.seed(0)
    from model_v1 import VietSpeakLPCNet, load_backbone_safe, VS
    vs = VietSpeakLPCNet(); load_backbone_safe(vs, VS / "training" / "ckpt_D.pt"); vs = vs.to(dev).eval()
    OUT = os.path.join(a.data, a.out); os.makedirs(OUT, exist_ok=True)
    CH = PH_CH + 3 if a.stress else PH_CH
    if a.stress:
        from stress_vi import phone_stress
        from vietspeak.frontend.normalizer.normalizer import Normalizer
        from vietspeak.frontend.phonemizer import phoneme_set as ps
        vnorm = Normalizer()
    items = []
    for f in sorted(glob.glob(os.path.join(a.data, "v1", "*.npz"))):
        z = np.load(f); uid = os.path.basename(f)[:-4]; y = np.load(os.path.join(a.data, "vs_feats", uid + ".npz"))
        dur = np.asarray(z["dur75"], np.int64)
        if len(y["logf0"]) != dur.sum() or (y["vuv"] > 0.5).sum() < 5: continue
        t = lambda k: torch.from_numpy(np.asarray(z[k], np.int64))[None].to(dev)
        st = phone_stress([ps.PHONEMES[p] for p in z["ph"]], list(z["bnd"]), [w.text for w in vnorm.normalize(str(z["text"]))]) if a.stress else None
        with torch.no_grad(): feat = g1_feats(vs, t("ph"), t("tone"), t("pos"), t("bnd"), t("cls"), st)[0]
        lf = y["logf0"].astype(np.float64); on = y["vuv"] > 0.5; i = np.arange(len(lf)); lf = np.interp(i, i[on], lf[on])
        items.append({"feat": feat.half(), "ld": torch.log(torch.from_numpy(dur).float() + 1).to(dev),
                      "dur": torch.from_numpy(dur).to(dev), "lf": torch.from_numpy(lf).float().to(dev)})
    ld_all = torch.cat([it["ld"] for it in items]); lf_all = torch.cat([it["lf"] for it in items])
    dm, ds, fm, fs = ld_all.mean().item(), ld_all.std().item(), lf_all.mean().item(), lf_all.std().item()
    random.shuffle(items); val, train = items[:60], items[60:]
    print(f"{len(items)} câu | log-dur mu {dm:.3f} sd {ds:.3f} | logF0 mu {fm:.3f} sd {fs:.3f}", flush=True)

    def batch_dur(b):
        N = max(len(it["ld"]) for it in b); C = torch.zeros(len(b), N, CH, device=dev); Y = torch.zeros(len(b), N, 1, device=dev)
        P = torch.ones(len(b), N, dtype=torch.bool, device=dev)
        for i, it in enumerate(b):
            n = len(it["ld"]); C[i, :n] = it["feat"].float(); Y[i, :n, 0] = (it["ld"] - dm) / ds; P[i, :n] = False
        return C, Y, P

    def batch_f0(b):
        fe = []
        for it in b:
            e, rel = expand(it["feat"][None].float(), it["dur"]); T = e.shape[1]
            pos = (torch.arange(T, device=dev).float() / T)[None, :, None]
            fe.append((torch.cat([e, rel, pos], -1)[0], (it["lf"] - fm) / fs))
        T = max(len(y) for _, y in fe); C = torch.zeros(len(b), T, CH + 3, device=dev); Y = torch.zeros(len(b), T, 1, device=dev)
        P = torch.ones(len(b), T, dtype=torch.bool, device=dev)
        for i, (c, y) in enumerate(fe):
            C[i, :len(y)] = c; Y[i, :len(y), 0] = y; P[i, :len(y)] = False
        return C, Y, P

    for name, net, mk, mu, sd in (("dur_flow", FlowNet(CH), batch_dur, dm, ds), ("f0_flow", FlowNet(CH + 3), batch_f0, fm, fs)):
        if a.only and name != a.only: continue
        net = net.to(dev); best = 1e9; opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 500) * max(0.05, 1 - s / a.steps)); t0 = time.time(); acc = 0
        for step in range(1, a.steps + 1):
            loss = net.loss(*mk(random.sample(train, a.bs)))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step(); acc += loss.item()
            if step % a.eval == 0:                    # val trung bình 4 lần nhiễu/t khác nhau cho ổn định; GIỮ BẢN TỐT NHẤT (B-013)
                net.eval(); vl = []
                with torch.no_grad():
                    for sd_ in range(4):
                        torch.manual_seed(sd_); vl += [net.loss(*mk(val[i:i + 20]), p_uncond=0).item() for i in range(0, 60, 20)]
                vl = float(np.mean(vl)); net.train(); torch.manual_seed(step)
                mark = ""
                if vl < best:
                    best = vl; mark = " *"; torch.save({"net": net.state_dict(), "mu": mu, "sd": sd, "step": step, "val": vl, "ph_ch": CH}, os.path.join(OUT, name + ".pt"))
                print(f"{name} bước {step} loss {acc/a.eval:.3f} val {vl:.3f}{mark} {time.time()-t0:.0f}s", flush=True); acc = 0
    print("XONG")


if __name__ == "__main__":
    main()
