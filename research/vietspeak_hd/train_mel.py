"""VietSpeak-HD — bước 2: đầu học sinh PHỔ MEL (100 dải, 100 khung/s) trên khung VietSpeak đóng băng.
Train theo lô trên GPU (như vietspeak_nhanh/train_gpu.py). Xong thì ghi phổ mel DỰ ĐOÁN (GTA, nhịp thật) cho mọi câu
-> dùng tinh chỉnh Vocos (bước 3).

  .venv-tts\\Scripts\\python research\\vietspeak_hd\\train_mel.py data\\ngochuyen --bb data\\ngochuyen\\ckpt_lpcnet_gpu.pt
Ra: data/<giọng>/ckpt_hd/mel_head.pt (+ G1/G2 của giọng), data/<giọng>/hd/<id>.npz thêm khoá "gta" [100,T] float16
"""
import argparse, glob, pathlib, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
LA = pathlib.Path("D:/phanmem/claude/LearningAI")
sys.path[:0] = [str(LA / "training/lpcnet"), str(LA / "tools"), str(LA / "shared")]
sys.stdout.reconfigure(encoding="utf-8")
from model import VietSpeakLPCNet, HeadBlock, IN_CH, D_HEAD, DILATIONS      # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("--bb", required=True, help="ckpt_lpcnet_*.pt của giọng (G1.dur + G2 riêng)")
ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--batch", type=int, default=16); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--dim", type=int, default=256); ap.add_argument("--w-delta", type=float, default=1.0)
ap.add_argument("--f0", action="store_true", help="nhánh cao độ riêng (B-012): train bằng F0 THẬT, 30% F0 của G2 + nhiễu")
ap.add_argument("--p-g2", type=float, default=0.3); ap.add_argument("--f0-noise", type=float, default=0.05)
a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0)
D = pathlib.Path(a.data); OUT = D / "ckpt_hd"; OUT.mkdir(exist_ok=True)


sys.path.insert(0, str(pathlib.Path(__file__).parent))
from mel_head import MelHead, f0_dac_trung                            # noqa: E402
TEN = "mel_head_f0.pt" if a.f0 else "mel_head.pt"


vs = VietSpeakLPCNet(pitch_mode="reg"); st = torch.load(a.bb, map_location="cpu", weights_only=False)
vs.load_state_dict(st["model"]); vs = vs.to(dev).eval()                 # G1 (gồm dur đã tinh chỉnh) + G2 riêng của giọng
fs = sorted(glob.glob(str(D / "hd" / "*.npz"))); data = []; t0 = time.time()
with torch.no_grad():
    for f in fs:
        z = np.load(f); g = {k: torch.from_numpy(np.asarray(z[k], np.int64))[None].to(dev) for k in ("ph", "tone", "pos", "bnd", "cls", "dur75", "dur100")}
        x, _, f0g, vg = vs.backbone(g["ph"], g["tone"], g["pos"], g["bnd"], g["cls"], g["dur75"], g["dur100"])
        mel = torch.from_numpy(z["mel"].astype(np.float32)).to(dev); T = min(x.shape[2], mel.shape[1])
        it = {"f": f, "x": x[0, :, :T].half(), "mel": mel[:, :T], "T": T}
        if a.f0:
            y = np.load(D / "vs_feats" / pathlib.Path(f).name); it["lf"] = y["logf0"]; it["vuv"] = y["vuv"]
            it["g2"] = (f0g[0, 0].cpu().numpy(), vg[0, 0].cpu().numpy())
        data.append(it)
allm = torch.cat([d["mel"] for d in data], 1); MU, SD = allm.mean(1, keepdim=True), allm.std(1, keepdim=True).clamp_min(1e-3)
for d in data: d["y"] = ((d["mel"] - MU) / SD).half()
F0MU = F0SD = None
if a.f0:                                                               # thống kê logF0 hữu thanh của giọng
    allf = np.concatenate([d["lf"][d["vuv"] > 0.5] for d in data]); F0MU, F0SD = float(allf.mean()), float(allf.std())
    for d in data:
        d["fr"] = f0_dac_trung(d["lf"], d["vuv"], d["T"], F0MU, F0SD).to(dev)                       # F0 thật
        d["fg"] = f0_dac_trung(d["g2"][0], d["g2"][1], d["T"], F0MU, F0SD, dien=False).to(dev)      # F0 của G2
    print(f"logF0 giọng: mu {F0MU:.3f} sd {F0SD:.3f}", flush=True)
TRAIN_MODE = [True]
rng = np.random.default_rng(20261122); perm = rng.permutation(len(data)); nv = len(data) // 20
val = [data[i] for i in perm[:nv]]; train = [data[i] for i in perm[nv:]]
print(f"{len(train)} train / {len(val)} val | tính trước {time.time()-t0:.0f}s | {dev}", flush=True)
head = MelHead(a.dim, use_f0=a.f0).to(dev); print(f"MelHead {sum(p.numel() for p in head.parameters())/1e6:.2f}M tham số", flush=True)


def pad(xs, T):
    o = torch.zeros(len(xs), xs[0].shape[0], T, device=dev)
    for i, x in enumerate(xs): o[i, :, : x.shape[-1]] = x.float()
    return o


def loss_lo(b):
    T = max(d["T"] for d in b); Tn = torch.tensor([d["T"] for d in b], device=dev, dtype=torch.float32)
    mk = (torch.arange(T, device=dev)[None] < Tn[:, None]).float()[:, None]
    f0 = None
    if a.f0:
        f0 = pad([(d["fg"] if (TRAIN_MODE[0] and np.random.rand() < a.p_g2) else d["fr"]) for d in b], T)
        if TRAIN_MODE[0] and a.f0_noise > 0: f0[:, 0] += torch.randn_like(f0[:, 0]) * a.f0_noise
    p = head(pad([d["x"] for d in b], T), mk, f0); y = pad([d["y"] for d in b], T)
    l1 = ((p - y).abs() * mk).sum((1, 2)) / (100 * Tn)
    md = mk[..., 1:] * mk[..., :-1]
    ld = ((torch.diff(p, dim=2) - torch.diff(y, dim=2)).abs() * md).sum((1, 2)) / (100 * (Tn - 1))
    return (l1 + a.w_delta * ld).mean(), l1.mean().item()


def lo(pool, shuffle, r=None):
    idx = sorted(range(len(pool)), key=lambda i: pool[i]["T"] + (r.random() * 30 if shuffle else 0))
    bs = [idx[i:i + a.batch] for i in range(0, len(idx), a.batch)]
    if shuffle: r.shuffle(bs)
    return [[pool[i] for i in b] for b in bs]


opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * -(-len(train) // a.batch), pct_start=0.05)
best = 1e9; t0 = time.time()
for ep in range(1, a.epochs + 1):
    head.train()
    for b in lo(train, True, np.random.default_rng(ep)):
        l, _ = loss_lo(b); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step(); sched.step()
    head.eval(); TRAIN_MODE[0] = False
    with torch.no_grad(): v = np.mean([loss_lo(b)[1] for b in lo(val, False)])
    TRAIN_MODE[0] = True
    if v < best:
        best = v; torch.save({"head": head.state_dict(), "mu": MU.cpu(), "sd": SD.cpu(), "dim": a.dim, "bb": str(a.bb), "epoch": ep,
                                      "use_f0": a.f0, "f0_mu": F0MU, "f0_sd": F0SD}, OUT / TEN)
    if ep % 5 == 0 or ep == 1: print(f"vòng {ep:3d} val L1 (mel chuẩn hoá) {v:.4f} (tốt nhất {best:.4f}) {(time.time()-t0)/60:.1f} phút", flush=True)
if a.f0:                                                               # GTA từ MelHead CÓ nhánh F0 + F0 THẬT -> Vocos khớp phổ lúc đọc
    ck = torch.load(OUT / TEN, weights_only=False); head.load_state_dict(ck["head"]); head.eval()
    with torch.no_grad():
        for d in data:
            g = (head(d["x"][None].float(), None, d["fr"][None])[0] * SD + MU).cpu().numpy().astype(np.float16)
            z = dict(np.load(d["f"]))
            if "gta" in z and "gta_khong_f0" not in z: z["gta_khong_f0"] = z["gta"]          # giữ bản cũ (Vocos đã train trên nó)
            z["gta"] = g; np.savez(d["f"], **z)
    print(f"XONG (nhánh F0): val tốt nhất {best:.4f} (vòng {ck['epoch']}) -> {OUT/TEN}; đã ghi GTA (F0 thật) cho {len(data)} câu"); sys.exit(0)
# GTA: phổ mel dự đoán trên nhịp thật, cho mọi câu -> tinh chỉnh Vocos
ck = torch.load(OUT / "mel_head.pt", weights_only=False); head.load_state_dict(ck["head"]); head.eval()
with torch.no_grad():
    for d in data:
        g = (head(d["x"][None].float())[0] * SD + MU).cpu().numpy().astype(np.float16)
        z = dict(np.load(d["f"])); z["gta"] = g; np.savez(d["f"], **z)
print(f"XONG: val tốt nhất {best:.4f} (vòng {ck['epoch']}); đã ghi GTA cho {len(data)} câu -> {OUT/'mel_head.pt'}")
