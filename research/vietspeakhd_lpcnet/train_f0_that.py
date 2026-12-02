"""Tinh chỉnh đầu LPCNet cho VietSpeakHD-LPCNet: dạy đầu NGHE THEO F0 đầu vào (để F0 flow điều khiển cao độ).

Đầu gốc (train_gpu.py) học với kênh F0 = dự đoán của G2 -> đầu tự đoán chu kỳ, gần như bỏ qua F0 vào
-> bản A (flow F0 vào) giữ cao độ phẳng của đầu. Ở đây: mỗi câu, xác suất --p-that thay kênh F0 bằng
F0 THẬT (từ chu kỳ của chính câu, nội suy qua đoạn vô thanh, cùng thang log Hz × 0,2) + nhiễu nhỏ.
Dùng lại cách train THEO LÔ GPU của research/vietspeak_nhanh/train_gpu.py (tính trước phần đóng băng).

  .venv-tts/Scripts/python -u research/vietspeakhd_lpcnet/train_f0_that.py data/ngochuyen --epochs 30
Ra: data/<giọng>/ckpt_lpcnet_f0.pt (cùng định dạng ckpt_lpcnet_gpu.pt -> synth_hd_lpc.py --head-lpc).
"""
import argparse, pathlib, sys, time
import numpy as np, torch, torch.nn.functional as F

LA = pathlib.Path("D:/phanmem/claude/LearningAI")
for p in ["training/lpcnet", "tools", "shared"]:
    sys.path.insert(0, str(LA / p))
sys.stdout.reconfigure(encoding="utf-8")
from train import load_all, VOICED_CORR                               # noqa: E402
from model import VietSpeakLPCNet                                     # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("giong"); ap.add_argument("--init", default=None, help="mặc định <giong>/ckpt_lpcnet_gpu.pt")
ap.add_argument("--out", default=None); ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--batch", type=int, default=16); ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--p-that", type=float, default=0.7); ap.add_argument("--nhieu", type=float, default=0.02, help="nhiễu log F0")
ap.add_argument("--w-pitch", type=float, default=2.0)
ap.add_argument("--S", type=float, default=10.0, help="phóng kênh F0: vào = 0,2*S*(logF0 - C), trọng số chia S (tương đương lúc đầu)")
a = ap.parse_args()
G = pathlib.Path(a.giong); init = pathlib.Path(a.init or G / "ckpt_lpcnet_gpu.pt"); out = pathlib.Path(a.out or G / "ckpt_lpcnet_f0.pt")
dev = "cuda"; torch.manual_seed(0)

ck = torch.load(init, map_location="cpu", weights_only=False)
m = VietSpeakLPCNet(pitch_mode=ck.get("pitch_mode", "reg")); m.load_state_dict(ck["model"])
for p in m.parameters(): p.requires_grad = False
for p in m.head.parameters(): p.requires_grad = True
m = m.to(dev)
mean, std = ck["ceps_mean"], ck["ceps_std"]

data = load_all((G / "lpcnet").resolve())
n_val = int(len(data) * 0.1); order = np.random.default_rng(20261122).permutation(len(data)); vset = set(order[:n_val].tolist())
val = [d for i, d in enumerate(data) if i in vset]; train = [d for i, d in enumerate(data) if i not in vset]


def f0_that(period, corr):
    """chu kỳ (mẫu @16 kHz) -> log Hz liên tục (nội suy qua vô thanh)."""
    lf = np.log(16000.0 / np.clip(period, 32, 256)); v = (corr + 0.5) >= VOICED_CORR
    if v.sum() < 3:
        return None
    i = np.arange(len(lf)); return np.interp(i, i[v], lf[v]).astype(np.float32)


t0 = time.time(); bo = 0
with torch.no_grad():
    for d in data:
        g = {k: d[k].to(dev) for k in ["ph", "tone", "pos", "bnd", "cls", "dur75", "dur100"]}
        x, _, _, _ = m.backbone(g["ph"], g["tone"], g["pos"], g["bnd"], g["cls"], g["dur75"], g["dur100"])
        T = min(x.shape[2], d["ceps"].shape[2])
        d["x"] = x[0, :, :T].half(); d["T"] = T
        d["tgt_c"] = ((d["ceps"][0, :, :T] - torch.as_tensor(mean)[:, None]) / torch.as_tensor(std).clamp_min(1e-3)[:, None]).float().to(dev)
        d["tp"] = d["period"][0, :, :T].to(dev); d["tr"] = d["corr"][0, :, :T].to(dev)
        lf = f0_that(d["period"][0, 0, :T].numpy(), d["corr"][0, 0, :T].numpy())
        d["lf"] = None if lf is None else torch.from_numpy(lf).to(dev)
        bo += lf is None
KF = data[0]["x"].shape[0] - 4                                         # kênh f0*0.2 (xem model.backbone)
g2_mean = float(np.mean([float(d["x"][KF].float().mean()) for d in train])) / 0.2
that_mean = float(np.mean([float(d["lf"].mean()) for d in train if d["lf"] is not None]))
C = round(that_mean, 3); S = a.S
with torch.no_grad():                                                 # đổi tham số tương đương: W*0,2*lf = W*0,2*C + (W/S)*u
    W = m.head.inp.weight; m.head.inp.bias += W[:, KF, 0] * 0.2 * C; W[:, KF, 0] /= S
    for d in data:
        x = d["x"].float(); x[KF] = S * (x[KF] - 0.2 * C); d["x"] = x.half()
print(f"train {len(train)} | val {len(val)} | tính trước {time.time()-t0:.0f}s | không F0: {bo} | "
      f"log F0 G2 {g2_mean:.3f} ({np.exp(g2_mean):.0f} Hz) / thật {that_mean:.3f} ({np.exp(that_mean):.0f} Hz)", flush=True)


def head_masked(head, x, mk):
    z = head.inp(x)
    for b in head.blocks:
        y = b.norm(z.transpose(1, 2)).transpose(1, 2) * mk
        z = b.mlp(z + b.act(b.pw(b.dw(y))))
    return head.out_ceps(z), head.out_pitch(z), torch.sigmoid(head.out_corr(z)) - 0.5


def pad(xs, T):
    o = torch.zeros(len(xs), *xs[0].shape[:-1], T, device=dev, dtype=xs[0].dtype)
    for i, x in enumerate(xs): o[i, ..., : x.shape[-1]] = x
    return o


def batch_loss(b, rng=None, p_that=1.0):
    T = max(d["T"] for d in b); Tn = torch.tensor([d["T"] for d in b], device=dev, dtype=torch.float32)
    mk = (torch.arange(T, device=dev)[None] < Tn[:, None]).float()[:, None]
    xs = []
    for d in b:
        x = d["x"].float().clone()
        if d["lf"] is not None and (rng is None or rng.random() < p_that):
            lf = d["lf"] + (torch.randn_like(d["lf"]) * a.nhieu if rng is not None else 0)
            x[KF] = 0.2 * S * (lf - C)
        xs.append(x)
    c, po, corr = head_masked(m.head, pad(xs, T), mk)
    tc, tp, tr = pad([d["tgt_c"] for d in b], T), pad([d["tp"] for d in b], T).clamp_min(1e-6), pad([d["tr"] for d in b], T)
    nc = c.shape[1]
    l_ceps = ((c - tc).abs() * mk).sum((1, 2)) / (nc * Tn)
    md = mk[..., 1:] * mk[..., :-1]
    l_del = ((torch.diff(c, dim=2) - torch.diff(tc, dim=2)).abs() * md).sum((1, 2)) / (nc * (Tn - 1))
    voiced = ((tr + 0.5 >= VOICED_CORR).float()) * mk; n_v = voiced.sum((1, 2)).clamp_min(1.0)
    l_pitch = ((torch.log(m.head.period(po)) - torch.log(tp)).abs() * voiced).sum((1, 2)) / n_v
    l_corr = ((corr - tr).abs() * mk).sum((1, 2)) / Tn
    cents = (1200 * torch.log2(m.head.period(po) / tp).abs() * voiced).sum((1, 2)) / n_v
    loss = (l_ceps + l_del + a.w_pitch * l_pitch + l_corr).mean()
    return loss, torch.stack([l_ceps, cents], 1).detach()


def batches(pool, shuffle, rng=None):
    idx = sorted(range(len(pool)), key=lambda i: pool[i]["T"] + (rng.random() * 30 if shuffle else 0))
    bs = [idx[i:i + a.batch] for i in range(0, len(idx), a.batch)]
    if shuffle: rng.shuffle(bs)
    return [[pool[i] for i in b] for b in bs]


def danh_gia():
    m.head.eval()
    with torch.no_grad():
        return (torch.cat([batch_loss(b, None, 1.0)[1] for b in batches(val, False)]).mean(0).tolist())


v0 = danh_gia(); print(f"TRƯỚC: val ceps {v0[0]:.4f} | cao độ khi F0 THẬT vào {v0[1]:.0f} cent", flush=True)
params = [p for p in m.head.parameters()]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * -(-len(train) // a.batch), pct_start=0.1, final_div_factor=10)
best = 1e9; t0 = time.time()
for ep in range(1, a.epochs + 1):
    m.head.train(); rng = np.random.default_rng(3000 + ep); agg = []
    for b in batches(train, True, rng):
        loss, parts = batch_loss(b, rng, a.p_that)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
        agg.append(parts)
    agg = torch.cat(agg).mean(0).tolist(); v = danh_gia()
    sc = v[0] + v[1] / 1000                                             # ceps + cao độ (100 cent ~ 0,1)
    tag = ""
    if sc < best:
        best = sc; tag = " *"
        torch.save({**{k: v_ for k, v_ in ck.items() if k != "model"}, "model": m.state_dict(), "epoch_f0": ep,
                    "f0_that_p": a.p_that, "f0_doi": {"S": S, "C": C, "kenh": KF}, "init": str(init)}, out)
    print(f"vòng {ep:3d} ceps {agg[0]:.4f} {agg[1]:4.0f} cent | val (F0 thật vào) ceps {v[0]:.4f} cao độ {v[1]:4.0f} cent  "
          f"{(time.time()-t0)/60:4.1f} phút{tag}", flush=True)
print(f"XONG -> {out}")
