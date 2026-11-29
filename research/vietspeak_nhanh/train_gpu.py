"""Train đầu LPCNet của VietSpeak gốc THEO LÔ trên GPU — thay training/lpcnet/train.py (1 câu/bước, CPU).

  .venv-tts\\Scripts\\python research\\vietspeak_nhanh\\train_gpu.py data\\ngochuyen\\lpcnet --out data\\ngochuyen\\ckpt_lpcnet_gpu.pt --train-dur

Giữ nguyên mô hình, hàm mất mát, cách tách val (hạt 20261122, 10%) và định dạng checkpoint của LearningAI
(ke_chuyen.py / xuat_onnx.py --ckpt dùng thẳng được). Khác:
  * Backbone đóng băng -> tính trước đầu vào head (x) và đầu ra bộ mã hoá G1 cho mọi câu MỘT lần.
  * Gộp nhiều câu/lô, đệm ở cuối. Trước mỗi conv theo thời gian, các vị trí đệm bị đặt về 0 -> mỗi câu
    nhận ĐÚNG kết quả như chạy riêng (conv của bản gốc cũng đệm 0 ở biên).
  * Mất mát tính RIÊNG từng câu (như bản gốc) rồi lấy trung bình trong lô.
  * Lưu bản val tốt nhất (bản gốc chỉ giữ vòng cuối).
"""
import argparse, pathlib, sys, time
import numpy as np, torch, torch.nn.functional as F

LA = pathlib.Path(r"D:\phanmem\claude\LearningAI")
for p in ["training/lpcnet", "tools", "shared"]:
    sys.path.insert(0, str(LA / p))
sys.stdout.reconfigure(encoding="utf-8")
from train import load_all, ceps_stats, VOICED_CORR, SIL_ID          # noqa: E402
from model import VietSpeakLPCNet                                     # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("feats"); ap.add_argument("--out", required=True)
ap.add_argument("--backbone", default=str(LA / "training" / "ckpt_D.pt"))
ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--pitch-mode", default="reg", choices=["reg", "cls"])
ap.add_argument("--w-delta", type=float, default=1.0); ap.add_argument("--w-pitch", type=float, default=None)
ap.add_argument("--w-corr", type=float, default=1.0); ap.add_argument("--w-dur", type=float, default=0.5)
ap.add_argument("--train-dur", action="store_true"); ap.add_argument("--val-frac", type=float, default=0.1)
ap.add_argument("--val-seed", type=int, default=20261122)
ap.add_argument("--g2", default="", help="g2.pt riêng của giọng (train_g2_v1.py) — nạp TRƯỚC khi train head; được lưu luôn trong checkpoint")
a = ap.parse_args()
if a.w_pitch is None: a.w_pitch = 0.5 if a.pitch_mode == "cls" else 2.0
dev = "cuda"; torch.manual_seed(0)

data = load_all(pathlib.Path(a.feats).resolve())
n_val = int(len(data) * a.val_frac); order = np.random.default_rng(a.val_seed).permutation(len(data)); vset = set(order[:n_val].tolist())
val = [d for i, d in enumerate(data) if i in vset]; train = [d for i, d in enumerate(data) if i not in vset]
m = VietSpeakLPCNet(pitch_mode=a.pitch_mode); m.load_backbone(pathlib.Path(a.backbone)); m.freeze_backbone()
if a.g2:
    m.g2.load_state_dict(torch.load(a.g2, map_location="cpu", weights_only=True)["g2"]); print(f"G2 riêng của giọng: {a.g2}", flush=True)
mean, std = ceps_stats(train); m.head.set_ceps_stats(mean, std); m = m.to(dev)
if a.train_dur:
    for p in m.g1.dur.parameters(): p.requires_grad = True
    m.g1.dur.train()
co_sil = any(int((d["ph"].ravel()[1:-1] == SIL_ID).sum()) > 0 for d in train)

# ---- tính trước phần đóng băng ----
t0 = time.time()
with torch.no_grad():
    for d in data:
        g = {k: d[k].to(dev) for k in ["ph", "tone", "pos", "bnd", "cls", "dur75", "dur100"]}
        x, _, _, _ = m.backbone(g["ph"], g["tone"], g["pos"], g["bnd"], g["cls"], g["dur75"], g["dur100"])
        e = m.g1.e_ph(g["ph"]) + m.g1.e_tone(g["tone"]) + m.g1.e_pos(g["pos"]) + m.g1.e_bnd(g["bnd"]) + m.g1.e_cls(g["cls"])
        h = e.transpose(1, 2)
        for b in m.g1.blocks: h = b(h)
        T = min(x.shape[2], d["ceps"].shape[2])
        d["x"] = x[0, :, :T].half(); d["h"] = h[0]; d["T"] = T
        d["tgt_c"] = ((d["ceps"][0, :, :T] - torch.as_tensor(mean)[:, None]) / torch.as_tensor(std).clamp_min(1e-3)[:, None]).float().to(dev)
        d["tp"] = d["period"][0, :, :T].to(dev); d["tr"] = d["corr"][0, :, :T].to(dev)
        d["ld"] = torch.log(d["dur75"][0].float() + 1).to(dev)
print(f"train {len(train)} | val {len(val)} | tính trước {time.time()-t0:.0f}s | <sil> giữa câu: {co_sil}", flush=True)


def head_masked(head, x, mk):                          # mk [B,1,T] (1 = thật)
    z = head.inp(x)
    for b in head.blocks:
        y = b.norm(z.transpose(1, 2)).transpose(1, 2) * mk
        z = b.mlp(z + b.act(b.pw(b.dw(y))))
    return head.out_ceps(z), head.out_pitch(z), torch.sigmoid(head.out_corr(z)) - 0.5


def dur_masked(ps, h, mk):
    x = ps.proj(h)
    for b in ps.blocks:
        x = b["mlp"](x + F.gelu(b["pw"](b["dw"](x * mk))))
    return ps.head(x)


def pad(xs, T):
    out = torch.zeros(len(xs), *xs[0].shape[:-1], T, device=dev, dtype=xs[0].dtype)
    for i, x in enumerate(xs): out[i, ..., : x.shape[-1]] = x
    return out


def batch_loss(b):
    T = max(d["T"] for d in b); L = max(d["h"].shape[1] for d in b)
    Tn = torch.tensor([d["T"] for d in b], device=dev, dtype=torch.float32); Ln = torch.tensor([d["h"].shape[1] for d in b], device=dev, dtype=torch.float32)
    mk = (torch.arange(T, device=dev)[None] < Tn[:, None]).float()[:, None]          # [B,1,T]
    x = pad([d["x"].float() for d in b], T)
    c, po, corr = head_masked(m.head, x, mk)
    tc, tp, tr = pad([d["tgt_c"] for d in b], T), pad([d["tp"] for d in b], T).clamp_min(1e-6), pad([d["tr"] for d in b], T)
    nc = c.shape[1]
    l_ceps = ((c - tc).abs() * mk).sum((1, 2)) / (nc * Tn)
    md = mk[..., 1:] * mk[..., :-1]
    l_del = ((torch.diff(c, dim=2) - torch.diff(tc, dim=2)).abs() * md).sum((1, 2)) / (nc * (Tn - 1))
    voiced = ((tr + 0.5 >= VOICED_CORR).float()) * mk; n_v = voiced.sum((1, 2)).clamp_min(1.0)
    if m.head.pitch_mode == "cls":
        l_pitch = -((m.head.pitch_target(tp) * F.log_softmax(po, dim=1)).sum(1, keepdim=True) * voiced).sum((1, 2)) / n_v
    else:
        l_pitch = ((torch.log(m.head.period(po)) - torch.log(tp)).abs() * voiced).sum((1, 2)) / n_v
    l_corr = ((corr - tr).abs() * mk).sum((1, 2)) / Tn
    with torch.no_grad():
        l_raw = ((c - tc).abs() * m.head.ceps_std[None, :, None] * mk).sum((1, 2)) / (nc * Tn)
        cents = (1200 * torch.log2(m.head.period(po) / tp).abs() * voiced).sum((1, 2)) / n_v
    if a.train_dur:
        mp = (torch.arange(L, device=dev)[None] < Ln[:, None]).float()[:, None]
        dl = dur_masked(m.g1.dur, pad([d["h"] for d in b], L), mp)
        l_dur = ((dl[:, 0] - pad([d["ld"] for d in b], L)).abs() * mp[:, 0]).sum(1) / Ln
    else:
        l_dur = torch.zeros_like(l_ceps)
    loss = (l_ceps + a.w_delta * l_del + a.w_pitch * l_pitch + a.w_corr * l_corr + (a.w_dur if a.train_dur else 0) * l_dur).mean()
    return loss, torch.stack([l_ceps, l_del, l_pitch, l_corr, l_raw, cents, l_dur], 1).detach()


params = [p for p in m.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
steps_ep = -(-len(train) // a.batch)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps_ep, pct_start=0.05, final_div_factor=20)
best = 1e9; t0 = time.time(); out = pathlib.Path(a.out)


def batches(pool, shuffle, rng=None):
    idx = sorted(range(len(pool)), key=lambda i: pool[i]["T"] + (rng.random() * 30 if shuffle else 0))
    bs = [idx[i:i + a.batch] for i in range(0, len(idx), a.batch)]
    if shuffle: rng.shuffle(bs)
    return [[pool[i] for i in b] for b in bs]


for ep in range(1, a.epochs + 1):
    m.head.train(); agg = []
    for b in batches(train, True, np.random.default_rng(2000 + ep)):
        loss, parts = batch_loss(b)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
        agg.append(parts)
    agg = torch.cat(agg).mean(0).tolist()
    m.head.eval()
    with torch.no_grad():
        v = torch.cat([batch_loss(b)[1] for b in batches(val, False)]).mean(0).tolist()
    tag = ""
    if v[0] < best:
        best = v[0]; tag = " *"
        torch.save({"model": m.state_dict(), "epoch": ep, "ceps_mean": mean, "ceps_std": std, "backbone": a.backbone,
                    "pitch_mode": a.pitch_mode, "frozen_g1": True, "frozen_g2": not a.g2, "g2_rieng": a.g2, "sil_trong_cau": co_sil}, out)
    if ep % 5 == 0 or tag or ep == 1:
        print(f"vòng {ep:3d} ceps {agg[0]:.4f} cao độ {agg[5]:4.0f} cent dur {agg[6]:.4f} | val ceps {v[0]:.4f} ({v[4]:.3f} thật) cao độ {v[5]:4.0f} cent dur {v[6]:.4f}"
              f"  {(time.time()-t0)/60:4.1f} phút{tag}", flush=True)
print(f"XONG: val ceps tốt nhất {best:.4f} -> {out}")
