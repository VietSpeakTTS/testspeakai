"""v1 — train đầu MOSS trên backbone VietSpeak đóng băng.

  .venv-tts\\Scripts\\python research\\moss_vietspeak\\train_v1.py data\\nho_ngot_ngao --steps 30000
Lưu: data/<giọng>/ckpt_v1/{last,stepN}.pt
"""
import argparse, glob, os, random, sys, time, pathlib
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_v1 import VietSpeakLPCNet, VSMossHead, load_backbone_safe, fit_frames, LAT, RATIO, VS  # noqa: E402
from train_utils import codes_to_lat                                                              # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("--steps", type=int, default=30000)
ap.add_argument("--frames", type=int, default=2400); ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--save", type=int, default=2000); ap.add_argument("--val", type=int, default=60)
ap.add_argument("--out", default="ckpt_v1", help="thư mục checkpoint trong data/<giọng>/")
ap.add_argument("--p-uncond", type=float, default=0.0, help="tỉ lệ giấu điều kiện (CFG), vd 0.1")
ap.add_argument("--bb", default="ckpt_v1", help="thư mục chứa dur.pt/g2.pt đã fine-tune")
a = ap.parse_args()
dev = "cuda"; torch.manual_seed(0); random.seed(0)
CK = os.path.join(a.data, a.out); os.makedirs(CK, exist_ok=True)

vs = VietSpeakLPCNet(); load_backbone_safe(vs, VS / "training" / "ckpt_D.pt"); vs.freeze_backbone(); vs = vs.to(dev).eval()
import shutil
for name, mod, key in (("dur.pt", vs.g1.dur, "dur"), ("g2.pt", vs.g2, "g2")):      # backbone đã fine-tune cho giọng này
    pth = os.path.join(a.data, a.bb, name)
    if os.path.exists(pth):
        mod.load_state_dict(torch.load(pth, map_location=dev, weights_only=True)[key]); print(f"nạp {pth}", flush=True)
        if os.path.abspath(os.path.dirname(pth)) != os.path.abspath(CK): shutil.copy(pth, CK)

items = []
t0 = time.time()
for f in sorted(glob.glob(os.path.join(a.data, "v1", "*.npz"))):
    z = np.load(f)
    t = lambda k: torch.from_numpy(np.asarray(z[k], np.int64))[None].to(dev)
    with torch.no_grad():
        x, *_ = vs.backbone(t("ph"), t("tone"), t("pos"), t("bnd"), t("cls"), t("dur75"), t("dur100"))
    lat = codes_to_lat(z["codes"])                         # (T12, 512)
    items.append({"id": pathlib.Path(f).stem, "x": fit_frames(x.transpose(1, 2), lat.shape[0])[0].half(), "z": lat})
allz = torch.cat([it["z"] for it in items]); mean, std = allz.mean(0), allz.std(0).clamp(min=1e-3)
for it in items:
    it["z"] = ((it["z"] - mean) / std).half()
random.shuffle(items); val, train = items[: a.val], items[a.val:]
print(f"train {len(train)} câu, val {len(val)}, {allz.shape[0]/12.5/3600:.2f} giờ | cache backbone {time.time()-t0:.0f}s", flush=True)


def batches(pool):
    pool = sorted(pool, key=lambda x: len(x["z"]) + random.random() * 6)
    out, cur, mx = [], [], 0
    for it in pool:
        mx2 = max(mx, len(it["z"]))
        if cur and mx2 * (len(cur) + 1) > a.frames:
            out.append(cur); cur, mx2 = [], len(it["z"])
        cur.append(it); mx = mx2
    if cur: out.append(cur)
    random.shuffle(out); return out


def collate(b):
    T = max(len(x["z"]) for x in b)
    X = torch.zeros(len(b), T * RATIO, b[0]["x"].shape[-1], device=dev); Z = torch.zeros(len(b), T, LAT, device=dev)
    for i, it in enumerate(b):
        n = len(it["z"]); X[i, : n * RATIO] = it["x"].float(); Z[i, :n] = it["z"].float()
    return X, Z, torch.tensor([len(x["z"]) for x in b], device=dev)


head = VSMossHead().to(dev)
opt = torch.optim.AdamW(head.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 1000) * max(0.05, 1 - s / a.steps))
scaler = torch.amp.GradScaler()
g = torch.Generator(device=dev)


def save(p, step):
    torch.save({"head": head.state_dict(), "step": step, "mean": mean.cpu(), "std": std.cpu()}, p)


@torch.no_grad()
def validate():
    head.eval(); tot = n = 0
    torch.manual_seed(1234)                                  # cố định nhiễu/t -> số val so sánh được giữa các mốc
    for b in batches(val):
        tot += head.loss(*collate(b)).item(); n += 1
    head.train(); torch.manual_seed(int(time.time()))
    return tot / n


step, acc, nacc, t0 = 0, 0.0, 0, time.time()
while step < a.steps:
    for b in batches(train):
        with torch.autocast("cuda", dtype=torch.float16):
            loss = head.loss(*collate(b), p_uncond=a.p_uncond)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step(); step += 1
        acc += loss.item(); nacc += 1
        if step % 200 == 0:
            print(f"bước {step} flow={acc/nacc:.3f} lr={sched.get_last_lr()[0]:.1e} {time.time()-t0:.0f}s", flush=True)
            acc, nacc = 0.0, 0
        if step % a.save == 0 or step == a.steps:
            print(f"  [val] flow={validate():.4f}", flush=True)
            save(os.path.join(CK, "last.pt"), step); save(os.path.join(CK, f"step{step}.pt"), step)
        if step >= a.steps: break
print("XONG")
