"""Giai đoạn 2 — train VietSpeak-MOSS trên GPU.

Chạy:  .venv-tts\\Scripts\\python research\\moss_vietspeak\\train.py data\\nho_ngot_ngao --steps 40000
Lưu:   <data>/ckpt/last.pt (+ mỗi --save bước), log ra màn hình.
"""
import argparse, json, os, random, sys, time
import numpy as np, torch
from transformers import AutoModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import VietSpeakMOSS, LAT   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("--steps", type=int, default=40000)
ap.add_argument("--frames", type=int, default=2400, help="tổng số khung mỗi batch (giới hạn VRAM)")
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--save", type=int, default=2000)
ap.add_argument("--val", type=int, default=40, help="số câu giữ lại để kiểm tra")
a = ap.parse_args()

dev = "cuda"
torch.manual_seed(0); random.seed(0)
PREP, CK = os.path.join(a.data, "prep"), os.path.join(a.data, "ckpt")
os.makedirs(CK, exist_ok=True)

# ---------- dữ liệu: mã MOSS -> vector RVQ 512 chiều (tính 1 lần, giữ trên GPU) ----------
moss = AutoModel.from_pretrained(r"D:\models\moss-audio-tokenizer-nano", trust_remote_code=True).eval().to(dev)
Q = moss.quantizer


@torch.no_grad()
def codes_to_lat(c):                                  # (16,T) -> (T,512)
    c = torch.from_numpy(c.astype(np.int64)).to(dev)
    s = torch.zeros(Q.rvq_dim, c.shape[1], device=dev)
    for i, qi in enumerate(Q.quantizers[: c.shape[0]]):
        s += qi.decode_code(c[i][None]).float()[0]
    return s.T.contiguous()


def syllables(r):
    """manifest -> slots (N,5), tone (N,), bnd (N,)."""
    order, S = [], {}
    for ph, tn, ps, bd, si in zip(r["ph_ids"], r["tones"], r["pos"], r["bnd"], r["syl_idx"]):
        if si not in S:
            S[si] = {"slots": [0] * 5, "tone": tn, "bnd": min(bd, 4)}
            order.append(si)
        S[si]["slots"][min(ps, 4)] = ph
    return (np.array([S[i]["slots"] for i in order]), np.array([S[i]["tone"] for i in order]),
            np.array([S[i]["bnd"] for i in order]))


items = []
for line in open(os.path.join(PREP, "manifest.jsonl"), encoding="utf-8"):
    r = json.loads(line)
    sl, tn, bd = syllables(r)
    if len(sl) > r["T"]:                              # MAS cần >= 1 khung mỗi âm tiết
        continue
    items.append({"id": r["id"], "slots": sl, "tone": tn, "bnd": bd,
                  "z": codes_to_lat(np.load(os.path.join(PREP, "codes", r["id"] + ".npy")))})
allz = torch.cat([it["z"] for it in items])
mean, std = allz.mean(0), allz.std(0).clamp(min=1e-3)
for it in items:
    it["z"] = (it["z"] - mean) / std
random.shuffle(items)
val, train = items[: a.val], items[a.val:]
print(f"train {len(train)} câu, val {len(val)} câu, {allz.shape[0]/12.5/3600:.2f} giờ audio", flush=True)
del moss


def batches(pool):
    pool = sorted(pool, key=lambda x: len(x["z"]) + random.random() * 8)
    out, cur, mx = [], [], 0
    for it in pool:
        mx2 = max(mx, len(it["z"]))
        if cur and mx2 * (len(cur) + 1) > a.frames:
            out.append(cur); cur, mx2 = [], len(it["z"])
        cur.append(it); mx = mx2
    if cur:
        out.append(cur)
    random.shuffle(out)
    return out


def collate(b):
    N = max(len(x["slots"]) for x in b); T = max(len(x["z"]) for x in b)
    sl = torch.zeros(len(b), N, 5, dtype=torch.long); tn = torch.zeros(len(b), N, dtype=torch.long)
    bd = torch.zeros(len(b), N, dtype=torch.long); z = torch.zeros(len(b), T, LAT)
    for i, x in enumerate(b):
        n, t = len(x["slots"]), len(x["z"])
        sl[i, :n] = torch.from_numpy(x["slots"]); tn[i, :n] = torch.from_numpy(x["tone"])
        bd[i, :n] = torch.from_numpy(x["bnd"]); z[i, :t] = x["z"]
    nl = torch.tensor([len(x["slots"]) for x in b]); tl = torch.tensor([len(x["z"]) for x in b])
    return [v.to(dev) for v in (sl, tn, bd, nl, z, tl)]


# ---------- train ----------
model = VietSpeakMOSS().to(dev)
print(f"tham số: {sum(p.numel() for p in model.parameters())/1e6:.1f}M", flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 1000) * max(0.05, 1 - s / a.steps))
scaler = torch.amp.GradScaler()
step = 0
last = os.path.join(CK, "last.pt")
if os.path.exists(last):
    ck = torch.load(last, map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step = ck["step"]
    for _ in range(step): sched.step()
    print(f"tiếp tục từ bước {step}")


def save(path):
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                "mean": mean.cpu(), "std": std.cpu()}, path)


@torch.no_grad()
def validate():
    model.eval(); tot = {"flow": 0, "prior": 0, "dur": 0}; n = 0
    for b in batches(val):
        out = model(*collate(b))
        for k in tot: tot[k] += out[k].item()
        n += 1
    model.train()
    return {k: v / n for k, v in tot.items()}


t0 = time.time(); acc = {"flow": 0, "prior": 0, "dur": 0}; nacc = 0
while step < a.steps:
    for b in batches(train):
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(*collate(b))
        loss = out["flow"] + out["prior"] + out["dur"]
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step(); step += 1
        for k in acc: acc[k] += out[k].item()
        nacc += 1
        if step % 200 == 0:
            msg = " ".join(f"{k}={v/nacc:.3f}" for k, v in acc.items())
            print(f"bước {step} {msg} lr={sched.get_last_lr()[0]:.1e} {time.time()-t0:.0f}s", flush=True)
            acc = {k: 0 for k in acc}; nacc = 0
        if step % a.save == 0 or step == a.steps:
            v = validate()
            print(f"  [val] " + " ".join(f"{k}={x:.3f}" for k, x in v.items()), flush=True)
            save(last); save(os.path.join(CK, f"step{step}.pt"))
        if step >= a.steps:
            break
print("XONG")
