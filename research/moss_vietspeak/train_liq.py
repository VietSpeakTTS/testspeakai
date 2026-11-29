"""LIQ — train đầu sinh MÃ LiquidCodec song song (model_liq.LiqHead) trên backbone VietSpeak đóng băng.
  .venv-tts\Scripts\python research\moss_vietspeak\train_liq.py data\nho_ngot_ngao --f0 --p-uncond 0.1 --out ckpt_liq --bb ckpt_v1_f0 --steps 20000
Dữ liệu: data/<giọng>/liq (prep_liq.py).

  .venv-tts\\Scripts\\python research\\moss_vietspeak\\train_v1.py data\\nho_ngot_ngao --steps 30000
Lưu: data/<giọng>/ckpt_v1/{last,stepN}.pt
"""
import argparse, glob, os, random, sys, time, pathlib
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_v1 import VietSpeakLPCNet, VSMossHead, load_backbone_safe, fit_frames, f0_feat, LAT, RATIO, VS  # noqa: E402
from train_utils import codes_to_lat                                                              # noqa: E402
from model_liq import LiqHead, NG as NQ                                                               # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("--steps", type=int, default=30000)
ap.add_argument("--frames", type=int, default=2400); ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--save", type=int, default=2000); ap.add_argument("--val", type=int, default=60)
ap.add_argument("--out", default="ckpt_v1", help="thư mục checkpoint trong data/<giọng>/")
ap.add_argument("--p-uncond", type=float, default=0.0, help="tỉ lệ giấu điều kiện (CFG), vd 0.1")
ap.add_argument("--bb", default="ckpt_v1", help="thư mục chứa dur.pt/g2.pt đã fine-tune")
ap.add_argument("--codec", default="moss", choices=["moss", "q3"], help="q3 = Qwen3-TTS-Tokenizer (dữ liệu data/<giọng>/q3, tạo bằng prep_q3.py)")
ap.add_argument("--f0", action="store_true", help="B-012: nhánh cao độ riêng (F0 thật lúc train)")
ap.add_argument("--p-g2", type=float, default=0.3, help="tỉ lệ dùng F0 của G2 thay F0 thật (cho quen lúc đọc)")
ap.add_argument("--f0-noise", type=float, default=0.05, help="nhiễu Gauss thêm vào logF0 chuẩn hoá")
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
mu = sd = None
if a.f0:                                                   # thống kê logF0 có thanh của giọng
    allf = np.concatenate([(lambda y: y["logf0"][y["vuv"] > 0.5])(np.load(f)) for f in glob.glob(os.path.join(a.data, "vs_feats", "*.npz"))])
    mu, sd = float(allf.mean()), float(allf.std()); print(f"logF0 giọng: mu {mu:.3f} ({np.exp(mu):.0f} Hz) sd {sd:.3f}", flush=True)
for f in sorted(glob.glob(os.path.join(a.data, "liq", "*.npz"))):
    z = np.load(f)
    t = lambda k: torch.from_numpy(np.asarray(z[k], np.int64))[None].to(dev)
    with torch.no_grad():
        x, _, g2f, g2v = vs.backbone(t("ph"), t("tone"), t("pos"), t("bnd"), t("cls"), t("dur75"), t("dur100"))
    lat = torch.zeros(len(z["codes"]), 1, device=dev)                       # chỉ để lấy độ dài T12
    it = {"id": pathlib.Path(f).stem, "x": fit_frames(x.transpose(1, 2), lat.shape[0])[0].half(), "z": lat,
          "c": torch.from_numpy(z["codes"].astype(np.int64)).to(dev)}                    # [T12, 16]
    if a.f0:
        y = np.load(os.path.join(a.data, "vs_feats", it["id"] + ".npz")); T100, T12 = x.shape[-1], lat.shape[0]
        assert len(y["logf0"]) == g2f.shape[-1], (it["id"], len(y["logf0"]), g2f.shape)
        it["fr"] = f0_feat(y["logf0"], y["vuv"], T100, T12, mu, sd)[0].to(dev)
        it["fg"] = f0_feat(g2f[0, 0].cpu().numpy(), g2v[0, 0].cpu().numpy(), T100, T12, mu, sd, fill=False)[0].to(dev)
    items.append(it)
allz = torch.cat([it["z"] for it in items]); mean, std = torch.zeros(1), torch.ones(1)
for it in items:
    pass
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
    X = torch.zeros(len(b), T * RATIO, b[0]["x"].shape[-1], device=dev); Z = None
    Fz = torch.zeros(len(b), T * RATIO, 2, device=dev); Cd = torch.zeros(len(b), T, NQ, dtype=torch.long, device=dev)
    for i, it in enumerate(b):
        n = len(it["z"]); X[i, : n * RATIO] = it["x"].float(); Cd[i, :n] = it["c"]
        if a.f0:
            fe = it["fg"] if (train_mode and random.random() < a.p_g2) else it["fr"]
            Fz[i, : n * RATIO] = fe
    if a.f0 and train_mode and a.f0_noise > 0:
        Fz[..., 0] += torch.randn_like(Fz[..., 0]) * a.f0_noise
    return X, Cd, torch.tensor([len(x["z"]) for x in b], device=dev), (Fz if a.f0 else None)


head = LiqHead(use_f0=a.f0).to(dev)
print(f"LiqHead {sum(p.numel() for p in head.parameters())/1e6:.1f}M tham số", flush=True)
train_mode = True
opt = torch.optim.AdamW(head.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 1000) * max(0.05, 1 - s / a.steps))
scaler = torch.amp.GradScaler()
g = torch.Generator(device=dev)


def save(p, step):
    torch.save({"head": head.state_dict(), "step": step, "mean": mean.cpu(), "std": std.cpu(), "use_f0": a.f0, "f0_mu": mu, "f0_sd": sd, "codec": "liq", "kind": "liq"}, p)


@torch.no_grad()
def validate():
    global train_mode
    head.eval(); tot = n = 0; train_mode = False
    torch.manual_seed(1234)                                  # cố định nhiễu/t -> số val so sánh được giữa các mốc
    for b in batches(val):
        X, Z, L, Fz = collate(b); tot += head.loss(X, Z, L, f0=Fz, p_uncond=0.0)[0].item(); n += 1
    head.train(); train_mode = True; torch.manual_seed(int(time.time()))
    return tot / n


step, acc, nacc, t0 = 0, 0.0, 0, time.time()
while step < a.steps:
    for b in batches(train):
        with torch.autocast("cuda", dtype=torch.float16):
            X, Z, L, Fz = collate(b); loss, _q = head.loss(X, Z, L, p_uncond=a.p_uncond, f0=Fz)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step(); step += 1
        acc += loss.item(); nacc += 1
        if step % 200 == 0:
            print(f"bước {step} CE={acc/nacc:.3f} lr={sched.get_last_lr()[0]:.1e} {time.time()-t0:.0f}s", flush=True)
            acc, nacc = 0.0, 0
        if step % a.save == 0 or step == a.steps:
            print(f"  [val] CE={validate():.4f}", flush=True)
            save(os.path.join(CK, "last.pt"), step); save(os.path.join(CK, f"step{step}.pt"), step)
        if step >= a.steps: break
print("XONG")
