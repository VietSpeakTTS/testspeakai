"""v2 (cách A) — đầu MOSS NHIỀU GIỌNG, điều kiện = vector giọng ZeroTTS + cao độ tuyệt đối.

  .venv-tts\\Scripts\\python research\\moss_vietspeak\\train_v2.py --voices data\\v2\\giong.txt --steps 30000
Mỗi giọng cần: data/.../<giọng>/{v1/*.npz, vs_feats/*.npz, spk.npz}. Lưu: data/v2/ckpt_v2/stepN.pt
Cao độ: logF0 TUYỆT ĐỐI chuẩn hoá bằng hằng số chung (F0_MU, F0_SD) -> lúc clone, đường G2 (giọng nho)
        được dời/giãn theo mức cao độ đo từ audio mẫu (xem synth_v2.map_f0).
"""
import argparse, glob, os, random, sys, time, pathlib
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_v1 import VietSpeakLPCNet, VSMossHead, load_backbone_safe, fit_frames, f0_feat, LAT, RATIO, VS  # noqa: E402
from train_utils import codes_to_lat                                                                       # noqa: E402

F0_MU, F0_SD = 5.3, 0.35          # chung cho mọi giọng (≈200 Hz), giữ được khác biệt cao/trầm giữa các giọng
G2_MU, G2_SD = 5.515, 0.197       # thống kê giọng nho (G2 học trên giọng này)

ap = argparse.ArgumentParser()
ap.add_argument("--voices", default="data/v2/giong.txt"); ap.add_argument("--root", default="data/v2")
ap.add_argument("--nho", default="data/nho_ngot_ngao"); ap.add_argument("--nho-n", type=int, default=600)
ap.add_argument("--steps", type=int, default=30000); ap.add_argument("--frames", type=int, default=2400)
ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--save", type=int, default=2000)
ap.add_argument("--p-uncond", type=float, default=0.1); ap.add_argument("--p-g2", type=float, default=0.3)
ap.add_argument("--f0-noise", type=float, default=0.05); ap.add_argument("--out", default="data/v2/ckpt_v2")
ap.add_argument("--init", default="data/nho_ngot_ngao/ckpt_v1_f0/step20000.pt", help="khởi tạo từ v1.2")
a = ap.parse_args()
dev = "cuda"; torch.manual_seed(0); random.seed(0); os.makedirs(a.out, exist_ok=True)

vs = VietSpeakLPCNet(); load_backbone_safe(vs, VS / "training" / "ckpt_D.pt"); vs.freeze_backbone(); vs = vs.to(dev).eval()
for name, mod, key in (("dur.pt", vs.g1.dur, "dur"), ("g2.pt", vs.g2, "g2")):
    mod.load_state_dict(torch.load(os.path.join(a.nho, "ckpt_v1_f0", name), map_location=dev, weights_only=True)[key])

dirs = [os.path.join(a.root, l.split("|")[1].strip().replace(" ", "_")) for l in open(a.voices, encoding="utf-8")
        if l.startswith("train|")] + [a.nho]
items, spk_emb, t0 = [], [], time.time()
for si, d in enumerate(dirs):
    sp = np.load(os.path.join(d, "spk.npz")); spk_emb.append(torch.from_numpy(sp["emb"]).float().to(dev))
    mu_s, sd_s = float(sp["f0_mu"]), float(sp["f0_sd"])
    files = sorted(glob.glob(os.path.join(d, "v1", "*.npz")))
    if d == a.nho: files = files[:: max(1, len(files) // a.nho_n)][: a.nho_n]
    for f in files:
        z = np.load(f); uid = pathlib.Path(f).stem
        t = lambda k: torch.from_numpy(np.asarray(z[k], np.int64))[None].to(dev)
        with torch.no_grad():
            x, _, g2f, g2v = vs.backbone(t("ph"), t("tone"), t("pos"), t("bnd"), t("cls"), t("dur75"), t("dur100"))
        y = np.load(os.path.join(d, "vs_feats", uid + ".npz"))
        if len(y["logf0"]) != g2f.shape[-1]: continue
        lat = codes_to_lat(z["codes"]); T100, T12 = x.shape[-1], lat.shape[0]
        g2m = (g2f[0, 0].cpu().numpy() - G2_MU) / G2_SD * sd_s + mu_s           # đường G2 dời về mức cao độ giọng này
        items.append({"spk": si, "x": fit_frames(x.transpose(1, 2), T12)[0].half(), "z": lat,
                      "fr": f0_feat(y["logf0"], y["vuv"], T100, T12, F0_MU, F0_SD)[0].to(dev),
                      "fg": f0_feat(g2m, g2v[0, 0].cpu().numpy(), T100, T12, F0_MU, F0_SD, fill=False)[0].to(dev)})
    print(f"  {os.path.basename(d):16s} {sum(1 for it in items if it['spk'] == si):5d} câu, {np.exp(mu_s):.0f} Hz", flush=True)
allz = torch.cat([it["z"] for it in items]); mean, std = allz.mean(0), allz.std(0).clamp(min=1e-3)
for it in items: it["z"] = ((it["z"] - mean) / std).half()
random.shuffle(items); val, train = items[:80], items[80:]
print(f"{len(dirs)} giọng, train {len(train)} câu, {allz.shape[0]/12.5/3600:.2f} giờ | cache {time.time()-t0:.0f}s", flush=True)
train_mode = True


def batches(pool):
    pool = sorted(pool, key=lambda x: len(x["z"]) + random.random() * 6)
    out, cur, mx = [], [], 0
    for it in pool:
        mx2 = max(mx, len(it["z"]))
        if cur and mx2 * (len(cur) + 1) > a.frames: out.append(cur); cur, mx2 = [], len(it["z"])
        cur.append(it); mx = mx2
    if cur: out.append(cur)
    random.shuffle(out); return out


def collate(b):
    T = max(len(x["z"]) for x in b); B = len(b)
    X = torch.zeros(B, T * RATIO, b[0]["x"].shape[-1], device=dev); Z = torch.zeros(B, T, LAT, device=dev)
    Fz = torch.zeros(B, T * RATIO, 2, device=dev); E = torch.zeros(B, 10, 768, device=dev)
    for i, it in enumerate(b):
        n = len(it["z"]); X[i, : n * RATIO] = it["x"].float(); Z[i, :n] = it["z"].float()
        Fz[i, : n * RATIO] = it["fg"] if (train_mode and random.random() < a.p_g2) else it["fr"]
        em = spk_emb[it["spk"]]; E[i] = em[random.randrange(len(em))] if train_mode else em[0]
    if train_mode and a.f0_noise > 0: Fz[..., 0] += torch.randn_like(Fz[..., 0]) * a.f0_noise
    return X, Z, torch.tensor([len(x["z"]) for x in b], device=dev), Fz, E


head = VSMossHead(use_f0=True, use_spk=True).to(dev)
if a.init and os.path.exists(a.init):
    miss = head.load_state_dict(torch.load(a.init, map_location=dev, weights_only=False)["head"], strict=False)
    print(f"khởi tạo từ {a.init} (thiếu: {[k for k in miss.missing_keys][:4]}...)", flush=True)
opt = torch.optim.AdamW(head.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 1000) * max(0.05, 1 - s / a.steps))
scaler = torch.amp.GradScaler()


def save(p, step):
    torch.save({"head": head.state_dict(), "step": step, "mean": mean.cpu(), "std": std.cpu(), "use_f0": True, "use_spk": True,
                "f0_mu": F0_MU, "f0_sd": F0_SD, "g2_mu": G2_MU, "g2_sd": G2_SD, "voices": [os.path.basename(d) for d in dirs]}, p)


@torch.no_grad()
def validate():
    global train_mode
    head.eval(); train_mode = False; tot = n = 0; torch.manual_seed(1234)
    for b in batches(val):
        X, Z, L, Fz, E = collate(b); tot += head.loss(X, Z, L, f0=Fz, emb=E).item(); n += 1
    head.train(); train_mode = True; torch.manual_seed(int(time.time())); return tot / n


step, acc, nacc, t0 = 0, 0.0, 0, time.time()
while step < a.steps:
    for b in batches(train):
        with torch.autocast("cuda", dtype=torch.float16):
            X, Z, L, Fz, E = collate(b); loss = head.loss(X, Z, L, p_uncond=a.p_uncond, f0=Fz, emb=E)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step(); step += 1; acc += loss.item(); nacc += 1
        if step % 200 == 0:
            print(f"bước {step} flow={acc/nacc:.3f} lr={sched.get_last_lr()[0]:.1e} {time.time()-t0:.0f}s", flush=True); acc, nacc = 0.0, 0
        if step % a.save == 0 or step == a.steps:
            print(f"  [val] flow={validate():.4f}", flush=True)
            save(os.path.join(a.out, "last.pt"), step); save(os.path.join(a.out, f"step{step}.pt"), step)
        if step >= a.steps: break
print("XONG")
