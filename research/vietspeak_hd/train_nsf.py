"""VietSpeak-HD — train NSF-HiFiGAN 24 kHz (vocoder có nguồn cao độ, chống "thều thào") TỪ ĐẦU trên GPU thuê.

  python train_nsf.py --data nsf/ --out ckpt_nsf/ [--steps 150000] [--batch 16] [--ch 128]

--data : *.npz {wav, mel, gta, f0} (chuan_bi_nsf.py)   --out : nsf_hd.pt (chỉ bộ sinh, để đọc) + last.pt (train tiếp: --resume)
GAN như HiFiGAN/Vocos: MultiPeriod + MultiResolution discriminator, mel L1 ×45, feature matching.
Lưu mỗi --save bước: nsf_hd_b<bước>_val<mel L1>_mel<..>_D<..>_G<..>.pt (+ nsf_hd_best.pt, bang_val.tsv).
Train từ đầu: nghe được từ ~20k bước, tốt dần tới ~100–150k (RTX 5090 ~0,1 s/bước với ch=128 -> 150k ≈ 4 giờ).
"""
import argparse, glob, os, random, re, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nsf_hifigan import NSFHiFiGAN, HOP                                  # noqa: E402
from vocos.discriminators import MultiPeriodDiscriminator, MultiResolutionDiscriminator   # noqa: E402
from vocos.loss import DiscriminatorLoss, FeatureMatchingLoss, GeneratorLoss, MelSpecReconstructionLoss   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=150000); ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--seg", type=int, default=64, help="số khung mỗi đoạn (64 = 0,64 s)"); ap.add_argument("--ch", type=int, default=128)
ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--save", type=int, default=5000)
ap.add_argument("--giu", type=int, default=10, help="giữ N bản mới nhất (+ best, + mốc 25000)")
ap.add_argument("--gt-ratio", type=float, default=0.2, help="tỉ lệ dùng mel THẬT thay GTA")
ap.add_argument("--f0-jitter", type=float, default=0.02, help="lệch F0 ngẫu nhiên (log) -> bền với F0 do flow đoán")
ap.add_argument("--workers", type=int, default=0 if os.name == "nt" else 4); ap.add_argument("--resume", action="store_true")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"; os.makedirs(a.out, exist_ok=True); torch.backends.cudnn.benchmark = True

FS = sorted(glob.glob(os.path.join(a.data, "*.npz"))); random.Random(0).shuffle(FS); VAL, TRAIN = FS[:20], FS[20:]


class DS(torch.utils.data.Dataset):
    def __init__(self, fs): self.fs = fs
    def __len__(self): return 10 ** 9
    def __getitem__(self, i):
        while True:
            z = np.load(self.fs[random.randrange(len(self.fs))]); T = z["f0"].shape[0]
            if T > a.seg: break
        s = random.randrange(T - a.seg)
        mel = z["gta"] if random.random() > a.gt_ratio else z["mel"]
        f0 = z["f0"][s:s + a.seg] * float(np.exp(np.random.randn() * a.f0_jitter))
        return (torch.from_numpy(mel[:, s:s + a.seg].astype(np.float32)), torch.from_numpy(f0.astype(np.float32)),
                torch.from_numpy(z["wav"][s * HOP:(s + a.seg) * HOP].astype(np.float32)))


dl = iter(torch.utils.data.DataLoader(DS(TRAIN), batch_size=a.batch, num_workers=a.workers, pin_memory=True, persistent_workers=a.workers > 0))
gen = NSFHiFiGAN(ch=a.ch).to(dev)
mpd, mrd = MultiPeriodDiscriminator().to(dev), MultiResolutionDiscriminator().to(dev)
og = torch.optim.AdamW(gen.parameters(), lr=a.lr, betas=(0.8, 0.99))
od = torch.optim.AdamW(list(mpd.parameters()) + list(mrd.parameters()), lr=a.lr, betas=(0.8, 0.99))
sg = torch.optim.lr_scheduler.CosineAnnealingLR(og, a.steps, eta_min=a.lr * 0.05)
sd = torch.optim.lr_scheduler.CosineAnnealingLR(od, a.steps, eta_min=a.lr * 0.05)
dloss, gloss, fml, mell = DiscriminatorLoss(), GeneratorLoss(), FeatureMatchingLoss(), MelSpecReconstructionLoss(sample_rate=24000).to(dev)
step, best = 0, float("inf")
if a.resume and os.path.exists(os.path.join(a.out, "last.pt")):
    ck = torch.load(os.path.join(a.out, "last.pt"), map_location=dev, weights_only=False)
    gen.load_state_dict(ck["gen"]); mpd.load_state_dict(ck["mpd"]); mrd.load_state_dict(ck["mrd"])
    og.load_state_dict(ck["og"]); od.load_state_dict(ck["od"]); step = ck["step"]; best = ck.get("best", float("inf"))
    for _ in range(step): sg.step(); sd.step()
    print("train tiếp từ bước", step, flush=True)


@torch.no_grad()
def kiem_tra():
    gen.eval(); l = []
    for f in VAL:
        z = np.load(f); m = torch.from_numpy(z["gta"].astype(np.float32))[None].to(dev); f0 = torch.from_numpy(z["f0"])[None].to(dev)
        y = torch.from_numpy(z["wav"].astype(np.float32))[None].to(dev); yh = gen(m, f0); n = min(yh.shape[1], y.shape[1])
        l.append(mell(yh[:, :n], y[:, :n]).item())
    gen.train(); return float(np.mean(l))


def luu(ten):
    torch.save({"gen": gen.state_dict(), "ch": a.ch, "hop": HOP, "step": step}, os.path.join(a.out, ten))


print(f"{len(TRAIN)} câu train | {dev} | NSF-HiFiGAN ch={a.ch}, {sum(p.numel() for p in gen.parameters())/1e6:.2f}M tham số | val mel L1 ban đầu {kiem_tra():.4f}", flush=True)
t0 = time.time(); s0 = step; gen.train(); tb = np.zeros(3); ntb = 0
while step < a.steps:
    mel, f0, y = next(dl); mel, f0, y = mel.to(dev, non_blocking=True), f0.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
    yh = gen(mel, f0); n = min(yh.shape[1], y.shape[1]); yh, y = yh[:, :n], y[:, :n]
    rp, gp, _, _ = mpd(y=y, y_hat=yh.detach()); rr, gr, _, _ = mrd(y=y, y_hat=yh.detach())
    lp, lpr, _ = dloss(disc_real_outputs=rp, disc_generated_outputs=gp); lr_, lrr, _ = dloss(disc_real_outputs=rr, disc_generated_outputs=gr)
    ld = lp / len(lpr) + 0.1 * lr_ / len(lrr)
    od.zero_grad(set_to_none=True); ld.backward(); od.step(); sd.step()
    _, gp, fr_p, fg_p = mpd(y=y, y_hat=yh); _, gr, fr_r, fg_r = mrd(y=y, y_hat=yh)
    lgp, l1 = gloss(disc_outputs=gp); lgr, l2 = gloss(disc_outputs=gr); lm = mell(yh, y)
    lg = lgp / len(l1) + 0.1 * lgr / len(l2) + fml(fmap_r=fr_p, fmap_g=fg_p) / len(fr_p) + 0.1 * fml(fmap_r=fr_r, fmap_g=fg_r) / len(fr_r) + 45 * lm
    og.zero_grad(set_to_none=True); lg.backward(); torch.nn.utils.clip_grad_norm_(gen.parameters(), 1000); og.step(); sg.step()
    step += 1; tb += (lm.item(), ld.item(), lg.item()); ntb += 1
    if step % 500 == 0:
        print(f"bước {step} | mel {lm.item():.4f} | D {ld.item():.3f} | G {lg.item():.2f} | {(time.time()-t0)/(step-s0):.3f} s/bước", flush=True)
    if step % a.save == 0 or step == a.steps:
        v = kiem_tra(); m_, d_, g_ = tb / max(ntb, 1); tb[:] = 0; ntb = 0
        ten = f"nsf_hd_b{step}_val{v:.4f}_mel{m_:.3f}_D{d_:.2f}_G{g_:.1f}.pt"
        luu("nsf_hd.pt"); luu(ten); tot = v < best
        if tot: best = v; luu("nsf_hd_best.pt")
        torch.save({"gen": gen.state_dict(), "mpd": mpd.state_dict(), "mrd": mrd.state_dict(), "og": og.state_dict(), "od": od.state_dict(),
                    "step": step, "best": best}, os.path.join(a.out, "last.pt"))
        print(f"  [lưu] bước {step} | val mel L1 {v:.4f} -> {ten}" + ("  ★ TỐT NHẤT" if tot else f"  (tốt nhất {best:.4f})"), flush=True)
        with open(os.path.join(a.out, "bang_val.tsv"), "a", encoding="utf-8") as f:
            f.write("\t".join([str(step), f"{v:.4f}", f"{m_:.4f}", f"{d_:.3f}", f"{g_:.2f}", "best" if tot else "", ten]) + "\n")
        if a.giu > 0:
            ds = sorted([p for p in glob.glob(os.path.join(a.out, "nsf_hd_b*.pt")) if re.search(r"_b(\d+)_val", p)], key=lambda p: int(re.findall(r"_b(\d+)_", p)[0]))
            for p in ds[:-a.giu]:
                if int(re.findall(r"_b(\d+)_", p)[0]) % 25000: os.remove(p)
print("XONG", flush=True)
