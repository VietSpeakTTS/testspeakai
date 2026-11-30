"""VietSpeak-HD — bước 3: TINH CHỈNH Vocos 24 kHz trên phổ mel DỰ ĐOÁN (GTA) của VietSpeak. Chạy được trên GPU thuê.

  python train_vocos.py --data hd/ --out ckpt_vocos/ [--steps 60000] [--batch 16] [--seg 64]

--data : thư mục *.npz có {gta [100,T], wav [T*240]} (từ chuan_bi.py + train_mel.py)
--out  : nơi lưu vocos_hd.pt (CHỈ bộ sinh, ~54 MB: dùng để đọc) + last.pt (đủ để train tiếp: --resume)
Khởi đầu từ charactr/vocos-mel-24khz (MIT) nhưng đổi hop 256 -> 240 để khớp 100 khung/s của VietSpeak
(trọng số không phụ thuộc hop). GAN như Vocos gốc: MultiPeriod + MultiResolution discriminator, mel loss ×45, feature matching.
"""
import argparse, glob, os, random, time
import numpy as np, torch
from vocos import Vocos
from vocos.discriminators import MultiPeriodDiscriminator, MultiResolutionDiscriminator
from vocos.loss import DiscriminatorLoss, FeatureMatchingLoss, GeneratorLoss, MelSpecReconstructionLoss

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=60000); ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--seg", type=int, default=64, help="số khung mỗi đoạn train (64 khung = 0,64 s)")
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--save", type=int, default=5000)
ap.add_argument("--workers", type=int, default=0 if os.name == "nt" else 4); ap.add_argument("--resume", action="store_true")
ap.add_argument("--gt-ratio", type=float, default=0.2, help="tỉ lệ dùng mel THẬT thay GTA (giữ khả năng tổng quát)")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"; HOP = 240; os.makedirs(a.out, exist_ok=True)
torch.backends.cudnn.benchmark = True

# ---------------- dữ liệu ----------------
FS = sorted(glob.glob(os.path.join(a.data, "*.npz"))); random.Random(0).shuffle(FS)
VAL, TRAIN = FS[:20], FS[20:]


class DS(torch.utils.data.Dataset):
    def __init__(self, fs): self.fs = fs
    def __len__(self): return 10 ** 9
    def __getitem__(self, i):
        while True:
            z = np.load(self.fs[random.randrange(len(self.fs))])
            mel = z["gta"] if ("gta" in z.files and random.random() > a.gt_ratio) else z["mel"]
            T = mel.shape[1]
            if T > a.seg: break
        s = random.randrange(T - a.seg)
        return torch.from_numpy(mel[:, s:s + a.seg].astype(np.float32)), torch.from_numpy(z["wav"][s * HOP:(s + a.seg) * HOP].astype(np.float32))


dl = iter(torch.utils.data.DataLoader(DS(TRAIN), batch_size=a.batch, num_workers=a.workers, pin_memory=True, persistent_workers=a.workers > 0))

# ---------------- mô hình ----------------
voc = Vocos.from_pretrained("charactr/vocos-mel-24khz")
voc.head.istft.hop_length = HOP                                    # 256 -> 240: khớp 100 khung/s
gen = torch.nn.ModuleDict({"backbone": voc.backbone, "head": voc.head}).to(dev)
mpd, mrd = MultiPeriodDiscriminator().to(dev), MultiResolutionDiscriminator().to(dev)
og = torch.optim.AdamW(gen.parameters(), lr=a.lr, betas=(0.8, 0.9))
od = torch.optim.AdamW(list(mpd.parameters()) + list(mrd.parameters()), lr=a.lr, betas=(0.8, 0.9))
sg = torch.optim.lr_scheduler.CosineAnnealingLR(og, a.steps, eta_min=a.lr * 0.1)
sd = torch.optim.lr_scheduler.CosineAnnealingLR(od, a.steps, eta_min=a.lr * 0.1)
dloss, gloss, fml, mell = DiscriminatorLoss(), GeneratorLoss(), FeatureMatchingLoss(), MelSpecReconstructionLoss(sample_rate=24000).to(dev)
step, best = 0, float("inf")
if a.resume and os.path.exists(os.path.join(a.out, "last.pt")):
    ck = torch.load(os.path.join(a.out, "last.pt"), map_location=dev)
    gen.load_state_dict(ck["gen"]); mpd.load_state_dict(ck["mpd"]); mrd.load_state_dict(ck["mrd"])
    og.load_state_dict(ck["og"]); od.load_state_dict(ck["od"]); step = ck["step"]; best = ck.get("best", float("inf"))
    for _ in range(step): sg.step(); sd.step()
    print("train tiếp từ bước", step)


def sinh(mel):
    return gen["head"](gen["backbone"](mel))                      # [B, T*240]


@torch.no_grad()
def kiem_tra():
    gen.eval(); l = []
    for f in VAL:
        z = np.load(f); m = torch.from_numpy((z["gta"] if "gta" in z.files else z["mel"]).astype(np.float32))[None].to(dev)
        y = torch.from_numpy(z["wav"].astype(np.float32))[None].to(dev); yh = sinh(m)[:, : y.shape[1]]
        l.append(mell(yh, y[:, : yh.shape[1]]).item())
    gen.train(); return float(np.mean(l))


def luu(ten):
    torch.save({"gen": gen.state_dict(), "hop": HOP, "base": "charactr/vocos-mel-24khz", "step": step}, os.path.join(a.out, ten))


print(f"{len(TRAIN)} câu train | thiết bị {dev} | val mel L1 ban đầu {kiem_tra():.4f}", flush=True)
t0 = time.time(); gen.train()
while step < a.steps:
    mel, y = next(dl); mel, y = mel.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
    yh = sinh(mel); n = min(yh.shape[1], y.shape[1]); yh, y = yh[:, :n], y[:, :n]   # iSTFT "same" + hop 240 ra ngắn hơn vài mẫu
    # --- discriminator ---
    rp, gp, _, _ = mpd(y=y, y_hat=yh.detach()); rr, gr, _, _ = mrd(y=y, y_hat=yh.detach())
    lp, lpr, _ = dloss(disc_real_outputs=rp, disc_generated_outputs=gp); lr_, lrr, _ = dloss(disc_real_outputs=rr, disc_generated_outputs=gr)
    ld = lp / len(lpr) + 0.1 * lr_ / len(lrr)
    od.zero_grad(set_to_none=True); ld.backward(); od.step(); sd.step()
    # --- generator ---
    _, gp, fr_p, fg_p = mpd(y=y, y_hat=yh); _, gr, fr_r, fg_r = mrd(y=y, y_hat=yh)
    lgp, l1 = gloss(disc_outputs=gp); lgr, l2 = gloss(disc_outputs=gr)
    lm = mell(yh, y)
    lg = lgp / len(l1) + 0.1 * lgr / len(l2) + fml(fmap_r=fr_p, fmap_g=fg_p) / len(fr_p) + 0.1 * fml(fmap_r=fr_r, fmap_g=fg_r) / len(fr_r) + 45 * lm
    og.zero_grad(set_to_none=True); lg.backward(); torch.nn.utils.clip_grad_norm_(gen.parameters(), 1000); og.step(); sg.step()
    step += 1
    if step % 200 == 0:
        print(f"bước {step} | mel {lm.item():.4f} | D {ld.item():.3f} | G {lg.item():.2f} | {(time.time()-t0)/step:.3f} s/bước", flush=True)
    if step % a.save == 0 or step == a.steps:
        v = kiem_tra(); luu("vocos_hd.pt"); luu(f"vocos_hd_{step}.pt")
        tot = v < best
        if tot:                                                    # bản có val mel L1 THẤP NHẤT từ trước tới giờ
            best = v; luu("vocos_hd_best.pt")
        torch.save({"gen": gen.state_dict(), "mpd": mpd.state_dict(), "mrd": mrd.state_dict(), "og": og.state_dict(), "od": od.state_dict(),
                    "step": step, "best": best}, os.path.join(a.out, "last.pt"))
        print(f"  [lưu] bước {step} | val mel L1 {v:.4f}" + ("  ★ TỐT NHẤT -> vocos_hd_best.pt" if tot else f"  (tốt nhất vẫn {best:.4f})"), flush=True)
print("XONG")
