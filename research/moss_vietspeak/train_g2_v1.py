"""Fine-tune G2 (cao độ/thanh điệu) trên F0 thật của giọng mới — như --unfreeze-g2 của VietSpeak.
Lý do: G2 đóng băng học trên giọng Mai; chẩn đoán theo âm vị cho thấy NGUYÊN ÂM (nơi mang thanh điệu) sai nhiều nhất.

  .venv-tts\\Scripts\\python research\\moss_vietspeak\\train_g2_v1.py data\\nho_ngot_ngao --epochs 10
Lưu: data/<giọng>/ckpt_v1/g2.pt  (ReaderV1 / train_v1 tự nạp nếu có)
"""
import argparse, glob, os, random, sys, time
import numpy as np, torch, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_v1 import VietSpeakLPCNet, load_backbone_safe, VS   # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--val", type=int, default=150)
a = ap.parse_args(); dev = "cuda"; random.seed(0); torch.manual_seed(0)

vs = VietSpeakLPCNet(); load_backbone_safe(vs, VS / "training" / "ckpt_D.pt"); vs.freeze_backbone(); vs = vs.to(dev)
for p in vs.g2.parameters():
    p.requires_grad = True
vs.g2.train()

items = []
for f in sorted(glob.glob(os.path.join(a.data, "v1", "*.npz"))):
    uid = os.path.basename(f)[:-4]
    z = np.load(f); y = np.load(os.path.join(a.data, "vs_feats", uid + ".npz"))
    it = {k: torch.from_numpy(np.asarray(z[k], np.int64))[None].to(dev) for k in ("ph", "tone", "pos", "bnd", "cls", "dur75")}
    it["logf0"] = torch.from_numpy(y["logf0"]).float().to(dev); it["vuv"] = torch.from_numpy(y["vuv"]).float().to(dev)
    with torch.no_grad():                                   # G1 đóng băng -> tính sẵn đầu vào G2
        h, _, en_p, tc = vs.g1(it["ph"], it["tone"], it["pos"], it["bnd"], it["cls"])
        i75 = torch.repeat_interleave(torch.arange(it["ph"].shape[1], device=dev), it["dur75"][0])
        it["inp"] = (h[:, :, i75], tc[:, :, i75], en_p[:, :, i75])
    items.append(it)
random.shuffle(items); val, train = items[: a.val], items[a.val:]
opt = torch.optim.AdamW(vs.g2.parameters(), lr=a.lr, weight_decay=0.01)


def losses(it):
    _, f0, vuv = vs.g2(*it["inp"])
    T = min(f0.shape[-1], len(it["logf0"]))
    f0, vuv, tf0, tv = f0[0, 0, :T], vuv[0, 0, :T], it["logf0"][:T], it["vuv"][:T]
    m = tv > 0.5
    lf = F.l1_loss(f0[m], tf0[m]) if m.any() else f0.sum() * 0
    lv = F.binary_cross_entropy(vuv.clamp(1e-5, 1 - 1e-5), tv)
    cents = (1200 / np.log(2) * (f0[m] - tf0[m]).abs().mean()).item() if m.any() else 0.0
    return lf, lv, cents, ((vuv > 0.5) == (tv > 0.5)).float().mean().item()


@torch.no_grad()
def evaluate():
    vs.g2.eval(); s = np.zeros(4); n = 0
    for it in val:
        lf, lv, c, acc = losses(it); s += [lf.item(), lv.item(), c, acc]; n += 1
    vs.g2.train(); return s / n


e = evaluate()
print(f"TRƯỚC: lệch cao độ {e[2]:.0f} cent | hữu/vô thanh đúng {e[3]*100:.1f}%", flush=True)
best = (e[0] + e[1], None); t0 = time.time()
for ep in range(1, a.epochs + 1):
    random.shuffle(train)
    for it in train:
        lf, lv, _, _ = losses(it); loss = lf + lv
        opt.zero_grad(); loss.backward(); opt.step()
    e = evaluate()
    print(f"vòng {ep}: lệch cao độ {e[2]:.0f} cent | hữu/vô thanh đúng {e[3]*100:.1f}% | {time.time()-t0:.0f}s", flush=True)
    if e[0] + e[1] < best[0]:
        best = (e[0] + e[1], {k: v.detach().cpu().clone() for k, v in vs.g2.state_dict().items()})
torch.save({"g2": best[1]}, os.path.join(a.data, "ckpt_v1", "g2.pt"))
print("XONG: lưu G2 tốt nhất -> ckpt_v1/g2.pt")
