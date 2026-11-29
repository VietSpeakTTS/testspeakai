"""Fine-tune nhánh độ dài G1 (g1.dur) trên nhãn MFA của giọng mới — như --train-dur của VietSpeak.
Lý do: G1 đóng băng học trên giọng Mai, đoán phụ âm dài hơn thật 18% -> phụ âm nhoè ("ngắn lưỡi"), HF còn 0,52.

  .venv-tts\\Scripts\\python research\\moss_vietspeak\\train_dur_v1.py data\\nho_ngot_ngao --epochs 15
Lưu: data/<giọng>/ckpt_v1/dur.pt  (state_dict của g1.dur; ReaderV1 tự nạp nếu có)
"""
import argparse, glob, os, random, sys, time
import numpy as np, torch, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_v1 import VietSpeakLPCNet, load_backbone_safe, VS   # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--val", type=int, default=150)
a = ap.parse_args(); dev = "cuda"; random.seed(0); torch.manual_seed(0)

vs = VietSpeakLPCNet(); load_backbone_safe(vs, VS / "training" / "ckpt_D.pt"); vs.freeze_backbone(); vs = vs.to(dev)
for p in vs.g1.dur.parameters():
    p.requires_grad = True
vs.g1.dur.train()

items = []
for f in sorted(glob.glob(os.path.join(a.data, "v1", "*.npz"))):
    z = np.load(f)
    items.append({k: torch.from_numpy(np.asarray(z[k], np.int64))[None].to(dev)
                  for k in ("ph", "tone", "pos", "bnd", "cls", "dur75")})
random.shuffle(items); val, train = items[: a.val], items[a.val:]
opt = torch.optim.AdamW(vs.g1.dur.parameters(), lr=a.lr, weight_decay=0.01)


def run(it):
    _, dl, _, _ = vs.g1(it["ph"], it["tone"], it["pos"], it["bnd"], it["cls"])
    return dl[:, 0], torch.log(it["dur75"].float() + 1)


@torch.no_grad()
def evaluate():
    vs.g1.dur.eval(); l1 = ms = tot = 0.0; n = 0
    for it in val:
        p, t = run(it); l1 += F.l1_loss(p, t).item()
        pf = (torch.exp(p) - 1).round().clamp_min(2); tf = it["dur75"].float()
        ms += (pf - tf).abs().mean().item() * 13.33; tot += (pf.sum() / tf.sum()).item(); n += 1
    vs.g1.dur.train()
    return l1 / n, ms / n, tot / n


l1, ms, tot = evaluate()
print(f"TRƯỚC: L1 log {l1:.3f} | lệch TB {ms:.1f} ms/âm vị | tổng độ dài G1/MFA {tot:.2f}", flush=True)
best = (l1, None); t0 = time.time()
for ep in range(1, a.epochs + 1):
    random.shuffle(train)
    for it in train:
        p, t = run(it); loss = F.l1_loss(p, t)
        opt.zero_grad(); loss.backward(); opt.step()
    l1, ms, tot = evaluate()
    print(f"vòng {ep}: L1 log {l1:.3f} | lệch TB {ms:.1f} ms/âm vị | tổng G1/MFA {tot:.2f} | {time.time()-t0:.0f}s", flush=True)
    if l1 < best[0]:
        best = (l1, {k: v.detach().cpu().clone() for k, v in vs.g1.dur.state_dict().items()})
torch.save({"dur": best[1], "val_l1": best[0]}, os.path.join(a.data, "ckpt_v1", "dur.pt"))
print(f"XONG: lưu g1.dur tốt nhất (L1 {best[0]:.3f}) -> ckpt_v1/dur.pt")
