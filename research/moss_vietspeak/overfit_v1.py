"""Phép thử overfit v1: train đầu MOSS trên N câu, đọc lại ĐÚNG N câu đó bằng độ dài MFA.
Nếu Whisper không nghe ra chữ ở đây thì còn lỗi pipeline — KHÔNG train cả bộ.

  .venv-tts\\Scripts\\python research\\moss_vietspeak\\overfit_v1.py data\\nho_ngot_ngao --n 16 --steps 1500
Ra: research/moss_vietspeak/out_v1/overfit/*.wav + meta.json (chấm bằng eval_asr.py asr <thư mục>)
"""
import argparse, glob, json, os, sys, time
import numpy as np, soundfile as sf, torch
from transformers import AutoModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_v1 import VietSpeakLPCNet, VSMossHead, load_backbone_safe, fit_frames, RATIO, VS   # noqa: E402
from train_utils import codes_to_lat                                                          # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("--n", type=int, default=16); ap.add_argument("--steps", type=int, default=1500)
a = ap.parse_args()
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out_v1", "overfit"); os.makedirs(OUT, exist_ok=True)
dev = "cuda"; torch.manual_seed(0)

vs = VietSpeakLPCNet(); load_backbone_safe(vs, VS / "training" / "ckpt_D.pt"); vs.freeze_backbone(); vs = vs.to(dev).eval()
files = sorted(glob.glob(os.path.join(a.data, "v1", "*.npz")))[:: 97][: a.n]
items = []
for f in files:
    z = np.load(f)
    t = lambda k: torch.from_numpy(np.asarray(z[k], np.int64))[None].to(dev)
    with torch.no_grad():
        x, *_ = vs.backbone(t("ph"), t("tone"), t("pos"), t("bnd"), t("cls"), t("dur75"), t("dur100"))
    lat = codes_to_lat(z["codes"])
    items.append({"id": os.path.basename(f)[:-4], "text": str(z["text"]),
                  "x": fit_frames(x.transpose(1, 2), lat.shape[0]), "z": lat})
allz = torch.cat([it["z"] for it in items]); mean, std = allz.mean(0), allz.std(0).clamp(min=1e-3)

head = VSMossHead().to(dev)
opt = torch.optim.AdamW(head.parameters(), lr=3e-4)
T = max(len(it["z"]) for it in items)
X = torch.zeros(len(items), T * RATIO, items[0]["x"].shape[-1], device=dev); Z = torch.zeros(len(items), T, 512, device=dev)
for i, it in enumerate(items):
    n = len(it["z"]); X[i, : n * RATIO] = it["x"][0]; Z[i, :n] = (it["z"] - mean) / std
TL = torch.tensor([len(it["z"]) for it in items], device=dev)
t0 = time.time()
for s in range(1, a.steps + 1):
    loss = head.loss(X, Z, TL)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step()
    if s % 250 == 0:
        print(f"bước {s} flow={loss.item():.3f} {time.time()-t0:.0f}s", flush=True)

head.eval()
moss = AutoModel.from_pretrained(r"D:\models\moss-audio-tokenizer-nano", trust_remote_code=True).eval().to(dev)
meta = []
for it in items:
    zg = head.generate(it["x"], steps=8, temp=0.8)
    s_ = (zg[0] * std + mean).T[None]
    with torch.no_grad():
        aud = moss.quantizer.output_proj(s_).float(); L = torch.tensor([aud.shape[-1]], device=dev)
        for mod in moss.decoder:
            aud, L = mod(aud, L)
        aud, L = moss._restore_channels_from_codec(aud, L)
    f = f"overfit_{it['id']}.wav"; sf.write(os.path.join(OUT, f), aud[0].mean(0).cpu().numpy(), 48000)
    meta.append({"group": "seen", "file": f, "text": it["text"]})
json.dump(meta, open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"XONG: {len(items)} câu -> {OUT}")
