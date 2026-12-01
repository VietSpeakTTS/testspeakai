"""Dữ liệu train NSF-HiFiGAN: data/<giọng>/nsf/<id>.npz {wav [T*240] f16, mel [100,T] f16 (thật), gta [100,T] f16 (MelHead-GAN
dự đoán, nhịp + F0 THẬT), f0 [T] f32 (Hz, 0 = vô thanh, 100 khung/s)}.

  .venv-tts\\Scripts\\python research\\vietspeak_hd\\chuan_bi_nsf.py data\\ngochuyen [--head mel_head_f0_gan.pt]
"""
import argparse, glob, pathlib, sys, time
import numpy as np, torch
LA = pathlib.Path("D:/phanmem/claude/LearningAI")
sys.path[:0] = [str(LA / "training/lpcnet"), str(LA / "tools"), str(LA / "shared"), str(pathlib.Path(__file__).parent)]
sys.stdout.reconfigure(encoding="utf-8")
from model import VietSpeakLPCNet                                     # noqa: E402
from mel_head import MelHead, f0_dac_trung                             # noqa: E402
from nsf_hifigan import f0_hz_100                                      # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("--head", default="mel_head_f0_gan.pt")
a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"
D = pathlib.Path(a.data); O = D / "nsf"; O.mkdir(exist_ok=True)
ck = torch.load(D / "ckpt_hd" / a.head, map_location="cpu", weights_only=False)
G = MelHead(ck["dim"], use_f0=True).to(dev).eval(); G.load_state_dict(ck["head"]); MU, SD = ck["mu"].to(dev), ck["sd"].to(dev)
vs = VietSpeakLPCNet(pitch_mode="reg"); vs.load_state_dict(torch.load(ck["bb"], map_location="cpu", weights_only=False)["model"]); vs = vs.to(dev).eval()
t0 = time.time(); n = 0
with torch.no_grad():
    for f in sorted(glob.glob(str(D / "hd" / "*.npz"))):
        z = np.load(f); y = np.load(D / "vs_feats" / pathlib.Path(f).name)
        g = {k: torch.from_numpy(np.asarray(z[k], np.int64))[None].to(dev) for k in ("ph", "tone", "pos", "bnd", "cls", "dur75", "dur100")}
        x, *_ = vs.backbone(g["ph"], g["tone"], g["pos"], g["bnd"], g["cls"], g["dur75"], g["dur100"])
        T = min(x.shape[2], z["mel"].shape[1])
        fr = f0_dac_trung(y["logf0"], y["vuv"], T, ck["f0_mu"], ck["f0_sd"]).to(dev)
        gta = (G(x[:, :, :T], None, fr[None]) * SD + MU)[0].cpu().numpy()
        np.savez(O / pathlib.Path(f).name, wav=z["wav"][: T * 240], mel=z["mel"][:, :T], gta=gta.astype(np.float16),
                 f0=f0_hz_100(y["logf0"], y["vuv"], T)); n += 1
print(f"{n} câu -> {O} ({time.time()-t0:.0f}s, MelHead {a.head})")
