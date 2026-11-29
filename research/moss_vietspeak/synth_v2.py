"""v2 (cách A): đọc bằng giọng CLONE từ audio mẫu — không train.

  .venv-tts\\Scripts\\python research\\moss_vietspeak\\synth_v2.py data\\v2\\ckpt_v2\\step30000.pt --ref data\\v2\\adam_top_top "Xin chào." -o ra.wav
--ref: thư mục giọng có spk.npz (tạo bằng spk_v2.py, cần .venv-zerotts vì dùng onnxruntime) hoặc file spk.npz.
"""
import argparse, os, sys, time
import numpy as np, soundfile as sf, torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from synth_v1 import ReaderV1, fx, MIN_FRAMES       # noqa: E402
from model_v1 import VSMossHead, fit_frames, f0_feat, RATIO  # noqa: E402


class ReaderV2(ReaderV1):
    def __init__(self, ckpt, dev="cuda"):
        nho = r"data/nho_ngot_ngao/ckpt_v1_f0/step20000.pt"        # G1.dur + G2 của giọng nho (dùng chung)
        super().__init__(nho if os.path.exists(nho) else ckpt, dev)
        ck = torch.load(ckpt, map_location=dev, weights_only=False)
        self.head = VSMossHead(use_f0=True, use_spk=True).to(dev).eval(); self.head.load_state_dict(ck["head"])
        self.mean, self.std, self.step = ck["mean"].to(dev), ck["std"].to(dev), ck["step"]
        self.F0_MU, self.F0_SD, self.G2_MU, self.G2_SD = ck["f0_mu"], ck["f0_sd"], ck["g2_mu"], ck["g2_sd"]

    @staticmethod
    def load_voice(ref):
        p = ref if ref.endswith(".npz") else os.path.join(ref, "spk.npz"); s = np.load(p)
        return {"emb": s["emb"][:1], "mu": float(s["f0_mu"]), "sd": float(s["f0_sd"])}

    @torch.no_grad()
    def say(self, text, voice, steps=8, temp=0.8, speed=1.0, cfg=2.0, f0_shift=0.0):
        ph, tone, pos, bnd, cls = self.tokens(text)
        _, dur_log, _, _ = self.vs.g1(ph, tone, pos, bnd, cls)
        dur75 = ((torch.exp(dur_log[0, 0]) - 1.0) / speed).round().long().clamp_min(MIN_FRAMES)
        dur100 = torch.from_numpy(fx.dur75_to_dur100(dur75.cpu().numpy())).to(self.dev)
        x, _, f0_75, vuv_75 = self.vs.backbone(ph, tone, pos, bnd, cls, dur75[None], dur100[None])
        T12 = -(-x.shape[-1] // RATIO)
        lf = (f0_75[0, 0].cpu().numpy() - self.G2_MU) / self.G2_SD * voice["sd"] + voice["mu"] + f0_shift * np.log(2) / 12
        f0 = f0_feat(lf, vuv_75[0, 0].cpu().numpy(), x.shape[-1], T12, self.F0_MU, self.F0_SD, fill=False).to(self.dev)
        emb = torch.from_numpy(voice["emb"]).float().to(self.dev)
        z = self.head.generate(fit_frames(x.transpose(1, 2), T12), steps=steps, temp=temp, cfg=cfg, f0=f0, emb=emb)
        s = (z[0] * self.std + self.mean).T[None]
        a = self.moss.quantizer.output_proj(s).float(); L = torch.tensor([a.shape[-1]], device=self.dev)
        for mod in self.moss.decoder:
            a, L = mod(a, L)
        a, L = self.moss._restore_channels_from_codec(a, L)
        return a[0].mean(0).float().cpu().numpy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("text")
    ap.add_argument("--ref", required=True); ap.add_argument("-o", "--out", default="ra.wav"); ap.add_argument("--speed", type=float, default=1.0)
    a = ap.parse_args()
    r = ReaderV2(a.ckpt); v = r.load_voice(a.ref); r.say("Xin chào.", v); torch.cuda.synchronize(); t0 = time.time()
    torch.manual_seed(0); y = r.say(a.text, v, speed=a.speed); torch.cuda.synchronize(); el = time.time() - t0
    sf.write(a.out, y, 48000); print(f"{len(y)/48000:.2f}s audio trong {el:.2f}s -> {a.out}")
