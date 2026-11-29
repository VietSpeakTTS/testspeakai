"""Đọc bằng VietSpeak-MOSS v1.

  .venv-tts\\Scripts\\python research\\moss_vietspeak\\synth_v1.py <ckpt_v1.pt> "Xin chào." -o ra.wav
  ... --sontinh   đọc truyện Sơn Tinh     --speed 1.0   (>1 nhanh hơn)
"""
import argparse, os, re, sys, time
import numpy as np, soundfile as sf, torch
from transformers import AutoModel

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model_v1 import VietSpeakLPCNet, VSMossHead, load_backbone_safe, fit_frames, f0_feat, RATIO, VS   # noqa: E402
sys.path.insert(0, str(VS / "training" / "lpcnet"))
import features as fx                                                                       # noqa: E402
from vietspeak.frontend.phonemizer.g2p import text_to_phonemes                              # noqa: E402
from vietspeak.frontend.phonemizer import phoneme_set as ps                                 # noqa: E402
from vietspeak.frontend.normalizer.normalizer import Normalizer                             # noqa: E402

MIN_FRAMES, CLS_DA_HOC, SIL = 2, (0, 10), ps.PHONEMES.index("<sil>")


class ReaderV1:
    def __init__(self, ckpt, dev="cuda"):
        self.dev = dev
        self.vs = VietSpeakLPCNet(); load_backbone_safe(self.vs, VS / "training" / "ckpt_D.pt")
        self.vs.freeze_backbone(); self.vs = self.vs.to(dev).eval()
        dur_p = os.path.join(os.path.dirname(ckpt), "dur.pt")        # nhánh độ dài đã fine-tune cho giọng này
        if os.path.exists(dur_p):
            self.vs.g1.dur.load_state_dict(torch.load(dur_p, map_location=dev, weights_only=True)["dur"])
            print(f"nạp độ dài riêng của giọng: {dur_p}")
        g2_p = os.path.join(os.path.dirname(ckpt), "g2.pt")          # cao độ đã fine-tune cho giọng này
        if os.path.exists(g2_p):
            self.vs.g2.load_state_dict(torch.load(g2_p, map_location=dev, weights_only=True)["g2"])
            print(f"nạp cao độ riêng của giọng: {g2_p}")
        ck = torch.load(ckpt, map_location=dev, weights_only=False)
        self.use_f0 = bool(ck.get("use_f0", False)); self.f0_mu, self.f0_sd = ck.get("f0_mu"), ck.get("f0_sd")
        self.kind = ck.get("kind", "flow")
        if self.kind == "disc":                                          # đầu sinh MÃ rời rạc song song (model_disc)
            from model_disc import DiscHead
            self.head = DiscHead(use_f0=self.use_f0).to(dev).eval(); self.head.load_state_dict(ck["head"])
        elif self.kind == "liq":                                         # mã LiquidCodec (model_liq) — say() trả MÃ [T,12], giải mã ở .venv-codec
            from model_liq import LiqHead
            self.head = LiqHead(use_f0=self.use_f0).to(dev).eval(); self.head.load_state_dict(ck["head"])
        else:
            self.head = VSMossHead(use_f0=self.use_f0).to(dev).eval(); self.head.load_state_dict(ck["head"], strict=False)   # bản cũ chưa có `null` (CFG)
        self.mean, self.std, self.step = ck["mean"].to(dev), ck["std"].to(dev), ck["step"]
        self.codec = ck.get("codec", "moss")
        if self.codec == "liq":
            pass
        elif self.codec == "q3":                                         # Qwen3-TTS-Tokenizer-12Hz (24 kHz)
            sys.path.insert(0, r"D:/models/qwen3-tts-vi/vendor")
            from qwen_tts.inference.qwen3_tts_tokenizer import Qwen3TTSTokenizer
            self.q3 = Qwen3TTSTokenizer.from_pretrained(r"D:\models\qwen3-tts-vi\checkpoint-epoch-4\speech_tokenizer", device_map=dev).model.decoder
        else:
            self.moss = AutoModel.from_pretrained(r"D:\models\moss-audio-tokenizer-nano", trust_remote_code=True).eval().to(dev)
        self.norm = Normalizer()

    def tokens(self, text):
        self._words = [t.text for t in self.norm.normalize(text)]
        q = text_to_phonemes(" ".join(self._words))
        ph, tone, pos, bnd = list(q.ph_ids), list(q.tones), list(q.pos), list(q.bnd)
        cls = [c if c in CLS_DA_HOC else 0 for c in q.cls]
        for off, i in enumerate([i for i, b in enumerate(bnd) if b == 3]):   # <sil> ở chỗ ngắt cụm (như sil_trong_cau)
            j = i + off
            ph.insert(j, SIL); tone.insert(j, 0); pos.insert(j, 0); bnd.insert(j, 4); cls.insert(j, 10)
        return [torch.tensor(v, device=self.dev)[None] for v in (ph, tone, pos, bnd, cls)]

    @torch.no_grad()
    def load_prosody(self, folder):
        """Bộ sinh ngữ điệu flow matching (prosody_flow.py) thay G1.dur/G2 khi say(pros=True)."""
        from prosody_flow import Prosody
        self.pros = Prosody(folder, self.dev)

    def say(self, text, steps=8, temp=0.8, speed=1.0, cfg=1.0, f0_shift=0.0, pros=False, p_temp=0.8, p_cfg=1.5, f0_scale=1.0, pros_dur=True, d_temp=1.0, d_topk=50):
        """f0_shift: dịch cao độ (nửa cung) — chỉ có tác dụng với checkpoint có nhánh cao độ (use_f0).
        pros=True: độ dài + cao độ do bộ sinh flow (self.pros) quyết định, thay vì G1.dur/G2 (hồi quy, phẳng).
        pros_dur=False: bản LAI — độ dài vẫn từ G1 (ổn định), chỉ cao độ từ flow."""
        ph, tone, pos, bnd, cls = self.tokens(text)
        lf_p = None
        if pros:
            from prosody_flow import g1_feats
            st = None
            if self.pros.use_stress:
                from stress_vi import phone_stress
                st = phone_stress([ps.PHONEMES[p] for p in ph[0].tolist()], bnd[0].tolist(), self._words)
            durs_in = None
            if not pros_dur:
                _, dur_log, _, _ = self.vs.g1(ph, tone, pos, bnd, cls)
                durs_in = ((torch.exp(dur_log[0, 0]) - 1.0) / speed).round().long().clamp_min(MIN_FRAMES)
            dur75, lf_p = self.pros(g1_feats(self.vs, ph, tone, pos, bnd, cls, st), durs_in=durs_in, temp=p_temp, cfg=p_cfg, speed=speed, f0_scale=f0_scale)
        else:
            _, dur_log, _, _ = self.vs.g1(ph, tone, pos, bnd, cls)
            dur75 = ((torch.exp(dur_log[0, 0]) - 1.0) / speed).round().long().clamp_min(MIN_FRAMES)
        dur100 = torch.from_numpy(fx.dur75_to_dur100(dur75.cpu().numpy())).to(self.dev)
        x, _, f0_75, vuv_75 = self.vs.backbone(ph, tone, pos, bnd, cls, dur75[None], dur100[None])
        T12 = -(-x.shape[-1] // RATIO)
        f0 = None
        if self.use_f0:
            lf = (lf_p if lf_p is not None else f0_75[0, 0].cpu().numpy()) + f0_shift * np.log(2) / 12
            f0 = f0_feat(lf, vuv_75[0, 0].cpu().numpy(), x.shape[-1], T12, self.f0_mu, self.f0_sd, fill=False).to(self.dev)
        if self.kind == "liq":
            return self.head.generate(fit_frames(x.transpose(1, 2), T12), f0=f0, cfg=cfg, temp=d_temp, iters=steps).cpu().numpy()
        if self.kind == "disc":
            from train_utils import codes_to_lat
            codes = self.head.generate(fit_frames(x.transpose(1, 2), T12), f0=f0, cfg=cfg, temp=d_temp, top_k=d_topk)
            return self.decode_lat(codes_to_lat(codes.cpu().numpy()).T[None])
        z = self.head.generate(fit_frames(x.transpose(1, 2), T12), steps=steps, temp=temp, cfg=cfg, f0=f0)
        return self.decode_lat((z[0] * self.std + self.mean).T[None])

    @torch.no_grad()
    def decode_lat(self, s):
        """s [1, 512, T12] -> sóng 48 kHz (numpy)."""
        if self.codec == "q3":
            d = self.q3; h = d.pre_transformer(inputs_embeds=d.pre_conv(s.to(d.pre_conv.conv.weight.dtype)).transpose(1, 2)).last_hidden_state.permute(0, 2, 1)
            for blocks in d.upsample:
                for b in blocks: h = b(h)
            for b in d.decoder: h = b(h)
            import torchaudio.functional as AF
            return AF.resample(h.clamp(-1, 1)[0, 0].float(), 24000, 48000).cpu().numpy()
        a = self.moss.quantizer.output_proj(s).float(); L = torch.tensor([a.shape[-1]], device=self.dev)
        for mod in self.moss.decoder:
            a, L = mod(a, L)
        a, L = self.moss._restore_channels_from_codec(a, L)
        return a[0].mean(0).float().cpu().numpy()


def main():
    from common import SONTINH, hf_ratio
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("text", nargs="?"); ap.add_argument("-o", "--out", default="ra.wav")
    ap.add_argument("--sontinh", action="store_true"); ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.8); ap.add_argument("--speed", type=float, default=1.0)
    a = ap.parse_args()
    r = ReaderV1(a.ckpt); print(f"v1 checkpoint bước {r.step}")
    text = SONTINH if a.sontinh else a.text
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n", text) if s.strip()]
    r.say("Xin chào."); torch.cuda.synchronize(); t0 = time.time(); parts = []
    for s in sents:
        parts += [r.say(s, a.steps, a.temp, a.speed), np.zeros(int(48000 * 0.3), np.float32)]
    torch.cuda.synchronize(); el = time.time() - t0
    y = np.concatenate(parts); dur = len(y) / 48000; sf.write(a.out, y, 48000)
    print(f"{len(sents)} câu, {dur:.1f}s audio, {el:.2f}s -> {el/dur:.3f} giây/giây audio | HF {hf_ratio(y)*100:.2f}% -> {a.out}")


if __name__ == "__main__":
    main()
