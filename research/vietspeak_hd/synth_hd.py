"""VietSpeak-HD — đọc: văn bản -> (VietSpeak: chuẩn hoá, âm vị, G1 độ dài, G2 cao độ) -> MelHead -> Vocos 24 kHz.

  .venv-tts\\Scripts\\python research\\vietspeak_hd\\synth_hd.py data\\ngochuyen "Văn bản..." -o ra.wav [--vocos ckpt_vocos\\vocos_hd.pt] [--speed 1.0]
  .venv-tts\\Scripts\\python research\\vietspeak_hd\\synth_hd.py data\\ngochuyen --file truyen.txt -o ra.wav
Không có --vocos: dùng Vocos gốc (chưa tinh chỉnh, hop 240) — để so trước/sau tinh chỉnh.
"""
import argparse, pathlib, re, sys, time
import numpy as np, torch, soundfile as sf
LA = pathlib.Path("D:/phanmem/claude/LearningAI")
sys.path[:0] = [str(LA / "training/lpcnet"), str(LA / "tools"), str(LA / "shared"), str(pathlib.Path(__file__).parent)]
import features as fx                                                   # noqa: E402
from synth import VietSpeakLPCNetTTS, MIN_FRAMES                      # noqa: E402
from model import _frame_pos                                          # noqa: E402
import audio_core as ac                                               # noqa: E402


def doc_lien(q, dur75, he_so=None):
    """Từ đọc liền ("đen ta", "an pha"...) — luật chung ở LearningAI vietspeak/frontend/doc_lien.py."""
    from vietspeak.frontend.doc_lien import doc_lien as _dl
    return _dl(q.syllables, q.syl_idx, dur75, he_so).round().long().clamp_min(MIN_FRAMES)


class VietSpeakHD:
    def __init__(self, giong_dir, vocos_ckpt=None, threads=4, head="mel_head.pt"):
        torch.set_num_threads(threads)
        g = pathlib.Path(giong_dir); ck = torch.load(g / "ckpt_hd" / head, map_location="cpu", weights_only=False)
        self.vs = VietSpeakLPCNetTTS(pathlib.Path(ck["bb"]), threads=1)           # chỉ dùng phần đọc (front/tokens/G1/G2)
        from mel_head import MelHead
        self.use_f0 = bool(ck.get("use_f0", False)); self.f0_mu, self.f0_sd = ck.get("f0_mu"), ck.get("f0_sd")
        self.head = MelHead(ck["dim"], use_f0=self.use_f0).eval(); self.head.load_state_dict(ck["head"]); self.mu, self.sd = ck["mu"], ck["sd"]
        from vocos import Vocos
        self.voc = Vocos.from_pretrained("charactr/vocos-mel-24khz"); self.voc.head.istft.hop_length = 240
        if vocos_ckpt:
            st = torch.load(vocos_ckpt, map_location="cpu")["gen"]
            self.voc.backbone.load_state_dict({k[9:]: v for k, v in st.items() if k.startswith("backbone.")})
            self.voc.head.load_state_dict({k[5:]: v for k, v in st.items() if k.startswith("head.")})
        self.voc.eval()

    def dung_ngu_dieu_flow(self, thu_muc):
        """Ngữ điệu LAI (D-018) như bản LiquidCodec: độ dài từ G1, CAO ĐỘ từ bộ sinh flow có nhấn (sea-g2p) thay cho G2."""
        sys.path.insert(0, "D:/phanmem/claude/doctiengviet/research/moss_vietspeak")
        from prosody_flow import Prosody
        self.pros = Prosody(thu_muc, "cpu"); self.flow_steps = 4
        from vietspeak.frontend.normalizer.normalizer import Normalizer
        self._norm = Normalizer()                                         # tạo 1 lần (trước đây tạo lại mỗi câu)

    @torch.no_grad()
    def mel(self, text, speed=1.0):
        q = self.vs.front(text); t = self.vs.tokens(q); m = self.vs.m
        h, dur_log, en_p, tc = m.g1(t["ph"], t["tone"], t["pos"], t["bnd"], t["cls"])
        dur75 = ((torch.exp(dur_log[0, 0]) - 1.0) / max(speed, 1e-3)).round().long().clamp_min(MIN_FRAMES)
        dur75 = doc_lien(q, dur75, getattr(self, "he_so_lien", None))
        dur100 = torch.from_numpy(fx.dur75_to_dur100(dur75.numpy())); n = t["ph"].shape[1]
        i75 = torch.repeat_interleave(torch.arange(n), dur75); _, f0_75, vuv_75 = m.g2(h[:, :, i75], tc[:, :, i75], en_p[:, :, i75])
        if getattr(self, "pros", None) is not None:                     # thay cao độ G2 bằng cao độ flow (cùng thang log Hz)
            from prosody_flow import g1_feats
            st = None
            if self.pros.use_stress:
                from stress_vi import phone_stress
                from vietspeak.frontend.phonemizer import phoneme_set as ps
                from vietspeak.frontend.normalizer.normalizer import Normalizer
                words = [w.text for w in self._norm.normalize(text)]
                st = phone_stress([ps.PHONEMES[p] for p in t["ph"][0].tolist()], t["bnd"][0].tolist(), words)
            _, lf = self.pros(g1_feats(m, t["ph"], t["tone"], t["pos"], t["bnd"], t["cls"], st), durs_in=dur75, temp=0.8, cfg=1.5,
                              steps=self.flow_steps)   # 4 bước: RTF 0,32->0,19, độ rộng cao độ giữ nguyên (313 vs 317 cent)
            lf = torch.as_tensor(np.asarray(lf), dtype=f0_75.dtype)[None, None]
            f0_75 = lf[..., : f0_75.shape[-1]] if lf.shape[-1] >= f0_75.shape[-1] else torch.nn.functional.pad(lf, (0, f0_75.shape[-1] - lf.shape[-1]), mode="replicate")
        i100 = torch.repeat_interleave(torch.arange(n), dur100); T = i100.shape[0]
        f0 = torch.nn.functional.interpolate(f0_75, size=T, mode="linear", align_corners=False)
        vuv = torch.nn.functional.interpolate(vuv_75, size=T, mode="linear", align_corners=False)
        rel, inv = _frame_pos(dur100, torch.device("cpu"))
        x = torch.cat([h[:, :, i100], tc[:, :, i100], en_p[:, :, i100], f0 * 0.2, vuv, rel, inv], dim=1)
        f0in = None
        if self.use_f0:                                                    # nhánh cao độ: F0 của flow (nếu bật) hoặc G2
            from mel_head import f0_dac_trung
            f0in = f0_dac_trung(f0_75[0, 0].numpy(), vuv_75[0, 0].numpy(), T, self.f0_mu, self.f0_sd, dien=False)[None]
        mel = self.head(x, None, f0in) * self.sd + self.mu                # [1,100,T]
        if getattr(self, "cat_lang", False):
            # CẮT LẶNG: trong khung âm <sil> (biết chính xác từ âm vị + độ dài), sau 30 ms đầu ép phổ TẮT HẲN (−40 dB trong 60 ms).
            # MelHead hay để tiếng "lịm dần" mức nhỏ ở đây -> tai nghe thành VỌNG / KÉO LÊ (đuôi dài hơn bản thu ~270 ms, L-036).
            from vietspeak.frontend.phonemizer import phoneme_set as ps
            sil = (t["ph"][0] == ps.PHONEMES.index("<sil>")).numpy()
            k = np.zeros(T, np.float32); s = 0
            for is_sil, d in zip(sil, dur100.tolist()):
                if is_sil: k[s:s + d] = np.clip((np.arange(d) - 3) / 6, 0, 1)
                s += d
            A = float(np.log(10 ** (40 / 20)))                                # 40 dB theo biên độ (log-mel power=1)
            mel = torch.maximum(mel - A * torch.from_numpy(k)[None, None, : mel.shape[-1]], torch.tensor(float(np.log(1e-7))))
        return mel

    @torch.no_grad()
    def say(self, text, speed=1.0, nghi=0.35):
        """Mọi câu -> phổ mel nối liền (chèn khung LẶNG cho khoảng nghỉ) -> MỘT lần giải mã Vocos (nhanh hơn gọi lẻ từng câu)."""
        cau = [c.strip() for c in re.split(r"(?<=[.!?…])\s+|\n+", text) if c.strip()]
        if not cau: return np.zeros(0, np.float32)
        lang = torch.full((1, 100, int(nghi * 100)), float(np.log(1e-7)))  # log-mel của im lặng (safe_log kẹp 1e-7)
        mels = []
        for c in cau:
            mels += [self.mel(c, speed), lang]
        y = self.voc.decode(torch.cat(mels, -1))[0].numpy()
        if getattr(self, "nen_duoi", False):                                 # ép phần lịm dần sau khi dứt tiếng tắt nhanh hơn
            sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tools")); from nen_duoi import nen_duoi
            y = nen_duoi(y.astype(np.float32), 24000)
        # Độ to mặc định −20 LUFS (audit 2026-12-01): −16 to hơn bản thu 7 dB làm lộ khuyết điểm nhỏ; −23 = bằng bản thu.
        return ac.chuan_hoa_phat(y.astype(np.float32), 24000, getattr(self, "lufs", -20.0), -1.5, -2.0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("giong"); ap.add_argument("text", nargs="?"); ap.add_argument("--file")
    ap.add_argument("-o", "--out", default="ra_hd.wav"); ap.add_argument("--vocos"); ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--head", default="mel_head_f0_gan.pt", help="mặc định MelHead-GAN (nhánh F0 + GAN, audit 2026-12-01); mel_head_f0.pt = bản cũ (rollback)")
    ap.add_argument("--lufs", type=float, default=-20.0, help="độ to đầu ra (LUFS); bản thu gốc -23")
    ap.add_argument("--flow-steps", type=int, default=4, help="số bước bộ sinh flow (4: RTF ~0,2; CER như 10 bước — chênh chỉ là dao động ±1,5%)")
    ap.add_argument("--flow", help="thư mục bộ sinh ngữ điệu flow (vd data/ngochuyen/prosody_st): cao độ flow thay G2")
    # Hậu xử lý: MẶC ĐỊNH TẮT — audit 2026-12-01 đo MelHead-GAN đã tắt tiếng như bản thu (không cần che lỗi)
    ap.add_argument("--cat-lang", action="store_true", help="(tuỳ chọn) ép phổ tắt hẳn trong khung <sil>")
    ap.add_argument("--nen-duoi", action="store_true", help="(tuỳ chọn) nén đuôi sau khi dứt tiếng")
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8")
    tts = VietSpeakHD(a.giong, a.vocos, head=a.head)
    tts.cat_lang, tts.nen_duoi, tts.lufs = a.cat_lang, a.nen_duoi, a.lufs
    if a.flow: tts.dung_ngu_dieu_flow(a.flow); tts.flow_steps = a.flow_steps
    text = open(a.file, encoding="utf-8").read() if a.file else a.text
    t = time.perf_counter(); y = tts.say(text, a.speed); el = time.perf_counter() - t
    sf.write(a.out, y, 24000); print(f"{a.out}: {len(y)/24000:.1f}s âm thanh trong {el:.1f}s (RTF {el/(len(y)/24000):.3f})")
