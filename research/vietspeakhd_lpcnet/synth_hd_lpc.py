"""VietSpeakHD-LPCNet — "tinh hoa" các bản trước, phát bằng LPCNet (16 kHz, siêu nhẹ).

  văn bản -> chuẩn hoá VietSpeak (số, công thức, LaTeX) + G2P + ĐỌC LIỀN (doc_lien 0,55)
          -> G1 (độ dài RIÊNG giọng: G1.dur)
          -> CAO ĐỘ: bộ sinh flow có nhấn (prosody_st, riêng giọng) thay G2
          -> đầu LPCNet (ckpt_lpcnet_gpu.pt của giọng) -> 18 phổ Bark + chu kỳ pitch + tương quan
             [--ep-cao-do: ÉP chu kỳ = 16000 / F0 flow trên khung hữu thanh -> cao độ đúng như flow]
          -> LPCNet (C) -> 16 kHz -> −20 LUFS

  .venv-tts/Scripts/python research/vietspeakhd_lpcnet/synth_hd_lpc.py data/ngochuyen --flow data/ngochuyen/prosody_st \
        --file truyen.txt -o ra.wav [--ep-cao-do] [--head-lpc ckpt_lpcnet_gan.pt]
"""
import argparse, pathlib, re, sys, time
import numpy as np, torch, soundfile as sf
LA = pathlib.Path("D:/phanmem/claude/LearningAI")
sys.path[:0] = [str(LA / "training/lpcnet"), str(LA / "tools"), str(LA / "shared"),
                "D:/phanmem/claude/doctiengviet/research/moss_vietspeak"]
import features as fx                                                   # noqa: E402
from synth import VietSpeakLPCNetTTS, MIN_FRAMES                      # noqa: E402
from model import _frame_pos                                          # noqa: E402
import audio_core as ac                                               # noqa: E402
from vietspeak.frontend.doc_lien import doc_lien                      # noqa: E402

SR = fx.SR_LPC                                                        # 16000


class VietSpeakHDLPC:
    def __init__(self, giong_dir, ckpt_lpc=None, threads=4):
        torch.set_num_threads(threads)
        g = pathlib.Path(giong_dir)
        ck = pathlib.Path(ckpt_lpc or (g / "ckpt_lpcnet_gpu.pt"))
        self.vs = VietSpeakLPCNetTTS(ck, threads=threads)
        self.f0_doi = torch.load(ck, map_location="cpu", weights_only=False).get("f0_doi")   # đầu train_f0_that.py
        self.pros, self.flow_steps, self.ep_cao_do, self.lufs, self.he_so_lien = None, 4, False, -20.0, None
        self.song_song = 1                                            # số câu phát LPCNet cùng lúc

    def dung_ngu_dieu_flow(self, thu_muc, steps=4):
        from prosody_flow import Prosody
        from vietspeak.frontend.normalizer.normalizer import Normalizer
        self.pros = Prosody(thu_muc, "cpu"); self.flow_steps = steps; self._norm = Normalizer()

    @torch.no_grad()
    def dac_trung(self, text, speed=1.0):
        """1 câu -> đặc trưng LPCNet [T100, 20]."""
        vs = self.vs; m = vs.m
        q = vs.front(text); t = vs.tokens(q)
        h, dur_log, en_p, tc = m.g1(t["ph"], t["tone"], t["pos"], t["bnd"], t["cls"])
        dur75 = ((torch.exp(dur_log[0, 0]) - 1.0) / max(speed, 1e-3)).round().long().clamp_min(MIN_FRAMES)
        dur75 = doc_lien(q.syllables, q.syl_idx, dur75, self.he_so_lien).round().long().clamp_min(MIN_FRAMES)
        dur100 = torch.from_numpy(fx.dur75_to_dur100(dur75.numpy())); n = t["ph"].shape[1]
        i75 = torch.repeat_interleave(torch.arange(n), dur75)
        _, f0_75, vuv_75 = m.g2(h[:, :, i75], tc[:, :, i75], en_p[:, :, i75])
        if self.pros is not None:                                   # cao độ flow (cùng thang với G2) thay G2
            from prosody_flow import g1_feats
            st = None
            if self.pros.use_stress:
                from stress_vi import phone_stress
                from vietspeak.frontend.phonemizer import phoneme_set as ps
                words = [w.text for w in self._norm.normalize(text)]
                st = phone_stress([ps.PHONEMES[p] for p in t["ph"][0].tolist()], t["bnd"][0].tolist(), words)
            _, lf = self.pros(g1_feats(m, t["ph"], t["tone"], t["pos"], t["bnd"], t["cls"], st),
                              durs_in=dur75, temp=0.8, cfg=1.5, steps=self.flow_steps)
            lf = torch.as_tensor(np.asarray(lf), dtype=f0_75.dtype)[None, None]
            T75 = f0_75.shape[-1]
            f0_75 = lf[..., :T75] if lf.shape[-1] >= T75 else torch.nn.functional.pad(
                lf, (0, T75 - lf.shape[-1]), mode="replicate")
        i100 = torch.repeat_interleave(torch.arange(n), dur100); T = i100.shape[0]
        f0 = torch.nn.functional.interpolate(f0_75, size=T, mode="linear", align_corners=False)
        vuv = torch.nn.functional.interpolate(vuv_75, size=T, mode="linear", align_corners=False)
        rel, inv = _frame_pos(dur100, torch.device("cpu"))
        f0_vao = f0 * 0.2 if self.f0_doi is None else 0.2 * self.f0_doi["S"] * (f0 - self.f0_doi["C"])
        x = torch.cat([h[:, :, i100], tc[:, :, i100], en_p[:, :, i100], f0_vao, vuv, rel, inv], dim=1)
        ceps_n, pitch_out, corr = m.head(x)
        period = m.head.period(pitch_out)
        if self.ep_cao_do:
            # ÉP cao độ: chu kỳ (mẫu @16 kHz) = SR / F0 (Hz). Chỉ khung HỮU THANH (vuv > 0,5); khung vô thanh giữ của đầu.
            hz = torch.exp(f0) if float(f0.mean()) < 20 else f0          # thang log Hz (G2/flow) -> Hz
            p = (SR / hz.clamp(60, 500)).clamp(32.0, 256.0)
            period = torch.where(vuv > 0.5, p, period)
        feat = m.head.pack(ceps_n, period, corr)[0].T.numpy()
        return np.ascontiguousarray(feat.astype(np.float32))

    def say(self, text, speed=1.0, nghi=0.35):
        cau = [c.strip() for c in re.split(r"(?<=[.!?…])\s+|\n+", text) if c.strip()]
        if not cau:
            return np.zeros(0, np.float32)
        lang = np.zeros(int(nghi * SR), np.float32)
        feats = [self.dac_trung(c, speed) for c in cau]               # âm học (torch) tuần tự, nhanh
        if self.song_song > 1 and len(cau) > 1:
            # LPCNet C (ctypes nhả GIL) -> mỗi luồng 1 bộ giải mã riêng, nhiều câu cùng lúc
            import threading
            from concurrent.futures import ThreadPoolExecutor
            import lpcnet_rt as rt
            tl = threading.local()

            def phat(f):
                if not hasattr(tl, "dec"):
                    tl.dec = rt.LPCNetDecoder()
                tl.dec.reset(); return tl.dec.decode(f)[rt.SYNTH_DELAY:].astype(np.float32)
            with ThreadPoolExecutor(self.song_song) as ex:
                am = list(ex.map(phat, feats))
        else:
            am = [self.vs.vocode(f).astype(np.float32) for f in feats]  # LPCNet từng câu (reset trạng thái)
        y = np.concatenate([v for a_ in am for v in (a_, lang)])
        return ac.chuan_hoa_phat(y, SR, self.lufs, -1.5, -2.0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("giong"); ap.add_argument("text", nargs="?")
    ap.add_argument("--file"); ap.add_argument("-o", "--out", default="ra_hd_lpc.wav")
    ap.add_argument("--flow", help="thư mục bộ sinh ngữ điệu flow (vd data/ngochuyen/prosody_st)")
    ap.add_argument("--flow-steps", type=int, default=4); ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--ep-cao-do", action="store_true", help="ép chu kỳ pitch theo F0 flow")
    ap.add_argument("--head-lpc", help="checkpoint đầu LPCNet (mặc định data/<giọng>/ckpt_lpcnet_gpu.pt)")
    ap.add_argument("--lufs", type=float, default=-20.0)
    ap.add_argument("--song-song", type=int, default=4, help="số câu phát LPCNet cùng lúc (luồng)")
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8")
    tts = VietSpeakHDLPC(a.giong, a.head_lpc); tts.ep_cao_do, tts.lufs, tts.song_song = a.ep_cao_do, a.lufs, a.song_song
    if a.flow:
        tts.dung_ngu_dieu_flow(a.flow, a.flow_steps)
    text = open(a.file, encoding="utf-8").read() if a.file else a.text
    t = time.perf_counter(); y = tts.say(text, a.speed); el = time.perf_counter() - t
    sf.write(a.out, y, SR); print(f"{a.out}: {len(y)/SR:.1f}s âm thanh trong {el:.1f}s (RTF {el/(len(y)/SR):.3f})")
