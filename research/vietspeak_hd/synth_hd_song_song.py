"""THỬ NGHIỆM: VietSpeak-HD tính âm học NHIỀU CÂU CÙNG LÚC (luồng). Không sửa synth_hd.py (bản đang dùng).

Âm học (G1 + flow ngữ điệu + MelHead) trước đây chạy tuần tự từng câu, tensor nhỏ -> thêm luồng torch không nhanh hơn
(L-042). Ở đây: W câu song song, mỗi câu dùng ít luồng torch; phép tính torch nhả GIL nên chạy thật song song.
Vocos vẫn giải mã MỘT lần cho cả bài (nhiều luồng torch).

  .venv-tts/Scripts/python research/vietspeak_hd/synth_hd_song_song.py data/ngochuyen --flow data/ngochuyen/prosody_st \
        --file truyen.txt -o ra.wav --cau-cung-luc 4
"""
import argparse, re, sys, time, pathlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, soundfile as sf
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from synth_hd import VietSpeakHD, ac                                   # noqa: E402


class VietSpeakHDSongSong(VietSpeakHD):
    cau_cung_luc = 4

    @torch.no_grad()
    def say(self, text, speed=1.0, nghi=0.35):
        cau = [c.strip() for c in re.split(r"(?<=[.!?…])\s+|\n+", text) if c.strip()]
        if not cau:
            return np.zeros(0, np.float32)
        lang = torch.full((1, 100, int(nghi * 100)), float(np.log(1e-7)))
        if self.cau_cung_luc > 1 and len(cau) > 1:
            with ThreadPoolExecutor(self.cau_cung_luc) as ex:
                mels = list(ex.map(lambda c: self.mel(c, speed), cau))
        else:
            mels = [self.mel(c, speed) for c in cau]
        y = self.voc.decode(torch.cat([v for m in mels for v in (m, lang)], -1))[0].numpy()
        return ac.chuan_hoa_phat(y.astype(np.float32), 24000, getattr(self, "lufs", -20.0), -1.5, -2.0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("giong"); ap.add_argument("text", nargs="?"); ap.add_argument("--file")
    ap.add_argument("-o", "--out", default="ra_hd.wav"); ap.add_argument("--vocos"); ap.add_argument("--head", default="mel_head_f0_gan.pt")
    ap.add_argument("--flow"); ap.add_argument("--flow-steps", type=int, default=4); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cau-cung-luc", type=int, default=4); ap.add_argument("--lufs", type=float, default=-20.0)
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8")
    tts = VietSpeakHDSongSong(a.giong, a.vocos, threads=a.threads, head=a.head); tts.lufs = a.lufs; tts.cau_cung_luc = a.cau_cung_luc
    if a.flow: tts.dung_ngu_dieu_flow(a.flow); tts.flow_steps = a.flow_steps
    text = open(a.file, encoding="utf-8").read() if a.file else a.text
    t = time.perf_counter(); y = tts.say(text); el = time.perf_counter() - t
    sf.write(a.out, y, 24000); print(f"{a.out}: {len(y)/24000:.1f}s âm thanh trong {el:.1f}s (RTF {el/(len(y)/24000):.3f})")
