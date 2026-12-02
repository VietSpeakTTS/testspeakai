"""THỬ NGHIỆM: VietSpeak-HD tính âm học bằng NHIỀU TIẾN TRÌNH (mỗi tiến trình 1 bản G1 + flow + MelHead, 1 luồng torch).
Luồng (synth_hd_song_song.py) không nhanh hơn vì GIL (nhiều phép tính nhỏ). Tiến trình: không chung GIL.
Tiến trình chính: Vocos giải mã 1 lần cho cả bài. Hợp cho DỊCH VỤ (nạp 1 lần, giữ pool).
  .venv-tts/Scripts/python research/vietspeak_hd/hd_nhieu_tien_trinh.py data/ngochuyen --flow data/ngochuyen/prosody_st --file truyen.txt -o ra.wav -p 4
"""
import argparse, re, sys, time, pathlib
import multiprocessing as mp
import numpy as np, torch
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

_TTS = None


def _khoi_tao(giong, head, flow, steps):
    global _TTS
    torch.set_num_threads(1)
    from synth_hd import VietSpeakHD
    _TTS = VietSpeakHD(giong, head=head, threads=1)
    if flow:
        _TTS.dung_ngu_dieu_flow(flow); _TTS.flow_steps = steps


def _mel(args):
    c, speed = args
    return _TTS.mel(c, speed).numpy()


class HDNhieuTienTrinh:
    def __init__(self, giong, flow=None, head="mel_head_f0_gan.pt", p=4, threads_vocos=4, steps=4, vocos=None):
        ctx = mp.get_context("spawn")
        self.pool = ctx.Pool(p, _khoi_tao, (giong, head, flow, steps))
        torch.set_num_threads(threads_vocos)
        from vocos import Vocos
        self.voc = Vocos.from_pretrained("charactr/vocos-mel-24khz"); self.voc.head.istft.hop_length = 240
        if vocos:                                                         # Vocos tinh chỉnh riêng giọng (QUY_TRINH bước 6)
            st = torch.load(vocos, map_location="cpu")["gen"]
            self.voc.backbone.load_state_dict({k[9:]: v for k, v in st.items() if k.startswith("backbone.")})
            self.voc.head.load_state_dict({k[5:]: v for k, v in st.items() if k.startswith("head.")})
        self.voc.eval()
        self.pool.map(_mel, [("Xin chào.", 1.0)] * p)                  # làm nóng mọi tiến trình

    @torch.no_grad()
    def say(self, text, speed=1.0, nghi=0.35, chi_tiet=False):
        cau = [c.strip() for c in re.split(r"(?<=[.!?…])\s+|\n+", text) if c.strip()]
        t0 = time.perf_counter()
        mels = self.pool.map(_mel, [(c, speed) for c in cau], chunksize=1)
        t1 = time.perf_counter()
        lang = np.full((1, 100, int(nghi * 100)), np.log(1e-7), np.float32)
        y = self.voc.decode(torch.from_numpy(np.concatenate([v for m in mels for v in (m, lang)], -1)))[0].numpy()
        t2 = time.perf_counter()
        return (y, t1 - t0, t2 - t1) if chi_tiet else y

    def close(self):
        self.pool.close(); self.pool.join()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("giong"); ap.add_argument("--file", required=True); ap.add_argument("-o", "--out")
    ap.add_argument("--flow"); ap.add_argument("-p", type=int, default=4); ap.add_argument("--threads-vocos", type=int, default=4)
    ap.add_argument("--vocos", help="vd data/<giọng>/ckpt_hd/vocos_hd_best.pt")
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8")
    t = time.perf_counter(); tts = HDNhieuTienTrinh(a.giong, a.flow, p=a.p, threads_vocos=a.threads_vocos, vocos=a.vocos); nap = time.perf_counter() - t
    text = open(a.file, encoding="utf-8").read(); kq = []
    for _ in range(2):
        t = time.perf_counter(); y, ah, ph = tts.say(text, chi_tiet=True); kq.append((time.perf_counter() - t, ah, ph))
    tg, ah, ph = sorted(kq)[0]
    print(f"{a.p} tiến trình: nạp {nap:.1f}s | toàn văn {tg:.1f}s (âm học {ah:.1f} + Vocos {ph:.1f}) | RTF {tg/(len(y)/24000):.3f}", flush=True)
    if a.out:
        import soundfile as sf
        sys.path.insert(0, "D:/phanmem/claude/LearningAI/tools"); import audio_core as ac
        sf.write(a.out, ac.chuan_hoa_phat(y.astype(np.float32), 24000, -20.0, -1.5, -2.0), 24000)
    tts.close()
