"""So tốc độ CÔNG BẰNG: VietSpeak-HD (mel + Vocos 24 kHz) vs VietSpeakHD-LPCNet (16 kHz), cùng giọng/văn bản/máy/số luồng CPU.

  .venv-tts/Scripts/python research/vietspeakhd_lpcnet/do_toc_do.py data/ngochuyen --file van_ban.txt --threads 4
Đo: thời gian nạp, độ trễ câu ĐẦU (âm học + phát), toàn văn (trung vị 2 lần sau 1 lần làm nóng), tách âm học / phát.
"""
import argparse, re, statistics, sys, time, pathlib
import numpy as np, torch
sys.stdout.reconfigure(encoding="utf-8")
R = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "vietspeak_hd"), str(R / "vietspeakhd_lpcnet")]

ap = argparse.ArgumentParser(); ap.add_argument("giong"); ap.add_argument("--file", required=True)
ap.add_argument("--threads", type=int, default=4); ap.add_argument("--ban", default="hd,lpc1,lpcN")
a = ap.parse_args()
text = open(a.file, encoding="utf-8").read()
cau = [c.strip() for c in re.split(r"(?<=[.!?…])\s+|\n+", text) if c.strip()]
G = pathlib.Path(a.giong); FLOW = G / "prosody_st"


def do(ten, nap, am_hoc, phat, sr):
    t = time.perf_counter(); obj = nap(); t_nap = time.perf_counter() - t
    torch.manual_seed(0); np.random.seed(0)
    f = am_hoc(obj, cau[0]); phat(obj, [f])                              # làm nóng
    t = time.perf_counter(); f = am_hoc(obj, cau[0]); y = phat(obj, [f]); tre = time.perf_counter() - t
    lan = []
    for _ in range(2):
        t = time.perf_counter(); fs = [am_hoc(obj, c) for c in cau]; t1 = time.perf_counter()
        y = phat(obj, fs); t2 = time.perf_counter(); lan.append((t1 - t, t2 - t1))
    ah = statistics.median(x[0] for x in lan); ph = statistics.median(x[1] for x in lan); dai = len(y) / sr
    print(f"{ten:28s} nạp {t_nap:5.1f}s | câu đầu {tre*1000:5.0f} ms | toàn văn {ah+ph:5.1f}s "
          f"(âm học {ah:4.1f} + phát {ph:4.1f}) | âm thanh {dai:5.1f}s | RTF {(ah+ph)/dai:.3f}", flush=True)


if "hd" in a.ban:
    from synth_hd import VietSpeakHD

    def nap_hd():
        t = VietSpeakHD(str(G), head="mel_head_f0_gan.pt", threads=a.threads); t.dung_ngu_dieu_flow(str(FLOW)); t.flow_steps = 4
        torch.set_num_threads(a.threads); return t
    lang = torch.full((1, 100, 35), float(np.log(1e-7)))

    @torch.no_grad()
    def phat_hd(t, fs):
        return t.voc.decode(torch.cat([v for m in fs for v in (m, lang)], -1))[0].numpy()
    do(f"HD (mel+Vocos) {a.threads} luồng", nap_hd, lambda t, c: t.mel(c), phat_hd, 24000)

from synth_hd_lpc import VietSpeakHDLPC                                 # noqa: E402
for ten, ss in [("lpc1", 1), ("lpcN", a.threads)]:
    if ten not in a.ban:
        continue

    def nap_lpc(ss=ss):
        t = VietSpeakHDLPC(str(G), str(G / "ckpt_lpcnet_f0.pt"), threads=a.threads); t.dung_ngu_dieu_flow(str(FLOW), 4)
        t.song_song = ss; return t

    def phat_lpc(t, fs):
        import threading
        from concurrent.futures import ThreadPoolExecutor
        import lpcnet_rt as rt
        if t.song_song <= 1 or len(fs) == 1:
            return np.concatenate([t.vs.vocode(f) for f in fs])
        tl = threading.local()

        def p(f):
            if not hasattr(tl, "d"): tl.d = rt.LPCNetDecoder()
            tl.d.reset(); return tl.d.decode(f)[rt.SYNTH_DELAY:]
        with ThreadPoolExecutor(t.song_song) as ex:
            return np.concatenate(list(ex.map(p, fs)))
    do(f"HD-LPCNet phát {ss} luồng", nap_lpc, lambda t, c: t.dac_trung(c), phat_lpc, 16000)
