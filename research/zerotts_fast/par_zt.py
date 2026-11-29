"""Đọc SONG SONG nhiều câu với 1 ZeroTTS dùng chung (ORT run() an toàn đa luồng, nhả GIL).
  par_zt.py <model_dir> <số luồng song song> <intra threads>
"""
import sys, os, time, numpy as np
from concurrent.futures import ThreadPoolExecutor
from zerotts import ZeroTTS
sys.stdout.reconfigure(encoding="utf-8")
src = open(os.path.join(os.path.dirname(__file__), "..", "moss_vietspeak", "eval_asr.py"), encoding="utf-8").read()
ns = {}; exec(src[src.index("NOVEL"):src.index("]", src.index("NOVEL")) + 1], ns); NOVEL = ns["NOVEL"]
md, W, TH = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
tts = ZeroTTS(md, intra_op_num_threads=TH)
np.random.seed(0)
t = time.perf_counter()
with ThreadPoolExecutor(W) as ex:
    ys = list(ex.map(lambda c: tts.synthesize(c, voice="nho_clone").reshape(-1), NOVEL))
el = time.perf_counter() - t; d = sum(len(y) for y in ys) / 48000
print(f"{os.path.basename(md)} song song {W} x {TH} luồng: {el:.1f}s cho {d:.1f}s audio -> RTF {el/d:.2f}")
