"""Sinh 100 câu thử bỏ chữ: gen.py goc|sua  (goc = ZeroTTS fp32 mặc định; sua = 4-bit + mọi bản sửa của zerotts_nhanh)."""
import sys, time, numpy as np, soundfile as sf
from concurrent.futures import ThreadPoolExecutor
from zerotts import ZeroTTS
sys.path[:0] = ["D:/phanmem/claude/doctiengviet/tools"]
from zt_duoi import sua_duoi, tat_han, chuan_dau
sys.stdout.reconfigure(encoding="utf-8")
D = "D:/phanmem/claude/doctiengviet/research/thu_bo_chu"; M = sys.argv[1]
T = open(f"{D}/cau.txt", encoding="utf-8").read().split("\n")
import os; os.makedirs(f"{D}/{M}", exist_ok=True)
if M == "goc":
    tts = ZeroTTS(r"D:\models\zerotts", intra_op_num_threads=8); doc = lambda c: tts.synthesize(c, voice="ngochuyen").reshape(-1); W = 1
else:
    tts = ZeroTTS(r"D:\models\zerotts_w4", intra_op_num_threads=2); W = 4
    def doc(c):
        best = None
        for _ in range(6):
            y = sua_duoi(tts.synthesize(chuan_dau(c), voice="ngochuyen", eoa_extra_frames=3).reshape(-1).astype(np.float32))
            if best is None or (tat_han(y), len(y)) > (tat_han(best), len(best)): best = y
            if len(y) / 48000 >= 0.17 * len(c.split()) and tat_han(y): break
        return best
np.random.seed(0); t = time.perf_counter()
with ThreadPoolExecutor(W) as ex: ys = list(ex.map(doc, T))
for i, y in enumerate(ys): sf.write(f"{D}/{M}/{i:03d}.wav", y, 48000)
print(M, f"xong {len(ys)} câu, {time.perf_counter()-t:.0f}s")
