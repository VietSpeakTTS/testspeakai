"""Tốc độ ZeroTTS (gốc / 4-bit) trên CPU, 19 câu: lần lượt và 4 câu song song. bench_zt.py <model_dir> <luồng> <song song>"""
import sys, time, numpy as np
from concurrent.futures import ThreadPoolExecutor
from zerotts import ZeroTTS
sys.stdout.reconfigure(encoding="utf-8")
tts = ZeroTTS(sys.argv[1], intra_op_num_threads=int(sys.argv[2])); W = int(sys.argv[3])
T = open("D:/phanmem/claude/doctiengviet/research/so_sanh_vietspeak_liquid/cau.txt", encoding="utf-8").read().split("\n")
np.random.seed(0); t = time.perf_counter()
with ThreadPoolExecutor(W) as ex: ys = list(ex.map(lambda s: tts.synthesize(s, voice="ngochuyen").reshape(-1), T))
el = time.perf_counter() - t; d = sum(len(y) for y in ys) / 48000
print(f"ZeroTTS {sys.argv[1].split('/')[-1]} {W} câu song song x {sys.argv[2]} luồng: {el:.1f}s cho {d:.1f}s audio (RTF {el/d:.3f})")
