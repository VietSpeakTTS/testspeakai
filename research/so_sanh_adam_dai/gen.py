"""Sinh 19 câu so sánh cho các bản clone Adam dai (ZeroTTS 4-bit, 4 câu song song, đọc lại nếu dừng sớm)."""
import sys, numpy as np, soundfile as sf
from concurrent.futures import ThreadPoolExecutor
from zerotts import ZeroTTS
import os as _os; sys.path.insert(0, 'D:/phanmem/claude/doctiengviet/tools'); from zt_duoi import sua_duoi, tat_han, chuan_dau
sys.stdout.reconfigure(encoding="utf-8")
O = "D:/phanmem/claude/doctiengviet/research/so_sanh_adam_dai"
T = open("D:/phanmem/claude/doctiengviet/research/so_sanh_vietspeak_liquid/cau.txt", encoding="utf-8").read().split("\n")
tts = ZeroTTS(r"D:\models\zerotts_w4", intra_op_num_threads=2)
for v in sys.argv[1:]:
    def doc(c):
        best = None
        for _ in range(6):
            y = tts.synthesize(chuan_dau(c), voice=v, eoa_extra_frames=3).reshape(-1).astype(np.float32); y = sua_duoi(y)
            if best is None or (tat_han(y), len(y)) > (tat_han(best), len(best)): best = y
            if len(y) / 48000 >= 0.17 * len(c.split()) and tat_han(y): break
        return best
    np.random.seed(0)
    with ThreadPoolExecutor(4) as ex: ys = list(ex.map(doc, T))
    for i, y in enumerate(ys):
        sf.write(f"{O}/{('hoc' if i < 5 else 'moi' if i < 15 else 'ss')}_{i:02d}_{v}_sua.wav", y, 48000)
    print(v, "xong", flush=True)
