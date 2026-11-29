"""Sinh lại 19 câu ZeroTTS (đã sửa đuôi câu B-015) + chuẩn hoá −16 LUFS như VietSpeak. gen_zt.py <giọng> <đuôi tên file>"""
import sys, numpy as np, soundfile as sf
from concurrent.futures import ThreadPoolExecutor
from zerotts import ZeroTTS
sys.path[:0] = ["D:/phanmem/claude/doctiengviet/tools", "D:/phanmem/claude/LearningAI/tools"]
from zt_duoi import sua_duoi, tat_han, chuan_dau
import audio_core as ac
sys.stdout.reconfigure(encoding="utf-8")
O = "D:/phanmem/claude/doctiengviet/research/so_sanh_vietspeak_liquid"; v, duoi = sys.argv[1], sys.argv[2]
T = open(f"{O}/cau.txt", encoding="utf-8").read().split("\n")
tts = ZeroTTS(r"D:\models\zerotts_w4", intra_op_num_threads=2)
def doc(c):
    best = None
    for _ in range(6):
        y = sua_duoi(tts.synthesize(chuan_dau(c), voice=v, eoa_extra_frames=3).reshape(-1).astype(np.float32))
        if best is None or (tat_han(y), len(y)) > (tat_han(best), len(best)): best = y
        if len(y) / 48000 >= 0.17 * len(c.split()) and tat_han(y): break
    return best
np.random.seed(0)
with ThreadPoolExecutor(4) as ex: ys = list(ex.map(doc, T))
for i, y in enumerate(ys):
    sf.write(f"{O}/{('hoc' if i < 5 else 'moi' if i < 15 else 'ss')}_{i:02d}_{duoi}.wav", ac.chuan_hoa_phat(y, 48000, -16.0, -1.5, -2.0), 48000)
print(v, "xong", len(ys), "câu")
