"""ZeroTTS GỐC (fp32, cài đặt mặc định, KHÔNG sửa gì) cho 19 câu — để so với bản đã sửa. Chuẩn hoá −16 LUFS cho công bằng."""
import sys, numpy as np, soundfile as sf
sys.path.insert(0, "D:/phanmem/claude/LearningAI/tools"); import audio_core as ac
from zerotts import ZeroTTS
N = "D:/phanmem/claude/doctiengviet/research/so_sanh_ngochuyen_sua"
T = open(f"{N}/cau.txt", encoding="utf-8").read().split("\n")
tts = ZeroTTS(r"D:\models\zerotts", intra_op_num_threads=8); np.random.seed(0)
for i, c in enumerate(T):
    y = tts.synthesize(c, voice="ngochuyen").reshape(-1).astype(np.float32)
    sf.write(f"{N}/{('hoc' if i < 5 else 'moi' if i < 15 else 'ss')}_{i:02d}_zerotts_goc.wav", ac.chuan_hoa_phat(y, 48000, -16.0, -1.5, -2.0), 48000)
print("xong")
