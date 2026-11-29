"""Test ZeroTTS (zeroweight-ai/ZeroTTS) - chạy CPU bằng ONNX.
Chạy: .venv-zerotts\\Scripts\\python test_zerotts.py [voice ...]
Giọng có sẵn: baotrang, giahuy, hamy, huuduc, kimoanh, maichi, quangminh, tiendat
"""
import os, sys, time
from zerotts import ZeroTTS

MODEL_DIR = r"D:\models\zerotts"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tts_output")
VOICES = sys.argv[1:] or ["maichi", "quangminh"]

STORY = (
    "Ngày xưa, vào đời Hùng Vương thứ mười tám, nhà vua có một người con gái tên là Mị Nương, người đẹp như hoa, tính nết hiền dịu. "
    "Vua cha muốn kén cho con một người chồng thật xứng đáng. "
    "Một hôm, có hai chàng trai đến cầu hôn. "
    "Một người ở vùng núi Tản Viên, tên là Sơn Tinh, có tài lạ: vẫy tay về phía đông, phía đông nổi cồn bãi; vẫy tay về phía tây, phía tây mọc lên từng dãy núi đồi. "
    "Người kia ở miền biển, tên là Thủy Tinh, tài năng cũng không kém: gọi gió, gió đến; hô mưa, mưa về. "
    "Vua Hùng không biết chọn ai, bèn ra điều kiện: ai đem sính lễ đến trước thì được rước Mị Nương về làm vợ. "
    "Sính lễ gồm một trăm ván cơm nếp, một trăm nệp bánh chưng, voi chín ngà, gà chín cựa, ngựa chín hồng mao. "
    "Sáng hôm sau, Sơn Tinh đến trước, mang đủ lễ vật và rước Mị Nương về núi. "
    "Thủy Tinh đến sau, không lấy được vợ, nổi giận đùng đùng, đem quân đuổi theo đòi cướp Mị Nương. "
    "Thần hô mưa, gọi gió, làm thành giông bão rung chuyển cả đất trời, dâng nước sông cuồn cuộn đánh Sơn Tinh. "
    "Nước ngập ruộng đồng, ngập nhà cửa, nước dâng lên lưng đồi, sườn núi. "
    "Sơn Tinh không hề nao núng, dùng phép lạ bốc từng quả đồi, dời từng dãy núi, dựng thành lũy đất ngăn chặn dòng nước lũ. "
    "Nước sông dâng lên bao nhiêu, đồi núi cao lên bấy nhiêu. "
    "Cuối cùng, Thủy Tinh đuối sức, đành phải rút quân về. "
    "Từ đó, oán nặng thù sâu, năm nào Thủy Tinh cũng làm mưa gió, bão lụt dâng nước đánh Sơn Tinh, nhưng lần nào cũng phải thua mà rút về."
)

os.makedirs(OUT_DIR, exist_ok=True)
t0 = time.time()
tts = ZeroTTS(MODEL_DIR, intra_op_num_threads=8)
print(f"Load model: {time.time() - t0:.1f}s | sample_rate={tts.sample_rate}")

import re
import numpy as np
sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", STORY) if s.strip()]

for v in VOICES:
    t0 = time.time()
    pause = np.zeros(int(tts.sample_rate * 0.4), dtype=np.float32)
    parts = []
    for s in sentences:  # từng câu một: decode cả đoạn dài một lần sẽ tràn RAM
        parts += [np.asarray(tts.synthesize(s, voice=v), dtype=np.float32).reshape(-1), pause]
    audio = np.concatenate(parts)
    el = time.time() - t0
    dur = audio.size / tts.sample_rate
    out = os.path.join(OUT_DIR, f"zerotts_son_tinh_{v}.wav")
    tts.save_audio(audio, out)
    print(f"{v}: {dur:.1f}s audio, mất {el:.1f}s (RTF {el / dur:.2f}) -> {out}")
