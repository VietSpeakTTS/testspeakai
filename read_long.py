"""Đọc đoạn văn dài: tách theo câu, sinh từng câu rồi ghép lại (tránh đọc sót khi câu quá dài).
Chạy: .venv-tts\\Scripts\\python read_long.py [speaker] [instruct]
"""
import sys, os, re, time
import numpy as np
import torch
import soundfile as sf

MODEL_DIR = r"D:\models\qwen3-tts-vi"
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(MODEL_DIR, "vendor"))
from qwen_tts import Qwen3TTSModel

SPEAKER = sys.argv[1] if len(sys.argv) > 1 else "kore"
INSTRUCT = sys.argv[2] if len(sys.argv) > 2 else "giọng kể chuyện, chậm rãi, truyền cảm"

STORY = """
Ngày xưa, vào đời Hùng Vương thứ mười tám, nhà vua có một người con gái tên là Mị Nương, người đẹp như hoa, tính nết hiền dịu.
Vua cha muốn kén cho con một người chồng thật xứng đáng.
Một hôm, có hai chàng trai đến cầu hôn.
Một người ở vùng núi Tản Viên, tên là Sơn Tinh, có tài lạ: vẫy tay về phía đông, phía đông nổi cồn bãi; vẫy tay về phía tây, phía tây mọc lên từng dãy núi đồi.
Người kia ở miền biển, tên là Thủy Tinh, tài năng cũng không kém: gọi gió, gió đến; hô mưa, mưa về.
Vua Hùng không biết chọn ai, bèn ra điều kiện: ai đem sính lễ đến trước thì được rước Mị Nương về làm vợ.
Sính lễ gồm một trăm ván cơm nếp, một trăm nệp bánh chưng, voi chín ngà, gà chín cựa, ngựa chín hồng mao.
Sáng hôm sau, Sơn Tinh đến trước, mang đủ lễ vật và rước Mị Nương về núi.
Thủy Tinh đến sau, không lấy được vợ, nổi giận đùng đùng, đem quân đuổi theo đòi cướp Mị Nương.
Thần hô mưa, gọi gió, làm thành giông bão rung chuyển cả đất trời, dâng nước sông cuồn cuộn đánh Sơn Tinh.
Nước ngập ruộng đồng, ngập nhà cửa, nước dâng lên lưng đồi, sườn núi.
Sơn Tinh không hề nao núng, dùng phép lạ bốc từng quả đồi, dời từng dãy núi, dựng thành lũy đất ngăn chặn dòng nước lũ.
Nước sông dâng lên bao nhiêu, đồi núi cao lên bấy nhiêu.
Cuối cùng, Thủy Tinh đuối sức, đành phải rút quân về.
Từ đó, oán nặng thù sâu, năm nào Thủy Tinh cũng làm mưa gió, bão lụt dâng nước đánh Sơn Tinh, nhưng lần nào cũng phải thua mà rút về.
"""

sentences = [s.strip() for s in STORY.strip().splitlines() if s.strip()]

t0 = time.time()
tts = Qwen3TTSModel.from_pretrained(os.path.join(MODEL_DIR, "checkpoint-epoch-4"),
                                    device_map="cpu", dtype=torch.float16, attn_implementation="sdpa")
DEV = torch.device("cuda:0")
tts.model.to(DEV); tts.device = DEV
st = tts.model.speech_tokenizer
st.model.to("cpu", torch.float32); st.device = torch.device("cpu")
torch.cuda.empty_cache()
print(f"Load model: {time.time() - t0:.1f}s | speaker={SPEAKER} | instruct={INSTRUCT}")

chunks, sr = [], 24000
t_all = time.time()
for i, s in enumerate(sentences, 1):
    t0 = time.time()
    wavs, sr = tts.generate_custom_voice(text=s, language="Vietnamese", speaker=SPEAKER,
                                         instruct=INSTRUCT, non_streaming_mode=True)
    w = wavs[0].astype(np.float32)
    chunks += [w, np.zeros(int(sr * 0.45), dtype=np.float32)]  # nghỉ 0.45s giữa các câu
    print(f"[{i}/{len(sentences)}] {len(w)/sr:.1f}s audio / {time.time()-t0:.1f}s  {s[:50]}...")

audio = np.concatenate(chunks)
out = os.path.join(BASE, "tts_output", f"son_tinh_thuy_tinh_{SPEAKER}.wav")
os.makedirs(os.path.dirname(out), exist_ok=True)
sf.write(out, audio, sr)
el = time.time() - t_all
print(f"XONG: {len(audio)/sr:.1f}s audio, mất {el:.0f}s (RTF {el/(len(audio)/sr):.2f}) -> {out}")
