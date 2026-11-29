"""Đo thời gian từng phần ZeroTTS trên CPU: text_encoder / prefix_step (mỗi khung) / local_frame_decode (mỗi khung) / codec."""
import sys, time, numpy as np
from zerotts import ZeroTTS
sys.stdout.reconfigure(encoding="utf-8")
TH = int(sys.argv[1]) if len(sys.argv) > 1 else 8
MD = sys.argv[2] if len(sys.argv) > 2 else r"D:\models\zerotts"
tts = ZeroTTS(MD, intra_op_num_threads=TH)
T = {}
def wrap(obj, name, key):
    f = getattr(obj, name)
    def g(*a, **k):
        t = time.perf_counter(); r = f(*a, **k); T[key] = T.get(key, 0) + time.perf_counter() - t; return r
    setattr(obj, name, g)
wrap(tts.text_encoder_sess, "run", "text_enc"); wrap(tts.local_frame_decode_sess, "run", "local")
wrap(tts, "_prefix_step_frame", "global"); wrap(tts.codec, "decode", "codec")
BA = ["Anh gọi vào số không hai ba hai , bốn năm không , sáu bảy không nhé.", "Bước tới Đèo Ngang, bóng xế tà, cỏ cây chen đá, lá chen hoa.",
      "Bầu ơi thương lấy bí cùng, tuy rằng khác giống nhưng chung một giàn.", "Em đã thanh toán hóa đơn giúp bạn từ sáng sớm."]
np.random.seed(0); t0 = time.perf_counter(); dur = 0
for c in BA:
    dur += tts.synthesize(c, voice="nho_clone").shape[-1] / 48000
tot = time.perf_counter() - t0
print(f"threads {TH}: tổng {tot:.1f}s cho {dur:.1f}s audio (RTF {tot/dur:.2f}) | " + " ".join(f"{k} {v:.1f}s" for k, v in T.items()))
