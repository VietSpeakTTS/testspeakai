"""Đọc 4 câu so sánh bằng ZeroTTS (model_dir tuỳ chọn) -> wav. Dùng: render_zt.py <model_dir> <ra.wav> [threads]"""
import sys, time, numpy as np, soundfile as sf
from zerotts import ZeroTTS
sys.stdout.reconfigure(encoding="utf-8")
tts = ZeroTTS(sys.argv[1], intra_op_num_threads=int(sys.argv[3]) if len(sys.argv) > 3 else 4)
BA = ["Anh gọi vào số không hai ba hai , bốn năm không , sáu bảy không nhé.", "Bước tới Đèo Ngang, bóng xế tà, cỏ cây chen đá, lá chen hoa.",
      "Bầu ơi thương lấy bí cùng, tuy rằng khác giống nhưng chung một giàn.", "Em đã thanh toán hóa đơn giúp bạn từ sáng sớm."]
np.random.seed(0); parts = []; t = time.perf_counter()
for c in BA:
    parts += [tts.synthesize(c, voice="nho_clone").reshape(-1).astype(np.float32), np.zeros(19200, np.float32)]
y = np.concatenate(parts); sf.write(sys.argv[2], y, 48000)
print(f"{sys.argv[2]}: {len(y)/48000:.1f}s audio, {time.perf_counter()-t:.1f}s")
