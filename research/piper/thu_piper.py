"""Thử Piper (VITS, CPU) giọng Việt: đọc 4 câu so sánh + đo tốc độ. .venv-piper\Scripts\python research\piper\thu_piper.py"""
import glob, time, wave, io, sys, numpy as np, soundfile as sf
from piper import PiperVoice
sys.stdout.reconfigure(encoding="utf-8")
T = "Anh gọi vào số không hai ba hai , bốn năm không , sáu bảy không nhé. Bước tới Đèo Ngang, bóng xế tà, cỏ cây chen đá, lá chen hoa. Bầu ơi thương lấy bí cùng, tuy rằng khác giống nhưng chung một giàn. Em đã thanh toán hóa đơn giúp bạn từ sáng sớm."
OUT = "research/moss_vietspeak/out_v1/disc_vs_flow"
for p in sorted(glob.glob(r"D:/models/piper-vi/vi/vi_VN/*/*/*.onnx")):
    v = PiperVoice.load(p); name = p.replace("\\", "/").split("/")[-1][:-5]
    for k in range(2):                                   # lần 1 khởi động
        t = time.perf_counter(); y = np.concatenate([c.audio_float_array for c in v.synthesize(T)]); el = time.perf_counter() - t
    sr = v.config.sample_rate; sf.write(f"{OUT}/piper_{name}.wav", y, sr)
    print(f"{name:28s} {sr} Hz | {len(y)/sr:.1f}s audio trong {el:.2f}s (RTF {el/(len(y)/sr):.3f})")
