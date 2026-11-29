"""Khứ hồi codec: giọng nho thật -> LiquidCodec (24 kHz, 12 mã x 12,5 khung/s) -> audio, so với MOSS-Nano. Đo tốc độ CPU.
  .venv-codec\Scripts\python research\zerotts_fast\thu_liquid.py
"""
import sys, time, os, numpy as np, librosa, soundfile as sf, torch
from transformers import AutoModel
sys.stdout.reconfigure(encoding="utf-8"); torch.set_num_threads(4)
OUT = "research/moss_vietspeak/out_v1/liquid"; os.makedirs(OUT, exist_ok=True)
m = AutoModel.from_pretrained("D:/models/liquid-codec", trust_remote_code=True, dtype=torch.float32).eval()
ids = [3, 50, 120, 200]; parts_g, parts_l = [], []; te = td = dur = 0
for i in ids:
    y = librosa.effects.trim(librosa.load(f"data/nho_ngot_ngao/raw/{i}.wav", sr=24000)[0], top_db=35)[0]
    x = torch.from_numpy(y)[None]
    with torch.no_grad():
        t = time.perf_counter(); c = m.encode(x).audio_codes; te += time.perf_counter() - t
        t = time.perf_counter(); r = m.decode(c).audio_values; td += time.perf_counter() - t
    dur += len(y) / 24000
    parts_g += [y, np.zeros(9600, np.float32)]; parts_l += [r[0].reshape(-1).numpy()[: len(y)], np.zeros(9600, np.float32)]
print("mã:", tuple(c.shape))
sf.write(f"{OUT}/nho_goc_24k.wav", np.concatenate(parts_g), 24000); sf.write(f"{OUT}/nho_liquid.wav", np.concatenate(parts_l), 24000)
print(f"{dur:.1f}s audio: encode {te:.2f}s (RTF {te/dur:.3f}), decode {td:.2f}s (RTF {td/dur:.3f}) CPU 4 luồng")
