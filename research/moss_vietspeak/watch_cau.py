"""Mỗi checkpoint mới -> sinh 1 câu cố định (seed 0, cfg 2.0) vào out_v1/cau_thu/<thư mục>/stepNNNNN.wav.
  .venv-tts\Scripts\python research\moss_vietspeak\watch_cau.py data\nho_ngot_ngao ckpt_v1_f0 f0 --until 20000
"""
import argparse, glob, os, re, sys, time
import soundfile as sf, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from synth_v1 import ReaderV1   # noqa: E402
sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("ck"); ap.add_argument("sub")
ap.add_argument("--until", type=int, default=20000); ap.add_argument("--text", default="Em đã thanh toán hóa đơn giúp bạn từ sáng sớm.")
a = ap.parse_args()
OUT = os.path.join(HERE, "out_v1", "cau_thu", a.sub); os.makedirs(OUT, exist_ok=True)
while True:
    for f in sorted(glob.glob(os.path.join(a.data, a.ck, "step*.pt")), key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[0])):
        n = int(re.findall(r"\d+", os.path.basename(f))[0]); o = os.path.join(OUT, f"step{n:05d}.wav")
        if os.path.exists(o): continue
        time.sleep(3); r = ReaderV1(f); torch.manual_seed(0); sf.write(o, r.say(a.text, cfg=2.0), 48000)
        print(f"bước {n} -> {o}", flush=True); del r; torch.cuda.empty_cache()
        if n >= a.until: sys.exit(0)
    time.sleep(10)
