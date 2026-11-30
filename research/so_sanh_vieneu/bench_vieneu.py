"""Đo VieNeu (CPU/ONNX) trên cùng 19 câu + văn bản dài ~2,4 phút, giọng Ngọc Huyền clone từ mẫu 8 s.
  .venv-vieneu\Scripts\python research\so_sanh_vieneu\bench_vieneu.py turbo|turbo_int8|nano16|nano8"""
import sys, time, os, numpy as np, soundfile as sf
sys.stdout.reconfigure(encoding="utf-8")
from vieneu import Vieneu
M = sys.argv[1]; O = "D:/phanmem/claude/doctiengviet/research/so_sanh_vieneu"
kw_init = {"turbo": {}, "turbo_int8": {"precision": "int8"}, "nano16": {"mode": "v3nano"}, "nano8": {"mode": "v3nano"}}[M]
kw_inf = {"nano8": {"steps": 8}, "nano16": {"steps": 16}}.get(M, {})
t = time.perf_counter(); tts = Vieneu(**kw_init); print(f"{M}: nạp {time.perf_counter()-t:.1f}s", flush=True)
tts.add_voice("NgocHuyen", f"{O}/ngochuyen_mau8s.wav")
T = open("D:/phanmem/claude/doctiengviet/research/so_sanh_vietspeak_liquid/cau.txt", encoding="utf-8").read().split("\n")
sr = getattr(tts, "sample_rate", None) or getattr(tts, "sr", None) or (24000 if "nano" in M else 48000)
tts.infer("Xin chào.", voice="NgocHuyen", **kw_inf)                       # khởi động
el = d = 0
for i, c in enumerate(T if '--chi-dai' not in sys.argv else []):
    t = time.perf_counter(); y = np.asarray(tts.infer(c, voice="NgocHuyen", **kw_inf), np.float32).reshape(-1); el += time.perf_counter() - t; d += len(y) / sr
    sf.write(f"{O}/{('hoc' if i < 5 else 'moi' if i < 15 else 'ss')}_{i:02d}_vieneu_{M}.wav", y, sr)
if d: print(f"{M} 19 câu: {d:.1f}s âm thanh trong {el:.1f}s -> RTF {el/d:.3f} ({sr} Hz)", flush=True)
VB = open(f"{O}/son_tinh_dai.txt", encoding="utf-8").read()                 # bài nghe thử chuẩn VietSpeak (/sontinh)
t = time.perf_counter(); y = np.asarray(tts.infer(VB, voice="NgocHuyen", **kw_inf), np.float32).reshape(-1); el = time.perf_counter() - t
sf.write(f"{O}/sontinh_vieneu_{M}.wav", y, sr); print(f"{M} Sơn Tinh: {len(y)/sr:.0f}s âm thanh trong {el:.1f}s -> RTF {el/(len(y)/sr):.3f}", flush=True)
