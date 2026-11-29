"""Tốc độ VietSpeak gốc (LPCNet) trên CPU, 19 câu. bench_vs.py <luồng>"""
import sys, pathlib, time
LA = pathlib.Path(r"D:/phanmem/claude/LearningAI"); sys.path[:0] = [str(LA / p) for p in ("training/lpcnet", "tools", "shared")]
sys.stdout.reconfigure(encoding="utf-8")
from synth import VietSpeakLPCNetTTS
tts = VietSpeakLPCNetTTS(pathlib.Path("D:/phanmem/claude/doctiengviet/data/ngochuyen/ckpt_lpcnet_gpu.pt"), threads=int(sys.argv[1]))
T = open("D:/phanmem/claude/doctiengviet/research/so_sanh_vietspeak_liquid/cau.txt", encoding="utf-8").read().split("\n"); tts.say(T[0])
t = time.perf_counter(); d = 0
for s in T: y, sr, _, _ = tts.say(s); d += len(y) / sr
el = time.perf_counter() - t; print(f"VietSpeak gốc {sys.argv[1]} luồng: {el:.1f}s cho {d:.1f}s audio (RTF {el/d:.3f})")
