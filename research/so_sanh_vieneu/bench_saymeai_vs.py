"""SaymeAI và VietSpeak gốc trên cùng 19 câu + Sơn Tinh dài. bench_saymeai_vs.py saymeai|vietspeak"""
import sys, time, pathlib, numpy as np, soundfile as sf
sys.stdout.reconfigure(encoding="utf-8")
O = "D:/phanmem/claude/doctiengviet/research/so_sanh_vieneu"; M = sys.argv[1]
T = open("D:/phanmem/claude/doctiengviet/research/so_sanh_vietspeak_liquid/cau.txt", encoding="utf-8").read().split("\n")
VB = open(f"{O}/son_tinh_dai.txt", encoding="utf-8").read()
if M == "saymeai":
    sys.path.insert(0, "D:/phanmem/claude/saymeai"); from saymeai import SaymeAI
    tts = SaymeAI(); sr = tts.sample_rate; f1 = lambda c: tts.say(c, voice="ngochuyen", seed=0); fdai = f1
else:
    LA = pathlib.Path("D:/phanmem/claude/LearningAI"); sys.path[:0] = [str(LA / p) for p in ("training/lpcnet", "tools", "shared")]
    from synth import VietSpeakLPCNetTTS
    import nhip
    tts = VietSpeakLPCNetTTS(pathlib.Path("D:/phanmem/claude/doctiengviet/data/ngochuyen/ckpt_lpcnet_gpu.pt"), threads=2)
    f1 = lambda c: tts.say(c)[0]; sr = 16000
    def fdai(vb):                                           # như ke_chuyen.py: từng câu + nghỉ theo nhịp
        import subprocess
        out = f"{O}/sontinh_vietspeak_goc.wav"
        subprocess.run([sys.executable, str(LA / "tools/ke_chuyen.py"), f"{O}/son_tinh_dai.txt", "-o", out,
                        "--ckpt", "D:/phanmem/claude/doctiengviet/data/ngochuyen/ckpt_lpcnet_gpu.pt"], cwd=str(LA), capture_output=True)
        return sf.read(out, dtype="float32")[0]
f1("Xin chào.")
el = d = 0
for i, c in enumerate(T):
    t = time.perf_counter(); y = np.asarray(f1(c), np.float32).reshape(-1); el += time.perf_counter() - t; d += len(y) / sr
    sf.write(f"{O}/{('hoc' if i < 5 else 'moi' if i < 15 else 'ss')}_{i:02d}_{M}.wav", y, sr)
print(f"{M} 19 câu: {d:.1f}s âm thanh trong {el:.1f}s -> RTF {el/d:.3f} ({sr} Hz)", flush=True)
t = time.perf_counter(); y = np.asarray(fdai(VB), np.float32).reshape(-1); el = time.perf_counter() - t
if M == "saymeai": sf.write(f"{O}/sontinh_saymeai.wav", y, sr)
print(f"{M} Sơn Tinh: {len(y)/sr:.0f}s âm thanh trong {el:.1f}s -> RTF {el/(len(y)/sr):.3f}", flush=True)
