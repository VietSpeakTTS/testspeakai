"""So tốc độ 1 câu dài: bản gốc (fp32) vs bản 8-bit. bench_1cau.py "câu" """
import sys, time, numpy as np, soundfile as sf
from zerotts import ZeroTTS
sys.stdout.reconfigure(encoding="utf-8")
C = sys.argv[1]; print(f"Câu ({len(C.split())} chữ): {C}")
for md, th, name in [(r"D:\models\zerotts", 8, "goc"), (r"D:\models\zerotts_w8", 4, "8bit")]:
    tts = ZeroTTS(md, intra_op_num_threads=th); r = []
    for k in range(3):
        np.random.seed(k); t = time.perf_counter(); y = tts.synthesize(C, voice="nho_clone").reshape(-1); el = time.perf_counter() - t
        r.append((el, len(y) / 48000))
    sf.write(f"research/moss_vietspeak/out_v1/disc_vs_flow/cau30_{name}.wav", y, 48000)
    el = np.mean([a for a, _ in r]); d = np.mean([b for _, b in r])
    print(f"{name:5s}: {el:.2f}s để tạo {d:.2f}s audio (RTF {el/d:.2f})  | 3 lần: " + ", ".join(f"{a:.2f}s" for a, _ in r))
    del tts
