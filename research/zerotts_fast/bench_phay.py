"""1 câu dài: đọc nguyên câu vs tách ở dấu phẩy rồi đọc song song các vế (model 8-bit)."""
import sys, re, time, numpy as np, soundfile as sf
from concurrent.futures import ThreadPoolExecutor
from zerotts import ZeroTTS
sys.stdout.reconfigure(encoding="utf-8")
C = sys.argv[1]; PAUSE = float(sys.argv[2]) if len(sys.argv) > 2 else 0.12
tts = ZeroTTS(r"D:\models\zerotts_w8", intra_op_num_threads=2)
ve = [v.strip() for v in re.split(r"(?<=,)\s+", C) if v.strip()]
print("Các vế:", " | ".join(ve))
gap = np.zeros(int(PAUSE * 48000), np.float32)
def trim(y):                                   # cắt lặng đầu/cuối mỗi vế để nối liền mạch
    import librosa; _, (a, b) = librosa.effects.trim(y, top_db=40); return y[max(0, a - 960): b + 2400]
r = []
for k in range(3):
    np.random.seed(k); t = time.perf_counter()
    with ThreadPoolExecutor(len(ve)) as ex:
        ys = list(ex.map(lambda c: tts.synthesize(c, voice="nho_clone").reshape(-1).astype(np.float32), ve))
    y = np.concatenate([x for i, v in enumerate(ys) for x in ((trim(v), gap) if i < len(ys) - 1 else (v,))])
    r.append((time.perf_counter() - t, len(y) / 48000))
sf.write("research/moss_vietspeak/out_v1/disc_vs_flow/cau30_8bit_tachphay.wav", y, 48000)
el = np.mean([a for a, _ in r]); d = np.mean([b for _, b in r])
print(f"tách phẩy song song: {el:.2f}s để tạo {d:.2f}s audio (RTF {el/d:.2f}) | 3 lần: " + ", ".join(f"{a:.2f}s" for a, _ in r))
