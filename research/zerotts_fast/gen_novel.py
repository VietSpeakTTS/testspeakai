"""Sinh 10 câu NOVEL bằng ZeroTTS (model_dir) -> thư mục ra. gen_novel.py <model_dir> <out_dir>"""
import sys, os, time, numpy as np, soundfile as sf
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "moss_vietspeak"))
from zerotts import ZeroTTS
src = open(os.path.join(os.path.dirname(__file__), "..", "moss_vietspeak", "eval_asr.py"), encoding="utf-8").read()
ns = {}; exec(src[src.index("NOVEL"):src.index("]", src.index("NOVEL")) + 1], ns); NOVEL = ns["NOVEL"]
tts = ZeroTTS(sys.argv[1], intra_op_num_threads=4); os.makedirs(sys.argv[2], exist_ok=True)
np.random.seed(int(sys.argv[3]) if len(sys.argv) > 3 else 1); t = time.perf_counter(); d = 0
for i, c in enumerate(NOVEL):
    y = tts.synthesize(c, voice="nho_clone").reshape(-1); d += len(y) / 48000
    sf.write(f"{sys.argv[2]}/{i}.wav", y, 48000)
print(f"{sys.argv[1]}: RTF {(time.perf_counter()-t)/d:.2f}")
