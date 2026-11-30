"""So tốc độ ZeroTTS gốc (như `zerotts say`: chuẩn hoá + chia đoạn 15 s, đọc lần lượt, fp32) với SaymeAI, cùng văn bản dài."""
import sys, time, numpy as np
sys.path.insert(0, "D:/phanmem/claude/saymeai"); sys.stdout.reconfigure(encoding="utf-8")
T = open("D:/phanmem/claude/doctiengviet/research/thu_bo_chu/cau.txt", encoding="utf-8").read().split("\n")[:40]
VB = " ".join(T)
che_do = sys.argv[1]
if che_do == "goc":
    from saymeai._zerotts import ZeroTTS
    from saymeai._zerotts.chunking import chunk_text, clean_segment_punctuation, normalize_punctuation
    from saymeai._zerotts.text_norm import normalize_vi_text
    tts = ZeroTTS("D:/models/zerotts", intra_op_num_threads=8); np.random.seed(0)
    t = time.perf_counter()
    seg = [clean_segment_punctuation(s) for s in chunk_text(normalize_punctuation(normalize_vi_text(VB)), max_chunk_sec=15)]
    y = np.concatenate([tts.synthesize(s, voice="ngochuyen").reshape(-1) for s in seg if s]); el = time.perf_counter() - t; sr = 48000
else:
    from saymeai import SaymeAI
    tts = SaymeAI(threads=int(sys.argv[2]), song_song=int(sys.argv[3])); t = time.perf_counter(); y = tts.say(VB, voice="ngochuyen", seed=0); el = time.perf_counter() - t; sr = tts.sample_rate
d = len(y) / sr
print(f"{che_do} {sys.argv[2:] }: {d:.0f}s âm thanh trong {el:.1f}s -> RTF {el/d:.3f}")
