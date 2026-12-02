import sys, time
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, "D:/phanmem/claude/saymeai")
from saymeai.engine import SaymeAI
e = SaymeAI(threads=int(sys.argv[2]), song_song=int(sys.argv[3])); txt = open(sys.argv[1], encoding="utf-8").read()
t = time.perf_counter(); y = e.say(txt, voice="ngochuyen"); el = time.perf_counter() - t
print(f"{len(y)/e.sample_rate:.1f}s âm thanh trong {el:.1f}s (RTF {el/(len(y)/e.sample_rate):.3f})")
