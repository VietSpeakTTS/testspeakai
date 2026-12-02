"""synth_hd nhưng ĐẶT LẠI số luồng torch sau khi nạp (synth_hd.py bị VietSpeakLPCNetTTS(threads=1) đè về 1 luồng)."""
import sys, time, torch
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, "D:/phanmem/claude/doctiengviet/research/vietspeak_hd")
from synth_hd import VietSpeakHD
n = int(sys.argv[2]); t = VietSpeakHD("data/ngochuyen", "data/ngochuyen/ckpt_hd/vocos_hd_best.pt", head="mel_head_f0_gan.pt", threads=n)
t.dung_ngu_dieu_flow("data/ngochuyen/prosody_st"); t.flow_steps = 4; torch.set_num_threads(n)
txt = open(sys.argv[1], encoding="utf-8").read()
a = time.perf_counter(); y = t.say(txt); el = time.perf_counter() - a
print(f"{len(y)/24000:.1f}s âm thanh trong {el:.1f}s (RTF {el/(len(y)/24000):.3f})")
