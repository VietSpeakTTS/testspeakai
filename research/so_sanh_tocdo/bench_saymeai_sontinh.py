"""Tốc độ saymeai (ZeroTTS AR + MOSS-Nano 48 kHz, giọng ngochuyen) trên Sơn Tinh — cùng cách đo với do_toc_do.py (L-042).
  .venv-zerotts/Scripts/python research/so_sanh_tocdo/bench_saymeai_sontinh.py <van_ban.txt> "4x1,2x4,2x8,1x16"
"""
import re, statistics, sys, time
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, "D:/phanmem/claude/saymeai")
from saymeai.engine import SaymeAI
txt = open(sys.argv[1], encoding="utf-8").read()
cau0 = [c.strip() for c in re.split(r"(?<=[.!?…])\s+|\n+", txt) if c.strip()][0]
for cf in sys.argv[2].split(","):
    th, ss = map(int, cf.split("x"))
    t = time.perf_counter(); e = SaymeAI(threads=th, song_song=ss); nap = time.perf_counter() - t
    e.say(cau0); t = time.perf_counter(); e.say(cau0); dau = time.perf_counter() - t
    ls = []
    for _ in range(2):
        t = time.perf_counter(); y = e.say(txt, voice="ngochuyen"); ls.append(time.perf_counter() - t)
    m = statistics.median(ls); d = len(y) / e.sample_rate
    print(f"{th} luồng × {ss:2d} đoạn: nạp {nap:4.1f}s | câu đầu {dau*1000:5.0f} ms | toàn văn {m:5.1f}s (2 lần: {ls[0]:.1f}/{ls[1]:.1f}) "
          f"| âm {d:5.1f}s | RTF {m/d:.3f} | 1 giờ ~{m/d*60:.1f} phút", flush=True)
    del e
