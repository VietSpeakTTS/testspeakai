"""Đo CPU + RAM của MỘT lệnh (gồm mọi tiến trình con): RAM đỉnh (tổng RSS), CPU trung bình (% 1 lõi), giây CPU, thời gian.
  .venv-tts/Scripts/python research/so_sanh_tocdo/do_tai_nguyen.py "<tên>" -- <lệnh ...>
"""
import subprocess, sys, time, psutil
sys.stdout.reconfigure(encoding="utf-8")
ten = sys.argv[1]; cmd = sys.argv[sys.argv.index("--") + 1:]
t0 = time.perf_counter(); p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
goc = psutil.Process(p.pid); dinh, cpu_tg, mau = 0, {}, []
while p.poll() is None:
    try:
        ps = [goc] + goc.children(recursive=True); r = 0
        for q in ps:
            try:
                r += q.memory_info().rss; c = q.cpu_times(); cpu_tg[q.pid] = c.user + c.system
            except psutil.Error:
                pass
        dinh = max(dinh, r); mau.append(r)
    except psutil.Error:
        pass
    time.sleep(0.1)
tg = time.perf_counter() - t0; out = p.stdout.read(); cpu = sum(cpu_tg.values())
dong = [l for l in out.splitlines() if "RTF" in l or "trong" in l][-1:] or out.splitlines()[-1:]
print(f"{ten:34s} thời gian {tg:5.1f}s | RAM đỉnh {dinh/2**30:5.2f} GB | CPU {cpu:6.1f} giây-lõi (TB {100*cpu/tg:5.0f}% ~ {cpu/tg:4.1f} lõi) | {dong[0][-60:] if dong else ''}", flush=True)
