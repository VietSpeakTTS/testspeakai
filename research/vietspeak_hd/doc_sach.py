"""Đọc văn bản RẤT DÀI (cả cuốn sách) bằng VietSpeak-HD + flow: chia theo nhóm đoạn, đọc từng nhóm, GHI NỐI dần vào 1 file wav
(không giải mã Vocos cả cuốn một lượt — hàng triệu khung sẽ tràn RAM). Ghi tiến độ + tổng thời gian.

  .venv-tts\\Scripts\\python research\\vietspeak_hd\\doc_sach.py sach.txt -o sach.wav [--vocos ...] [--doan 12]
"""
import argparse, pathlib, sys, time
import numpy as np, soundfile as sf
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from synth_hd import VietSpeakHD                                     # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("file"); ap.add_argument("-o", "--out", required=True)
ap.add_argument("--giong", default="D:/phanmem/claude/doctiengviet/data/ngochuyen")
ap.add_argument("--vocos", default="D:/phanmem/claude/doctiengviet/data/ngochuyen/ckpt_hd/vocos_hd_b16000_val0.4446_mel0.368_D1.98_G18.9.pt")
ap.add_argument("--doan", type=int, default=12, help="số đoạn mỗi nhóm"); ap.add_argument("--threads", type=int, default=8)
a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8")

doan = [l.strip() for l in open(a.file, encoding="utf-8") if l.strip()]
nhom = [doan[i:i + a.doan] for i in range(0, len(doan), a.doan)]
tts = VietSpeakHD(a.giong, a.vocos, threads=a.threads, head="mel_head_f0.pt")
tts.dung_ngu_dieu_flow(a.giong + "/prosody_st"); tts.flow_steps = 4
lang = np.zeros(int(0.6 * 24000), np.float32)
t0 = time.perf_counter(); tong = 0.0
with sf.SoundFile(a.out, "w", 24000, 1, "PCM_16") as f:
    for k, g in enumerate(nhom, 1):
        for d in g:
            try:
                y = tts.say(d)
            except Exception as e:                                      # 1 đoạn lỗi không làm hỏng cả cuốn
                print(f"  ⚠ bỏ đoạn lỗi ({e}): {d[:60]}", flush=True); continue
            f.write(y); f.write(lang); tong += (len(y) + len(lang)) / 24000
        el = time.perf_counter() - t0
        print(f"[{k}/{len(nhom)}] {tong/60:.1f} phút âm thanh | đã chạy {el/60:.1f} phút | RTF {el/max(tong,1):.3f}", flush=True)
el = time.perf_counter() - t0
print(f"XONG: {a.out} | âm thanh {tong/3600:.2f} giờ | thời gian tạo {el/60:.1f} phút | RTF {el/tong:.3f}", flush=True)
