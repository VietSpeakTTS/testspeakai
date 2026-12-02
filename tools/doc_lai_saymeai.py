"""Đọc lại một thư mục câu (*.txt) bằng saymeai (ZeroTTS + MOSS-Nano 48 kHz), giữ nguyên tên file.

  .venv-zerotts/Scripts/python tools/doc_lai_saymeai.py data/ngochuyen/raw data/ngochuyen/raw_saymeai --giong ngochuyen
Chạy lại được: câu đã có .wav thì bỏ qua. Chép kèm .txt. Log tiến độ mỗi 50 câu + bao_cao.json khi xong.
"""
import argparse, json, pathlib, shutil, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import soundfile as sf

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "D:/phanmem/claude/saymeai")
from saymeai.engine import SaymeAI      # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("vao"); ap.add_argument("ra"); ap.add_argument("--giong", default="ngochuyen")
ap.add_argument("--song-song", type=int, default=4, help="số câu đọc cùng lúc")
ap.add_argument("--threads", type=int, default=2, help="luồng ONNX mỗi câu")
a = ap.parse_args()
V, R = pathlib.Path(a.vao), pathlib.Path(a.ra); R.mkdir(parents=True, exist_ok=True)
ds = sorted(V.glob("*.txt"), key=lambda p: (len(p.stem), p.stem))
can = [p for p in ds if not (R / p.name).exists()]      # .txt chep SAU khi ghi xong .wav -> co .txt = cau da xong
print(f"{len(ds)} câu, đã có {len(ds) - len(can)}, cần đọc {len(can)}", flush=True)

e = SaymeAI(threads=a.threads, song_song=1)
khoa, dem, loi, t0, am = threading.Lock(), [0], [], time.time(), [0.0]


def doc(p):
    try:
        txt = p.read_text(encoding="utf-8").strip()
        y = e.say(txt, voice=a.giong, seed=None)
        sf.write(R / (p.stem + ".wav"), y, e.sample_rate)
        shutil.copyfile(p, R / p.name)
        with khoa:
            dem[0] += 1; am[0] += len(y) / e.sample_rate
            if dem[0] % 50 == 0 or dem[0] == len(can):
                tg = time.time() - t0
                print(f"{dem[0]}/{len(can)} | {am[0]/60:.1f} phút âm thanh trong {tg/60:.1f} phút "
                      f"(RTF {tg/max(am[0],1e-6):.2f}) | còn ~{tg/dem[0]*(len(can)-dem[0])/60:.0f} phút", flush=True)
    except Exception as ex:                                        # noqa: BLE001
        with khoa:
            loi.append((p.name, repr(ex)))
            print(f"LỖI {p.name}: {ex!r}", flush=True)


with ThreadPoolExecutor(a.song_song) as ex:
    list(ex.map(doc, can))
json.dump({"tong": len(ds), "doc_moi": dem[0], "loi": loi, "phut_am_thanh": round(am[0] / 60, 1),
           "phut_chay": round((time.time() - t0) / 60, 1), "giong": a.giong, "sr": e.sample_rate},
          open(R / "bao_cao.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"XONG: {dem[0]} câu mới, {len(loi)} lỗi -> {R}", flush=True)
