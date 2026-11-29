"""Cài các giọng caudai vào ZeroTTS (bản gốc + 4-bit + 8-bit) với TÊN MỚI, và tạo bản nghe thử bằng 4-bit.

  .venv-zerotts\\Scripts\\python research\\caudai\\cai_giong.py      (chạy lại được, bỏ qua giọng đã xong)

Cần: data/caudai/feat/<ma>.npz (emb) + data/caudai/json/<ma>.json (lam_trang.py).
Ra : D:/models/zerotts{,_w4,_w8}/voices/<ma_zerotts>/{voice.npz,voice.bin,meta.json}
     data/caudai/preview/<ma>.wav  (chuẩn hoá −16 LUFS) ; data/caudai/clone_xong/<ma> (đánh dấu)
"""
import glob, json, os, sys, time
import numpy as np, soundfile as sf
from concurrent.futures import ThreadPoolExecutor
sys.path[:0] = ["D:/phanmem/claude/doctiengviet/tools", "D:/phanmem/claude/LearningAI/tools"]
from zt_duoi import sua_duoi, tat_han, chuan_dau
import audio_core as ac
from zerotts import ZeroTTS
sys.stdout.reconfigure(encoding="utf-8")
D = "D:/phanmem/claude/doctiengviet/data/caudai"; MODELS = ["D:/models/zerotts", "D:/models/zerotts_w4", "D:/models/zerotts_w8"]
os.makedirs(f"{D}/preview", exist_ok=True); os.makedirs(f"{D}/clone_xong", exist_ok=True)

viec = []
for jf in sorted(glob.glob(f"{D}/json/*.json")):
    ma = os.path.basename(jf)[:-5]
    if os.path.exists(f"{D}/clone_xong/{ma}") or not os.path.exists(f"{D}/feat/{ma}.npz"): continue
    viec.append((ma, json.load(open(jf, encoding="utf-8"))))
print(f"{len(viec)} giọng cần cài", flush=True)

for ma, j in viec:                                              # 1) ghi vector giọng (nhanh)
    emb = np.load(f"{D}/feat/{ma}.npz")["emb"].astype(np.float32)
    meta = {"name": j["ma_zerotts"], "display_name": j["ten_giong_moi"], "language": "vi", "gender": j["gioi_tinh"],
            "description": j["mo_ta"], "tags": [j["gioi_tinh"], j["mien"], j["do_tuoi"]], "n_voice_queries": int(emb.shape[1]),
            "source": {"goc": j["ten_giong_goc"], "url": "http://103.68.251.92/downvoice/caudai/vieneu/", "seconds": 30,
                       "method": "MOSS-Audio-Tokenizer-Nano (GPU) + voice_encoder.onnx — research/caudai/phan_tich.py"}}
    for m in MODELS:
        od = f"{m}/voices/{j['ma_zerotts']}"; os.makedirs(od, exist_ok=True)
        np.savez(f"{od}/voice.npz", n_voice_queries=np.int64(emb.shape[1]), voice_emb=emb)
        emb.astype("<f4").tofile(f"{od}/voice.bin")
        json.dump(meta, open(f"{od}/meta.json", "w", encoding="ascii"), ensure_ascii=True, indent=2)   # ascii: zerotts đọc bằng cp1252

tts = ZeroTTS(MODELS[1], intra_op_num_threads=2)               # 2) bản nghe thử (4-bit, 4 giọng song song)


def nghe_thu(item):
    ma, j = item
    c = chuan_dau(f"Xin chào, tôi là {j['ten_giong_moi']}. Rất vui được đồng hành cùng bạn hôm nay, bạn muốn nghe tôi kể chuyện gì nào?")
    best = None
    for _ in range(4):
        y = sua_duoi(tts.synthesize(c, voice=j["ma_zerotts"], eoa_extra_frames=3).reshape(-1).astype(np.float32))
        if best is None or (tat_han(y), len(y)) > (tat_han(best), len(best)): best = y
        if len(y) / 48000 >= 0.17 * len(c.split()) and tat_han(y): break
    sf.write(f"{D}/preview/{ma}.wav", ac.chuan_hoa_phat(best, 48000, -16.0, -1.5, -2.0), 48000)
    open(f"{D}/clone_xong/{ma}", "w").close()
    return ma


t0 = time.time(); n = 0
with ThreadPoolExecutor(4) as ex:
    for ma in ex.map(nghe_thu, viec):
        n += 1
        if n % 25 == 0: print(f"{n}/{len(viec)} giọng ({time.time()-t0:.0f}s)", flush=True)
print(f"CAI_XONG {n} giọng ({time.time()-t0:.0f}s)")
