"""ZeroTTS NHANH trên CPU: model nén trọng số 8-bit theo khối (giữ chất lượng) + đọc SONG SONG nhiều câu.
Đo (10 câu, nho_clone): gốc RTF 1,17 -> 8-bit 0,66 -> 8-bit + 4 câu song song 0,35 (nhanh ~3,4x). CER/độ giống giọng như gốc.

  .venv-zerotts\Scripts\python tools\zerotts_nhanh.py "văn bản dài..." --voice nho_clone -o ra.wav
  .venv-zerotts\Scripts\python tools\zerotts_nhanh.py --file vanban.txt --voice nho_clone -o ra.wav
Tạo model 8-bit (1 lần): research/zerotts_fast/quant_nbits.py cho local_frame_decode + prefix_step (bits 4, acc 4) -> D:\models\zerotts_w4 (8-bit: zerotts_w8)
"""
import argparse, sys, time
import numpy as np, soundfile as sf
from concurrent.futures import ThreadPoolExecutor
from zerotts import ZeroTTS
import os as _os; sys.path.insert(0, 'D:/phanmem/claude/doctiengviet/tools'); from zt_duoi import sua_duoi, tat_han, chuan_dau
from zerotts.chunking import chunk_text, split_sentences

ap = argparse.ArgumentParser()
ap.add_argument("text", nargs="?"); ap.add_argument("--file"); ap.add_argument("--voice", default="nho_clone")
ap.add_argument("-o", "--out", default="ra.wav"); ap.add_argument("--model", default=r"D:\models\zerotts_w4")
ap.add_argument("--song-song", type=int, default=4, help="số câu đọc cùng lúc"); ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--doan", type=float, default=15.0, help="độ dài tối đa 1 đoạn đọc liền (giây), như ZeroTTS gốc")
ap.add_argument("--tach-phay", action="store_true", help="KHÔNG khuyên dùng: tách ở dấu phẩy, nhanh hơn nhưng người nghe thấy không tự nhiên")
ap.add_argument("--nghi", type=float, default=0.35, help="khoảng nghỉ giữa các câu (giây)")
a = ap.parse_args()
sys.stdout.reconfigure(encoding="utf-8")
text = open(a.file, encoding="utf-8").read() if a.file else a.text
if not text: ap.error("cần văn bản hoặc --file")
tts = ZeroTTS(a.model, intra_op_num_threads=a.threads)
import re
parts = chunk_text(text, max_chunk_sec=a.doan)   # gom nhiều câu/đoạn như ZeroTTS gốc -> ngữ điệu nối câu tự nhiên; song song GIỮA các đoạn
if a.tach_phay:
    parts = [v.strip() for p in parts for v in re.split(r"(?<=,)\s+", p) if v.strip()]   # mỗi câu 1 đoạn -> song song được nhiều
def doc(c, thu=6):
    """min_frames ~0,2 s/âm tiết: CẤM model báo hết câu quá sớm (câu số điện thoại đọc đủ 6/12 -> 9/12); text_temperature 0,1: kênh
    "hết câu" bớt ngẫu nhiên (tiếng Anh đọc đủ 8/10 -> 10/10; tiếng Việt không đổi). Thẻ <vi> làm TỆ hơn (1/12) -> không dùng.
    eoa_extra_frames=3: mặc định 1 khung (80 ms) làm CẮT NGANG chữ cuối ("dáng đi" -> "dáng đ-"); 3 khung tắt hẳn về im lặng, 5 khung sinh tiếng lạ.
    ZeroTTS thỉnh thoảng dừng (<eoa>) quá sớm -> mất chữ. Âm thanh ngắn bất thường so với số âm tiết thì đọc lại (giữ bản dài nhất)."""
    tot = None
    for _ in range(thu):
        y = tts.synthesize(chuan_dau(c), voice=a.voice, eoa_extra_frames=3, min_frames=int(0.20 * len(c.split()) * 12.5), text_temperature=0.1).reshape(-1).astype(np.float32); y = sua_duoi(y, tts.sample_rate)
        if tot is None or (tat_han(y, tts.sample_rate), len(y)) > (tat_han(tot, tts.sample_rate), len(tot)): tot = y
        if len(y) / tts.sample_rate >= 0.17 * len(c.split()) and tat_han(y, tts.sample_rate): break   # đủ dài + kết thúc tự nhiên   # ~0,17 s/âm tiết là mức tối thiểu hợp lý (thường 0,25–0,3)
    return tot
t = time.perf_counter()
with ThreadPoolExecutor(a.song_song) as ex:
    ys = list(ex.map(doc, parts))
import librosa
def ghep(v, p):                                   # vế kết thúc bằng dấu phẩy: cắt lặng cuối + nghỉ ngắn 0,12 s
    if p.endswith(","):
        _, (b0, b1) = librosa.effects.trim(v, top_db=40)
        return [v[:b1 + 2400], np.zeros(int(0.12 * tts.sample_rate), np.float32)]
    return [v, np.zeros(int(a.nghi * tts.sample_rate), np.float32)]
y = np.concatenate([x for v, p in zip(ys, parts) for x in ghep(v, p)])
sf.write(a.out, y, tts.sample_rate)
el = time.perf_counter() - t; d = len(y) / tts.sample_rate
print(f"{len(parts)} đoạn, {d:.1f}s audio trong {el:.1f}s (RTF {el/d:.2f}) -> {a.out}")
