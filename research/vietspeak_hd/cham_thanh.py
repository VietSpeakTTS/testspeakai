"""Chấm ĐỌC ĐÚNG THANH ĐIỆU: Whisper nghe lại, gióng từ với văn bản gốc, đếm từ đúng phần chữ nhưng SAI DẤU THANH.

  .venv-tts\\Scripts\\python research\\vietspeak_hd\\cham_thanh.py file1.wav file2.wav ... [--ref research/so_sanh_vieneu/son_tinh_dai.txt]

Chỉ số:
  lỗi thanh %   = từ sai dấu thanh (sắc/huyền/hỏi/ngã/nặng/ngang) / tổng từ gốc   <- chính
  lỗi từ %      = từ sai bất kỳ (thay/thiếu/thừa) / tổng từ gốc
  biên cao độ   = khoảng 5–95 % logF0 (cent) — lên xuống rộng hay phẳng
Lưu ý: Whisper có mô hình ngôn ngữ nên tự "sửa" một phần lỗi thanh -> con số là CẬN DƯỚI; dùng để SO SÁNH các bản với nhau.
"""
import argparse, collections, difflib, re, sys, unicodedata
import numpy as np

DAU = {"̀": "huyền", "́": "sắc", "̉": "hỏi", "̃": "ngã", "̣": "nặng"}


def tach_thanh(w):
    d = unicodedata.normalize("NFD", w); th = "ngang"
    for c in d:
        if c in DAU: th = DAU[c]
    goc = unicodedata.normalize("NFC", "".join(c for c in d if c not in DAU))
    return goc, th


def tu(s):
    s = unicodedata.normalize("NFC", s.lower())
    return re.sub(r"[^\w\s]", " ", s).split()


ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+")
ap.add_argument("--ref", default="research/so_sanh_vieneu/son_tinh_dai.txt"); ap.add_argument("--model", default="small")
a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8")
ref = tu(open(a.ref, encoding="utf-8").read())
from faster_whisper import WhisperModel
import librosa
wh = WhisperModel(a.model, device="cpu", compute_type="int8", cpu_threads=8)
print(f"văn bản gốc: {len(ref)} từ | Whisper {a.model}")
for f in a.files:
    y, _ = librosa.load(f, sr=16000)
    seg, _ = wh.transcribe(y, language="vi", beam_size=5)
    hyp = tu(" ".join(s.text for s in seg))
    sai_thanh = sai_tu = 0; nham = collections.Counter()
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ref, hyp, autojunk=False).get_opcodes():
        if op == "equal": continue
        if op == "replace" and i2 - i1 == j2 - j1:
            for r, h in zip(ref[i1:i2], hyp[j1:j2]):
                gr, tr = tach_thanh(r); gh, th = tach_thanh(h)
                if gr == gh and tr != th: sai_thanh += 1; nham[f"{tr}->{th}"] += 1
                else: sai_tu += 1
        else:
            sai_tu += max(i2 - i1, j2 - j1)
    f0, vd, _ = librosa.pyin(y[: 16000 * 60], fmin=65, fmax=450, sr=16000, frame_length=1024, hop_length=320)
    lf = np.log(f0[vd & np.isfinite(f0)]); p5, p95 = np.percentile(lf, [5, 95])
    print(f"{f.split('/')[-1].split(chr(92))[-1]:42s} lỗi thanh {100*sai_thanh/len(ref):4.1f}% | lỗi từ khác {100*sai_tu/len(ref):4.1f}% | "
          f"biên cao độ {1200*(p95-p5)/np.log(2):4.0f} cent | hay nhầm: {', '.join(f'{k} ×{v}' for k, v in nham.most_common(3))}", flush=True)
