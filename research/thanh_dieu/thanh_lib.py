"""Hàm dùng chung cho nghiên cứu thanh điệu: nhận thanh từ chữ, trích F0 (WORLD dio+stonemask), đường cao độ 5 điểm/âm tiết."""
import re, unicodedata
import numpy as np, pyworld as pw, librosa

TEN_THANH = ["ngang", "huyen", "sac", "hoi", "nga", "nang"]
_DAU = {"̀": "huyen", "́": "sac", "̉": "hoi", "̃": "nga", "̣": "nang"}
TONE_ID = {"ngang": 1, "huyen": 2, "nga": 3, "hoi": 4, "sac": 5, "nang": 6}   # phoneme_set.TONE_NAMES: ['', ngang, huyền, ngã, hỏi, sắc, nặng]
ID_TONE = {v: k for k, v in TONE_ID.items()}


def thanh_cua(chu):
    for ch in unicodedata.normalize("NFD", chu.lower()):
        if ch in _DAU:
            return _DAU[ch]
    return "ngang"


def f0_cau(y, sr):
    """-> (thời điểm giây [T], semitone so với trung vị câu [T] (nan = vô thanh), trung vị Hz)."""
    if sr != 16000:
        y = librosa.resample(y, orig_sr=sr, target_sr=16000)
    x = y.astype(np.float64)
    f0, t = pw.dio(x, 16000, f0_floor=80, f0_ceil=500, frame_period=5.0)
    f0 = pw.stonemask(x, f0, t, 16000)
    v = f0 > 0
    if v.sum() < 10:
        return t, np.full(len(t), np.nan), np.nan
    med = float(np.median(f0[v]))
    st = np.where(v, 12 * np.log2(np.maximum(f0, 1) / med), np.nan)
    return t, st, med


def duong_5(t, st, a, b):
    """5 điểm (trung bình từng 1/5 âm tiết, chỉ khung hữu thanh) -> list 5 số (nan nếu thiếu)."""
    m = (t >= a) & (t < b)
    s = st[m]
    if len(s) < 5 or np.isnan(s).mean() > 0.6:
        return [np.nan] * 5
    out = []
    for q in np.array_split(s, 5):
        out.append(float(np.nanmean(q)) if np.any(~np.isnan(q)) else np.nan)
    return out


def tg_tu(f):
    s = open(f, encoding="utf-8").read()
    w = s.split('name = "words"')[1].split('name = "')[0]
    return [(float(a), float(b), unicodedata.normalize("NFC", x)) for a, b, x in
            re.findall(r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "([^"]*)"', w)]
