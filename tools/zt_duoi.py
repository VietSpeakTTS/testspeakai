"""Sửa đuôi câu ZeroTTS (B-015). Sinh với eoa_extra_frames=3 để chữ cuối nói TRỌN; các khung thêm đôi khi sinh tiếng lạ
SAU một khoảng lặng -> cắt tại khoảng lặng đầu tiên (>= 60 ms dưới -60 dB) trong 0,30 s cuối (= 3 khung thêm; không chạm khoảng nghỉ dấu phẩy), rồi fade-out 10 ms."""
import numpy as np


def chuan_dau(c):
    """' , ' -> ', ' : ZeroTTS dừng sớm ít hơn khi dấu câu dính chữ trước (câu số điện thoại: đọc đủ 2/8 -> 4/8)."""
    import re
    return re.sub(r"\s+([,.!?;:])", lambda m: m.group(1), c).strip()


def tat_han(y, sr=48000):
    """True nếu ngay trước fade đã về im lặng (câu kết thúc tự nhiên, không bị cắt ngang)."""
    h = sr // 100; seg = y[-4 * h: -h] if len(y) > 4 * h else y
    return min(20 * np.log10(np.sqrt(np.mean(seg[i:i + h] ** 2)) + 1e-9) for i in range(0, len(seg) - h + 1, h)) < -55


def sua_duoi(y, sr=48000, vung=0.30, lang_ms=60, nguong_db=-60.0):
    y = np.asarray(y, np.float32).reshape(-1); h = sr // 100                       # khung 10 ms
    n0 = max(0, len(y) - int(vung * sr)); seg = y[n0:]
    e = np.array([20 * np.log10(np.sqrt(np.mean(seg[i:i + h] ** 2)) + 1e-9) for i in range(0, len(seg) - h + 1, h)])
    k = lang_ms // 10; cut = None
    for i in range(len(e) - k + 1):
        if (e[i:i + k] < nguong_db).all():
            cut = n0 + i * h + 2 * h; break                                           # giữ 20 ms đầu khoảng lặng
    if cut is not None: y = y[:cut]
    f = min(len(y), sr // 100); y[-f:] *= np.linspace(1, 0, f, dtype=np.float32)
    return y
