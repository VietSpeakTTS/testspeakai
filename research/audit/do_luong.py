"""Bộ đo dùng chung cho Deep Audit (không hậu xử lý). Mọi hàm nhận âm thanh 24 kHz float32.

  ten_mel(y)            log-mel đúng cấu hình train (24 kHz, n_fft 1024, hop 240, 100 dải, power 1, center)
  chi_tiet_tg(M)        trung bình |ΔM| giữa 2 khung liền ở khung có tiếng  (thấp = nhòe theo thời gian)
  do_dinh(M)            tương quan phổ khung t với t+3                        (cao = dính / kéo lê)
  duoi_vong(y)          trung vị thời gian tắt 40 dB sau khi dứt tiếng (ms)
  nang_luong_am(M, d100, mask) mức năng lượng (dB) TB ở các khung thuộc mask âm vị (vd phụ âm cuối)
"""
import numpy as np
import torch

_MF = None


def ten_mel(y):
    global _MF
    if _MF is None:
        import torchaudio
        _MF = torchaudio.transforms.MelSpectrogram(sample_rate=24000, n_fft=1024, hop_length=240, n_mels=100, center=True, power=1)
    return torch.log(torch.clip(_MF(torch.from_numpy(np.ascontiguousarray(y, np.float32))[None]), min=1e-7))[0].numpy()


def _noi(M, pct=30):
    e = M.mean(0); return e > np.percentile(e, pct)


def chi_tiet_tg(M):
    n = _noi(M); return float(np.abs(np.diff(M, axis=1))[:, n[1:]].mean())


def do_dinh(M, k=3):
    n = _noi(M)[k:]; a = M[:, :-k][:, n]; b = M[:, k:][:, n]; a = a - a.mean(0); b = b - b.mean(0)
    return float(((a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0) + 1e-9)).mean())


def duoi_vong(y, sr=24000):
    T = []; hop = int(0.005 * sr); w = int(0.02 * sr)
    fr = np.lib.stride_tricks.sliding_window_view(np.pad(y, (0, w)), w)[::hop]; e = 10 * np.log10((fr ** 2).mean(1) + 1e-12)
    pk = np.percentile(e, 95); i = 0
    while i < len(e) - 40:
        if e[i] > pk - 15 and e[i + 1] <= pk - 15:
            j = i
            while j < len(e) and e[j] > pk - 45: j += 1
            if j < len(e) - 30 and (e[j:j + 30] < pk - 45).all():
                T.append((next((k for k in range(i, j + 1) if e[k] < e[i] - 40), j) - i) * 5)
            i = j
        i += 1
    return float(np.median(T)) if T else float("nan")


def nang_luong_am(M, d100, mask):
    """dB trung bình (so với khung to nhất câu) của các khung thuộc âm vị có mask=True."""
    idx = np.repeat(np.arange(len(d100)), d100)[: M.shape[1]]
    e = 20 * np.log10(np.exp(M).mean(0) + 1e-9); e = e - e.max()
    sel = mask[idx]
    return float(e[sel].mean()) if sel.any() else float("nan")
