"""Nén đuôi (downward expander): sau khi dứt tiếng, phần LỊM DẦN mức nhỏ bị ép tắt nhanh hơn -> bớt "vọng / kéo lê".
Tiếng nói (mức > đỉnh + nguong dB) giữ nguyên. Rất nhẹ: ~0,1 s cho 70 s âm thanh.

  from nen_duoi import nen_duoi; y2 = nen_duoi(y, sr)
"""
import numpy as np


def nen_duoi(y, sr, nguong=-22.0, ty_le=3.0, tha=0.06):
    hop = max(1, int(0.005 * sr)); w = int(0.015 * sr)
    fr = np.lib.stride_tricks.sliding_window_view(np.pad(y, (w // 2, w)), w)[::hop][: len(y) // hop + 1]
    e = 10 * np.log10((fr ** 2).mean(1) + 1e-12); pk = np.percentile(e, 95)
    duoi = np.minimum(0, e - (pk + nguong)) * (ty_le - 1)                       # dB cần giảm (<= 0)
    g = np.empty_like(duoi); a_tha = np.exp(-0.005 / tha); a_bat = np.exp(-0.005 / 0.002); g[0] = duoi[0]
    for i in range(1, len(g)):                                                  # bắt nhanh 2 ms khi tiếng lên, thả chậm khi tắt
        a = a_bat if duoi[i] > g[i - 1] else a_tha; g[i] = a * g[i - 1] + (1 - a) * duoi[i]
    gain = 10 ** (np.interp(np.arange(len(y)), np.arange(len(g)) * hop, g) / 20)
    return (y * gain).astype(np.float32)
