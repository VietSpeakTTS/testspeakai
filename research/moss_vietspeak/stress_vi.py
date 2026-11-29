"""Dấu NHẤN/NHẸ từng âm tiết lấy từ sea-g2p (Apache-2.0, bộ phiên âm của VieNeu) — L-016.
  ˈ = âm tiết mang nghĩa (1) | ˌ = hư từ đọc nhẹ: là, từ, đã, không... (2) | 0 = không rõ / <sil>
Gắn vào từng ÂM VỊ của chuỗi VietSpeak (âm tiết mới bắt đầu ở âm vị có bnd >= 1, bỏ <sil>).
"""
import re
import numpy as np

_g2p = None
_PUNCT = re.compile(r"^[^\w]+$")


def syllable_stress(words):
    """words: list âm tiết đã chuẩn hoá (VietSpeak) -> list 0/1/2 cùng độ dài, hoặc None nếu lệch."""
    global _g2p
    if _g2p is None:
        from sea_g2p import G2P
        _g2p = G2P(lang="vi")
    words = [w for w in words if not _PUNCT.match(w)]
    if not words:
        return []
    toks = [t.strip(",.!?") for t in _g2p.convert(" ".join(words)).split()]
    toks = [t for t in toks if t]
    if len(toks) != len(words):
        return None
    return [2 if "ˌ" in t else 1 if "ˈ" in t else 0 for t in toks]


def phone_stress(ph_names, bnd, words):
    """-> np.int64 [N] nhãn nhấn cho từng âm vị (0 nếu không ghép được)."""
    st = syllable_stress(words)
    out = np.zeros(len(ph_names), np.int64)
    if st is None:
        return out
    k = -1
    for i, (p, b) in enumerate(zip(ph_names, bnd)):
        if p.startswith("<"):
            continue
        if b >= 1 or k < 0:
            k += 1
        if k >= len(st):
            return np.zeros(len(ph_names), np.int64)
        out[i] = st[k]
    return out if k == len(st) - 1 else np.zeros(len(ph_names), np.int64)
