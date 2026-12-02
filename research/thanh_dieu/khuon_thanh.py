"""Phương án A — ÉP KHUÔN THANH sau bộ sinh ngữ điệu flow (không cần train).

Flow với câu mới hay làm PHẲNG đường cao độ của thanh có hình (ngã thiếu vọt lên -> "nữa" nghe "nưa/nước";
hỏi rơi nông như huyền -> "ả" nghe "à"). Ở đây, với âm tiết thanh hỏi/ngã/sắc: nếu biên độ trong âm tiết < NGUONG x biên độ
thật, hoặc hình lệch khuôn, thì kéo hình về khuôn THẬT của giọng (data/<giọng>/khuon_thanh.json, mau_thanh.py), giữ nguyên
MỨC cao độ trung bình của âm tiết (ngữ điệu câu của flow giữ nguyên). Âm tiết hỏi/ngã/sắc ở CUỐI cụm được kéo dài tối thiểu.
"""
import json, pathlib
import numpy as np, torch

LN2_12 = np.log(2) / 12                                                  # 1 bán cung theo log Hz (log tự nhiên)
TONE = {3: "nga", 4: "hoi", 5: "sac", 6: "nang"}                                    # id thanh (phoneme_set.TONE_NAMES) -> khuôn


class KhuonThanh:
    def __init__(self, giong_dir, alpha=0.8, nguong=0.7, keo_dai=0.9, thanh=("nga", "hoi", "sac")):
        self.K = json.load(open(pathlib.Path(giong_dir) / "khuon_thanh.json", encoding="utf-8"))
        self.alpha, self.nguong, self.keo, self.thanh = alpha, nguong, keo_dai, set(thanh)
        self.dem = {"xet": 0, "sua": 0, "keo": 0}

    def am_tiet(self, q, ph, tone, sil_id):
        """-> list (chỉ số âm vị [..], tên thanh, cuối cụm?) cho âm tiết có thanh cần xét."""
        si = [int(v) for v in q.syl_idx] + [-1] * max(0, len(ph) - len(q.syl_idx))
        nhom = {}
        for i, s in enumerate(si[:len(ph)]):
            if s >= 0:
                nhom.setdefault(s, []).append(i)
        ra = []
        for s, idx in sorted(nhom.items()):
            th = TONE.get(int(tone[idx[0]]))
            if th not in self.thanh:
                continue
            j = idx[-1] + 1
            cuoi = j >= len(ph) or int(ph[j]) == sil_id or (j < len(si) and si[j] < 0)
            ra.append((idx, th, cuoi))
        return ra

    def keo_dai_dur(self, ds, dur75):
        """Âm tiết hỏi/ngã/sắc cuối cụm: tổng khung >= keo_dai x độ dài thật (khuôn) — thêm vào âm vị cuối (vần)."""
        d = dur75.clone()
        for idx, th, cuoi in ds:
            if not cuoi:
                continue
            can = int(round(self.K[th]["cuoi"]["dai"] * 75 * self.keo)); co = int(d[idx].sum())
            if co < can:
                d[idx[-1]] += can - co; self.dem["keo"] += 1
        return d

    def ep(self, ds, dur75, lf):
        """lf: tensor [1,1,T75] log Hz (đã nội suy liên tục). Sửa tại chỗ hình cao độ trong âm tiết cần xét."""
        x = lf[0, 0].numpy().astype(np.float64).copy(); st = np.concatenate([[0], np.cumsum(dur75.numpy())])
        for idx, th, cuoi in ds:
            a, b = int(st[idx[0]]), int(min(st[idx[-1] + 1], len(x)))
            if b - a < 5:
                continue
            self.dem["xet"] += 1
            k = self.K[th]["cuoi" if cuoi else "giua"]
            mau = np.asarray(k["duong"]); bd = float(k["bien_do"])
            mau = mau / max(np.ptp(mau), 1e-3) * bd * 0.85                  # khuôn TB bị "mượt" do lấy trung bình -> co về biên độ thật
            seg = x[a:b] / LN2_12                                            # bán cung
            cur5 = np.array([q.mean() for q in np.array_split(seg, 5)]); cur_h = cur5 - cur5.mean()
            tuong_quan = np.corrcoef(cur_h, mau)[0, 1] if np.ptp(cur_h) > 1e-3 else -1.0
            if np.ptp(cur_h) >= self.nguong * bd and tuong_quan >= 0.6:
                continue                                                     # flow đã đọc đúng hình -> giữ
            moi = (1 - self.alpha) * cur_h + self.alpha * mau
            tt = np.linspace(0, 1, b - a); tam = (np.arange(5) + 0.5) / 5
            delta = np.interp(tt, tam, moi - cur_h)
            x[a:b] += delta * LN2_12; self.dem["sua"] += 1
        # làm mượt chỗ nối (3 khung) để không có bước nhảy cứng giữa các âm tiết
        k = np.ones(3) / 3; xs = np.convolve(np.pad(x, 1, mode="edge"), k, mode="valid")
        return torch.as_tensor(xs, dtype=lf.dtype)[None, None]
