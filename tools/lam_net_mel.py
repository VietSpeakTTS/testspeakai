"""Hậu lọc LÀM NÉT phổ mel trước Vocos — chữa tiếng "thều thào / nhại lại" của MelHead hồi quy.

MelHead (L1) đoán phổ MỜ: chi tiết theo TẦN SỐ (vân hài âm) chỉ bằng ~1/1,8 phổ thật (dải cao ~1/2), theo THỜI GIAN ~1/1,3
(đo trên 600 câu Ngọc Huyền: tools/… gv_tanso.npy, gv_thoigian.npy). Vocos lấp phần thiếu bằng tiếng hơi -> lớp giọng thều thào song song.
Làm nét: tách chi tiết (phổ − phổ làm mượt), khuếch đại theo tỉ lệ đo được từng dải, CHỈ ở khung có tiếng.

  from lam_net_mel import lam_net
  mel2 = lam_net(mel, r_tanso, r_thoigian, muc=1.0)    # mel: log-mel [.., 100, T] (numpy hoặc torch)
"""
import numpy as np


def lam_net(mel, r_tanso, r_thoigian=None, muc=1.0, kep=2.5):
    import torch
    la_torch = isinstance(mel, torch.Tensor)
    m = mel.detach().cpu().numpy() if la_torch else np.asarray(mel)
    sh = m.shape; x = m.reshape(-1, sh[-2], sh[-1]).astype(np.float32).copy()
    from scipy.ndimage import uniform_filter1d
    gf = 1 + muc * (np.clip(np.asarray(r_tanso, np.float32), 1, kep) - 1)          # hệ số theo dải
    for b in range(x.shape[0]):
        e = x[b].mean(0); w = np.clip((e - (e.max() - 7)) / 3, 0, 1)                # 1 = khung có tiếng, 0 = lặng
        mu = uniform_filter1d(x[b], 5, axis=0)
        x[b] = mu + (x[b] - mu) * (1 + (gf[:, None] - 1) * w[None])
        if r_thoigian is not None:
            gt = 1 + muc * 0.5 * (np.clip(np.asarray(r_thoigian, np.float32), 1, kep) - 1)   # thời gian: nhẹ tay (dễ lụp bụp)
            mt = uniform_filter1d(x[b], 3, axis=1)
            x[b] = mt + (x[b] - mt) * (1 + (gt[:, None] - 1) * w[None])
    out = x.reshape(sh)
    return torch.from_numpy(out).to(mel.dtype) if la_torch else out
