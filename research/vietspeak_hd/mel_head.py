"""MelHead dùng chung cho train_mel.py và synth_hd.py."""
import pathlib, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
LA = pathlib.Path("D:/phanmem/claude/LearningAI")
for p in ("training/lpcnet", "tools", "shared"):
    if str(LA / p) not in sys.path: sys.path.insert(0, str(LA / p))
from model import HeadBlock, IN_CH, DILATIONS      # noqa: E402


class MelHead(nn.Module):
    """Cùng loại khối với đầu LPCNet của VietSpeak (DWSep conv giãn nở, 12 khối), ra 100 dải mel (đã chuẩn hoá).
    use_f0: NHÁNH CAO ĐỘ RIÊNG (logF0 chuẩn hoá + hữu/vô thanh, 100 khung/s) cộng vào sau lớp vào — như B-012:
    train bằng F0 THẬT thì đầu học buộc phải nghe theo F0 -> lúc đọc đổi được ngữ điệu (flow, nhấn)."""
    def __init__(self, dim=256, n_mels=100, use_f0=False):
        super().__init__()
        self.use_f0 = use_f0
        self.inp = nn.Conv1d(IN_CH, dim, 1); self.blocks = nn.ModuleList([HeadBlock(dim, d) for d in DILATIONS + DILATIONS])
        self.out = nn.Conv1d(dim, n_mels, 1)
        if use_f0:
            self.f0p = nn.Sequential(nn.Conv1d(2, dim, 3, padding=1), nn.GELU(), nn.Conv1d(dim, dim, 1))

    def forward(self, x, mk=None, f0=None):              # mk [B,1,T]: đặt 0 vị trí đệm trước conv; f0 [B,2,T]
        z = self.inp(x)
        if self.use_f0 and f0 is not None:
            z = z + self.f0p(f0 if mk is None else f0 * mk)
        for b in self.blocks:
            y = b.norm(z.transpose(1, 2)).transpose(1, 2)
            if mk is not None: y = y * mk
            z = b.mlp(z + b.act(b.pw(b.dw(y))))
        return self.out(z)


def f0_dac_trung(lf75, vuv75, T100, mu, sd, dien=True):
    """logF0 (log Hz, 75 khung/s) + vuv -> [2, T100]: logF0 chuẩn hoá (khúc vô thanh nội suy) + vuv, kéo về 100 khung/s."""
    lf = np.asarray(lf75, np.float64).copy(); v = np.asarray(vuv75, np.float64) > 0.5
    if dien and v.sum() >= 2:
        i = np.arange(len(lf)); lf = np.interp(i, i[v], lf[v])
    lf = (lf - mu) / sd
    x = torch.tensor(np.stack([lf, v.astype(np.float64)]), dtype=torch.float32)[None]
    return F.interpolate(x, size=T100, mode="linear", align_corners=False)[0]
