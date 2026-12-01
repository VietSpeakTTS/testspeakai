"""NSF-HiFiGAN 24 kHz, hop 240 (100 khung/s, khớp VietSpeak-HD) — vocoder có NGUỒN CAO ĐỘ.

Khác Vocos: phần hài âm KHÔNG phải để mạng tự đoán từ phổ mel, mà được TẠO SẴN từ F0 (sóng sin ở F0, 2F0, … 9F0),
nhiễu chỉ mạnh ở khung vô thanh -> nguyên âm luôn có hài âm sạch, không lẫn tiếng hơi ("thều thào").
Kiến trúc theo NSF-HiFiGAN (openvpi/DiffSinger, so-vits-svc): SourceModuleHnNSF + HiFiGAN, nguồn được cộng vào ở MỌI tầng phóng to.

  g = NSFHiFiGAN(); wav = g(mel[B,100,T], f0[B,T] Hz, 0 = vô thanh)   # -> [B, T*240]
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm

SR, HOP = 24000, 240


class SineGen(nn.Module):
    """F0 (Hz, đã kéo về tần số lấy mẫu) -> (harmonic_num+1) sóng sin + nhiễu; khung vô thanh chỉ có nhiễu."""
    def __init__(self, harmonic_num=8, sine_amp=0.1, noise_std=0.003):
        super().__init__(); self.h, self.amp, self.nstd = harmonic_num, sine_amp, noise_std

    def forward(self, f0):                                  # f0 [B, N]
        k = torch.arange(1, self.h + 2, device=f0.device, dtype=f0.dtype)
        fn = f0[..., None] * k                              # [B,N,H]
        rad = (fn / SR) % 1
        rad[:, :1] = rad[:, :1] + torch.rand(f0.shape[0], 1, self.h + 1, device=f0.device)   # pha đầu ngẫu nhiên
        sine = torch.sin(2 * math.pi * torch.cumsum(rad, 1)) * self.amp
        uv = (f0 > 0).float()[..., None]
        noise = torch.randn_like(sine) * (uv * self.nstd + (1 - uv) * self.amp / 3)
        return sine * uv + noise                            # [B,N,H]


class SourceModuleHnNSF(nn.Module):
    def __init__(self, harmonic_num=8):
        super().__init__(); self.sine = SineGen(harmonic_num); self.lin = nn.Linear(harmonic_num + 1, 1)

    def forward(self, f0):
        return torch.tanh(self.lin(self.sine(f0))).transpose(1, 2)   # [B,1,N]


class ResBlock(nn.Module):
    def __init__(self, ch, k, dil=(1, 3, 5)):
        super().__init__()
        self.c1 = nn.ModuleList([weight_norm(nn.Conv1d(ch, ch, k, 1, d * (k - 1) // 2, dilation=d)) for d in dil])
        self.c2 = nn.ModuleList([weight_norm(nn.Conv1d(ch, ch, k, 1, (k - 1) // 2)) for _ in dil])

    def forward(self, x):
        for a, b in zip(self.c1, self.c2):
            x = x + b(F.leaky_relu(a(F.leaky_relu(x, 0.1)), 0.1))
        return x


class NSFHiFiGAN(nn.Module):
    def __init__(self, n_mels=100, ch=256, rates=(8, 5, 3, 2), kernels=(16, 11, 7, 4), rb_k=(3, 7, 11), harmonic_num=8):
        super().__init__()
        assert math.prod(rates) == HOP
        self.rates = rates; self.src = SourceModuleHnNSF(harmonic_num)
        self.pre = weight_norm(nn.Conv1d(n_mels, ch, 7, 1, 3))
        self.ups, self.noise, self.rbs = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        c = ch
        for i, (u, k) in enumerate(zip(rates, kernels)):
            co = c // 2
            self.ups.append(weight_norm(nn.ConvTranspose1d(c, co, k, u, (k - u) // 2)))
            s = math.prod(rates[i + 1:])                    # bước nhảy để đưa nguồn (N mẫu) về độ dài tầng này
            self.noise.append(nn.Conv1d(1, co, 2 * s, s, s // 2) if s > 1 else nn.Conv1d(1, co, 1))
            self.rbs.append(nn.ModuleList([ResBlock(co, kk) for kk in rb_k]))
            c = co
        self.post = weight_norm(nn.Conv1d(c, 1, 7, 1, 3))

    def forward(self, mel, f0):                            # mel [B,100,T] (log-mel kiểu Vocos), f0 [B,T] Hz
        T = mel.shape[-1]
        f0u = F.interpolate(f0[:, None], size=T * HOP, mode="nearest")[:, 0]
        har = self.src(f0u)                                 # [B,1,T*240]
        x = self.pre(mel)
        for up, nc, rbs in zip(self.ups, self.noise, self.rbs):
            x = up(F.leaky_relu(x, 0.1))
            n = nc(har); L = min(x.shape[-1], n.shape[-1]); x = x[..., :L] + n[..., :L]
            x = sum(rb(x) for rb in rbs) / len(rbs)
        return torch.tanh(self.post(F.leaky_relu(x, 0.1)))[:, 0]   # [B, T*240]


def f0_hz_100(lf75, vuv75, T100):
    """logF0 (log Hz, 75 khung/s) + vuv -> F0 Hz [T100], 0 ở khung vô thanh (khúc hữu thanh nội suy tuyến tính)."""
    import numpy as np
    lf = np.asarray(lf75, np.float64); v = np.asarray(vuv75, np.float64) > 0.5
    if v.sum() >= 2:
        i = np.arange(len(lf)); lf = np.interp(i, i[v], lf[v])
    x = np.interp(np.linspace(0, len(lf) - 1, T100), np.arange(len(lf)), np.exp(lf))
    vv = np.interp(np.linspace(0, len(v) - 1, T100), np.arange(len(v)), v.astype(np.float64)) > 0.5
    return (x * vv).astype(np.float32)
