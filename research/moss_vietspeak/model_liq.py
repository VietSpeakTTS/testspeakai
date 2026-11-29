"""Đầu sinh MÃ LiquidCodec song song (MaskGIT) — thử cấu trúc "học trò nhanh".

LiquidCodec: 12 nhóm FSQ song song (KHÔNG phải RVQ thô->mịn), mỗi nhóm 4 chữ số mức [8,7,6,6] (mã = Σ chữ số × cơ số).
Model dự đoán 48 CHỮ SỐ / khung (lớp nhỏ, có thứ tự) thay vì 12 mã × 2016 -> dễ học hơn.
Huấn luyện: che ngẫu nhiên từng (khung, chữ số) theo tỉ lệ cosine; sinh: lặp vài lượt, giữ chữ số tự tin nhất.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_v1 import CondEncoder, sinus, RATIO

LEVELS = [8, 7, 6, 6]
NG = 12
BASIS = [1, 8, 56, 336]
LV = LEVELS * NG                       # 48 vị trí chữ số
OFF = [0]
for l in LV:
    OFF.append(OFF[-1] + l)            # vị trí bắt đầu logits của từng chữ số (tổng 324)


def codes_to_digits(c):
    """c [..., 12] (0..2015) -> [..., 48]"""
    return torch.stack([(c // b) % l for b, l in zip(BASIS, LEVELS)], -1).flatten(-2)


def digits_to_codes(d):
    """d [..., 48] -> [..., 12]"""
    d = d.unflatten(-1, (NG, 4))
    return sum(d[..., i] * BASIS[i] for i in range(4))


class LiqHead(nn.Module):
    def __init__(self, d=384, layers=8, heads=6, drop=0.1, use_f0=True):
        super().__init__()
        self.use_f0 = use_f0
        self.cond = CondEncoder(d=d, use_f0=use_f0)
        self.null = nn.Parameter(torch.zeros(1, 1, d))
        self.emb = nn.Embedding(OFF[-1] + len(LV), d)          # mỗi chữ số: l lớp + 1 MASK, gộp chung 1 bảng
        self.register_buffer("base", torch.tensor([OFF[i] + i for i in range(len(LV))]), persistent=False)
        self.register_buffer("lv", torch.tensor(LV), persistent=False)
        lay = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True, norm_first=True, activation="gelu")
        self.tf = nn.TransformerEncoder(lay, layers)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, OFF[-1])

    def _forward(self, cond, dig, pad):
        """cond [B,T,d]; dig [B,T,48] với MASK = level của chữ số đó."""
        x = cond + self.emb(dig + self.base).sum(2)
        x = x + sinus(torch.arange(x.shape[1], device=x.device), x.shape[-1])[None]
        return self.out(self.norm(self.tf(x, src_key_padding_mask=pad)))        # [B,T,324]

    def _ce(self, logits, tgt, m):
        loss = 0.0; n = m.sum().clamp(min=1)
        for i, l in enumerate(LV):
            lg = logits[..., OFF[i]:OFF[i + 1]][m[..., i]].float()
            if lg.numel():
                loss = loss + F.cross_entropy(lg, tgt[..., i][m[..., i]], reduction="sum")
        return loss / n

    def loss(self, x100, codes, t_len, f0=None, p_uncond=0.1):
        B, T, _ = codes.shape
        dig = codes_to_digits(codes)
        pad = torch.arange(T, device=codes.device)[None] >= t_len[:, None]
        cond = self.cond(x100, pad, f0)
        drop = (torch.rand(B, device=codes.device) < p_uncond)[:, None, None]
        cond = torch.where(drop, self.null.to(cond.dtype).expand_as(cond), cond)
        r = torch.cos(torch.rand(B, 1, 1, device=codes.device) * math.pi / 2).clamp(min=0.02)
        m = (torch.rand(B, T, len(LV), device=codes.device) < r) & ~pad[..., None]
        inp = torch.where(m, self.lv.expand_as(dig), dig)
        return self._ce(self._forward(cond, inp, pad), dig, m), 0

    @torch.no_grad()
    def generate(self, x100, f0=None, cfg=2.0, temp=1.0, iters=12):
        T = x100.shape[1] // RATIO; dev = x100.device
        pad = torch.zeros(1, T, dtype=torch.bool, device=dev)
        c = self.cond(x100, pad, f0); cc = torch.cat([c, self.null.expand_as(c)]); pp = pad.repeat(2, 1)
        dig = self.lv.expand(1, T, len(LV)).clone(); N = T * len(LV)
        for it in range(iters):
            masked = dig == self.lv
            if not masked.any():
                break
            lg = self._forward(cc, dig.repeat(2, 1, 1), pp).float()
            lg = lg[1:] + cfg * (lg[:1] - lg[1:])
            samp = torch.zeros_like(dig); conf = torch.zeros(dig.shape, device=dev)
            for i in range(len(LV)):
                p = (lg[..., OFF[i]:OFF[i + 1]] / max(temp, 1e-4)).softmax(-1)
                s = torch.multinomial(p.reshape(-1, p.shape[-1]), 1).reshape(p.shape[:-1])
                samp[..., i] = s; conf[..., i] = p.gather(-1, s[..., None])[..., 0]
            conf = torch.where(masked, conf, torch.full_like(conf, float("inf")))
            new = torch.where(masked, samp, dig)
            keep = int(math.floor(N * math.cos(math.pi / 2 * (it + 1) / iters)))
            if keep > 0:
                idx = conf.flatten().argsort()[:keep]
                new.view(-1)[idx] = self.lv.expand_as(new).reshape(-1)[idx]
            dig = new
        return digits_to_codes(dig[0])                          # [T,12]
