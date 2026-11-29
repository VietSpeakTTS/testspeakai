"""Đầu sinh MÃ MOSS RỜI RẠC song song (kiểu SoundStorm / MaskGIT) — chống "lấy trung bình".

Điều kiện (giống v1.2): backbone VietSpeak [T12*8, IN_CH] + nhánh F0 [T12*8, 2] -> CondEncoder -> [T12, d]
Sinh 16 tầng mã RLFQ của MOSS-Nano (mỗi tầng 1024 mã) từ THÔ -> MỊN:
  tầng q: các tầng < q đã biết, tầng q một phần bị che (MASK), tầng > q chưa có
  -> Transformer theo thời gian -> logits tầng q -> lấy mẫu, giữ mã tự tin nhất, lặp vài lượt.
Mã luôn nằm ĐÚNG trên lưới codec (như ZeroTTS) nhưng sinh song song theo thời gian (nhanh).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_v1 import CondEncoder, sinus, RATIO

NQ, K = 16, 1024
MASK = K


class DiscHead(nn.Module):
    def __init__(self, d=384, layers=8, heads=6, drop=0.1, use_f0=True):
        super().__init__()
        self.use_f0 = use_f0
        self.cond = CondEncoder(d=d, use_f0=use_f0)
        self.null = nn.Parameter(torch.zeros(1, 1, d))
        self.emb = nn.ModuleList([nn.Embedding(K + 1, d) for _ in range(NQ)])   # +1 = MASK
        self.lvl = nn.Embedding(NQ, d)
        lay = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True, norm_first=True, activation="gelu")
        self.tf = nn.TransformerEncoder(lay, layers)
        self.norm = nn.LayerNorm(d)
        self.out = nn.ModuleList([nn.Linear(d, K) for _ in range(NQ)])

    def _forward(self, cond, codes, q, pad):
        """cond [B,T,d]; codes [B,T,NQ] (tầng >= q có thể là MASK ở vị trí bất kỳ; tầng > q bị bỏ qua); q: int."""
        x = cond + self.lvl.weight[q][None, None]
        for j in range(q + 1):
            x = x + self.emb[j](codes[..., j])
        x = x + sinus(torch.arange(x.shape[1], device=x.device), x.shape[-1])[None]
        h = self.tf(x, src_key_padding_mask=pad)
        return self.out[q](self.norm(h))

    def loss(self, x100, codes, t_len, f0=None, p_uncond=0.1):
        B, T, _ = codes.shape
        pad = torch.arange(T, device=codes.device)[None] >= t_len[:, None]
        cond = self.cond(x100, pad, f0)
        drop = (torch.rand(B, device=codes.device) < p_uncond)[:, None, None]
        cond = torch.where(drop, self.null.to(cond.dtype).expand_as(cond), cond)
        # chọn tầng: tầng thô quan trọng hơn -> xác suất cao hơn
        w = torch.linspace(2.0, 1.0, NQ, device=codes.device)
        q = int(torch.multinomial(w, 1))
        r = torch.cos(torch.rand(B, 1, device=codes.device) * math.pi / 2)      # tỉ lệ che (cosine)
        m = (torch.rand(B, T, device=codes.device) < r) & ~pad
        m[torch.arange(B), torch.randint(0, T, (B,), device=codes.device).clamp(max=(t_len - 1))] = True   # ít nhất 1 vị trí
        inp = codes.clone(); inp[..., q] = torch.where(m, torch.full_like(inp[..., q], MASK), inp[..., q])
        logits = self._forward(cond, inp, q, pad)
        return F.cross_entropy(logits[m].float(), codes[..., q][m]), q

    @torch.no_grad()
    def generate(self, x100, f0=None, cfg=2.0, temp=1.0, top_k=50, iters=(12, 4, 2, 2) + (1,) * 12, init=None, start=0):
        """init [NQ, T] + start=k: giữ nguyên tầng < k (vd lấy từ đầu flow), chỉ sinh tầng k..15 (bản LAI)."""
        T = x100.shape[1] // RATIO; dev = x100.device
        pad = torch.zeros(1, T, dtype=torch.bool, device=dev)
        c = self.cond(x100, pad, f0); cc = torch.cat([c, self.null.expand_as(c)]); pp = pad.repeat(2, 1)
        codes = torch.full((1, T, NQ), MASK, dtype=torch.long, device=dev)
        if init is not None and start > 0:
            codes[0, :, :start] = init[:start].T[:T]
        for q in range(start, NQ):
            n_it = iters[q]
            for it in range(n_it):
                masked = codes[0, :, q] == MASK
                if not masked.any():
                    break
                lg = self._forward(cc, codes.repeat(2, 1, 1), q, pp).float()
                lg = lg[1:] + cfg * (lg[:1] - lg[1:])                               # CFG trên logits
                lg = lg[0] / max(temp, 1e-4)
                if top_k:
                    kth = lg.topk(top_k, -1).values[:, -1:]
                    lg = lg.masked_fill(lg < kth, -1e9)
                prob = lg.softmax(-1)
                samp = torch.multinomial(prob, 1)[:, 0]
                conf = prob.gather(-1, samp[:, None])[:, 0]
                conf = torch.where(masked, conf, torch.full_like(conf, float("inf")))
                # số vị trí còn che sau lượt này (lịch cosine)
                keep_masked = int(math.floor(T * math.cos(math.pi / 2 * (it + 1) / n_it)))
                new = torch.where(masked, samp, codes[0, :, q])
                if keep_masked > 0:
                    idx = conf.argsort()[:keep_masked]                            # ít tự tin nhất -> che lại
                    new[idx] = MASK
                codes[0, :, q] = new
        return codes[0].T                                                         # [NQ, T]
