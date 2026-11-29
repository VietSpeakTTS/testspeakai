"""VietSpeak-MOSS: âm tiết (VietSpeak) -> độ dài -> flow matching -> vector MOSS (512 chiều, 12,5 khung/s).

Ba khối:
  SyllableEncoder : mỗi âm tiết = 5 ô âm vị (đặc biệt/đầu/đệm/chính/cuối) + thanh điệu + ranh giới ngắt
                    -> Transformer trên chuỗi âm tiết. Giữ trọn thứ tự âm vị nhờ ô cố định.
  DurationPredictor: số khung 80 ms cho mỗi âm tiết (học từ căn chỉnh MAS).
  FlowDecoder     : flow matching có điều kiện, sinh CẢ CÂU cùng lúc, 4-8 bước Euler.
                    Sinh mẫu (không hồi quy trung bình) -> giữ chi tiết dải cao, chống "đục".
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

N_PHONE, N_SLOT, N_TONE, N_BND = 39, 5, 7, 5
LAT = 512                                           # không gian RVQ của MOSS (trước output_proj)


def sinus(x, dim):
    """x: (...,) -> (..., dim) nhúng sin/cos."""
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=x.device) / half)
    a = x[..., None].float() * f
    return torch.cat([a.sin(), a.cos()], -1)


class AdaBlock(nn.Module):
    """Self-attention + FFN có tích chập cục bộ, điều biến bằng vector điều kiện c (adaLN)."""

    def __init__(self, d, heads, cond_dim=None):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d, elementwise_affine=False), nn.LayerNorm(d, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.conv = nn.Conv1d(d, d * 2, 3, padding=1)
        self.ff = nn.Linear(d * 2, d)
        self.mod = nn.Linear(cond_dim or d, d * 6)
        nn.init.zeros_(self.mod.weight); nn.init.zeros_(self.mod.bias)

    def forward(self, x, c, pad):                   # x (B,T,d)  c (B,1,cd)  pad (B,T) True=đệm
        s1, b1, g1, s2, b2, g2 = self.mod(c).chunk(6, -1)
        h = self.n1(x) * (1 + s1) + b1
        h, _ = self.attn(h, h, h, key_padding_mask=pad, need_weights=False)
        x = x + (1 + g1) * h
        h = self.n2(x) * (1 + s2) + b2
        h = h.masked_fill(pad[..., None], 0)
        h = self.ff(F.gelu(self.conv(h.transpose(1, 2)).transpose(1, 2)))
        return x + (1 + g2) * h


class SyllableEncoder(nn.Module):
    def __init__(self, d=256, layers=4, heads=4):
        super().__init__()
        self.ph = nn.Embedding(N_PHONE, 48)
        self.slot_proj = nn.Linear(48 * N_SLOT, d)
        self.tone = nn.Embedding(N_TONE, d)
        self.bnd = nn.Embedding(N_BND, d)
        self.blocks = nn.ModuleList([AdaBlock(d, heads) for _ in range(layers)])
        self.c0 = nn.Parameter(torch.zeros(1, 1, d))
        self.out = nn.LayerNorm(d)

    def forward(self, slots, tone, bnd, pad):       # slots (B,N,5)
        B, N, _ = slots.shape
        x = self.slot_proj(self.ph(slots).reshape(B, N, -1)) + self.tone(tone) + self.bnd(bnd)
        x = x + sinus(torch.arange(N, device=x.device), x.shape[-1])[None]
        c = self.c0.expand(B, 1, -1)
        for b in self.blocks:
            x = b(x, c, pad)
        return self.out(x).masked_fill(pad[..., None], 0)


class DurationPredictor(nn.Module):
    def __init__(self, d=256):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(d, d, 3, padding=1), nn.GELU(), nn.Dropout(0.1),
                                 nn.Conv1d(d, d, 3, padding=1), nn.GELU(), nn.Dropout(0.1),
                                 nn.Conv1d(d, 1, 1))

    def forward(self, h, pad):                      # -> log(1 + số khung)
        return self.net(h.transpose(1, 2)).squeeze(1).masked_fill(pad, 0)


class FlowDecoder(nn.Module):
    def __init__(self, d=384, layers=8, heads=6, enc_d=256):
        super().__init__()
        self.inp = nn.Linear(LAT + LAT + enc_d + 16, d)       # x_t | mu | mã âm tiết | vị trí trong âm tiết
        self.t_emb = nn.Sequential(nn.Linear(128, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([AdaBlock(d, heads) for _ in range(layers)])
        self.out_n = nn.LayerNorm(d)
        self.out = nn.Linear(d, LAT)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, xt, t, mu, ench, posf, pad):
        x = self.inp(torch.cat([xt, mu, ench, posf], -1))
        x = x + sinus(torch.arange(x.shape[1], device=x.device), x.shape[-1])[None]
        c = self.t_emb(sinus(t * 1000, 128))[:, None]
        for b in self.blocks:
            x = b(x, c, pad)
        return self.out(self.out_n(x))


def frame_pos_feats(dur, T):
    """dur (B,N) số khung mỗi âm tiết -> (B,T,16): vị trí tương đối trong âm tiết + độ dài âm tiết."""
    B, N = dur.shape
    ends = dur.cumsum(1)
    starts = ends - dur
    t = torch.arange(T, device=dur.device)[None, :, None].float()
    inside = (t >= starts[:, None].float()) & (t < ends[:, None].float())          # (B,T,N)
    idx = inside.float().argmax(-1)                                                 # âm tiết của mỗi khung
    d = dur.gather(1, idx).float().clamp(min=1)
    s = starts.gather(1, idx).float()
    rel = (torch.arange(T, device=dur.device)[None].float() - s + 0.5) / d          # 0..1
    return torch.cat([sinus(rel * 10, 8), sinus(d, 8)], -1), idx


def expand(h, idx):
    """h (B,N,D), idx (B,T) -> (B,T,D)."""
    return h.gather(1, idx[..., None].expand(-1, -1, h.shape[-1]))


@torch.no_grad()
def mas(logp, n_len, t_len):
    """Monotonic Alignment Search. logp (B,N,T) -> đường căn chỉnh (B,N,T) 0/1. Mỗi âm tiết >= 1 khung."""
    B, N, T = logp.shape
    neg = -1e9
    val = torch.full((B, N, T), neg, device=logp.device)
    val[:, 0, 0] = logp[:, 0, 0]
    for t in range(1, T):
        stay = val[:, :, t - 1]
        move = F.pad(val[:, :-1, t - 1], (1, 0), value=neg)
        val[:, :, t] = torch.maximum(stay, move) + logp[:, :, t]
    v = val.cpu().numpy()                     # dò ngược trên CPU: tránh hàng nghìn lần đồng bộ GPU
    nl, tl = n_len.tolist(), t_len.tolist()
    import numpy as np
    p = np.zeros((B, N, T), dtype=np.float32)
    for b in range(B):
        j = int(nl[b]) - 1
        for t in range(int(tl[b]) - 1, -1, -1):
            p[b, j, t] = 1
            if j > 0 and (j == t or v[b, j - 1, t - 1] > v[b, j, t - 1]):
                j -= 1
    return torch.from_numpy(p).to(logp.device)


class VietSpeakMOSS(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = SyllableEncoder()
        self.mu_proj = nn.Linear(256, LAT)
        self.dur = DurationPredictor()
        self.dec = FlowDecoder()

    def forward(self, slots, tone, bnd, n_len, z, t_len):
        """Huấn luyện. z (B,T,LAT) đã chuẩn hoá. Trả về các loss."""
        B, N, _ = slots.shape
        T = z.shape[1]
        spad = torch.arange(N, device=z.device)[None] >= n_len[:, None]
        fpad = torch.arange(T, device=z.device)[None] >= t_len[:, None]
        h = self.enc(slots, tone, bnd, spad)
        mu = self.mu_proj(h)                                                        # (B,N,LAT)
        with torch.no_grad():
            logp = -0.5 * ((mu.float()[:, :, None] - z.float()[:, None]) ** 2).mean(-1)   # (B,N,T)
            logp = logp.masked_fill(spad[:, :, None] | fpad[:, None], -1e4)
            path = mas(logp, n_len, t_len)
        dur = path.sum(-1).long()                                                   # (B,N)
        idx = path.argmax(1)                                                        # (B,T)
        mu_f = expand(mu, idx)
        fm = (~fpad)[..., None].float()
        prior = (((mu_f - z) ** 2) * fm).sum() / (fm.sum() * LAT)
        logd = self.dur(h.detach(), spad)
        dloss = (((logd - torch.log1p(dur.float())) ** 2) * (~spad)).sum() / (~spad).sum()
        posf, _ = frame_pos_feats(dur, T)
        # conditional flow matching (OT path)
        t = torch.sigmoid(torch.randn(B, device=z.device))                          # logit-normal: tập trung giữa
        x0 = torch.randn_like(z)
        tt = t[:, None, None]
        xt = (1 - (1 - 1e-4) * tt) * x0 + tt * z
        v = z - (1 - 1e-4) * x0
        pred = self.dec(xt, t, mu_f, expand(h, idx), posf, fpad)
        floss = (((pred - v) ** 2) * fm).sum() / (fm.sum() * LAT)
        return {"flow": floss, "prior": prior, "dur": dloss}

    @torch.no_grad()
    def generate(self, slots, tone, bnd, steps=8, temp=0.8, pace=1.0, durs=None):
        """Suy luận 1 câu (B=1). Trả về z (1,T,LAT) chuẩn hoá và số khung mỗi âm tiết."""
        N = slots.shape[1]
        spad = torch.zeros(1, N, dtype=torch.bool, device=slots.device)
        h = self.enc(slots, tone, bnd, spad)
        mu = self.mu_proj(h)
        if durs is None:
            durs = torch.clamp(torch.round((torch.expm1(self.dur(h, spad))) * pace), min=1).long()
        T = int(durs.sum())
        posf, idx = frame_pos_feats(durs, T)
        mu_f, eh = expand(mu, idx), expand(h, idx)
        fpad = torch.zeros(1, T, dtype=torch.bool, device=slots.device)
        x = torch.randn(1, T, LAT, device=slots.device) * temp
        for k in range(steps):
            t = torch.full((1,), k / steps, device=slots.device)
            x = x + self.dec(x, t, mu_f, eh, posf, fpad) / steps
        return x, durs
