"""VietSpeak-MOSS v1: backbone VietSpeak (G1+G2, đã train, ĐÓNG BĂNG) + đầu flow matching sinh vector MOSS.

  âm vị + độ dài MFA -> VietSpeakLPCNet.backbone() -> đặc trưng [IN_CH, T100] @100 khung/s
  -> gộp mỗi 8 khung (=80 ms = 1 khung MOSS) -> điều kiện [T12, d]
  -> FlowDecoder (flow matching, 6-8 bước Euler) -> vector RVQ 512 chiều @12,5 khung/s -> MOSS -> 48 kHz

Khác v0: KHÔNG tự căn chỉnh (MAS) nữa. Căn chỉnh do MFA (lúc train) và G1.dur (lúc đọc) lo — đúng cách VietSpeak.
"""
import pathlib, sys
import torch
import torch.nn as nn

VS = pathlib.Path(r"D:\phanmem\claude\LearningAI")
for p in (VS / "training" / "lpcnet", VS / "training" / "models", VS / "shared", VS / "tools"):
    sys.path.insert(0, str(p))
from model import VietSpeakLPCNet, IN_CH                    # noqa: E402  (model.py của VietSpeak)

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import importlib.util                                       # model.py của mình trùng tên -> nạp theo đường dẫn
_spec = importlib.util.spec_from_file_location("vsm_v0", pathlib.Path(__file__).parent / "model.py")
_v0 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_v0)
AdaBlock, sinus = _v0.AdaBlock, _v0.sinus

LAT, RATIO = 512, 8                                          # 100 khung/s : 12,5 khung/s


def load_backbone_safe(vs: VietSpeakLPCNet, ckpt):
    """Như VietSpeakLPCNet.load_backbone nhưng weights_only=True (không chạy mã trong pickle)."""
    st = torch.load(ckpt, map_location="cpu", weights_only=True)
    sd = st["model"] if "model" in st else st
    vs.g1.load_state_dict({k[3:]: v for k, v in sd.items() if k.startswith("g1.")})
    vs.g2.load_state_dict({k[3:]: v for k, v in sd.items() if k.startswith("g2.")})


class CondEncoder(nn.Module):
    """[B, T12*8, IN_CH] -> [B, T12, d]: ghép 8 khung con giữ nguyên thứ tự thời gian bên trong 80 ms."""

    def __init__(self, d=320, layers=2, heads=4, drop=0.1, use_f0=False):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(IN_CH * RATIO, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, d))
        # B-012: nhánh cao độ RIÊNG (logF0 chuẩn hoá + vuv, 8 khung con) — trước đây F0 chỉ là 1/213 kênh nên bị bỏ qua
        self.f0p = nn.Sequential(nn.Linear(2 * RATIO, d), nn.GELU(), nn.Linear(d, d)) if use_f0 else None
        self.blocks = nn.ModuleList([AdaBlock(d, heads) for _ in range(layers)])
        self.c0 = nn.Parameter(torch.zeros(1, 1, d))

    def forward(self, x100, pad, f0=None, spk=None):
        B, T8, C = x100.shape
        x = self.proj(x100.reshape(B, T8 // RATIO, RATIO * C))
        if self.f0p is not None:                       # f0 [B, T8, 2]
            x = x + self.f0p(f0.reshape(B, T8 // RATIO, RATIO * 2))
        x = x + sinus(torch.arange(x.shape[1], device=x.device), x.shape[-1])[None]
        for b in self.blocks:
            x = b(x, self.c0.expand(B, 1, -1) + (spk if spk is not None else 0), pad)
        return x


class FlowDecoder(nn.Module):
    def __init__(self, d=320, layers=6, heads=4, drop=0.1):
        super().__init__()
        self.inp = nn.Linear(LAT + d, d)
        self.drop = nn.Dropout(drop)
        self.t_emb = nn.Sequential(nn.Linear(128, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([AdaBlock(d, heads) for _ in range(layers)])
        self.out_n = nn.LayerNorm(d)
        self.out = nn.Linear(d, LAT)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, xt, t, cond, pad, spk=None):
        x = self.drop(self.inp(torch.cat([xt, cond], -1)))
        x = x + sinus(torch.arange(x.shape[1], device=x.device), x.shape[-1])[None]
        c = self.t_emb(sinus(t * 1000, 128))[:, None]
        if spk is not None:
            c = c + spk
        for b in self.blocks:
            x = b(x, c, pad)
        return self.out(self.out_n(x))


class VSMossHead(nn.Module):
    def __init__(self, use_f0=False, use_spk=False):
        super().__init__()
        self.use_f0, self.use_spk = use_f0, use_spk
        # v2 (cách A): vector giọng ZeroTTS (10×768) -> [B,1,d], điều biến AdaLN của cả CondEncoder và FlowDecoder
        self.spk = nn.Sequential(nn.Linear(768, 320), nn.GELU(), nn.Linear(320, 320)) if use_spk else None
        self.cond = CondEncoder(use_f0=use_f0)
        self.dec = FlowDecoder()
        # Điều kiện "rỗng" cho classifier-free guidance (CFG): học khi giấu văn bản đi
        self.null = nn.Parameter(torch.zeros(1, 1, 320))

    def spk_vec(self, emb):
        return None if (self.spk is None or emb is None) else self.spk(emb).mean(1, keepdim=True)

    def loss(self, x100, z, t_len, p_uncond=0.0, f0=None, emb=None):
        """x100 [B, T*8, IN_CH] (đặc trưng backbone), z [B, T, 512] đã chuẩn hoá.
        p_uncond > 0: thay điều kiện bằng `null` cho một phần câu -> học được nhánh vô điều kiện cho CFG."""
        B, T, _ = z.shape
        pad = torch.arange(T, device=z.device)[None] >= t_len[:, None]
        sv = self.spk_vec(emb)
        cond = self.cond(x100, pad, f0, sv)
        if p_uncond > 0:
            drop = (torch.rand(B, device=z.device) < p_uncond)[:, None, None]
            cond = torch.where(drop, self.null.to(cond.dtype).expand_as(cond), cond)
        t = torch.sigmoid(torch.randn(B, device=z.device))
        x0 = torch.randn_like(z)
        tt = t[:, None, None]
        xt = (1 - (1 - 1e-4) * tt) * x0 + tt * z
        v = z - (1 - 1e-4) * x0
        pred = self.dec(xt, t, cond, pad, sv)
        fm = (~pad)[..., None].float()
        return (((pred - v) ** 2) * fm).sum() / (fm.sum() * LAT)

    @torch.no_grad()
    def generate(self, x100, steps=8, temp=0.8, cfg=1.0, f0=None, emb=None):
        """cfg > 1: v = v_rỗng + cfg·(v_điều_kiện − v_rỗng) — phóng đại khác biệt do văn bản tạo ra
        (tách các âm gần nhau như đ/n). Chạy lô 2 nên chậm ~2 lần."""
        T = x100.shape[1] // RATIO
        pad = torch.zeros(1, T, dtype=torch.bool, device=x100.device)
        sv = self.spk_vec(emb)
        cond = self.cond(x100, pad, f0, sv)
        x = torch.randn(1, T, LAT, device=x100.device) * temp
        if cfg != 1.0:
            cond2, pad2 = torch.cat([cond, self.null.expand_as(cond)]), pad.expand(2, -1)
        for k in range(steps):
            t = torch.full((1,), k / steps, device=x100.device)
            if cfg != 1.0:
                vc, vu = self.dec(x.expand(2, -1, -1), t.expand(2), cond2, pad2, None if sv is None else sv.expand(2, -1, -1)).chunk(2)
                v = vu + cfg * (vc - vu)
            else:
                v = self.dec(x, t, cond, pad, sv)
            x = x + v / steps
        return x


def fit_frames(x100, T12):
    """Cắt/đệm đặc trưng 100 khung/s cho đúng T12*8 khung (lặp khung cuối)."""
    need = T12 * RATIO
    if x100.shape[1] >= need:
        return x100[:, :need]
    return torch.cat([x100, x100[:, -1:].expand(-1, need - x100.shape[1], -1)], 1)


def f0_feat(lf75, vuv75, T100, T12, mu, sd, fill=True):
    """logF0 (75 khung/s, log Hz) + vuv -> [1, T12*8, 2] cho nhánh cao độ.
    fill=True: lấp đoạn vô thanh bằng nội suy tuyến tính (F0 thật = 0 ở đó; G2 thì vốn liên tục)."""
    import numpy as np
    import torch.nn.functional as F
    lf = np.asarray(lf75, np.float64).copy(); v = np.asarray(vuv75, np.float64)
    if fill:
        on = v > 0.5
        if on.any():
            idx = np.arange(len(lf)); lf = np.interp(idx, idx[on], lf[on])
        else:
            lf[:] = mu
    f = torch.tensor(np.stack([(lf - mu) / sd, v]), dtype=torch.float32)[None]          # [1, 2, T75]
    f = F.interpolate(f, size=T100, mode="linear", align_corners=False)                  # như backbone
    return fit_frames(f.transpose(1, 2), T12)
