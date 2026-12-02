"""Phép thử L-013: MelHead có BÁM F0 đầu vào không? Dịch F0 cả câu +k bán cung / ép âm tiết 'ả' rơi sâu -> đo cao độ âm ra."""
import sys, pathlib, numpy as np, torch
sys.stdout.reconfigure(encoding="utf-8")
H = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(H), str(H.parent / "vietspeak_hd")]
from thanh_lib import f0_cau
import synth_hd
from synth_hd import VietSpeakHD
G = pathlib.Path("data/ngochuyen")
tts = VietSpeakHD(G, G / "ckpt_hd/vocos_hd_best.pt", head="mel_head_f0_gan.pt", threads=8); tts.dung_ngu_dieu_flow(G / "prosody_st")
print("use_f0:", tts.use_f0)
cau = "Chị ả là người rất đẹp."


class Ep:                                                            # thay khuôn: dịch cả câu k bán cung
    def __init__(self, k): self.k = k; self.dem = {}
    def am_tiet(self, *a): return []
    def keo_dai_dur(self, ds, d): return d
    def ep(self, ds, d, lf): return lf + self.k * np.log(2) / 12


for k in [0, 3, 6, -6]:
    tts.khuon = Ep(k); torch.manual_seed(0)
    with torch.no_grad(): y = tts.voc.decode(tts.mel(cau))[0].numpy()
    t, st, med = f0_cau(y, 24000)
    print(f"dịch F0 vào {k:+d} bán cung -> trung vị cao độ RA {med:6.1f} Hz ({12*np.log2(med/ref) if k else 0:+.1f} bán cung)" if k else f"gốc: {med:.1f} Hz")
    if k == 0: ref = med
