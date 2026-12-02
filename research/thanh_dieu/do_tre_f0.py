"""Đo độ TRỄ giữa F0 đưa vào MelHead và cao độ âm ra (tương quan chéo đạo hàm), nhiều câu mới."""
import re, sys, pathlib, unicodedata, numpy as np, torch
sys.stdout.reconfigure(encoding="utf-8")
H = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(H), str(H.parent / "vietspeak_hd")]
from thanh_lib import f0_cau
from synth_hd import VietSpeakHD
G = pathlib.Path("data/ngochuyen")
tts = VietSpeakHD(G, G / "ckpt_hd/vocos_hd_best.pt", head="mel_head_f0_gan.pt", threads=8); tts.dung_ngu_dieu_flow(G / "prosody_st")
bat = {}
class Bat:
    dem = {}
    def am_tiet(self, *a): return []
    def keo_dai_dur(self, ds, d): return d
    def ep(self, ds, d, lf): bat["lf"] = lf[0, 0].numpy().copy(); return lf
tts.khuon = Bat()
vb = unicodedata.normalize("NFC", open("D:/truyen.txt", encoding="utf-8").read())
cau = [c.strip() for c in re.split(r"(?<=[.!?…])\s+|\n+", vb) if 40 < len(c.strip()) < 140][:25]
tre = []
for i, c in enumerate(cau):
    torch.manual_seed(i)
    with torch.no_grad(): y = tts.voc.decode(tts.mel(c))[0].numpy()
    lf = bat["lf"]; t, st, med = f0_cau(y, 24000)
    vin = 12 * np.log2(np.exp(lf) / med); tin = (np.arange(len(vin)) + 0.5) / 75
    vout = np.interp(tin, t, np.nan_to_num(st, nan=np.nan)); ok = ~np.isnan(vout)
    best = max(range(-8, 9), key=lambda k: np.corrcoef(np.diff(vin)[max(0,-k):len(vin)-1-max(0,k)][ok[1:][max(0,-k):len(vin)-1-max(0,k)]],
                                                        np.diff(np.nan_to_num(vout))[max(0,k):len(vin)-1-max(0,-k)][ok[1:][max(0,-k):len(vin)-1-max(0,k)]])[0, 1])
    tre.append(best)
print("độ trễ (khung 13,3 ms) từng câu:", tre)
print(f"trung vị {np.median(tre):+.1f} khung = {np.median(tre)*13.3:+.0f} ms (dương = âm ra CHẬM hơn F0 vào)")
