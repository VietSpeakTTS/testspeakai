"""So đường cao độ ĐƯA VÀO MelHead (sau flow/khuôn) với cao độ ÂM RA, từng âm tiết, 1 câu."""
import sys, pathlib, numpy as np, torch
sys.stdout.reconfigure(encoding="utf-8")
H = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(H), str(H.parent / "vietspeak_hd")]
from thanh_lib import f0_cau, duong_5, thanh_cua
from khuon_thanh import KhuonThanh
import synth_hd
from synth_hd import VietSpeakHD
G = pathlib.Path("data/ngochuyen"); cau = sys.argv[1]; dung_khuon = len(sys.argv) > 2
tts = VietSpeakHD(G, G / "ckpt_hd/vocos_hd_best.pt", head="mel_head_f0_gan.pt", threads=8); tts.dung_ngu_dieu_flow(G / "prosody_st")
kt = KhuonThanh(G); bat = {}
_ep = kt.ep
def ep(ds, d, lf):
    out = _ep(ds, d, lf) if dung_khuon else lf
    bat["lf"] = out[0, 0].numpy().copy(); bat["d75"] = d.numpy().copy(); return out
kt.ep = ep; tts.khuon = kt
if not dung_khuon: kt.keo_dai_dur = lambda ds, d: d
_f = tts.vs.front; tts.vs.front = lambda s: bat.setdefault("q", _f(s))
torch.manual_seed(0)
with torch.no_grad(): y = tts.voc.decode(tts.mel(cau))[0].numpy()
q = bat["q"]; lf = bat["lf"]; d75 = bat["d75"]; si = [int(v) for v in q.syl_idx] + [-1] * 50
t, st, med = f0_cau(y, 24000); st0 = np.concatenate([[0], np.cumsum(d75)])
vao = 12 * np.log2(np.exp(lf) / med)
for k, s in enumerate(q.syllables):
    idx = [j for j, v in enumerate(si[:len(d75)]) if v == k]
    a, b = int(st0[idx[0]]), int(st0[idx[-1] + 1])
    v5 = [float(x.mean()) for x in np.array_split(vao[a:b], 5)]
    r5 = duong_5(t, st, a / 75, b / 75)
    f = lambda v: " ".join(f"{x:+5.1f}" for x in v)
    print(f"{s:8s} {thanh_cua(s):6s} {(b-a)/75:.2f}s | VÀO [{f(v5)}] | RA [{f(r5)}]")
