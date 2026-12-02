"""So MỘT âm tiết (vd "nữa") giữa bản thu thật (MFA TextGrid) và VietSpeak-HD đọc lại đúng câu đó.
  .venv-tts/Scripts/python research/thanh_dieu/so_am_tiet.py nữa [số câu]
Đo: độ dài, đường cao độ 5 điểm (bán cung so với trung vị câu), độ "gãy" giữa âm tiết (năng lượng đáy giữa so với 2 đầu, dB),
tỉ lệ khung vô thanh/rè giữa âm tiết (pyin không bắt được cao độ).
"""
import glob, re, sys, unicodedata, pathlib
import numpy as np, librosa, torch
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "D:/phanmem/claude/doctiengviet/research/vietspeak_hd")
import synth_hd
from synth_hd import VietSpeakHD
TU = unicodedata.normalize("NFC", sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 12
G = "data/ngochuyen"


def dac_trung(y, sr, a, b, ref_hz):
    s = y[int(a * sr):int(b * sr)]
    f0, vf, _ = librosa.pyin(s, fmin=80, fmax=450, sr=sr, frame_length=int(0.04 * sr), hop_length=int(0.005 * sr))
    t = np.linspace(0, 1, len(f0)); ok = vf & ~np.isnan(f0)
    st = 12 * np.log2(f0 / ref_hz)
    diem = [float(np.nanmedian(st[(t >= lo) & (t < lo + 0.2) & ok])) if np.any((t >= lo) & (t < lo + 0.2) & ok) else np.nan for lo in np.arange(0, 1, 0.2)]
    rms = librosa.feature.rms(y=s, frame_length=int(0.02 * sr), hop_length=int(0.005 * sr))[0]; db = 20 * np.log10(rms + 1e-6); k = len(db)
    gay = float(np.min(db[k // 4: 3 * k // 4]) - max(np.median(db[: k // 4]), np.median(db[3 * k // 4:]))) if k > 8 else np.nan
    m = (t > 0.3) & (t < 0.7); ro = float(1 - ok[m].mean()) if m.any() else np.nan
    return b - a, diem, gay, ro


def ref(y, sr):
    f0, vf, _ = librosa.pyin(y, fmin=80, fmax=450, sr=sr); return float(np.nanmedian(f0[vf]))


def tg_tu(f):
    s = open(f, encoding="utf-8").read(); w = s.split('name = "words"')[1].split('name = "')[0]
    return [(float(a), float(b), unicodedata.normalize("NFC", x)) for a, b, x in re.findall(r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "([^"]*)"', w)]


ds = []
for f in sorted(glob.glob(f"{G}/mfa_tg/*.TextGrid"), key=lambda p: int(pathlib.Path(p).stem) if pathlib.Path(p).stem.isdigit() else 0):
    for a, b, x in tg_tu(f):
        if x == TU:
            ds.append((pathlib.Path(f).stem, a, b)); break
    if len(ds) >= N: break
print(f"{len(ds)} câu thật có '{TU}'")

tts = VietSpeakHD(G, f"{G}/ckpt_hd/vocos_hd_best.pt", head="mel_head_f0_gan.pt", threads=8); tts.dung_ngu_dieu_flow(f"{G}/prosody_st")
bat = {}
_d = synth_hd.fx.dur75_to_dur100
synth_hd.fx.dur75_to_dur100 = lambda d: bat.setdefault("d100", _d(d))
_f = tts.vs.front
tts.vs.front = lambda s: bat.setdefault("q", _f(s))
KQ = {"that": [], "hd": []}
for ten, a, b in ds:
    txt = open(f"{G}/raw/{ten}.txt", encoding="utf-8").read().strip()
    y, sr = librosa.load(f"{G}/raw/{ten}.wav", sr=24000); KQ["that"].append(dac_trung(y, sr, a, b, ref(y, sr)))
    bat.clear(); torch.manual_seed(0); m = tts.mel(txt); yh = tts.voc.decode(m)[0].numpy()
    q, d100 = bat["q"], np.asarray(bat["d100"]); si = [int(v) for v in q.syl_idx]
    syl = [unicodedata.normalize("NFC", s.lower()) for s in q.syllables]
    if TU not in syl: print("  bỏ (chuẩn hoá khác):", ten); KQ["that"].pop(); continue
    k = syl.index(TU); idx = [i for i, v in enumerate(si) if v == k]
    if len(si) < len(d100): si += [-1] * (len(d100) - len(si))
    st = d100.cumsum() - d100; a2, b2 = st[idx[0]] / 100, (st[idx[-1]] + d100[idx[-1]]) / 100
    KQ["hd"].append(dac_trung(yh, 24000, a2, b2, ref(yh, 24000)))
    th, hd = KQ["that"][-1], KQ["hd"][-1]
    f = lambda v: " ".join(f"{x:+5.1f}" for x in v[1])
    print(f"#{ten:5s} THẬT {th[0]:.2f}s [{f(th)}] gãy {th[2]:+5.1f} dB rè {th[3]:.2f} | HD {hd[0]:.2f}s [{f(hd)}] gãy {hd[2]:+5.1f} dB rè {hd[3]:.2f}", flush=True)
for k in KQ:
    v = KQ[k]
    print(f"TB {k:4s}: dài {np.mean([x[0] for x in v]):.3f}s | cao độ [{' '.join(f'{x:+5.1f}' for x in np.nanmean([x[1] for x in v], 0))}] "
          f"| gãy {np.nanmean([x[2] for x in v]):+5.1f} dB | rè giữa {np.nanmean([x[3] for x in v]):.2f}")
