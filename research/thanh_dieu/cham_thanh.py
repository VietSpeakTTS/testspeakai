"""Chấm THANH ĐIỆU của VietSpeak-HD trên CÂU MỚI (không có trong dữ liệu train).

  .venv-tts/Scripts/python research/thanh_dieu/cham_thanh.py data/ngochuyen --flow prosody_st [--khuon] [--ten nhan] [--luu thư_mục]
Bộ thử: 40 câu đầu của D:/truyen.txt (< 140 ký tự) + 20 câu có "nữa" + 5 câu "óng ả" (research/thanh_dieu/cau_a_hoi.txt).
Đo mỗi âm tiết (biết ranh giới từ độ dài của model): đường cao độ 5 điểm (WORLD), so khuôn THẬT data/<giọng>/khuon_thanh.json:
  - bien_do_ti: biên độ trung vị HD / thật (1,0 = đúng; < 1 = phẳng)
  - lech_hinh: RMSE (bán cung) giữa hình TB của HD và hình thật
Whisper medium: tỉ lệ nhận đúng "nữa" / "ả", CER toàn bộ 65 câu.
"""
import argparse, json, os, re, sys, unicodedata, pathlib
import numpy as np, torch, librosa, soundfile as sf
sys.stdout.reconfigure(encoding="utf-8")
H = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(H), str(H.parent / "vietspeak_hd")]
from thanh_lib import f0_cau, duong_5, thanh_cua, TEN_THANH            # noqa: E402
import synth_hd                                                         # noqa: E402
from synth_hd import VietSpeakHD                                        # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("giong"); ap.add_argument("--flow", default="prosody_st")
ap.add_argument("--khuon", action="store_true"); ap.add_argument("--alpha", type=float, default=0.8); ap.add_argument("--nguong", type=float, default=0.7); ap.add_argument("--thanh", default="nga,hoi,sac")
ap.add_argument("--ten", default=""); ap.add_argument("--luu"); ap.add_argument("--truyen", default="D:/truyen.txt")
a = ap.parse_args(); G = pathlib.Path(a.giong)
K = json.load(open(G / "khuon_thanh.json", encoding="utf-8"))

vb = unicodedata.normalize("NFC", open(a.truyen, encoding="utf-8").read())
tat = [c.strip() for c in re.split(r"(?<=[.!?…])\s+|\n+", vb) if c.strip()]
chung = [c for c in tat if 30 < len(c) < 140 and not re.search(r"\bnữa\b", c.lower())][:40]
nua = [c for c in tat if re.search(r"\bnữa\b", c.lower()) and len(c) < 160][:20]
ahoi = [l.strip() for l in open(H / "cau_a_hoi.txt", encoding="utf-8") if l.strip()]
BO = [("chung", c) for c in chung] + [("nữa", c) for c in nua] + [("ả", c) for c in ahoi]

_CU12 = "D:/models/vixtts/venv/Lib/site-packages/torch/lib"; os.add_dll_directory(_CU12); os.environ["PATH"] = _CU12 + os.pathsep + os.environ["PATH"]
from faster_whisper import WhisperModel                                 # noqa: E402
W = WhisperModel("medium", device="cuda", compute_type="int8_float16")
from vietspeak.frontend.normalizer.normalizer import Normalizer         # noqa: E402
NM = Normalizer()

tts = VietSpeakHD(G, G / "ckpt_hd" / "vocos_hd_best.pt", head="mel_head_f0_gan.pt", threads=8); tts.dung_ngu_dieu_flow(G / a.flow)
if a.khuon:
    from khuon_thanh import KhuonThanh
    tts.khuon = KhuonThanh(G, alpha=a.alpha, nguong=a.nguong, thanh=tuple(a.thanh.split(",")))
bat = {}; _d = synth_hd.fx.dur75_to_dur100; synth_hd.fx.dur75_to_dur100 = lambda d: bat.setdefault("d100", _d(d))
_f = tts.vs.front; tts.vs.front = lambda s: bat.setdefault("q", _f(s))
ch = lambda s: re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", unicodedata.normalize("NFC", s.lower()))).strip()


def ed(x, y):
    p = list(range(len(y) + 1))
    for i, u in enumerate(x, 1):
        q = [i]
        for j, v in enumerate(y, 1): q.append(min(p[j] + 1, q[j - 1] + 1, p[j - 1] + (u != v)))
        p = q
    return p[-1]


gom = {}; dung = {"nữa": [0, 0], "ả": [0, 0]}; loi = tong = 0
if a.luu: os.makedirs(a.luu, exist_ok=True)
for i, (nhom, c) in enumerate(BO):
    bat.clear(); torch.manual_seed(i)
    with torch.no_grad():
        y = tts.voc.decode(tts.mel(c))[0].numpy()
    q, d100 = bat["q"], np.asarray(bat["d100"]); si = [int(v) for v in q.syl_idx] + [-1] * max(0, len(d100) - len(q.syl_idx))
    st0 = np.concatenate([[0], np.cumsum(d100)]) / 100; t, st, _ = f0_cau(y, 24000)
    sy = list(q.syllables)
    for k, s in enumerate(sy):
        idx = [j for j, v in enumerate(si[:len(d100)]) if v == k]
        if not idx: continue
        a0, b0 = st0[idx[0]], st0[idx[-1] + 1]; d = duong_5(t, st, a0, b0)
        if np.isnan(d).any(): continue
        j = idx[-1] + 1; cuoi = j >= len(si) or si[j] < 0
        gom.setdefault((thanh_cua(s), "cuoi" if cuoi else "giua"), []).append(d)
    h = ch(" ".join(s_.text for s_ in W.transcribe(librosa.resample(y, orig_sr=24000, target_sr=16000), language="vi", beam_size=5)[0]))
    ref = ch(NM.to_text(c)); loi += ed(ref, h); tong += len(ref)
    if nhom in dung:
        ok = re.search(rf"\b{nhom}\b", h) is not None; dung[nhom][0] += ok; dung[nhom][1] += 1
        if a.luu: sf.write(f"{a.luu}/{nhom}_{i:02d}_{'dung' if ok else 'SAI'}.wav", y, 24000)

print(f"== {a.ten or a.flow}{' + KHUÔN' if a.khuon else ''}: Whisper 'nữa' {dung['nữa'][0]}/{dung['nữa'][1]} | 'ả' {dung['ả'][0]}/{dung['ả'][1]} "
      f"| CER 65 câu {100*loi/max(tong,1):.1f}%" + (f" | khuôn sửa {tts.khuon.dem}" if a.khuon else ""))
KQ = {}
for th in TEN_THANH:
    for vt in ("giua", "cuoi"):
        D = np.array(gom.get((th, vt), [])); k = K.get(th, {}).get(vt)
        if len(D) < 5 or not k: continue
        hinh = (D - D.mean(1, keepdims=True)).mean(0); bd = float(np.median(np.ptp(D, 1)))
        lech = float(np.sqrt(np.mean((hinh - np.asarray(k["duong"])) ** 2))); ti = bd / k["bien_do"]
        KQ[f"{th}_{vt}"] = {"n": len(D), "bien_do_ti": round(ti, 2), "lech_hinh": round(lech, 2)}
        print(f"  {th:6s} {vt:4s} n={len(D):4d} | hình HD [{' '.join(f'{v:+5.1f}' for v in hinh)}] thật [{' '.join(f'{v:+5.1f}' for v in k['duong'])}]"
              f" | biên độ HD/thật {ti:.2f} | lệch hình {lech:.2f}")
json.dump({"dung": dung, "cer": loi / max(tong, 1), "thanh": KQ}, open(G / f"cham_thanh_{a.ten or 'x'}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
