"""Chẩn đoán "ngắn lưỡi": tách nguyên nhân bằng các bản đối chứng trên câu CÓ bản thu thật.

  A  thật           : bản thu người
  B  MOSS khứ hồi   : thật -> MOSS -> giải mã           (trần của codec)
  C  v1 + độ dài MFA, temp 0.8   (độ dài ĐÚNG)
  D  v1 + độ dài G1,  temp 0.8   (đang dùng)
  E  v1 + độ dài MFA, temp 1.0, 16 bước  (bớt làm mượt)
Đo: HF 4-16 kHz (âm xát s/x/ch), Whisper CER, và tỉ lệ độ dài phụ âm G1/MFA.
"""
import glob, os, sys, re
import numpy as np, soundfile as sf, torch, librosa, jiwer

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from synth_v1 import ReaderV1, fx, RATIO, fit_frames      # noqa: E402
from common import hf_ratio                               # noqa: E402
from train_utils import codes_to_lat                      # noqa: E402
from faster_whisper import WhisperModel                   # noqa: E402
sys.stdout.reconfigure(encoding="utf-8")

CK = sys.argv[1]; DATA = sys.argv[2]
OUT = os.path.join(HERE, "out_v1", "chan_doan"); os.makedirs(OUT, exist_ok=True)
TEXTS = open(os.path.join(HERE, "out_v1", "so_sanh", "giong_goc_that.txt"), encoding="utf-8").read().splitlines()
r = ReaderV1(CK); wm = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=6)
VOWELS = {"a", "aw", "ax", "e", "ee", "i", "ie", "o", "oo", "ow", "u", "uo", "uow", "uw"}
from vietspeak.frontend.phonemizer import phoneme_set as ps   # noqa: E402

norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()
idx = {}
for f in glob.glob(os.path.join(DATA, "v1", "*.npz")):
    z = np.load(f)
    if str(z["text"]) in TEXTS: idx[str(z["text"])] = f


@torch.no_grad()
def decode_lat(zn):
    s = (zn[0] * r.std + r.mean).T[None]
    a = r.moss.quantizer.output_proj(s).float(); L = torch.tensor([a.shape[-1]], device="cuda")
    for m in r.moss.decoder: a, L = m(a, L)
    a, L = r.moss._restore_channels_from_codec(a, L); return a[0].mean(0).cpu().numpy()


@torch.no_grad()
def gen(z, dur75, temp, steps):
    t = lambda k: torch.from_numpy(np.asarray(z[k], np.int64))[None].cuda()
    d75 = torch.as_tensor(dur75).long().cuda()
    d100 = torch.from_numpy(fx.dur75_to_dur100(d75.cpu().numpy())).cuda()
    x, *_ = r.vs.backbone(t("ph"), t("tone"), t("pos"), t("bnd"), t("cls"), d75[None], d100[None])
    T12 = -(-x.shape[-1] // RATIO); torch.manual_seed(0)
    return decode_lat(r.head.generate(fit_frames(x.transpose(1, 2), T12), steps=steps, temp=temp))


res = {k: {"hf": [], "cer": []} for k in "ABCDE"}; ratio_c, ratio_v = [], []
for text in TEXTS:
    z = np.load(idx[text]); uid = os.path.basename(idx[text])[:-4]
    real, sr = sf.read(os.path.join(DATA, "raw", uid + ".wav"), dtype="float32")
    real = librosa.resample(real if real.ndim == 1 else real.mean(1), orig_sr=sr, target_sr=48000)
    lat = codes_to_lat(z["codes"]); zn = ((lat - r.mean) / r.std)[None]
    t = lambda k: torch.from_numpy(np.asarray(z[k], np.int64))[None].cuda()
    with torch.no_grad():
        _, dl, _, _ = r.vs.g1(t("ph"), t("tone"), t("pos"), t("bnd"), t("cls"))
    g1d = (torch.exp(dl[0, 0]) - 1).round().long().clamp_min(2).cpu().numpy()
    mfa = np.asarray(z["dur75"]); phs = [ps.PHONEMES[i] for i in z["ph"]]
    for p, a, b in zip(phs, g1d, mfa):
        if p.startswith("<"): continue
        (ratio_v if p in VOWELS else ratio_c).append((a, b))
    outs = {"A": real, "B": decode_lat(zn), "C": gen(z, mfa, 0.8, 8), "D": gen(z, g1d, 0.8, 8), "E": gen(z, mfa, 1.0, 16)}
    for k, y in outs.items():
        sf.write(os.path.join(OUT, f"{k}_{uid}.wav"), y, 48000)
        h = " ".join(s.text for s in wm.transcribe(librosa.resample(y, orig_sr=48000, target_sr=16000), language="vi")[0])
        res[k]["hf"].append(hf_ratio(y)); res[k]["cer"].append(jiwer.cer(norm(text), norm(h) or "-"))

name = {"A": "thật", "B": "MOSS khứ hồi", "C": "v1 + độ dài MFA, temp 0.8", "D": "v1 + độ dài G1 (đang dùng)",
        "E": "v1 + độ dài MFA, temp 1.0, 16 bước"}
print(f"{'':36s} {'HF %':>6s} {'HF/thật':>8s} {'CER':>6s}")
hfA = np.mean(res["A"]["hf"])
for k in "ABCDE":
    print(f"{k} {name[k]:34s} {np.mean(res[k]['hf'])*100:6.2f} {np.mean(res[k]['hf'])/hfA:8.2f} {np.mean(res[k]['cer'])*100:5.1f}%")
c, v = np.array(ratio_c), np.array(ratio_v)
print(f"\nĐộ dài (khung 13,3 ms) G1 so với MFA thật:")
print(f"  phụ âm   : G1 TB {c[:,0].mean():.2f}  MFA TB {c[:,1].mean():.2f}  -> G1/MFA = {c[:,0].sum()/c[:,1].sum():.2f}")
print(f"  nguyên âm: G1 TB {v[:,0].mean():.2f}  MFA TB {v[:,1].mean():.2f}  -> G1/MFA = {v[:,0].sum()/v[:,1].sum():.2f}")
print(f"File nghe: {OUT}")
