"""Sai số theo TỪNG ÂM VỊ: thật vs MOSS khứ hồi vs v1 (cùng độ dài MFA -> khớp từng khung 10 ms).
Trả lời: âm nào model làm kém nhất? lỗi do model hay do codec MOSS?

  .venv-tts\\Scripts\\python research\\moss_vietspeak\\diag_am_vi.py <ckpt> data\\nho_ngot_ngao --n 80
"""
import argparse, glob, os, sys, collections
import numpy as np, soundfile as sf, torch, librosa

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from synth_v1 import ReaderV1, fx, RATIO, fit_frames          # noqa: E402
from train_utils import codes_to_lat                          # noqa: E402
from vietspeak.frontend.phonemizer import phoneme_set as ps   # noqa: E402
import audio_core as ac                                       # noqa: E402
sys.stdout.reconfigure(encoding="utf-8")

ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("data"); ap.add_argument("--n", type=int, default=80)
a = ap.parse_args()
r = ReaderV1(a.ckpt)
CHU = {"d": "đ", "z": "d/gi/r", "c": "c/k/q", "k": "kh?", "ch": "ch/tr", "s": "s/x", "nh": "nh", "ng": "ng/ngh"}


def real48(uid):                     # tái hiện y hệt prep_v1: cắt + khuếch đại như VietSpeak
    x, sr = sf.read(os.path.join(a.data, "raw", uid + ".wav"), dtype="float32", always_2d=True); x = x[:, 0]
    x24 = ac.resample_fft(x, sr, ac.SR); s_, e_ = ac.speech_span(x24); pad = int(0.1 * ac.SR)
    s0, e0 = max(0, s_ - pad), min(len(x24), e_ + pad); seg = x24[s0:e0]
    g = float(np.dot(ac.apply_gain(seg, -23.0), seg) / max(np.dot(seg, seg), 1e-12))
    return x[int(s0 * 2): int(e0 * 2)] * g


@torch.no_grad()
def dec(zn):
    s = (zn[0] * r.std + r.mean).T[None]
    y = r.moss.quantizer.output_proj(s).float(); L = torch.tensor([y.shape[-1]], device="cuda")
    for m in r.moss.decoder: y, L = m(y, L)
    y, L = r.moss._restore_channels_from_codec(y, L); return y[0].mean(0).cpu().numpy()


mel = lambda y: np.log(librosa.feature.melspectrogram(y=y, sr=48000, n_fft=2048, hop_length=480, n_mels=80) + 1e-5)
err_m, err_c, cnt = collections.defaultdict(list), collections.defaultdict(list), collections.Counter()
vec_r, vec_g = collections.defaultdict(list), collections.defaultdict(list)   # vector mel TB mỗi đoạn
files = sorted(glob.glob(os.path.join(a.data, "v1", "*.npz")))[:: 37][: a.n]
for f in files:
    z = np.load(f); uid = os.path.basename(f)[:-4]
    t = lambda k: torch.from_numpy(np.asarray(z[k], np.int64))[None].cuda()
    d75 = torch.from_numpy(np.asarray(z["dur75"], np.int64)).cuda(); d100 = np.asarray(z["dur100"])
    with torch.no_grad():
        x, *_ = r.vs.backbone(t("ph"), t("tone"), t("pos"), t("bnd"), t("cls"), d75[None], torch.from_numpy(d100).cuda()[None])
        T12 = -(-x.shape[-1] // RATIO); torch.manual_seed(0)
        gen = dec(r.head.generate(fit_frames(x.transpose(1, 2), T12), steps=8, temp=0.8))
    rt = dec(((codes_to_lat(z["codes"]) - r.mean) / r.std)[None])
    M = [mel(y) for y in (real48(uid), rt, gen)]
    T = min(m.shape[1] for m in M); Mr, Mc, Mg = (m[:, :T] for m in M)
    b = np.concatenate([[0], np.cumsum(d100)])
    for i, pid in enumerate(z["ph"]):
        p = ps.PHONEMES[pid]; s0, e0 = int(b[i]), min(int(b[i + 1]), T)
        if p.startswith("<") or e0 <= s0: continue
        err_m[p].append(np.abs(Mg[:, s0:e0] - Mr[:, s0:e0]).mean()); err_c[p].append(np.abs(Mc[:, s0:e0] - Mr[:, s0:e0]).mean())
        cnt[p] += 1
        vec_r[p].append(Mr[:, s0:e0].mean(1)); vec_g[p].append(Mg[:, s0:e0].mean(1))

rows = sorted(((np.mean(err_m[p]), np.mean(err_c[p]), cnt[p], p) for p in cnt if cnt[p] >= 15), reverse=True)
allm = np.mean([v for p in err_m for v in err_m[p]])
print(f"{len(files)} câu. Sai số log-mel theo âm vị (cao = tệ). TB mọi âm vị: model {allm:.3f}\n")
print(f"{'hạng':>4} {'âm vị':8s} {'chữ':8s} {'model':>6s} {'codec':>6s} {'model−codec':>11s} {'số lần':>6s}")
for k, (m, c, n, p) in enumerate(rows, 1):
    mark = "  <== đ" if p == "d" else ""
    print(f"{k:4d} {p:8s} {CHU.get(p, p):8s} {m:6.3f} {c:6.3f} {m - c:11.3f} {n:6d}{mark}")

# ---- "đ" bị nghe thành âm gì? phân loại mỗi đoạn theo mẫu TB của âm THẬT gần nhất ----
CAND = [p for p in ["d", "n", "nh", "l", "t", "z", "ng", "m", "b"] if len(vec_r[p]) >= 10]
tmpl = {p: np.mean(vec_r[p], 0) for p in CAND}
def classify(v): return min(CAND, key=lambda p: np.linalg.norm(v - tmpl[p]))
for nhom, src in (("THẬT", vec_r), ("MODEL", vec_g)):
    c = collections.Counter(classify(v) for v in src["d"])
    tot = sum(c.values())
    print(f"'đ' {nhom} ({tot} đoạn) gần với mẫu: " + ", ".join(f"{CHU.get(k,k)} {v*100/tot:.0f}%" for k, v in c.most_common()))
