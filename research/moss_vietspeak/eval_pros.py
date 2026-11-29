"""Đánh giá bộ sinh ngữ điệu flow (prosody_flow) so với G1/G2 hồi quy.
  .venv-tts\\Scripts\\python research\\moss_vietspeak\\eval_pros.py data\\nho_ngot_ngao [ckpt]
1) Mức ngữ điệu (60 câu dữ liệu): độ rộng cao độ trong câu, độ biến thiên độ dài âm — so với giọng thật (mục tiêu ~100%)
2) Mức âm thanh (10 câu MỚI): CER Whisper + độ rộng cao độ đo trên audio ra (pyin), nhiều cấu hình
3) File nghe: out_v1/pros/<cấu hình>_3cau.wav, _thanhtoan.wav
"""
import glob, os, re, sys
import numpy as np, soundfile as sf, torch, librosa, jiwer
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from synth_v1 import ReaderV1                       # noqa: E402
from prosody_flow import g1_feats                   # noqa: E402
from eval_asr import NOVEL                          # noqa: E402
from faster_whisper import WhisperModel             # noqa: E402
sys.stdout.reconfigure(encoding="utf-8")
DATA = sys.argv[1]; CK = sys.argv[2] if len(sys.argv) > 2 else "ckpt_v1_f0/step20000.pt"
PROS = sys.argv[3:] or ["prosody", "prosody_st"]
OUT = os.path.join(HERE, "out_v1", "pros"); os.makedirs(OUT, exist_ok=True)
r = ReaderV1(os.path.join(DATA, CK))
from prosody_flow import Prosody                     # noqa: E402
from stress_vi import phone_stress                   # noqa: E402
from vietspeak.frontend.phonemizer import phoneme_set as ps   # noqa: E402
from vietspeak.frontend.normalizer.normalizer import Normalizer   # noqa: E402
PR = {p: Prosody(os.path.join(DATA, p)) for p in PROS}; vnorm = Normalizer()
C = 1200 / np.log(2)

# ---- 1) mức ngữ điệu ----
fs = sorted(glob.glob(os.path.join(DATA, "v1", "*.npz")))[3::53][:60]
S = {"thật": [[], []], "G1/G2": [[], []], **{p: [[], []] for p in PROS}}
for f in fs:
    z = np.load(f); uid = os.path.basename(f)[:-4]; y = np.load(os.path.join(DATA, "vs_feats", uid + ".npz"))
    t = lambda k: torch.from_numpy(np.asarray(z[k], np.int64))[None].cuda()
    v = y["vuv"] > 0.5; real = np.asarray(z["dur75"], float)
    with torch.no_grad():
        _, dl, f0, _ = r.vs.backbone(t("ph"), t("tone"), t("pos"), t("bnd"), t("cls"), t("dur75"), t("dur100"))
        st = phone_stress([ps.PHONEMES[q] for q in z["ph"]], list(z["bnd"]), [w.text for w in vnorm.normalize(str(z["text"]))])
        for pn, P in PR.items():
            feat = g1_feats(r.vs, t("ph"), t("tone"), t("pos"), t("bnd"), t("cls"), st if P.use_stress else None)
            torch.manual_seed(0); dflow, _ = P(feat)                                  # độ dài tự sinh
            torch.manual_seed(0); _, lflow = P(feat, durs_in=t("dur75")[0])          # cao độ trên nhịp thật -> so được với thật
            S[pn][0].append(lflow[v].std() * C); S[pn][1].append(np.log(dflow.cpu().numpy() + 1).std())
    S["thật"][0].append(y["logf0"][v].std() * C); S["G1/G2"][0].append(f0[0, 0].cpu().numpy()[v].std() * C)
    S["thật"][1].append(np.log(real + 1).std()); S["G1/G2"][1].append(dl[0, 0].cpu().numpy().std())
print("1) NGỮ ĐIỆU (60 câu):  độ rộng cao độ (cent) | biến thiên độ dài (std log)")
for k, (a, b) in S.items():
    print(f"   {k:11s} {np.mean(a):6.0f} ({np.mean(a)/np.mean(S['thật'][0])*100:3.0f}%) | {np.mean(b):.3f} ({np.mean(b)/np.mean(S['thật'][1])*100:3.0f}%)")

# ---- 2) mức âm thanh ----
SO = {str(i): w for i, w in enumerate("không một hai ba bốn năm sáu bảy tám chín".split())}
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", re.sub(r"\d", lambda m: " " + SO[m.group()] + " ", s.lower()))).strip()
wm = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=8)
def prange(y):
    f, vv, _ = librosa.pyin(y, fmin=70, fmax=600, sr=48000, frame_length=2048, hop_length=480); f = f[vv]
    return np.std(1200 * np.log2(f)) if len(f) > 5 else np.nan
real_r = np.mean([prange(librosa.load(os.path.join(DATA, "raw", os.path.basename(f)[:-4] + ".wav"), sr=48000)[0]) for f in fs[:15]])
CFGS = [("1_G1G2_cu", None, dict(pros=False)),
        ("2_flow_khongnhan_cfg1.5", "prosody", dict(pros=True, p_temp=0.8, p_cfg=1.5)),
        ("3_flow_khongnhan_cfg2.5", "prosody", dict(pros=True, p_temp=0.8, p_cfg=2.5)),
        ("4_flow_conhan_cfg1.5", "prosody_st", dict(pros=True, p_temp=0.8, p_cfg=1.5)),
        ("5_flow_conhan_cfg2.5", "prosody_st", dict(pros=True, p_temp=0.8, p_cfg=2.5)),
        ("6_LAI_doDaiG1_caoDoFlow_khongnhan", "prosody", dict(pros=True, pros_dur=False, p_temp=0.8, p_cfg=1.5)),
        ("7_LAI_doDaiG1_caoDoFlow_conhan", "prosody_st", dict(pros=True, pros_dur=False, p_temp=0.8, p_cfg=1.5))]
BA = ["Anh gọi vào số không hai ba hai , bốn năm không , sáu bảy không nhé.",
      "Bước tới Đèo Ngang, bóng xế tà, cỏ cây chen đá, lá chen hoa.",
      "Bầu ơi thương lấy bí cùng, tuy rằng khác giống nhưng chung một giàn."]
print(f"\n2) ÂM THANH (10 câu mới). Độ rộng cao độ audio thật (15 câu): {real_r:.0f} cent")
for name, pn, kw in CFGS:
    if pn: r.pros = PR[pn]
    cers, rg = [], []
    for c in NOVEL:
        torch.manual_seed(0); y = r.say(c, cfg=2.0, **kw)
        h = " ".join(s.text for s in wm.transcribe(librosa.resample(y, orig_sr=48000, target_sr=16000), language="vi", beam_size=5)[0])
        cers.append(jiwer.cer(norm(c), norm(h) or "-")); rg.append(prange(y))
    parts = []
    for c in BA:
        torch.manual_seed(0); parts += [r.say(c, cfg=2.0, **kw), np.zeros(19200, np.float32)]
    sf.write(os.path.join(OUT, f"{name}_3cau.wav"), np.concatenate(parts), 48000)
    torch.manual_seed(0); sf.write(os.path.join(OUT, f"{name}_thanhtoan.wav"), r.say("Em đã thanh toán hóa đơn giúp bạn từ sáng sớm.", cfg=2.0, **kw), 48000)
    print(f"   {name:36s} CER {np.mean(cers)*100:5.1f}% | độ rộng cao độ {np.nanmean(rg):4.0f} cent ({np.nanmean(rg)/real_r*100:3.0f}%)", flush=True)
print(f"File nghe: {OUT}")
