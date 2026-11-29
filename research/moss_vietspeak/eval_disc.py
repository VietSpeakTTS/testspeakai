"""So đầu MÃ RỜI RẠC (ckpt_disc) với đầu FLOW (ckpt_v1_f0), cùng ngữ điệu LAI có nhấn (D-018).
CER 10 câu mới + phổ (trầm/ấm/gắt so với audio thật) + file nghe out_v1/disc_vs_flow/."""
import os, re, sys, glob
import numpy as np, soundfile as sf, torch, librosa, jiwer
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from synth_v1 import ReaderV1        # noqa: E402
from eval_asr import NOVEL           # noqa: E402
from faster_whisper import WhisperModel   # noqa: E402
sys.stdout.reconfigure(encoding="utf-8")
D = "data/nho_ngot_ngao"; OUT = os.path.join(HERE, "out_v1", "disc_vs_flow"); os.makedirs(OUT, exist_ok=True)
SO = {str(i): w for i, w in enumerate("không một hai ba bốn năm sáu bảy tám chín".split())}
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", re.sub(r"\d", lambda m: " " + SO[m.group()] + " ", s.lower()))).strip()
wm = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=8)
def ltas(y):
    P = np.abs(np.fft.rfft(y)) ** 2; f = np.fft.rfftfreq(len(y), 1 / 48000); tot = P[(f >= 60) & (f < 16000)].sum()
    return np.array([P[(f >= a) & (f < b)].sum() / tot for a, b in ((60, 200), (200, 500), (1000, 4000), (4000, 16000))])
ref = np.mean([ltas(librosa.effects.trim(librosa.load(f"{D}/raw/{i}.wav", sr=48000)[0], top_db=35)[0]) for i in range(1, 400, 25)], 0)
BA = ["Anh gọi vào số không hai ba hai , bốn năm không , sáu bảy không nhé.", "Bước tới Đèo Ngang, bóng xế tà, cỏ cây chen đá, lá chen hoa.",
      "Bầu ơi thương lấy bí cùng, tuy rằng khác giống nhưng chung một giàn.", "Em đã thanh toán hóa đơn giúp bạn từ sáng sớm."]
CF = [("1_flow_LAI", "ckpt_v1_f0/step20000.pt", dict(cfg=2.0)),
      ("2_disc_cfg2_t1.0", "ckpt_disc/step20000.pt", dict(cfg=2.0, d_temp=1.0, d_topk=50)),
      ("3_disc_cfg2_t0.8", "ckpt_disc/step20000.pt", dict(cfg=2.0, d_temp=0.8, d_topk=30)),
      ("4_disc_cfg3_t0.9", "ckpt_disc/step20000.pt", dict(cfg=3.0, d_temp=0.9, d_topk=50)),
      ("5_disc18k_cfg2_t0.9", "ckpt_disc/step18000.pt", dict(cfg=2.0, d_temp=0.9, d_topk=50))]
cur = None
for name, ck, kw in CF:
    if ck != cur:
        r = ReaderV1(os.path.join(D, ck)); r.load_prosody(os.path.join(D, "prosody_st")); cur = ck
    cers, L = [], []
    for c in NOVEL:
        torch.manual_seed(0); y = r.say(c, pros=True, pros_dur=False, **kw)
        h = " ".join(s.text for s in wm.transcribe(librosa.resample(y, orig_sr=48000, target_sr=16000), language="vi", beam_size=5)[0])
        cers.append(jiwer.cer(norm(c), norm(h) or "-")); L.append(ltas(y))
    d = 10 * np.log10(np.mean(L, 0) / ref)
    parts = []
    for c in BA:
        torch.manual_seed(0); parts += [r.say(c, pros=True, pros_dur=False, **kw), np.zeros(19200, np.float32)]
    y = np.concatenate(parts); sf.write(os.path.join(OUT, name + ".wav"), y * min(1, 0.89 / np.abs(y).max()), 48000)
    print(f"{name:22s} CER {np.mean(cers)*100:5.1f}% | trầm {d[0]:+.1f} ấm {d[1]:+.1f} gắt(1-4k) {d[2]:+.1f} sáng {d[3]:+.1f} dB", flush=True)
