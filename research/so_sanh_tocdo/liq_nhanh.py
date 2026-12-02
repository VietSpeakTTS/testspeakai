"""Tăng tốc LiquidCodec KHÔNG train lại: thử số bước flow ngữ điệu (pf) x số vòng MaskGIT (it), đo thời gian sinh mã + CER.
  B1 (.venv-tts):   liq_nhanh.py sinh <van_ban> <thư_mục> "10x12,4x12,4x8,4x6" [luồng]
  B2 (.venv-codec): liq_nhanh.py giai <thư_mục> [luồng]          -> <cấu hình>.wav + thời gian giải mã
  B3 (.venv-tts):   liq_nhanh.py cham <van_ban> <thư_mục>          -> CER Whisper medium
"""
import glob, json, os, re, sys, time
import numpy as np, torch
sys.stdout.reconfigure(encoding="utf-8")
P = "D:/phanmem/claude/doctiengviet"
cmd = sys.argv[1]


def cau_cua(vb):
    return [c.strip() for c in re.split(r"(?<=[.!?…])\s+|\n+", open(vb, encoding="utf-8").read()) if c.strip()]


if cmd == "sinh":
    vb, O, cfs = sys.argv[2], sys.argv[3], sys.argv[4].split(","); th = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    torch.set_num_threads(th); os.makedirs(O, exist_ok=True); cau = cau_cua(vb)
    sys.path.insert(0, f"{P}/research/moss_vietspeak"); cwd = os.getcwd(); os.chdir(P)
    from synth_v1 import ReaderV1
    r = ReaderV1("data/ngochuyen/ckpt_liq/step4000.pt", dev="cpu"); r.load_prosody("data/ngochuyen/prosody_st"); goc = r.pros
    torch.set_num_threads(th)

    class Pf:                                                        # bọc bộ sinh ngữ điệu để đặt số bước
        def __init__(self, n): self.n = n; self.use_stress = goc.use_stress
        def __call__(self, *a, **k): k["steps"] = self.n; return goc(*a, **k)
    tg = {}
    for cf in cfs:
        pf, it = map(int, cf.split("x")); r.pros = Pf(pf)
        kw = dict(cfg=2.0, steps=it, d_temp=1.0, pros=True, pros_dur=False); r.say(cau[0], **kw)
        torch.manual_seed(0); t = time.perf_counter(); C = [r.say(c, **kw) for c in cau]; el = time.perf_counter() - t
        np.savez(f"{O}/{cf}.npz", *[c.astype(np.int16) for c in C]); tg[cf] = el
        print(f"sinh {cf} (flow {pf} bước, MaskGIT {it} vòng): {el:.1f}s", flush=True)
    json.dump(tg, open(f"{O}/tg_sinh.json", "w"))
elif cmd == "giai":
    O = sys.argv[2]; th = int(sys.argv[3]) if len(sys.argv) > 3 else 4; torch.set_num_threads(th)
    from transformers import AutoModel
    import soundfile as sf
    m = AutoModel.from_pretrained("D:/models/liquid-codec", trust_remote_code=True, dtype=torch.float32).eval()
    for f in sorted(glob.glob(f"{O}/*.npz")):
        z = np.load(f); ys = []
        with torch.no_grad():
            t = time.perf_counter()
            for k in z.files:
                ys += [m.decode(torch.from_numpy(z[k].astype(np.int64)).T[None]).audio_values[0].reshape(-1).numpy(), np.zeros(int(0.35 * 24000), np.float32)]
            el = time.perf_counter() - t
        y = np.concatenate(ys); sf.write(f[:-4] + ".wav", y, 24000)
        print(f"giải {os.path.basename(f)[:-4]}: {el:.1f}s cho {len(y)/24000:.1f}s âm", flush=True)
else:
    vb, O = sys.argv[2], sys.argv[3]
    import unicodedata, librosa
    sys.path[:0] = ["D:/phanmem/claude/LearningAI/shared"]
    from vietspeak.frontend.normalizer.normalizer import Normalizer
    _CU12 = "D:/models/vixtts/venv/Lib/site-packages/torch/lib"; os.add_dll_directory(_CU12); os.environ["PATH"] = _CU12 + os.pathsep + os.environ["PATH"]
    from faster_whisper import WhisperModel
    W = WhisperModel("medium", device="cuda", compute_type="int8_float16")
    ch = lambda s: re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", unicodedata.normalize("NFC", s.lower()))).strip()

    def ed(x, y):
        p = list(range(len(y) + 1))
        for i, u in enumerate(x, 1):
            q = [i]
            for j, v in enumerate(y, 1): q.append(min(p[j] + 1, q[j - 1] + 1, p[j - 1] + (u != v)))
            p = q
        return p[-1]
    ref = ch(Normalizer().to_text(open(vb, encoding="utf-8").read())); tg = json.load(open(f"{O}/tg_sinh.json"))
    for f in sorted(glob.glob(f"{O}/*.wav")):
        y = librosa.load(f, sr=16000)[0]; h = ch(" ".join(s.text for s in W.transcribe(y, language="vi", beam_size=5)[0]))
        cf = os.path.basename(f)[:-4]
        print(f"{cf:6s} sinh {tg.get(cf, 0):5.1f}s | CER {100*ed(ref, h)/len(ref):5.1f}% | âm {len(y)/16000:.1f}s", flush=True)
