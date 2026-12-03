"""P0 — KHỨ HỒI codec trên giọng SaymeAI-Flash: gốc -> mã hoá -> giải mã. Codec có giữ chữ / giọng / THANH không?

  .venv-codec/Scripts/python research/thanh_dieu/khu_hoi_codec.py liq   <ra>      (LiquidCodec 24 kHz, 12,5 khung/s)
  .venv-tts/Scripts/python   research/thanh_dieu/khu_hoi_codec.py vocos <ra>      (mel 100 -> Vocos gốc / Vocos Flash)
  .venv-tts/Scripts/python   research/thanh_dieu/khu_hoi_codec.py cham  <ra>      (CER, giống, hình thanh, hữu/vô thanh)
Bộ thử: 8 giọng GIỮ LẠI (chưa train) + 4 giọng nam đã train, 10 câu/giọng.
"""
import glob, json, os, re, sys, unicodedata
from pathlib import Path
import numpy as np, soundfile as sf, librosa, torch
sys.stdout.reconfigure(encoding="utf-8")
H = Path(__file__).resolve().parent; DATA = Path("D:/phanmem/claude/doctiengviet/data/flash")
cmd, O = sys.argv[1], Path(sys.argv[2]); O.mkdir(parents=True, exist_ok=True)
CJ = json.load(open(DATA / "chon_giong.json", encoding="utf-8"))
GIONG = CJ["giu_lai"] + ["vn_adam_vui", "vn_nhat_phong", "vn_bao_khanh", "vn_trung_dung"]


def bo_thu():
    out = []
    for g in GIONG:
        tgs = sorted((DATA / "mfa_tg" / g).glob("*.TextGrid"))[:10]
        out += [(g, t.stem) for t in tgs]
    return out


def goc(g, s):
    return DATA / "tong_hop" / g / "raw" / f"{s}.wav"


if cmd == "liq":
    from transformers import AutoModel
    torch.set_num_threads(8)
    m = AutoModel.from_pretrained("D:/models/liquid-codec", trust_remote_code=True, dtype=torch.float32).eval()
    (O / "liq").mkdir(exist_ok=True)
    for g, s in bo_thu():
        y, _ = librosa.load(goc(g, s), sr=24000)
        with torch.no_grad():
            c = m.encode(torch.from_numpy(y)[None]).audio_codes
            r = m.decode(c).audio_values[0].reshape(-1).numpy()
        sf.write(O / "liq" / f"{g}__{s}.wav", r, 24000)
    print("liq xong")
elif cmd == "vocos":
    from vocos import Vocos
    sys.path.insert(0, "D:/phanmem/claude/SaymeAI-Flash")
    from saymeai_flash.mel import mel
    torch.set_num_threads(8)
    for ten, ck in [("vocos_goc", None), ("vocos_flash", "D:/phanmem/claude/SaymeAI-Flash/model/vocos.pt")]:
        v = Vocos.from_pretrained("charactr/vocos-mel-24khz"); v.head.istft.hop_length = 240
        if ck:
            st = torch.load(ck, map_location="cpu", weights_only=False); st = st.get("gen", st)
            v.backbone.load_state_dict({k[9:]: x for k, x in st.items() if k.startswith("backbone.")})
            v.head.load_state_dict({k[5:]: x for k, x in st.items() if k.startswith("head.")})
        v.eval(); (O / ten).mkdir(exist_ok=True)
        for g, s in bo_thu():
            y, _ = librosa.load(goc(g, s), sr=24000)
            with torch.no_grad():
                r = v.decode(mel(torch.from_numpy(y)[None]))[0].numpy()
            sf.write(O / ten / f"{g}__{s}.wav", r, 24000)
        print(ten, "xong")
else:
    sys.path[:0] = [str(H), "D:/phanmem/claude/SaymeAI-Flash", "D:/phanmem/claude/LearningAI/shared"]
    from thanh_lib import f0_cau, duong_5, thanh_cua, tg_tu
    from saymeai_flash.speaker import xvector
    from vietspeak.frontend.normalizer.normalizer import Normalizer
    _CU12 = "D:/models/vixtts/venv/Lib/site-packages/torch/lib"; os.add_dll_directory(_CU12); os.environ["PATH"] = _CU12 + os.pathsep + os.environ["PATH"]
    from faster_whisper import WhisperModel
    W = WhisperModel("medium", device="cuda", compute_type="int8_float16"); NM = Normalizer()
    ch = lambda s: re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", unicodedata.normalize("NFC", s.lower()))).strip()

    def ed(x, y):
        p = list(range(len(y) + 1))
        for i, u in enumerate(x, 1):
            q = [i]
            for j, v in enumerate(y, 1): q.append(min(p[j] + 1, q[j - 1] + 1, p[j - 1] + (u != v)))
            p = q
        return p[-1]
    bans = ["goc"] + [d.name for d in sorted(O.iterdir()) if d.is_dir()]
    KQ = {b: {"loi": 0, "tong": 0, "giong": [], "hinh": {}, "muc": [], "vuv": []} for b in bans}
    for g, s in bo_thu():
        ref = ch(NM.to_text(open(goc(g, s).with_suffix(".txt"), encoding="utf-8").read()))
        y0, _ = librosa.load(goc(g, s), sr=16000); v0 = xvector(y0); t0, st0, _ = f0_cau(y0, 16000)
        tu = [w for w in tg_tu(DATA / "mfa_tg" / g / f"{s}.TextGrid") if w[2]]
        for b in bans:
            y = y0 if b == "goc" else librosa.load(O / b / f"{g}__{s}.wav", sr=16000)[0]
            h = ch(" ".join(x.text for x in W.transcribe(y, language="vi", beam_size=5)[0]))
            K = KQ[b]; K["loi"] += ed(ref, h); K["tong"] += len(ref)
            if b == "goc": continue
            v = xvector(y); K["giong"].append(float(np.dot(v, v0) / np.linalg.norm(v) / np.linalg.norm(v0)))
            t, st, _ = f0_cau(y, 16000); n = min(len(st), len(st0))
            hv0, hv = ~np.isnan(st0[:n]), ~np.isnan(st[:n]); K["vuv"].append(float((hv0 != hv).mean()))
            for a_, b_, x in tu:
                d0, d1 = duong_5(t0, st0, a_, b_), duong_5(t, st, a_, b_)
                if np.isnan(d0).any() or np.isnan(d1).any(): continue
                d0, d1 = np.array(d0), np.array(d1)
                K["hinh"].setdefault(thanh_cua(x), []).append(float(np.sqrt(np.mean(((d1 - d1.mean()) - (d0 - d0.mean())) ** 2))))
                K["muc"].append(float(abs(d1.mean() - d0.mean())))
    for b in bans:
        K = KQ[b]; line = f"{b:12s} CER {100*K['loi']/K['tong']:5.1f}%"
        if b != "goc":
            line += (f" | giống gốc {np.mean(K['giong']):.3f} | lệch HÌNH thanh (bán cung) TB {np.mean([x for v in K['hinh'].values() for x in v]):.2f} "
                     f"[{' '.join(f'{k}:{np.mean(v):.2f}' for k, v in sorted(K['hinh'].items()))}] | lệch mức {np.mean(K['muc']):.2f} | sai hữu/vô thanh {100*np.mean(K['vuv']):.1f}%")
        print(line, flush=True)
