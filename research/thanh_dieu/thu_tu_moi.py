"""Lấy câu có TỪ trong một văn bản mới, HD đọc, Whisper nghe: từ có được nhận đúng không + đường cao độ âm tiết đó.
  .venv-tts/Scripts/python research/thanh_dieu/thu_tu_moi.py nữa D:/truyen.txt 20 [thư mục lưu wav]
"""
import os, re, sys, unicodedata, pathlib
import numpy as np, torch, soundfile as sf
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from so_am_tiet_lib import dac_trung, ref                                 # noqa: E402
sys.path.insert(0, "D:/phanmem/claude/doctiengviet/research/vietspeak_hd")
import synth_hd                                                          # noqa: E402
from synth_hd import VietSpeakHD                                         # noqa: E402
TU, F, N = unicodedata.normalize("NFC", sys.argv[1]), sys.argv[2], int(sys.argv[3]); O = sys.argv[4] if len(sys.argv) > 4 else None
vb = unicodedata.normalize("NFC", open(F, encoding="utf-8").read())
cau = [c.strip() for c in re.split(r"(?<=[.!?…])\s+|\n+", vb) if c.strip() and re.search(rf"\b{TU}\b", c.lower()) and len(c) < 160][:N]
_CU12 = "D:/models/vixtts/venv/Lib/site-packages/torch/lib"; os.add_dll_directory(_CU12); os.environ["PATH"] = _CU12 + os.pathsep + os.environ["PATH"]
from faster_whisper import WhisperModel                                  # noqa: E402
W = WhisperModel("medium", device="cuda", compute_type="int8_float16")
G = "data/ngochuyen"
tts = VietSpeakHD(G, f"{G}/ckpt_hd/vocos_hd_best.pt", head="mel_head_f0_gan.pt", threads=8); tts.dung_ngu_dieu_flow(f"{G}/prosody_st")
bat = {}; _d = synth_hd.fx.dur75_to_dur100; synth_hd.fx.dur75_to_dur100 = lambda d: bat.setdefault("d100", _d(d))
_f = tts.vs.front; tts.vs.front = lambda s: bat.setdefault("q", _f(s))
dung, V = 0, []
if O: os.makedirs(O, exist_ok=True)
for i, c in enumerate(cau):
    bat.clear(); torch.manual_seed(i); yh = tts.voc.decode(tts.mel(c))[0].numpy()
    q, d100 = bat["q"], np.asarray(bat["d100"]); si = [int(v) for v in q.syl_idx]
    syl = [unicodedata.normalize("NFC", s.lower()) for s in q.syllables]; k = syl.index(TU); idx = [j for j, v in enumerate(si) if v == k]
    st = d100.cumsum() - d100; a, b = st[idx[0]] / 100, (st[idx[-1]] + d100[idx[-1]]) / 100
    v = dac_trung(yh, 24000, a, b, ref(yh, 24000)); V.append(v)
    import librosa
    h = " ".join(s.text for s in W.transcribe(librosa.resample(yh, orig_sr=24000, target_sr=16000), language="vi", beam_size=5)[0]).lower()
    ok = TU in unicodedata.normalize("NFC", h); dung += ok
    if O: sf.write(f"{O}/{i:02d}_{'dung' if ok else 'SAI'}.wav", yh, 24000)
    print(f"{'✔' if ok else '✘'} [{' '.join(f'{x:+5.1f}' for x in v[1])}] {v[0]:.2f}s gãy {v[2]:+5.1f} | {c[:70]} || nghe: {h.strip()[:80]}", flush=True)
print(f"Whisper nhận đúng '{TU}': {dung}/{len(cau)} | TB cao độ [{' '.join(f'{x:+5.1f}' for x in np.nanmean([x[1] for x in V], 0))}] "
      f"dài {np.mean([x[0] for x in V]):.3f}s gãy {np.nanmean([x[2] for x in V]):+.1f} dB")
