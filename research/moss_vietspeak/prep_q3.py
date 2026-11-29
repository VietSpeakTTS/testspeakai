"""Như prep_v1 nhưng codec = Qwen3-TTS-Tokenizer-12Hz (24 kHz, 12,5 khung/s, 16 tầng: 1 nội dung + 15 âm sắc).
Lưu vector LIÊN TỤC 512 chiều = quantizer.decode(codes) (đầu vào pre_conv của decoder) -> model sinh vector này.
  .venv-tts\Scripts\python research\moss_vietspeak\prep_q3.py data\nho_ngot_ngao
Ra data/<giọng>/q3/<id>.npz : như v1 + lat[T12,512] (float16) + codes[T12,16]
"""
import os, sys, glob, pathlib, time
import numpy as np, soundfile as sf, torch
VS = pathlib.Path(r"D:\phanmem\claude\LearningAI")
sys.path.insert(0, str(VS / "tools")); sys.path.insert(0, str(VS / "training" / "lpcnet"))
sys.path.insert(0, r"D:\models\qwen3-tts-vi\vendor")
import audio_core as ac                                                   # noqa: E402
import features as fx                                                     # noqa: E402
from qwen_tts.inference.qwen3_tts_tokenizer import Qwen3TTSTokenizer      # noqa: E402
sys.stdout.reconfigure(encoding="utf-8")
Q3_DIR = r"D:\models\qwen3-tts-vi\checkpoint-epoch-4\speech_tokenizer"
ROOT = pathlib.Path(sys.argv[1]); OUT = ROOT / "q3"; OUT.mkdir(exist_ok=True)
q = Qwen3TTSTokenizer.from_pretrained(Q3_DIR, device_map="cuda:0"); dq = q.model.decoder.quantizer
n_ok = 0; drift = []; t0 = time.time()
for f in sorted(glob.glob(str(ROOT / "vs_feats" / "*.npz"))):
    uid = pathlib.Path(f).stem; z = np.load(f)
    if "dur_align_mfa" not in z.files: continue
    x, sr = sf.read(str(ROOT / "raw" / f"{uid}.wav"), dtype="float32", always_2d=True); x = x[:, 0]
    x24 = ac.resample_fft(x, sr, ac.SR); a, b = ac.speech_span(x24); pad = int(0.10 * ac.SR)
    s0, e0 = max(0, a - pad), min(len(x24), b + pad); seg = x24[s0:e0]
    gain = float(np.dot(ac.apply_gain(seg, -23.0), seg) / max(np.dot(seg, seg), 1e-12))
    codes = q.encode(seg * gain, sr=24000).audio_codes[0]                 # (T12, 16)
    with torch.no_grad():
        lat = dq.decode(codes.T[None].long())[0].T                       # (T12, 512)
    dur75 = np.asarray(z["dur_align_mfa"], np.int64); dur100 = fx.dur75_to_dur100(dur75)
    drift.append(int(dur100.sum()) - lat.shape[0] * 8)
    np.savez(OUT / f"{uid}.npz", ph=z["ph_mfa"], tone=z["tone_mfa"], pos=z["pos_mfa"], bnd=z["bnd_mfa"], cls=z["cls_mfa"],
             dur75=dur75, dur100=dur100, lat=lat.float().cpu().numpy().astype(np.float16),
             codes=codes.cpu().numpy().astype(np.int16), text=z["text"])
    n_ok += 1
    if n_ok % 500 == 0: print(f"{n_ok} câu {time.time()-t0:.0f}s", flush=True)
d = np.array(drift); print(f"XONG {n_ok} câu | lệch dur100−8·T12: trung vị {np.median(d):.0f}, min {d.min()}, max {d.max()} ({time.time()-t0:.0f}s)")
