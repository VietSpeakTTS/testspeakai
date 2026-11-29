"""Dữ liệu cho đầu sinh mã LiquidCodec (model_liq). 2 bước, 2 venv:
  1) .venv-tts\Scripts\python research\moss_vietspeak\prep_liq.py data\nho_ngot_ngao cat   -> liq/<id>.npz (âm vị, độ dài) + liq/wav24/<id>.wav (đoạn cắt như prep_q3)
  (thêm "K N" ở cuối để chạy phần K/N song song)
  2) .venv-codec\Scripts\python research\moss_vietspeak\prep_liq.py data\nho_ngot_ngao ma   -> thêm codes[T12,12] vào npz
"""
import os, sys, glob, pathlib, time
import numpy as np, soundfile as sf
sys.stdout.reconfigure(encoding="utf-8")
ROOT = pathlib.Path(sys.argv[1]); OUT = ROOT / "liq"; W = OUT / "wav24"; W.mkdir(parents=True, exist_ok=True)
K, NS = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1)   # chạy song song: phần K trên NS phần
t0 = time.time()
if sys.argv[2] == "cat":
    VS = pathlib.Path(r"D:\phanmem\claude\LearningAI")
    sys.path.insert(0, str(VS / "tools")); sys.path.insert(0, str(VS / "training" / "lpcnet"))
    import audio_core as ac, features as fx                                   # noqa: E401,E402
    n = 0
    for f in sorted(glob.glob(str(ROOT / "vs_feats" / "*.npz")))[K::NS]:
        uid = pathlib.Path(f).stem; z = np.load(f)
        if "dur_align_mfa" not in z.files: continue
        x, sr = sf.read(str(ROOT / "raw" / f"{uid}.wav"), dtype="float32", always_2d=True); x = x[:, 0]
        x24 = ac.resample_fft(x, sr, ac.SR); a, b = ac.speech_span(x24); pad = int(0.10 * ac.SR)
        seg = x24[max(0, a - pad): min(len(x24), b + pad)]
        gain = float(np.dot(ac.apply_gain(seg, -23.0), seg) / max(np.dot(seg, seg), 1e-12))
        sf.write(str(W / f"{uid}.wav"), (seg * gain).astype(np.float32), 24000, subtype="FLOAT")
        dur75 = np.asarray(z["dur_align_mfa"], np.int64)
        np.savez(OUT / f"{uid}.npz", ph=z["ph_mfa"], tone=z["tone_mfa"], pos=z["pos_mfa"], bnd=z["bnd_mfa"], cls=z["cls_mfa"],
                 dur75=dur75, dur100=fx.dur75_to_dur100(dur75), text=z["text"]); n += 1
    print(f"cắt {n} câu ({time.time()-t0:.0f}s)")
else:
    import torch
    from transformers import AutoModel
    m = AutoModel.from_pretrained("D:/models/liquid-codec", trust_remote_code=True, dtype=torch.float32).eval().cuda() if torch.cuda.is_available() else \
        AutoModel.from_pretrained("D:/models/liquid-codec", trust_remote_code=True, dtype=torch.float32).eval()
    dev = next(m.parameters()).device; drift = []; n = 0
    torch.set_num_threads(max(1, 16 // NS))
    for f in sorted(glob.glob(str(OUT / "*.npz")))[K::NS]:
        z = dict(np.load(f)); y, _ = sf.read(str(W / (pathlib.Path(f).stem + ".wav")), dtype="float32")
        with torch.no_grad():
            c = m.encode(torch.from_numpy(y)[None].to(dev)).audio_codes[0].T.cpu().numpy().astype(np.int16)   # [T12,12]
        z["codes"] = c; np.savez(f, **z); drift.append(int(z["dur100"].sum()) - len(c) * 8); n += 1
        if n % 500 == 0: print(n, f"{time.time()-t0:.0f}s", flush=True)
    d = np.array(drift); print(f"mã {n} câu | lệch dur100-8T: trung vị {np.median(d):.0f} min {d.min()} max {d.max()} ({time.time()-t0:.0f}s)")
