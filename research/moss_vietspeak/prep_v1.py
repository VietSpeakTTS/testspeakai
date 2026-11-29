"""v1 — sau MFA: gộp nhãn MFA (VietSpeak) + mã MOSS cắt KHỚP TỪNG MẪU với audio VietSpeak đã xử lý.

Chạy (.venv-tts, GPU):
  python research\\moss_vietspeak\\prep_v1.py data\\nho_ngot_ngao
Đọc: data/<giọng>/raw/*.wav  +  data/<giọng>/vs_feats/*.npz (đã có dur_align_mfa từ mfa_sang_dur.py)
Ra:  data/<giọng>/v1/<id>.npz : ph tone pos bnd cls dur75 dur100 codes[16,T12]
"""
import os, sys, glob, pathlib, time
import numpy as np, soundfile as sf, torch
from transformers import AutoModel

VS = pathlib.Path(r"D:\phanmem\claude\LearningAI")
sys.path.insert(0, str(VS / "tools")); sys.path.insert(0, str(VS / "training" / "lpcnet"))
import audio_core as ac                       # noqa: E402  cùng hàm cắt lặng / chuẩn âm lượng như prepare.py
import features as fx                         # noqa: E402  dur75_to_dur100

ROOT = pathlib.Path(sys.argv[1])
OUT = ROOT / "v1"; OUT.mkdir(exist_ok=True)
PAD_SEC, LUFS, HOP48 = 0.10, -23.0, 3840
moss = AutoModel.from_pretrained(r"D:\models\moss-audio-tokenizer-nano", trust_remote_code=True).eval().cuda()

n_ok = n_skip = 0; drift = []; t0 = time.time()
for f in sorted(glob.glob(str(ROOT / "vs_feats" / "*.npz"))):
    uid = pathlib.Path(f).stem
    z = np.load(f)
    if "dur_align_mfa" not in z.files:
        n_skip += 1; continue
    x, sr = sf.read(str(ROOT / "raw" / f"{uid}.wav"), dtype="float32", always_2d=True)
    x = x[:, 0]
    # --- tái hiện y hệt prepare.py ở 24 kHz để lấy điểm cắt và hệ số khuếch đại ---
    x24 = ac.resample_fft(x, sr, ac.SR)
    a, b = ac.speech_span(x24)
    pad = int(PAD_SEC * ac.SR)
    s0, e0 = max(0, a - pad), min(len(x24), b + pad)
    seg24 = x24[s0:e0]
    g24 = ac.apply_gain(seg24, LUFS)
    gain = float(np.dot(g24, seg24) / max(np.dot(seg24, seg24), 1e-12))
    # --- áp cùng đoạn cắt + cùng hệ số lên bản 48 kHz gốc (giữ dải cao cho MOSS) ---
    r = 48000 / ac.SR
    x48 = (ac.resample_fft(x, sr, 48000) if sr != 48000 else x)[int(s0 * r): int(e0 * r)] * gain
    with torch.no_grad():
        enc = moss._encode_frame(torch.from_numpy(x48).cuda()[None, None].repeat(1, 2, 1))
    codes = enc.audio_codes[:, 0, : int(enc.audio_codes_lengths[0])].cpu().numpy().astype(np.int16)
    dur75 = np.asarray(z["dur_align_mfa"], np.int64)
    dur100 = fx.dur75_to_dur100(dur75)
    drift.append(int(dur100.sum()) - codes.shape[1] * 8)
    np.savez(OUT / f"{uid}.npz", ph=z["ph_mfa"], tone=z["tone_mfa"], pos=z["pos_mfa"], bnd=z["bnd_mfa"],
             cls=z["cls_mfa"], dur75=dur75, dur100=dur100, codes=codes, text=z["text"])
    n_ok += 1
    if n_ok % 500 == 0:
        print(f"{n_ok} câu  {time.time()-t0:.0f}s", flush=True)
d = np.array(drift)
print(f"XONG: {n_ok} câu, bỏ {n_skip} | lệch (dur100 − 8·T12) khung 100fps: trung vị {np.median(d):.0f}, "
      f"min {d.min()}, max {d.max()}  ({time.time()-t0:.0f}s)")
