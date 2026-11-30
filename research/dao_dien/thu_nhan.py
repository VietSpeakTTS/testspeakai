"""Thử cách viết nào làm ZeroTTS (SaymeAI) NHẤN một chữ. Bước 1 (.venv-zerotts): sinh; bước 2 (.venv-tts): đo.
  python thu_nhan.py sinh    |   python thu_nhan.py do
Đo chữ đích bằng mốc thời gian từng chữ của Whisper: độ dài (ms), độ to (dB), cao độ (Hz) — so với cách viết thường.
"""
import sys, os, json, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
O = "D:/phanmem/claude/doctiengviet/research/dao_dien/nhan"; os.makedirs(O, exist_ok=True)
CAU = [("Hôm nay trời {} đẹp, chúng ta đi dạo nhé.", "rất"), ("Em {} thích món quà này của anh.", "thật")]
KIEU = {"thuong": "{}", "hoa": "{U}", "cham_than": "{}!", "lap": "{} {}", "phay": ", {},", "ba_cham": "{}...", "ngoac_kep": '"{}"'}
GIONG = ["ngochuyen", "adamdai"]; N = 4


def viet(mau, tu, k):
    k_ = KIEU[k]
    return mau.format(k_.replace("{U}", tu.upper()).format(tu, tu) if "{U}" in k_ else k_.format(tu, tu))


if sys.argv[1] == "sinh":
    sys.path.insert(0, "D:/phanmem/claude/saymeai"); from saymeai import SaymeAI
    tts = SaymeAI()
    for ci, (mau, tu) in enumerate(CAU):
        for k in KIEU:
            for g in GIONG:
                for s in range(N):
                    y = tts.say(viet(mau, tu, k), voice=g, seed=100 * s + ci, chuan_hoa_van_ban=False)
                    tts.save(y, f"{O}/c{ci}_{k}_{g}_{s}.wav")
        print("xong câu", ci, flush=True)
else:
    import librosa
    from faster_whisper import WhisperModel
    wm = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=8)
    kq = {}
    for ci, (mau, tu) in enumerate(CAU):
        for k in KIEU:
            for g in GIONG:
                for s in range(N):
                    y, sr = librosa.load(f"{O}/c{ci}_{k}_{g}_{s}.wav", sr=16000)
                    seg = wm.transcribe(y, language="vi", word_timestamps=True)[0]
                    ws = [w for x in seg for w in x.words]
                    hit = [w for w in ws if tu in w.word.lower()]
                    if not hit: continue
                    w = hit[0]; a, b = int(w.start * sr), int(w.end * sr); z = y[a:b]
                    if len(z) < 400: continue
                    db = 20 * np.log10(np.sqrt(np.mean(z ** 2)) + 1e-9) - 20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-9)
                    f0, vv, _ = librosa.pyin(z, fmin=70, fmax=500, sr=sr, frame_length=1024, hop_length=160)
                    f0m = float(np.nanmedian(f0[vv])) if vv is not None and vv.any() else np.nan
                    f0c = float(np.nanmedian(librosa.pyin(y, fmin=70, fmax=500, sr=sr, frame_length=1024, hop_length=160)[0]))
                    kq.setdefault(k, []).append(((b - a) / sr * 1000, db, 1200 * np.log2(f0m / f0c) if f0m == f0m else np.nan))
    base = np.nanmean(np.array(kq["thuong"]), 0)
    print(f"{'kiểu':12s} {'n':>3s} {'dài (ms)':>9s} {'to hơn câu (dB)':>16s} {'cao hơn câu (cent)':>19s}   so với thường")
    for k, v in kq.items():
        m = np.nanmean(np.array(v), 0)
        print(f"{k:12s} {len(v):3d} {m[0]:9.0f} {m[1]:16.1f} {m[2]:19.0f}   dài {m[0]-base[0]:+.0f} ms, to {m[1]-base[1]:+.1f} dB, cao {m[2]-base[2]:+.0f} cent")
