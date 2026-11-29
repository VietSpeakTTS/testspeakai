"""Giai đoạn 1 — chuẩn bị dữ liệu: wav+txt -> (mã MOSS 16×T, âm vị/thanh điệu/âm tiết).

Chạy:  .venv-tts\\Scripts\\python research\\moss_vietspeak\\prep.py data\\nho_ngot_ngao
Ra:    <thư mục>/prep/codes/<id>.npy   (int16, [16, T] @12.5 khung/s)
       <thư mục>/prep/manifest.jsonl   (1 dòng/câu: id, text, phones, tones, pos, bnd, syl_idx, T)
       <thư mục>/prep/rejected.jsonl   (câu bị loại + lý do)
Chỉ lưu MÃ (rất nhỏ); vector liên tục được tra lại từ codebook lúc train.
"""
import sys, os, json, glob, time
import numpy as np, torch, soundfile as sf, librosa

sys.path.insert(0, r"D:\phanmem\claude\LearningAI\shared")
from vietspeak.frontend.phonemizer.g2p import text_to_phonemes          # noqa: E402
from vietspeak.frontend.normalizer.normalizer import Normalizer          # noqa: E402
from transformers import AutoModel                                       # noqa: E402

ROOT = sys.argv[1]
RAW, OUT = os.path.join(ROOT, "raw"), os.path.join(ROOT, "prep")
os.makedirs(os.path.join(OUT, "codes"), exist_ok=True)
SR, HOP = 48000, 3840
MIN_SEC, MAX_SEC = 0.8, 15.0

dev = "cuda" if torch.cuda.is_available() else "cpu"
moss = AutoModel.from_pretrained(r"D:\models\moss-audio-tokenizer-nano", trust_remote_code=True).eval().to(dev)
norm = Normalizer()


def load(path):
    w, sr = sf.read(path, dtype="float32", always_2d=True)
    w = w.mean(1)
    if sr != SR:
        w = librosa.resample(w, orig_sr=sr, target_sr=SR)
    w, _ = librosa.effects.trim(w, top_db=40)
    w = np.pad(w, (int(0.1 * SR), int(0.1 * SR)))             # 100 ms lặng hai đầu cho đều
    rms = np.sqrt(np.mean(w ** 2)) + 1e-9
    w = w * (10 ** (-20 / 20) / rms)                           # cùng mức -20 dBFS như clone_voice
    pk = np.abs(w).max()
    return w * (0.95 / pk) if pk > 0.95 else w


def g2p(text):
    toks = norm.normalize(text)
    spoken = " ".join(t.text for t in toks)
    p = text_to_phonemes(spoken)
    return spoken, p


ids = sorted((os.path.basename(f)[:-4] for f in glob.glob(os.path.join(RAW, "*.wav"))),
             key=lambda s: int(s) if s.isdigit() else 10 ** 9)
man = open(os.path.join(OUT, "manifest.jsonl"), "w", encoding="utf-8")
rej = open(os.path.join(OUT, "rejected.jsonl"), "w", encoding="utf-8")
t0, n_ok, sec_ok = time.time(), 0, 0.0
for i, uid in enumerate(ids):
    def reject(why):
        rej.write(json.dumps({"id": uid, "why": why}, ensure_ascii=False) + "\n")
    txt_path = os.path.join(RAW, uid + ".txt")
    if not os.path.exists(txt_path):
        reject("không có txt"); continue
    text = open(txt_path, encoding="utf-8", errors="replace").read().strip()
    if not text:
        reject("txt rỗng"); continue
    try:
        w = load(os.path.join(RAW, uid + ".wav"))
    except Exception as e:
        reject(f"đọc wav lỗi: {e}"); continue
    dur = len(w) / SR
    if not (MIN_SEC <= dur <= MAX_SEC):
        reject(f"độ dài {dur:.1f}s"); continue
    try:
        spoken, p = g2p(text)
    except Exception as e:
        reject(f"g2p lỗi: {e}"); continue
    if p.oov:
        reject(f"oov: {p.oov}"); continue
    n_syl = len(set(p.syl_idx))
    T = int(np.ceil(len(w) / HOP))
    if n_syl > T * 1.5:                                         # > ~19 âm tiết/giây: txt không khớp audio
        reject(f"quá nhiều âm tiết ({n_syl}) cho {T} khung"); continue
    x = torch.from_numpy(w).to(dev)[None, None].repeat(1, 2, 1)
    with torch.no_grad():
        enc = moss._encode_frame(x)
    codes = enc.audio_codes[:, 0, : int(enc.audio_codes_lengths[0])].cpu().numpy().astype(np.int16)
    np.save(os.path.join(OUT, "codes", uid + ".npy"), codes)
    man.write(json.dumps({"id": uid, "text": text, "spoken": spoken, "sec": round(dur, 3),
                          "T": int(codes.shape[1]), "phones": p.phones, "ph_ids": p.ph_ids,
                          "tones": p.tones, "pos": p.pos, "bnd": p.bnd, "syl_idx": p.syl_idx,
                          "n_syl": n_syl}, ensure_ascii=False) + "\n")
    n_ok += 1; sec_ok += dur
    if (i + 1) % 200 == 0:
        print(f"{i+1}/{len(ids)}  giữ {n_ok}  ({sec_ok/3600:.2f} giờ)  {time.time()-t0:.0f}s", flush=True)
man.close(); rej.close()
print(f"XONG: giữ {n_ok}/{len(ids)} câu, {sec_ok/3600:.2f} giờ audio, {time.time()-t0:.0f}s ({dev})")
