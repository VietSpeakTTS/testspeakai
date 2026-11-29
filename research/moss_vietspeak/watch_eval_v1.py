"""Tự chấm mỗi checkpoint v1 mới: đọc 3 câu MỚI -> Whisper CER -> bảng xếp hạng (⭐ = tốt nhất).

  .venv-tts\\Scripts\\python research\\moss_vietspeak\\watch_eval_v1.py data\\nho_ngot_ngao --until 30000
Ra: research/moss_vietspeak/out_v1/steps/stepNNNNN.wav + bang_ket_qua.md
Mỗi checkpoint in một dòng "KẾT QUẢ ..." (để theo dõi).
"""
import argparse, glob, os, re, sys, time
import numpy as np, soundfile as sf, torch, librosa, jiwer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from synth_v1 import ReaderV1          # noqa: E402
from common import hf_ratio            # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402

CAU = ["Sơn Tinh không hề nao núng, dùng phép lạ bốc từng quả đồi.",
       "Thư viện thành phố mở cửa từ tám giờ sáng đến chín giờ tối.",
       "Bác sĩ khuyên anh nên uống nhiều nước và nghỉ ngơi đầy đủ."]
SO = {"8": "tám", "9": "chín"}            # Whisper hay viết số; đổi lại chữ trước khi chấm


def norm(s):
    s = re.sub(r"\d+", lambda m: SO.get(m.group(), m.group()), s.lower())
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s)).strip()


ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("--until", type=int, default=30000)
ap.add_argument("--tag", default="", help="hậu tố thư mục/bảng, vd dur_moi")
ap.add_argument("--ck", default="ckpt_v1"); ap.add_argument("--cfg", type=float, default=1.0)
a = ap.parse_args()
CK = os.path.join(a.data, a.ck); LOG = os.path.join(a.data, "train_v1.log")
SUF = f"_{a.tag}" if a.tag else ""
OUT = os.path.join(HERE, "out_v1", "steps" + SUF); os.makedirs(OUT, exist_ok=True)
TABLE = os.path.join(HERE, "out_v1", f"bang_ket_qua{SUF}.md")
sys.stdout.reconfigure(encoding="utf-8")

wm = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=6)
reader, rows, done = None, [], set()


def val_of(step):
    try:
        lines = open(LOG, encoding="utf-8").read().splitlines()
        for i, l in enumerate(lines):
            if l.startswith(f"bước {step} "):
                for l2 in lines[i + 1: i + 3]:
                    if "[val]" in l2:
                        return float(l2.split("=")[1])
    except Exception:
        pass
    return float("nan")


def write_table():
    best = min(rows, key=lambda r: r["cer"])
    L = [f"# Bảng kết quả v1 — giọng nho ngot ngao {('(' + a.tag + ')') if a.tag else '(độ dài G1 cũ)'}", "",
         "3 câu KHÔNG có trong dữ liệu train. CER = tỉ lệ sai ký tự Whisper small (thấp = rõ). ⭐ = tốt nhất.", "",
         "| Bước | CER TB | Câu 1 | Câu 2 | Câu 3 | val flow | HF % | s/s | File |", "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: r["step"]):
        star = " ⭐" if r is best else ""
        L.append(f"| {r['step']}{star} | **{r['cer']*100:.1f}%** | {r['c'][0]*100:.0f}% | {r['c'][1]*100:.0f}% | "
                 f"{r['c'][2]*100:.0f}% | {r['val']:.4f} | {r['hf']:.2f} | {r['rtf']:.3f} | `steps{SUF}/{r['file']}` |")
    L += ["", "## Whisper nghe được", ""]
    for r in sorted(rows, key=lambda r: r["step"]):
        L.append(f"- **{r['step']}**: {r['hyp']}")
    open(TABLE, "w", encoding="utf-8").write("\n".join(L) + "\n")


while True:
    cks = sorted(((int(re.findall(r"step(\d+)", f)[0]), f) for f in glob.glob(os.path.join(CK, "step*.pt"))))
    todo = [(s, f) for s, f in cks if s not in done]
    for step, f in todo:
        sz = -1
        while sz != os.path.getsize(f):                    # chờ file ghi xong
            sz = os.path.getsize(f); time.sleep(3)
        if reader is None:
            reader = ReaderV1(f)
        else:
            ck = torch.load(f, map_location="cuda", weights_only=False)
            reader.head.load_state_dict(ck["head"], strict=False); reader.mean, reader.std = ck["mean"].cuda(), ck["std"].cuda()
        torch.manual_seed(0)                               # cùng nhiễu cho mọi bước -> so sánh công bằng
        t0 = time.time(); parts, cers, hyps = [], [], []
        for c in CAU:
            y = reader.say(c, cfg=a.cfg)
            parts += [y, np.zeros(int(48000 * 0.3), np.float32)]
        el = time.time() - t0
        for c, y in zip(CAU, parts[::2]):
            w = librosa.resample(y, orig_sr=48000, target_sr=16000)
            h = " ".join(s.text for s in wm.transcribe(w, language="vi", beam_size=5)[0]).strip()
            hyps.append(h); cers.append(jiwer.cer(norm(c), norm(h) or "-"))
        audio = np.concatenate(parts); fn = f"step{step:05d}.wav"; sf.write(os.path.join(OUT, fn), audio, 48000)
        r = {"step": step, "cer": float(np.mean(cers)), "c": cers, "val": val_of(step), "hf": hf_ratio(audio) * 100,
             "rtf": el / (len(audio) / 48000), "file": fn, "hyp": " / ".join(hyps)}
        rows.append(r); done.add(step); write_table()
        best = min(rows, key=lambda x: x["cer"])
        print(f"KẾT QUẢ bước {step}: CER {r['cer']*100:.1f}% (câu {', '.join(f'{x*100:.0f}%' for x in cers)}) | "
              f"tốt nhất: bước {best['step']} {best['cer']*100:.1f}%", flush=True)
    if a.until in done:
        print("XONG chấm tất cả checkpoint", flush=True); break
    time.sleep(20)
