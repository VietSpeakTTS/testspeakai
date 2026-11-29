"""Theo dõi v2 (cách A): mỗi checkpoint mới -> CLONE 3 giọng CHƯA HỌC, đo độ giống + Whisper, lưu file nghe.
  .venv-tts\\Scripts\\python research\\moss_vietspeak\\watch_v2.py --until 30000
Ra out_v2/stepNNNNN/<giọng>_clone.wav (+ _goc.wav một lần) và out_v2/bang_v2.md
Độ giống = cosine vector giọng ZeroTTS: clone vs GỐC của chính giọng đó; so thêm với giọng nho (để chắc không phải "đọc giọng nho").
"""
import argparse, glob, os, re, sys, time, shutil
import numpy as np, soundfile as sf, torch, librosa, jiwer
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from synth_v2 import ReaderV2                       # noqa: E402
from faster_whisper import WhisperModel             # noqa: E402
import onnxruntime as ort                           # noqa: E402
sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser(); ap.add_argument("--ck", default="data/v2/ckpt_v2"); ap.add_argument("--until", type=int, default=30000)
a = ap.parse_args()
P = os.path.abspath(os.path.join(HERE, "..", "..")); OUT = os.path.join(HERE, "out_v2"); os.makedirs(OUT, exist_ok=True)
TEST = ["adam_top_top", "duyen_ha_my", "tuong_vy"]
CHUNG = "Bước tới Đèo Ngang, bóng xế tà, cỏ cây chen đá, lá chen hoa."
wm = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=8)
sess = ort.InferenceSession(r"D:\models\zerotts\onnx\voice_encoder.onnx", providers=["CPUExecutionProvider"])
moss = None


@torch.no_grad()
def vemb(y):
    x = torch.from_numpy(y.astype(np.float32))[None].repeat(2, 1)[None].cuda()
    enc = moss.encode(x, return_dict=True)
    c = enc.audio_codes[:, 0, : int(enc.audio_codes_lengths[0])].T.cpu().numpy().astype(np.int64)
    T = min(len(c), 375); ref = np.zeros((1, 375, 16), np.int64); ref[0, :T] = c[:T]
    e = sess.run(None, {"ref_codes": ref, "ref_lengths": np.array([T], np.int64)})[0][0].mean(0)
    return e / np.linalg.norm(e)


def load(p):
    y, _ = librosa.load(p, sr=48000); return librosa.effects.trim(y, top_db=35)[0]


rows = []
while True:
    cks = sorted(glob.glob(os.path.join(P, a.ck, "step*.pt")), key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[0]))
    todo = [c for c in cks if not os.path.exists(os.path.join(OUT, f"step{int(re.findall(chr(92)+'d+', os.path.basename(c))[0]):05d}", "xong"))]
    if not todo:
        if cks and int(re.findall(r"\d+", os.path.basename(cks[-1]))[0]) >= a.until: break
        time.sleep(20); continue
    ck = todo[0]; n = int(re.findall(r"\d+", os.path.basename(ck))[0]); time.sleep(3)
    D = os.path.join(OUT, f"step{n:05d}"); os.makedirs(D, exist_ok=True)
    r = ReaderV2(ck); moss = r.moss
    e_nho = vemb(np.concatenate([load(f"{P}/data/nho_ngot_ngao/raw/{i}.wav") for i in (1, 2, 3)]))
    line = []
    for g in TEST:
        v = r.load_voice(f"{P}/data/v2/{g}")
        txt = open(f"{P}/data/v2/{g}/raw/3.txt", encoding="utf-8").read().strip()          # câu 3: không nằm trong 30 s mẫu? (mẫu dùng câu 1-20 -> chỉ để so tai)
        goc = load(f"{P}/data/v2/{g}/raw/3.wav")
        torch.manual_seed(0); y = r.say(txt, v); torch.manual_seed(0); y2 = r.say(CHUNG, v)
        sf.write(os.path.join(D, f"{g}_clone.wav"), np.concatenate([y, np.zeros(19200, np.float32), y2]), 48000)
        if not os.path.exists(os.path.join(OUT, f"{g}_goc.wav")): sf.write(os.path.join(OUT, f"{g}_goc.wav"), goc, 48000)
        e_goc, e_cl = vemb(goc), vemb(np.concatenate([y, y2]))
        h = " ".join(s.text for s in wm.transcribe(librosa.resample(y, orig_sr=48000, target_sr=16000), language="vi", beam_size=5)[0])
        cer = jiwer.cer(txt.lower(), h.lower().strip() or "-")
        line.append((g, float(e_cl @ e_goc), float(e_cl @ e_nho), cer, h.strip()))
        print(f"bước {n} {g:14s} giống gốc {line[-1][1]:.3f} | giống nho {line[-1][2]:.3f} | CER {cer*100:4.0f}% | {h.strip()}", flush=True)
    rows.append((n, line)); open(os.path.join(D, "xong"), "w").close()
    with open(os.path.join(OUT, "bang_v2.md"), "w", encoding="utf-8") as f:
        f.write("# v2 clone 3 giọng chưa học\n\nGiống gốc càng cao càng tốt; phải cao hơn 'giống nho' (nếu không = đang đọc giọng nho).\n\n")
        f.write("| Bước | " + " | ".join(f"{g} (gốc/nho/CER)" for g in TEST) + " |\n|---|" + "---|" * len(TEST) + "\n")
        for n_, ln in rows:
            f.write(f"| {n_} | " + " | ".join(f"{s:.3f} / {o:.3f} / {c*100:.0f}%" for _, s, o, c, _h in ln) + " |\n")
    del r; torch.cuda.empty_cache()
    if n >= a.until: break
