"""So sánh chốt: nhiều cấu hình × 10 câu MỚI (CER Whisper) + tỉ lệ 'đ' giống 'n'.

  .venv-tts\\Scripts\\python research\\moss_vietspeak\\compare_final.py data\\nho_ngot_ngao
Cấu hình: "<thư mục ckpt>/<file>@<cfg>". Ra bảng + file nghe ở out_v1/chot/.
"""
import os, re, sys, time
import numpy as np, soundfile as sf, torch, librosa, jiwer

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from synth_v1 import ReaderV1                    # noqa: E402
from eval_asr import NOVEL                       # noqa: E402  10 câu không có trong dữ liệu
from faster_whisper import WhisperModel          # noqa: E402
sys.stdout.reconfigure(encoding="utf-8")

DATA = sys.argv[1]
CONFIGS = sys.argv[2:] or ["ckpt_v1/step20000.pt@1.0", "ckpt_v1_cfg/step20000.pt@1.0", "ckpt_v1_cfg/step20000.pt@1.5",
                           "ckpt_v1_cfg/step20000.pt@2.0", "ckpt_v1_cfg/step20000.pt@3.0"]
OUT = os.path.join(HERE, "out_v1", "chot"); os.makedirs(OUT, exist_ok=True)
SO = {str(i): w for i, w in enumerate("không một hai ba bốn năm sáu bảy tám chín".split())}
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", re.sub(r"\d", lambda m: " " + SO[m.group()] + " ", s.lower()))).strip()
wm = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=8)

rows = []
for cfgspec in CONFIGS:
    path, cfg = cfgspec.rsplit("@", 1); cfg = float(cfg)
    r = ReaderV1(os.path.join(DATA, path))
    cers, parts, t_gen, dur = [], [], 0.0, 0.0
    for c in NOVEL:
        torch.manual_seed(0); torch.cuda.synchronize(); t0 = time.time()
        y = r.say(c, cfg=cfg); torch.cuda.synchronize(); t_gen += time.time() - t0; dur += len(y) / 48000
        h = " ".join(s.text for s in wm.transcribe(librosa.resample(y, orig_sr=48000, target_sr=16000), language="vi", beam_size=5)[0])
        cers.append(jiwer.cer(norm(c), norm(h) or "-")); parts += [y, np.zeros(14400, np.float32)]
    tag = path.replace("/", "_").replace(".pt", "") + f"_cfg{cfg}"
    sf.write(os.path.join(OUT, tag + ".wav"), np.concatenate(parts), 48000)
    rows.append((np.mean(cers), tag, cers, t_gen / dur))
    print(f"{tag:34s} CER {np.mean(cers)*100:5.1f}%  | {t_gen/dur:.3f} s/s", flush=True)
    del r; torch.cuda.empty_cache()

print("\n=== XẾP HẠNG (10 câu mới, thấp = rõ) ===")
for k, (m, tag, cers, rtf) in enumerate(sorted(rows), 1):
    print(f"{k}. {tag:34s} CER {m*100:5.1f}%  (từng câu: {' '.join(f'{x*100:.0f}' for x in cers)})  {rtf:.3f} s/s")
print(f"File nghe: {OUT}")
