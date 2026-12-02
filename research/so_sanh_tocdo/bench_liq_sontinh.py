"""Tốc độ LiquidCodec (Ngọc Huyền, step4000 + flow) trên văn bản dài — cùng cách đo với research/vietspeakhd_lpcnet/do_toc_do.py.
  .venv-tts/Scripts/python   bench_liq_sontinh.py sinh <van_ban.txt> <tmp> <luồng>
  .venv-codec/Scripts/python bench_liq_sontinh.py giai <tmp> <luồng>
Làm nóng 1 câu, đo câu đầu + toàn văn (trung vị 2 lần). Cấu hình như doc_dai_liq.py (cfg 2, 12 bước, tốc độ 1).
"""
import os, re, statistics, sys, time
import numpy as np, torch
sys.stdout.reconfigure(encoding="utf-8")
P = "D:/phanmem/claude/doctiengviet"
if sys.argv[1] == "sinh":
    vb, tmp, th = sys.argv[2], sys.argv[3], int(sys.argv[4]); torch.set_num_threads(th); os.makedirs(tmp, exist_ok=True)
    cau = [c.strip() for c in re.split(r"(?<=[.!?…])\s+|\n+", open(vb, encoding="utf-8").read()) if c.strip()]
    sys.path.insert(0, f"{P}/research/moss_vietspeak"); os.chdir(P)
    from synth_v1 import ReaderV1
    t = time.perf_counter(); r = ReaderV1("data/ngochuyen/ckpt_liq/step4000.pt", dev="cpu"); r.load_prosody("data/ngochuyen/prosody_st")
    nap = time.perf_counter() - t; kw = dict(cfg=2.0, steps=12, d_temp=1.0, pros=True, pros_dur=False)
    r.say(cau[0], **kw)
    t = time.perf_counter(); r.say(cau[0], **kw); dau = time.perf_counter() - t
    lan = []
    for k in range(2):
        torch.manual_seed(k); t = time.perf_counter(); C = [r.say(c, **kw) for c in cau]; lan.append(time.perf_counter() - t)
    np.savez(f"{tmp}/codes.npz", *[c.astype(np.int16) for c in C])
    d = sum(len(c) for c in C) * 0.08
    print(f"SINH {th} luồng: nạp {nap:.1f}s | câu đầu {dau*1000:.0f} ms | toàn văn {statistics.median(lan):.1f}s | tiếng nói {d:.1f}s", flush=True)
else:
    tmp, th = sys.argv[2], int(sys.argv[3]); torch.set_num_threads(th)
    from transformers import AutoModel
    t = time.perf_counter(); m = AutoModel.from_pretrained("D:/models/liquid-codec", trust_remote_code=True, dtype=torch.float32).eval(); nap = time.perf_counter() - t
    z = np.load(f"{tmp}/codes.npz"); cs = [torch.from_numpy(z[k].astype(np.int64)).T[None] for k in z.files]
    with torch.no_grad():
        m.decode(cs[0])
        t = time.perf_counter(); m.decode(cs[0]); dau = time.perf_counter() - t
        lan = []
        for _ in range(2):
            t = time.perf_counter(); n = sum(m.decode(c).audio_values.shape[-1] for c in cs); lan.append(time.perf_counter() - t)
    print(f"GIẢI {th} luồng: nạp {nap:.1f}s | câu đầu {dau*1000:.0f} ms | toàn văn {statistics.median(lan):.1f}s | âm {n/24000:.1f}s", flush=True)
