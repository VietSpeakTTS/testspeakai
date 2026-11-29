"""Tốc độ LiquidCodec trên CPU, 19 câu. Bước 1 (.venv-tts): sinh mã -> <tmp>/liq_codes.npz ; bước 2 (.venv-codec): giải mã.
  bench_liq.py sinh <tmp> [luồng]   |   bench_liq.py giai <tmp> [luồng]"""
import sys, os, time, numpy as np, torch
sys.stdout.reconfigure(encoding="utf-8"); torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 4)
P = "D:/phanmem/claude/doctiengviet"; T = open(f"{P}/research/so_sanh_vietspeak_liquid/cau.txt", encoding="utf-8").read().split("\n")
f = os.path.join(sys.argv[2], "liq_codes.npz")
if sys.argv[1] == "sinh":
    sys.path.insert(0, f"{P}/research/moss_vietspeak"); os.chdir(P)
    from synth_v1 import ReaderV1
    r = ReaderV1("data/ngochuyen/ckpt_liq/step4000.pt", dev="cpu"); r.load_prosody("data/ngochuyen/prosody_st")
    kw = dict(cfg=2.0, steps=12, d_temp=1.0, pros=True, pros_dur=False); r.say(T[0], **kw)
    t = time.perf_counter(); C = {f"c{i}": r.say(s, **kw) for i, s in enumerate(T)}; el = time.perf_counter() - t
    np.savez(f, **C); d = sum(len(c) for c in C.values()) * 0.08
    print(f"LiquidCodec sinh mã (CPU): {el:.1f}s cho {d:.1f}s audio (RTF {el/d:.3f})")
else:
    from transformers import AutoModel
    m = AutoModel.from_pretrained("D:/models/liquid-codec", trust_remote_code=True, dtype=torch.float32).eval()
    z = np.load(f); cs = [torch.from_numpy(z[k].astype(np.int64)).T[None] for k in z.files]
    with torch.no_grad():
        m.decode(cs[0]); t = time.perf_counter(); n = sum(m.decode(c).audio_values.shape[-1] for c in cs); el = time.perf_counter() - t
    print(f"LiquidCodec giải mã (CPU): {el:.1f}s cho {n/24000:.1f}s audio (RTF {el/(n/24000):.3f})")
