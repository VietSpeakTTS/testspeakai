"""LiquidCodec nhanh: sinh mã bằng N TIẾN TRÌNH (.venv-tts) + giải mã bằng M TIẾN TRÌNH (.venv-codec). Flow 4 bước, MaskGIT 4 vòng.
  .venv-tts/Scripts/python   liq_pool.py sinh <van_ban> <thư_mục> <N>
  .venv-codec/Scripts/python liq_pool.py giai <thư_mục> <M> [luồng/tiến trình]
"""
import os, re, sys, time
import multiprocessing as mp
import numpy as np, torch
P = "D:/phanmem/claude/doctiengviet"; R = None; M = None


def k_sinh():
    global R
    torch.set_num_threads(1); sys.path.insert(0, f"{P}/research/moss_vietspeak"); os.chdir(P)
    from synth_v1 import ReaderV1
    R = ReaderV1("data/ngochuyen/ckpt_liq/step4000.pt", dev="cpu"); R.load_prosody("data/ngochuyen/prosody_st"); torch.set_num_threads(1)
    goc = R.pros

    class Pf:
        use_stress = goc.use_stress
        def __call__(self, *a, **k): k["steps"] = 4; return goc(*a, **k)
    R.pros = Pf()


def sinh(a):
    i, c = a; torch.manual_seed(i)
    return R.say(c, cfg=2.0, steps=4, d_temp=1.0, pros=True, pros_dur=False).astype(np.int16)


def k_giai(th):
    global M
    torch.set_num_threads(th)
    from transformers import AutoModel
    M = AutoModel.from_pretrained("D:/models/liquid-codec", trust_remote_code=True, dtype=torch.float32).eval()


def giai(c):
    with torch.no_grad():
        return M.decode(torch.from_numpy(c.astype(np.int64)).T[None]).audio_values[0].reshape(-1).numpy()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "sinh":
        vb, O, n = sys.argv[2], sys.argv[3], int(sys.argv[4]); os.makedirs(O, exist_ok=True)
        cau = [c.strip() for c in re.split(r"(?<=[.!?…])\s+|\n+", open(vb, encoding="utf-8").read()) if c.strip()]
        t = time.perf_counter(); pool = mp.get_context("spawn").Pool(n, k_sinh); pool.map(sinh, [(0, "Xin chào.")] * n); nap = time.perf_counter() - t
        t = time.perf_counter(); C = pool.map(sinh, list(enumerate(cau)), chunksize=1); el = time.perf_counter() - t; pool.close()
        np.savez(f"{O}/codes.npz", *C); print(f"SINH {n} tiến trình: nạp {nap:.1f}s | sinh {el:.1f}s", flush=True)
    else:
        O, n = sys.argv[2], int(sys.argv[3]); th = int(sys.argv[4]) if len(sys.argv) > 4 else 1
        z = np.load(f"{O}/codes.npz"); C = [z[k] for k in z.files]
        t = time.perf_counter(); pool = mp.get_context("spawn").Pool(n, k_giai, (th,)); pool.map(giai, C[:n]); nap = time.perf_counter() - t
        t = time.perf_counter(); Y = pool.map(giai, C, chunksize=1); el = time.perf_counter() - t; pool.close()
        import soundfile as sf
        y = np.concatenate([v for a in Y for v in (a, np.zeros(int(0.35 * 24000), np.float32))]); sf.write(f"{O}/liq_pool.wav", y, 24000)
        print(f"GIẢI {n} tiến trình × {th} luồng: nạp {nap:.1f}s | giải {el:.1f}s | âm {len(y)/24000:.1f}s", flush=True)
