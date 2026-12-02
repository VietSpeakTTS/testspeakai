"""Khuôn thanh THẬT của một giọng: từ bản thu + MFA TextGrid -> đường cao độ 5 điểm trung bình mỗi thanh (giữa câu / cuối cụm).

  .venv-tts/Scripts/python research/thanh_dieu/mau_thanh.py data/ngochuyen [số câu]
Ra: data/<giọng>/khuon_thanh.json
  {thanh: {"giua"|"cuoi": {"n", "duong" (semitone so với TB âm tiết), "muc" (TB so với trung vị câu), "bien_do", "dai"}}}
"""
import glob, json, pathlib, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, librosa
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from thanh_lib import thanh_cua, f0_cau, duong_5, tg_tu, TEN_THANH      # noqa: E402


def mot(args):
    wav, tg = args
    try:
        y, sr = librosa.load(wav, sr=16000)
        t, st, _ = f0_cau(y, sr); tu = [w for w in tg_tu(tg) if w[2]]
        ra = []
        for i, (a, b, x) in enumerate(tu):
            d = duong_5(t, st, a, b)
            if np.isnan(d).any():
                continue
            cuoi = i == len(tu) - 1 or tu[i + 1][0] - b > 0.12             # cuối câu hoặc trước chỗ nghỉ
            ra.append((thanh_cua(x), "cuoi" if cuoi else "giua", d, b - a))
        return ra
    except Exception:                                                     # noqa: BLE001
        return []


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    G = pathlib.Path(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
    tgs = sorted(glob.glob(str(G / "mfa_tg" / "*.TextGrid")))[:N]
    job = [(str(G / "raw" / (pathlib.Path(f).stem + ".wav")), f) for f in tgs]
    gom = {}
    with ProcessPoolExecutor(12) as ex:
        for r in ex.map(mot, job, chunksize=8):
            for th, vt, d, dai in r:
                gom.setdefault(th, {}).setdefault(vt, []).append((d, dai))
    KQ = {}
    for th in TEN_THANH:
        KQ[th] = {}
        for vt in ("giua", "cuoi"):
            L = gom.get(th, {}).get(vt, [])
            if not L:
                continue
            D = np.array([x[0] for x in L]); muc = D.mean(1)
            hinh = (D - muc[:, None]).mean(0)
            KQ[th][vt] = {"n": len(L), "duong": [round(float(v), 2) for v in hinh], "muc": round(float(muc.mean()), 2),
                          "bien_do": round(float(np.median(D.max(1) - D.min(1))), 2), "dai": round(float(np.median([x[1] for x in L])), 3)}
            print(f"{th:6s} {vt:4s} n={len(L):5d} | hình [{' '.join(f'{v:+5.1f}' for v in hinh)}] | mức {muc.mean():+5.1f} "
                  f"| biên độ {KQ[th][vt]['bien_do']:.1f} | dài {KQ[th][vt]['dai']:.3f}s")
    json.dump(KQ, open(G / "khuon_thanh.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("->", G / "khuon_thanh.json")
