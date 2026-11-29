"""Chạy SONG SONG các bước chậm của quy trình VietSpeak gốc (LearningAI) — không sửa mã LearningAI.

  py = .venv-zerotts\\Scripts\\python
  py research\\vietspeak_nhanh\\song_song.py prepare <thư mục wav+txt> <ra vs_feats> [-n 12]
  py research\\vietspeak_nhanh\\song_song.py mfa     <corpus> <từ điển> <model.zip> <ra textgrid> [-n 12]
  py research\\vietspeak_nhanh\\song_song.py dataset <thư mục wav> <vs_feats> <ra lpcnet> [-n 12]

prepare : chia các câu CHƯA có .npz thành n phần; mỗi phần = 1 thư mục có metadata.csv + "wavs" là junction trỏ về thư mục gốc
          (không chép file) -> n tiến trình prepare.py chạy cùng lúc.
mfa     : chia corpus thành n phần (hard link, không chép) -> n tiến trình `mfa align` (--no_use_mp, thư mục tạm riêng) -> gộp TextGrid.
dataset : làm lại đúng vòng lặp của training/lpcnet/dataset.py nhưng bằng multiprocessing, mỗi tiến trình 1 thư mục tạm riêng
          (dataset.py dùng chung out/_tmp nên không chạy nhiều bản cùng lúc được).
"""
import argparse, os, shutil, subprocess, sys, time, pathlib
import numpy as np

LA = pathlib.Path(r"D:\phanmem\claude\LearningAI")
PY = sys.executable
CONDA = r"C:\Users\Admin\miniforge3\Scripts\conda.exe"


def chia(xs, n):
    return [xs[i::n] for i in range(n) if xs[i::n]]


def chay_tat_ca(cmds, logs, cwd=None, envs=None):
    envs = envs or [{}] * len(cmds)
    ps = [subprocess.Popen(c, cwd=cwd, stdout=open(l, "w", encoding="utf-8"), stderr=subprocess.STDOUT,
                           env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONWARNINGS": "ignore", **e}) for c, l, e in zip(cmds, logs, envs)]
    rc = [p.wait() for p in ps]
    return rc


def prepare(a):
    raw, out = pathlib.Path(a.vao).resolve(), pathlib.Path(a.ra).resolve(); out.mkdir(parents=True, exist_ok=True)
    con = [w.stem for w in sorted(raw.glob("*.wav")) if w.with_suffix(".txt").exists() and not (out / f"{w.stem}.npz").exists()]
    print(f"prepare: {len(con)} câu chưa làm, {a.n} tiến trình", flush=True)
    if not con: return
    tmp = out.parent / "_prep_shards"; shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir()
    cmds, logs = [], []
    for k, part in enumerate(chia(con, a.n)):
        d = tmp / f"s{k}"; d.mkdir()
        subprocess.run(["cmd", "/c", "mklink", "/J", str(d / "wavs"), str(raw)], check=True, capture_output=True)
        (d / "metadata.csv").write_text("\n".join(f"{s}|{(raw / (s + '.txt')).read_text(encoding='utf-8').strip()}" for s in part), encoding="utf-8")
        cmds.append([PY, "-u", "training/datasets/prepare.py", str(d), "--out", str(out)]); logs.append(str(d) + ".log")
    t = time.time(); rc = chay_tat_ca(cmds, logs, cwd=LA)
    for d in tmp.glob("s*"):
        if d.is_dir(): os.rmdir(d / "wavs")                       # gỡ junction trước, KHÔNG xoá thư mục gốc
    print(f"prepare xong {time.time()-t:.0f}s, mã thoát {rc}, có {len(list(out.glob('*.npz')))} npz", flush=True)


def mfa(a):
    corpus, tg = pathlib.Path(a.corpus).resolve(), pathlib.Path(a.ra).resolve()
    files = sorted(p for p in corpus.rglob("*") if p.is_file())
    stems = sorted({p.relative_to(corpus).with_suffix("") for p in files})
    tmp = tg.parent / "_mfa_shards"; shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir()
    cmds, logs, outs = [], [], []
    for k, part in enumerate(chia(stems, a.n)):
        c = tmp / f"c{k}"
        for s in part:
            for p in corpus.glob(str(s) + ".*"):
                q = c / p.relative_to(corpus); q.parent.mkdir(parents=True, exist_ok=True); os.link(p, q)
        o = tmp / f"tg{k}"; outs.append(o)
        cmds.append([CONDA, "run", "--no-capture-output", "-n", "mfa", "mfa", "align", str(c), a.tudien, a.model, str(o),
                     "--clean", "--no_use_mp", "-j", "1", "--beam", "100", "--retry_beam", "400",
                     "--temporary_directory", str(tmp / f"t{k}")]); logs.append(str(tmp / f"c{k}.log"))
    print(f"mfa: {len(stems)} câu, {len(cmds)} tiến trình", flush=True)
    # MỖI tiến trình 1 MFA_ROOT_DIR riêng: nếu dùng chung, cả n cùng giải nén model vào Documents\MFA\extracted_models -> hỏng ("Could not find tree")
    t = time.time(); rc = chay_tat_ca(cmds, logs, envs=[{"MFA_ROOT_DIR": str(tmp / f"root{k}")} for k in range(len(cmds))])
    tg.mkdir(parents=True, exist_ok=True); n = 0
    for o in outs:
        for p in o.rglob("*.TextGrid"):
            q = tg / p.relative_to(o); q.parent.mkdir(parents=True, exist_ok=True); shutil.copy(p, q); n += 1
    if any(rc): print(f"⚠ {sum(1 for r in rc if r)} tiến trình MFA lỗi — xem {tmp}\c*.log", flush=True); sys.exit(1)
    print(f"mfa xong {time.time()-t:.0f}s, mã thoát {rc}, {n} TextGrid -> {tg}", flush=True)


def _dataset_phan(args):
    names, wavdir, featdir, out, k, dur_key = args
    sys.path.insert(0, str(LA / "training" / "lpcnet")); sys.path.insert(0, str(LA / "tools")); sys.path.insert(0, str(LA / "shared"))
    import features as fx
    from dataset import COPY_KEYS, load_npz
    tmp = pathlib.Path(out) / f"_tmp{k}"; tmp.mkdir(parents=True, exist_ok=True)
    keys = [c + ("_mfa" if dur_key.endswith("_mfa") else "") for c in COPY_KEYS]   # như dataset.py (--ph-hau-to mặc định)
    ok = skip = 0
    for stem in names:
        w = pathlib.Path(wavdir) / f"{stem}.wav"; npz = pathlib.Path(featdir) / f"{stem}.npz"
        if not npz.exists(): skip += 1; continue
        z = load_npz(npz)
        if dur_key not in z.files or any(c not in z.files for c in keys): skip += 1; continue
        x24 = fx.wav_to_vietspeak_24k(w)
        if len(x24) == 0: skip += 1; continue
        feat = fx.analyse(fx.to_16k(x24), tmp)[:, :fx.NB_FEATURES]
        dur75 = np.asarray(z[dur_key], np.int64); dur100 = fx.dur75_to_dur100(dur75)
        T = min(len(feat), int(dur100.sum()))
        if T < 10: skip += 1; continue
        feat = feat[:T]; extra = int(dur100.sum()) - T; i = len(dur100) - 1
        while extra > 0 and i >= 0:                               # y hệt dataset.py: cắt bớt từ CUỐI
            take = min(extra, dur100[i] - 1); dur100[i] -= take; extra -= take; i -= 1
        rec = {c: np.asarray(z[k_], np.int64) for c, k_ in zip(COPY_KEYS, keys)}
        rec.update(dur75=dur75, dur100=dur100, feat=feat.astype(np.float32), n_ph=np.int64(len(dur100)), n_frame=np.int64(T), text=str(z["text"]))
        np.savez_compressed(pathlib.Path(out) / f"{stem}.npz", **rec); ok += 1
    shutil.rmtree(tmp, ignore_errors=True)
    return ok, skip


def dataset(a):
    from multiprocessing import Pool
    out = pathlib.Path(a.ra).resolve(); out.mkdir(parents=True, exist_ok=True)
    names = [w.stem for w in sorted(pathlib.Path(a.vao).glob("*.wav")) if not (out / f"{w.stem}.npz").exists()]
    print(f"dataset: {len(names)} câu, {a.n} tiến trình", flush=True); t = time.time()
    with Pool(a.n) as p:
        r = p.map(_dataset_phan, [(part, str(pathlib.Path(a.vao).resolve()), str(pathlib.Path(a.feats).resolve()), str(out), k, a.dur_key)
                                  for k, part in enumerate(chia(names, a.n))])
    print(f"dataset xong {time.time()-t:.0f}s: {sum(x for x, _ in r)} file, bỏ {sum(y for _, y in r)}", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prepare"); p.add_argument("vao"); p.add_argument("ra"); p.add_argument("-n", type=int, default=12)
    p = sp.add_parser("mfa"); p.add_argument("corpus"); p.add_argument("tudien"); p.add_argument("model"); p.add_argument("ra"); p.add_argument("-n", type=int, default=12)
    p = sp.add_parser("dataset"); p.add_argument("vao"); p.add_argument("feats"); p.add_argument("ra"); p.add_argument("-n", type=int, default=12)
    p.add_argument("--dur-key", default="dur_align_mfa")
    a = ap.parse_args(); {"prepare": prepare, "mfa": mfa, "dataset": dataset}[a.cmd](a)
