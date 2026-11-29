"""Bộ phân loại VÙNG MIỀN từ x-vector VieNeu, train trên ViSpeech-Gender-Dialect (hr16, Apache-2.0).

  .venv-tts\\Scripts\\python research\\caudai\\train_vung.py
Ra data/caudai/vung_clf.npz (trọng số hồi quy logistic) + in độ chính xác trên tập test (người nói khác).
"""
import glob, io, sys, time
import numpy as np, pandas as pd, soundfile as sf, torch, onnxruntime as ort
import torchaudio.compliance.kaldi as K
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
sys.stdout.reconfigure(encoding="utf-8")
xv = ort.InferenceSession("D:/models/vieneu-spk/speaker_encoder.onnx", providers=["CPUExecutionProvider"])


def xvec(y):
    f = K.fbank(torch.from_numpy(y.astype(np.float32))[None], num_mel_bins=80, sample_frequency=16000, dither=0.0)
    return xv.run(None, {"input": (f - f.mean(0, keepdim=True)).numpy()[None].astype(np.float32)})[0][0]


def nap(pat, gioi_han=None):
    X, Y, G = [], [], []; t = time.time()
    import pyarrow.parquet as pq
    for p in sorted(glob.glob(pat)):
      for b in pq.ParquetFile(p).iter_batches(batch_size=64, columns=["audio", "dialect", "gender"]):   # đọc TỪNG PHẦN nhỏ: đọc cả file làm cạn RAM
        for r in b.to_pylist():
            y, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
            if y.ndim > 1: y = y.mean(1)
            if len(y) < sr: continue
            X.append(xvec(y[: sr * 10])); Y.append(r["dialect"]); G.append(r["gender"])
        if gioi_han and len(X) >= gioi_han: break
    print(f"{pat.split('/')[-1]}: {len(X)} câu ({time.time()-t:.0f}s) | nhãn: {pd.Series(Y).value_counts().to_dict()}", flush=True)
    return np.array(X), np.array(Y), np.array(G)


Xtr, Ytr, _ = nap("D:/models/vispeech_dialect/data/train-*.parquet")
Xte, Yte, _ = nap("D:/models/vispeech_dialect/data/test-*.parquet")
sc = StandardScaler().fit(Xtr)
clf = LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced").fit(sc.transform(Xtr), Ytr)
pr = clf.predict(sc.transform(Xte))
print(f"ĐỘ CHÍNH XÁC test: {accuracy_score(Yte, pr)*100:.1f}%  (đoán bừa theo lớp lớn nhất: {pd.Series(Yte).value_counts(normalize=True).max()*100:.1f}%)")
print("nhãn:", list(clf.classes_)); print(confusion_matrix(Yte, pr, labels=clf.classes_))
np.savez("D:/phanmem/claude/doctiengviet/data/caudai/vung_clf.npz", mean=sc.mean_, scale=sc.scale_, coef=clf.coef_, inter=clf.intercept_,
         classes=clf.classes_, acc=accuracy_score(Yte, pr))
