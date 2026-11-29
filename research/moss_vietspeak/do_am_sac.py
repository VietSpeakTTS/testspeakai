"""Đo ÂM SẮC bằng bộ xác minh người nói thật (x-vector 192 chiều, speaker_encoder.onnx của VieNeu) — thay cho L-018.
  .venv-tts\Scripts\python research\moss_vietspeak\do_am_sac.py [step]
1) Kiểm tra thước đo: cùng người (2 nhóm câu khác nhau) phải CAO, khác người phải THẤP.
2) Clone 3 giọng chưa học (out_v2/stepNNNNN): giống gốc vs giống nho vs giống giọng train gần nhất.
"""
import os, sys, glob
import numpy as np, librosa, torch, onnxruntime as ort
import torchaudio.compliance.kaldi as K
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__)); P = os.path.abspath(os.path.join(HERE, "..", ".."))
sess = ort.InferenceSession(r"D:\models\vieneu-spk\speaker_encoder.onnx", providers=["CPUExecutionProvider"])


def emb_wav(y, sr=48000):
    y = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=16000)[: 16000 * 20]
    f = K.fbank(torch.from_numpy(y)[None], num_mel_bins=80, sample_frequency=16000, dither=0.0)
    f = (f - f.mean(0, keepdim=True)).numpy()[None].astype(np.float32)
    e = sess.run(None, {"input": f})[0][0]; return e / np.linalg.norm(e)


def load(p):
    return librosa.effects.trim(librosa.load(p, sr=48000)[0], top_db=35)[0]


def emb_files(fs):
    return emb_wav(np.concatenate([load(f) for f in fs]))


voices = sorted(d for d in os.listdir(f"{P}/data/v2") if os.path.isdir(f"{P}/data/v2/{d}/raw"))
TEST = ["adam_top_top", "duyen_ha_my", "tuong_vy"]
A, B = {}, {}
for v in voices + ["nho_ngot_ngao"]:
    root = f"{P}/data/v2/{v}/raw" if v != "nho_ngot_ngao" else f"{P}/data/nho_ngot_ngao/raw"
    fs = sorted(glob.glob(f"{root}/*.wav"), key=lambda p: int(os.path.basename(p)[:-4]) if os.path.basename(p)[:-4].isdigit() else 0)
    A[v] = emb_files(fs[3:9]); B[v] = emb_files(fs[10:16])        # 2 nhóm câu KHÁC nhau, đều không chứa câu 3
names = list(A)
same = [float(A[v] @ B[v]) for v in names]
diff = [float(A[u] @ B[v]) for u in names for v in names if u != v]
print(f"1) THƯỚC ĐO ({len(names)} giọng): cùng người {np.mean(same):.3f} (min {np.min(same):.3f}) | khác người {np.mean(diff):.3f} (max {np.max(diff):.3f})")
step = sys.argv[1] if len(sys.argv) > 1 else "30000"
D = f"{HERE}/out_v2/step{int(step):05d}"
print(f"\n2) CLONE bước {step}: giống gốc | giống nho | giọng train gần nhất (điểm)")
for g in TEST:
    y = load(f"{D}/{g}_clone.wav"); e = emb_wav(y)
    ref = (A[g] + B[g]); ref /= np.linalg.norm(ref)
    others = {v: float(e @ ((A[v] + B[v]) / np.linalg.norm(A[v] + B[v]))) for v in names if v not in TEST}
    best = max(others, key=others.get)
    print(f"   {g:14s} {float(e @ ref):.3f} | {others['nho_ngot_ngao']:.3f} | {best} {others[best]:.3f}")
