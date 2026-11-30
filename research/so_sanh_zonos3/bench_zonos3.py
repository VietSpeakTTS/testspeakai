"""Đo ZONOS3-Mini (ggml CPU, server HTTP 127.0.0.1:1919) như các mô hình khác: 19 câu + Sơn Tinh, giọng Ngọc Huyền.
  .venv-tts\\Scripts\\python research\\so_sanh_zonos3\\bench_zonos3.py [embedding|reference]
Văn bản chuẩn hoá trước bằng bộ VietSpeak (bộ chuẩn hoá của ZONOS3 không có tiếng Việt).
"""
import base64, json, sys, time, urllib.request, io
import numpy as np, soundfile as sf
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "D:/phanmem/claude/saymeai")
from saymeai.engine import chuan_hoa_van_ban
P = "D:/phanmem/claude/doctiengviet"; O = f"{P}/research/so_sanh_zonos3"; MODE = sys.argv[1] if len(sys.argv) > 1 else "embedding"
if MODE == "embedding":
    SPK = {"speaker_embedding_base64": base64.b64encode(open(f"{O}/ngochuyen_emb.npy", "rb").read()).decode()}
else:
    SPK = {"speaker_audio_base64": base64.b64encode(open(f"{P}/voice_samples/ngochuyen_mau30s.wav", "rb").read()).decode(), "speaker_audio_name": "ngochuyen.wav"}


def tao(text, seed=1):
    body = {"text": chuan_hoa_van_ban(text), "stream": False, "format": "wav", "seed": seed, **SPK}
    req = urllib.request.Request("http://127.0.0.1:1919/v2/generate", data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        y, sr = sf.read(io.BytesIO(r.read()), dtype="float32")
    return (y.mean(1) if y.ndim > 1 else y), sr


tao("Xin chào.")
T = open(f"{P}/research/so_sanh_vietspeak_liquid/cau.txt", encoding="utf-8").read().split("\n")
el = d = 0
for i, c in enumerate(T):
    t = time.perf_counter(); y, sr = tao(c); el += time.perf_counter() - t; d += len(y) / sr
    sf.write(f"{O}/{('hoc' if i < 5 else 'moi' if i < 15 else 'ss')}_{i:02d}_zonos3_{MODE}.wav", y, sr)
print(f"ZONOS3 {MODE} 19 câu: {d:.1f}s âm thanh trong {el:.1f}s -> RTF {el/d:.3f} ({sr} Hz)", flush=True)
VB = open(f"{P}/research/so_sanh_vieneu/son_tinh_dai.txt", encoding="utf-8").read()
t = time.perf_counter(); y, sr = tao(VB); el = time.perf_counter() - t
sf.write(f"{O}/sontinh_zonos3_{MODE}.wav", y, sr); print(f"ZONOS3 {MODE} Sơn Tinh: {len(y)/sr:.0f}s âm thanh trong {el:.1f}s -> RTF {el/(len(y)/sr):.3f}", flush=True)
