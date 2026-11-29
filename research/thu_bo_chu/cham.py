"""Chấm bỏ chữ: Whisper nghe lại, so từng chữ với câu gốc (số Whisper viết bằng chữ số -> đọc thành chữ tiếng Việt trước khi so)."""
import sys, re, numpy as np, librosa, jiwer
from faster_whisper import WhisperModel
sys.stdout.reconfigure(encoding="utf-8")
D = "research/thu_bo_chu"; T = open(f"{D}/cau.txt", encoding="utf-8").read().split("\n")
CS = "không một hai ba bốn năm sáu bảy tám chín".split()
def doc3(n, day):
    t, c, d = n // 100, n // 10 % 10, n % 10; w = []
    if day or t: w += [CS[t], "trăm"]
    if c == 0 and d and (day or t): w += ["linh"]
    if c == 1: w += ["mười"]
    elif c > 1: w += [CS[c], "mươi"]
    if d: w += ["mốt" if d == 1 and c > 1 else "lăm" if d == 5 and c > 0 else "tư" if d == 4 and c > 1 else CS[d]]
    return w
def so(s):
    n = int(s)
    if n == 0: return "không"
    if len(s) > 1 and s[0] == "0": return " ".join(CS[int(ch)] for ch in s)          # số điện thoại
    w = []; parts = [("tỷ", 10**9), ("triệu", 10**6), ("nghìn", 1000), ("", 1)]; started = False
    for name, base in parts:
        g = n // base % 1000
        if g: w += doc3(g, started) + ([name] if name else []); started = True
        elif started and name == "nghìn" and n % 1000: pass
    return " ".join(w)
def norm(s):
    s = s.lower().replace("%", " phần trăm")
    s = re.sub(r"\d+", lambda m: " " + so(m.group()) + " ", re.sub(r"(\d)[.,](\d{3})", r"\1\2", s))
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s)).strip()
wm = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=8)
for m in sys.argv[1:]:
    dele = tot = 0; bad = []
    for i, t in enumerate(T):
        y = librosa.load(f"{D}/{m}/{i:03d}.wav", sr=16000)[0]
        h = norm(" ".join(x.text for x in wm.transcribe(y, language="vi", beam_size=5)[0])); r = norm(t)
        o = jiwer.process_words(r, h or "-"); dele += o.deletions; tot += len(r.split())
        if o.deletions >= 2 or (o.deletions and len(h.split()) < len(r.split()) - 1): bad.append((i, o.deletions, r, h))
    print(f"\n== {m}: chữ thiếu {dele}/{tot} ({dele/tot*100:.1f}%) | câu nghi bỏ chữ: {len(bad)}")
    for i, d, r, h in bad: print(f"  [{i}] thiếu {d} | gốc: {r}\n        nghe: {h}")
