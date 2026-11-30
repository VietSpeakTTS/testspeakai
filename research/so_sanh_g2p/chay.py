"""Chuyển chữ -> âm cho mọi trường hợp trong ca.jsonl bằng MỘT hệ thống, ghi kq_<he>.json.

  .venv-tts\\Scripts\\python chay.py vietspeak
  .venv-piper\\Scripts\\python -I chay.py espeak
Mỗi trường hợp: âm của văn bản THÔ + âm của từng cách đọc ĐÚNG (cùng hệ thống). Bỏ dấu câu/trọng âm/khoảng lặng khi so.
"""
import json, pathlib, re, sys, time
sys.stdout.reconfigure(encoding="utf-8")
HE = sys.argv[1]; D = pathlib.Path(__file__).resolve().parent
ca = [json.loads(l) for l in open(D / "ca.jsonl", encoding="utf-8")]

if HE == "vietspeak":
    sys.path[:0] = ["D:/phanmem/claude/LearningAI/shared", "D:/phanmem/claude/LearningAI/tools"]
    from vietspeak.frontend.phonemizer.g2p import text_to_phonemes
    from vietspeak.frontend.phonemizer import phoneme_set as ps
    BO = {"<sil>", "<pad>"}

    def am(t):
        q = text_to_phonemes(t)
        a = " ".join(f"{ps.PHONEMES[p]}{tn}" for p, tn in zip(q.ph_ids, q.tones) if ps.PHONEMES[p] not in BO)
        return a, " ".join(s for s in q.syllables if s != "<sil>").lower()
else:
    from piper.voice import PiperVoice
    v = PiperVoice.load("D:/models/piper_ngochuyen_pipfr/ngoc_huyen.onnx")

    def am(t):
        p = "".join("".join(x) for x in v.phonemize(t))
        return re.sub(r"[ˈˌ\s,.!?;:—–\-]", "", p), p

t0 = time.perf_counter(); out = {}
for c in ca:
    a, doc = am(c["tho"])
    out[c["id"]] = {"tho": a, "doc": doc, "dung": [am(x)[0] for x in c["dung"]]}
json.dump(out, open(D / f"kq_{HE}.json", "w", encoding="utf-8"), ensure_ascii=False)
print(f"{HE}: {len(ca)} trường hợp, {time.perf_counter()-t0:.1f}s")
