"""Cham 500 cong thuc nguoi dung QUA DUONG THAT (Normalizer.to_text) — ca LaTeX va chu thuong."""
import json, re, statistics, sys
sys.stdout.reconfigure(encoding="utf-8")
sys.path[:0] = ["D:/phanmem/claude/LearningAI/shared", str(__import__("pathlib").Path(__file__).parent)]
sys.argv = [sys.argv[0], "latex"]
import cham_500_cong as c                                                   # noqa: E402
from vietspeak.frontend.normalizer.normalizer import Normalizer             # noqa: E402
N = Normalizer()
for f, key in (("500_cong_thuc_va_loi_doc.json", "latex"), ("500_cong_thuc_text_va_loi_doc.json", "formula_text")):
    d = json.load(open("D:/phanmem/claude/cong/" + f, encoding="utf-8"))
    g, sot = [], 0
    for x in d:
        h = N.to_text(x[key])
        r = c.chuan(x["spoken_vi"])
        g.append(max(0, 1 - c.ed(r, c.chuan(h)) / max(1, len(r))))
        sot += bool(re.search(r"[\{}_^$√∑∫∂∇≤≥≠≈±×·÷→⇌∞ᵢⱼₙ]", h))
    print(f"{key:13s} độ giống TB {100 * statistics.mean(g):.1f}%  ≥70%: {sum(v >= .7 for v in g)}  còn ký hiệu: {sot}")
