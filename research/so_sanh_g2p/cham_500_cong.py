"""Cham 500 cong thuc cua nguoi dung (D:/phanmem/claude/cong): LaTeX va chu thuong, so voi loi doc chuan.

  .venv-tts/Scripts/python research/so_sanh_g2p/cham_500_cong.py latex|text [--in N] [--cu]
Diem = do giong theo AM TIET (1 - khoang cach sua / so am tiet chuan), sau khi chuan hoa ca hai ben
(chu thuong, bo dau cau, ten chu cai/Hy Lap ve mot cach viet). "Sót" = con ky hieu khong doc duoc.
"""
import json, re, sys, unicodedata
sys.stdout.reconfigure(encoding="utf-8")
sys.path[:0] = ["D:/phanmem/claude/LearningAI/shared"]
from vietspeak.frontend.normalizer.normalizer import Normalizer, say_number, BAC   # noqa: E402
from vietspeak.frontend.normalizer import rules_latex as rl                      # noqa: E402

LOAI = sys.argv[1] if len(sys.argv) > 1 else "latex"
F = {"latex": "500_cong_thuc_va_loi_doc.json", "text": "500_cong_thuc_text_va_loi_doc.json"}[LOAI]
d = json.load(open("D:/phanmem/claude/cong/" + F, encoding="utf-8"))
N = Normalizer()
so = lambda s: say_number(s, BAC)
HL = {"alpha": "an pha", "beta": "bê ta", "gamma": "gam ma", "delta": "đen ta", "epsilon": "ép xi lon",
      "zeta": "dê ta", "eta": "ê ta", "theta": "tê ta", "kappa": "cáp pa", "lambda": "lam đa", "mu": "muy",
      "nu": "nuy", "xi": "xi", "pi": "pi", "rho": "rô", "sigma": "xích ma", "tau": "tau", "phi": "phi",
      "chi": "khi", "psi": "pờ xi", "omega": "ô mê ga", "ell": "lờ", "vectơ": "vectơ", "cosin": "cô sin",
      "logarit": "logarit", "o": "ô"}


def chuan(s):
    s = unicodedata.normalize("NFC", s.lower())
    s = re.sub(r"[^\w\s]", " ", s)
    ra = []
    for w in s.split():
        if w in HL:
            ra += HL[w].split()
        elif len(w) == 1 and w in rl.CHU:
            ra += rl.CHU[w].split()
        else:
            ra.append(w)
    return [{"o": "ô"}.get(w, w) for w in ra]


def ed(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i]
        for j, y in enumerate(b, 1):
            q.append(min(p[j] + 1, q[j - 1] + 1, p[j - 1] + (x != y)))
        p = q
    return p[-1]


def doc(x):
    if "--cu" in sys.argv:                       # ban cu: qua Normalizer nhu van ban thuong
        return N.to_text(x)
    if LOAI == "latex":
        return rl.doc_latex(x, so)
    if "--cu2" not in sys.argv:
        return rl.doc_text(x, so)
    return N.to_text(x)


diem, sot, kq = [], 0, []
for x in d:
    src = x["latex"] if LOAI == "latex" else x["formula_text"]
    try:
        h = doc(src)
    except Exception as e:                       # noqa: BLE001
        h = f"<LỖI {type(e).__name__}: {e}>"
    r, hh = chuan(x["spoken_vi"]), chuan(h)
    g = max(0.0, 1 - ed(r, hh) / max(1, len(r)))
    con = re.findall(r"[\{}_^$|√∛∜∑∫∂∇≤≥≠≈±∓×·÷→⇌∞⟨⟩‖′″]|[a-zA-Z]{4,}(?<!vectơ)", h)
    con = [c for c in con if not re.fullmatch(r"[a-zA-Z]+", c) or c.lower() not in
           {"cell", "cathode", "anode", "nabla", "logarit", "gradient", "hermite", "stirling", "bra", "ket"}]
    sot += bool(re.search(r"[\{}_^$√∑∫∂∇≤≥≠≈±×·÷→⇌∞]|LỖI", h))
    diem.append(g)
    kq.append((g, x["id"], src, h, x["spoken_vi"]))
import statistics
print(f"{LOAI}: {len(d)} công thức — độ giống TB {100 * statistics.mean(diem):.1f}%, "
      f"≥70%: {sum(g >= .7 for g in diem)}, ≥50%: {sum(g >= .5 for g in diem)}, còn ký hiệu/lỗi: {sot}")
for mon, a, b in (("Toán", 1, 200), ("Lý", 201, 350), ("Hoá", 351, 500)):
    print(f"  {mon}: {100 * statistics.mean(g for g, i, *_ in kq if a <= i <= b):.1f}%")
if "--in" in sys.argv:
    k = int(sys.argv[sys.argv.index("--in") + 1])
    for g, i, s, h, r in sorted(kq)[:k]:
        print(f"\n#{i} {100*g:.0f}%  {s}\n  đọc: {h}\n  chuẩn: {r}")
