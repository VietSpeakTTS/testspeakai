"""Cham bo CONG THUC (ca_cong_thuc.jsonl) bang VietSpeak — cung cach cham voi bo 1000 (so am vi, bo dau thanh).

  .venv-tts/Scripts/python research/so_sanh_g2p/cham_cong_thuc.py [--sai]
"""
import collections, json, pathlib, re, sys
sys.stdout.reconfigure(encoding="utf-8")
sys.path[:0] = ["D:/phanmem/claude/LearningAI/shared", "D:/phanmem/claude/LearningAI/tools"]
from vietspeak.frontend.phonemizer.g2p import text_to_phonemes          # noqa: E402
from vietspeak.frontend.phonemizer import phoneme_set as ps             # noqa: E402
from vietspeak.frontend.normalizer.normalizer import Normalizer        # noqa: E402

D = pathlib.Path(__file__).resolve().parent
ca = [json.loads(l) for l in open(D / "ca_cong_thuc.jsonl", encoding="utf-8")]
BO = {"<sil>", "<pad>"}
N = Normalizer()


def am(t):
    q = text_to_phonemes(t)
    return " ".join(re.sub(r"\d+$", "", ps.PHONEMES[p]) for p in q.ph_ids if ps.PHONEMES[p] not in BO)


dat, tong, sai = collections.Counter(), collections.Counter(), []
for c in ca:
    tong[c["loai"]] += 1
    if am(c["tho"]) in {am(x) for x in c["dung"]}:
        dat[c["loai"]] += 1
    else:
        sai.append(c)
ten = {"toan": "Toán", "ly": "Vật lý", "hoa": "Hóa học"}
for k in ("toan", "ly", "hoa"):
    print(f"{ten[k]:10s} {dat[k]:4d}/{tong[k]}")
print(f"{'TỔNG':10s} {sum(dat.values()):4d}/{len(ca)}")
if "--sai" in sys.argv:
    for c in sai:
        print(f"\n[{c['loai']}] {c['tho']}\n  đọc: {N.to_text(c['tho'])}\n  đúng: {c['dung'][0]}")
json.dump([c["id"] for c in sai], open(D / "sai_cong_thuc.json", "w"))
