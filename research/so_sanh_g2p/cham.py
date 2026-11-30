"""Chấm: trường hợp ĐẠT khi âm của văn bản thô trùng âm của MỘT cách đọc đúng (cùng hệ thống). In bảng theo nhóm + ví dụ sai."""
import collections, json, pathlib, sys
sys.stdout.reconfigure(encoding="utf-8")
D = pathlib.Path(__file__).resolve().parent
ca = {c["id"]: c for c in (json.loads(l) for l in open(D / "ca.jsonl", encoding="utf-8"))}
kq = {h: {int(k): v for k, v in json.load(open(D / f"kq_{h}.json", encoding="utf-8")).items()} for h in ("vietspeak", "espeak")}
import re
CHAT = "--chat" in sys.argv                     # chấm chặt: so cả dấu thanh, không gộp biến thể ghi âm


def chuan(h, a):
    """Mặc định: so ĐỌC ĐÚNG CHỮ — bỏ dấu thanh và gộp các cách ghi âm tương đương (espeak: ɪ~j, ʊ~w)."""
    if CHAT: return a
    if h == "vietspeak": return " ".join(re.sub(r"\d+$", "", t) for t in a.split())
    return re.sub(r"[0-9ɜ]", "", a).replace("ɪ", "j").replace("ʊ", "w")


dat = {h: collections.Counter() for h in kq}; tong = collections.Counter(); sai = {h: collections.defaultdict(list) for h in kq}
for i, c in ca.items():
    tong[c["loai"]] += 1
    for h in kq:
        r = kq[h][i]
        if chuan(h, r["tho"]) in {chuan(h, x) for x in r["dung"]}: dat[h][c["loai"]] += 1
        else: sai[h][c["loai"]].append(i)
ten = {"so_nguyen": "Số nguyên", "thap_phan": "Thập phân, %", "tien": "Tiền tệ", "ngay": "Ngày tháng", "gio": "Giờ",
       "dien_thoai": "Số điện thoại", "don_vi": "Đơn vị đo", "viet_tat": "Viết tắt", "thu_tu_la_ma": "Thứ tự, La Mã", "ky_hieu": "Ký hiệu (-, x, /, +)"}
print(f"{'Nhóm':22s} {'VietSpeak':>10s} {'espeak-ng':>10s}")
for k in ten:
    print(f"{ten[k]:22s} {dat['vietspeak'][k]:>6d}/{tong[k]:<3d} {dat['espeak'][k]:>6d}/{tong[k]:<3d}")
print(f"{'TỔNG':22s} {sum(dat['vietspeak'].values()):>6d}/1000 {sum(dat['espeak'].values()):>6d}/1000")
print("\n=== Ví dụ SAI (VietSpeak: đọc thành ...) ===")
for k in ten:
    for i in sai["vietspeak"][k][:3]:
        print(f"[{ten[k]}] {ca[i]['tho']}  ->  {kq['vietspeak'][i]['doc']}   (đúng: {ca[i]['dung'][0]})")
print("\n=== Ví dụ SAI (espeak-ng: âm vị) ===")
for k in ten:
    for i in sai["espeak"][k][:2]:
        print(f"[{ten[k]}] {ca[i]['tho']}  ->  {kq['espeak'][i]['doc']}   (đúng: {ca[i]['dung'][0]})")
json.dump({h: {ten[k]: sai[h][k] for k in ten} for h in kq}, open(D / "sai.json", "w", encoding="utf-8"), ensure_ascii=False)
