"""Sinh 1000 trường hợp KHÓ cho phần chữ -> âm (chuẩn hoá văn bản) kèm CÁCH ĐỌC ĐÚNG (nhiều biến thể hợp lệ).

  python tao_ca.py  -> ca.jsonl  {id, loai, tho, dung: [biến thể đọc đúng...]}
10 nhóm × 100: so_nguyen, thap_phan, tien, ngay, gio, dien_thoai, don_vi, viet_tat, thu_tu_la_ma, ky_hieu.
Biến thể hợp lệ: nghìn|ngàn, linh|lẻ, tư|bốn (hàng đơn vị sau "mươi"), tỷ|tỉ, có/không "không trăm" khi nhóm giữa bằng 0.
"""
import itertools, json, random

CS = "không một hai ba bốn năm sáu bảy tám chín".split()


def ba_so(n, day_du, v):
    """0..999 -> danh sách từ. day_du: nhóm KHÔNG đứng đầu (cần 'không trăm', 'linh')."""
    tr, ch, dv = n // 100, n // 10 % 10, n % 10
    w = []
    if tr or day_du: w += [CS[tr], "trăm"]
    if ch == 0:
        if dv and (tr or day_du): w += [v["linh"]]
        if dv: w += [CS[dv]]
    elif ch == 1:
        w += ["mười"] + ([] if dv == 0 else ["lăm" if dv == 5 else CS[dv]])
    else:
        w += [CS[ch], "mươi"]
        if dv == 1: w += ["mốt"]
        elif dv == 4: w += [v["tu"]]
        elif dv == 5: w += ["lăm"]
        elif dv: w += [CS[dv]]
    return w


def doc_so(n, v):
    if n == 0: return ["không"]
    ten = ["", v["nghin"], "triệu", v["ty"]]
    nhom = []; m = n
    while m: nhom.append(m % 1000); m //= 1000
    w = []
    for i in range(len(nhom) - 1, -1, -1):
        g = nhom[i]
        if g == 0:
            if i == 3: w += [v["ty"]]
            continue
        w += ba_so(g, i < len(nhom) - 1, v) + ([ten[i]] if ten[i] else [])
    return w


BIEN = [dict(zip(["nghin", "linh", "tu", "ty"], c)) for c in itertools.product(["nghìn", "ngàn"], ["linh", "lẻ"], ["tư", "bốn"], ["tỷ", "tỉ"])]


def cac_cach(fn):
    """fn(v) -> chuỗi đọc; trả về các biến thể khác nhau."""
    out = set()
    for v in BIEN:
        r = fn(v)
        for x in (r if isinstance(r, list) else [r]): out.add(" ".join(x.split()))
    for x in list(out):                                   # biến thể nói thường cũng ĐÚNG
        y = x.replace("không trăm linh ", "linh ").replace("không trăm lẻ ", "lẻ ").replace("không trăm ", "")
        out.add(y)
        if "giờ" in x: out.add(x.replace(" phút", "")); out.add(y.replace(" phút", ""))
        for z in (x, y):                                  # cách nói phổ biến khác, cũng đúng
            out.add(z.replace("đô la", "đô la mỹ")); out.add(z.replace("xen ti mét", "xăng ti mét"))
            out.add(z.replace("tháng tư", "tháng bốn")); out.add(z.replace("mi li lít", "mi li lít"))
    return sorted(out)


def so_cham(n):
    s = f"{n:,}".replace(",", ".")
    return s


def tao(seed=20261201):
    r = random.Random(seed); ca = []
    add = lambda loai, tho, fn: ca.append({"loai": loai, "tho": tho, "dung": cac_cach(fn)})
    dac_biet = [0, 1, 4, 5, 10, 11, 14, 15, 20, 21, 24, 25, 101, 104, 105, 110, 115, 1000, 1001, 1005, 1010, 1015, 1100, 2024, 10005,
                100000, 100005, 1000000, 1000005, 1001000, 2000000000]
    for i in range(100):
        n = dac_biet[i] if i < len(dac_biet) else r.choice([r.randint(0, 99), r.randint(100, 9999), r.randint(10000, 999999), r.randint(10**6, 10**9)])
        tho = str(n) if n < 10000 or r.random() < 0.4 else so_cham(n)
        add("so_nguyen", f"Có {tho} người.", lambda v, n=n: "có " + " ".join(doc_so(n, v)) + " người")
    for i in range(100):
        a, b = r.randint(0, 999), r.randint(1, 99); bs = f"{b:02d}" if r.random() < 0.3 else str(b)
        phan_tram = r.random() < 0.5
        def f(v, a=a, bs=bs, pt=phan_tram):
            le = " ".join(CS[int(c)] for c in bs) if bs.startswith("0") else " ".join(doc_so(int(bs), v))
            dau = " ".join(doc_so(a, v)) + " phẩy "; duoi = " phần trăm" if pt else ""
            return [dau + le + duoi, dau + " ".join(CS[int(c)] for c in bs) + duoi]
        add("thap_phan", f"Tăng {a},{bs}{'%' if phan_tram else ''}.", lambda v, f=f: ["tăng " + x for x in f(v)])
    for i in range(100):
        kieu = r.choice(["d", "vnd", "trieu", "usd", "k"])
        if kieu in ("d", "vnd"):
            n = r.randint(1, 5000) * 1000
            tho = so_cham(n) + ("đ" if kieu == "d" else " VNĐ"); fn = lambda v, n=n: " ".join(doc_so(n, v)) + " đồng"
        elif kieu == "trieu":
            a, b = r.randint(1, 99), r.randint(1, 9); tho = f"{a},{b} triệu đồng"
            fn = lambda v, a=a, b=b: " ".join(doc_so(a, v)) + f" phẩy {CS[b]} triệu đồng"
        elif kieu == "usd":
            n = r.randint(1, 999); tho = r.choice([f"{n} USD", f"${n}"]); fn = lambda v, n=n: " ".join(doc_so(n, v)) + " đô la"
        else:
            n = r.randint(10, 999); tho = f"{n}k"; fn = lambda v, n=n: " ".join(doc_so(n, v)) + " nghìn"
        add("tien", f"Giá {tho}.", lambda v, fn=fn: "giá " + fn(v))
    for i in range(100):
        d, m, y = r.randint(1, 28), r.randint(1, 12), r.randint(1900, 2030)
        kieu = r.choice(["dmy", "dm", "my", "dmy0"])
        if kieu == "dmy": tho = f"ngày {d}/{m}/{y}"; fn = lambda v, d=d, m=m, y=y: f"ngày {' '.join(doc_so(d, v))} tháng {' '.join(doc_so(m, v)) if m != 4 else 'tư'} năm {' '.join(doc_so(y, v))}"
        elif kieu == "dmy0": tho = f"ngày {d:02d}/{m:02d}/{y}"; fn = lambda v, d=d, m=m, y=y: f"ngày {' '.join(doc_so(d, v))} tháng {' '.join(doc_so(m, v)) if m != 4 else 'tư'} năm {' '.join(doc_so(y, v))}"
        elif kieu == "dm": tho = f"ngày {d}/{m}"; fn = lambda v, d=d, m=m: f"ngày {' '.join(doc_so(d, v))} tháng {' '.join(doc_so(m, v)) if m != 4 else 'tư'}"
        else: tho = f"tháng {m}/{y}"; fn = lambda v, m=m, y=y: f"tháng {' '.join(doc_so(m, v)) if m != 4 else 'tư'} năm {' '.join(doc_so(y, v))}"
        add("ngay", f"Họp {tho}.", lambda v, fn=fn: "họp " + fn(v))
    for i in range(100):
        h, mi = r.randint(0, 23), r.choice([0, 5, 10, 15, 30, 45, r.randint(1, 59)])
        tho = r.choice([f"{h}h{mi:02d}" if mi else f"{h}h", f"{h}:{mi:02d}", f"{h} giờ {mi} phút" if mi else f"{h} giờ"])
        fn = lambda v, h=h, mi=mi: f"{' '.join(doc_so(h, v))} giờ" + (f" {' '.join(doc_so(mi, v))} phút" if mi else "")
        add("gio", f"Lúc {tho} sáng.", lambda v, fn=fn: "lúc " + fn(v) + " sáng")
    for i in range(100):
        so = "0" + r.choice("39785") + "".join(str(r.randint(0, 9)) for _ in range(8))
        tho = r.choice([so, f"{so[:4]} {so[4:7]} {so[7:]}", f"{so[:4]}.{so[4:7]}.{so[7:]}"])
        add("dien_thoai", f"Gọi {tho}.", lambda v, so=so: "gọi " + " ".join(CS[int(c)] for c in so))
    DV = [("km", "ki lô mét"), ("kg", "ki lô gam"), ("cm", "xen ti mét"), ("mm", "mi li mét"), ("m²", "mét vuông"), ("m2", "mét vuông"),
          ("°C", "độ xê"), ("km/h", "ki lô mét trên giờ"), ("ml", "mi li lít"), ("ha", "héc ta"), ("tấn", "tấn"), ("g", "gam"), ("l", "lít")]
    for i in range(100):
        n = r.choice([r.randint(1, 100), r.randint(100, 2000)]); k, doc = DV[i % len(DV)]
        tho = f"{n}{k}" if r.random() < 0.5 and k not in ("tấn",) else f"{n} {k}"
        add("don_vi", f"Dài {tho}.", lambda v, n=n, doc=doc: "dài " + " ".join(doc_so(n, v)) + " " + doc)
    VT = [("TP.HCM", ["thành phố hồ chí minh"]), ("TP. Hà Nội", ["thành phố hà nội"]), ("UBND", ["ủy ban nhân dân", "uỷ ban nhân dân"]),
          ("VTV", ["vê tê vê"]), ("THPT", ["trung học phổ thông"]), ("CLB", ["câu lạc bộ"]), ("GS.TS", ["giáo sư tiến sĩ"]),
          ("PGS", ["phó giáo sư"]), ("ThS", ["thạc sĩ"]), ("BS", ["bác sĩ"]), ("HĐND", ["hội đồng nhân dân"]), ("ĐH", ["đại học"]),
          ("Q.1", ["quận một"]), ("P.5", ["phường năm"]), ("SĐT", ["số điện thoại"]), ("v.v.", ["vân vân"]), ("CSGT", ["cảnh sát giao thông"]),
          ("BHXH", ["bảo hiểm xã hội"]), ("TW", ["trung ương"]), ("WHO", ["vê kép hát ô", "vê kép hát o", "đắp liu hát ô"])]
    for i in range(100):
        a, ds = VT[i % len(VT)]; mau = ["Gặp {} hôm nay.", "Tin từ {}.", "Đến {} ngay."][i // len(VT) % 3]
        add("viet_tat", mau.format(a), lambda v, ds=ds, mau=mau: [mau.format(d)[:-1].lower() for d in ds])
    LM = [(1, "I"), (2, "II"), (3, "III"), (4, "IV"), (5, "V"), (9, "IX"), (10, "X"), (12, "XII"), (19, "XIX"), (20, "XX"), (21, "XXI")]
    for i in range(100):
        if i % 2 == 0:
            n, la = LM[i // 2 % len(LM)]; tho = r.choice([f"thế kỷ {la}", f"Chương {la}"])
            fn = (lambda v, n=n, tho=tho: tho.split()[0].lower() + (" kỷ " if "kỷ" in tho else " ") + (" ".join(doc_so(n, v)) if n != 4 else "bốn"))
        else:
            n = r.randint(1, 10); tho = f"lần thứ {n}"
            fn = lambda v, n=n: "lần thứ " + {1: "nhất", 4: "tư"}.get(n, " ".join(doc_so(n, v)))
        add("thu_tu_la_ma", f"Đây là {tho}.", lambda v, fn=fn: "đây là " + fn(v))
    for i in range(100):
        k = i % 5; a, b = r.randint(1, 50), r.randint(51, 99)
        if k == 0: tho, fn = f"{a}-{b} người", (lambda v, a=a, b=b: f"{' '.join(doc_so(a, v))} đến {' '.join(doc_so(b, v))} người")
        elif k == 1: y = r.randint(1990, 2025); tho, fn = f"{y}–{y+1}", (lambda v, y=y: f"{' '.join(doc_so(y, v))} đến {' '.join(doc_so(y+1, v))}")
        elif k == 2: tho, fn = f"{a}x{b}", (lambda v, a=a, b=b: f"{' '.join(doc_so(a, v))} nhân {' '.join(doc_so(b, v))}")
        elif k == 3: c = r.randint(2, 9); tho, fn = f"1/{c}", (lambda v, c=c: [f"một phần {CS[c]}"] + (["một phần tư"] if c == 4 else []) + (["một nửa"] if c == 2 else []))
        else:                                        # số điện thoại quốc tế THẬT: +84 9xx xxx xxx
            so = "9" + "".join(str(r.randint(0, 9)) for _ in range(8)); tho = f"+84 {so[:3]} {so[3:6]} {so[6:]}"
            ds = " ".join(CS[int(c)] for c in so)
            fn = lambda v, ds=ds: [f"cộng tám tư {ds}", f"cộng tám mươi tư {ds}", f"không {ds}"]
        add("ky_hieu", f"Khoảng {tho}.", lambda v, fn=fn: ["khoảng " + x for x in (fn(v) if isinstance(fn(v), list) else [fn(v)])])
    for i, c in enumerate(ca):
        c["id"] = i
    return ca


if __name__ == "__main__":
    import pathlib, sys
    sys.stdout.reconfigure(encoding="utf-8")
    ca = tao(); p = pathlib.Path(__file__).with_name("ca.jsonl")
    with open(p, "w", encoding="utf-8") as f:
        for c in ca: f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(len(ca), "trường hợp ->", p)
    for c in ca[::97]: print(c["loai"], "|", c["tho"], "->", c["dung"][:2])
