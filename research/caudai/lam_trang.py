"""Gán tên mới + thông tin cho từng giọng caudai, ghi JSON + HTML theo dõi tiến độ. Chạy lại bao nhiêu lần cũng được.

  .venv-tts\\Scripts\\python research\\caudai\\lam_trang.py            (1 lần)
  .venv-tts\\Scripts\\python research\\caudai\\lam_trang.py --lap 60   (cập nhật mỗi 60 s)

Ra: data/caudai/json/<ma>.json, data/caudai/html/index.html, data/caudai/html/giong/<ma>.html
Tên mới được LƯU trong data/caudai/ten_moi.json -> không đổi giữa các lần chạy.
Nguồn thông tin (ghi rõ trong JSON "nguon"):
  - VieNeu voices*.json (16 giọng có nhãn sẵn: giới · miền · phong cách)   -> tin cậy cao
  - giới tính: cao độ trung vị (+ mô hình audeering nếu có)               -> tin cậy cao
  - miền: bộ phân loại x-vector train trên ViSpeech (data/caudai/vung_clf.npz) -> ƯỚC ĐOÁN
  - tuổi: mô hình audeering age-gender                                     -> ƯỚC ĐOÁN
  - nhanh/chậm, truyền cảm, trầm/sáng: đo trên CÙNG đoạn văn mẫu, so với cả 707 giọng (phân vị)
"""
import glob, hashlib, html, json, os, re, sys, time, unicodedata
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
D = "D:/phanmem/claude/doctiengviet/data/caudai"
ZT = "D:/models/zerotts/voices"
os.makedirs(f"{D}/json", exist_ok=True); os.makedirs(f"{D}/html/giong", exist_ok=True)


def khong_dau(s):
    s = unicodedata.normalize("NFD", s.lower()); s = "".join(c for c in s if unicodedata.category(c) != "Mn").replace("đ", "d")
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


DS = [l.strip() for l in open(f"{D}/danh_sach.txt", encoding="utf-8") if l.strip()]
MA = {l: l.replace("%20", "_") for l in DS}                             # mã thư mục
VN = json.load(open(f"{D}/vieneu_mota.json", encoding="utf-8")) if os.path.exists(f"{D}/vieneu_mota.json") else {}

# ---------- tên mới ----------
TEN_NU = ("An Nhiên,Bảo Châu,Cát Tường,Diệu Linh,Gia Hân,Hạ Vy,Hoài Thu,Khánh Linh,Lam Anh,Mai Chi,Minh Thư,Ngọc Diệp,Nhã Uyên,Phương Thảo,"
          "Quỳnh Như,Thanh Trúc,Thảo Nguyên,Thu Hà,Tường Vi,Uyển Nhi,Vân Khánh,Yến Nhi,Bích Hằng,Diễm Quỳnh,Hồng Nhung,Kiều Oanh,Lan Hương,"
          "Mỹ Tâm,Ngân Hà,Như Ý,Phương Linh,Thùy Dung,Trúc Lam,Tú Anh,Vy Lan,Xuân Mai,Hải Yến,Hoàng Oanh,Kim Liên,Thục Đoan").split(",")
TEN_NAM = ("An Khang,Bảo Long,Chí Thanh,Duy Khánh,Gia Huy,Hải Đăng,Hoàng Minh,Khải Nguyên,Lâm Phong,Minh Triết,Nam Sơn,Nhật Quang,"
           "Phúc An,Quang Huy,Sơn Lâm,Thành Đạt,Thiện Nhân,Trung Kiên,Tuấn Anh,Việt Hoàng,Xuân Trường,Đức Anh,Đăng Khoa,Hữu Nghĩa,"
           "Khôi Vĩ,Mạnh Hùng,Ngọc Sơn,Phong Vũ,Quốc Bảo,Tấn Phát,Thái Bình,Trí Dũng,Vĩnh Phúc,Bình Minh,Đông Phong,Hạo Nhiên,Kiến Văn").split(",")
HO = "Lê,Trần,Phạm,Hoàng,Vũ,Đặng,Bùi,Đỗ,Hồ,Ngô,Dương,Lý,Phan,Võ,Huỳnh,Trương,Đinh,Lâm,Mai,Tạ".split(",")
TM_F = f"{D}/ten_moi.json"; TM = json.load(open(TM_F, encoding="utf-8")) if os.path.exists(TM_F) else {}


def dat_ten(ma, nam):
    if ma in TM: return TM[ma]
    dung = set(TM.values()); pool = TEN_NAM if nam else TEN_NU
    h = int(hashlib.md5(ma.encode()).hexdigest(), 16)
    for k in range(len(pool) * len(HO)):
        t = f"{HO[(h // 7 + k) % len(HO)]} {pool[(h + k * 13) % len(pool)]}"
        if t not in dung and khong_dau(t) != khong_dau(ma.replace('_', ' ')):
            TM[ma] = t; return t
    TM[ma] = f"Giọng {len(TM)+1}"; return TM[ma]


# ---------- bộ phân loại miền ----------
CLF = np.load(f"{D}/vung_clf.npz", allow_pickle=True) if os.path.exists(f"{D}/vung_clf.npz") else None
MIEN_MAP = {"northern dialect": "Bắc", "central dialect": "Trung", "highland central dialect": "Trung (Tây Nguyên)", "southern dialect": "Nam"}


def doan_mien(xvec, ma):
    ten = khong_dau(ma.replace("_", " "))
    if re.search(r"\bhue\b", ten) and "-" in ma.replace("_", " ") or ten.endswith(" hue") and "yen nhi" in ten:
        return "Huế", "tên giọng có '- Huế'", None
    if CLF is None: return "đang ước đoán", "chưa có bộ phân loại", None
    z = (xvec - CLF["mean"]) / CLF["scale"]; lg = CLF["coef"] @ z + CLF["inter"]; p = np.exp(lg - lg.max()); p /= p.sum()
    k = int(p.argmax()); m = MIEN_MAP.get(str(CLF["classes"][k]), str(CLF["classes"][k]))
    # Bộ phân loại x-vector chỉ đúng ~60%/miền trên tập kiểm tra -> chỉ ghi khi rất chắc, còn lại "chưa rõ" (tránh ghi sai)
    if p[k] < 0.80:
        return "chưa rõ", f"bộ phân loại chưa chắc (nghiêng về {m} {p[k]*100:.0f}%; độ chính xác kiểm tra chỉ ~60%/miền)", float(p[k])
    return m, f"ƯỚC ĐOÁN bằng bộ phân loại x-vector (độ tin {p[k]*100:.0f}%; độ chính xác kiểm tra ~60%/miền — cần người nghe xác nhận)", float(p[k])


def lam():
    feats = {os.path.basename(f)[:-4]: dict(np.load(f)) for f in glob.glob(f"{D}/feat/*.npz")}
    if feats:
        td = np.array([v["toc_do"] for v in feats.values()]); fr = np.array([v["f0_rong"] for v in feats.values()])
        q_td = np.percentile(td, [25, 75]); q_fr = np.percentile(fr, [25, 75])
    rows = []
    for l in DS:
        ma = MA[l]; goc = l.replace("%20", " ").strip(); d = f"{D}/raw/{ma}"
        st = "chờ tải"
        if os.path.exists(f"{d}/2.wav.wav"): st = "đã tải"
        F = feats.get(ma)
        if F is not None: st = "đã phân tích"
        clone_ok = os.path.exists(f"{ZT}/{TM.get(ma, '###')}") if False else os.path.exists(f"{D}/clone_xong/{ma}")
        if clone_ok: st = "đã clone"
        info = {"ma_goc": ma, "ten_giong_goc": goc, "trang_thai": st}
        if F is not None:
            vn = VN.get(khong_dau(goc))
            f0 = float(F["f0_med"]); nam_p = float(F["nam_prob"])
            nam = f0 < 165                                                   # cao độ quyết định (tên mới đã đặt theo cách này)
            gioi_chac = nam_p < 0 or ((nam_p > 0.5) == nam)                  # audeering đồng ý 90% -> 10% còn lại đánh dấu "không chắc"
            if vn: nam, gioi_chac = vn[1].startswith("Nam"), True
            ten = dat_ten(ma, nam)
            mien, mien_nguon, _ = doan_mien(F["xvec"], ma)
            if vn: mien, mien_nguon = vn[1].split("·")[1].strip(), "VieNeu (nhãn sẵn)"
            tuoi = float(F["tuoi"])
            do_tuoi = "đang ước đoán" if tuoi < 0 else ("trẻ" if tuoi < 40 else "trung niên" if tuoi < 55 else "già")   # mô hình audeering đoán cao lên với giọng Việt phòng thu (trung vị 43) -> nới ngưỡng
            td_v, fr_v, sang = float(F["toc_do"]), float(F["f0_rong"]), float(F["sang"])
            nhip = "nhanh" if td_v > q_td[1] else "chậm rãi" if td_v < q_td[0] else "vừa phải"
            cam = "truyền cảm, nhiều lên xuống" if fr_v > q_fr[1] else "điềm tĩnh, đều giọng" if fr_v < q_fr[0] else "tự nhiên"
            am = ("trầm ấm" if f0 < 120 else "ấm") if nam else ("trong trẻo" if f0 > 240 else "ngọt ấm")
            if nhip == "nhanh" and "truyền cảm" in cam: dung = "quảng cáo, giới thiệu sản phẩm, video ngắn mạng xã hội"
            elif "truyền cảm" in cam: dung = "đọc truyện, kể chuyện, sách nói, podcast"
            elif "điềm tĩnh" in cam: dung = "tin tức, thông báo, tổng đài, hướng dẫn"
            elif nhip == "chậm rãi": dung = "sách nói, thiền/thư giãn, bài giảng"
            else: dung = "thuyết minh video, e-learning, trợ lý ảo"
            style = vn[1].split("·")[2].strip() if vn and len(vn[1].split("·")) > 2 else ""
            mo_ta = (f"Giọng {'nam' if nam else 'nữ'} {am}, nhịp {nhip}, {cam}" + (f"; {style.lower()}" if style else "") +
                     f". Phù hợp: {dung}.")
            info.update({"ten_giong_moi": ten, "ma_zerotts": "cd_" + re.sub(r"[^a-z0-9]+", "_", khong_dau(ten)) + "_" + hashlib.md5(ma.encode()).hexdigest()[:4],
                         "mo_ta": mo_ta, "mien": mien, "gioi_tinh": "nam" if nam else "nữ", "do_tuoi": do_tuoi,
                         "dung_cho": dung,
                         "so_do": {"cao_do_trung_vi_hz": round(f0), "do_rong_cao_do_cent": round(fr_v), "toc_do_am_tiet_moi_giay": round(td_v, 2),
                                   "do_sang_hz": round(sang), "tuoi_uoc_doan": round(tuoi) if tuoi >= 0 else None},
                         "nguon": {"gioi_tinh": "VieNeu" if vn else ("cao độ (audeering đồng ý)" if gioi_chac and nam_p >= 0 else "cao độ — KHÔNG CHẮC (audeering nghiêng giới kia)" if nam_p >= 0 else "cao độ"),
                                   "mien": mien_nguon, "do_tuoi": "ƯỚC ĐOÁN — audeering age-gender (train trên giọng nước ngoài, có xu hướng đoán cao)" if tuoi >= 0 else "chưa có",
                                   "mo_ta": "đo trên cùng đoạn văn mẫu, so phân vị 707 giọng"}})
            json.dump(info, open(f"{D}/json/{ma}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        rows.append(info)
    json.dump(TM, open(TM_F, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    viet_html(rows)
    return rows


CSS = """:root{--bg:#f7f7f5;--fg:#1d1d1b;--mut:#6b6b66;--card:#fff;--line:#e4e4df;--acc:#2f6fed;--ok:#1f9d55;--warn:#c98a00}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--fg:#ececea;--mut:#9a9a94;--card:#1e1e1c;--line:#33332f;--acc:#7aa2ff;--ok:#4cc38a;--warn:#e0b341}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,Segoe UI,Roboto,sans-serif}
.wrap{max-width:1200px;margin:0 auto;padding:16px}h1{font-size:22px;margin:4px 0 12px}a{color:var(--acc);text-decoration:none}
.bar{height:10px;background:var(--line);border-radius:6px;overflow:hidden}.bar>div{height:100%;background:var(--ok)}
.stats{display:flex;gap:12px;flex-wrap:wrap;margin:10px 0 16px;color:var(--mut)}.stats b{color:var(--fg)}
.ctl{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px}.ctl input,.ctl select{padding:8px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--fg)}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top;font-size:14px}th{color:var(--mut);font-weight:600}
.tag{display:inline-block;padding:1px 8px;border-radius:99px;font-size:12px;border:1px solid var(--line)}
.s-đã_clone{color:var(--ok);border-color:var(--ok)}.s-đã_phân_tích{color:var(--acc);border-color:var(--acc)}.s-đã_tải,.s-chờ_tải{color:var(--mut)}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;margin-bottom:14px}
dl{display:grid;grid-template-columns:150px 1fr;gap:6px 12px;margin:0}dt{color:var(--mut)}audio{width:100%;margin:6px 0}
.note{color:var(--mut);font-size:13px}@media(max-width:700px){.hide-m{display:none}dl{grid-template-columns:1fr}}"""


def viet_html(rows):
    n = len(rows); c = {k: sum(r["trang_thai"] == k for r in rows) for k in ("chờ tải", "đã tải", "đã phân tích", "đã clone")}
    xong = c["đã phân tích"] + c["đã clone"]; now = time.strftime("%H:%M:%S %d/%m/%Y")
    tr = []
    for r in rows:
        ten = r.get("ten_giong_moi", "—"); link = f'<a href="giong/{r["ma_goc"]}.html">{html.escape(ten)}</a>' if "ten_giong_moi" in r else "—"
        tr.append(f'<tr data-g="{r.get("gioi_tinh","")}" data-m="{html.escape(r.get("mien",""))}" data-t="{html.escape(khong_dau(r["ten_giong_goc"]+" "+ten))}">'
                  f'<td>{html.escape(r["ten_giong_goc"])}</td><td>{link}</td><td>{r.get("gioi_tinh","")}</td><td>{html.escape(r.get("mien",""))}</td>'
                  f'<td class="hide-m">{r.get("do_tuoi","")}</td><td class="hide-m">{html.escape(r.get("mo_ta",""))}</td>'
                  f'<td><span class="tag s-{r["trang_thai"].replace(" ","_")}">{r["trang_thai"]}</span></td></tr>')
    page = f"""<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="60"><title>Giọng caudai</title><style>{CSS}</style></head><body><div class="wrap">
<h1>Clone giọng caudai → ZeroTTS</h1><div class="bar"><div style="width:{(c['đã clone']*0.5+xong*0.5)/max(n,1)*100:.1f}%"></div></div>
<div class="stats"><span>Tổng <b>{n}</b></span><span>Chờ tải <b>{c['chờ tải']}</b></span><span>Đã tải <b>{c['đã tải']}</b></span>
<span>Đã phân tích <b>{xong}</b></span><span>Đã clone <b>{c['đã clone']}</b></span><span>Cập nhật {now} (tự tải lại mỗi 60 s)</span></div>
<div class="ctl"><input id="q" placeholder="Tìm tên…" oninput="loc()"><select id="g" onchange="loc()"><option value="">Giới tính</option><option>nam</option><option>nữ</option></select>
<select id="m" onchange="loc()"><option value="">Miền</option><option>Bắc</option><option>Trung</option><option>Huế</option><option>Nam</option><option>chưa rõ</option></select></div>
<table><thead><tr><th>Tên gốc</th><th>Tên mới</th><th>Giới</th><th>Miền</th><th class="hide-m">Tuổi</th><th class="hide-m">Mô tả</th><th>Trạng thái</th></tr></thead>
<tbody id="tb">{''.join(tr)}</tbody></table>
<p class="note">Miền và độ tuổi là ƯỚC ĐOÁN bằng máy (xem trang từng giọng để biết nguồn và độ tin cậy). 16 giọng có nhãn sẵn từ VieNeu.</p></div>
<script>function bo(s){{return s.normalize('NFD').replace(/[\\u0300-\\u036f]/g,'').replace(/đ/g,'d').toLowerCase()}}
function loc(){{const q=bo(document.getElementById('q').value),g=document.getElementById('g').value,m=document.getElementById('m').value;
for(const r of document.getElementById('tb').rows){{r.style.display=(!q||r.dataset.t.includes(q))&&(!g||r.dataset.g===g)&&(!m||r.dataset.m.startsWith(m))?'':'none'}}}}</script></body></html>"""
    open(f"{D}/html/index.html", "w", encoding="utf-8").write(page)
    for r in rows:
        if "ten_giong_moi" not in r: continue
        ma = r["ma_goc"]; sd = r["so_do"]; ng = r["nguon"]
        prev = f"../../preview/{ma}.wav"; co_prev = os.path.exists(f"{D}/preview/{ma}.wav")
        pg = f"""<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
{'' if co_prev else '<meta http-equiv="refresh" content="60">'}<title>{html.escape(r['ten_giong_moi'])}</title><style>{CSS}</style></head><body><div class="wrap"><p><a href="../index.html">← Tất cả giọng</a></p>
<h1>{html.escape(r['ten_giong_moi'])}</h1><p class="note">Tên gốc: {html.escape(r['ten_giong_goc'])} · Mã ZeroTTS: <code>{r['ma_zerotts']}</code> · {r['trang_thai']}</p>
<div class="card"><dl><dt>Mô tả</dt><dd>{html.escape(r['mo_ta'])}</dd><dt>Giới tính</dt><dd>{r['gioi_tinh']}</dd><dt>Miền</dt><dd>{html.escape(r['mien'])}</dd>
<dt>Độ tuổi</dt><dd>{r['do_tuoi']}</dd><dt>Dùng cho</dt><dd>{html.escape(r['dung_cho'])}</dd></dl></div>
<div class="card"><b>Nghe thử</b>
<p class="note">Bản thu gốc (đoạn 1)</p><audio controls preload="none" src="../../raw/{ma}/1.wav.wav"></audio>
<p class="note">Bản thu gốc (đoạn 2)</p><audio controls preload="none" src="../../raw/{ma}/2.wav.wav"></audio>
<p class="note">Bản clone ZeroTTS</p>{'<audio controls preload="none" src="'+prev+'"></audio>' if co_prev else '<p>(chưa tạo — đang chờ clone)</p>'}</div>
<div class="card"><b>Số đo</b><dl><dt>Cao độ trung vị</dt><dd>{sd['cao_do_trung_vi_hz']} Hz</dd><dt>Độ rộng cao độ</dt><dd>{sd['do_rong_cao_do_cent']} cent</dd>
<dt>Tốc độ nói</dt><dd>{sd['toc_do_am_tiet_moi_giay']} âm tiết/giây</dd><dt>Độ sáng giọng</dt><dd>{sd['do_sang_hz']} Hz</dd>
<dt>Tuổi ước đoán</dt><dd>{sd['tuoi_uoc_doan'] if sd['tuoi_uoc_doan'] is not None else 'chưa có'}</dd></dl>
<p class="note">Nguồn: giới tính – {html.escape(ng['gioi_tinh'])}; miền – {html.escape(ng['mien'])}; tuổi – {html.escape(ng['do_tuoi'])}; mô tả – {html.escape(ng['mo_ta'])}.</p></div>
</div></body></html>"""
        open(f"{D}/html/giong/{ma}.html", "w", encoding="utf-8").write(pg)


if __name__ == "__main__":
    lap = int(sys.argv[sys.argv.index("--lap") + 1]) if "--lap" in sys.argv else 0
    while True:
        rows = lam(); print(time.strftime("%H:%M:%S"), "cập nhật", sum("ten_giong_moi" in r for r in rows), "giọng có thông tin", flush=True)
        if not lap: break
        time.sleep(lap)
