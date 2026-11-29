"""Ghi lại meta.json của giọng caudai trong ZeroTTS theo JSON cuối cùng (sau khi đổi ngưỡng tuổi/giới)."""
import glob, json, os
D = "D:/phanmem/claude/doctiengviet/data/caudai"; n = 0
for jf in glob.glob(f"{D}/json/*.json"):
    j = json.load(open(jf, encoding="utf-8"))
    for m in ["D:/models/zerotts", "D:/models/zerotts_w4", "D:/models/zerotts_w8"]:
        f = f"{m}/voices/{j['ma_zerotts']}/meta.json"
        if not os.path.exists(f): continue
        meta = json.load(open(f, encoding="ascii"))
        meta.update(display_name=j["ten_giong_moi"], gender=j["gioi_tinh"], description=j["mo_ta"], tags=[j["gioi_tinh"], j["mien"], j["do_tuoi"]])
        json.dump(meta, open(f, "w", encoding="ascii"), ensure_ascii=True, indent=2); n += 1
print("cập nhật", n, "meta.json")
