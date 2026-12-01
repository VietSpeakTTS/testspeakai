"""Sinh 500 truong hop CONG THUC (toan 200, ly 150, hoa 150) -> ca_cong_thuc.jsonl.

Moi truong hop: {"loai", "tho", "dung": [cach doc dung...], "id"}. Cach doc theo quy uoc lop hoc:
bien x "ích", y "i", m "em", n "en", s "ét"; nguyen to H "hát", O "o", S "ét", Na "na"...
Chay: .venv-tts/Scripts/python research/so_sanh_g2p/tao_ca_cong_thuc.py
"""
import json, pathlib, random, sys
sys.path.insert(0, "D:/phanmem/claude/LearningAI/shared")
from vietspeak.frontend.normalizer.number import read_int, BAC  # noqa: E402

R = random.Random(20261201)
D = pathlib.Path(__file__).resolve().parent
ca = []


def so(n):
    return read_int(n, BAC)


def them(loai, tho, *dung):
    ca.append({"loai": loai, "tho": tho, "dung": list(dung)})


B = {"a": "a", "b": "bê", "c": "xê", "x": "ích", "y": "i", "m": "em", "n": "en", "t": "tê", "k": "ca",
     "u": "u", "v": "vê", "z": "dét", "p": "pê"}

# ================================================================ TOAN (200)
for _ in range(30):                                       # ax + b = c
    a, b, c = R.randint(2, 15), R.randint(1, 30), R.randint(1, 60)
    v = R.choice("xyz")
    them("toan", f"Giải phương trình {a}{v} + {b} = {c}.",
         f"giải phương trình {so(a)} {B[v]} cộng {so(b)} bằng {so(c)}")
for _ in range(25):                                       # ax² + bx − c = 0
    a, b, c = R.randint(2, 9), R.randint(2, 20), R.randint(1, 30)
    dau = R.choice(["−", "-"])
    them("toan", f"Xét phương trình {a}x² + {b}x {dau} {c} = 0.",
         f"xét phương trình {so(a)} ích bình phương cộng {so(b)} ích trừ {so(c)} bằng không")
for _ in range(20):                                       # y = ax + b
    a, b = R.randint(2, 12), R.randint(1, 20)
    them("toan", f"Đồ thị hàm số y = {a}x + {b} là một đường thẳng.",
         f"đồ thị hàm số i bằng {so(a)} ích cộng {so(b)} là một đường thẳng")
for _ in range(15):                                       # x^n, x mũ
    nn = R.randint(4, 12)
    them("toan", f"Tính đạo hàm của x^{nn}.", f"tính đạo hàm của ích mũ {so(nn)}")
for _ in range(15):                                       # bat dang thuc
    a = R.randint(1, 50)
    op, doc = R.choice([("≥", "lớn hơn hoặc bằng"), ("≤", "nhỏ hơn hoặc bằng"), ("<", "nhỏ hơn"),
                        (">", "lớn hơn"), ("≠", "khác")])
    v = R.choice("xyab")
    them("toan", f"Điều kiện: {v} {op} {a}.", f"điều kiện {B[v]} {doc} {so(a)}")
for _ in range(10):                                       # so am
    a = R.randint(1, 20)
    them("toan", f"Nghiệm của phương trình là x = -{a}.", f"nghiệm của phương trình là ích bằng âm {so(a)}",
         f"nghiệm của phương trình là ích bằng trừ {so(a)}")
for _ in range(10):                                       # phan so trong cong thuc
    a, b = R.randint(1, 9), R.randint(2, 9)
    them("toan", f"Ta có x = {a}/{b}.", f"ta có ích bằng {so(a)} phần {so(b)}", f"ta có ích bằng {so(a)} trên {so(b)}")
CO_DINH_TOAN = [
    ("Phương trình bậc hai ax² + bx + c = 0 có nghiệm x = (-b ± √Δ)/2a, với Δ = b² − 4ac.",
     "phương trình bậc hai a ích bình phương cộng bê ích cộng xê bằng không có nghiệm ích bằng trừ bê cộng trừ căn đen ta tất cả chia hai a với đen ta bằng bê bình phương trừ bốn a xê",
     "phương trình bậc hai a nhân ích bình phương cộng bê ích cộng xê bằng không có nghiệm ích bằng trừ bê cộng trừ căn đen ta tất cả chia hai a với đen ta bằng bê bình phương trừ bốn a xê"),
    ("Định lý Pi-ta-go: a² + b² = c².", "định lý pi ta go a bình phương cộng bê bình phương bằng xê bình phương"),
    ("Diện tích hình tròn S = πr².", "diện tích hình tròn ét bằng pi rờ bình phương"),
    ("Chu vi hình tròn C = 2πR.", "chu vi hình tròn xê bằng hai pi rờ"),
    ("Hằng đẳng thức (a + b)² = a² + 2ab + b².",
     "hằng đẳng thức mở ngoặc a cộng bê đóng ngoặc bình phương bằng a bình phương cộng hai a bê cộng bê bình phương"),
    ("Hằng đẳng thức a² − b² = (a − b)(a + b).",
     "hằng đẳng thức a bình phương trừ bê bình phương bằng mở ngoặc a trừ bê đóng ngoặc mở ngoặc a cộng bê đóng ngoặc"),
    ("Ta có sin²x + cos²x = 1.", "ta có sin bình phương ích cộng cốt bình phương ích bằng một"),
    ("Biết sin x = 0,5.", "biết sin ích bằng không phẩy năm"),
    ("Giải phương trình cos x = 1.", "giải phương trình cốt ích bằng một"),
    ("Tính tan x khi x = 45°.", "tính tang ích khi ích bằng bốn mươi lăm độ"),
    ("Ta có log2 8 = 3.", "ta có lốc cơ số hai của tám bằng ba"),
    ("Cho hàm số f(x) = 2x + 1.", "cho hàm số ép của ích bằng hai ích cộng một"),
    ("Đạo hàm f'(x) = 3x² − 2x.", "đạo hàm ép phẩy của ích bằng ba ích bình phương trừ hai ích"),
    ("Ta có |x| = 5.", "ta có giá trị tuyệt đối của ích bằng năm"),
    ("Tính 5! = 120.", "tính năm giai thừa bằng một trăm hai mươi"),
    ("Theo Vi-ét: x₁ + x₂ = -b/a.", "theo vi ét ích một cộng ích hai bằng trừ bê trên a"),
    ("Và x₁.x₂ = c/a.", "và ích một nhân ích hai bằng xê trên a"),
    ("Trung bình cộng m = (a + b)/2.", "trung bình cộng em bằng a cộng bê tất cả chia hai"),
    ("Ta có α + β = 90°.", "ta có an pha cộng bê ta bằng chín mươi độ"),
    ("Biết π ≈ 3,14.", "biết pi xấp xỉ ba phẩy mười bốn", "biết pi xấp xỉ ba phẩy một bốn"),
    ("Khi x → 0 thì sin x/x → 1.", "khi ích tiến tới không thì sin ích trên ích tiến tới một"),
    ("Thể tích hình cầu V = 4/3πr³.", "thể tích hình cầu vê bằng bốn phần ba pi rờ lập phương"),
    ("Cho a ∥ b và c ⊥ a.", "cho a song song với bê và xê vuông góc với a"),
    ("Với mọi x ∈ R.", "với mọi ích thuộc rờ"),
    ("Ta có √x ≥ 0.", "ta có căn ích lớn hơn hoặc bằng không"),
    ("Điều kiện √(x − 1) có nghĩa là x ≥ 1.", "điều kiện căn của ích trừ một có nghĩa là ích lớn hơn hoặc bằng một"),
    ("Tính 2^x = 16.", "tính hai mũ ích bằng mười sáu"),
    ("Xác suất P(A) = 0,25.", "xác suất pê của a bằng không phẩy hai mươi lăm", "xác suất pê của a bằng không phẩy hai năm"),
    ("Ta có y = x³ − 3x.", "ta có i bằng ích lập phương trừ ba ích"),
    ("Hệ phương trình 2x + 3y = 7 và x − y = 1.",
     "hệ phương trình hai ích cộng ba i bằng bảy và ích trừ i bằng một"),
    ("Biểu thức A = x² + 2x + 1.", "biểu thức a bằng ích bình phương cộng hai ích cộng một"),
    ("Ta có e ≈ 2,718.", "ta có e xấp xỉ hai phẩy bảy trăm mười tám", "ta có e xấp xỉ hai phẩy bảy một tám"),
    ("Nếu a > b thì a + c > b + c.", "nếu a lớn hơn bê thì a cộng xê lớn hơn bê cộng xê"),
    ("Ta có a ≠ 0.", "ta có a khác không"),
    ("Tính 3a + 2b khi a = 1, b = 2.", "tính ba a cộng hai bê khi a bằng một bê bằng hai"),
    ("Đường thẳng d: y = -2x + 3.", "đường thẳng đê i bằng trừ hai ích cộng ba"),
    ("Cấp số cộng un = u1 + (n − 1)d.",
     "cấp số cộng u en bằng u một cộng mở ngoặc en trừ một đóng ngoặc đê"),
    ("Ta có n! = n(n − 1)!.", "ta có en giai thừa bằng en mở ngoặc en trừ một đóng ngoặc giai thừa"),
    ("Chứng minh x² ≥ 0 với mọi x.", "chứng minh ích bình phương lớn hơn hoặc bằng không với mọi ích"),
    ("Giải 4x − 8 = 0 được x = 2.", "giải bốn ích trừ tám bằng không được ích bằng hai"),
]
for x in CO_DINH_TOAN:
    them("toan", *x)
for _ in range(200 - sum(c["loai"] == "toan" for c in ca)):     # bu cho du 200: phep tinh tong quat
    a, b = R.randint(2, 9), R.randint(2, 9)
    v, w = R.sample("abxy", 2)
    them("toan", f"Rút gọn {a}{v} + {b}{w} − {v}.", f"rút gọn {so(a)} {B[v]} cộng {so(b)} {B[w]} trừ {B[v]}")

# ================================================================ LY (150)
DVL = [("m/s", "mét trên giây"), ("km/h", "ki lô mét trên giờ"), ("m/s²", "mét trên giây bình phương"),
       ("N", "niu tơn"), ("J", "jun"), ("W", "oát"), ("kW", "ki lô oát"), ("V", "vôn"), ("A", "am pe"),
       ("Ω", "ôm"), ("Pa", "pát xcan"), ("Hz", "héc"), ("kg/m³", "ki lô gam trên mét khối"),
       ("N/m", "niu tơn trên mét"), ("J/kg.K", "jun trên ki lô gam ken vin"), ("N/kg", "niu tơn trên ki lô gam"),
       ("kJ", "ki lô jun"), ("mA", "mi li am pe"), ("kΩ", "ki lô ôm"), ("C", "cu lông"), ("T", "tét la"),
       ("kWh", "ki lô oát giờ"), ("N.m", "niu tơn mét"), ("m³/s", "mét khối trên giây")]
DAI = [("F", "ép"), ("P", "pê"), ("v", "vê"), ("a", "a"), ("U", "u"), ("I", "i"), ("R", "rờ"), ("A", "a"),
       ("Q", "quy"), ("f", "ép"), ("p", "pê"), ("q", "quy"), ("B", "bê"), ("k", "ca"), ("W", "vê kép")]
for _ in range(80):
    d, dd = R.choice(DAI)
    u, ud = R.choice(DVL)
    g = R.choice([str(R.randint(2, 500)), f"{R.randint(1, 99)},{R.randint(1, 9)}"])
    gd = " phẩy ".join(so(int(x)) for x in g.split(","))
    them("ly", f"Ta tính được {d} = {g} {u}.", f"ta tính được {dd} bằng {gd} {ud}")
CO_DINH_LY = [
    ("Lực tác dụng lên vật được tính theo công thức F = m.a. Với m = 2 kg và a = 3 m/s² thì F = 6 N.",
     "lực tác dụng lên vật được tính theo công thức ép bằng em nhân a với em bằng hai ki lô gam và a bằng ba mét trên giây bình phương thì ép bằng sáu niu tơn"),
    ("Vận tốc v = s/t.", "vận tốc vê bằng ét trên tê"),
    ("Công suất P = A/t.", "công suất pê bằng a trên tê"),
    ("Định luật Ôm: I = U/R.", "định luật ôm i bằng u trên rờ"),
    ("Công suất điện P = U.I.", "công suất điện pê bằng u nhân i"),
    ("Thế năng W = mgh.", "thế năng vê kép bằng em giê hát"),
    ("Động lượng p = mv.", "động lượng pê bằng em vê"),
    ("Năng lượng E = mc².", "năng lượng e bằng em xê bình phương"),
    ("Nhiệt lượng Q = I²Rt.", "nhiệt lượng quy bằng i bình phương rờ tê"),
    ("Chuyển động đều: v = v0 + at.", "chuyển động đều vê bằng vê không cộng a tê"),
    ("Quãng đường s = v0t + at²/2.", "quãng đường ét bằng vê không tê cộng a tê bình phương trên hai"),
    ("Gia tốc trọng trường g = 9,8 m/s².", "gia tốc trọng trường giê bằng chín phẩy tám mét trên giây bình phương"),
    ("Chu kì con lắc T = 2π√(l/g).", "chu kì con lắc tê bằng hai pi căn của lờ trên giê"),
    ("Bước sóng λ = v/f.", "bước sóng lam đa bằng vê trên ép"),
    ("Chiết suất n = c/v.", "chiết suất en bằng xê trên vê"),
    ("Khối lượng riêng D = m/V.", "khối lượng riêng đê bằng em trên vê"),
    ("Áp suất p = F/S.", "áp suất pê bằng ép trên ét"),
    ("Nhiệt lượng Q = mcΔt.", "nhiệt lượng quy bằng em xê đen ta tê"),
    ("Lực kéo bằng 6 N.", "lực kéo bằng sáu niu tơn"),
    ("Vật nặng 5 kg chuyển động với gia tốc 2 m/s².",
     "vật nặng năm ki lô gam chuyển động với gia tốc hai mét trên giây bình phương"),
    ("Điện trở R = 10 Ω.", "điện trở rờ bằng mười ôm"),
    ("Hiệu điện thế giữa hai đầu là 12 V.", "hiệu điện thế giữa hai đầu là mười hai vôn"),
    ("Dòng điện có cường độ 0,5 A.", "dòng điện có cường độ không phẩy năm am pe"),
    ("Áp suất khí quyển khoảng 101325 Pa.",
     "áp suất khí quyển khoảng một trăm linh một nghìn ba trăm hai mươi lăm pát xcan",
     "áp suất khí quyển khoảng một trăm lẻ một nghìn ba trăm hai mươi lăm pát xcan",
     "áp suất khí quyển khoảng một trăm linh một ngàn ba trăm hai mươi lăm pát xcan"),
    ("Nhiệt dung riêng của nước là 4200 J/kg.K.",
     "nhiệt dung riêng của nước là bốn nghìn hai trăm jun trên ki lô gam ken vin",
     "nhiệt dung riêng của nước là bốn ngàn hai trăm jun trên ki lô gam ken vin"),
    ("Khối lượng riêng của nước là 1000 kg/m³.",
     "khối lượng riêng của nước là một nghìn ki lô gam trên mét khối",
     "khối lượng riêng của nước là một ngàn ki lô gam trên mét khối"),
    ("Ô tô chạy với vận tốc 72 km/h.", "ô tô chạy với vận tốc bảy mươi hai ki lô mét trên giờ"),
    ("Tần số dòng điện là 50 Hz.", "tần số dòng điện là năm mươi héc"),
    ("Bóng đèn có công suất 100 W.", "bóng đèn có công suất một trăm oát"),
    ("Cảm ứng từ B = 0,2 T.", "cảm ứng từ bê bằng không phẩy hai tét la"),
    ("Điện tích q = 2 C.", "điện tích quy bằng hai cu lông"),
    ("Độ cứng lò xo k = 100 N/m.", "độ cứng lò xo ca bằng một trăm niu tơn trên mét"),
    ("Công A = F.s.", "công a bằng ép nhân ét"),
    ("Trọng lượng P = 10m.", "trọng lượng pê bằng mười em"),
    ("Động năng bằng 200 J.", "động năng bằng hai trăm jun"),
    ("Mỗi tháng nhà dùng 150 kWh điện.", "mỗi tháng nhà dùng một trăm năm mươi ki lô oát giờ điện"),
    ("Mô-men lực M = F.d.", "mô men lực em bằng ép nhân đê"),
    ("Vận tốc ánh sáng c = 3 × 10^8 m/s.", "vận tốc ánh sáng xê bằng ba nhân mười mũ tám mét trên giây"),
    ("Thời gian t = 2 s.", "thời gian tê bằng hai giây"),
    ("Quãng đường s = 100 m.", "quãng đường ét bằng một trăm mét"),
]
for x in CO_DINH_LY:
    them("ly", *x)
for _ in range(150 - sum(c["loai"] == "ly" for c in ca)):
    d, dd = R.choice(DAI)
    u, ud = R.choice(DVL)
    g = R.randint(2, 900)
    them("ly", f"Kết quả: {d} = {g} {u}.", f"kết quả {dd} bằng {so(g)} {ud}")

# ================================================================ HOA (150)
CT = {"H2O": "hát hai o", "CO2": "xê o hai", "O2": "o hai", "H2": "hát hai", "N2": "en hai",
      "NaCl": "na xê lờ", "HCl": "hát xê lờ", "H2SO4": "hát hai ét o bốn", "HNO3": "hát en o ba",
      "NaOH": "na o hát", "KOH": "ca o hát", "Ca(OH)2": "ca o hát hai lần", "CaCO3": "ca xê o ba",
      "Fe2O3": "ép e hai o ba", "Fe3O4": "ép e ba o bốn", "CuSO4": "xê u ét o bốn", "AgNO3": "a giê en o ba",
      "BaCl2": "ba xê lờ hai", "Al2O3": "a lờ hai o ba", "CH4": "xê hát bốn", "C2H5OH": "xê hai hát năm o hát",
      "CH3COOH": "xê hát ba xê o o hát", "NH3": "en hát ba", "SO2": "ét o hai", "SO3": "ét o ba",
      "NO2": "en o hai", "KMnO4": "ca em en o bốn", "MgO": "em giê o", "ZnO": "dét en o",
      "FeCl3": "ép e xê lờ ba", "FeCl2": "ép e xê lờ hai", "Na2CO3": "na hai xê o ba",
      "NaHCO3": "na hát xê o ba", "Al(OH)3": "a lờ o hát ba lần", "Fe(OH)3": "ép e o hát ba lần",
      "C6H12O6": "xê sáu hát mười hai o sáu", "CuO": "xê u o", "P2O5": "pê hai o năm", "K2SO4": "ca hai ét o bốn",
      "MgSO4": "em giê ét o bốn", "H3PO4": "hát ba pê o bốn", "Cl2": "xê lờ hai", "CaO": "ca o",
      "NH4Cl": "en hát bốn xê lờ", "ZnSO4": "dét en ét o bốn", "Cu(OH)2": "xê u o hát hai lần",
      "Na2SO4": "na hai ét o bốn", "FeSO4": "ép e ét o bốn", "BaSO4": "ba ét o bốn", "AgCl": "a giê xê lờ",
      "Fe": "ép e", "Zn": "dét en", "Cu": "xê u", "Mg": "em giê", "Al": "a lờ", "Na": "na", "CO": "xê o"}
MAU_CT = [("Công thức hóa học của chất này là {f}.", "công thức hóa học của chất này là {d}"),
          ("Phân tử {f} gồm nhiều nguyên tử.", "phân tử {d} gồm nhiều nguyên tử"),
          ("Cho {f} vào ống nghiệm.", "cho {d} vào ống nghiệm"),
          ("Dung dịch {f} có tính chất gì?", "dung dịch {d} có tính chất gì")]
NHIEU = [k for k in CT if sum(c.isupper() for c in k) >= 2 or any(c.isdigit() for c in k)]
for f in NHIEU:                                            # moi cong thuc 1 cau (51)
    t, d = R.choice(MAU_CT)
    them("hoa", t.format(f=f), d.format(d=CT[f]))
PT = [("2H2 + O2 → 2H2O", "hai hát hai cộng o hai tạo thành hai hát hai o"),
      ("CaCO3 → CaO + CO2", "ca xê o ba tạo thành ca o cộng xê o hai"),
      ("Fe + 2HCl → FeCl2 + H2", "ép e cộng hai hát xê lờ tạo thành ép e xê lờ hai cộng hát hai"),
      ("NaOH + HCl → NaCl + H2O", "na o hát cộng hát xê lờ tạo thành na xê lờ cộng hát hai o"),
      ("Zn + H2SO4 → ZnSO4 + H2↑", "dét en cộng hát hai ét o bốn tạo thành dét en ét o bốn cộng hát hai"),
      ("CuSO4 + 2NaOH → Cu(OH)2↓ + Na2SO4",
       "xê u ét o bốn cộng hai na o hát tạo thành xê u o hát hai lần cộng na hai ét o bốn"),
      ("N2 + 3H2 ⇌ 2NH3", "en hai cộng ba hát hai thuận nghịch hai en hát ba"),
      ("CH4 + 2O2 → CO2 + 2H2O", "xê hát bốn cộng hai o hai tạo thành xê o hai cộng hai hát hai o"),
      ("2NaOH + H2SO4 → Na2SO4 + 2H2O", "hai na o hát cộng hát hai ét o bốn tạo thành na hai ét o bốn cộng hai hát hai o"),
      ("Mg + 2HCl → MgCl2 + H2", "em giê cộng hai hát xê lờ tạo thành em giê xê lờ hai cộng hát hai"),
      ("4Al + 3O2 → 2Al2O3", "bốn a lờ cộng ba o hai tạo thành hai a lờ hai o ba"),
      ("3Fe + 2O2 → Fe3O4", "ba ép e cộng hai o hai tạo thành ép e ba o bốn"),
      ("BaCl2 + H2SO4 → BaSO4↓ + 2HCl",
       "ba xê lờ hai cộng hát hai ét o bốn tạo thành ba ét o bốn cộng hai hát xê lờ"),
      ("AgNO3 + NaCl → AgCl↓ + NaNO3",
       "a giê en o ba cộng na xê lờ tạo thành a giê xê lờ cộng na en o ba"),
      ("CaO + H2O → Ca(OH)2", "ca o cộng hát hai o tạo thành ca o hát hai lần"),
      ("C2H5OH + 3O2 → 2CO2 + 3H2O",
       "xê hai hát năm o hát cộng ba o hai tạo thành hai xê o hai cộng ba hát hai o"),
      ("Fe2O3 + 3CO → 2Fe + 3CO2", "ép e hai o ba cộng ba xê o tạo thành hai ép e cộng ba xê o hai"),
      ("SO2 + H2O ⇌ H2SO3", "ét o hai cộng hát hai o thuận nghịch hát hai ét o ba"),
      ("2KMnO4 → K2MnO4 + MnO2 + O2",
       "hai ca em en o bốn tạo thành ca hai em en o bốn cộng em en o hai cộng o hai"),
      ("Cu + 2AgNO3 → Cu(NO3)2 + 2Ag",
       "xê u cộng hai a giê en o ba tạo thành xê u en o ba hai lần cộng hai a giê")]
MAU_PT = [("Phương trình phản ứng: {f}.", "phương trình phản ứng {d}"),
          ("Ta có {f}.", "ta có {d}"),
          ("Phản ứng xảy ra như sau: {f}.", "phản ứng xảy ra như sau {d}")]
for f, d in PT:                                            # moi phuong trinh 3 mau cau (60)
    for t, dd in MAU_PT:
        them("hoa", t.format(f=f), dd.format(d=d))
CO_DINH_HOA = [
    ("Phản ứng trung hòa: 2NaOH + H2SO4 → Na2SO4 + 2H2O. Natri hiđroxit tác dụng với axit sunfuric tạo muối và nước.",
     "phản ứng trung hòa hai na o hát cộng hát hai ét o bốn tạo thành na hai ét o bốn cộng hai hát hai o natri hiđroxit tác dụng với axit sunfuric tạo muối và nước"),
    ("Khí CO2 gây hiệu ứng nhà kính.", "khí xê o hai gây hiệu ứng nhà kính"),
    ("Nước có công thức H2O.", "nước có công thức hát hai o"),
    ("Ion Fe3+ có màu vàng nâu.", "i on ép e ba cộng có màu vàng nâu", "ion ép e ba cộng có màu vàng nâu"),
    ("Ion Cu2+ có màu xanh.", "i on xê u hai cộng có màu xanh", "ion xê u hai cộng có màu xanh"),
    ("Ion OH- làm quỳ tím hóa xanh.", "i on o hát trừ làm quỳ tím hóa xanh", "ion o hát trừ làm quỳ tím hóa xanh"),
    ("Ion SO4²⁻ tạo kết tủa với Ba²⁺.", "i on ét o bốn hai trừ tạo kết tủa với ba hai cộng",
     "ion ét o bốn hai trừ tạo kết tủa với ba hai cộng"),
    ("Tinh thể CuSO4.5H2O có màu xanh lam.", "tinh thể xê u ét o bốn ngậm năm hát hai o có màu xanh lam"),
    ("Nước muối sinh lý là dung dịch NaCl 0,9%.", "nước muối sinh lý là dung dịch na xê lờ không phẩy chín phần trăm"),
    ("Đốt cháy CH4 sinh ra CO2 và H2O.", "đốt cháy xê hát bốn sinh ra xê o hai và hát hai o"),
    ("Khí CO rất độc.", "khí xê o rất độc"),
    ("Axit H₂SO₄ đặc có tính háo nước.", "axit hát hai ét o bốn đặc có tính háo nước"),
    ("Trong phân tử C6H12O6 có 6 nguyên tử cacbon.",
     "trong phân tử xê sáu hát mười hai o sáu có sáu nguyên tử cacbon"),
    ("Khối lượng mol của H2O là 18 g/mol.", "khối lượng mol của hát hai o là mười tám gam trên mol"),
    ("Cho 5,6 g Fe tác dụng với HCl.", "cho năm phẩy sáu gam ép e tác dụng với hát xê lờ"),
    ("Na là kim loại kiềm.", "na là kim loại kiềm"),
    ("Fe bị gỉ trong không khí ẩm.", "ép e bị gỉ trong không khí ẩm"),
    # doi chung: VAN BAN THUONG khong duoc bi doc thanh hoa hoc / toan
    ("Lớp 12A1 có 40 học sinh.", "lớp mười hai a một có bốn mươi học sinh"),
    ("Na là loại quả ngọt.", "na là loại quả ngọt"),
    ("Ba mẹ đi làm.", "ba mẹ đi làm"),
    ("Y tế cơ sở rất quan trọng.", "y tế cơ sở rất quan trọng"),
]
for x in CO_DINH_HOA:
    them("hoa", *x)
while sum(c["loai"] == "hoa" for c in ca) < 150:
    f = R.choice(NHIEU)
    them("hoa", f"Khối lượng mol của {f} là bao nhiêu?", f"khối lượng mol của {CT[f]} là bao nhiêu")

for i, c in enumerate(ca):
    c["id"] = i
with open(D / "ca_cong_thuc.jsonl", "w", encoding="utf-8") as f:
    for c in ca:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
import collections
print(len(ca), collections.Counter(c["loai"] for c in ca))
