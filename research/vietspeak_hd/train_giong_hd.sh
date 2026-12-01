#!/bin/sh
# Train một giọng "VietSpeak-HD + flow" — gộp bước 1–5 của QUY_TRINH.md (máy nhà), rồi đóng gói cho bước 6 (Vocos, GPU thuê).
#   sh research/vietspeak_hd/train_giong_hd.sh <ma_giong>        (dữ liệu: data/<ma_giong>/raw/*.wav + *.txt, >= ~1500 câu)
# Chạy lại được: bước nào đã có kết quả thì bỏ qua. Log: data/<ma_giong>/hd_<bước>.log
set -e
G=$1; [ -n "$G" ] || { echo "Cách dùng: sh research/vietspeak_hd/train_giong_hd.sh <ma_giong>"; exit 1; }
P=/d/phanmem/claude/doctiengviet; D=$P/data/$G; TT="$P/.venv-tts/Scripts/python"; R=$P/research
export PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore
cd $P; t0=$(date +%s); buoc() { echo "[$(( ($(date +%s)-t0)/60 )) phút] $*"; }

# 1) Khung VietSpeak: đặc trưng, MFA song song, nhãn độ dài, G2 riêng, G1.dur (+ đầu LPCNet)
sh $R/vietspeak_nhanh/train_giong_nhanh.sh $G > $D/hd_1_khung.log 2>&1 || { echo "Bước 1 lỗi — xem $D/hd_1_khung.log"; exit 1; }
[ -f $D/ckpt_lpcnet_gpu.pt ] && [ -f $D/ckpt_v1/g2.pt ] || { echo "Bước 1 thiếu ckpt — xem $D/hd_1_khung.log"; exit 1; }
buoc "1) khung VietSpeak xong ($(ls $D/lpcnet | wc -l) câu)"

# 2) + 3) SONG SONG: 2 bộ sinh ngữ điệu flow (GPU) cùng lúc với trích phổ mel 24 kHz (CPU)
pids=""
if [ ! -f $D/prosody_st/dur_flow.pt ]; then
  $TT -u $R/moss_vietspeak/prosody_flow.py data/$G --stress --out prosody_st --only dur_flow --steps 6000 > $D/hd_2_dur_flow.log 2>&1 & pids="$pids $!"; fi
if [ ! -f $D/prosody_st/f0_flow.pt ]; then
  $TT -u $R/moss_vietspeak/prosody_flow.py data/$G --stress --out prosody_st --only f0_flow --steps 12000 > $D/hd_2_f0_flow.log 2>&1 & pids="$pids $!"; fi
$TT $R/vietspeak_hd/chuan_bi.py data/$G -n 8 > $D/hd_3_mel.log 2>&1 || { echo "Bước 3 lỗi — xem $D/hd_3_mel.log"; exit 1; }
buoc "3) phổ mel: $(ls $D/hd | wc -l) câu"
for p in $pids; do wait $p || { echo "Bước 2 (flow) lỗi — xem $D/hd_2_*.log"; exit 1; }; done
[ -f $D/prosody_st/dur_flow.pt ] && [ -f $D/prosody_st/f0_flow.pt ] || { echo "Bước 2 thiếu flow"; exit 1; }
buoc "2) ngữ điệu flow xong"

# 4) + 5) MelHead CÓ nhánh F0 (F0 thật 70% / G2 30%) — ghi luôn GTA (từ chính MelHead này + F0 thật) cho Vocos
if [ ! -f $D/ckpt_hd/mel_head_f0.pt ]; then
  $TT -u $R/vietspeak_hd/train_mel.py data/$G --bb data/$G/ckpt_lpcnet_gpu.pt --f0 --epochs 40 > $D/hd_5_melhead.log 2>&1 || { echo "Bước 5 lỗi — xem $D/hd_5_melhead.log"; exit 1; }
fi
buoc "5) $(grep -a 'XONG' $D/hd_5_melhead.log | tail -1)"

# 5b) GAN chống thều thào / kéo lê (D-026, L-036): tinh chỉnh từ mel_head_f0.pt, 2000 bước (~3 phút GPU nhà),
#     lưu mốc mỗi 500 bước. TỰ CHỌN mốc có "tỉ lệ chi tiết" gần 1,075 nhất (khoảng 1,05–1,10 = nét như thật,
#     dưới 1,0 = quá gắt). Không có mốc nào trong khoảng thì lấy bước 1000 (mốc đã kiểm chứng với Ngọc Huyền).
if [ ! -f $D/ckpt_hd/mel_head_f0_gan.pt ]; then
  $TT -u $R/vietspeak_hd/train_mel_gan.py data/$G --steps 2000 > $D/hd_5b_gan.log 2>&1 || { echo "Bước 5b lỗi — xem $D/hd_5b_gan.log"; exit 1; }
  CHON=$($TT - "$D/ckpt_hd" <<'PYEOF'
import pathlib, re, sys
ms = []
for f in pathlib.Path(sys.argv[1]).glob("mel_head_f0_gan_s*_l1*_net*.pt"):
    m = re.search(r"_s(\d+)_l1([\d.]+)_net([\d.]+)\.pt$", f.name)
    if m: ms.append((int(m.group(1)), float(m.group(3)), f.name))
tot = [x for x in ms if 1.05 <= x[1] <= 1.10]
c = min(tot, key=lambda x: (abs(x[1] - 1.075), -x[0])) if tot else next((x for x in ms if x[0] == 1000), max(ms) if ms else None)
print(c[2] if c else "")
PYEOF
)
  [ -n "$CHON" ] || { echo "Bước 5b không có mốc — xem $D/hd_5b_gan.log"; exit 1; }
  cp "$D/ckpt_hd/$CHON" "$D/ckpt_hd/mel_head_f0_gan.pt"
  echo "$CHON" > $D/ckpt_hd/mel_head_f0_gan_chon.txt
fi
buoc "5b) GAN: dùng $(cat $D/ckpt_hd/mel_head_f0_gan_chon.txt 2>/dev/null || echo mel_head_f0_gan.pt)"

# Nghe thử ngay với Vocos GỐC (chưa tinh chỉnh) — kiểm tra cả chuỗi chạy đúng (MelHead-GAN, mặc định của synth_hd)
$TT $R/vietspeak_hd/synth_hd.py data/$G --flow data/$G/prosody_st \
    "Xin chào, đây là giọng đọc VietSpeak HD. Hôm nay trời rất đẹp, chúng ta cùng đọc truyện nhé!" -o $D/ckpt_hd/thu_vocos_goc.wav > $D/hd_thu.log 2>&1
buoc "nghe thử: $(tail -1 $D/hd_thu.log)"

# 6) Đóng gói cho GPU thuê (tinh chỉnh Vocos) — xem research/vietspeak_hd/README_CLOUD.md
sh $R/vietspeak_hd/dong_goi.sh $G | tail -1
echo "XONG bước 1–5b (MelHead-GAN). Bước 6: mang gói lên GPU thuê, train Vocos, chép vocos_hd_best.pt vào data/$G/ckpt_hd/ rồi đọc:"
echo "  .venv-tts\\Scripts\\python research\\vietspeak_hd\\synth_hd.py data\\$G --flow data\\$G\\prosody_st --vocos data\\$G\\ckpt_hd\\vocos_hd_best.pt --file truyen.txt -o ra.wav"
