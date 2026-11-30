#!/bin/sh
# Đóng gói dữ liệu + script để tinh chỉnh Vocos trên GPU thuê.
#   sh research/vietspeak_hd/dong_goi.sh ngochuyen      -> D:/phanmem/claude/vietspeak_hd_cloud_<giọng>.tar
# Gói gồm: hd/*.npz (mel thật + mel GTA + sóng 24 kHz), train_vocos.py, requirements_cloud.txt, README_CLOUD.md
set -e
G=$1; P=/d/phanmem/claude/doctiengviet; R=$P/research/vietspeak_hd; OUT=/d/phanmem/claude/vietspeak_hd_cloud_$G.tar
n=$(ls $P/data/$G/hd/*.npz | wc -l)
PW=$(cygpath -m $P)   # Python Windows không hiểu /d/...
python_ok=$($P/.venv-tts/Scripts/python -c "import numpy as np,glob; fs=glob.glob('$PW/data/$G/hd/*.npz'); print(sum('gta' in np.load(f).files for f in fs))")
[ "$python_ok" -eq "$n" ] || { echo "Chưa đủ GTA ($python_ok/$n) — chạy train_mel.py trước"; exit 1; }
T=$(mktemp -d); mkdir -p $T/vietspeak_hd; cp -r $P/data/$G/hd $T/vietspeak_hd/hd
cp $R/train_vocos.py $R/requirements_cloud.txt $R/README_CLOUD.md $T/vietspeak_hd/
tar -cf $OUT -C $T vietspeak_hd; rm -rf $T
echo "Đã đóng gói $n câu -> $OUT ($(du -h $OUT | cut -f1))"
