#!/bin/sh
# Chuỗi tự chạy sau khi phân tích 707 giọng xong: vùng miền -> tuổi -> cài giọng ZeroTTS + nghe thử. Log: data/caudai/chuoi.log
P=/d/phanmem/claude/doctiengviet; cd $P; export PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore
until grep -q PHAN_TICH_XONG data/caudai/phan_tich.log 2>/dev/null; do sleep 30; done; echo "[$(date +%H:%M)] phân tích xong: $(ls data/caudai/feat | wc -l)"
.venv-tts/Scripts/python research/caudai/train_vung.py > data/caudai/train_vung.log 2>&1; echo "[$(date +%H:%M)] miền: $(grep 'ĐỘ CHÍNH XÁC' data/caudai/train_vung.log)"
.venv-tts/Scripts/python research/caudai/phan_tich.py --tuoi > data/caudai/tuoi.log 2>&1; echo "[$(date +%H:%M)] tuổi: $(tail -1 data/caudai/tuoi.log)"
.venv-tts/Scripts/python research/caudai/lam_trang.py > /dev/null 2>&1
.venv-zerotts/Scripts/python research/caudai/cai_giong.py > data/caudai/cai_giong.log 2>&1; echo "[$(date +%H:%M)] $(tail -1 data/caudai/cai_giong.log)"
.venv-tts/Scripts/python research/caudai/lam_trang.py > /dev/null 2>&1; echo CHUOI_XONG
