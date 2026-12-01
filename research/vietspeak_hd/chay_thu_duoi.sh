#!/bin/sh
cd /d/phanmem/claude/doctiengviet; export PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore
for c in K E1 E2 E3; do .venv-tts/Scripts/python -u research/vietspeak_hd/thu_duoi.py --chay $c --steps 1000 > research/vietspeak_hd/thu_duoi_$c.log 2>&1; done
echo XONG_HET > research/vietspeak_hd/thu_duoi_xong.txt
