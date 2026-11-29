#!/bin/sh
# Train 1 giọng VietSpeak gốc NHANH: prepare song song -> corpus -> MFA song song -> nhãn -> dataset song song -> train GPU theo lô.
#   sh research/vietspeak_nhanh/train_giong_nhanh.sh <ma_giong>      (dữ liệu: data/<ma_giong>/raw/*.wav + *.txt)
# Chạy lại được: bước nào xong thì bỏ qua. Người dùng cho phép chạy lpcnet_demo.exe/lpcnet.dll của LearningAI (2026-11-29).
G=$1; P=/d/phanmem/claude/doctiengviet; LA=/d/phanmem/claude/LearningAI; D=$P/data/$G; N=${N:-12}
ZT="$P/.venv-zerotts/Scripts/python"; TT="$P/.venv-tts/Scripts/python"; SS=$P/research/vietspeak_nhanh/song_song.py
export PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore; TD=$LA/data/mfa_tudien.txt
t0=$(date +%s); buoc() { echo "[$(( ($(date +%s)-t0)/60 )) phút] $*"; }
$ZT $SS prepare $D/raw $D/vs_feats -n $N | tail -1; buoc "1) đặc trưng: $(ls $D/vs_feats | wc -l) câu"
if [ ! -d $D/mfa_corpus ]; then
  cp $TD $D/mfa_tudien_goc_bak.txt
  (cd $LA && $ZT training/align/dung_corpus_mfa.py --feats $D/vs_feats --wavs $D/raw --ra $D/mfa_corpus > $D/corpus.log 2>&1)
  cat $TD $P/data/v2/mfa_tudien_v2.txt | sort -u > $D/mfa_tudien.txt; cp $D/mfa_tudien_goc_bak.txt $TD   # trả từ điển gốc cho LearningAI
fi
buoc "2) corpus MFA: $(ls $D/mfa_corpus | wc -l) file"
[ -d $D/mfa_tg ] || $ZT $SS mfa $(cygpath -w $D/mfa_corpus) $(cygpath -m $D/mfa_tudien.txt) "D:/phanmem/claude/doctiengviet/data/nho_ngot_ngao/mfa_model.zip" $(cygpath -w $D/mfa_tg) -n $N | tail -2; [ "$(find $D/mfa_tg -name "*.TextGrid" 2>/dev/null | wc -l)" -ge 100 ] || { echo "MFA LỖI - dừng"; exit 1; }
buoc "3) MFA: $(find $D/mfa_tg -name '*.TextGrid' | wc -l) TextGrid"
(cd $LA && $ZT training/align/mfa_sang_dur.py --tg $D/mfa_tg --feats $D/vs_feats > $D/sang_dur.log 2>&1); buoc "4) nhãn: $(tail -1 $D/sang_dur.log)"
$ZT $SS dataset $D/raw $D/vs_feats $D/lpcnet -n $N | tail -1; buoc "5) dữ liệu LPCNet: $(ls $D/lpcnet | wc -l) câu"
# G2 (cao độ/thanh điệu) RIÊNG của giọng: G2 gốc học trên giọng Mai (Ngọc Huyền: lệch 244 -> ~145 cent sau tinh chỉnh)
if [ ! -f $D/ckpt_v1/g2.pt ]; then
  mkdir -p $D/v1 $D/ckpt_v1; for f in $D/lpcnet/*.npz; do [ -f $D/v1/$(basename $f) ] || cp $f $D/v1/; done
  $TT -u $P/research/moss_vietspeak/train_g2_v1.py $D --epochs 10 > $D/g2.log 2>&1
fi
buoc "6) G2 riêng: $(grep -a 'vòng' $D/g2.log | tail -1)"
[ -f $D/ckpt_lpcnet_gpu.pt ] || $TT -u $P/research/vietspeak_nhanh/train_gpu.py $D/lpcnet --out $D/ckpt_lpcnet_gpu.pt --train-dur --g2 $D/ckpt_v1/g2.pt > $D/train_gpu.log 2>&1
buoc "7) train GPU: $(tail -1 $D/train_gpu.log)"; echo GIONG_XONG
