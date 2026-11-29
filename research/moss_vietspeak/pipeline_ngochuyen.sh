#!/bin/sh
# Train giọng Ngọc Huyền bằng QUY TRÌNH VIETSPEAK GỐC (LearningAI, LPCNet) — chạy lại được, bỏ qua bước đã xong.
# Người dùng cho phép chạy lpcnet_demo.exe/lpcnet.dll kèm LearningAI (2026-11-29).
P=/d/phanmem/claude/doctiengviet; LA=/d/phanmem/claude/LearningAI; D=$P/data/ngochuyen
ZT="$P/.venv-zerotts/Scripts/python"; export PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore
CONDA=/c/Users/Admin/miniforge3/Scripts/conda.exe; TD=$LA/data/mfa_tudien.txt
until [ "$(ls $D/raw | wc -l)" -ge 6182 ]; do sleep 30; done; echo "0) tải xong $(date +%H:%M)"
[ "$(ls $D/vs_feats 2>/dev/null | wc -l)" -ge 3000 ] || (cd $LA && $ZT -u training/datasets/prepare.py $D/raw --out $D/vs_feats > $D/prepare.log 2>&1)
echo "1) vs_feats $(ls $D/vs_feats | wc -l) $(date +%H:%M)"
if [ ! -d $D/mfa_corpus ]; then
  cp $TD $D/mfa_tudien_goc_bak.txt
  (cd $LA && $ZT training/align/dung_corpus_mfa.py --feats $D/vs_feats --wavs $D/raw --ra $D/mfa_corpus > $D/corpus.log 2>&1)
  cat $TD $P/data/v2/mfa_tudien_v2.txt | sort -u > $D/mfa_tudien.txt; cp $D/mfa_tudien_goc_bak.txt $TD     # trả lại từ điển gốc (B-014/pipeline_v2)
fi
echo "2) corpus $(ls $D/mfa_corpus | wc -l) $(date +%H:%M)"
[ -d $D/mfa_tg ] || $CONDA run --no-capture-output -n mfa mfa align $(cygpath -w $D/mfa_corpus) $(cygpath -m $D/mfa_tudien.txt) \
     "D:/phanmem/claude/doctiengviet/data/nho_ngot_ngao/mfa_model.zip" $(cygpath -w $D/mfa_tg) --clean --no_use_mp -j 8 --beam 100 --retry_beam 400 > $D/mfa_align.log 2>&1
echo "3) TextGrid $(find $D/mfa_tg -name '*.TextGrid' | wc -l) $(date +%H:%M)"
(cd $LA && $ZT training/align/mfa_sang_dur.py --tg $D/mfa_tg --feats $D/vs_feats > $D/sang_dur.log 2>&1); tail -2 $D/sang_dur.log
[ "$(ls $D/lpcnet 2>/dev/null | wc -l)" -ge 3000 ] || (cd $LA && $ZT -u training/lpcnet/dataset.py --wavs $D/raw --feats $D/vs_feats --dur-key dur_align_mfa --out $D/lpcnet > $D/dataset.log 2>&1)
echo "4) lpcnet data $(ls $D/lpcnet | wc -l) $(date +%H:%M)"
(cd $LA && $ZT -u training/lpcnet/train.py $D/lpcnet --epochs 18 --train-dur --tag ngochuyen --luu-moi-vong > $D/train.log 2>&1)
tail -3 $D/train.log; echo "PIPELINE_XONG $(date +%H:%M)"
