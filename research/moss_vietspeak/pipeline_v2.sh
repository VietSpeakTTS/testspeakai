#!/bin/sh
# Chuẩn bị dữ liệu v2 cho mọi giọng trong data/v2/giong.txt (chạy lại được, bỏ qua bước đã xong).
#  1) mỗi giọng train: prepare.py (G2P + đặc trưng VietSpeak) -> dung_corpus_mfa (corpus MFA)
#  2) MFA align MỘT LẦN cho mọi giọng bằng mfa_model.zip có sẵn (không train MFA)
#  3) mỗi giọng: mfa_sang_dur -> prep_v1 (mã MOSS) ; mọi giọng: spk_v2 (vector giọng ZeroTTS)
P=/d/phanmem/claude/doctiengviet; LA=/d/phanmem/claude/LearningAI; V2=$P/data/v2
ZT="$P/.venv-zerotts/Scripts/python"; TT="$P/.venv-tts/Scripts/python"
export PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore
CONDA=/c/Users/Admin/miniforge3/Scripts/conda.exe
TD=$LA/data/mfa_tudien.txt; [ -f $V2/mfa_tudien_nho_goc.txt ] || cp $TD $V2/mfa_tudien_nho_goc.txt
[ -f $V2/mfa_tudien_v2.txt ] || cp $V2/mfa_tudien_nho_goc.txt $V2/mfa_tudien_v2.txt
grep '^train|' $V2/giong.txt | cut -d'|' -f2 | tr ' ' '_' > $V2/train_list.txt
for ma in $(cat $V2/train_list.txt); do
  D=$V2/$ma
  [ "$(ls $D/vs_feats 2>/dev/null | wc -l)" -ge 250 ] || (cd $LA && $ZT -u training/datasets/prepare.py $D/raw --out $D/vs_feats > $D/prepare.log 2>&1)
  [ -d $V2/mfa_corpus/$ma ] || (cd $LA && $ZT training/align/dung_corpus_mfa.py --feats $D/vs_feats --wavs $D/raw --ra $V2/mfa_corpus/$ma > $D/corpus.log 2>&1 && cat $TD >> $V2/mfa_tudien_v2.txt)
  echo "1) $ma: vs_feats $(ls $D/vs_feats | wc -l), corpus $(ls $V2/mfa_corpus/$ma | wc -l)"
done
cp $V2/mfa_tudien_nho_goc.txt $TD                     # trả lại từ điển gốc cho LearningAI
sort -u $V2/mfa_tudien_v2.txt -o $V2/mfa_tudien_v2.txt   # gộp, bỏ trùng (G2P tất định nên cùng từ = cùng phiên âm)
if [ ! -d $V2/mfa_tg ]; then
  echo "2) MFA align $(date +%H:%M)"
  $CONDA run --no-capture-output -n mfa mfa align $(cygpath -w $V2/mfa_corpus) "D:/phanmem/claude/doctiengviet/data/v2/mfa_tudien_v2.txt" \
     "D:/phanmem/claude/doctiengviet/data/nho_ngot_ngao/mfa_model.zip" $(cygpath -w $V2/mfa_tg) --clean --no_use_mp -j 6 --beam 100 --retry_beam 400 > $V2/mfa_align.log 2>&1
  echo "   xong $(date +%H:%M): $(find $V2/mfa_tg -name '*.TextGrid' | wc -l) TextGrid"
fi
for ma in $(cat $V2/train_list.txt); do
  D=$V2/$ma
  (cd $LA && $ZT training/align/mfa_sang_dur.py --tg $V2/mfa_tg/$ma --feats $D/vs_feats > $D/sang_dur.log 2>&1)
  [ "$(ls $D/v1 2>/dev/null | wc -l)" -ge 250 ] || $TT -u $P/research/moss_vietspeak/prep_v1.py $D > $D/prep_v1.log 2>&1
  echo "3) $ma: v1 $(ls $D/v1 2>/dev/null | wc -l) câu"
done
cd $P && $ZT research/moss_vietspeak/spk_v2.py $(for l in $(cut -d'|' -f2 $V2/giong.txt | tr ' ' '_'); do printf "data/v2/%s " $l; done) data/nho_ngot_ngao
echo PIPELINE_XONG
