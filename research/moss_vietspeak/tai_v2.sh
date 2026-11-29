#!/bin/sh
# Tải dữ liệu v2: train 300 câu/giọng, test 20 câu/giọng -> data/v2/<ma>/raw/
cd "$(dirname "$0")/../../data/v2"
while IFS='|' read -r loai ten; do
  ma=$(echo "$ten" | tr ' ' '_'); n=300; [ "$loai" = test ] && n=20
  mkdir -p "$ma/raw"; url="http://103.68.251.92/downvoice/vieneu/$(echo "$ten" | sed 's/ /%20/g')"
  seq 1 $n | xargs -P 8 -I{} sh -c "for e in wav txt; do [ -s \"$ma/raw/{}.\$e\" ] || curl -s --retry 3 --max-time 120 -o \"$ma/raw/{}.\$e\" \"$url/{}.\$e\"; done"
  echo "$ma: $(ls $ma/raw/*.wav | wc -l) wav"
done < giong.txt
echo XONG
