# Train NSF-HiFiGAN (VietSpeak-HD, chống thều thào) trên GPU thuê

Máy: RTX 4090/5090, template PyTorch >= 2.7 + CUDA 12.8, ổ 16 GB.

```sh
unzip -q nsf_cloud_ngochuyen.zip && cd nsf_cloud
pip install -q vocos soundfile
python -u train_nsf.py --data nsf/ --out ckpt_nsf/ --steps 150000 --batch 32 --workers 8 2>&1 | tee nsf.log
# bị ngắt: thêm --resume
```
- Lưu mỗi 5000 bước: `ckpt_nsf/nsf_hd_b<bước>_val<..>_....pt` + `nsf_hd_best.pt` + `bang_val.tsv`.
- Nghe được từ ~20k bước, tốt dần tới 100–150k. Tải về 2–3 mốc (vd b50000, b100000, best) -> `doctiengviet/data/ngochuyen/ckpt_hd/`.
- Xoá máy thuê sau khi tải (gói có dữ liệu giọng).
