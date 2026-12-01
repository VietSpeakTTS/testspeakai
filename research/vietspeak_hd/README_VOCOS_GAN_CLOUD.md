# Tinh chỉnh Vocos theo MelHead-GAN (VietSpeak-HD Ngọc Huyền) trên GPU thuê

Máy: RTX 4090/5090, template PyTorch >= 2.7 + CUDA 12.8, ổ 16 GB.

```sh
unzip -q vocos_gan_cloud_ngochuyen.zip && cd vocos_gan_cloud
pip install -q vocos soundfile
python -u train_vocos.py --data nsf/ --out ckpt_vocos_gan/ --khoi-dau vocos_hd_b16000.pt --steps 15000 --save 1000 --batch 16 --workers 8 2>&1 | tee vocos_gan.log
# bị ngắt: thêm --resume
```
- Bắt đầu từ Vocos b16000 (đã tinh chỉnh cho Ngọc Huyền), dạy lại theo phổ do MelHead-GAN đoán (khoá `gta`).
- RTX 5090 ~0,22 s/bước -> 15000 bước ≈ 55 phút. Lưu mỗi 1000 bước: `vocos_hd_b<bước>_val<..>_....pt`, `vocos_hd_best.pt`, `bang_val.tsv`.
- Tải về: `vocos_hd_best.pt` + 2–3 mốc (vd b5000, b10000, b15000) + `bang_val.tsv` -> `doctiengviet/data/ngochuyen/ckpt_hd/`.
- Xoá máy thuê sau khi tải (gói có dữ liệu giọng).
