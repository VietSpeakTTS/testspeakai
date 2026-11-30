# Tinh chỉnh Vocos cho VietSpeak-HD trên GPU thuê

Gói này chỉ làm **bước 3** (tinh chỉnh vocoder Vocos 24 kHz trên phổ mel do VietSpeak sinh ra).
Các bước 1–2 (phổ mel, đầu học) đã chạy ở máy nhà; kết quả nằm trong `hd/*.npz`.

## 1. Cấu hình máy nên thuê

| Mục | Khuyến nghị | Tối thiểu |
|---|---|---|
| GPU | **RTX 4090 24 GB** (hoặc RTX 3090 / A5000 24 GB) | GPU NVIDIA 12 GB (T4 16 GB của Kaggle chạy được nhưng chậm) |
| CPU / RAM | 8 vCPU, 32 GB RAM | 4 vCPU, 16 GB |
| Ổ đĩa | 30 GB | 15 GB |
| Image (mẫu dựng sẵn) | **PyTorch 2.x + CUDA 12.x** (RunPod: "RunPod PyTorch 2.x"; Vast.ai: `pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime`) | |
| Thời gian | ước tính 60.000 bước: RTX 4090 ~2–3 giờ, **RTX 5090 ~1,5–2,5 giờ**; thường 20.000–40.000 bước đã đủ (xem `val mel L1`) — tốc độ thật ở dòng `s/bước` của log | |

> ⚠️ **RTX 5090 / dòng RTX 50 (Blackwell)** cần **PyTorch ≥ 2.7 bản CUDA 12.8** — chọn image tương ứng; image PyTorch 2.4–2.6 sẽ báo GPU không được hỗ trợ.

Không cần mở cổng web hay giao diện; chỉ cần SSH / terminal (Jupyter cũng được).

## 2. Lệnh cài và chạy

```bash
# 1) Đưa gói lên máy thuê (chọn MỘT cách):
#    - scp:      scp -P <cổng> vietspeak_hd_cloud_ngochuyen.tar root@<ip>:/workspace/
#    - RunPod:   runpodctl send vietspeak_hd_cloud_ngochuyen.tar   (máy thuê: runpodctl receive <mã>)
#    - Jupyter:  kéo thả file vào trình duyệt file
cd /workspace
tar -xf vietspeak_hd_cloud_ngochuyen.tar && cd vietspeak_hd

# 2) Cài thư viện (PyTorch đã có sẵn trong image)
pip install -r requirements_cloud.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 3) Train (chạy nền, tắt cửa sổ vẫn chạy; xem log bằng: tail -f train.log)
nohup python train_vocos.py --data hd --out ckpt_vocos --steps 60000 --batch 32 --workers 8 > train.log 2>&1 &
tail -f train.log
#   - Lần đầu tự tải Vocos gốc (charactr/vocos-mel-24khz, ~54 MB) từ Hugging Face.
#   - Cứ 5000 bước lưu: ckpt_vocos/vocos_hd.pt (bản mới nhất) và vocos_hd_<bước>.pt
#   - Dòng "[lưu] ... val mel L1" giảm dần là tốt. Bị ngắt: chạy lại cùng lệnh + --resume

# 4) Xong (dòng "XONG"): tải về MỘT file ~54 MB
#    scp -P <cổng> root@<ip>:/workspace/vietspeak_hd/ckpt_vocos/vocos_hd.pt .
```

## 3. Dùng ở máy nhà

Chép `vocos_hd.pt` vào `data/ngochuyen/ckpt_hd/` rồi:

```bash
.venv-tts\Scripts\python research\vietspeak_hd\synth_hd.py data\ngochuyen --file truyen.txt -o ra.wav --vocos data\ngochuyen\ckpt_hd\vocos_hd.pt
```

## 4. Lưu ý

- **Dữ liệu giọng được gửi lên máy bên ngoài.** Chỉ làm với giọng đã rõ quyền sử dụng.
- **Tắt / xoá máy thuê ngay khi xong** để không bị tính tiền tiếp.
- Hết GPU RAM: giảm `--batch` (32 → 16) hoặc `--seg` (64 → 48).
