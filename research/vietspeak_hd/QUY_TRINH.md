# Quy trình làm giọng VietSpeak-HD + flow

Giọng mẫu đã làm: **Ngọc Huyền** (`data/ngochuyen`). Kết quả: bài Sơn Tinh `nghe/sontinh_hdf0_flow.wav`,
CER 4,4%, giống giọng 0,886, cao độ 315/320 cent, 24 kHz, RTF khoảng 0,35 CPU, khoảng 19 triệu tham số
(xem DECISIONS D-023, LESSONS L-029 và L-031).

## Kiến trúc

```
văn bản → chuẩn hoá + âm vị (VietSpeak) → G1: độ dài từng âm (riêng giọng)
        → CAO ĐỘ: bộ sinh flow LAI có nhấn sea-g2p (prosody_st, riêng giọng)
        → MelHead có NHÁNH F0 (mel_head_f0.pt) → phổ mel 100 dải, 24 kHz, 100 khung/s
        → Vocos đã tinh chỉnh GTA (vocos_hd_*.pt) → âm thanh 24 kHz
```

## Đầu vào

`data/<giọng>/raw/*.wav` + `*.txt` (lời thoại khớp từng câu). **Tối thiểu khoảng 1500 câu (khoảng 1 giờ)**, tốt nhất khoảng 3000 câu
(khoảng 2 giờ). Phòng yên tĩnh, cùng micro, giọng đọc ổn định.

## Một lệnh cho bước 1–5

`sh research/vietspeak_hd/train_giong_hd.sh <giọng>` — chạy bước 1–5 **và 5b (GAN, tự chọn mốc)** (tự bỏ qua bước đã xong, flow chạy song song với trích mel), nghe thử bằng Vocos gốc, rồi đóng gói cho bước 6. Ngọc Huyền: 13 phút khi bước 1–3 đã có. Hướng dẫn dạng trang: `huongdan.html`.

## Các bước (chạy trong `D:\phanmem\claude\doctiengviet`)

| # | Việc | Lệnh | Máy / thời gian (khoảng 3000 câu) | Ra |
|---|---|---|---|---|
| 1 | Khung VietSpeak: đặc trưng, MFA song song, nhãn độ dài, dữ liệu, **G2 riêng**, đầu LPCNet + **G1.dur** | `sh research/vietspeak_nhanh/train_giong_nhanh.sh <giọng>` | CPU song song + GPU, 10–20 phút | `vs_feats/`, `mfa_tg/`, `lpcnet/`, `v1/`, `ckpt_v1/g2.pt`, `ckpt_lpcnet_gpu.pt` |
| 2 | **Bộ sinh ngữ điệu flow** (chạy 2 lệnh song song trên GPU) | `.venv-tts\Scripts\python research\moss_vietspeak\prosody_flow.py data\<giọng> --stress --out prosody_st --only dur_flow --steps 6000`<br>`... --only f0_flow --steps 12000` | GPU, khoảng 15 phút | `prosody_st/{dur_flow,f0_flow}.pt` |
| 3 | Phổ mel 24 kHz + sóng (khớp khung VietSpeak) | `.venv-tts\Scripts\python research\vietspeak_hd\chuan_bi.py data\<giọng> -n 8` | CPU, khoảng 2 phút | `hd/*.npz` |
| 4 | ~~MelHead thường để sinh GTA~~ — **đã gộp vào bước 5** (GTA từ MelHead F0 + F0 thật) | `.venv-tts\Scripts\python research\vietspeak_hd\train_mel.py data\<giọng> --bb data\<giọng>\ckpt_lpcnet_gpu.pt` | GPU, khoảng 8 phút | `ckpt_hd/mel_head.pt`, khoá `gta` trong `hd/*.npz` |
| 5 | **MelHead có nhánh F0** (train bằng F0 thật 70%, G2 30%) | `... train_mel.py data\<giọng> --bb data\<giọng>\ckpt_lpcnet_gpu.pt --f0 --epochs 40` | GPU, khoảng 5 phút | `ckpt_hd/mel_head_f0.pt` |
| 5b | **GAN chống thều thào / kéo lê** (D-026, L-036) | `.venv-tts/Scripts/python research/vietspeak_hd/train_mel_gan.py data/<giọng> --steps 2000` — lệnh gộp TỰ chọn mốc có "tỉ lệ chi tiết" gần 1,075 (khoảng 1,05–1,10), không có thì lấy bước 1000; ghi tên mốc vào `mel_head_f0_gan_chon.txt` | GPU nhà, ~3 phút | `ckpt_hd/mel_head_f0_gan.pt` |
| 6 | **Tinh chỉnh Vocos** trên GPU thuê | `sh research/vietspeak_hd/dong_goi.sh <giọng>` rồi làm theo `README_CLOUD.md` | RTX 5090: khoảng 0,22 s/bước; 10.000–15.000 bước (40–60 phút) đã tốt | `vocos_hd_best.pt` → chép vào `data/<giọng>/ckpt_hd/` |
| 7 | Đọc | `.venv-tts\Scripts\python research\vietspeak_hd\synth_hd.py data\<giọng> --flow data\<giọng>\prosody_st --vocos data\<giọng>\ckpt_hd\vocos_hd_best.pt --file truyen.txt -o ra.wav [--tien-trinh 4] [--threads 8]` | CPU, RTF ~0,07 (4 tiến trình, RAM ~2,6 GB) / ~0,1 (1 tiến trình, ~1,2 GB); truyện dài ghi dần từng đoạn 60 s (L-043, L-044) | wav 24 kHz, −20 LUFS; không hậu xử lý (L-037) |
| 8 | Chấm điểm | `.venv-tts\Scripts\python research\vietspeak_hd\cham_hd.py ra.wav` | CPU | CER, giống giọng, năng lượng trên 8 kHz |

**Tổng:** khoảng 45–60 phút trên máy nhà (bước 1–5) cộng khoảng 1 giờ thuê GPU (bước 6).

## Quy tắc đã kiểm chứng

- **Mỗi giọng có G1.dur, G2 và flow riêng** (D-021). G2 gốc của giọng Mai lệch 244 cent với Ngọc Huyền.
- **Luôn dùng MelHead có nhánh F0.** Không có nhánh F0 thì MelHead **lờ cao độ đầu vào**, và ngữ điệu flow không có tác dụng (L-031).
- **Cao độ lấy từ flow, độ dài lấy từ G1** (LAI, D-018). Tai người dùng thích ngữ điệu flow hơn G2.
- Vocos: `val mel L1` chững khoảng 0,51 từ bước 5000 (mức sàn do dùng mel dự đoán), nhưng nghe và đo vẫn tốt lên tới khoảng bước 15000.
  Chọn bản tốt nhất bằng tai và `cham_hd.py`.
- Bẫy: máy Windows dùng DataLoader `workers=0`. iSTFT hop 240 ra ngắn hơn vài mẫu nên cắt về độ dài nhỏ hơn.
  Python Windows không hiểu đường dẫn `/d/...` nên dùng `cygpath -m`.
- Dữ liệu gửi lên GPU thuê là bản thu giọng thật. Chỉ làm với giọng đã rõ quyền sử dụng.

## Việc nên làm tiếp (chưa làm)

- (đã làm 2026-11-30) GTA từ MelHead F0; flow 4 bước + một lần giải mã Vocos (RTF 0,32 → ~0,2); lệnh gộp `train_giong_hd.sh`.
- Tinh chỉnh tiếp Vocos trên GTA mới (từ MelHead F0) — gói mới 674 MB.
