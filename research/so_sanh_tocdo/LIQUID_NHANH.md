---
title: LiquidCodec nhanh — hướng dẫn chạy
tags: [liquidcodec, toc-do, huong-dan]
updated: 2026-12-02
---

# LiquidCodec nhanh (không train lại) — [[LESSONS#L-046 — Tăng tốc LiquidCodec KHÔNG train lại: 34,5 s -> 7,7 s cho Sơn Tinh 104 s (2026-12-02)]]

Giọng Ngọc Huyền: `data/ngochuyen/ckpt_liq/step4000.pt` + ngữ điệu `data/ngochuyen/prosody_st`. Đo trên Sơn Tinh 104 s, CPU 16 luồng logic.

## Hai giai đoạn
1. **Sinh mã** (model dự án train): chuẩn hoá + G2P -> độ dài G1 -> cao độ flow -> MaskGIT sinh mã Liquid (12 số / khung 80 ms).
2. **Giải mã** (LiquidCodec gốc, transformers 5.x): mã -> sóng 24 kHz.

## Ba thay đổi làm nhanh
| Thay đổi | Trước | Sau | Chất lượng |
|---|---|---|---|
| Flow ngữ điệu | 10 bước (mặc định ẩn trong `Prosody.__call__`) | **4 bước** | CER như cũ |
| MaskGIT | 12 vòng | **4 vòng** | CER 5,2–5,4% ở 4/6/8/12 vòng |
| Song song | tuần tự từng câu | **8 tiến trình sinh + 8 tiến trình giải** | — |
| **Tổng** | **34,5 s (RTF 0,33)** | **~7,7 s (RTF ~0,074)** | CER 5,3% -> 6,5% (1 lần chạy, dao động seed) |

Cấu hình sinh mã: `say(c, cfg=2.0, steps=4, d_temp=1.0, pros=True, pros_dur=False)` + flow `steps=4`.

## MỘT môi trường Python là đủ để ĐỌC
- Trước đây: sinh mã ở `.venv-tts` (transformers 4.57, torch cu118 — để train GPU), giải mã ở `.venv-codec` (transformers 5.x bắt buộc cho LiquidCodec).
- Sinh mã KHÔNG cần transformers -> chạy được trong `.venv-codec` sau khi cài `sea-g2p==0.11.0` (đã cài 2026-12-02): sinh 11,1 s (≈ 10,9 s ở `.venv-tts`).
- => Đọc / server: **chỉ `.venv-codec`** (torch CPU + transformers 5.x + sea-g2p + frontend VietSpeak). Train GPU: vẫn `.venv-tts`.

## Lệnh
```
# đo số bước (sinh -> giải -> CER)
.venv-tts/Scripts/python   research/so_sanh_tocdo/liq_nhanh.py sinh <van_ban.txt> <thư_mục> "4x4" 4
.venv-codec/Scripts/python research/so_sanh_tocdo/liq_nhanh.py giai <thư_mục> 4
.venv-tts/Scripts/python   research/so_sanh_tocdo/liq_nhanh.py cham <van_ban.txt> <thư_mục>
# nhiều tiến trình
.venv-tts/Scripts/python   research/so_sanh_tocdo/liq_pool.py sinh <van_ban.txt> <thư_mục> 8
.venv-codec/Scripts/python research/so_sanh_tocdo/liq_pool.py giai <thư_mục> 8 1
```
File nghe: `D:/phanmem/claude/so_sanh_sontinh_hd_vixtts/12_liquidcodec_nhanh_4x4_8tientrinh_dai104.0s_gen7.7s.wav`.

## Việc tiếp (chưa làm)
1. Bản đọc 1 môi trường: sinh + giải GỐI NHAU (câu xong là giải ngay), ghi file dần — ước ~5–6 s cho Sơn Tinh; lõi cho server.
2. Server: FastAPI + 2 nhóm tiến trình giữ sống (nạp 1 lần) + Docker; đường dẫn cứng `D:/...` -> cấu hình.
3. ONNX (G1, flow, MaskGIT, bộ giải mã Liquid) -> không cần torch/transformers, nhúng C++ được.
4. (Cần train) chưng cất MaskGIT 1–2 vòng, bỏ CFG.
5. Khứ hồi Liquid (P0): codec có giữ thanh điệu không (CER, hình thanh so khuôn thật `cham_thanh`).
> [!warning] LiquidCodec = LFM Open License (điều kiện thương mại); dữ liệu Ngọc Huyền chưa rõ quyền -> nội bộ.
