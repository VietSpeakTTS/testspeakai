---
title: Nhiệm vụ
tags: [memory, tasks]
updated: 2026-11-29
---

# Nhiệm vụ

> [!info] Đọc khi
> Cần biết làm gì tiếp. Cập nhật ngay khi xong/bắt đầu một việc. Bối cảnh: [[PROGRESS]].

## Đang làm — VietSpeak-MOSS v1
- [x] Chờ MFA xong → kiểm `data/nho_ngot_ngao/mfa_textgrid/` có ~3.202 TextGrid, lưu `mfa_model.zip`
- [x] `python training/align/mfa_sang_dur.py --tg <mfa_textgrid> --feats <vs_feats>` (chạy trong LearningAI, `.venv-zerotts`)
- [x] `prep_v1.py data/nho_ngot_ngao` (`.venv-tts`, GPU) — kiểm độ lệch `dur100 − 8·T12` nhỏ
- [x] **Phép thử overfit**: train 10–20 câu vài trăm bước, đọc lại bằng độ dài MFA → Whisper phải nghe ra chữ. KHÔNG train cả bộ trước khi đạt.
- [x] Train cả bộ `train_v1.py`, chọn checkpoint theo val + CER
- [ ] Mở rộng `eval_asr.py` cho `ReaderV1` (hiện chỉ hỗ trợ v0 `Reader`)
- [x] Nếu nhịp sai: fine-tune `g1.dur` trên nhãn MFA (như `--train-dur` của VietSpeak)
- [ ] Train v1.1 lâu hơn/thêm dữ liệu? Kiểm lại 'đ→n' trên v1.1 (`diag_am_vi.py`)
- [ ] Xuất giọng: `D:\models\vietspeak-moss\voices\nhongotngao\{model.pt, voice.json}`
- [ ] Đo tốc độ trên CPU
- [ ] (Tuỳ chọn) Phép thử khứ hồi WavTokenizer 75 khung/s vs MOSS-Nano trên 20 câu — xem [[DECISIONS#D-017]]
- [x] Chống run (B-012): train đầu với F0 điều kiện mạnh (F0 thật lúc train, G2 lúc đọc), kiểm bằng phép dịch F0

## Sau đó
- [ ] v2 nhiều giọng có điều kiện vector giọng ZeroTTS ([[DECISIONS#D-010]]); xem dataset VieNeu-TTS-140h (`tools/prepare_manifest.py` có từ trước)
- [ ] Dùng lại `mfa_model.zip` với `mfa align` cho giọng mới (nhanh hơn `mfa train`)
- [ ] Gộp pipeline thành 1 lệnh `train_giong.bat <nguồn> <tên>`

## ZeroTTS (tạm hoãn)
- [ ] Tối ưu: batch nhiều câu / INT8 / bản C++-GGUF chính hãng
- [ ] Giới hạn `max_frames` theo số âm tiết để chặn đọc lan man

## Dọn dẹp
- [ ] `voice_samples/duyen_ha_my/` (749 clip, 210 MB, chỉ dùng 9) — hỏi người dùng trước khi xoá
- [ ] `C:\Users\Admin\Documents\MFA\` (file tạm MFA) sau khi xong v1
- [ ] Checkpoint v0 `data/nho_ngot_ngao/ckpt/` (~330 MB mỗi file)
