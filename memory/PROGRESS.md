---
title: Tiến độ
tags: [memory, progress]
updated: 2026-11-29
---

# Tiến độ

> [!info] Đọc khi
> Bắt đầu phiên mới, hoặc cần biết "đang tới đâu". Việc còn lại ở [[TASKS]].

## Trạng thái hiện tại (2026-11-29)
- **ZeroTTS:** chạy được trên CPU, 8 giọng có sẵn + 4 giọng clone (`test_kore`, `duyenhamy`, `giongadam`, …). Tool clone ổn định.
- **VietSpeak-MOSS v0:** XONG, KẾT LUẬN HỎNG — nhanh (0,05 s/s GPU), không đục (HF bằng bản gốc), nhưng sai chữ (CER 67–69% cả câu seen lẫn novel). Nguyên nhân: [[BUGS#B-008]].
- **VietSpeak-MOSS v1:** đang chạy pipeline.
  - [x] Miniforge + MFA 3.4.4
  - [x] Trích đặc trưng VietSpeak (`vs_feats`, 3.202 câu)
  - [x] Corpus + từ điển MFA (2.602 mục, 36 âm vị)
  - [x] Kiểm tra khứ hồi MOSS trên audio cắt kiểu VietSpeak: ĐẠT (Whisper nghe như bản gốc)
  - [x] Code v1 (model/prep/train/synth) chạy thử với dữ liệu giả
  - [x] MFA train + align — 43 phút, 3.202 TextGrid, model `data/nho_ngot_ngao/mfa_model.zip`
  - [x] `mfa_sang_dur.py`: 3.201 câu, 811 `<sil>` giữa câu ở 688 câu
  - [x] `prep_v1.py`: 3.201 câu, lệch dur100−8·T12 = 1–8 khung (≤80 ms, cuối câu)
  - [x] **Phép thử overfit 16 câu: CER 13,7%** (v0: 68,6%) → pipeline v1 ĐÚNG. File: `research/moss_vietspeak/out_v1/overfit/`
  - [x] Train cả bộ 30k bước (`ckpt_v1/`). Val flow tăng sau ~8k nhưng CER vẫn tốt lên -> chọn theo CER, không theo loss
  - [x] Sửa "ngắn lưỡi": fine-tune g1.dur trên MFA (lệch 23,7 -> 10,4 ms/âm vị), HF 0,52 -> 0,84 ([[BUGS#B-010]])
  - [x] Fine-tune G2 (cao độ): lệch 358 -> 148 cent, V/UV 76,9 -> 94,1% (`bb_v1/g2.pt`)
  - [x] v1.1 = G2 mới + CFG (p_uncond 0,1), 20k bước (`ckpt_v1_cfg/`)
  - [x] **So sánh chốt 10 câu mới: v1.1 step20000 CFG 2,0 = CER 15,6%** (v1 cũ 19,3%; ZeroTTS ~8% trên 3 câu). 0,086 s/s GPU
  - Âm "đ": model lệch về "n" 22% (thật 9%) — CFG nhắm vào lỗi này

## Nhật ký
### 2026-11-28
- Tìm hiểu Qwen3-TTS-12Hz-1.7B-Base (không có tiếng Việt) và bản fine-tune ShiniChien (có).
- Chạy Qwen VI trên RTX 2060 (sửa OOM), đọc Sơn Tinh: 3,8 s/s.
- Tải driver NVIDIA 621.40 (người dùng tự cài).

### 2026-11-29
- ZeroTTS: cài, đọc Sơn Tinh 2 giọng (1,25 s/s CPU).
- Mở khoá clone giọng qua `voice_encoder.onnx`, viết `tools/clone_voice.py`; clone `test_kore`, `duyenhamy`, `giongadam`.
- Đo song song ZeroTTS: chỉ +20% (nghẽn RAM).
- Tìm hiểu VietSpeak (`VietSpeakTTS/LearningAI`), viết đề án `research/moss_vietspeak/DEAN.md`.
- Giai đoạn 0 (khả thi MOSS liên tục), v0 train 10k bước → hỏng; chẩn đoán bằng Whisper + soi MAS.
- Chuyển sang v1 (VietSpeak backbone + MFA).
- Dựng hệ thống bộ nhớ `memory/` + CLAUDE.md, khởi tạo git, đẩy lên GitHub (public).
- v1: MFA (43 phút), overfit 16 câu đạt, train 30k; chẩn đoán "ngắn lưỡi" (độ dài G1) và "đ→n"; fine-tune g1.dur + G2; v1.1 với CFG -> CER 15,6%.
- So sánh 1 âm tiết "đợi" (`diag_mot_am.py`): codec gần như y bản gốc (sai mel 0,45–0,54); model sai gấp 2–2,4 lần (đ 1,16, ow 0,74, j 1,16). Cao độ đúng (252/250/246 Hz). Model: sau đoạn đóng của "đ" âm bật ra đột ngột, thiếu đoạn chuyển formant; nguyên âm to hơn ~3 dB. → lỗi nằm ở model, không phải codec.
- Câu 8 "Em đã thanh toán…" (seen): Whisper nghe cả bản GỐC là "thành toàn" → lỗi Whisper. Người dùng thấy model "rung, run": đo 12 câu (`diag_rung.py`) jitter p90 gốc 68 / codec 77 / model 80 cent; không rung 12,5 Hz; temp 0,3–0,8 & 16 bước không đổi → phần lớn do codec MOSS-Nano. Script mới: `so_sanh_cau.py`, `diag_rung.py`.
- Truy nguyên "run" (B-012): đầu MOSS bỏ qua F0 của G2 → tự bịa cao độ → run 21 cent (gốc 7,6). Snap lưới mã chỉ giảm còn 16.
- v1.2 (`ckpt_v1_f0`, nhánh F0 riêng): run câu 8 20,8→15,1 cent, model đã nghe theo F0 (+5 nửa cung → +3,2), CER 15,8% (step18000 14,0%). Đo âm trầm (`diag_tram.py`): model thiếu 60–200 Hz −2 dB, 200–500 −1,3 dB, dư 1–4 kHz +1,5–1,9 dB; codec không lệch → thử EQ bù (`eq_sau.wav`). Bắt đầu v2 cách A: tải 23 giọng vieneu (`tai_v2.sh`), viết `spk_v2.py`, `train_v2.py`, `synth_v2.py`, `pipeline_v2.sh`.
