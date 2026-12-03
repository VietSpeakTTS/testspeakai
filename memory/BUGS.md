---
title: Lỗi và cách khắc phục
tags: [memory, bugs]
updated: 2026-11-30
---

# Lỗi đã gặp

> [!info] Đọc khi
> Gặp lỗi/thông báo lạ — tìm theo thông báo lỗi trước khi debug lại từ đầu.

## B-001 — Qwen3-TTS OOM lúc load trên RTX 2060
`torch.OutOfMemoryError` khi ép bf16→fp16 trên GPU. **Sửa:** `device_map="cpu"`, `dtype=float16`, rồi `.to(cuda)`; decoder speech_tokenizer chạy CPU float32. `test_tts_vi.py`.

## B-002 — `CUDA error: unknown error` giữa chừng
Người dùng cài driver NVIDIA trong lúc đang chạy. **Sửa:** chạy lại; không cài driver khi GPU đang bận.

## B-003 — ZeroTTS ONNX OOM 12 GB khi đọc đoạn dài
`decode_full` trên cả đoạn văn. **Sửa:** tách câu, synthesize từng câu, ghép. `test_zerotts.py`.

## B-004 — `UnicodeDecodeError: 'charmap' … 0x8d` khi load giọng clone
zerotts đọc `meta.json` bằng cp1252; "ọ" = `e1 bb 8d`. **Sửa:** ghi meta `ensure_ascii=True` ([[DECISIONS#D-005]]).

## B-005 — Đường dẫn `\v` thành ký tự `\x0b`
Viết `"{ZT}\\voices"` qua heredoc bash. **Sửa:** dùng `/` trong đường dẫn Python.

## B-006 — faster-whisper: `open() got an unexpected keyword argument 'metadata_errors'`
Phiên bản `av` không khớp. **Sửa:** tự đọc audio bằng librosa 16 kHz, truyền numpy vào `transcribe`.

## B-007 — MAS chậm do đồng bộ GPU
Dò ngược đọc từng phần tử tensor CUDA. **Sửa:** `.cpu().numpy()` một lần rồi dò trên CPU → 8 bước/giây.

## B-008 — v0 đọc sai chữ (CER 67–69%) dù âm thanh trôi chảy ⭐
Triệu chứng: Whisper nghe "Tăng bọc vào xe mươi chủ…"; câu seen cũng hỏng như câu novel; `dur` loss 0,005 (thấp bất thường); val prior tăng.
Nguyên nhân: MAS theo âm tiết trên khung 80 ms — 51% âm tiết bị gán 1 khung, mẫu 1-3-1-3; căn chỉnh sai → decoder học bỏ qua văn bản.
**Sửa:** bỏ MAS, dùng MFA + backbone VietSpeak ([[DECISIONS#D-009]]). Bài học: [[LESSONS#L-001]], [[LESSONS#L-003]].

## B-009 — Lệnh bị chặn khi lọc output bằng `grep -v`
Auto-mode từ chối lệnh lọc bỏ cảnh báo. **Sửa:** chạy lại không lọc, hoặc đặt script vào repo.

## B-010 — Giọng v1 nghe "ngắn lưỡi", phụ âm nhoè
Triệu chứng: HF chỉ 0,52 bản thật; Whisper nghe bốc→bốt, Bác sĩ→bọc xí. Chẩn đoán (`diag_ngan_luoi.py`): với độ dài MFA HF = 0,80 (bằng trần codec) — nguyên nhân là **độ dài G1 đóng băng (giọng Mai)** lệch nhịp (phụ âm dài hơn 18%).
**Sửa:** `train_dur_v1.py` fine-tune `g1.dur` trên nhãn MFA → `dur.pt`; `ReaderV1` tự nạp. HF 0,84, CER 3 câu 25% → 12%.

## B-011 — Trùng tên `model.py` với VietSpeak
`from synth import ...` trong synth_v1 kéo `model.py` của VietSpeak (đứng trước trong sys.path) → ImportError. **Sửa:** tách `common.py` (SONTINH, hf_ratio) không import model.

## B-012 — Giọng v1 nghe "rung, run" (codec thì không)
Triệu chứng: người dùng nghe `8_model.wav` run, `8_codec.wav` không. Run cao độ (lệch khỏi đường mượt 90 ms): gốc 7,6 / codec 8,5 / model **21** cent.
Nguyên nhân: **đầu MOSS bỏ qua F0 của G2** — dịch logF0 +0,3 (≈+5 nửa cung) → F0 ra không đổi (282 Hz). F0 chỉ chiếm 1/213 kênh, nhân 0,2 → model tự "bịa" cao độ từ nhiễu ở mỗi khung 80 ms. Làm mượt F0 G2 hay snap về lưới mã (21→16) đều không chữa được.
**Sửa (đề xuất):** train lại đầu với F0 là điều kiện mạnh (kênh riêng, chuẩn hoá, F0 THẬT lúc train), xem [[TASKS]]. File: `thu_snap.py`, `thu_muot_f0.py`, `diag_rung.py`.

## B-013 — Bộ sinh độ dài flow (`prosody_flow.py`) học thuộc
Triệu chứng: `dur_flow` train loss 1,13→0,29 nhưng val 0,88 (bước 2000) → 1,50 (bước 12000). Nguyên nhân: ~3.100 câu × ~30 âm vị là ít cho mạng 4 lớp d=192. **Sửa:** đo val mỗi 500 bước (TB 4 hạt nhiễu), chỉ lưu bản val tốt nhất; 6000 bước.

## B-014 — MFA align v2 chỉ ra 1.904/6.000 TextGrid (giọng nam gần như hỏng) — ĐÃ SỬA: beam 100/400 → 6.000/6.000
Triệu chứng: giọng nữ đủ 300 câu, giọng nam chỉ 4–15 câu (`pipeline_v2.sh` bước 3). Không có lỗi trong log, MFA im lặng bỏ câu không căn được. Nguyên nhân: `mfa_model.zip` train trên MỘT giọng nữ (nho) → beam mặc định không tìm được đường cho giọng nam. **Sửa:** `mfa align ... --beam 100 --retry_beam 400`; nếu vẫn thiếu thì `mfa train` trên toàn bộ corpus v2. Bài học: luôn đếm số TextGrid/giọng sau MFA.

## B-015 — ZeroTTS cắt ngang chữ cuối câu ("dáng đi" nghe hụt)
- **Triệu chứng:** chữ cuối câu bị hụt/cụt; 50 ms cuối file vẫn ~−20 dB (đang nói thì dừng).
- **Nguyên nhân:** `synthesize(eoa_extra_frames=1)` mặc định — chỉ giữ 1 khung (80 ms) sau khi model báo <eoa>, chưa đủ cho phần nhả âm.
- **Sửa:** `eoa_extra_frames=3` (240 ms) để chữ cuối nói trọn; nhưng khung thêm sinh tiếng lạ SAU khoảng lặng ở 7/19 câu (5 khung còn tệ hơn) → `tools/zt_duoi.py: sua_duoi()` cắt tại khoảng lặng đầu tiên (≥60 ms < −60 dB) trong 0,45 s cuối + fade 10 ms. Kiểm 19 câu Adam dai: 19/19 tắt về im lặng, không tiếng lạ.
- **File:** tools/zt_duoi.py, tools/zerotts_nhanh.py, research/so_sanh_adam_dai/gen.py

## B-016 — `chuan_dau()` làm mất dấu phẩy/chấm (ký tự \x01)
- **Triệu chứng:** ZeroTTS đọc liền, không ngắt nghỉ; `chuan_dau("a , b .")` trả về chuỗi có ký tự vô hình thay cho dấu.
- **Nguyên nhân:** viết hàm bằng heredoc Python lồng nhau, `r"\1"` bị hiểu thành ký tự `\x01` (lại là bẫy thoát chuỗi như B-005).
- **Sửa:** `lambda m: m.group(1)` thay cho chuỗi thay thế `\1`; kiểm bằng chạy thử in `repr()`.
- **File:** tools/zt_duoi.py

## B-017 — VietSpeak-HD (`synth_hd.py`) luôn chạy 1 luồng torch dù `threads=4` (2026-12-02)
- Triệu chứng: Sơn Tinh 104 s mất 24–29 s (RTF 0,26–0,28), CPU chỉ ~0,6 lõi; đo bằng script riêng thì 9,9 s.
- Nguyên nhân: `VietSpeakHD.__init__` gọi `torch.set_num_threads(threads)` TRƯỚC, rồi `VietSpeakLPCNetTTS(..., threads=1)` đặt lại về 1.
- Sửa (2026-12-02, người dùng duyệt): đặt lại `torch.set_num_threads(threads)` SAU khi tạo VietSpeakLPCNetTTS trong `__init__`.
- File: `research/vietspeak_hd/synth_hd.py`.

## B-018 — `set: Illegal option -` khi chạy chay_p3.sh trên máy thuê (2026-12-02)
- Triệu chứng: `sh SaymeAI-Flash/cloud/chay_gan_moi.sh` báo `9: set: Illegal option -`, lệnh GAN xếp sau chặng 1 không chạy.
- Nguyên nhân: sửa file bằng Python `Path.write_text()` trên Windows ghi xuống dòng CRLF -> `set -e\r`.
- Cách sửa: `sed -i 's/\r$//' <file>` trước khi đẩy lên; khi sửa .sh bằng Python dùng `write_text(..., newline="\n")`. Kiểm: `file cloud/chay_p3.sh` không được có "CRLF".
- File: SaymeAI-Flash/cloud/chay_p3.sh (và mọi .py/.sh sửa bằng script).

## B-019 — p3f_mel_f0 OOM trên RTX 5090 32 GB (2026-12-03)
- Triệu chứng: `torch.OutOfMemoryError` sau "TRƯỚC: L1…", các bước sau (GTA, Vocos) chạy rỗng (`model/f0/flash.pt` không có, `randrange` rỗng).
- Nguyên nhân: lô 24 + câu thẻ VieNeu dài + E(mel) có gradient.
- Sửa: `--batch 12 --max-khung 1200` (bỏ câu > 12 s), val lô 8; script điều phối kiểm tra file đầu ra trước bước sau (chay_gpu3.sh).
