---
title: Lỗi và cách khắc phục
tags: [memory, bugs]
updated: 2026-11-29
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
