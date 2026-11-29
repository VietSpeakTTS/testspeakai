---
title: Yêu cầu
tags: [memory, requirements]
updated: 2026-11-29
---

# Yêu cầu dự án

> [!info] Đọc khi
> Phải chọn giữa các hướng làm, hoặc đánh giá một kết quả có "đạt" không.

## Mục tiêu chính (theo thứ tự ưu tiên của người dùng)
1. **Tốc độ nhanh** — ưu tiên số 1 (người dùng nói rõ 2026-11-29). Mục tiêu: nhanh hơn thời gian thực trên máy này, lý tưởng ≤ 0,3 giây tạo 1 s audio trên CPU.
2. **Đọc tiếng Việt đúng chữ, đúng thanh điệu.** Đo bằng Whisper CER, so với bản thu thật.
3. **Rõ nét, không "đục"** — giữ 48 kHz; đo năng lượng dải 4–16 kHz so với bản gốc.
4. **Clone giọng từ vài giây** (10–30 s), không phải train lại — hướng "cách A" ở [[DECISIONS#D-010]].
5. Đọc được truyện dài (bài nghe chuẩn: Sơn Tinh – Thủy Tinh).

## Ràng buộc
- Phần cứng: RTX 2060 6 GB, Ryzen 7 2700, Windows 10 ([[ARCHITECTURE#6. Phần cứng]]).
- Không để tool phụ thuộc vào thay đổi phía upstream: khoá phiên bản model/gói ([[DECISIONS#D-004]]).
- License: ZeroTTS MIT, MOSS Apache-2.0, VietSpeak MIT → được dùng/sửa/phân phối, phải giữ LICENSE + ghi nguồn.
- **Quyền giọng nói:** dữ liệu vieneu chưa rõ quyền; giọng có sẵn ZeroTTS "chỉ để demo/đánh giá". Chỉ dùng nội bộ cho tới khi xác minh.
- Không lưu secret trong repo (xem CLAUDE.md).

## Tiêu chí "đạt" cho VietSpeak-MOSS
| Tiêu chí | Ngưỡng |
|---|---|
| CER câu MỚI (Whisper small) | ≤ ~2 lần CER bản thu thật |
| HF 4–16 kHz so với bản thật | ≥ 0,7 |
| Tốc độ GPU | ≤ 0,1 s/s ; CPU ≤ 0,3 s/s |
