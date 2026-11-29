# Đề án: VietSpeak-MOSS — đọc nhanh, 48 kHz, không đục

Mục tiêu: giọng ZeroTTS (48 kHz) nhưng sinh **không tuần tự** như VietSpeak,
tốc độ ~0,15–0,3 giây tạo 1 giây audio trên CPU.

```
Văn bản → [VietSpeak] chuẩn hoá + G2P → âm vị, thanh điệu, ranh giới ngắt
       → bộ mã hoá âm vị (Transformer nhỏ) → gộp theo ÂM TIẾT
       → dự đoán độ dài mỗi âm tiết (số khung 80 ms)        ← kỹ thuật VietSpeak
       → bộ giải mã FLOW MATCHING 4–8 bước → vector MOSS 768×T   ← chống đục
       → [MOSS] bộ giải mã → 48 kHz
```

## Giai đoạn 0 — kiểm tra khả thi (ĐÃ XONG, 29/11/2026)

Đoạn thử: 10 s ZeroTTS `maichi`. Số liệu: `phase0_moss.py`, file nghe: `out_phase0/`.

| phép thử | mel-dist ↓ | HF 4–16k so với gốc |
|---|---|---|
| 16 tầng mã (chuẩn) | 0,43 | 0,77 |
| 8 tầng | 0,57 | 0,73 |
| 4 tầng | 0,84 | 0,60 |
| vector liên tục, bỏ lượng tử | 0,73 | 0,89 |
| làm mượt 3 khung (mô phỏng "đục") | 2,18 | 0,36 |
| kéo về trung bình 30% | 1,42 | 0,48 |
| làm mờ rồi snap về codebook | 1,50–2,24 | 0,32–0,51 |

Kết luận:
1. **Bộ giải mã MOSS nhận được vector liên tục** → có thể dự đoán thẳng vector, bỏ 16 tầng mã rời rạc.
2. **Tốc độ trần đủ nhanh**: MOSS giải mã 10 s audio mất ~1,25 s CPU (≈0,125 giây/giây audio).
3. **"Đục" là rủi ro thật và nặng**: chỉ hơi mượt/hơi về trung bình là mất 50–75% năng lượng dải cao.
4. **Snap về codebook KHÔNG cứu được** → không thể dùng hồi quy L1/L2 rồi lượng tử lại.
   ⇒ Bắt buộc dùng bộ giải mã **sinh mẫu** (flow matching), không dùng hồi quy.

## Lựa chọn thiết kế

- **Căn chỉnh theo âm tiết, không theo âm vị**: 1 khung MOSS = 80 ms, ngắn hơn nhiều âm vị
  nhưng một âm tiết tiếng Việt thường 150–300 ms = 2–4 khung. Tiếng Việt là ngôn ngữ
  "đếm âm tiết", nên đơn vị này tự nhiên. Âm vị + thanh điệu vẫn đi vào bộ mã hoá.
- **Căn chỉnh tự học (Monotonic Alignment Search)** thay cho MFA: không phải cài MFA.
- **Flow matching (kiểu Matcha-TTS / F5-TTS)**: sinh mẫu nên giữ chi tiết, chỉ 4–8 bước giải ODE.
  Chuỗi ở 12,5 khung/s rất ngắn (câu 6 s = 75 khung) nên mỗi bước rất rẻ.
- **Dữ liệu**: ZeroTTS làm "giáo viên" đọc 3.000–5.000 câu một giọng (4–6 giờ audio).

## Các giai đoạn tiếp theo

| GĐ | việc | thời gian máy | điểm dừng |
|---|---|---|---|
| 1 | Sinh dữ liệu bằng ZeroTTS + mã hoá MOSS + G2P | ~5–7 giờ CPU | — |
| 2 | Train mô hình ~15–25M tham số trên RTX 2060 | ~6–12 giờ GPU | mel-dist < 1,0 và HF ≥ 0,7 trên tập thử |
| 3 | Đánh giá: nghe Sơn Tinh, đo tốc độ, so với ZeroTTS | ~1 giờ | quyết định có đi tiếp không |
| 4 | Tối ưu: xuất ONNX, chạy lô | ~1 ngày | — |
