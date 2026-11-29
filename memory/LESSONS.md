---
title: Kinh nghiệm kỹ thuật
tags: [memory, lessons]
updated: 2026-11-29
---

# Kinh nghiệm

> [!tip] Đọc khi
> Thiết kế thí nghiệm/model mới, hoặc trước khi chạy một việc tốn nhiều giờ.

## L-001 — Phép thử overfit + tách seen/novel TRƯỚC khi train cả bộ
v0 tốn 20 phút train rồi mới biết hỏng. Một câu ngắn lặp 3 lần trong dữ liệu ("Chị đợi em một lát ạ") nghe rõ đã đánh lừa. Luôn: (1) khứ hồi dữ liệu, (2) train vài câu phải thuộc, (3) chấm CER câu seen VÀ novel.

## L-002 — "Đục" không sửa được bằng lượng tử hoá lại
Làm mờ vector MOSS rồi snap về codebook: HF vẫn 0,32–0,51. Muốn sắc nét phải dùng mô hình sinh mẫu (flow matching/diffusion).

## L-003 — Khung 80 ms quá thô để tự căn chỉnh
Âm tiết tiếng Việt 150–300 ms = 2–4 khung MOSS; MAS không xác định được ranh giới. Căn chỉnh ở ≥75–100 khung/s (MFA), rồi mới gộp xuống 12,5 Hz.

## L-004 — ZeroTTS trên CPU nghẽn băng thông RAM
4 luồng 1,28 · 8 luồng 1,37 · 16 luồng 2,37 s/s; 4 tiến trình song song chỉ +20%. Tối ưu đúng hướng: batch (đọc trọng số 1 lần cho nhiều câu), INT8, C++.

## L-005 — MFA trên Windows: 3 cờ bắt buộc
`conda run` (không gọi mfa.exe), `--no-capture-output`, `--no_use_mp -j 4`. `conda` không có trong PATH Git Bash: dùng `/c/Users/Admin/miniforge3/Scripts/conda.exe`. MFA 3.4.4 có 5 giai đoạn: mono, tri, lda, sat, sat_2.

## L-006 — Số liệu loss dao động; cố định seed khi validate
Flow-matching loss phụ thuộc t và nhiễu ngẫu nhiên; 40 câu val → nhiễu lớn. `train_v1.py` cố định `manual_seed(1234)` khi validate.

## L-007 — Model nhỏ vẫn phát âm đúng nếu phần ngôn ngữ do quy tắc lo
VietSpeak ~2,5M tham số đọc rõ nhờ G2P + MFA + F0 chuyên trách. Số tham số quyết định độ tự nhiên/đa giọng nhiều hơn là độ đúng chữ.

## L-008 — Kiểm chứng tool "mở khoá" bằng dữ liệu có đáp án
Voice encoder ZeroTTS: đưa preview của giọng có sẵn vào, so với `voice.npz` gốc (trừ trung bình, đo sai số tương đối) — cosine thô không phân biệt được giọng.

## L-009 — Phép thử overfit v1 xác nhận nguyên nhân v0
Cùng dữ liệu, cùng MOSS, cùng flow matching; chỉ đổi căn chỉnh (MAS @12,5 Hz → MFA + backbone VietSpeak): CER câu đã học 68,6% → 13,7% sau 1.500 bước (57 s). Căn chỉnh là nút thắt, không phải decoder hay codec.

## L-010 — Chấm 3 câu là quá nhiễu; chốt bằng ≥10 câu
Cùng checkpoint v1.1 step20000: 3 câu → 18,1% ("kém"), 10 câu → 15,6% (TỐT NHẤT). Dùng `compare_final.py` để chốt.

## L-011 — CFG là đòn bẩy lớn nhất cho mô hình flow nhỏ, ít dữ liệu
Cùng model v1.1: không CFG 23,3% → CFG 2,0: 16,4% (CFG 3,0 kém hơn 2,0). Chạy lô 2 trên GPU nên tốc độ gần như không đổi.

## L-012 — Fine-tune từng phần backbone theo giọng
G1.dur và G2 đóng băng từ giọng khác gây lệch nhịp/thanh điệu. Fine-tune riêng (vài phút, <1,5M tham số) sửa được mà không đụng phần còn lại. Lưu riêng (`bb_v1/`) để không làm lệch đặc trưng của head cũ.

## L-013 — Kiểm tra model có THẬT SỰ dùng một điều kiện không
Fine-tune G2 (pitch 358→148 cent) tưởng giúp v1.1, nhưng đầu MOSS bỏ qua F0 hoàn toàn (dịch +5 nửa cung → đầu ra y nguyên). Cải thiện v1.1 là nhờ CFG. Bài học: với mỗi đầu vào điều kiện, làm phép thử "nhiễu/dịch đầu vào → đầu ra có đổi không" trước khi tối ưu nó. Kênh nhỏ trộn giữa 213 kênh dễ bị bỏ qua.
