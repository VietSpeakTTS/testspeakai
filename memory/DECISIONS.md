---
title: Quyết định kỹ thuật
tags: [memory, decisions, adr]
updated: 2026-11-29
---

# Quyết định (ADR)

> [!warning] Đọc TRƯỚC khi sửa code
> Tìm quyết định liên quan bằng tiêu đề `D-xxx`. Muốn đảo một quyết định: thêm mục mới, ghi "thay thế D-xxx", không xoá mục cũ.

## D-001 — Bỏ Qwen3-TTS-Vietnamese làm động cơ chính
2026-11-28. Chậm (3,8 s/s trên RTX 2060), cần mẹo để vừa 6 GB (load CPU rồi chuyển GPU, decoder chạy CPU), không có số đo chất lượng, 30 giọng trùng tên Gemini TTS → nghi distill, rủi ro điều khoản. Giữ `test_tts_vi.py`, `read_long.py` để so sánh.

## D-002 — Dùng ZeroTTS làm động cơ hiện tại
2026-11-29. Tiếng Việt gốc, MIT, 202M, 48 kHz, chạy CPU (1,25 s/s đo được), có benchmark.

## D-003 — Clone giọng ZeroTTS bằng `voice_encoder.onnx` chưa tài liệu hoá
2026-11-29. Pipeline: MOSS-Nano encode → `voice_encoder.onnx (ref_codes ≤375×16)` → `voice_emb (1,10,768)`. Kiểm chứng 7/8 giọng có sẵn. Rủi ro: upstream đổi/xoá file → [[D-004]].

## D-004 — Khoá phiên bản để tool không hỏng
ZeroTTS HF `18d6681518a4…`, MOSS-Nano `6aa02b01e445…`, `zerotts==0.1.5`, `onnxruntime==1.32.0`, `transformers==4.57.3`. Nếu tạo repo riêng: mirror trọng số lên HF private, giữ LICENSE/NOTICE.

## D-005 — `meta.json` giọng ghi `ensure_ascii=True`
zerotts đọc meta.json bằng encoding mặc định (cp1252 trên Windows) → dấu tiếng Việt làm crash. Xem [[BUGS#B-004]].

## D-006 — VietSpeak-MOSS: dự đoán vector LIÊN TỤC của MOSS, không dự đoán 16 tầng mã
Giai đoạn 0: decoder MOSS nhận vector liên tục; trần tốc độ decoder 0,125 s/s CPU. Không gian mục tiêu: RVQ 512 chiều (trước `output_proj`), chuẩn hoá theo chiều.

## D-007 — Dùng flow matching, KHÔNG hồi quy L1/L2
Giai đoạn 0: làm mượt/kéo về trung bình mất 50–75% năng lượng dải cao; snap về codebook không cứu được ([[LESSONS#L-002]]). → bắt buộc mô hình sinh mẫu.

## D-008 — (THAY THẾ bởi D-009) Căn chỉnh MAS theo âm tiết @12,5 Hz
v0. Thất bại: khung 80 ms quá thô ([[BUGS#B-008]]).

## D-009 — v1 dùng backbone VietSpeak (G1+G2 đóng băng) + MFA
2026-11-29, thay thế D-008. Đúng công thức VietSpeak đã chạy với 1.510 câu; chỉ thay đầu LPCNet bằng đầu flow matching sinh vector MOSS. `ckpt_D.pt` nạp `weights_only=True`. Chèn `<sil>` ở `bnd==3`, `MIN_FRAMES=2` như VietSpeak.

## D-010 — Lộ trình clone nhanh: "cách A"
Model nhiều giọng có điều kiện bằng vector giọng ZeroTTS (10×768) → giọng mới 30 s không cần train, tốc độ ≈ v1. Điều kiện tiên quyết: v1 đọc đúng chữ. "Cách B" (ZeroTTS làm giáo viên sinh dữ liệu) chỉ dùng khi thiếu ghi âm thật.

## D-011 — Train trên GPU, MFA trên CPU
Head flow matching: GPU (10–30× CPU). MFA/Kaldi chỉ CPU.

## D-012 — Đánh giá bằng Whisper CER, tách nhóm seen/novel
Sau B-008: tai người + một câu ngắn là không đủ. Luôn kiểm cả câu CÓ và KHÔNG có trong dữ liệu train ([[LESSONS#L-001]]).

## D-013 — Đặt tên giọng
Mã giọng không dấu, không cách (`nhongotngao`, `giongadam`, `duyenhamy`); tên hiển thị có dấu trong `voice.json`/`meta.json`.

## D-014 — Repo GitHub công khai
2026-11-29. Người dùng chọn đẩy lên `VietSpeakTTS/testspeakai` dạng **public** (dù quy tắc 8 nói private). Tác giả commit: `VietSpeakTTS <VietSpeakTTS@users.noreply.github.com>` (email ẩn). Hệ quả: không bao giờ commit dữ liệu giọng, model, secret; `.gitignore` chặn sẵn.

## D-015 — Cấu hình chính thức hiện tại của giọng `nhongotngao`
2026-11-29. `ckpt_v1_cfg/step20000.pt` + `dur.pt` + `g2.pt` (cùng thư mục), đọc với **CFG 2,0**, 8 bước, temp 0,8. CER 15,6% trên 10 câu mới.

## D-016 — v1.2: nhánh cao độ riêng (thay thế cấu hình D-015)
Giọng `nhongotngao` dùng `data/nho_ngot_ngao/ckpt_v1_f0/step20000.pt` (+dur.pt, g2.pt cùng thư mục), cfg 2.0, 8 bước, temp 0,8. Train: `train_v1.py --f0 --p-uncond 0.1 --bb bb_v1` (F0 thật lúc train, 30% dùng F0 G2).
Lý do: sửa B-012. Run câu 8: 20,8 → 15,1 cent (gốc 7,6); dịch F0 +5 nửa cung → đầu ra +3,2 (bản cũ +0,0); CER 10 câu 15,8% (cũ 15,6%; step18000 14,0%). Người dùng nghe: chữ "đơn" hết rung.

## D-017 — MỐC "MOSS-Nano" (2026-11-29) — điểm quay lại trước khi thử codec khác
> [!info] Git tag `moss-nano-v1.2`. Quay lại: `git checkout moss-nano-v1.2` (mã + bộ nhớ); dữ liệu/checkpoint không nằm trong git — giữ nguyên các thư mục dưới.

- **Codec:** MOSS-Audio-Tokenizer-Nano `D:\models\moss-audio-tokenizer-nano` (HF commit 6aa02b01…), 48 kHz, 12,5 khung/s, 16 tầng RLFQ. Đầu model sinh vector RVQ 512 chiều liên tục → `output_proj` → decoder.
- **Giọng chính thức:** `data/nho_ngot_ngao/ckpt_v1_f0/step20000.pt` + `dur.pt` + `g2.pt` ([[#D-016 — v1.2: nhánh cao độ riêng (thay thế cấu hình D-015)]]), cfg 2.0, 8 bước Euler, temp 0,8. Dữ liệu: `data/nho_ngot_ngao/{raw,vs_feats,v1,mfa_textgrid,mfa_model.zip}`.
- **Số đo tại mốc:** CER 10 câu mới 15,8% (step18000: 14,0%); run cao độ 15,1 cent (gốc 7,6); tốc độ 0,089 s/s GPU; phổ thiếu trầm −2 dB / ấm −1,3 dB, dư 1–4 kHz; codec khứ hồi ≈ bản gốc (trần chất lượng không phải vấn đề).
- **Điểm yếu còn lại:** khung 80 ms thô → phụ âm/chuyển âm gắt ("đ"), giọng mỏng hơn bản thu.
- **Đang cân nhắc:** WavTokenizer (24 kHz, 75 khung/s, 1 bộ mã) — CHỈ đổi sau phép thử khứ hồi so với MOSS ([[LESSONS#L-001]]). Nếu đổi: ghi D-mới "thay thế D-017".
- v2 cách A (nhiều giọng) đang làm trên MOSS-Nano: `train_v2.py`, `synth_v2.py`, `spk_v2.py`, `pipeline_v2.sh` (chưa chạy thử).
