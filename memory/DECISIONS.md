---
title: Quyết định kỹ thuật
tags: [memory, decisions, adr]
updated: 2026-12-04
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

## D-018 — Ngữ điệu: bản LAI (độ dài G1 + cao độ flow có nhấn) — bổ sung D-016
`ReaderV1(ckpt_v1_f0/step20000.pt)` + `load_prosody("data/nho_ngot_ngao/prosody_st")`, `say(..., cfg=2.0, pros=True, pros_dur=False)`.
Số đo (`eval_pros.py`, 10 câu mới): CER **12,0%** (G1/G2 cũ 15,8%; flow tự sinh độ dài 16,8–20,8%). Độ rộng cao độ mức đặc trưng: G2 80% → flow 105% so với giọng thật. Bộ sinh độ dài flow học thuộc sớm (B-013) → KHÔNG dùng, giữ G1.dur. Dấu nhấn sea-g2p (L-016) giúp thêm ~1 điểm CER.

## D-019 — KHÔNG dùng đầu mã rời rạc song song (thử 2026-11-29)
Xem [[LESSONS#L-017 — Đầu sinh MÃ MOSS rời rạc song song (SoundStorm/MaskGIT) THẤT BẠI trên 1,7 giờ dữ liệu (2026-11-29)]]. Giữ đầu flow (D-016/D-018). Hướng chống "robot" tiếp theo: Vocos-LPC48 + GAN, hoặc thử lại disc khi có dữ liệu nhiều giọng (v2, 3,5 giờ+).

## D-020 — Đường đọc nhanh chất lượng cao = ZeroTTS 8-bit + song song câu (2026-11-29)
Người dùng nghe: ZeroTTS clone nho (mẫu 30 s) "nói tốt và giữ âm tốt hơn rất nhiều" so với VietSpeak v1.2 LAI (x-vector 0,80 vs 0,69). Dùng `tools/zerotts_nhanh.py` (model `D:\models\zerotts_w8`, MatMulNBits 8-bit, 4 câu song song): RTF 0,33–0,35 trên CPU, chất lượng như gốc ([[LESSONS#L-020 — Tăng tốc ZeroTTS trên CPU: nghẽn ở BĂNG THÔNG BỘ NHỚ của local_frame_decode (2026-11-29)]]). Không dùng int8 động (giảm chất lượng). VietSpeak-MOSS vẫn là hướng nghiên cứu cho tốc độ cực cao.

## D-021 — MỖI GIỌNG có G2 (cao độ) + G1.dur (độ dài) RIÊNG, lưu kèm giọng (2026-11-30)
Người dùng nghe Ngọc Huyền: "mỗi giọng có g2 và có độ dài riêng nghe ổn hơn". G2 gốc (`ckpt_D.pt`) học trên giọng Mai: với Ngọc Huyền lệch 244 cent, hữu/vô thanh đúng 73,9% → sau `train_g2_v1.py` 10 vòng: 136 cent, 93,9%.
- VietSpeak gốc: `train_giong_nhanh.sh` bước 6 tinh chỉnh G2 → `train_gpu.py --g2` nạp G2 riêng TRƯỚC khi train đầu LPCNet (đầu học trên đường F0 của G2) và `--train-dur` cho G1.dur; cả hai nằm TRONG `ckpt_lpcnet_*.pt` → `synth.py`/`ke_chuyen.py` tự dùng đúng giọng.
- LiquidCodec/v1: `ReaderV1` tự nạp `g2.pt`, `dur.pt` trong thư mục ckpt của giọng; ngữ điệu flow riêng `data/<giọng>/prosody_st` (`prosody_flow.py --stress`, dur 6000 + f0 12000 bước, chạy song song trên GPU).
- Đầu ra mọi bản chuẩn hoá −16 LUFS như VietSpeak (`chuan_hoa_phat`); LiquidCodec trước đó nhỏ hơn ~7 dB vì dữ liệu train ở −23 dB.

## D-022 — "SaymeAI model" = ZeroTTS 4-bit + bản sửa + bộ chuẩn hoá VietSpeak, đóng gói độc lập (2026-11-30)
Người dùng đặt tên bản ZeroTTS 4-bit nhanh là **SaymeAI model**, đóng gói ở `D:\phanmem\claude\saymeai` (README + CLAUDE.md) để sau này viết API.
- Gồm: model 4-bit + 721 giọng, `saymeai.SaymeAI` (say/say_stream/voices), mọi bản sửa L-024/B-015/B-016, chia đoạn 15 s, song song, −16 LUFS.
- Chuẩn hoá văn bản: **bộ VietSpeak** (`_vsnorm`, MIT) theo yêu cầu người dùng — thay `normalize_vi_text` của ZeroTTS (bộ đó đọc sai SĐT "0912 345 678" → "chín trăm mười hai…", bỏ "đ", không biết TP.HCM/GDP).
- Kiểm: `tests/smoke_test.py` ĐẠT.

## D-023 — VietSpeak-HD được chọn làm hướng chính của VietSpeak (2026-11-30)
Người dùng nghe Sơn Tinh và CÔNG NHẬN `research/vietspeak_hd/nghe/sontinh_hdf0_flow.wav` là tốt.
Cấu hình: chuẩn hoá + âm vị VietSpeak → G1 (độ dài, riêng giọng) → **cao độ từ bộ sinh flow LAI có nhấn** (`prosody_st` riêng giọng) →
MelHead **có nhánh F0** (`mel_head_f0.pt`, L-031) → phổ mel 100 dải 24 kHz, 100 khung/s → **Vocos tinh chỉnh GTA** (`vocos_hd_*.pt`, GAN).
Số đo: CER 4,4%, giống 0,886, độ rộng cao độ 315/320 cent, RTF ~0,35 CPU (~19 triệu tham số). Thay thế LPCNet (16 kHz) và bản LiquidCodec.
Đọc: `synth_hd.py data\<giọng> --head mel_head_f0.pt --flow data\<giọng>\prosody_st --vocos <vocos>.pt`.
Quy trình làm giọng đầy đủ: `research/vietspeak_hd/QUY_TRINH.md` (người dùng gọi loại giọng này là "VietSpeak-HD + flow").

## D-024 — SaymeAI-Flash: nhiều giọng, clone bằng x-vector, không tự hồi quy (2026-11-30)
- **Bối cảnh:** VietSpeak-HD cần train vài giờ/giọng (G2 + dur riêng, [[DECISIONS#D-021 — MỖI GIỌNG có G2 (cao độ) + G1.dur (độ dài) RIÊNG, lưu kèm giọng (2026-11-30)]]); SaymeAI (codec-LM) clone tốt nhưng chậm hơn và có thể bỏ chữ.
- **Quyết định:** thư mục riêng `D:/phanmem/claude/SaymeAI-Flash`. G1 VietSpeak đóng băng (chung) + 3 đầu NHIỀU GIỌNG nhận x-vector 192 (VieNeu speaker_encoder.onnx): DurHead (độ dài), F0Flow (cao độ, 4 bước), MelHeadFlash (mel 100 dải, nhánh F0) -> Vocos 24 kHz hop 240.
  G2 riêng / dur riêng của D-021 được THAY bằng đầu chung có điều kiện giọng; tuỳ chọn tinh chỉnh riêng cho giọng quan trọng.
- **Dữ liệu:** tải sẵn 91 giọng × 300 câu từ `http://103.68.251.92/downvoice/vieneu/` (người dùng cung cấp, thay cho tự sinh bằng SaymeAI — P1 bị dừng); giữ 8 giọng không train để đánh giá clone. Dữ liệu ở `data/flash/`.
- **Đạo diễn:** `*từ*` nhấn (độ dài ×1,25 + cao độ), `[ngắt x]`, `[nhanh x]…[/nhanh]`, `speed`, `cao_do`. Stream: mel từng câu, Vocos theo khúc 50 khung ± 24 khung ngữ cảnh.
- **Đạt khi (P4):** giọng chưa train: giống ≥ 0,75, CER ≤ 6 %, RTF ≤ 0,15 CPU, khúc stream đầu ≤ 150 ms.

## D-025 — SaymeAI-Flash: thói quen nói riêng (nhip.json) đo từ mẫu clone (2026-12-01)
- x-vector mang âm sắc, ít mang tốc độ/ngắt nghỉ/độ rộng cao độ. Lúc clone đo mẫu thật S và bản model tự đọc ĐOẠN CHUẨN M bằng CÙNG bộ đo
  (`saymeai_flash/nhip.py`), lưu chênh lệch: dời cao độ (nửa cung, ±5), giãn cao độ (0,7–1,5), tốc độ (0,75–1,3), giãn lặng dấu phẩy (0,5–2), nghỉ giữa câu.
- Engine chỉnh khi đọc (`theo_nhip=True` mặc định). Giọng đã train không có nhip.json -> giữ như model. Tinh thần [[DECISIONS#D-021 — MỖI GIỌNG có G2 (cao độ) + G1.dur (độ dài) RIÊNG, lưu kèm giọng (2026-11-30)]] nhưng không cần train.
- P3 train trên GPU thuê: gói `D:/phanmem/claude/saymeai_flash_cloud.zip` (`cloud/dong_goi.py`, `cloud/chay_p3.sh`, README_CLOUD.md); P3 lưu mốc mỗi 5 vòng `flash_eXXX_dur_f0_mel.pt` + `bang_val.tsv`.

## D-026 — VietSpeak-HD: MelHead-GAN mặc định, −20 LUFS, tắt hậu xử lý (audit 2026-12-01)
- `synth_hd.py` mặc định `--head mel_head_f0_gan.pt` (= GAN bước 1000 từ `train_mel_gan.py`), `--lufs -20`, cắt lặng/nén đuôi TẮT (chỉ còn tuỳ chọn `--cat-lang`, `--nen-duoi`). Rollback: `--head mel_head_f0.pt`; bản sao lưu `D:/phanmem/claude/backup_audit_20261201/`.
- Vocos giữ **b16000**; bản tinh chỉnh lại theo MelHead-GAN (`vocos_gan_*`) bị LOẠI: mel L1 thấp hơn nhưng nhòe hơn, kém giống hơn ([[LESSONS#L-036]]).
- Quy trình làm giọng HD thêm bước GAN (~3 phút GPU nhà) sau MelHead F0.

## D-027 — Chuẩn hoá: đọc công thức toán / lý / hoá trước mọi luật khác (2026-12-01)
- `LearningAI/shared/vietspeak/frontend/normalizer/rules_formula.py`, gọi đầu `Normalizer._pre` (sau NFC). 3 bước: hoá học -> đơn vị lý -> toán.
- Chỉ động vào đoạn CHẮC là công thức; nghi ngờ thì để luật cũ xử lý (an toàn hơn đọc sai văn thường). Xem [[LESSONS#L-038 — Đọc công thức toán / lý / hoá: bộ thử tự viết KHÔNG đủ, phải chạy văn bản thật (2026-12-01)]].
- Kiểm: `research/so_sanh_g2p/cham_cong_thuc.py` (500) + `chay.py vietspeak` / `cham.py` (1000) + so âm vị trên văn thật. Rollback: bỏ dòng `rf.doc_cong_thuc(...)` trong `_pre`.

## D-028 — Công thức nhiều tầng: LaTeX / UnicodeMath đọc theo cây cú pháp (2026-12-01)
- Chỉ áp cho: khối `$…$` / `\(…\)` / `\[…\]`, hoặc CẢ đầu vào là công thức (không có câu tiếng Việt). Câu thường có công thức ngắn vẫn đi luật dòng D-027.
- Quy ước theo bộ 500 của người dùng: "A hoa", "vectơ", "chỉ số dưới", "có dấu chuẩn"; hoá: "hát chỉ số hai ô", "hệ số hai của", "mang điện tích ba dương", "nồng độ".
- Rollback: `doc_khoi_cong_thuc` trả None (bỏ khối try đầu `doc_cong_thuc`). Kiểm: `cham_500_cong_that.py`.

## D-029 — Từ đọc liền: rút âm tiết không-cuối của tên nhiều âm tiết (2026-12-01)
- Người dùng: "Δ phải đọc liền là đen ta, không tách đen, ta". Đo: không có khoảng lặng; âm "đen" giữ đủ độ dài như từ riêng -> nghe rời.
- Luật chung `LearningAI/shared/vietspeak/frontend/doc_lien.py` (danh sách TU_LIEN: đen ta, an pha, lam đa, ô mê ga, cô sin, vec tơ...), hệ số 0,55 mặc định — người dùng chọn sau khi nghe A/B 0,7 vs 0,55 (1,0 = tắt).
- Dùng ở VietSpeak-HD (`synth_hd.py`) và SaymeAI-Flash (`engine.mel_cau`). saymeai (ZeroTTS, tự hồi quy) KHÔNG áp được (không có độ dài từng âm).
- Đã chốt 0,55 (2026-12-01).
- Bổ sung saymeai (ZeroTTS, 2026-12-01): không chỉnh độ dài được -> VIẾT DÍNH sau chuẩn hoá (`saymeai/engine.py` `_DINH_LIEN`): đenta, bêta, gamma, têta, xíchma, ômêga. Whisper nghe "một từ": "đenta" 3/4 vs "đen ta" 1/4. KHÔNG dính: anpha, lamđa (-> "làm đa" sai thanh), pờxi, épxilon. Chỉ nối khi văn gốc có ký hiệu Hy Lạp tương ứng ("ông Tê ta về" giữ nguyên).

## D-030 — LiquidCodec chạy nhanh: flow 4 bước + MaskGIT 4 vòng + nhiều tiến trình; đọc bằng MỘT môi trường `.venv-codec` (2026-12-02)
- **Cấu hình đọc mặc định cho LiquidCodec:** flow ngữ điệu 4 bước (thay 10), MaskGIT 4 vòng (thay 12), cfg 2,0; sinh mã 8 tiến trình + giải mã 8 tiến trình (1 luồng/tiến trình).
- **Lý do:** đo Sơn Tinh: 34,5 s -> ~7,7 s (RTF 0,33 -> ~0,074), CER 4/6/8/12 vòng như nhau 5,2–5,4% ([[LESSONS#L-046 — Tăng tốc LiquidCodec KHÔNG train lại: 34,5 s -> 7,7 s cho Sơn Tinh 104 s (2026-12-02)]]).
- **Môi trường:** đọc/server chỉ cần `.venv-codec` (+ `sea-g2p==0.11.0`); `.venv-tts` giữ cho train GPU (transformers 4.57 + torch cu118 — không nâng).
- Hướng dẫn: `research/so_sanh_tocdo/LIQUID_NHANH.md`. Việc tiếp: chạy gối sinh/giải, server FastAPI + Docker, ONNX.

## D-031 — Flash: Vocos mặc định = nhiều giọng (vocos_flash.pt) hoặc Vocos gốc; KHÔNG dùng Vocos riêng NH (2026-12-02)
- Thay việc engine tự nạp `model/vocos.pt` (= vocos_hd_b16000 của NH) -> rè mọi giọng, nặng nhất giọng nam ([[LESSONS#L-054 — Tiếng rè của Flash B = Vocos RIÊNG Ngọc Huyền bị dùng cho mọi giọng (2026-12-02)]]).
- Engine: `model/vocos_flash.pt` nếu có, không thì charactr/vocos-mel-24khz. Bản NH giữ ở `model/vocos_nh_hd_b16000.pt` (truyền `vocos=` nếu muốn).
- Chọn bản Vocos tinh chỉnh theo SQUIM PESQ*/SI-SDR* + giống + nghe, không theo mel L1 (L-036).

## D-032 — Thẻ âm phi lời + biểu tượng kiểu Yahoo (2026-12-03)
- Thẻ: [cười] [thở dài] [hắng giọng] [ừm] [shh] [n] (nghỉ n giây). Hướng: **cách 3** — Flash học thẻ như âm vị mới từ bản thu thật (kịch bản `kichban/the_am/kichban_the.txt`, 54 câu/người, đợt thử 5–10 người).
- Người dùng chốt biểu tượng gõ tắt (đổi về thẻ trước khi đọc): `:))` (`:)))`, `=))`, `:D`) = [cười]; `:-<` = [thở dài]; `:-"` = [hắng giọng] (Yahoo "huýt sáo"); `:-?` = [ừm]; `:-$` = [shh]; `[n]` = nghỉ n giây (vd. `[1]`, `[0.5]`); `...` giữ nghĩa dấu câu thường, KHÔNG phải thẻ nghỉ.
- Luật: chỉ nhận biểu tượng đứng riêng (cách/đầu/cuối câu); `:)` một ngoặc KHÔNG nhận (dễ trùng ngoặc văn bản); "2:1" không phải biểu tượng.
- Phần đổi biểu tượng thêm vào engine CÙNG lúc với model có thẻ (trước đó model chưa phát được các âm này).

## D-033 — SaymeAI-LM: model kiểu LM sống song song với Flash (2026-12-03)
- Thư mục mới `D:/phanmem/claude/saymeai-lm/` (README, KIEN_TRUC, HUONG_DAN, CLAUDE). Mới có thiết kế, chưa code.
- Lấy ý tưởng VieNeu/NeuTTS (LM sinh mã âm thanh, clone mồi mẫu, thẻ là token) nhưng **tự train từ đầu, không nạp trọng số VieNeu**.
- Lõi ~120M, tự hồi quy theo khung LiquidCodec 12,5 Hz × 12 mã; front-end + dur + F0 + x-vector lấy từ Flash (dur Flash làm khung chống lặp/bỏ chữ).
- Flash giữ vai trò bản nhanh; LM là bản hay (cảm xúc, thẻ D-032, clone mồi). Đo tốc độ (P1, RTF ≤ 0,3) trước khi train lớn.

## D-034 — Flash Ngọc Huyền CHUẨN: nh_flash + Vocos riêng NH + voicing theo âm vị + PauseHead (2026-12-03)
Người dùng nghe dashboard (ngoc_huyen_vuvmoi_*) và Sơn Tinh: "chuẩn luôn, nghe gần giống y hệt rồi".
Cấu hình chốt cho giọng NH (thay thế D-031 RIÊNG cho NH: dùng Vocos riêng NH vì Vocos gốc ép hop 240 gây kéo lê, L-060):
- `SaymeAI-Flash/model/dem/nh_flash.pt` (697 + thẻ + tinh chỉnh NH), dur_model = CHÍNH file đó (không dùng nh_flash_dur.pt, L-061)
- vocos = `model/vocos_nh_hd_b16000.pt` (hop 240)
- engine `_vuv`: cờ hữu thanh theo âm vị thay vuv G2 (L-062) — mặc định bật (vuv_luat), áp dụng mọi giọng
- PauseHead `model/ngat.pt` (697 giọng, ngưỡng 0) — mặc định bật khi có file
- Tốc độ: toc_do 1,0 (người dùng chọn 2026-12-03, so A/B với 0,97 trên dashboard)
Số đo Sơn Tinh: 6 lỗi Whisper (HD 9), CER 6,3%, giống giọng 0,821. Giọng khác: chờ Vocos nhiều giọng hop 240 + MelHead bám F0 (đợt GPU 2).

## D-035 — Mỗi giọng dùng BẢN RIÊNG của giọng đó + Vocos qua GAN hop 240; clone dùng bản chung (2026-12-04)
Người dùng chốt: "giọng nào dùng riêng của giọng đó và đều được qua GAN để loại kéo lê, chạy đa luồng".
- Engine `_nap_rieng(voice)`: nếu `voices/<giọng>/flash.pt` (DurHead/F0Flow/MelHead) và/hoặc `vocos.pt` có -> dùng; không có (clone) -> bản chung (the_flash + Vocos GAN chung). Đệm 16 giọng trong RAM; tốc độ đọc không đổi.
- Flash riêng 697: model chung đã train trên chính các câu này -> tinh chỉnh ít/không cải thiện (4/6 giọng đầu 0–3%) -> CHỈ lưu khi mel val tốt hơn ≥0,5%. Giọng ngoài train (Quốc Thắng, 40 câu): giống 0,647 -> 0,742, Sơn Tinh 0,655 -> 0,757.
- Vocos: mọi giọng phải qua Vocos GAN hop 240 (chung, rồi riêng từng giọng) — không dùng Vocos gốc (L-060).
- Thay thế D-031 (Vocos mặc định) cho dịch vụ.

## D-036 — Flash DỊCH VỤ = 1 FILE `flash_dichvu.pt` (model chung + Vocos GAN hop 240 + PauseHead v2 + bảng giọng) (2026-12-04)
Người dùng: "làm 1 model chung", bỏ 18 bản Flash riêng (cải thiện < 1–3%).
- `tools/dong_goi_dichvu.py`; file 103,6 MB, 678 giọng (677 + ngochuyen); mỗi giọng {ten, xv[192], nhip{toc_do (hiệu chỉnh theo bản thu), gian_nghi_phay, cao_do_nua_cung, gian_cao_do}} ~2 KB.
- Engine: `SaymeAIFlash("flash_dichvu.pt").say(text, voice="<mã hoặc tên>")`; thư mục voices/ (clone) ưu tiên trước bảng. Nạp 2 s; ~0,1 RTF CPU 8 luồng.
- Model trong gói = the_flash.pt (KHÔNG dùng bản nhấn âm, L-065). Thay thế D-035 phần "bản riêng" (giữ engine._nap_rieng cho giọng có dữ liệu mới sau này).
- Bản sao: SaymeAI-Flash/model/dichvu/flash_dichvu.pt + vocos_gan_chung_b26000.pt.

## D-037 — Flash v2 = MelHead GAN + NSF-HiFiGAN 44,1 kHz (người dùng: "tuyệt vời, sắc, rõ nét, không kéo lê, y giọng thật") (2026-12-04)
- Gói `SaymeAI-Flash/model/dichvu/flash_dichvu_v2.pt` (= flash_dichvu.pt + mel từ MelHead GAN B_s4000), `SaymeAIFlash(..., vocoder="nsf", nsf_dev="cuda")`.
- NSF: openvpi nsf_hifigan_44.1k_hop512_128bin_2024.02 (CC BY-NC-SA — người dùng xác nhận CHỈ dùng local, phi thương mại, tự chịu trách nhiệm); mã DiffSinger (Apache-2.0) ở `saymeai_flash/nsf/`; cầu nối `saymeai_flash/nsf_vocoder.py` (mel 24k HTK -> 44,1k Slaney + F0 Flash). Không dùng cắt lặng (người dùng).
- Tốc độ Sơn Tinh (~100 s): Vocos CPU 11,4 s (RTF 0,11) | SaymeAI thường 2×8 27,5 s (0,29) | NSF CPU 16 luồng 56,9 s (0,56) | NSF GPU RTX 2060 15,2 s (0,15). -> NSF nên chạy GPU.
- Bổ sung D-037 (2026-12-04): MelHead NGUYÊN MẪU + NSF vẫn kéo lê (người dùng nghe sontinh_ngochuyen_NGUYENMAU_nsf) -> MelHead GAN là BẮT BUỘC; NSF không tự sửa. Engine thêm: sàn độ dài âm tiết cuối câu (he_so_cuoi = 1,0 × TB âm tiết khác; thật trung vị 1,34) sửa "mưa về" mất chữ; giọng clone dùng x-vector kNN cho nhịp (L-068).
