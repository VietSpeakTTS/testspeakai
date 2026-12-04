---
title: Nhiệm vụ
tags: [memory, tasks]
updated: 2026-12-04
---

# Nhiệm vụ

> [!info] Đọc khi
> Cần biết làm gì tiếp. Cập nhật ngay khi xong/bắt đầu một việc. Bối cảnh: [[PROGRESS]].

## VietSpeak-HD — chốt bản dùng được (2026-12-01)
- [x] MelHead-GAN mặc định, −20 LUFS, tắt hậu xử lý (D-026, L-037); khử xì; Vocos b16000
- [x] Chuẩn hoá: số, công thức toán/lý/hoá, LaTeX (D-027, D-028) — HD tự dùng vì đi qua front VietSpeak
- [x] 1. Đưa bước 5b (GAN) vào `train_giong_hd.sh` (tự chọn mốc tỉ lệ chi tiết ≈1,075) — hiện lệnh gộp chưa có, giọng mới sẽ thiếu GAN
- [ ] 2. Nghe thử HD đọc công thức + so cùng câu với viXTTS (`vixtts_thu_*.wav`)
- [ ] 3. Dọn ~28 câu NH lệch căn chỉnh rồi train lại G1/flow/MelHead (vài phút GPU nhà)
- [ ] 4. Tốc độ: xuất ONNX (MelHead + flow + Vocos), mục tiêu RTF CPU ~0,1; đọc dòng (stream) theo câu
- [ ] 5. Gói dùng: API/CLI một lệnh đọc file dài (tự chia câu, ghi tên file kèm thời lượng + thời gian gen)
- [ ] 6. (Tuỳ chọn) Nhánh phonation/năng lượng kiểu ViFastTts để thanh điệu chắc hơn — cần A/B
- [ ] 7. (Tuỳ chọn, GPU thuê) NSF-HiFiGAN 128 kênh — gói đã sẵn, chỉ làm nếu còn nghe thấy rè/vọng
- [ ] 8. (Tuỳ chọn) Đọc nốt sách being_nobody từ nhóm 52

## SaymeAI-Flash ([[DECISIONS#D-024 — SaymeAI-Flash: nhiều giọng, clone bằng x-vector, không tự hồi quy (2026-11-30)]])
- [x] Code: config, speaker, khung, models, mel, engine (clone/say/stream/đạo diễn), tools p0–p4, xuat_giong, README, CLAUDE.md
- [x] P0 tải 91 giọng, P2 chuẩn bị (25.217 câu), P3 thử nhanh, nhịp riêng (nhip.json, D-025), gói zip GPU thuê
- [ ] P3 đủ trên GPU thuê (người dùng chạy) -> tải flash.pt + mốc -> xuat_giong -> P4 đánh giá
- [ ] (Tuỳ chọn) đọc nốt sách being_nobody từ nhóm 52; chấm thanh điệu 100 câu khó
- [~] Vocos GAN nhiều giọng HOP 240 (L-060): ĐANG train trên GPU 171.101.229.107:58155 (từ b6000 -> 26000, GTA 23.158 câu/1.368 giọng, ~0,21 s/bước) -> render clone lên dashboard, người dùng nghe chọn mốc
- [x] 2026-12-03/04 sửa: vuv theo âm vị (L-062), PauseHead 697 (model/ngat.pt), hồ sơ giọng (ho_so_giong.py), Vocos riêng NH cho NH (D-034), dashboard so sánh (bang_giong/web_bang)
- [x] MelHead bám F0 (p3f_mel_f0) — xong, KHÔNG dùng làm chính (L-063), giữ model/f0/the_f0.pt
- [~] Bản RIÊNG từng giọng (D-035): Flash riêng 677 giọng (p5_rieng.py, 4 tiến trình, chỉ lưu khi mel val tốt hơn ≥0,5%) — đang chạy
- [ ] Vocos GAN RIÊNG từng giọng (p4_vocos.py --nhe --tu <last.pt chung> --val 3 --am-d 0), chạy song song, sau khi Vocos chung xong
- [ ] Bản riêng cho 300 giọng kịch bản đầy đủ (2.411 câu/giọng) khi 2 VPS sinh xong — Flash riêng + Vocos riêng (có tác dụng thật hơn 697 vì dữ liệu mới)
- [ ] Engine dịch vụ: cài voices/<giọng>/{xv.npy, nhip.json, flash.pt?, vocos.pt?} cho cả 697 giọng (engine._nap_rieng đã hỗ trợ)
- [ ] Áp các sửa hôm nay sang VietSpeak-HD và SaymeAI-LM (vuv theo âm vị, ngắt giữa từ)
- [ ] Đo tốc độ công bằng Flash vs HD (nhiều tiến trình)
- [ ] Người dùng quyết: chuyển repo testspeakai (public) sang private
- [ ] Nhắc người dùng HUỶ máy Vast 171.101.229.107:58155 khi xong
- [ ] API (FastAPI) giống saymeai/api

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
- [x] Đo tốc độ trên CPU (2026-11-30: VietSpeak gốc RTF 0,20; ZeroTTS 4-bit 0,24–0,54; LiquidCodec 0,35 — `research/so_sanh_tocdo/`)
- [ ] (Tuỳ chọn) Phép thử khứ hồi WavTokenizer 75 khung/s vs MOSS-Nano trên 20 câu — xem [[DECISIONS#D-017]]
- [x] Chống run (B-012): train đầu với F0 điều kiện mạnh (F0 thật lúc train, G2 lúc đọc), kiểm bằng phép dịch F0

## Sau đó
- [x] v2 nhiều giọng cách A (vector ZeroTTS, 20 giọng): đọc rõ nhưng âm sắc chỉ 0,32–0,55 ([[LESSONS#L-019 — Thước đo âm sắc đúng: x-vector VieNeu `speaker_encoder.onnx` (192 chiều) (2026-11-29)]]) — cần nhiều giọng hơn hẳn
- [x] Dùng lại `mfa_model.zip` với `mfa align` cho giọng mới — song song 12 tiến trình, 3091 câu ~3 phút ([[LESSONS#L-023 — Train VietSpeak gốc NHANH: song song + GPU theo lô (2026-11-30)]])
- [x] Gộp pipeline VietSpeak gốc thành 1 lệnh: `sh research/vietspeak_nhanh/train_giong_nhanh.sh <giọng>` (~10–20 phút, G2 + độ dài riêng — [[DECISIONS#D-021 — MỖI GIỌNG có G2 (cao độ) + G1.dur (độ dài) RIÊNG, lưu kèm giọng (2026-11-30)]])

## ZeroTTS
- [x] Tối ưu CPU: 4-bit MatMulNBits + đọc song song đoạn 15 s (`tools/zerotts_nhanh.py`, `D:\models\zerotts_w4`) — [[DECISIONS#D-020 — Đường đọc nhanh chất lượng cao = ZeroTTS 8-bit + song song câu (2026-11-29)]], L-020/L-021
- [x] Sửa hụt chữ cuối / tiếng lạ đuôi câu / dừng sớm / dấu câu ([[BUGS#B-015 — ZeroTTS cắt ngang chữ cuối câu ("dáng đi" nghe hụt)]], [[BUGS#B-016]])
- [ ] **Chấm phép thử bỏ chữ 100 câu** (đã sinh `research/thu_bo_chu/{goc,sua}`, chưa chấm — người dùng bảo dừng): `.venv-tts\Scripts\python research\thu_bo_chu\cham.py goc sua`
- [ ] (Tuỳ chọn) Chế độ "kiểm tra kỹ": nhận dạng lại từng câu, thiếu chữ thì đọc lại (chậm hơn 30–50%)
- [ ] Giới hạn `max_frames` theo số âm tiết để chặn đọc lan man
- [ ] Bộ cài 700 giọng: bỏ preview.wav (480 KB/giọng) hoặc nén ogg — vector giọng chỉ 30 KB

## LiquidCodec / bản gộp (đề xuất, chờ người dùng)
- [ ] Quy trình train nhanh 1 lệnh cho LiquidCodec (~25–30 phút/giọng; tự dừng sớm theo val) — đã đề xuất, chưa làm
- [ ] Hướng gộp VietSpeak (độ dài/G2/flow) + ZeroTTS (vector giọng, codec 48 kHz) — đã phác, chưa làm
- [ ] Vocos-LPC48 (vocoder GAN 24–48 kHz cho VietSpeak, ước 6–14 giờ GPU) — chờ quyết định

## Giọng caudai (707 giọng, [[LESSONS#L-025 — Clone hàng loạt 707 giọng caudai + gán thông tin tự động (2026-11-30)]])
- [x] Tải, phân tích, đặt tên mới, JSON + HTML, cài vào ZeroTTS (gốc/4-bit/8-bit) + nghe thử
- [ ] Miền/tuổi đang là ước đoán yếu (miền ~60%, 481 "chưa rõ"): bộ phân loại dùng đặc trưng Whisper, hoặc thêm ô sửa tay trên HTML
- [ ] Quyền sử dụng giọng nguồn chưa rõ → chỉ dùng nội bộ

## Dọn dẹp
- [ ] `data/ngochuyen/v1` là bản chép của `liq/` (dùng cho G2/flow) — có thể bỏ khi xong
- [ ] `voice_samples/duyen_ha_my/` (749 clip, 210 MB, chỉ dùng 9) — hỏi người dùng trước khi xoá
- [ ] `C:\Users\Admin\Documents\MFA\` (file tạm MFA) sau khi xong v1
- [ ] Checkpoint v0 `data/nho_ngot_ngao/ckpt/` (~330 MB mỗi file)

## VietSpeakHD-LPCNet + tốc độ + VSA-TTS V2 (2026-12-02)
- [x] VietSpeakHD-LPCNet: flow F0 + đầu nghe theo F0 (`train_f0_that.py`, L-041), phát 4 luồng; bản train trên `raw_saymeai` (`data/ngochuyen_sm`, file 10)
- [x] Đo tốc độ công bằng HD / HD-LPCNet / LiquidCodec / saymeai + CPU/RAM (L-042, L-044); sửa B-017 (HD 1 luồng); HD nhiều tiến trình + Vocos theo đoạn (L-043)
- [ ] Người dùng nghe file 7/8/9/10/11 (thư mục so_sanh_sontinh_hd_vixtts) + 6 dấu (D:/phanmem/claude/thu_6_dau)
- [ ] VSA-TTS V2: chờ duyệt E0 (thước đo lỗi thanh) + E1 (khứ hồi codec: CER/TER/F0/phonation), ~2 giờ; sau đó E3 phonation, E4 ablation (~5 giờ GPU)
- [ ] HD đọc âm tiết đơn lẻ yếu (á không lên, ạ mất, quá ngắn): độ dài tối thiểu cho câu 1–2 âm tiết
- [ ] saymeai: `say()` giữ cả bài trong RAM — thêm ghi dần cho truyện dài
- [ ] Thanh điệu (L-045): bật A2 (`--khuon`) cho HD? (nữa 17->19/20); tinh chỉnh MelHead bám F0 vùng thấp (~30–60 phút GPU) — chờ duyệt
- [x] LiquidCodec nhanh không train lại (D-030, L-046, `research/so_sanh_tocdo/LIQUID_NHANH.md`): 34,5 s -> 7,7 s Sơn Tinh; 1 môi trường `.venv-codec` đủ để đọc
- [ ] LiquidCodec: sinh + giải gối nhau 1 môi trường -> server FastAPI + Docker -> ONNX; khứ hồi P0 (giữ thanh?)
- [ ] SaymeAI-Flash: sửa R6 (MFA đa giọng + cổng lọc) — chờ duyệt

## SaymeAI-Flash R6 (MFA đa giọng) + LiqFlash (2026-12-02)
- [x] Gióng R6 + cổng lọc — xong 2026-12-02: âm tiết <40 ms 4,62% -> 0,05%, âm vị 1 khung 14,5% -> 0,2%, bỏ 56 câu
- [x] Mã hoá Liquid đủ 25.217 câu (`p2liq_ma_hoa.py --giong tat_ca`) — xong 2026-12-02 (25 phút)
- [x] `p2r6_npz.py` -> npz_r6: 25.164 câu (66 phút) — xong 2026-12-02
- [x] A/B ab_liq10 vs ab_mel10 — xong 2026-12-02, L-048: B nhanh 3,8×, CER tốt hơn; A giống giọng hơn
- [ ] Commit tool mới + sửa `p3_train.py` trong repo SaymeAI-Flash
- [x] Gói máy thuê bản A: `D:/phanmem/claude/saymeai_flash_cloud_r6.zip` (1,62 GB), đã chạy thử độc lập
- [x] Train A 83 giọng trên Vast 5090 (52 phút) + chấm — L-050, chọn e029 `model/flash_liq/liq.pt`
- [ ] Sau A: bản B + GAN (`p3b_mel_gan.py` cần `--npz`/`--init`, nối vào chay_p3.sh)
- [ ] Engine Flash đa tiến trình theo câu (như HD L-043), đo cps
- [ ] Ghép lô đa tiến trình / tính sẵn cho p3liq_thu.py + p3_train.py (L-049) — trước khi train 500 giọng
- [ ] Kịch bản 500 giọng: nhận danh sách giọng thật (mã, giới tính, miền) -> chạy lại `p0_chia_kich_ban.py --giong <file>`; cân nhắc thêm câu cho vần thiếu (oao, oap, oăm, uyn)
- [x] B 83 giọng + GAN trên Vast (L-051) — mốc `model/flash_r6/gan/B_s1500.pt`, `B_s2000.pt`
- [ ] Nghe/chấm B GAN (s1500 vs s2000) vs A cùng bộ câu + Sơn Tinh Ngọc Huyền 4 tiến trình
- [ ] Engine Flash: tích hợp đa tiến trình (bench: B RTF 0,050, A 0,095 với 4 tiến trình)
- [x] Chấm A vs B+GAN (L-052): chọn B `model/flash_r6/gan/B_s1500.pt` (+ flash_dur.pt) — chờ người dùng nghe xác nhận
- [-] Flash B: tinh chỉnh Vocos nhiều giọng (P4, D-031, L-054) — NGƯỜI DÙNG HUỶ 2026-12-03 ở bước ~6000/20000 (nhường GPU cho SaymeAI-LM P2); mốc tốt nhất b4000 còn trong model/vocos_ft/. Trước đó: chạy GPU nhà: chay_p4_vocos.sh -> model/vocos_ft/; chọn bản bằng cham_re + cham_on_dinh rồi chép thành model/vocos_flash.pt
- [ ] Train Flash 500 giọng (ước tính 2026-12-02, cần đo lại giờ dữ liệu hiện tại): kịch bản chia_500 = 126 h (~6,1× dữ liệu 83 giọng: 25.220 câu × 2,97 s = 20,8 h, đo 2026-12-03).
  Dung lượng: wav 24 kHz 16-bit ~22 GB (44,1 kHz ~40 GB); gói đặc trưng npz (không liq) ~8–9 GB; Vast nên thuê ổ ≥ 60 GB.
  Thời gian: MFA SAT tại nhà ~3–4 h; tạo npz vài giờ; GPU thuê: B chặng 1 ~3,5 h (20 vòng; ~1–1,5 h nếu sửa ghép lô L-049) + GAN ~20–30 phút + Vocos nhiều giọng (P4) ~1–2 h => ~5–6 h GPU.
  Thứ tự: sửa ghép lô (L-049) -> MFA -> npz -> đóng gói -> B -> GAN -> P4 Vocos -> chấm (cham_on_dinh, cham_re, CER) so VieNeu.
- [~] P1b dữ liệu 500 giọng bằng SaymeAI (2026-12-03): `SaymeAI-Flash/tools/p1b_sinh_500.py` -> `D:/phanmem/claude/data_train/<giọng>/raw/<muc>.wav|.txt` (48 kHz), kịch bản chia_500 + 1 câu bổ sung vần hiếm (oao, oap, oăm, uyn, ưn). 250 nam + 250 nữ cd_*, giữ lại 10 (chon_giong.json, bang_giong.tsv). CPU RTF ~0,32 -> ~40 h; tiến độ `data_train/tien_do.log`; chạy lại được. Sau đó: lọc Whisper CER -> MFA đa giọng -> npz.
- [ ] (Đề xuất, chờ người dùng) Flash 500 giọng: thử điều kiện giọng = voice_emb SaymeAI (1×10×768, có sẵn `saymeai/model/voices/cd_*/voice.npz` cho cả 500 giọng) thay/kèm x-vector 192 VieNeu. So 3 cách (xv / voice_emb / cả hai) trên giọng giữ lại; clone chậm hơn (MOSS-Nano encode) nhưng giấy phép rõ hơn (MIT/Apache) và khớp đúng điều kiện của thầy.
- [ ] SaymeAI-LM (D-033, `D:/phanmem/claude/saymeai-lm/HUONG_DAN.md`): P0 khung code -> P1 đo tốc độ -> P2 train 20 giọng -> P3 697 giọng (GPU thuê, hỏi trước) -> P4 thẻ + clone -> P5 A/B Flash -> P6 ONNX
