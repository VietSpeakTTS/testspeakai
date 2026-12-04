---
title: Tiến độ
tags: [memory, progress]
updated: 2026-12-04
---

# Tiến độ

> [!info] Đọc khi
> Bắt đầu phiên mới, hoặc cần biết "đang tới đâu". Việc còn lại ở [[TASKS]].

## Trạng thái hiện tại (2026-11-30)
- **Đường đọc khuyên dùng:** ZeroTTS 4-bit `tools/zerotts_nhanh.py` (RTF 0,24 song song / 0,54 tuần tự, 48 kHz, CER ~5,8%, đã sửa đuôi câu B-015/B-016). Giọng: 11 có sẵn + `nho_clone`, `ngochuyen` (Ngọc Huyền), `adamdai` (Adam dai).
- **VietSpeak gốc (LPCNet):** train 1 lệnh `research/vietspeak_nhanh/train_giong_nhanh.sh` (~10–20 phút, song song + GPU theo lô, G2/độ dài riêng D-021). Ngọc Huyền: CER 8,2%, giống 0,793, RTF 0,20 nhưng 16 kHz (mỏng).
- **LiquidCodec (VietSpeak + mã Liquid, L-022):** nho CER 7,2%; Ngọc Huyền 12,1% (g2+flow). RTF 0,35 chưa tối ưu. Chưa thắng.
- **VietSpeak-MOSS v1.2 (D-016/D-018):** mốc tag `moss-nano-v1.2`; robot/nhòe; dừng phát triển.
- **v2 clone cách A:** âm sắc 0,32–0,55 → chưa đạt.
- **Đang dở:** chấm 100 câu bỏ chữ (`research/thu_bo_chu`); quyết định hướng tiếp (quy trình nhanh LiquidCodec / bản gộp / Vocos-LPC48).
- Thư mục so sánh nghe: `research/so_sanh_ngochuyen_sua`, `so_sanh_vietspeak_liquid`, `so_sanh_adam_dai`.

<details><summary>Trạng thái cũ 2026-11-29</summary>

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

</details>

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
- Bộ sinh ngữ điệu flow (`prosody_flow.py`, `stress_vi.py`, `eval_pros.py`): 7 cấu hình. Thắng: LAI độ dài G1 + cao độ flow có nhấn, CER 12,0% (tốt nhất từ trước tới nay; cũ 15,8%) → D-018. Người dùng vẫn thấy giọng "robot", LPCNet nghe thật hơn nhưng mỏng → đề xuất Vocos-LPC48 (26 đặc trưng: 18 dải 0–8k + 6 dải 8–24k + logF0 + vuv; GAN; 21 giọng). Bản Qwen3 train xong 20k (`ckpt_q3`), chưa chấm. MFA v2 đang chạy lại với beam rộng (B-014).
- v2 cách A train xong 30k bước (`data/v2/ckpt_v2`, 21 giọng, 3,49 giờ). Clone 3 giọng chưa học: đọc rõ (CER 5–24%), cao độ khớp giọng thật; độ giống âm sắc CHƯA đo được (L-018) → cần nghe + bộ xác minh người nói.
- 2026-11-29: Đo âm sắc clone v2 bằng x-vector VieNeu (L-019): adam 0,55, duyen 0,32, tuong_vy 0,40 (cùng người 0,94, khác người 0,33) → âm sắc chưa giống, bị kéo về giọng train gần nhất.
- 2026-11-29: So tai + x-vector: ZeroTTS clone nho (mẫu 30 s) 0,80 > VietSpeak v1.2 LAI 0,69; người dùng xác nhận ZeroTTS nói tốt + giữ âm tốt hơn rất nhiều (file out_v1/disc_vs_flow/0_zerotts_clone_nho.wav). ZeroTTS CPU: 16,8 s cho 14,6 s audio.
- 2026-11-29: Tăng tốc ZeroTTS CPU ~3,4× giữ chất lượng (L-020, D-020): `tools/zerotts_nhanh.py`, model `D:\models\zerotts_w8`. Demo out_v1/disc_vs_flow/0c_zerotts_nhanh_8bit_songsong.wav (14,7 s audio / 4,9 s; gốc 16,8 s).
- 2026-11-29: 1 câu 33 chữ: gốc 9,75 s (RTF 1,32) → 8-bit 5,17 s (0,71) → 8-bit + tách phẩy song song 4,1 s (0,55; nhanh 2,4×). `zerotts_nhanh.py --tach-phay`; giới hạn bởi vế dài nhất.
- 2026-11-29: ZeroTTS 4-bit (L-021) thành mặc định `zerotts_nhanh.py`; bỏ tách câu/phẩy theo phản hồi người dùng; thử LiquidCodec khứ hồi.
- 2026-11-29: Thử Piper giọng Việt (`research/piper/thu_piper.py`, `.venv-piper`, `D:\models\piper-vi`): vais1000-medium 22 kHz RTF 0,066 CER 2,6% (4 câu); 25hours 16 kHz 0,051 / 15%; vivos 0,039 / 18,5%. So: ZeroTTS 4,3%, VietSpeak v1.2 12,4%. Đang train `train_liq.py` (LiquidCodec, ckpt_liq).
- 2026-11-29: Clone giọng **Ngọc Huyền** (`ngochuyen`) vào ZeroTTS từ 30 câu đầu (30 s) của http://103.68.251.92/kichbanfull2/ngochuyen/ (3091 câu, 48 kHz; mẫu ở `voice_samples/ngochuyen*`). Đã chép vào zerotts_w4/w8. Demo out_v1/disc_vs_flow/ngochuyen_zerotts_4bit.wav.
- 2026-11-30: Bản thử LiquidCodec (L-022): CER câu mới 7,2%, giống nho 0,787 (v1.2: 12%, 0,69; ZeroTTS 0,80). File nghe out_v1/liq_thu_6k, liq_thu_20k. Pipeline VietSpeak gốc Ngọc Huyền đang chạy (`pipeline_ngochuyen.sh`, data/ngochuyen).
- 2026-11-30: VietSpeak gốc giọng Ngọc Huyền train xong theo quy trình nhanh (~17 phút, L-023). Nghe: research/vietspeak_nhanh/out_ngochuyen/. Người dùng cho phép chạy lpcnet.dll/lpcnet_demo.exe của LearningAI.
- 2026-11-30: So sánh Ngọc Huyền 19 câu (`research/so_sanh_vietspeak_liquid`): VietSpeak gốc CER 7,6% giống 0,786 RTF 0,20 (16 kHz); ZeroTTS 4-bit 6,4% / 0,781; LiquidCodec bước 4000 (val tốt nhất ~3000–4000) 12,7% / 0,767 — thiếu G2 fine-tune + ngữ điệu flow riêng giọng (nho có cả hai).
- 2026-11-30: G2 + flow riêng Ngọc Huyền (D-021). 19 câu: VietSpeak g2 riêng CER 8,2% giống 0,793 cao độ 97%; ZeroTTS 6,4%/0,781/102%; Liquid g2+flow 12,1%/0,777/105%. Chuẩn hoá −16 LUFS mọi bản trong research/so_sanh_vietspeak_liquid.
- 2026-11-30: Tốc độ CPU 19 câu Ngọc Huyền (~50 s audio): VietSpeak gốc RTF 0,20 (luồng không ảnh hưởng); ZeroTTS gốc 1,27; ZeroTTS 4-bit 0,54 (lần lượt) / 0,24 (4 câu song song); LiquidCodec 0,35 (sinh mã 0,287 + giải mã 0,061; chưa tối ưu). Script: research/so_sanh_tocdo/.
- 2026-11-30: Clone **Adam dai** (`adamdai`) vào ZeroTTS từ 2 đoạn câu dài (21,6 s + 21,9 s, ghép cắt 30 s; nguồn http://103.68.251.92/downvoice/caudai/vieneu/adam%20top%20top/, mẫu ở voice_samples/adam_dai). 19 câu: CER 4,5%, giống Adam thật 0,769 (đoạn 1: 4,9%/0,763; đoạn 2: 4,5%/0,764; giongadam cũ 4,4%/0,750). Nghe: research/so_sanh_adam_dai.
- 2026-11-30: Clone 707 giọng caudai vào ZeroTTS (gốc/4-bit/8-bit, mã `cd_<tên mới>_xxxx`) + JSON + HTML (data/caudai/html/index.html). Miền/tuổi là ước đoán (L-025).
- 2026-11-30: Đóng gói **SaymeAI model** ở D:\phanmem\claude\saymeai (D-022).
- 2026-11-30: VietSpeak-HD bản thử (L-029); gói GPU thuê D:\phanmem\claude\vietspeak_hd_cloud_ngochuyen.tar (551 MB).
- 2026-11-30: Thử ZONOS3-Mini (L-030): CER 6,3–6,5%, RTF 3,8–116 trên CPU → loại.
- 2026-11-30: Người dùng nghe Sơn Tinh: **sontinh_liquid_ngochuyen.wav (LiquidCodec + G2 riêng + ngữ điệu flow LAI có nhấn)** hay nhất — dù CER 11% (cao hơn HD 5,0%, SaymeAI 4,3%). Giả thuyết: ngữ điệu flow (lên xuống rõ) quan trọng với tai hơn độ rõ chữ.
- 2026-11-30: VietSpeak-HD + nhánh F0 + ngữ điệu flow: Sơn Tinh CER 4,4%, cao độ 315/320 cent, 24 kHz (L-031). Người dùng thích bản có ngữ điệu flow.
- 2026-11-30: train_giong_hd.sh (một lệnh bước 1–5), flow 4 bước (RTF ~0,2), GTA từ MelHead F0, huongdan.html (L-032).
- 2026-11-30: SaymeAI say_stream_nhanh(): chờ ~0,5–0,65 s, không ngắt quãng (L-033).
- 2026-11-30: API SaymeAI (FastAPI) ở D:\phanmem\claude\saymeai\api: /tts (+cache), /tts/stream (byte đầu ~0,6 s), WS /ws/tts, /tts/dao_dien, trang thử http://127.0.0.1:8000/; tests/test_api.py 9/9 ĐẠT.
- 2026-11-30: API clone giọng SaymeAI: POST /voices/clone (multipart, bắt buộc dong_y), DELETE /voices/{ma} (chỉ giọng API tạo); clone ~35 s CPU (mẫu 30 s); test_api 15/15 ĐẠT.

### 2026-12-01 — SaymeAI-Flash chạy thông + Vocos HD mới
- Vocos HD (thuê GPU, train lại GTA mới): Sơn Tinh `b16000_val0.4446_mel0.368` CER 4,3 %, giống 0,897 (tốt nhất, hơn bản công nhận 4,4 %/0,886); b5000 4,5 %/0,882; best(b9000) 4,5 %/0,887.
- SaymeAI-Flash ([[DECISIONS#D-024 — SaymeAI-Flash: nhiều giọng, clone bằng x-vector, không tự hồi quy (2026-11-30)]]): dữ liệu tải 91 giọng × 300 câu (P1 tự sinh bị dừng); P2 24 giọng: 5117/5120 câu dùng được (MFA ~5 phút).
  Thử nhanh P3 (5 giọng, 3 vòng, RTX 2060): 0,3 phút/vòng/1400 câu, loss giảm đều. Engine: RTF 0,109 CPU, stream khúc đầu 290 ms, clone 1 s; độ giống clone 0,20 (model thử quá nhỏ — chờ bản đủ).
  Đang chạy `SaymeAI-Flash/chay_dem.sh`: P2 đủ giọng -> P3 40 vòng (~4 giờ) -> xuat_giong -> P4.
- 2026-12-01 02:40: P2 xong 91 giọng (25.217 câu). Gói train GPU thuê `D:/phanmem/claude/saymeai_flash_cloud.zip` (1,33 GB) — chờ người dùng train P3 trên Vast rồi tải `flash.pt` + mốc e020/e030 về -> xuat_giong + P4.
- Chấm thanh điệu Sơn Tinh (`research/vietspeak_hd/cham_thanh.py`): SaymeAI 2,0 % / HD b16000 2,3 % / HD công nhận 2,0 % / VietSpeak gốc 2,8 % / VieNeu 1,0 % (391 từ — chênh 1 từ là nhiễu).
- Đọc sách 79,5k từ bằng HD + flow: dừng ở 51/81 nhóm (3,39 giờ âm thanh, RTF 0,239 ≈ 14 phút/giờ) -> `nghe/being_nobody_vietspeak_hd_tam.wav`.
- Chuẩn hoá đọc công thức (D-027): bộ 500 công thức toán/lý/hoá 500/500, bộ 1000 cũ 1000/1000, văn thật 10.023 câu chỉ đổi 3 câu (đều tốt hơn). Đo hậu xử lý HD bằng công cụ (L-037): giữ tắt.
- Công thức nhiều tầng (D-028): bộ 500 người dùng giống lời chuẩn 26%→64% (LaTeX), 24%→62% (chữ thường), 0 ký hiệu sót; 1000/1000 + 500/500 giữ nguyên; văn thật 10.023 câu chỉ 3 câu đổi (tốt hơn).
- Lệnh gộp `train_giong_hd.sh` đã có bước GAN 5b (tự chọn mốc). Thử phần chọn mốc trên Ngọc Huyền: chọn s1000 (net 1,08) — khớp mốc đã kiểm chứng.

### 2026-12-02 — VietSpeakHD-LPCNet tinh chỉnh + so sánh raw/raw_saymeai
- So sánh 3091 câu: raw giống 0,843 / CER 11,7%; raw_saymeai 0,759 / 10,6% -> train dùng raw. 17 câu nghi lệch: `data/ngochuyen/cau_nghi_lech_loi.txt` (đa số lỗi Whisper).
- VietSpeakHD-LPCNet: đầu F0 (`ckpt_lpcnet_f0.pt`, L-041) -> file 9 Sơn Tinh CER 2,7%, giống 0,910, RTF 0,13 (4 luồng). Chờ người dùng nghe 7/8/9.
- Tốc độ: HD sửa B-017 + 4 tiến trình -> Sơn Tinh 7,3 s (RTF 0,07; cũ 29 s). saymeai nhanh nhất RTF 0,35, RAM 5,4 GB; LiquidCodec 0,33; HD-LPCNet 0,11 (RAM 0,7 GB). Đang đọc D:/truyen.txt (~4,5–5 giờ) bằng HD 8 tiến trình.
- LiquidCodec nhanh (D-030): Sơn Tinh 34,5 s -> 7,7 s, không train lại; đọc chỉ cần `.venv-codec`. Thanh điệu HD (L-045): A2 giúp "nữa" 17->19/20; gốc lỗi = MelHead nén cao độ thấp.
- SaymeAI-Flash R6 + LiqFlash (11:24 MẤT ĐIỆN giữa chừng): MFA đa giọng `model_r6.zip` train xong (40 phút); gióng 6/12 nhóm xong (s0,1,4,7,8,9); mã hoá Liquid 12.632/25.217 câu (không file hỏng). Chạy tiếp lại cả hai (log `SaymeAI-Flash/p2r6_tiep.log`, `p2liq_tiep.log`, MFA phải giữ `-n 12`). Sau đó: `p2r6_npz.py` -> `p3liq_thu.py` (A/B LiqFlash vs MelHeadFlash+Vocos, 10 giọng) -> `p3liq_danh_gia.py`. Code các tool này chưa commit (repo SaymeAI-Flash).
- Vast RTX 5090 (ssh3.vast.ai:24051, 30 nhân thật — nproc báo 256): train LiqFlash 83 giọng npz_r6, `--luu-moi 1`, ~1,65 phút/vòng (~50 phút/30 vòng). GPU chỉ bận 0–2%: ghép lô Python nghẽn GIL (L-049).
- Kịch bản 500 giọng: `SaymeAI-Flash/tools/p0_chia_kich_ban.py` -> `D:/phanmem/claude/kichban/chia_500/` (500 file, 15 phút/giọng, 126 giờ; mỗi mục 3–29 lượt, trung vị 29; mỗi giọng đủ 6 thanh, 382–571 vần×thanh). Kịch bản gốc 2.407 mục / 5 giờ / 3.382 âm tiết; thiếu vần oao, oap, oăm, uyn, ưn.
- LiqFlash 83 giọng clone giọng chưa train (hong_nhung, huu_phuoc; 1 câu mẫu): `SaymeAI-Flash/tools/thu_liq_clone.py` -> `thu_clone_liq/`, RTF 0,13–0,14, clone 0,6–0,8 s. **Người dùng nghe: "có vẻ giống"** (2026-12-02). Lỗi thanh: "đá"->"đã", "ly"->"lý" (DurHead/F0Flow còn từ flash.pt cũ).
- Clone LiqFlash với DurHead/F0Flow R6 (chặng 1 B đang train, F0Flow vòng 35, DurHead vòng 11; `model/flash_r6/flash.pt` = gon_r6 + mel cũ): "sữa đá" đúng ở cả 2 giọng (cũ "đã"), "nổi" đúng; còn "ly"->"lĩ/lị", "núi"->"nụi" (nữ), "xưa"->"dưa" (nam). File `thu_clone_liq/*_r6/`.
- Vast: proxy ssh3.vast.ai:24051 có lúc chỉ 1–17 KB/s; SSH THẲNG `root@171.101.229.107 -p 59135` (env PUBLIC_IPADDR + VAST_TCP_PORT_22) tải 11 MB trong vài giây -> luôn dùng đường thẳng để tải.
- Flash A (LiqFlash83 + DurHead/F0Flow R6 vòng 11/35) clone Ngọc Huyền từ 1 câu 5,2 s (`raw/1069.wav`, giọng KHÔNG có trong 91 giọng train) đọc Sơn Tinh dài: 110,2 s, gen 15,4 s (RTF 0,14), **CER 3,3%** (HD Vocos 4,3%, HD-LPCNet 2,7%). Lỗi hay gặp: thanh cuối từ thành nặng (ả->ạ, ta->tạ, hô->hộ, ngô->ngộ, tú->tụ), s/x->d (suy->duy, xứng->dứng), ch->tr.
- B chặng 1 (MelHeadFlash+DurHead+F0Flow, npz_r6, 40 vòng, 75 phút Vast) xong: val mel tốt nhất 0,1776 -> `SaymeAI-Flash/model/flash_r6/{flash.pt, flash_dur.pt, flash_last.pt, p3_mel.log}`. GAN trên Vast không chạy do CRLF (B-018) -> chạy GAN ở máy nhà (~13 phút, 3000 bước).
- Đa tiến trình (`tools/bench_tien_trinh.py`, Sơn Tinh 110 s, Ngọc Huyền clone): B 1->4 tiến trình 18,5 s -> **5,4 s (RTF 0,050)**; A 34,0 s -> **10,5 s (RTF 0,095)** (sinh mã 6,1 + giải Liquid 4,4). Khởi động pool 5–8 s (một lần).
- 2026-12-02 (tối): so sánh HD / SaymeAI / VieNeu / Flash A,B về độ ổn định giọng, tốc độ, đa tiến trình, stream, tham số (L-053). Phát hiện rè của Flash B do dùng Vocos riêng NH (L-054, D-031) -> engine về Vocos gốc; đang tinh chỉnh Vocos nhiều giọng trên GPU nhà (`chay_p4_vocos.sh`). Người dùng nghe: Vocos NH với giọng NH trong hơn Vocos gốc. Lập ước tính train 500 giọng (TASKS).

### 2026-12-03 (tối) — P1b chuyển lên 2 VPS Vultr
- 2 máy CPU Optimized 32 vCPU/64 GB (45.63.69.214 = giọng 21–260; 216.128.150.231 = giọng 261–500), RTF 0,066 (máy nhà 0,387). tmux `gen`, web tiến độ cổng 80 (`tools/web_tien_do.py`, nghe file cần mật khẩu — chỉ lưu trên VPS).
- Thêm 197 giọng `cd_*` còn lại (`data_train/chon_giong_them.json`, `kichban/chia_them/giong/giong_501..697`, ~64 mục ≈ 5 phút/giọng, mỗi mục kịch bản giờ được 29–30 giọng đọc). tmux `them` tự chạy sau `gen`; web cổng 81.
- Khi xong: chuyển FLAC 24 kHz trên VPS rồi tải về; NHỚ xoá 2 VPS. Giọng 1–20 nằm ở máy nhà.
- 2026-12-03: SaymeAI-LM P0 phần âm thanh (`saymeai-lm/saymeai_lm/am_thanh.py`, `xvector.py`, `tools/thu_am_thanh.py`): LiquidCodec mã hoá RTF ~0,014, giải RTF ~0,065 (4 luồng); stream giải theo đoạn 25 khung + ngữ cảnh 16 lệch ≤0,6% so nguyên câu (ngữ cảnh 8 lệch 14–29%); fbank Kaldi bằng numpy khớp torchaudio (x-vector cos 1,000000) -> `.venv-codec` không cần torchaudio (đã cài onnxruntime).
- 2026-12-03: SaymeAI-LM P1 ĐẠT (L-057): model.py (lõi KV-cache, đầu song song, sinh_lo), 12x768 lô 8 RTF ~0,12 + codec ~0,06.
- 2026-12-03: huỷ P4 Vocos (người dùng). SaymeAI-LM P2 train Ngọc Huyền (1,76 h, 8x512 73M, 15k bước ~1,8 h, RTX 2060 ~425 ms/bước): saymeai-lm/model/p2_nh, nghe: tools/doc_thu.py. Song song: 2 VPS sinh kịch bản đầy đủ 150 giọng/máy (máy1 giọng 1–150, máy2 201–350 của data_1kb/chon_1kb.json), wav 48 kHz, ~30 h; web cổng 80.
- 2026-12-03: P2 Ngọc Huyền DỪNG ở b2300 — học thuộc (L-058). Hướng mới: train trước trên 91 giọng Flash (~20,8 h, có sẵn liq_codes) rồi tinh chỉnh NH.
- 2026-12-03: SaymeAI-LM P3a trên RTX 5090 thuê (Vast, 159 ms/bước, lô 8000 khung): 83 giọng Flash + NH (20,2 h), 12x768. VAL tốt nhất 5,69 ở b2000 rồi tăng (5,84 b3000) -> dừng. Câu val nghe rõ 2/3; Sơn Tinh NH 101,7 s gen 19,1 s 'tàm tạm, có chỗ chưa rõ'. Chạy lại P3b với --nhieu 0.15 (thay bừa 15% mã đầu vào).
- 2026-12-03: Xử lý 697 giọng TRÊN 2 VPS (tạm dừng sinh 300 giọng): saymeai-lm/tools/vps_chuan_bi.py (Linux: đặc trưng -> corpus -> MFA model_r6 24 tiến trình -> dur -> mã LiquidCodec -> gói .pt), môi trường /root/vlm (py3.12, torch 2.15 cpu, transformers 5.25.1) + /root/miniforge3 env mfa 3.4.4, code ở /root/p2. Thử 2 giọng: giữ 100% câu. Ra /root/p2/xl697/goi_vps{1,2}.pt; web xử lý cổng 81. Tự bật lại sinh dữ liệu khi xong. Vast 5090 (ssh -p 40306 root@180.189.55.43) đã train p3a/p3b/p3d: p3b best (b3000, VAL 5,457, Sơn Tinh WER 11,5% CER 5,2%) tốt nhất; tinh chỉnh NH (p3d) kém hơn (WER 14,6%).
- 2026-12-03 ~12:30 VN: XỬ LÝ 697 GIỌNG XONG trên 2 VPS. LM: /root/p2/xl697/goi_vps1.pt (35.638 câu, 61,4 h, 0,24 GB) + goi_vps2.pt (34.056 câu, 61,5 h). Flash npz (mel f16 + xv): /root/p2/xl697/npz_flash/<giọng>/ 35.299 + 33.718 câu, 4,6 GB/máy. Bẫy: chạy 32 tiến trình mà onnxruntime/numpy mở luồng mặc định -> tải 450/32 (sửa: SAYMEAI_ORT_LUONG=1 + OMP_NUM_THREADS=1); kill tiến trình giữa lúc ghi npz -> file hỏng BadZipFile (xoá file không đọc được rồi chạy lại). Sinh 300 giọng đã bật lại.
- 2026-12-03 ~14:15 VN: GPU thuê Vast RTX 5090 (ssh -p 44040 root@42.114.29.63; 128 nhân, 125 GB RAM, ổ 120 GB): train SONG SONG Flash 697 (p3_train --npz npz697, 677 giọng, 15 vòng, lô 64) + SaymeAI-LM p4_697 (khởi tạo p3b best_nhe, 97.129 câu/142,7 h = 697 + flash83 + NH, nhieu 0,15, drop 0,2, 40k bước, lr 2e-4). Web: http://42.114.29.63:44051 (tools/web_gpu.py cổng 10100). Dữ liệu kéo thẳng từ VPS (xu_ly_may1/2.zip).
- 2026-12-03 tối (người dùng giao toàn quyền qua đêm): THẺ VieNeu (691 giọng × 54 câu, kichban_the) xử lý trên 2 VPS bằng `saymeai-lm/tools/vps_the.py`: thẻ = âm vị 39–43, MFA từ the_xxx = spn + GỘP khoảng lặng liền kề (spn chưa học -> tiếng thẻ rơi vào lặng), giữ 36.924/37.314 câu (~35 h). GPU: LM p4_697 (lô 4000 khung, --gpu-ti-le 0.5; lô 8000/6000 bị OOM khi chung GPU với Flash) -> dieu_phoi.py tự dừng khi VAL 4 lần không tốt hơn rồi chạy p5_the (trộn thẻ). Flash 697 (15 vòng, ~11 phút/vòng) -> dp_flash.sh tự tinh chỉnh thẻ 3 vòng (--init, khung.py cộng vector cố định cho thẻ vào h của G1). Mốc LM mỗi 1000 bước (model/*/moc/), Flash mỗi vòng. Đánh giá cuối: saymeai-lm/tools/danh_gia_dem.py.
- 2026-12-03 ~20:30 VN: KẾT QUẢ ĐÊM GPU (bảng: saymeai-lm/thu/dem/KET_QUA_TONG.md). LM p4_697 VAL 4,886 -> p5_the VAL 4,663 (model/p5_the/best_nhe.pt). Flash 697 nền mel val 0,2309; + thẻ (lô 24, lô 64 OOM) 0,2629; + tinh chỉnh NH (npz từ tools/nh_npz_flash.py) 0,2347. Sơn Tinh NH: Flash+thẻ+NH WER 6,9% CER 2,5% (gần HD 6,6/4,8) | LM p5 9,5%/7,8%, giống giọng 0,799 cao nhất, người dùng nghe "ổn hơn Flash nền, cách đọc giống NH" | Flash nền 10,7% "rè, kéo lê". LM p6 tinh chỉnh NH trộn flash83 không hơn (10,2%). doc_van_ban.py thêm --nhip-flash (nhịp/F0 Flash theo x-vector): NH kém (13,6%) nhưng cho giọng clone cách đọc riêng. Model tải về SaymeAI-Flash/model/dem/, saymeai-lm/model/{p4_697,p5_the,p6_nh}/best_nhe.pt.
- 2026-12-03 ~21:00 VN: NGƯỜI DÙNG CHẤP NHẬN "tạm ổn": Flash 697+thẻ+NH (SaymeAI-Flash/model/dem/nh_flash.pt + nh_flash_dur.pt) + Vocos riêng NH hop 240 (model/vocos_nh_hd_b16000.pt) — Sơn Tinh WER 6,9% CER 2,5%, giống nhấn nhá NH, hết kéo lê (L-060). Vocos gốc ép hop 240 gây kéo lê; GPU Vast 42.114.29.63 đã huỷ.
- 2026-12-03 tối: Clone Flash (the_flash.pt, mẫu 20 s, giọng giữ lại Duyên Hà My/Quốc Thắng, giống 0,62): người dùng nghe A/B cùng câu "clone khá giống, không giống là do lỗi kéo lê" -> ưu tiên số 1 = Vocos nhiều giọng hop 240 (L-060). Thanh điệu dẹt ở MelHead (L-061) là việc thứ 2. Tệp: saymeai-lm/thu/clone/.
- 2026-12-03 ~23:40 VN: ✅ NGƯỜI DÙNG DUYỆT Flash Ngọc Huyền "chuẩn luôn, nghe gần giống y hệt" (D-034): sửa cờ hữu thanh theo âm vị (L-062, Sơn Tinh 21 -> 6 lỗi) + Vocos riêng NH + PauseHead. Thêm: PauseHead 697 (tools/p3p_ngat.py, Quốc Thắng tốc độ 0,84 -> 0,99, Duyên Hà My 0,94 -> 1,02 trên giọng KHÔNG có trong train), hồ sơ giọng (tools/ho_so_giong.py), dashboard so sánh (saymeai-lm/tools/bang_giong.py + web_bang.py, GPU cổng 10200 qua SSH). GPU Vast 5090 (ssh -p 58155 root@171.101.229.107) đang chạy đợt 2: MelHead bám F0 (tools/p3f_mel_f0.py) -> GTA (p4_gta2.py) -> Vocos hop 240 nhiều giọng.
- 2026-12-03 ~00:00 VN: tạo 2 repo PRIVATE và push: VietSpeakTTS/SaymeAI-Flash (commit 5afce01), VietSpeakTTS/saymeai-lm (git init, commit đầu). Phát hiện testspeakai (repo doctiengviet) đang PUBLIC. GPU đợt 2: MelHead bám F0 lần 1 OOM (lô 24 + câu thẻ dài) -> chạy lại lô 12, bỏ câu > 12 s (chay_gpu3.sh).
- 2026-12-04 ~00:20 VN: người dùng nghe Sơn Tinh (the_flash/the_f0 + vuv luật + PauseHead): "thanh vần điệu ổn rồi" -> chốt MelHead CŨ (the_flash.pt), MelHead bám F0 (model/f0/the_f0.pt) để dự phòng (L-063). Việc còn lại cho giọng khác: Vocos hop 240 nhiều giọng (đang train trên GPU).
- 2026-12-04 ~00:45 VN — TỔNG KẾT SỬA 2026-12-03/04 (người dùng yêu cầu ghi nhớ):
  1. Kéo lê = Vocos gốc ép hop 240 (L-060) -> NH dùng Vocos riêng NH; giọng khác chờ Vocos GAN chung hop 240 (đang train).
  2. "ạ/nữa" hụt + lỗi thanh = vuv G2 lệch train/đọc (L-062) -> engine._vuv theo âm vị: Sơn Tinh NH 21 -> 6 lỗi (HD 9); the_flash chung + vuv: 5 lỗi.
  3. Giọng khác đọc nhanh = thiếu ngắt giữa từ -> PauseHead 697 (model/ngat.pt): Quốc Thắng tốc độ 0,84 -> 0,99, Duyên Hà My 0,94 -> 1,02.
  4. NH "đọc nhanh": DurHead đúng (0,996/3.091 câu); nh_flash_dur.pt là DurHead nền (L-061) -> dùng DurHead trong nh_flash.pt; dashboard chọn câu ngẫu nhiên + cắt lặng như nhau.
  5. MelHead bám F0: hệ số bám 0,76 -> 0,99 nhưng nghe/pyin không khác (L-063) -> giữ MelHead cũ; người dùng: "thanh vần điệu ổn rồi".
  6. Hồ sơ giọng (ho_so_giong.py), bản riêng (p5_rieng.py, engine._nap_rieng), dashboard (bang_giong/web_bang/web_log, 127.0.0.1 qua SSH), 3 repo GitHub (2 private mới; testspeakai đang public).
  7. Người dùng duyệt: Flash NH "chuẩn luôn, gần giống y hệt" (D-034, tốc độ 1,0); chốt bản riêng + Vocos GAN cho mọi giọng (D-035).
- 2026-12-04 ~07:30 VN: KÉO LÊ: thử 5 vocoder (L-067) -> lỗi ở mel Flash. MelHead + GAN (p3b_mel_gan B, 4.000 bước, 40.402 câu/1.369 giọng; model/gan697/B_s*.pt trên GPU): "dính" (unseen) 0,839 -> 0,788 (thật 0,783), chi tiết thật/model 1,40 -> 1,08. Người dùng nghe mốc 1000: "có vẻ cũng giảm"; KHÔNG dùng cắt lặng (người dùng). Thử NSF-HiFiGAN openvpi 44,1k (CC BY-NC-SA, chỉ thử) với mel MelHead GAN + F0 Flash: thu/vocos_thu/nsf_melgan4000_*.wav.
- 2026-12-04 ~08:30 VN: ✅ FLASH V2 CHỐT (D-037, docs SaymeAI-Flash/docs/FLASH_V2.md): MelHead GAN + NSF-HiFiGAN 44,1k (GPU) + vuv âm vị + PauseHead v2 + hồ sơ 678 giọng + kNN x-vector cho giọng clone + sàn âm tiết cuối câu. Clone Quốc Thắng Sơn Tinh: hết mất chữ (thu/clone_nsf/SONTINH_quoc_thang_clone_flash_v2_nsf_BANCUOI_*.wav). MelHead nguyên mẫu + NSF vẫn kéo lê -> GAN bắt buộc. Push: SaymeAI-Flash 4927434.
- 2026-12-04 ~09:30 VN: ✅ NGƯỜI DÙNG CHỐT bản clone có lời mẫu (clone(..., van_ban=...)): tốc độ hiệu chỉnh theo thời lượng CÓ TIẾNG thật vs model (Quốc Thắng 0,77 thay vì đo mù 1,10 sai chiều), gian_nghi_phay giới hạn 0,7–1,4; không lời -> toc_do giới hạn 0,85–1,15 (L-069). Đa tiến trình (tools/da_tien_trinh.py, Sơn Tinh ~105 s, máy nhà, NSF chung GPU RTX 2060): 1×8 21,1 s (RTF 0,20) | 2×4 13,5 s | 4×2 9,8 s | 8×1 9,4 s (RTF 0,088, 1 giờ ~5,3 phút); Vocos 8×1 4,5 s (RTF 0,042). SaymeAI thường tốt nhất 27,5 s.
