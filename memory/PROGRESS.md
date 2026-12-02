---
title: Tiến độ
tags: [memory, progress]
updated: 2026-12-01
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
