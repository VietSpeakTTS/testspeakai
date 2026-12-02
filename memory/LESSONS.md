---
title: Kinh nghiệm kỹ thuật
tags: [memory, lessons]
updated: 2026-12-01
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

## L-014 — So sánh codec khứ hồi (10 câu: nho + 3 giọng chưa train), 2026-11-29
| codec | sr | khung/s | giống giọng* | sai mel | run | giải mã GPU / CPU (s/s) |
|---|---|---|---|---|---|---|
| MOSS-Nano | 48k | 12,5 | 0,999 | 0,820 | 8,0 | 0,0068 / 0,097 |
| WavTokenizer large-75 | 24k | 75 | 0,992 | 0,812 | 7,5 | **0,0032 / 0,059** |
| Qwen3-TTS-Tokenizer-12Hz | 24k | 12,5 | 0,996 | **0,626** | 8,8 | 0,0274 / **0,50** |
*cosine vector giọng ZeroTTS — thang "dễ tính", mọi codec > 0,98. Không codec nào mất trầm/ấm (±0,5 dB). Qwen3 tái tạo sát nhất nhưng giải mã CPU chậm gấp 5–8 lần → trái ưu tiên tốc độ. Script `thu_wavtok.py`, file nghe `out_v1/wavtok/`.

## L-015 — VieNeu-TTS xử lý thanh điệu / vần / ngắt nghỉ thế nào (đọc mã `D:\models\vieneu-src`, commit 2e3532fd, 2026-11-26)
- **Văn bản:** `sea-g2p` (cùng tác giả) chuẩn hoá + phiên âm (thanh điệu nằm trong chuỗi âm vị). Tách câu trên văn bản THÔ trước rồi mới chuẩn hoá (để `"…?"` trong ngoặc không bị cắt sai). `punc_norm` chỉ chốt ở cấp chunk: câu < 5 từ ép dấu cuối về ".", câu dài thiếu dấu thì thêm "."; KHÔNG chốt ở cấp câu để giữ ngữ điệu hỏi.
- **Chunk:** gói câu ≤ 256 ký tự (đo SAU chuẩn hoá), chunk < 20 ký tự gộp vào hàng xóm (chunk 1–2 từ làm model AR ảo giác).
- **Ngắt nghỉ giữa chunk = luật cứng:** đoạn 0,70 s, hết câu (.!?) 0,50 s, trong câu (,;:) 0,30 s; cắt lặng model tự sinh ở mép (giữ 40 ms, fade 15 ms) rồi chèn đủ khoảng nghỉ.
- **Thanh điệu/nhịp TRONG câu: KHÔNG mô hình hoá tường minh** — model tự học từ dữ liệu lớn. v3 Turbo: backbone Qwen3 tự hồi quy sinh mã MOSS-Nano 48 kHz (giống ZeroTTS). v3 Nano: flow matching 48M, 24 kHz, chỉ dự đoán TỔNG thời lượng câu (log giây), căn chỉnh ngầm; cfg 3.0, 16 bước Euler, "sway sampling"; clone = speaker encoder + reference encoder (mã codec của clip mẫu → phong cách/ngữ điệu).
- Khác dự án mình: mình dùng G1 (độ dài từng âm vị) + G2 (cao độ) TƯỜNG MINH → hợp với ít dữ liệu; VieNeu cần dữ liệu lớn.

## L-016 — sea-g2p (bộ chuyển chữ→phiên âm của VieNeu), đọc mã `D:\models\sea-g2p-src` commit b98ca19a (2026-11-26)
- Lõi Rust (gọi từ Python/C), từ điển nhị phân 62 MB (`sea_g2p.bin`) + luật; tiếng Việt/Thái/Indonesia + chen tiếng Anh.
- **Chuẩn hoá rất kỹ:** số, thập phân, tiền tệ, %, ngày giờ, đơn vị, công thức, số La Mã, viết tắt, email/URL, tên thương hiệu (`brands.tsv`), từ tiếng Anh bọc `<en>…</en>` đọc theo phiên âm Anh; từ lạ tách bằng quy hoạch động ("vietinbank" → viet in bank).
- **Đầu ra:** IPA kiểu espeak, mỗi âm tiết cách nhau 1 dấu cách, thanh điệu = ký tự cuối (ɜ sắc, 2 huyền, 4 hỏi, 5 ngã, 6 nặng, ngang không ký hiệu). **Có dấu trọng âm:** `ˈ` âm tiết mang nghĩa, `ˌ` hư từ đọc nhẹ (là, từ, không, đến…) → gợi ý nhịp/nhấn cho model.
- Dấu câu giữ `, . ! ?`; `; :` → `,`; `…` → `.`; ngoặc/kép/gạch bị bỏ.
- So với VietSpeak G2P của mình: mình có sẵn ranh giới ngữ điệu `bnd` 0–4 và `cls`, nhưng THIẾU (1) dấu nhấn/nhẹ của hư từ, (2) chuẩn hoá tiếng Anh/ký hiệu rộng như sea-g2p.

## L-017 — Đầu sinh MÃ MOSS rời rạc song song (SoundStorm/MaskGIT) THẤT BẠI trên 1,7 giờ dữ liệu (2026-11-29)
`model_disc.py` + `train_disc.py` (33M, 20k bước, CE 7,05→~5,7). 10 câu mới, ngữ điệu LAI: CER 27,7–35,1% (flow 12,0%). Phổ chỉ khá hơn chút: ấm +0,4–0,6 dB, bớt gắt 1–4 kHz ~1 dB — không phải bước nhảy. Lai "tầng thô từ flow (snap lưới) + tầng mịn từ disc": k=1/2/4/8 tầng flow → CER 39/38/34/28% → các tầng mịn do disc sinh LÀM HỎNG chữ, không chỉ tầng thô. Kết luận: sinh mã rời rạc cần nhiều dữ liệu hơn hẳn (ZeroTTS/VieNeu: hàng nghìn giờ). Lưu ý: CER 10 câu dao động ±3–4 điểm theo seed (flow LAI 12,0% vs 15,6% ở đường gọi khác).

## L-018 — Vector giọng ZeroTTS (cosine) KHÔNG dùng được làm thước đo độ giống giọng
Giọng thật của người KHÁC NHAU: nho (nữ) vs adam (nam) = 0,985 (TB 10 vector) / 0,996 (nối); mọi cặp 0,945–0,987. Bản clone v2 vì vậy luôn "0,96–0,99" dù đúng hay sai. Cần bộ xác minh người nói thật (ECAPA/WavLM-SV, hoặc `speaker_encoder.onnx` 192 chiều của VieNeu) + nghe tai. Cao độ thì đo được: clone v2 bước 30000 khớp mức cao độ giọng thật (adam 156 vs 169 Hz, tuong_vy 276 vs 262, duyen 195 vs 193).

## L-019 — Thước đo âm sắc đúng: x-vector VieNeu `speaker_encoder.onnx` (192 chiều) (2026-11-29)
`research/moss_vietspeak/do_am_sac.py` (fbank Kaldi 80, mean-norm, 16 kHz; model tải về `D:\models\vieneu-spk`). Kiểm 24 giọng: cùng người 0,944 (min 0,884), khác người 0,333 (max 0,883) → phân biệt tốt (khác L-018).
Clone v2 bước 30000 (giống gốc | giống nho | giọng train gần nhất): adam 0,548 | 0,221 | adam_vui 0,569; duyen_ha_my 0,315 | 0,392 | mai_phuong 0,568; tuong_vy 0,403 | 0,404 | mai_be_phuong 0,513.
→ Cách A (20 giọng train) mới bắt được giới tính/cao độ, âm sắc bị kéo về giọng train gần nhất; chưa phải clone thật (cần ≥0,7). Muốn clone tốt phải nhiều giọng hơn hẳn (hàng trăm) hoặc điều kiện bằng chính audio mẫu (prompt).

## L-020 — Tăng tốc ZeroTTS trên CPU: nghẽn ở BĂNG THÔNG BỘ NHỚ của local_frame_decode (2026-11-29)
Profile 4 câu (16 nhân): local_frame_decode 73% (12,3 s), prefix_step 3,1 s, codec 1,0 s; đổi số luồng 2–16 KHÔNG nhanh hơn (16 luồng còn chậm gấp đôi). Lý do: mỗi khung 17 bước tuần tự, mỗi bước đọc lại toàn bộ ~88 MB trọng số fp32.
- Trọng số dùng chung qua nút **Identity** → `quantize_dynamic` chỉ nén 41/561 MatMul; phải gỡ Identity trước (`research/zerotts_fast/quant_zt.py`).
- int8 động (kích hoạt uint8 theo tensor): RTF 1,17→0,59 nhưng **giảm chất lượng**: CER 3,7→7,4%, giống nho 0,670→0,635 (4 lần lấy mẫu). Chỉ nén prefix_step cũng giảm; giữ fp32 đầu ra không cứu được.
- **MatMulNBits 8-bit, block 32, accuracy_level 4** (`quant_nbits.py`): RTF 0,66, CER 3,7%, giống 0,677 = như gốc. accuracy_level 1 thì chậm 14× (đường giải nén chậm).
- Đọc **song song nhiều câu** dùng chung 1 phiên ORT (ThreadPool): 4 câu × 2 luồng RTF 0,35; 8×2 0,31. Tổng ~3,4× so với gốc, chất lượng không đổi.
- ZeroTTS lấy mẫu ngẫu nhiên → so chất lượng phải ≥3–4 lần chạy (1 lần 10 câu dao động CER 3–17%).

## L-021 — 4-bit ZeroTTS giữ chất lượng; đọc rời từng câu/vế làm MẤT tự nhiên; LiquidCodec khứ hồi (2026-11-29)
- MatMulNBits **4-bit** block 32 acc 4 (`D:\models\zerotts_w4`): RTF 0,56 (8-bit 0,66, gốc 1,17), CER 3,7%, giống nho 0,679 (4 lần) = gốc.
- Người dùng nghe: đọc **từng câu riêng** rồi nối, và nhất là **tách ở dấu phẩy**, KHÔNG tự nhiên như ZeroTTS gốc (gốc gom nhiều câu ~15 s/đoạn bằng `chunk_text` → ngữ điệu nối câu liền mạch). → `zerotts_nhanh.py` mặc định gom đoạn 15 s, chỉ song song GIỮA các đoạn. Đoạn văn 4 câu: gốc RTF 1,33 → 4-bit song song đoạn 0,59 (2,25×). Đoạn dài → mỗi khung chậm hơn (KV dài).
- LiquidCodec (`LiquidAI/Liquid-Codec`, 24 kHz, 12 mã GFSQ ×12,5 khung/s, 74M, LFM Open License; cần trust_remote_code, venv riêng `.venv-codec` transformers 5.x): khứ hồi 10 câu `out_v1/wavtok/*_liquid.wav`: giống giọng gốc 0,856 (MOSS 0,821, Qwen3 0,873, WavTok 0,662), sai lệch mel 16 kHz 0,655 (MOSS 0,765). Giải mã CPU 4 luồng RTF 0,084 (MOSS ~0,1). Không dùng thẳng cho ZeroTTS được (khác bộ mã).

## L-022 — Bản thử VietSpeak + đầu sinh MÃ LiquidCodec song song THÀNH CÔNG trên 1,7 giờ (2026-11-30)
`model_liq.py` (LiqHead 20,7M, MaskGIT trên 48 "chữ số" FSQ [8,7,6,6]×12 nhóm, che từng (khung, chữ số)), `prep_liq.py`, `train_liq.py`, `eval_liq.py` + `cham_liq.py`; nho thật 1,76 giờ, backbone/G1/G2 của ckpt_v1_f0, ngữ điệu LAI. Val CE thấp nhất bước 2000–6000 (1,26) rồi tăng (quá khớp) tới 1,87 ở 20k.
| | CER câu mới | giống nho (x-vector) |
|---|---|---|
| v1.2 flow MOSS (D-018) | 12,0–12,4% | 0,69 |
| **liq bước 6000** | **7,2%** | **0,787** (câu so sánh 0,795) |
| liq bước 20000 | 8,2% | 0,760 |
| ZeroTTS clone nho | 3,6–4,3% | 0,80 |
Khác MOSS disc thất bại (L-017, CER 27–35%): FSQ nhóm song song + tách chữ số nhỏ dễ học hơn RVQ 16×1024 thô→mịn. Chưa nghe người dùng xác nhận.

## L-023 — Train VietSpeak gốc NHANH: song song + GPU theo lô (2026-11-30)
`research/vietspeak_nhanh/{song_song.py, train_gpu.py, train_giong_nhanh.sh}` — Ngọc Huyền 3091 câu: **toàn bộ ~17 phút** (gốc ~3–4 giờ).
- prepare.py 12 tiến trình (junction `wavs` + metadata.csv, không chép file): 1809 câu 72 s (tuần tự ~40 phút/1282 câu).
- MFA `align` 12 tiến trình: 3091 câu 167 s (gốc ~55 phút). **Bẫy:** các tiến trình dùng chung `Documents\MFA\extracted_models` → giải nén model đè nhau, 11/12 lỗi "Could not find tree" → mỗi tiến trình 1 `MFA_ROOT_DIR` riêng.
- dataset (lpcnet_demo.exe) song song, mỗi tiến trình 1 thư mục tạm: ~1 phút.
- train_gpu.py: tính trước phần đóng băng; lô 16, đặt 0 vị trí đệm trước mỗi conv → khớp chạy từng câu (sai khác 1e-6); ~5 s/vòng, 120 vòng ~10 phút (gốc 3,4 phút/vòng CPU). Val ceps tốt nhất vòng 26: 0,425 rồi quá khớp (0,445 ở vòng 90) → nên ~30–40 vòng.
- Kết quả (4 câu): VietSpeak gốc CER 4,9%, giống Ngọc Huyền 0,890, RTF 0,41 (ke_chuyen 2 luồng); ZeroTTS gốc 5,8%/0,905; ZeroTTS 4-bit 0,917.
- ZeroTTS đôi khi dừng <eoa> quá sớm → MẤT câu cuối của đoạn (gặp 1/3 lần) → `zerotts_nhanh.py` đọc lại khi < 0,17 s/âm tiết.

## L-024 — Vì sao ZeroTTS dừng sớm / mất chữ cuối, và cách giảm (2026-11-30)
Model tự hồi quy TỰ quyết định "hết câu" (<eoa>) ở mỗi khung; câu lặp từ (số điện thoại "không… không…") làm chú ý chéo lạc vị trí -> báo hết sớm. Đo (adamdai/ngochuyen, 10–12 lần mỗi cấu hình, Whisper kiểm chữ cuối):
- Tiếng Anh: mặc định 8/10 đủ; `text_temperature=0.1` 10/10; thêm `<en>` 10/10.
- Tiếng Việt (số điện thoại): mặc định 6/12; temp 0,1 6/12; `<vi>` **1/12 (tệ)**; `min_frames = 0,20 s × số âm tiết` **9/12**; 0,24 s 8/12.
→ `zerotts_nhanh.py`: min_frames 0,2 s/âm tiết + text_temperature 0,1 + đọc lại tối đa 6 lần nếu ngắn/không tắt hẳn. Không chặn được lỗi bỏ chữ GIỮA câu (cần chế độ nghe lại bằng ASR).

## L-025 — Clone hàng loạt 707 giọng caudai + gán thông tin tự động (2026-11-30)
`research/caudai/{phan_tich.py, train_vung.py, lam_trang.py, cai_giong.py, cap_nhat_meta.py, chuoi.sh}`; nguồn http://103.68.251.92/downvoice/caudai/vieneu/ (707 giọng × 2 đoạn văn mẫu ~21 s).
- Clone hàng loạt: MOSS-Nano trên GPU + voice_encoder.onnx ~3,5 s/giọng (clone_voice.py CPU 30–60 s) -> 707 giọng ~45 phút; nghe thử 4-bit 4 song song ~24 phút.
- Giới tính theo cao độ (<165 Hz nam) khớp audeering 90%.
- Miền bằng x-vector + hồi quy logistic (ViSpeech hr16): chỉ ~60%/miền trên tập kiểm tra (x-vector nhận NGƯỜI, không nhận GIỌNG VÙNG) -> chỉ ghi khi chắc ≥80%, còn lại "chưa rõ" (481/707). Đọc parquet cả file + phân tích GPU cùng lúc -> hết RAM, bị hệ thống dừng; đọc theo batch 64.
- Tuổi audeering (giọng nước ngoài) đoán cao: trung vị 43, 35% "≥50" -> nới ngưỡng trẻ <40, trung niên 40–55, già ≥55; ghi rõ ƯỚC ĐOÁN.
- 16/707 giọng có nhãn sẵn trong VieNeu `voices*.json` (giới · miền · phong cách).

## L-026 — So sánh SaymeAI / VietSpeak gốc / VieNeu v3 Turbo / VieNeu v3 Nano (CPU Ryzen 7 2700, giọng Ngọc Huyền) (2026-11-30)
`research/so_sanh_vieneu/` (bench_vieneu.py, bench_saymeai_vs.py, cham.py; VieNeu từ mã nguồn 2e3532f trong `.venv-vieneu`, ONNX CPU, clone từ mẫu 8 s; SaymeAI mẫu 30 s).
| Hệ | RTF 19 câu | RTF Sơn Tinh | CER 19 câu | CER Sơn Tinh | Giống | Hz |
|---|---|---|---|---|---|---|
| SaymeAI | 0,72 | **0,37** | 6,0% | 4,3% (thiếu 0) | 0,776 | 48k |
| VietSpeak gốc (g2 riêng) | 0,21 | 0,21 | 8,2% | 5,9% (0) | 0,793 | 16k |
| VieNeu Turbo fp32 | 0,58 | 0,67 | 8,2% | 5,2% (0) | 0,800 | 48k |
| VieNeu Turbo int8 (CPU không VNNI) | 0,46 | 0,48 | 7,7% | 4,3% (0) | 0,809 | 48k |
| VieNeu Nano 16 bước | 0,35 | 0,28 | 5,7% | 4,3% (thiếu 3) | 0,759 | 24k |
| VieNeu Nano 8 bước | 0,18 | 0,15 | 5,0% | 4,8% (0) | 0,775 | 24k |
Bẫy: lệnh sửa script bằng python -c không áp dụng (chuỗi không khớp) → file "Sơn Tinh" VieNeu lần đầu đọc nhầm văn bản khác (CER >100%) — luôn grep kiểm sau khi sửa.

## L-027 — "Đạo diễn" SaymeAI: ngắt/vai/tốc độ chắc chắn, NHẤN chỉ nhẹ (2026-11-30)
`saymeai/dao_dien.py` + `SaymeAI.say_dao_dien()`: `[nghỉ x]`, `<giong ma>`, `<nhanh k>`/`<cham k>` (WSOLA audiotsm), `*chữ*`.
Đo nhấn (`research/dao_dien/thu_nhan.py`, 2 câu × 2 giọng × 4 lần, mốc thời gian từng chữ của Whisper), so với viết thường:
HOA +10 ms/+0,5 dB/+88 cent; "chữ!" +51 ms/+1,3 dB/+47 cent; "chữ..." +46 ms/+1,0 dB/+150 cent; ", chữ," +79 ms/−93 cent; lặp chữ +143 cent.
→ ZeroTTS không có điều khiển nhấn thật; mặc định HOA (không chèn ngắt). Demo: research/dao_dien/son_tinh_{CO,KHONG}_dao_dien.wav.

## L-028 — NHẤN THẬT trên bản LiquidCodec (khung VietSpeak): model làm theo lệnh cao độ/độ dài (2026-11-30)
`research/dao_dien/liq_nhan.py`: nhân độ dài G1 các âm vị của âm tiết được nhấn, cộng nửa cung vào đường cao độ flow (dốc 7 khung), rồi sinh mã Liquid. Đo trên vùng thời gian ĐÃ BIẾT (Whisper nghe bản Liquid kém nên không dùng mốc của Whisper), 2 câu × 3 lần:
- "tuyệt trần": +2 nửa cung -> đạt +145 cent; +3 -> +203 cent; dài ×1,3 -> +107 ms (+28%), ×1,5 -> +187 ms.
- "băn khoăn": +2 -> +150; ×1,3 & +2 -> +250; ×1,5 & +3 -> +348 cent.
- Độ to gần như không đổi (±1 dB) — chưa có nút âm lượng.
So SaymeAI/ZeroTTS (L-027): tối đa ~+150 cent, +51 ms bằng mẹo viết chữ. → Khung VietSpeak điều khiển nhấn THẬT và có thể đo/định lượng; lý do chính cho hướng "bản gộp".

## L-029 — VietSpeak-HD (phổ mel 24 kHz + Vocos) bản thử Ngọc Huyền (2026-11-30)
`research/vietspeak_hd/{chuan_bi,train_mel,mel_head,train_vocos,synth_hd}.py`, gói thuê GPU `dong_goi.sh` + `README_CLOUD.md`.
- Mel 100 dải, hop 240 @24 kHz = 100 khung/s KHỚP khung VietSpeak (âm thanh từ `wav_to_vietspeak_24k`); Vocos gốc đổi hop 256→240 vẫn dùng được trọng số.
- MelHead 12 khối dim 256, train theo lô GPU 8 phút, val tốt nhất vòng 27.
- CHƯA tinh chỉnh Vocos: Sơn Tinh CER **5,4%** (VietSpeak gốc 5,9%), 24 kHz; RTF 0,12–0,19 (mel 0,036 + Vocos 0,082 khi giải mã từng câu lẻ — gộp câu sẽ nhanh hơn).
- Tinh chỉnh Vocos (GAN MPD+MRD, mel ×45): RTX 2060 batch 8 ~0,9 s/bước; 400 bước val mel L1 0,595 → 0,525. Bẫy: iSTFT "same" + hop 240 ra ngắn hơn vài mẫu → cắt về min độ dài. Windows: DataLoader workers=0.

## L-030 — ZONOS3-Mini (Zyphra, MIT/Apache-2.0) chạy CPU Windows: chậm, chất lượng tiếng Việt khá (2026-11-30)
Build ggml CPU bằng MSVC 18 + CMake/Ninja kèm VS + cargo (`D:\models\zonos3-src\servers\ggml\build_win.bat`; DLL ở build/bin cần trong PATH; ffmpeg từ imageio-ffmpeg qua ZONOS3_FFMPEG). CLI trên Windows làm MẤT DẤU tiếng Việt (argv mã ANSI) → dùng server HTTP (JSON UTF-8). Checkpoint mặc định chỉ clone từ AUDIO mẫu (không nhận vector giọng) → cần zac-encoder (4 GB) + ssl-teacher (1,5 GB).
Ngọc Huyền (mẫu 30 s, văn bản chuẩn hoá VietSpeak): 19 câu CER 6,3% nhưng RTF **116** (mỗi request mã hoá lại mẫu 30 s); Sơn Tinh CER 6,5%, giống 0,852, RTF **3,8**; năng lượng >8 kHz 0,04% (âm thanh 44,1 kHz nhưng tối). Không hợp mục tiêu CPU nhanh.

## L-031 — VietSpeak-HD: MelHead LỜ cao độ đầu vào (như B-012) → thêm nhánh F0 train bằng F0 thật; ghép ngữ điệu flow (2026-11-30)
- Không nhánh F0: thay cao độ G2 bằng flow → âm thanh gần như y hệt (độ rộng cao độ 303 vs 301 cent; CER/giống giống hệt) — MelHead tự suy cao độ từ âm vị/thanh.
- `mel_head.py` use_f0 (Conv1d(2→dim) cộng sau lớp vào), `train_mel.py --f0` (F0 thật 70%, G2 30% + nhiễu 0,05): val L1 0,1775 → **0,1537**; `mel_head_f0.pt`.
- Sơn Tinh, Vocos bước 15000: G2 → độ rộng 275 cent, CER 6,5%; **flow (LAI, nhấn sea-g2p) → 315 cent (thật 320, Liquid 316), CER 4,4%, giống 0,886**, 24 kHz, RTF 0,345 (flow tốn ~0,2).
- Vocos tinh chỉnh (máy thuê RTX 5090, lô 32, 0,224 s/bước): val mel L1 0,5106 (5k) / 0,5101 (10k) chững, nhưng tai/đo vẫn tốt lên: CER 6,3→5,0→5,9%, giống 0,884→0,895→0,900.

## L-032 — Tăng tốc VietSpeak-HD + flow và gộp quy trình (2026-11-30)
- Đo Sơn Tinh 91 s: flow 20 s, Vocos 6,2 s, phần còn lại ~3 s → nút cổ chai là bộ sinh flow (10 bước, CFG ×2).
- Flow 10/6/4/2 bước: RTF 0,32/0,23/0,19/0,15; độ rộng cao độ 313/314/317/318 cent; CER dao động ±1,5% giữa các lần sinh (10 bước: 4,4% rồi 6,0%) → mặc định 4 bước.
- Giải mã Vocos một lần cho cả bài (nối mel, chèn khung lặng log(1e-7)) + tạo Normalizer một lần.
- `train_giong_hd.sh` (bước 1–5 + nghe thử + đóng gói): Ngọc Huyền 13 phút; GTA ghi từ MelHead F0 + F0 thật (giữ `gta_khong_f0`). val L1 MelHead F0 0,1536.

## L-033 — SaymeAI stream tức thì `say_stream_nhanh()` (2026-11-30)
ZeroTTS.synthesize_stream + bản sửa còn dùng được khi phát trực tiếp (min_frames, text_temperature 0,1, eoa 3 khung, giữ 0,3 s cuối để sua_duoi).
- Mẹo: trước mốc min_frames model CHẮC CHẮN chưa kết thúc → phần đầu phát ngay, không cần giữ đuôi: chờ âm thanh đầu 0,66–0,72 s → 0,16–0,33 s.
- Hụt duy nhất ~0,1 s ở giây 0,6 (vài khung đầu chậm) → `dem_dau=0.35`: chờ 0,49–0,65 s, ngắt quãng 0,00 s; RTF 0,70–0,73.
- So: say() chờ 33 s (RTF 0,35); say_stream theo đoạn chờ 9,2 s (RTF 0,79).
- Không đọc lại được khi dừng sớm: Sơn Tinh stream thiếu 5/391 chữ (Ngọc Huyền), 0/391 (Adam); say() 0/391.

## L-034 — Đo cao độ nhanh: yin + thống kê bền thay pyin (2026-12-01)
- `librosa.pyin` 15 s mẫu: ~25 s khi CPU bận; `librosa.yin` + chỉ khung có tiếng + trung vị/IQR: ~1,4 s, độ rộng cao độ không bị lỗi nhảy quãng tám kéo lệch (0,447 -> 0,205).
- Bẫy B-016 lặp lại: viết `\t`/`\n` trong heredoc python -> ký tự thật trong file (f-string vỡ). Dùng Edit hoặc "\t".join.

## L-035 — Chuẩn hoá văn bản: VietSpeak 910 -> 1000/1000, espeak-ng 258/1000 (2026-12-01)
- Bộ thử 1000 ca khó (10 nhóm) `research/so_sanh_g2p/` — chấm bằng TỰ NHẤT QUÁN: âm(văn bản thô) == âm(cách đọc đúng) của CÙNG hệ thống; đáp án có biến thể (nghìn/ngàn, linh/lẻ, tư/bốn, một nửa, phần tư, đô la Mỹ…). Phải nới đáp án trước khi kết luận "sai" (đã chấm oan: phần tư, chữ "o", +84).
- espeak-ng (Piper): âm/thanh của chữ thường ổn, nhưng số/ngày/giờ/đơn vị/viết tắt rất kém ("15" -> "mười năm", mất "tháng", "13h30" -> "hát"). Ghi âm vị không nhất quán (haːɪ~haːj, myə7j~myəj, xo1ŋ~xoŋ) -> chấm phải gộp biến thể. Dùng Piper BẮT BUỘC chuẩn hoá VietSpeak trước.
- Lỗi VietSpeak đã sửa (LearningAI normalizer.py, rules_unit.py; chép sang saymeai/_vsnorm): `unit1` định nghĩa nhưng KHÔNG có trong `order` ("39g"->"g"); `money_pre` nuốt dấu chấm cuối câu ("$650." đọc từng số); "X." (Xã) bắt trước số La Mã sau "thế kỷ/chương"; thiếu "x" giữa hai số = "nhân"; thiếu CLB/TW/v.v./CSGT…; thêm "100 g", "2 l" có cách. Hồi quy trên 3.918 câu thật: 8 câu đổi, đều là cải thiện.
- Bẫy: dải `[A-ZÀ-Ỹ]` CHỨA CẢ CHỮ THƯỜNG có dấu (đ, ă…) -> dùng `.isupper()`.

## L-036 — Deep Audit "nhòe / kéo lê" (2026-12-01): đo trước, sửa sau
- **Vocos không phải nguyên nhân**: phổ THẬT -> Vocos tái tạo gần nguyên (5 giọng). Nguyên nhân = MelHead hồi quy L1 làm MỜ (chi tiết tần số 1/1,8; thời gian 1/1,3). **GAN cho MelHead** (D 2D spectral-norm, LSGAN + feature matching, giữ L1 + delta) sửa: HD độ dính 0,778->0,730 (thật 0,719), giống 0,898->0,929; Flash độ dính 0,792->0,753 (thật 0,749), giống giọng lạ 0,589->0,635. **Delta-Delta làm KÉM** (mượt lại); đối chứng "train thêm không GAN" không đổi gì.
- **Không chọn theo loss thấp nhất**: Vocos tinh chỉnh lại theo GTA-GAN có mel L1 0,465->0,435 nhưng nhòe hơn (dính 0,728->0,753), giống 0,928->0,903 — D khởi tạo lại từ đầu (b16000 không lưu D). ViFastTts khởi động D 1000 bước trước.
- Thí nghiệm nhỏ trước khi làm: loss bao năng lượng / nhánh năng lượng (kể cả năng lượng THẬT) / D chú ý chỗ dứt tiếng **không cải thiện** trễ tắt (+11..+31 ms, đối chứng +13) — MelHead-GAN đã tắt như bản thu. Đọc tự do 154 câu VAL ≈ bản thu (đuôi 54/64 ms, dính 0,730/0,721). Con số "đuôi dài hơn 270 ms" trước đó đo trên 5 chỗ — không tin được.
- **Độ to làm lộ lỗi**: −16 LUFS (to hơn bản thu 7 dB) nghe "kéo lê"; cùng −23 LUFS người dùng nghe "gần như nhau" -> mặc định −20.
- **Flash R6 — MFA gióng sai hàng loạt**: âm tiết < 40 ms: Flash 4,10% (24% câu) vs NH 0,11% (0,9% câu); giọng nam tệ nhất 72–79% âm vị 1 khung = 2 giọng tệ nhất P4. MFA model 1 giọng nữ không dùng được cho 91 giọng -> cần MFA đa giọng (SAT) + cổng lọc (chờ duyệt). Ví dụ "Nghệ An" -> "kẻ": "An" bị gióng còn 27 ms.
- Flash khác: DurHead giọng lạ kéo dài âm +20..40 ms, nghỉ −70..88 ms (hệ quả R6); nhip.json đo tốc độ bằng đỉnh năng lượng không bù được; Vocos b16000 (NH) kém Vocos gốc với giọng nam (mel 0,325 vs 0,203); stream ≈ offline (SNR 56,6 dB).
- So sánh ngoài: ViFastTts (FastSpeech2-lite 6,1M, phonation+energy, Vocos gốc, NH 19,9 h CC-BY-NC) RTF 0,043 nhưng giống 0,798, mờ (chi tiết 0,398) — bài học: ONNX + giữ session. viXTTS = XTTS-v2 tinh chỉnh viVoice (đang cài thử).

## L-037 — Hậu xử lý HD (cắt lặng / nén đuôi) đo khách quan: KHÔNG cần (2026-12-01)
- 10 câu NH, so với bản thu thật. SQUIM MOS: thật 4,23; không hậu xử lý 4,23; cắt lặng 4,24; nén đuôi 4,23; cả hai 4,24.
- Cắt lặng và nén đuôi làm PESQ giảm (3,13 -> 3,07) và MCD lệch xa bản thật hơn. Đuôi chỉ còn 630 ms, ngắn hơn bản thật (1072 ms); không hậu xử lý cho 1115 ms, gần bản thật nhất.
- Vocos tinh chỉnh b12000: PESQ 3,23 nhưng giống giọng 0,855 < 0,878, nên bị loại.
- **Kết luận:** giữ mặc định TẮT `--cat-lang` / `--nen-duoi` (D-026). Đo CER bằng Whisper small thì cả bản thật cũng sai 31%, nên chỉ dùng để so tương đối.

## L-038 — Đọc công thức toán / lý / hoá: bộ thử tự viết KHÔNG đủ, phải chạy văn bản thật (2026-12-01)
- Thêm `rules_formula.py` (LearningAI normalizer). Bộ 500 công thức (toán 200, lý 150, hoá 150) đạt 500/500 ngay sau ~2 vòng sửa, bộ 1000 cũ vẫn 1000/1000.
- **Bẫy:** chạy trên 10.023 câu văn thật (lời thoại 91 giọng + file chat) mới thấy 203 câu bị đổi nhầm:
  "tan trường" -> "tang" (hàm tan), "lim dim" -> "giới hạn", `**đậm**` -> "nhân nhân", "wav + txt" -> "vê kép a vê cộng tê",
  "sr = model", URL "?p=9455", mã git "f63d1e6 → 917241f", "P1 → P2" thành phương trình hoá học.
- Luật siết lại (cuối cùng 3 câu đổi, cả 3 là cải thiện "50 s" -> "năm mươi giây"):
  tên hàm phải có đối số; toán tử so sánh/mũi tên phải có toán hạng hai bên; tích biến viết liền ("bx", "mgh") chỉ nhận khi dính số/mũ
  hoặc đoạn có dấu so sánh thật; chữ có dạng âm tiết Việt không dấu ("cao", "ma", "Ta") chỉ nhận cạnh "=" ("F = ma");
  bỏ qua URL / `code` / mã hash; ngoặc lẻ ở mép đoạn để nguyên; ngữ cảnh hoá chỉ kéo theo khi có công thức chắc (vừa chữ thường vừa chỉ số, hoặc ≥2 cụm chỉ số).
- Kiểm hồi quy bằng ÂM VỊ (không so chữ): nhiều khác biệt chữ ("D" -> "đê") ra cùng âm vị, không phải lỗi.
- Quy ước đọc: biến x "ích", y "i", m "em", s "ét"; Δ "đen ta"; (…)/2a "tất cả chia"; 4/3 "bốn phần ba"; H "hát", S "ét", Na "na",
  Ca(OH)2 "ca o hát hai lần", → (hoá) "tạo thành", ⇌ "thuận nghịch", ↑↓ không đọc; m/s² "mét trên giây bình phương", N "niu tơn".

## L-039 — Công thức 2 chiều (LaTeX / UnicodeMath): đọc theo CÂY, lời chuẩn của người viết chỉ khớp ~65% (2026-12-01)
- Bộ 500 của người dùng (`D:/phanmem/claude/cong/*.json`: latex + formula_text + spoken_vi). Bản cũ (chỉ luật dòng): giống lời chuẩn 26% (LaTeX) / 24% (chữ thường), còn sót ký hiệu.
- `rules_latex.py` (phân tích cây: phân số, căn bậc n, mũ/chỉ số, ∑∫lim có cận, ma trận, ket/bra, hoá học \mathrm) + `rules_unimath.py` (chữ thường -> LaTeX: `_( )`, `^( )`, ᵢ ⁿ, 𝐫, x̂, root(;), [[a,b];[c,d]], "a/b" gom tử/mẫu): **64,4% / 61,6%** qua đường thật, 0 ký hiệu sót.
- Trần ~65% vì lời chuẩn DIỄN GIẢI nghĩa ("số phần tử", "số Stirling loại hai", "phép nghịch đảo tác dụng lên b") — luật không suy ra được. Đừng tối ưu tiếp theo điểm này; nghe thử mới là thước đo.
- Bẫy: đường dẫn Windows `D:\phanmem\out_v1` trông như lệnh LaTeX; tên file `a_b_c.wav` trông như chỉ số; `$650 ... $` là tiền. Chỉ nhận LaTeX khi đa số lệnh là lệnh BIẾT (`LENH_BIET`), bỏ qua dòng có `X:\`, backtick, đuôi file.
- Bẫy cũ lộ ra: `_chuan_unicode` SẬP với "³⁺" (int("3+")) — đã sửa thành "mang điện tích ba dương".

## L-040 — Biến "a" kẹp giữa nguyên âm bị nuốt khi đọc ("hai a ích" -> "hai ích") (2026-12-01)
- Người dùng nghe "ax²" trong "bậc hai ax²" mất chữ "a"; gõ riêng "a ích bình phương" thì đủ. G1 vẫn cho "a" 93 ms (không phải lỗi độ dài) — do 3 nguyên âm liền "ha**i** **a** **í**ch" trôi vào nhau.
- Thử (Whisper, 2 lần mỗi bản): gốc "2X bình phương"; thêm phẩy trước -> "ách"; "a, ích" -> đủ nhưng ngắt rời; **"a nhân ích" -> "2A nhân ích" cả 2 lần** => chọn.
- Luật (`rules_formula._doc_bien`): chỉ chữ "a" đứng trước biến bắt đầu bằng nguyên âm mới chèn "nhân" ("un" giữ nguyên).
- "trừ" Whisper nghe "chữ": giọng Bắc gộp tr/ch, không phải lỗi bộ đọc.

## L-041 — Đầu LPCNet "bỏ qua" F0 đầu vào vì kênh quá nhỏ; phóng kênh ×10 mới học được (2026-12-02)
VietSpeakHD-LPCNet (`research/vietspeakhd_lpcnet/`): đưa F0 flow vào đầu LPCNet gốc -> cao độ vẫn phẳng.
- Kênh F0 vào = log Hz × 0,2 -> dao động chỉ ~±0,02. Tinh chỉnh 30 vòng với F0 THẬT (70% câu): val lệch cao độ 104 -> 105 cent (KHÔNG học).
- Đổi tham số tương đương (conv 1×1): vào = 0,2·S·(logF0 − C), W/S, bias += W·0,2·C (C = 5,377). S=10: 104 -> **66 cent**, val ceps 0,4235 -> 0,4160; S=30: 57 cent, nghe/chấm như S=10.
- Sơn Tinh (Whisper medium, giống so với 60 câu raw): HD 2,5%/0,939 | A 2,9%/0,909/1200 cent | B ép 3,3%/0,897/1278 | **C đầu F0 2,7%/0,910/1251**.
- Train theo lô GPU: 2,2 phút. Phát LPCNet 4 luồng (ctypes nhả GIL, mỗi luồng 1 bộ giải mã): RTF 0,34 -> 0,13.

## L-042 — Đo công bằng: VietSpeak-HD (mel+Vocos) KHÔNG chậm hơn HD-LPCNet trên CPU (2026-12-02)
`research/vietspeakhd_lpcnet/do_toc_do.py` — Ngọc Huyền, Sơn Tinh 104 s, cùng máy (16 luồng logic), cùng torch threads, làm nóng + trung vị 2 lần, flow 4 bước.
| | 4 luồng: toàn văn / RTF* / câu đầu | 1 luồng: toàn văn / RTF* / câu đầu | nạp |
|---|---|---|---|
| HD mel+Vocos | 9,9 s / 0,095 / 176 ms | 18,5 s / 0,176 / 281 ms | 2,5 s |
| HD-LPCNet (phát 4 luồng) | 9,8 s / 0,094 / 301 ms | 24,2 s / 0,232 / 365 ms | 0,1 s |
*RTF tính trên 104 s (LPCNet cộng lại lặng 0,35 s/câu). Phát LPCNet 1 luồng 15 s (lấy mẫu từng mẫu) > Vocos 3,3–7,3 s (iSTFT, theo khung). Số RTF cũ "HD 0,26" là đo kèm nạp/khác cấu hình -> không dùng để so.
-> Lợi thế LPCNet chỉ còn: nạp nhanh, model nhỏ, RAM thấp. Không phải tốc độ. Giả thuyết "Nano backend nhanh hơn" cần xem lại.
- Bổ sung (cùng ngày): HD 2/8/16 luồng: 12,0/8,2/7,5 s (phát Vocos 4,3->1,8 s; âm học ~6 s gần như KHÔNG giảm vì chạy tuần tự từng câu, tensor nhỏ). HD-LPCNet phát N luồng: 14,7/7,4/6,7 s. Đa luồng của HD = luồng torch bên trong (tự động), của LPCNet = nhiều câu cùng lúc (mỗi luồng 1 bộ giải mã C) — trước 2026-12-02 LPCNet chỉ chạy 1 luồng (L-023 "luồng không ảnh hưởng").
- LiquidCodec (step4000+flow, cùng Sơn Tinh, `research/so_sanh_tocdo/bench_liq_sontinh.py`): 4 luồng sinh mã 28,4 s + giải mã 6,1 s = 34,5 s (RTF ~0,33), câu đầu ~0,6 s, nạp ~16 s; 1 luồng 61,9 s (RTF ~0,59). Chậm hơn HD ~3,5 lần (sinh mã flow 12 bước + CFG ×2).

## L-043 — Tăng tốc VietSpeak-HD: âm học bằng NHIỀU TIẾN TRÌNH (luồng thì không ăn thua vì GIL) (2026-12-02)
Hồ sơ âm học (40 câu Sơn Tinh): flow ngữ điệu ~70%, MelHead ~20%; nhiều phép tính nhỏ -> luồng torch không giúp.
- Luồng (nhiều câu cùng lúc, `synth_hd_song_song.py`): 11,6–16 s — KHÔNG nhanh hơn (tranh GIL).
- Tiến trình (`research/vietspeak_hd/hd_nhieu_tien_trinh.py`, mỗi tiến trình 1 bản G1+flow+MelHead, 1 luồng; Vocos 1 lần ở tiến trình chính):
  âm học 1/2/4/8 tiến trình: 11,1 / 5,9 / 3,4 / 2,5 s; Vocos 4/8/16 luồng: 3,2 / 2,1 / 1,7 s.
  **8 tiến trình + Vocos 16 luồng: toàn văn 4,0 s (RTF 0,038)**, trước 9,9 s (RTF 0,095). Nạp ~6 s (giữ pool khi làm dịch vụ).
- Chất lượng giữ nguyên: CER 2,5% / giống 0,938 (bản gốc 2,5% / 0,939). Bẫy: phải nạp Vocos riêng giọng `vocos_hd_best.pt` (Vocos gốc: giống 0,900).

## L-044 — Tài nguyên khi đọc Sơn Tinh 104 s (cả lần chạy, gồm nạp; `research/so_sanh_tocdo/do_tai_nguyen.py`) (2026-12-02)
| Bản | Thời gian lệnh | RAM đỉnh | CPU TB | RTF (chỉ đọc) | 1 giờ ~ |
|---|---|---|---|---|---|
| HD synth_hd.py (lỗi 1 luồng B-017) | 47 s | 1,14 GB | 0,6 lõi | 0,28 | 17 phút |
| HD 4 luồng (đặt lại luồng, gồm chuẩn hoá LUFS 2,3 s) | 20 s | 1,17 GB | 2,4 lõi | 0,14 | 8,6 phút |
| HD 4 tiến trình | 21 s/2 lượt | 2,6 GB | 4,5 lõi | 0,052 | 3,1 phút |
| HD 8 tiến trình | 22 s/2 lượt | 4,6 GB | 7,6 lõi | 0,043 | 2,6 phút |
| HD-LPCNet 4 luồng | 15 s | **0,69 GB** | 2,9 lõi | 0,114 | 6,8 phút |
| saymeai 2 luồng × 8 đoạn | 43 s | 5,4 GB | 6,9 lõi | 0,35–0,38 | ~21 phút |
saymeai (bench_saymeai_sontinh.py): 4×1 RTF 0,84 (~50 phút/giờ); 2×4 0,46; **2×8 0,35 (tốt nhất)**; 1×16 0,43; câu đầu ~0,76 s.

## L-045 — Thanh hỏi/ngã/nặng bị "phẳng" ở VietSpeak-HD: gốc ở MelHead NÉN cao độ thấp, không ở flow (2026-12-02)
`research/thanh_dieu/` — khuôn thanh thật `mau_thanh.py` (3091 câu, MFA + WORLD), chấm `cham_thanh.py` (65 câu MỚI từ truyen.txt).
- Khuôn Ngọc Huyền: hỏi = RƠI MẠNH (biên độ 5,3 bán cung; huyền 3,6) — không vòng lên; ngã vọt cuối +2,3 (cuối câu +3,8).
- Whisper KHÔNG chấm được "ả": bản THU THẬT cũng 0/2 ("óng ả" -> "ống à"). "nữa" thì tin được (thật 15/15).
- Kết quả: gốc "nữa" 17/20, CER 9,4% | A (ép khuôn ngã/hỏi/sắc) 19/20, 9,7% | A2 (+nặng, ngưỡng 0,85) 19/20, 9,5% |
  C1/C2 (tinh chỉnh flow có trọng số thanh / + mất mát hình, 4000 bước) 18/20, ~9,3% — hình thanh trên âm ra KHÔNG đổi |
  A3 (ép 100% khuôn) hình vẫn không đổi, CER 10,5% (hại).
- Nguyên nhân: MelHead bám F0 đi LÊN (+6 -> +6,0) nhưng NÉN đi XUỐNG (−6 -> −3,2); trễ chỉ 13 ms. Đoạn rơi xuống đáy của hỏi/nặng và chỗ trũng của ngã
  bị nén -> nghe phẳng. Sửa ở flow/F0 vào không đủ -> cần tinh chỉnh MelHead (nhánh F0) cho bám cả vùng thấp (như L-041 với LPCNet).

## L-046 — Tăng tốc LiquidCodec KHÔNG train lại: 34,5 s -> 7,7 s cho Sơn Tinh 104 s (2026-12-02)
`research/so_sanh_tocdo/{liq_nhanh.py, liq_pool.py}` — Ngọc Huyền ckpt_liq/step4000 + prosody_st, CPU.
- Số bước (4 luồng, tuần tự): flow ngữ điệu 10 bước (mặc định ẩn trong Prosody.__call__) x MaskGIT 12 vòng = sinh 30,3 s;
  4x12 22,1 s; 4x8 16,2 s; 4x6 13,6 s; **4x4 10,9 s** — CER 5,2–5,4% như nhau (không giảm chất lượng).
- Nhiều tiến trình (4x4): sinh 4 / 8 tiến trình 6,7 / **4,5 s**; giải mã 4x1 / 8x1 / 4x2 = 4,1 / **3,2** / 3,6 s (tuần tự 5,8 s).
- Tổng 8+8 tiến trình ~7,7 s (RTF ~0,074; trước 0,33) nếu chạy nối tiếp; nạp 11–17 s mỗi nhóm (giữ pool khi làm dịch vụ). CER 6,5% (dao động seed, L-017).
- Vẫn chậm hơn HD 8 tiến trình (4,0 s) vì giải mã Liquid nặng hơn Vocos ~2 lần và phải chạy 2 môi trường Python.
