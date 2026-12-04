---
title: Kinh nghiệm kỹ thuật
tags: [memory, lessons]
updated: 2026-12-04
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

## L-047 — MFA ĐA GIỌNG (SAT) sửa hẳn lỗi gióng của SaymeAI-Flash (2026-12-02)
- Model MFA 1 giọng nữ ("nho") gióng 91 giọng: âm tiết < 40 ms 4,62%, âm vị 1 khung 14,5% (giọng nam tệ nhất: huu_phuoc 52%/75%, quoc_thang 46%/71%) — xem R6 trong L-036.
- `mfa train` trên 91 giọng × 40 câu (thư mục con = người nói -> SAT), 40 phút, -j 12; gióng toàn bộ 12 tiến trình ~30–37 phút.
- Kết quả: âm tiết < 40 ms **0,05%**, âm vị 1 khung **0,2%**; cổng lọc (âm tiết ngắn > 10% hoặc 1 khung > 35%) chỉ bỏ 56/25.220 câu.
- Bài học: MFA cho nhiều giọng phải train đa giọng; đừng tái dùng model 1 giọng. Chạy được tiếp sau mất điện nhờ dấu `out/sN/xong` mỗi nhóm (phải giữ đúng `-n` để chia nhóm như cũ).

## L-048 — A/B LiqFlash (sinh mã LiquidCodec) vs MelHeadFlash+Vocos, 10 giọng, npz_r6, 30 vòng (2026-12-02)
- Cùng nhịp + F0 thật, 40 câu val giọng đã train + 8 giọng giữ lại × 6 câu (`SaymeAI-Flash/danh_gia_liq/`, log `ab_danh_gia.log`). Train mỗi bản ~12 phút GPU nhà.
- Giọng đã train — CER / giống / lệch hình thanh: thật 12,4% / 0,843; **A liq 14,3% / 0,777 / 0,80**; **B mel 11,5% / 0,736 / 0,82**.
- Giọng chưa train (clone): thật 4,8% / 0,863; **A 8,4% / 0,530 / 0,98**; **B 7,0% / 0,419 / 0,77**.
- Tốc độ CPU 8 luồng cho 256 s âm: A sinh mã 13,1 s + giải mã Liquid 19,3 s ≈ RTF 0,13; **B 8,6 s ≈ RTF 0,034 (nhanh ~3,8×)**.
- Kết luận: A giống giọng hơn rõ (+0,04 đã train, +0,11 clone) nhưng chậm hơn, CER và thanh (clone) kém hơn. Ưu tiên tốc độ -> B cho P3 đủ; A chỉ đáng theo nếu âm sắc clone là điểm nghẽn.

## L-049 — Train trên máy thuê: GPU 5090 ngồi chơi vì ghép lô Python nghẽn GIL (2026-12-02)
- LiqFlash 83 giọng (23.600 câu, lô 32) trên RTX 5090: 1,65 phút/vòng nhưng GPU bận **0–2%**, process Python 170–300% CPU dù `--luong 28` -> ThreadPoolExecutor ghép lô (dau_vao/mo_rong từng câu) bị GIL, thêm luồng vô ích.
- Container Vast: `nproc` báo nhân MÁY CHỦ (256); số nhân thật lấy từ `/sys/fs/cgroup/cpu.max` (30). Ảnh Vast mới: torch ở `/venv/main`, `activate` chỉ chạy bằng bash (sh báo "Bad substitution") -> thêm `/venv/main/bin` vào PATH. tmux tự mở của Vast nuốt lệnh `tmux new -d "cmd"` -> dùng `send-keys`.
- Việc cần làm: tính sẵn phần cố định của dau_vao lúc nạp + ghép lô bằng đa TIẾN TRÌNH (DataLoader num_workers), bắt buộc trước khi train 500 giọng (dữ liệu ×6).

## L-050 — LiqFlash 83 giọng (npz_r6, 30 vòng, Vast 5090 ~52 phút) tốt hơn hẳn bản 10 giọng (2026-12-02)
- Chấm đã sửa (đổi số trong lời Whisper ra chữ). Bản thật: CER 4,4% đã train / 2,7% clone; giống 0,858 / 0,863.
- **A e029 (`model/flash_liq/liq.pt`)**: đã train CER 6,9%, giống 0,790, lệch thanh 0,61 bán cung; **clone CER 3,8%, giống 0,633, thanh 0,68**.
- A e020: CER 6,2% / 3,9%, giống 0,788 / 0,636, thanh 0,67 / 0,76 -> e029 thanh tốt hơn rõ, chọn e029.
- So A 10 giọng (L-048): clone CER 8,4% -> 3,8%, giống 0,530 -> 0,633, thanh 0,98 -> 0,68 bán cung. Nhiều giọng giúp clone đúng như dự đoán.
- B trong lần chấm này vẫn là ab_mel10 (10 giọng) -> không so công bằng; chờ B 83 giọng + GAN.
- Tốc độ không đổi: A RTF ~0,13 (sinh mã 13 s + giải Liquid 20 s / 261 s âm).

## L-051 — Flash B 83 giọng (npz_r6) + GAN MelHead trên Vast 5090: hết nhòe ở bước 1500–2000 (2026-12-02)
- Chặng 1 L1: 40 vòng, 75 phút, val mel tốt nhất 0,1776. Chặng 2 GAN (L1+delta+GAN, toàn bộ câu, 3000 bước): 7,5 phút.
- Độ dính (thật 0,754 đã train / 0,735 clone): bước 0 0,816/0,785 -> 1000 0,771/0,737 -> **1500 0,763/0,729** -> **2000 0,756/0,723** -> 3000 0,775/0,742 (nhòe LẠI). Chi tiết thời gian thật/model 1,39 -> 1,07 (s2000).
- L1 tăng nhẹ khi GAN (0,150 -> 0,173) — đúng như L-036: không chọn theo L1. Chọn mốc 1500–2000; >2500 GAN làm kém đi.
- Mốc ở `SaymeAI-Flash/model/flash_r6/gan/B_s{1000,1500,2000}.pt` (đủ khoá như flash.pt, engine nạp trực tiếp).

## L-052 — A (LiqFlash) vs B+GAN (MelHeadFlash GAN s1500) 83 giọng: B thắng nhẹ + nhanh gấp đôi (2026-12-02)
- Cùng bộ câu, nhịp + F0 thật. Đã train: thật 4,4%/0,858; A 6,9%/0,790/thanh 0,61; **B s1500 4,9%/0,810/0,62**; B s2000 5,4%/0,812/0,68.
- Clone (8 giọng giữ lại): thật 2,7%/0,863; A 3,8%/0,633/0,68; **B s1500 2,8%/0,616/0,67**; B s2000 2,9%/0,624/0,69.
- Sơn Tinh Ngọc Huyền (clone 1 câu, chuỗi đầy đủ, 4 tiến trình): A CER 3,3% RTF 0,093; **B s1500 3,1% RTF 0,051**; B s2000 3,5% RTF 0,048.
- GAN đóng khoảng cách giống giọng của B (0,499 -> 0,616 clone khi lên 83 giọng + GAN) -> ưu tiên tốc độ: chọn **B s1500** làm Flash mặc định; A giữ làm phương án (giống hơn ~0,02 khi clone).

## L-053 — Độ ổn định giọng theo thời gian: HD > B+GAN > A (2026-12-02)
`SaymeAI-Flash/tools/cham_on_dinh.py`: cửa sổ 3 s (bước 1,5 s, bỏ lặng), x-vector so với tâm 40 file thật Ngọc Huyền; Sơn Tinh.
| Bản | giống TB | lệch chuẩn | thấp nhất | % cửa sổ tụt >0,1 | giống 2 cửa sổ liền kề |
|---|---|---|---|---|---|
| Thật (40 file ghép) | 0,873 | 0,027 | 0,779 | 0% | 0,869 |
| HD (train riêng) | 0,845 | 0,022 | 0,793 | 0% | **0,917** |
| Flash A LiqFlash | 0,699 | 0,039 | 0,586 | 1,5% | 0,841 |
| **Flash B s1500** | **0,714** | 0,043 | **0,627** | 0% | **0,883** |
| Flash B s2000 | 0,704 | 0,040 | 0,610 | 0% | 0,881 |
- HD giữ giọng chắc nhất. B ít trôi giọng hơn A (liền kề 0,883 vs 0,841, không tụt); A lấy mẫu MaskGIT nên câu nọ khác câu kia.
- Người dùng nghe: B còn tiếng rè "eo éo" nhỏ ở nền (Vocos gặp mel dự đoán) -> hướng sửa: tinh chỉnh Vocos trên mel của B (như vocos_hd_best cho HD).
- Bổ sung saymeai hiện tại (cùng cách chấm, Sơn Tinh Ngọc Huyền): `sontinh_saymeai.wav` giống TB 0,812, lệch chuẩn 0,041, thấp nhất 0,631, tụt 3,2%, liền kề 0,868; bản stream 0,828 / 0,035 / 0,677 / 1,6% / 0,877. -> giống hơn Flash (~0,81–0,83 vs 0,71) nhưng dao động ngang Flash B và có đoạn tụt; HD vẫn ổn định nhất.
- Đa tiến trình Flash B s1500 (Sơn Tinh 108,5 s, máy 16 luồng logic): 1/2/4/8 tiến trình 18,5 / 9,7 / 5,5 / **3,8 s (RTF 0,035)** — tăng gần tuyến tính, nhỉnh hơn HD 8 tiến trình (4,0 s). SaymeAI (tự hồi quy) tốt nhất 2×8 RTF 0,35, thêm tiến trình chỉ +20%.
- Stream Flash B s1500 (`say_stream`, 1 tiến trình 4 luồng, Sơn Tinh Ngọc Huyền): khúc âm đầu **~150–166 ms**, RTF 0,115, không lần nào phát bị chờ (máy luôn tạo nhanh hơn tốc độ phát).
- Stream vs file (B s1500, Sơn Tinh): giống TB 0,728 vs 0,734, thấp nhất 0,587–0,603 vs 0,641–0,644, stream có 4,5% cửa sổ tụt (3/66) cả với seed khác và ngu_canh 48 -> không do chỗ nối Vocos hay seed; nghi do tách câu đầu ở dấu phẩy / tăng gain 7 dB + tanh. Chênh nhỏ, chưa nghe tai.
- So VieNeu (cùng thước đo, Sơn Tinh Ngọc Huyền, file L-026): giống TB Turbo 0,856 / Turbo int8 0,859 / Nano16 0,793 / Nano8 0,793 vs **B 0,714**; dao động VieNeu 0,024–0,030 (B 0,043). -> B THUA rõ về giống giọng clone; hơn về tốc độ (RTF 0,035–0,05 vs Nano8 0,15, Turbo 0,48–0,67). Hướng bù: 500 giọng + tinh chỉnh Vocos.

## L-054 — Tiếng rè của Flash B = Vocos RIÊNG Ngọc Huyền bị dùng cho mọi giọng (2026-12-02)
`SaymeAI-Flash/model/vocos.pt` = bản sao `vocos_hd_b16000` (tinh chỉnh theo mel HD của NH). Engine tự nạp nó -> mọi giọng Flash qua Vocos 1 giọng.
SQUIM không tham chiếu (`tools/cham_re.py`, cửa sổ 4 s), Sơn Tinh B s1500:
| Giọng | Vocos | MOS | PESQ* | STOI* | SI-SDR* |
|---|---|---|---|---|---|
| NH thật | – | 4,34 | 3,80 | 0,994 | 26,9 |
| NH | riêng NH b16000 | 4,22 | 3,25 | 0,984 | 18,6 |
| NH | gốc charactr | 4,21 | **3,58** | 0,992 | **23,6** |
| adam thật | – | 4,99 | 4,05 | 0,996 | 23,9 |
| adam | riêng NH b16000 | 4,64 | 2,55 | 0,950 | 10,5 |
| adam | gốc charactr | **4,95** | **3,82** | 0,994 | **20,3** |
- Độ giống (x-vector) gần như không đổi giữa 2 Vocos (NH 0,734/0,729; adam 0,890/0,875) -> thước đo giống KHÔNG bắt được rè; phải dùng SQUIM/PESQ*.
- Bộ chấm A/B (`p3liq_danh_gia.py`) vốn dùng Vocos gốc -> số L-048..L-052 không dính lỗi này; còn engine/bench/stream thì dính.
- Sửa: đổi tên -> `model/vocos_nh_hd_b16000.pt`; engine nạp `model/vocos_flash.pt` (Vocos nhiều giọng) nếu có, không thì Vocos gốc. Tinh chỉnh Vocos nhiều giọng: `tools/p4_gta.py` (GTA của B s1500, nhịp+F0 thật, khớp khung: lệch 0 khung L1 0,49, lệch 1 khung 0,66) + `tools/p4_vocos.py` (khởi động D 1000 bước).
- Người dùng nghe (Sơn Tinh NH): bản Vocos RIÊNG NH "trong hơn, bớt tiếng nhại" hơn Vocos gốc — NGƯỢC SQUIM (PESQ* 3,25 < 3,58). -> SQUIM không đủ tin để chọn Vocos; chọn bản P4 phải kèm nghe tai. Vocos tinh chỉnh đúng giọng có ích -> Vocos nhiều giọng P4 kỳ vọng đem lợi ích đó cho mọi giọng; giọng nam (adam) cần nghe xác nhận Vocos NH có tệ thật không.

## L-055 — Máy nhà 16 GB RAM: không chạy chồng SaymeAI + train Vocos + Whisper large CPU (2026-12-03)
- Chạy cùng lúc: P1b SaymeAI 8 song song (~5 GB), P4 Vocos (GPU, nạp dữ liệu), PhoWhisper-large CPU (~3 GB fp16 -> int8) => hết RAM, Claude Code dừng cả 3 tiến trình nền (01:4x).
- Trạng thái lúc dừng: P1b 20/500 giọng (2455 file, 4,25 h âm, chạy lại được); P4 Vocos chưa tới mốc 2000 bước sau ~2 h (không có last.pt -> mất công); so Whisper chưa ra kết quả.
- P4 Vocos trên RTX 2060 + CPU bận: < 2000 bước / 2 h -> quá chậm ở máy nhà khi CPU bị chiếm; nên chạy riêng hoặc thuê GPU.
- Bài học: chạy tuần tự hoặc tối đa 1 việc nặng RAM + 1 việc GPU; log train phải ghi thẳng (python -u > file), không qua `grep` (bị giữ đệm, không thấy tiến độ).

## L-056 — Bộ lấy giọng: x-vector (Flash) vs voice_emb SaymeAI trên giọng thật (2026-12-03)
- `SaymeAI-Flash/tools/so_bo_lay_giong.py`: 80 giọng caudai, mẫu 10 s, lấy từ bản 1.wav tìm lại bằng bản 2.wav.
- x-vector 192: cùng người 0,914 / khác người 0,203 (cách 0,711), EER 0%, top-1 100%, 352 ms/mẫu.
- voice_emb 10×768: cùng 0,999 / khác 0,987 (cosine thô gần như hằng — có thành phần chung lớn, phải trừ trung bình nếu dùng), EER 0,1%, top-1 100%, 2.052 ms/mẫu (MOSS-Nano PyTorch).
- => Cả hai đều PHÂN BIỆT người đủ tốt; phép thử này KHÔNG quyết định được bên nào giúp clone giống hơn. Chỉ biết sau khi train Flash điều kiện theo voice_emb (dữ liệu 697 giọng do SaymeAI sinh TỪ chính voice_emb -> khớp thầy). Đề xuất train A/B ở đợt GPU.

## L-057 — LM tự hồi quy trên CPU: nút thắt là băng thông RAM, sinh LÔ nhiều câu gần như miễn phí (2026-12-03)
- SaymeAI-LM P1 (trọng số ngẫu nhiên, 4 luồng): 6x512 mỗi bước lõi ~11,6 ms dù 1 lớp Linear riêng chỉ 0,07 ms -> aten::mm chiếm ~57–60%, đổi 1/4 luồng không nhanh hơn => đọc trọng số từ RAM mỗi bước.
- Đầu sâu 12 bước tuần tự (12 mã/khung) tốn hơn cả lõi (7,6 s vs 5,4 s / 10 s âm) -> đổi đầu song song (GFSQ 12 nhóm song song, không phải RVQ).
- Lô câu cùng giọng: 12x768 RTF 0,58 (1 câu) -> 0,20 (4) -> 0,12 (8) -> 0,08 (16). int8 động chỉ giúp câu đơn (0,58 -> 0,40), lô lớn gần như không khác.
- Áp dụng: đọc văn bản dài = chia câu rồi sinh theo lô 8; stream câu đầu riêng. Số đủ: `saymeai-lm/KIEN_TRUC.md` mục 10.

## L-058 — LM 73M train từ đầu trên 1,76 h một giọng: HỌC THUỘC sau ~1.500 bước (2026-12-03)
- SaymeAI-LM P2 Ngọc Huyền (2.999 câu, 8x512, dropout 0,1, lr 3e-4, lô 3.000 khung): loss train 3,57 (b1000) -> 1,01 (b1500) -> 0,16 (b2300) nhưng VAL 6,86 (b1000) -> 11,32 (b2000). Dừng ở b2300.
- Nguyên nhân: LM tự hồi quy chép lại mã khung trước rất dễ, dữ liệu quá ít -> nhớ từng câu. Câu đọc thử (mốc b1000) chưa thành tiếng nói rõ.
- Áp dụng: KHÔNG train LM từ đầu trên 1 giọng ít dữ liệu. Train trước nhiều giọng (data/flash: 91 giọng, 25.217 câu ~20,8 h, đã có liq_codes + npz_r6) hoặc 697 giọng (~125 h), rồi tinh chỉnh giọng đích; theo dõi VAL mỗi 500 bước, giữ best theo VAL.

## L-059 — Model nhiều giọng: tinh chỉnh riêng có lợi cho Flash, không cho LM (2026-12-03)
- Flash 697 (+thẻ) tinh chỉnh 20 vòng trên 3.091 câu NH: Sơn Tinh WER 8,2% -> 6,9%, giống giọng 0,744 -> 0,778, hết rè/kéo lê. Val mel tốt nhất ở vòng 7 (train vẫn giảm -> chọn theo val).
- LM p5 tinh chỉnh NH (trộn flash83, lr 3e-5): VAL tốt nhất ngay bước 500, WER 9,5% -> 10,2%. LM 140M cần >~5 h một giọng mới nhớ riêng (xem [[LESSONS#L-058]]).
- Nhịp/F0 lấy từ Flash cho LM: kém nhịp riêng NH (13,6% vs 9,5%) với giọng có bộ nhịp riêng; chỉ dùng cho giọng clone.
- Flash tinh chỉnh thẻ lô 64 OOM trên 32 GB (câu thẻ dài) -> lô 24.

## L-060 — "Kéo lê lặp lại" của Flash là do Vocos GỐC bị ép hop 240, không phải mel (2026-12-03)
- Vocos charactr/vocos-mel-24khz train hop 256; engine đặt `voc.head.istft.hop_length = 240` (100 khung/s) mà không train lại -> lệch pha giữa khung -> vang/kéo lê lặp lại. SQUIM (MOS/PESQ*/SI-SDR*) KHÔNG bắt được: mel thật -> Vocos gốc vẫn chấm PESQ* 3,93 nhưng người nghe nghe rõ kéo lê.
- Mel thật -> Vocos riêng NH (vocos_nh_hd_b16000.pt, train hop 240): người dùng xác nhận "mất kéo lê luôn".
- Hệ quả: Flash/HD phải dùng Vocos đã train hop 240. NH: vocos_nh_hd_b16000.pt. Nhiều giọng: phải train xong Vocos nhiều giọng hop 240 (model/vocos_ft, đã dừng b6000). Chấm vocoder phải NGHE, không chỉ SQUIM.

## L-061 — Flash NH: thanh điệu bị NÉN ở MelHead, F0Flow đúng; flash_dur.pt sau --init là DurHead NỀN (2026-12-03)
- Đo 80 câu NH (độ dài thật, nửa cung so trung vị câu, [đầu, giữa, cuối] âm tiết): F0Flow bám thật (ngã cuối +3,5 -> +3,9; hỏi cuối -3,5 -> -3,8) nhưng âm thanh ra bị nén: ngã +2,3, hỏi -2,5, nặng cuối -2,4 -> -0,8. Người dùng nghe "mây phủ -> mây phù", Whisper: phủ->phụ, ta->tạ, hô->hộ, phán->phạt.
- Tạm: phóng F0 vào MelHead ×1,5 quanh TB (nhip "gian_cao_do"): Sơn Tinh 22 -> 18 lỗi, hết phủ->phụ; còn ngang->nặng (ta, hô) và nặng vẫn phẳng. Sửa gốc: train lại MelHead để bám F0 (tăng biên F0 / augment dịch cao độ / mất mát F0) — cần GPU.
- `nh_flash_dur.pt` (p3_train --init, chọn theo val dur) trùng hệt DurHead nền 697 -> đọc nhanh 9%, "bây" ngắn 11%. Dùng DurHead trong nh_flash.pt (tỉ lệ 0,99). Kiểm file dur sau mỗi lần --init.
- WER PhoWhisper có thể bị thổi lên do Whisper BỊA câu ở đoạn lặng cuối file (15,9% với cùng 22 lỗi) — đọc bảng lỗi, đừng chỉ nhìn WER.

## L-062 — Flash: cờ HỮU THANH (vuv) của G2 lệch train/đọc -> đuôi âm hụt + đọc sai; luật theo âm vị sửa 21 -> 6 lỗi (2026-12-03)
- MelHead train với vuv THẬT nhưng lúc đọc nhận vuv của G2. Đo NH: G2 khớp vuv thật 0,735 (âm tiết cuối câu 0,666): n 0,77/ng 0,74/j 0,64 bị tắt thanh; s 0,73/c 0,77/k 0,74 bị bật thanh (thật 0,23–0,36).
- Triệu chứng người dùng nghe: "ạ", "nữa" cuối câu bị cắt hụt. Với nhịp + F0 + vuv THẬT, năng lượng âm tiết cuối đúng như người thật -> không phải MelHead/Vocos.
- Sửa (engine._vuv): vô thanh = {c,k,t,p,s,ch,kh,th,f,<sil>}, còn lại hữu thanh; thẻ ≥39 giữ G2. Khớp 0,879 (âm tiết cuối 0,869). Sơn Tinh Flash NH: 21 -> 6 lỗi Whisper, CER 10,0 -> 6,3% (HD: 9 lỗi).
- Điều tra "NH đọc nhanh": DurHead KHÔNG lệch (3.091 câu, tỉ lệ 0,996; âm tiết dài nhất −2,5%); 5 câu dashboard đầu tiên lệch do chọn mẫu + bản gốc có ~0,35 s lặng đầu -> dashboard chọn câu ngẫu nhiên + cắt lặng như nhau.
- Việc tiếp: kiểm tra cùng lỗi vuv ở LM (doc_van_ban lấy vuv từ backbone VietSpeak) và HD.

## L-063 — "Thanh dẹt" chủ yếu do vuv G2, không phải MelHead; MelHead bám F0 (p3f_mel_f0) gần như không thêm gì đo được (2026-12-04)
- Bảng thanh (pyin trên âm thanh ra, NH, nhịp thật): khi đưa vuv THẬT vào MelHead gốc (the_flash), cuối thanh hỏi −3,1 (thật −3,6; trước với vuv G2 −2,5), ngã +2,7 (thật +3,4; trước +2,3) -> phần lớn "nén thanh" ở L-061 là do vuv G2 (L-062).
- p3f_mel_f0 (12k bước, 1.368 giọng): hệ số bám đo bằng bộ đọc F0 E: 0,76 -> 0,99, lỗi F0 0,24 -> 0,06 nửa cung, L1 0,2132 -> 0,2196; NHƯNG pyin trên âm thanh ra gần như y hệt the_flash. Nghi MelHead "chiều" bộ đọc E. Chọn bản theo tai người dùng.
- Sơn Tinh (NH x-vector, Vocos NH, vuv luật, PauseHead): the_flash 5 lỗi Whisper / the_f0 6 lỗi (HD 9). Thanh nặng giữa âm tiết vẫn cao (+1,4 vs thật 0,0) ở cả hai — có thể do pyin với giọng kẹt.

## L-064 — "<sil>" ngắn của MFA giữa âm tiết = NGẬM HƠI trước âm tắc, không phải ngắt; dạy PauseHead bằng chúng -> đọc giật từng chữ (2026-12-04)
- Người dùng nghe Quốc Thắng (PauseHead v1): "đọc từng chữ giật cục". Câu "Món bún bò Huế…": người thật ngắt 3 chỗ ~400 ms; MFA còn đánh <sil> 27–53 ms trước c/k/d/t (18% c, 17% k, 12% z, 11% t) -> PauseHead v1 học cả chúng, chèn 10 chỗ ngắt.
- Sửa: `p3p_ngat.py --min-ngat 8` (chỉ <sil> ≥ 107 ms là ngắt). Bản 91 giọng (npz_r6): đúng 3 chỗ như người thật. Bản 697 (dữ liệu SaymeAI sinh, ngắt thật chỉ 2,3%) quá dè dặt (model 0,6%, F1 0,25) -> dùng bản 91 giọng làm model/ngat.pt (v1 giữ ngat_v1_697_ngam_hoi.pt).
- Bỏ ngậm hơi -> Quốc Thắng nhanh 11% (các khoảng ngậm hơi cộng lại đáng kể) -> HIỆU CHỈNH tốc độ theo bản thu (`ho_so_giong.py --wav --ngat`): đọc lại 20 câu thật, chỉnh toc_do (0,961 -> 0,864): 73,5 s thật / 73,1 s model.

## L-065 — Nhấn nhá: model chung ĐÃ tái tạo tương phản nhấn của người thật; dữ liệu 697 (SaymeAI sinh) KHÔNG có nhấn (2026-12-04)
- Thêm 3 kênh nhấn sea-g2p (nhấn/nhẹ) vào DurHead + F0Flow (`tools/p3s_nhan.py`, `saymeai_flash/nhan.py`): trên 697 giọng, chênh cao độ âm tiết nhấn − nhẹ của "thật" = −0,02 nửa cung (giọng TTS đọc đều) -> không học được gì, val dur xấu đi (0,0369 -> 0,0410).
- Trên giọng NGƯỜI THẬT (691 VieNeu + NH): thật +0,60, model chung CHƯA thêm kênh đã +0,58 nửa cung -> model chung đã nhấn đúng mức; thêm kênh không cần. Muốn nhấn nhá mạnh hơn: cần dữ liệu người thật biểu cảm hơn / đánh dấu nhấn (`*từ*`) / luật hoặc LLM chọn từ nhấn.
## L-066 — Máy Vast "256 nhân" thực tế chỉ ~14 nhân (tải ~13): việc nặng CPU song song 48 tiến trình chậm hơn 50 lần — đẩy phần nặng lên GPU (2026-12-04)
- ho_so_giong 48 tiến trình CPU: 23 giọng/34 phút. Đo hồ sơ trên GPU + hiệu chỉnh tốc độ bằng THỜI LƯỢNG MODEL (engine.thoi_luong_noi, không sinh âm thanh) + 12 tiến trình: 678 giọng/14 phút.
- Lệnh ssh có `pkill -f <mẫu>` mà chuỗi lệnh chứa mẫu đó -> tự giết phiên ssh (exit 255). Dùng file script + pgrep/kill trong script.

## L-067 — Kéo lê còn lại của Flash (697 giọng) nằm ở MEL của MelHead, KHÔNG ở vocoder: thử 5 vocoder (2026-12-04)
- Phép thử mỗi câu [gốc | mel THẬT -> vocoder | mel Flash -> Vocos GAN | mel Flash -> vocoder] trên cd_bui_khanh_linh_f738 với: Vocos GAN hop 240 (b26000), BigVGAN-v2 (nvidia 24k 100band, đổi mel HTK->Slaney + co 100->93,75 khung/s), FreeV (train lại 3k bước), RNDVoC (LibriTTS 24k train sẵn, 3,6M), HiFi-GAN V3 (train từ đầu, 8·6·5). Người dùng: "bản 2 trong và bản 4 nào cũng kéo lê" -> lỗi ở mel Flash.
- Chi phí/tốc độ ghi nhận: BigVGAN-v2 112M (CPU chậm); RNDVoC GPU RTF 0,013; FreeV CPU RTF 0,02–0,06; HiFi-GAN V3 1,47M CPU RTF 0,12. GAN-WaveNeXt 2: không mã nguồn, 410 GPU-h.
- Hướng sửa: MelHead + GAN (tools/p3b_mel_gan.py bản B, chỉ số "dính" t~t+3 và "chi tiết thời gian" đo đúng hiện tượng nhòe/kéo lê), rồi GTA mới -> tinh chỉnh Vocos. Cắt lặng (engine.cat_lang) chỉ xử lý phần trong khoảng lặng.

## L-068 — Giọng CLONE nuốt chữ: DurHead quá nhạy với x-vector lạ -> kéo x-vector về kNN giọng đã học cho nhịp/cao độ (2026-12-04)
- Người dùng: clone Quốc Thắng (NSF lẫn Vocos) mất chữ ("ở núi Tản Viên", "tinh", "tám"); Hà My ít hơn. Đo: x-vector clone (cos 0,97 với x-vector dữ liệu của chính người đó) vẫn làm DurHead co "ở núi Tản Viên" còn 46/84/131/133 ms (dữ liệu: 65/139/195/195; NH 81/196/238/270). Quốc Thắng xa mọi giọng trong bảng (gần nhất cos 0,77; Hà My 0,85) -> ngoài vùng đã học.
- Sửa engine `_giong_nhip`: giọng ngoài bảng -> x-vector cho DurHead/PauseHead/F0Flow = 30% clone + 70% trung bình có trọng số 5 giọng gần nhất; MelHead vẫn x-vector clone. -> 113/219/293/298 ms; Sơn Tinh QT 26 -> 13 lỗi Whisper, hết cụm bị thiếu.
- Bug kèm theo: do_nhip resample âm thanh model với SR=24k cố định trong khi NSF ra 44,1k -> nhịp clone đo sai (cao độ +5 nửa cung, tốc độ ×1,3). Sửa: orig_sr=self.sample_rate.

## L-069 — Clone: đo tốc độ KHÔNG văn bản sai chiều -> nhịp "chỗ nhanh chỗ chậm"; cần lời mẫu (2026-12-04)
- Quốc Thắng: hồ sơ có văn bản toc_do 0,86 (nói chậm); do_nhip mù từ 20 s mẫu: 1,10 (nói nhanh) + bù ngắt phẩy 2,0 -> nói vội giữa các chỗ ngắt dài (người dùng: "chỗ đọc nhanh, chỗ đọc chậm", "khắp các vùng" nhanh).
- Sửa: clone(van_ban=lời mẫu) -> toc_do = thời lượng CÓ TIẾNG model (engine._chi_am: bỏ mọi <sil>) / thật (librosa.effects.split top_db 35), lặp 2 lần -> 0,77. Không lời: kẹp toc_do 0,85–1,15, gian_nghi_phay 0,7–1,4.
- Tỉ lệ từng âm tiết so TB câu (thật, 74.936 âm tiết): 1% 0,49 | 5% 0,61 | 10% 0,68 | trung vị 0,97 — hư từ ngắn là tự nhiên, không phải lỗi.
