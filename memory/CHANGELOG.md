---
title: Nhật ký thay đổi
tags: [memory, changelog]
updated: 2026-12-01
---

# Changelog

> [!info] Thay đổi ở mức file/code. Diễn biến công việc ở [[PROGRESS]].

## 2026-11-30
### Thêm
- `research/caudai/{phan_tich,train_vung,lam_trang,cai_giong,cap_nhat_meta}.py`, `chuoi.sh` — clone hàng loạt 707 giọng + JSON/HTML (L-025).
- `research/vietspeak_nhanh/{song_song.py, train_gpu.py, train_giong_nhanh.sh}` — train VietSpeak gốc nhanh (prepare/MFA/dataset song song, GPU theo lô, G2 riêng) (L-023, D-021).
- `research/moss_vietspeak/{model_liq.py, prep_liq.py, train_liq.py, eval_liq.py, cham_liq.py}` — đầu sinh mã LiquidCodec (L-022).
- `research/piper/thu_piper.py`; `research/so_sanh_tocdo/{bench_vs,bench_zt,bench_liq}.py`; `research/thu_bo_chu/{gen,cham}.py`; các thư mục so sánh (`gen*.py`, `cau.txt`).
- `tools/zt_duoi.py` — sửa đuôi câu ZeroTTS, kiểm "tắt hẳn", chuẩn hoá dấu câu (B-015, B-016).
### Sửa
- `tools/zerotts_nhanh.py` — min_frames 0,2 s/âm tiết + text_temperature 0,1 (L-024); mặc định model 4-bit, gom đoạn 15 s (không tách câu/phẩy), `eoa_extra_frames=3` + `sua_duoi`, đọc lại tối đa 6 lần.
- `synth_v1.py` — kind `liq` (trả mã LiquidCodec).
- `research/moss_vietspeak/prep_liq.py` — chạy song song theo phần.

## 2026-11-29
### Thêm
- `tools/zerotts_nhanh.py` — ZeroTTS nhanh: model 8-bit (MatMulNBits) + đọc song song câu (D-020).
- `research/zerotts_fast/{profile_zt,quant_zt,quant_nbits,gen_novel,eval_q,par_zt,render_zt}.py` — đo, nén, đánh giá ZeroTTS (L-020).
- `research/moss_vietspeak/do_am_sac.py` — đo âm sắc bằng x-vector VieNeu (L-019).
- v1.2: `model_v1.py` (nhánh F0 `f0p`, `f0_feat`, vector giọng `use_spk`), `train_v1.py --f0`, `synth_v1.py` (f0_shift), `eval_run.py`, `watch_cau.py`, `diag_tram.py`.
- v2 cách A: `tai_v2.sh`, `pipeline_v2.sh`, `spk_v2.py`, `train_v2.py`, `synth_v2.py`.
- `research/moss_vietspeak/thu_snap.py`, `thu_muot_f0.py` — thử chống run (snap lưới mã, làm mượt F0).
- `research/moss_vietspeak/so_sanh_cau.py` (so từng âm tiết gốc vs model), `diag_rung.py` (jitter + rung biên độ).
- `research/moss_vietspeak/diag_mot_am.py` — so sánh 1 âm tiết: gốc / MOSS khứ hồi / model (wav, phổ, số đo từng âm vị).
- `tools/clone_voice.py` — clone giọng ZeroTTS từ 5–30 s audio.
- `tools/verify_voice_encoder.py`, `tools/bench_parallel.py`.
- `test_zerotts.py` — đọc Sơn Tinh bằng ZeroTTS theo từng câu.
- `research/moss_vietspeak/` — đề án `DEAN.md`; giai đoạn 0 `phase0_moss.py`; v0 (`model.py`, `prep.py`, `train.py`, `synth.py`, `train_utils.py`, `diag_align.py`); v1 (`model_v1.py`, `prep_v1.py`, `train_v1.py`, `synth_v1.py`); `eval_asr.py`.
- `memory/` + `CLAUDE.md` — hệ thống bộ nhớ dài hạn; `.gitignore`; khởi tạo git.
### Sửa
- `tools/clone_voice.py`: meta.json ghi ASCII-escape (B-004).
- `research/moss_vietspeak/model.py`: MAS dò ngược trên CPU (B-007).

## 2026-11-28
### Thêm
- `tools/zerotts_nhanh.py` — ZeroTTS nhanh: model 8-bit (MatMulNBits) + đọc song song câu (D-020).
- `research/zerotts_fast/{profile_zt,quant_zt,quant_nbits,gen_novel,eval_q,par_zt,render_zt}.py` — đo, nén, đánh giá ZeroTTS (L-020).
- `research/moss_vietspeak/do_am_sac.py` — đo âm sắc bằng x-vector VieNeu (L-019).
- `test_tts_vi.py`, `read_long.py` — Qwen3-TTS-Vietnamese trên GPU 6 GB.

## 2026-12-01
- LearningAI `shared/vietspeak/frontend/normalizer/normalizer.py`, `rules_unit.py`: sửa chuẩn hoá ($, đơn vị 1 ký tự, La Mã sau từ gợi ý, "x" = nhân, v.v., 16 viết tắt) — CHƯA commit repo LearningAI. Đồng bộ `saymeai/saymeai/_vsnorm/`.
- Mới: `research/so_sanh_g2p/` (tao_ca, chay, cham), `tools/khu_xi.py` (khử xì), `research/vietspeak_hd/cham_thanh.py`, `research/vietspeak_hd/doc_sach.py`; `research/moss_vietspeak/doc_dai_liq.py` thêm tốc độ tự nhiên (mục tiêu 0).
- SaymeAI-Flash: `saymeai_flash/nhip.py` + engine (nhịp riêng), `cloud/` (gói GPU thuê), P3 AMP + luồng + mốc mỗi 5 vòng.
- LearningAI normalizer: thêm `rules_formula.py` (công thức toán/lý/hoá, D-027), `normalizer.py` gọi nó đầu `_pre`. Đồng bộ `saymeai/saymeai/_vsnorm/`.
- Mới: `research/so_sanh_g2p/tao_ca_cong_thuc.py`, `ca_cong_thuc.jsonl` (500 ca), `cham_cong_thuc.py`.
- LearningAI normalizer: mới `rules_latex.py`, `rules_unimath.py` (D-028); `rules_formula.py` định tuyến khối công thức; `normalizer.py` sửa sập "³⁺". Đồng bộ `saymeai/_vsnorm`.
- Mới: `research/so_sanh_g2p/cham_500_cong.py`, `cham_500_cong_that.py` (chấm bộ 500 của người dùng).
- `research/vietspeak_hd/train_giong_hd.sh`: thêm bước 5b MelHead-GAN (2000 bước, tự chọn mốc "tỉ lệ chi tiết" 1,05–1,10, mặc định s1000); nghe thử + lệnh đọc dùng head GAN mặc định. QUY_TRINH.md cập nhật.
- Mới: `research/vietspeakhd_lpcnet/synth_hd_lpc.py` (VietSpeakHD-LPCNet: front HD + doc_lien + flow F0 -> đầu LPCNet; `--ep-cao-do`, `--song-song` 4 luồng, tự đổi kênh F0 theo `f0_doi` trong ckpt), `train_f0_that.py` (tinh chỉnh đầu nghe theo F0, L-041 -> `data/<giọng>/ckpt_lpcnet_f0.pt`).
- Mới: `tools/doc_lai_saymeai.py` (đọc lại thư mục bằng saymeai, song song), `tools/so_sanh_bo_du_lieu.py` (so 2 bộ dữ liệu: CER Whisper GPU, SQUIM, giống, cao độ, lặng).
- Mới (thử nghiệm, không sửa synth_hd.py): `research/vietspeak_hd/synth_hd_song_song.py` (luồng — không nhanh hơn), `research/vietspeak_hd/hd_nhieu_tien_trinh.py` (tiến trình — RTF 0,095 -> 0,038, L-043); `research/vietspeakhd_lpcnet/do_toc_do.py`, `research/so_sanh_tocdo/bench_liq_sontinh.py` (đo tốc độ công bằng, L-042); `research/thanh_dieu/dung_6_dau.py` (dựng 6 thanh từ 1 tiếng "a" bằng WORLD).
- `research/vietspeak_hd/synth_hd.py` (người dùng duyệt 2026-12-02): sửa B-017 (1 luồng); `bat_tien_trinh(n)` âm học nhiều tiến trình (L-043); `say_doan()` Vocos theo đoạn ~60 s + CLI ghi dần (truyện dài không tràn RAM); CLI `--threads` (mặc định 8), `--tien-trinh` (mặc định 4, chỉ bật khi >= 8 câu). Sơn Tinh: 1/4/8 tiến trình 10,2/7,3/6,7 s (cũ 29 s).
- Mới: `research/thanh_dieu/` (thanh_lib, mau_thanh -> data/<giọng>/khuon_thanh.json, khuon_thanh (phương án A), cham_thanh, train_flow_thanh (C), so_am_tiet(_lib), thu_tu_moi, thu_bam_f0, thu_bam_am_tiet, do_tre_f0) — L-045. `synth_hd.py`: thuộc tính `khuon` (mặc định tắt).
- Mới: `research/so_sanh_tocdo/liq_nhanh.py`, `liq_pool.py` (LiquidCodec nhanh, L-046).
- 2026-12-02 SaymeAI-Flash `tools/p3_train.py`: `flash_last.pt` ghi đè mỗi vòng (model + optimizer + OneCycleLR + GradScaler, ghi tạm rồi đổi tên); `--resume` đọc file này, giữ lịch lr theo `--epochs` mới; `flash.pt` vẫn = val mel tốt nhất; cờ `--npz` (npz_r6). README_CLOUD cập nhật.
- 2026-12-02 SaymeAI-Flash `cloud/dong_goi.py`: `--npz` (mặc định npz_r6), gói thêm liq_codes + p3liq_thu.py (`--khong-liq` để bỏ), ZIP_STORED + đọc song song theo mẻ. `cloud/chay_p3.sh`: `MO_HINH=mel|liq|ca_hai` (song song, 2 GPU thì tách GPU), `--luong` tự theo nproc, OMP_NUM_THREADS=2, log `p3_mel.log`/`p3_liq.log`.
- 2026-12-02 SaymeAI-Flash `tools/p3liq_thu.py`: `--resume` (`<out>_last.pt` ghi đè mỗi vòng, kèm optimizer/lịch lr/scaler), `--luu-moi 5` (mốc `<out>_eXXX_valY.pt`), tự tạo thư mục ra (gói máy thuê không có `model/`). Gói `D:/phanmem/claude/saymeai_flash_cloud_r6.zip` (1,62 GB: npz_r6 + liq_codes) — đã giải nén thử + chạy 1 vòng độc lập OK.
- 2026-12-02 SaymeAI-Flash: mới `tools/p0_chia_kich_ban.py` (chia kịch bản cho N giọng, lazy greedy vần×thanh + trần lượt đọc + hạn mức nguồn + nhóm giới tính/miền), `saymeai_flash/am_tiet.py` (tách phụ âm đầu/vần/thanh). `cloud/chay_p3.sh`: số nhân từ cgroup, luồng tối đa 28, OMP=1, PATH /venv/main.
- 2026-12-02 SaymeAI-Flash `tools/p3b_mel_gan.py`: `--npz`, `--init`, `--ra`, `--gioi-han-cau 0` = tất cả; bỏ import phoneme_set thừa (máy thuê không có LearningAI/shared). `cloud/chay_p3.sh`: `MO_HINH=gan` (chặng 2 của B, 3000 bước, mốc mỗi 500). `tools/p3liq_danh_gia.py cham`: đổi số trong lời Whisper ra chữ trước khi tính CER.
- 2026-12-02 SaymeAI-Flash (D-031): `saymeai_flash/engine.py` nạp `model/vocos_flash.pt` thay `model/vocos.pt` (đổi tên -> `vocos_nh_hd_b16000.pt`). Mới: `tools/cham_on_dinh.py` (độ ổn định giọng theo cửa sổ), `tools/cham_re.py` (SQUIM độ sạch), `tools/p4_gta.py` (GTA cho Vocos), `tools/p4_vocos.py` (tinh chỉnh Vocos nhiều giọng, `--am-d`), `chay_p4_vocos.sh`, `tools/bench_tien_trinh.py`, `tools/thu_liq_clone.py`.
- 2026-12-03 SaymeAI-Flash: mới `tools/p1b_sinh_500.py` (SaymeAI đọc kịch bản chia_500 cho 500 giọng cd_*, câu bổ sung vần hiếm, tiến độ/ETA, chạy lại được).
- 2026-12-03 SaymeAI-Flash `saymeai_flash/engine.py`: `_vuv` cờ hữu thanh theo âm vị thay vuv G2 (L-062, `vuv_luat`), `ngat_model` + `_chen_ngat` (PauseHead chèn <sil> giữa từ theo giọng, mặc định `model/ngat.pt`). `saymeai_flash/models.py`: lớp `PauseHead`. Mới: `tools/p3p_ngat.py` (train PauseHead), `tools/ho_so_giong.py` (hồ sơ tốc độ/ngắt/cao độ đo từ bản thu có văn bản), `tools/p3f_mel_f0.py` (MelHead bám F0: bộ đọc F0 từ mel + mất mát F0 + lô giãn F0), `tools/p4_gta2.py` (GTA cho Vocos không cần mã LiquidCodec). `khung.py`/`p3_train.py`: thẻ biểu cảm (D-032), `--init`.
- 2026-12-03 saymeai-lm (chưa có git): `tools/doc_van_ban.py --nhip-flash` (nhịp/F0 từ Flash), `tools/nh_npz_flash.py` (npz Flash cho NH), `tools/bang_giong.py` + `tools/web_bang.py` (dashboard so sánh câu gốc ↔ model + Sơn Tinh, câu ngẫu nhiên, cắt lặng như nhau, `--ngat`, `--ho-so`, `--tinh`), `tools/web_log.py` (trang log GPU, chỉ 127.0.0.1).
- 2026-12-04 SaymeAI-Flash: `engine.py` (vocoder="nsf"/nsf_dev, `_giong_nhip` kNN cho giọng clone, sàn âm tiết cuối câu `he_so_cuoi`, file gộp dịch vụ: bảng giọng/Vocos/PauseHead trong 1 file, `thoi_luong_noi`, `cat_lang` tuỳ chọn, `save` theo sample_rate, sửa do_nhip resample), mới `saymeai_flash/nsf_vocoder.py` + `saymeai_flash/nsf/` (DiffSinger, Apache-2.0), `saymeai_flash/nhan.py`, `tools/dong_goi_dichvu.py`, `tools/p3s_nhan.py`, `tools/p5_rieng.py`, `tools/thu_nghiem/*` (5 vocoder), `docs/FLASH_V2.md`; `ho_so_giong.py` (đo trên GPU, hiệu chỉnh tốc độ theo thời lượng model), `p3p_ngat.py --min-ngat`, `p4_vocos.py --nhe/--tu/--val`. saymeai-lm: `bang_lm.py`, `web_bang.py` (chia trang), `doc_van_ban.py --giong-dv`, `--vuv-g2`. doctiengviet: `research/vietspeak_hd/synth_hd.py` vuv theo âm vị.
