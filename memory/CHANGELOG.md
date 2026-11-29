---
title: Nhật ký thay đổi
tags: [memory, changelog]
updated: 2026-11-29
---

# Changelog

> [!info] Thay đổi ở mức file/code. Diễn biến công việc ở [[PROGRESS]].

## 2026-11-29
### Thêm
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
- `test_tts_vi.py`, `read_long.py` — Qwen3-TTS-Vietnamese trên GPU 6 GB.
