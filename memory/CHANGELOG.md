---
title: Nhật ký thay đổi
tags: [memory, changelog]
updated: 2026-11-29
---

# Changelog

> [!info] Thay đổi ở mức file/code. Diễn biến công việc ở [[PROGRESS]].

## 2026-11-29
### Thêm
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
