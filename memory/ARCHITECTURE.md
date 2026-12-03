---
title: Kiến trúc hệ thống
tags: [memory, architecture]
updated: 2026-11-30
---

# Kiến trúc — doctiengviet

> [!info] Đọc khi
> Cần biết file/thư mục nào làm gì, môi trường Python nào chạy gì, dữ liệu nằm đâu.
> Lý do chọn kiến trúc: [[DECISIONS]]. Việc đang làm: [[TASKS]].

## 1. Ba "động cơ" đọc tiếng Việt

| Động cơ | Trạng thái | Tốc độ (giây tạo 1 s audio) | Ghi chú |
|---|---|---|---|
| Qwen3-TTS-Vietnamese (ShiniChien) | thử, bỏ | 3,8 (GPU) | 1,7B tham số, 24 kHz, giọng có sẵn tên giống Gemini → nghi distill, xem [[DECISIONS#D-001]] |
| **ZeroTTS** (zeroweight-ai) | **đang dùng** | 1,25 (CPU) | 202M, 48 kHz, 8 giọng + clone, MIT |
| **VietSpeak-MOSS** (tự làm) | **nghiên cứu** | 0,05 GPU / ~0,2–0,3 CPU (ước tính) | xem mục 3 |

## 2. ZeroTTS + công cụ clone giọng

```
văn bản → BPE → text_encoder.onnx → [10 vector giọng | <soa>] → vòng lặp mỗi 80 ms:
          local_frame_decode.onnx (16 mã) ⇄ prefix_step.onnx → MOSS decoder → 48 kHz
```
- Clone: `tools/clone_voice.py` / SaymeAI `POST /voices/clone` — audio **tối thiểu 3 s** (sau cắt lặng; <8 s cảnh báo; nên 10–30 s; tối đa dùng 30 s = 375 khung) → MOSS-Nano encode → `voice_encoder.onnx` → `voice.npz (1,10,768)`.
  Encoder có trong repo trọng số nhưng KHÔNG được tài liệu hoá ([[DECISIONS#D-003]]).
- Kiểm chứng encoder: `tools/verify_voice_encoder.py` (7/8 giọng có sẵn nhận đúng).
- Sơ đồ chi tiết: artifact https://claude.ai/artifact/Upa5ZozpBX2Q7fbenWTwhn

## 3. VietSpeak-MOSS (research/moss_vietspeak/)

### v1 (đang làm)
```
G2P VietSpeak → G1 (âm vị/độ dài) + G2 (F0)  [ckpt_D.pt, ĐÓNG BĂNG, ~1,3M]
  → đặc trưng [213, T100] @100 khung/s → gộp 8 khung = 1 khung MOSS
  → VSMossHead (flow matching, 16M, train) → vector RVQ 512 @12,5 khung/s → MOSS decoder → 48 kHz
Căn chỉnh lúc train: MFA (độ dài theo âm vị, ms). Lúc đọc: G1.dur.
```
| File | Vai trò |
|---|---|
| `model_v1.py` | backbone VietSpeak + `VSMossHead`, `load_backbone_safe` (weights_only) |
| `prep_v1.py` | nhãn MFA + mã MOSS cắt khớp mẫu với audio VietSpeak |
| `train_v1.py` / `synth_v1.py` | train (GPU) / đọc |
| `eval_asr.py` | chấm CER bằng Whisper small (nhóm real / seen / novel) |

### v0 (HỎNG — giữ để tham khảo)
`model.py`, `prep.py`, `train.py`, `synth.py`: tự căn chỉnh MAS theo âm tiết @12,5 Hz → căn sai → sai chữ. Xem [[BUGS#B-008]].

## 4. Môi trường & đường dẫn ngoài repo

| Thứ | Đường dẫn | Ghi chú |
|---|---|---|
| venv GPU | `.venv-tts` | torch 2.7.1+cu118, transformers 4.57.3, qwen-tts — train/MOSS GPU |
| venv CPU | `.venv-zerotts` | torch 2.15.0+cpu, zerotts 0.1.5, onnxruntime 1.32, faster-whisper — trùng phiên bản VietSpeak |
| conda MFA | `C:\Users\Admin\miniforge3` env `mfa` | MFA 3.4.4, gọi `conda.exe run --no-capture-output -n mfa mfa ... --no_use_mp -j 4` |
| Model ZeroTTS | `D:\models\zerotts` | commit HF `18d66815…`, giọng ở `voices/` |
| MOSS-Nano | `D:\models\moss-audio-tokenizer-nano` | commit `6aa02b01…`, Apache-2.0 |
| Qwen VI | `D:\models\qwen3-tts-vi` | chỉ `checkpoint-epoch-4` + `vendor/` |
| VietSpeak | `D:\phanmem\claude\LearningAI` | repo ngoài (MIT). Người dùng CHO PHÉP chạy lpcnet.dll / lpcnet_demo.exe kèm theo (2026-11-29) |

## 5. Dữ liệu (không commit — xem `.gitignore`)

| Thư mục | Nội dung |
|---|---|
| `data/nho_ngot_ngao/raw` | 3.203 wav+txt, 1,76 h, nguồn vieneu (quyền dùng chưa rõ) |
| `data/nho_ngot_ngao/{prep,ckpt}` | dữ liệu/checkpoint v0 |
| `data/nho_ngot_ngao/{vs_feats,mfa_corpus,mfa_textgrid,v1,ckpt_v1}` | pipeline v1 |
| `voice_samples/` | mẫu clone (duyen_ha_my 749 clip, adam_top_top 60 clip) |
| `dataset_report*/`, `tools/dataset_stats.py`, `tools/prepare_manifest.py` | có từ TRƯỚC — phân tích dataset **VieNeu-TTS-140h** (HF, gated) |

## 6. Phần cứng
RTX 2060 6 GB (Turing: không bf16 tốt, không FlashAttention 2), Ryzen 7 2700 8C/16T, driver NVIDIA 621.40.
ZeroTTS trên CPU bị nghẽn băng thông RAM, không phải nhân CPU ([[LESSONS#L-004]]).


## Bổ sung 2026-11-30
| Thứ | Đường dẫn | Ghi chú |
|---|---|---|
| ZeroTTS 4-bit / 8-bit | `D:\models\zerotts_w4`, `D:\models\zerotts_w8` | MatMulNBits; giọng phải chép vào `voices/` của từng bản |
| LiquidCodec | `D:\models\liquid-codec` | LFM Open License; cần `.venv-codec` (transformers 5.x, torch CPU). Từ 2026-12-02 `.venv-codec` có `sea-g2p` -> chạy được CẢ sinh mã + giải mã (D-030, `research/so_sanh_tocdo/LIQUID_NHANH.md`) |
| x-vector VieNeu | `D:\models\vieneu-spk\speaker_encoder.onnx` | thước đo giống giọng (L-019) |
| Piper tiếng Việt | `D:\models\piper-vi`, `.venv-piper` | để so sánh |
| Giọng Ngọc Huyền | `data/ngochuyen/` (raw 3091 câu, vs_feats, mfa_tg, lpcnet, liq, ckpt_lpcnet_gpu.pt, ckpt_v1/g2.pt, ckpt_liq, prosody_st) | nguồn http://103.68.251.92/kichbanfull2/ngochuyen/ |
| venv mới | `.venv-codec`, `.venv-piper` | |

## Kho mã (GitHub, tài khoản VietSpeakTTS) — 2026-12-03
| Thư mục | Repo | Chế độ |
|---|---|---|
| `D:/phanmem/claude/doctiengviet` (bộ nhớ, research) | `VietSpeakTTS/testspeakai` | ⚠️ PUBLIC (CLAUDE.md yêu cầu private — chờ người dùng quyết) |
| `D:/phanmem/claude/SaymeAI-Flash` | `VietSpeakTTS/SaymeAI-Flash` | private |
| `D:/phanmem/claude/saymeai-lm` | `VietSpeakTTS/saymeai-lm` | private (`.gitignore` chặn model/, data/, thu/, *.pt/wav/mp3/npz) |
GitHub CLI: `"/c/Program Files/GitHub CLI/gh.exe"` (đã đăng nhập VietSpeakTTS). Không đưa model/dữ liệu giọng lên repo nào.
