"""Test Qwen3-TTS tiếng Việt (ShiniChien fine-tune) trên GPU nhỏ (RTX 2060 6GB).
Chạy: .venv-tts\\Scripts\\python test_tts_vi.py
"""
import sys, time, os
import torch
import soundfile as sf

MODEL_DIR = r"D:\models\qwen3-tts-vi"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tts_output")
sys.path.insert(0, os.path.join(MODEL_DIR, "vendor"))  # dùng qwen_tts đi kèm repo
from qwen_tts import Qwen3TTSModel

os.makedirs(OUT_DIR, exist_ok=True)

t0 = time.time()
tts = Qwen3TTSModel.from_pretrained(
    os.path.join(MODEL_DIR, "checkpoint-epoch-4"),
    device_map="cpu",             # load + ép kiểu trên CPU trước để tránh OOM lúc load
    dtype=torch.float16,          # RTX 20xx không hỗ trợ tốt bf16
    attn_implementation="sdpa",   # flash-attn 2 không chạy trên Turing
)
DEV = torch.device("cuda:0")
tts.model.to(DEV); tts.device = DEV
st = tts.model.speech_tokenizer
st.model.to("cpu", torch.float32); st.device = torch.device("cpu")  # decoder chạy CPU cho đủ VRAM 6GB
torch.cuda.empty_cache()
print(f"Load model: {time.time() - t0:.1f}s | VRAM: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

TESTS = [
    ("zephyr", "trung tính", "Xin chào, đây là bài kiểm tra giọng đọc tiếng Việt bằng trí tuệ nhân tạo."),
    ("puck", "nói giọng vui vẻ", "Hôm nay trời đẹp quá, chúng ta cùng đi dạo công viên nhé!"),
    ("kore", "trung tính", "Thủ tướng Chính phủ vừa ký quyết định phê duyệt quy hoạch phát triển kinh tế xã hội đến năm hai nghìn không trăm ba mươi."),
]

for i, (spk, instruct, text) in enumerate(TESTS, 1):
    t0 = time.time()
    wavs, sr = tts.generate_custom_voice(
        text=text, language="Vietnamese", speaker=spk,
        instruct=instruct, non_streaming_mode=True,
    )
    dur = len(wavs[0]) / sr
    path = os.path.join(OUT_DIR, f"test{i}_{spk}.wav")
    sf.write(path, wavs[0], sr)
    el = time.time() - t0
    print(f"[{i}] {spk}: audio {dur:.1f}s, sinh mất {el:.1f}s (RTF {el / max(dur, 1e-6):.2f}) -> {path}")

print(f"Peak VRAM: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
