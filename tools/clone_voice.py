"""Clone giọng cho ZeroTTS từ 1 file ghi âm (5-30 giây, giọng rõ, không nhạc nền).

Quy trình: audio -> MOSS-Audio-Tokenizer-Nano (encode) -> mã 16 codebook @12.5Hz
          -> voice_encoder.onnx -> voice_emb (1,10,768) -> voices/<tên>/voice.npz

Chạy (trong thư mục doctiengviet):
  .venv-zerotts\\Scripts\\python tools\\clone_voice.py giong_mau.wav --name anhtuan --gender nam --desc "nam, trẻ, ấm"

Sau đó dùng như giọng có sẵn:  tts.synthesize("Xin chào.", voice="anhtuan")
Chỉ clone giọng của chính bạn hoặc người đã đồng ý.
"""
import argparse, json, os, sys, time
import numpy as np

ZT_DIR = r"D:\models\zerotts"
MOSS_DIR = r"D:\models\moss-audio-tokenizer-nano"
SR = 48000
MAX_FRAMES = 375                      # giới hạn của voice_encoder: 375 khung = 30 giây
FRAME_SAMPLES = SR // 12.5
DEFAULT_TEXT = "Xin chào, đây là giọng nói được tạo bởi ZeroTTS. Chúc bạn một ngày thật vui vẻ."


def load_audio(path, start, max_sec):
    """Đọc mọi định dạng (wav/mp3/m4a/flac...), mono 48kHz, cắt khoảng lặng, chuẩn hoá âm lượng."""
    import librosa
    w, _ = librosa.load(path, sr=SR, mono=True, offset=start, duration=max_sec + 5)
    w, _ = librosa.effects.trim(w, top_db=35)              # bỏ khoảng lặng đầu/cuối
    w = w[: int(max_sec * SR)]
    rms = np.sqrt(np.mean(w ** 2)) + 1e-9
    w = w * (10 ** (-20 / 20) / rms)                        # RMS ~ -20 dBFS
    peak = np.abs(w).max()
    if peak > 0.95:
        w *= 0.95 / peak
    return w.astype(np.float32)


def encode_voice(wav):
    import torch, onnxruntime as ort
    from transformers import AutoModel
    moss = AutoModel.from_pretrained(MOSS_DIR, trust_remote_code=True).eval()
    x = torch.from_numpy(wav)[None].repeat(2, 1)[None]     # (1, 2, T): MOSS cần stereo
    with torch.no_grad():
        enc = moss.encode(x, return_dict=True)
    codes = enc.audio_codes[:, 0, : int(enc.audio_codes_lengths[0])].T.numpy().astype(np.int64)  # (T, 16)
    T = min(len(codes), MAX_FRAMES)
    ref = np.zeros((1, MAX_FRAMES, 16), dtype=np.int64)
    ref[0, :T] = codes[:T]
    sess = ort.InferenceSession(os.path.join(ZT_DIR, "onnx", "voice_encoder.onnx"),
                                providers=["CPUExecutionProvider"])
    emb = sess.run(None, {"ref_codes": ref, "ref_lengths": np.array([T], dtype=np.int64)})[0]
    return emb.astype(np.float32), T


def main():
    ap = argparse.ArgumentParser(description="Clone giọng cho ZeroTTS")
    ap.add_argument("audio", help="file ghi âm giọng mẫu")
    ap.add_argument("--name", required=True, help="tên giọng (không dấu, không cách), vd: anhtuan")
    ap.add_argument("--display", help="tên hiển thị, vd: 'Anh Tuấn'")
    ap.add_argument("--gender", default="", help="nam / nữ")
    ap.add_argument("--desc", default="", help="mô tả, vd: 'nam, trẻ, ấm áp'")
    ap.add_argument("--start", type=float, default=0.0, help="bắt đầu lấy từ giây thứ mấy")
    ap.add_argument("--max-sec", type=float, default=30.0, help="lấy tối đa bao nhiêu giây (<=30)")
    ap.add_argument("--text", default=DEFAULT_TEXT, help="câu đọc thử để tạo preview.wav")
    ap.add_argument("--no-preview", action="store_true", help="không tạo preview.wav")
    ap.add_argument("--force", action="store_true", help="ghi đè nếu tên giọng đã tồn tại")
    a = ap.parse_args()

    if not a.name.replace("_", "").replace("-", "").isalnum() or not a.name.isascii():
        sys.exit("Tên giọng chỉ dùng chữ không dấu, số, '-' hoặc '_'.")
    out_dir = os.path.join(ZT_DIR, "voices", a.name)
    if os.path.exists(os.path.join(out_dir, "voice.npz")) and not a.force:
        sys.exit(f"Giọng '{a.name}' đã có ({out_dir}). Thêm --force để ghi đè.")

    t0 = time.time()
    wav = load_audio(a.audio, a.start, min(a.max_sec, 30.0))
    dur = len(wav) / SR
    print(f"Audio mẫu sau khi cắt khoảng lặng: {dur:.1f}s")
    if dur < 3:
        sys.exit("Audio quá ngắn (<3s). Cần ít nhất 5-10 giây giọng nói rõ ràng.")
    if dur < 8:
        print("⚠️  Audio hơi ngắn: nên dùng 10-30 giây để giọng clone giống hơn.")

    emb, frames = encode_voice(wav)
    print(f"Đã mã hoá {frames} khung -> voice_emb {emb.shape} ({time.time() - t0:.1f}s)")

    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, "voice.npz"), n_voice_queries=np.int64(emb.shape[1]), voice_emb=emb)
    emb.astype("<f4").tofile(os.path.join(out_dir, "voice.bin"))
    tags = [t.strip() for t in a.desc.split(",") if t.strip()]
    meta = {"name": a.name, "display_name": a.display or a.name, "language": "vi",
            "gender": a.gender, "description": a.desc, "tags": tags,
            "n_voice_queries": int(emb.shape[1]),
            "source": {"file": os.path.basename(a.audio), "seconds": round(dur, 1),
                       "method": "MOSS-Audio-Tokenizer-Nano + voice_encoder.onnx (local clone)"}}
    # ensure_ascii=True: zerotts đọc meta.json bằng encoding mặc định (cp1252 trên Windows),
    # nên dấu tiếng Việt phải được escape (\uXXXX) để không lỗi UnicodeDecodeError.
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="ascii") as f:
        json.dump(meta, f, ensure_ascii=True, indent=2)

    if not a.no_preview:
        from zerotts import ZeroTTS
        tts = ZeroTTS(ZT_DIR, intra_op_num_threads=8)
        audio = tts.synthesize(a.text, voice=a.name)
        tts.save_audio(audio, os.path.join(out_dir, "preview.wav"))
        print(f"Preview: {os.path.join(out_dir, 'preview.wav')}")

    print(f"✅ Xong giọng '{a.name}' -> {out_dir}  (tổng {time.time() - t0:.1f}s)")
    print(f"   Dùng: tts.synthesize('...', voice='{a.name}')")


if __name__ == "__main__":
    main()
