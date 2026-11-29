"""Chấm "nghe ra chữ" bằng Whisper: CER (tỉ lệ sai ký tự) trên 3 nhóm.
  real  : bản thu thật (để biết Whisper nghe tiếng Việt chuẩn tới đâu)
  seen  : câu CÓ trong dữ liệu train, do model sinh
  novel : câu MỚI hoàn toàn, do model sinh

Bước 1 (GPU, .venv-tts):     python eval_asr.py gen <ckpt> <data_dir> <out_dir>
Bước 2 (CPU, .venv-zerotts): python eval_asr.py asr <out_dir>
"""
import json, os, re, sys

NOVEL = [
    "Thư viện thành phố mở cửa từ tám giờ sáng đến chín giờ tối.",
    "Bác sĩ khuyên anh nên uống nhiều nước và nghỉ ngơi đầy đủ.",
    "Sơn Tinh không hề nao núng, dùng phép lạ bốc từng quả đồi.",
    "Chiếc xe buýt màu xanh dừng lại trước cổng trường.",
    "Mùa thu năm ấy, lá vàng rơi đầy trên con đường làng.",
    "Ngân hàng sẽ gửi tin nhắn xác nhận cho khách hàng.",
    "Bạn có thể giúp tôi tìm quyển sách lịch sử này không?",
    "Đội tuyển đã giành chiến thắng sau trận đấu kéo dài.",
    "Mẹ nấu một nồi cháo gà nóng hổi cho cả nhà.",
    "Cơn mưa lớn khiến nhiều tuyến phố bị ngập nước.",
]


def gen(ckpt, data, out):
    import soundfile as sf
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from synth import Reader
    os.makedirs(out, exist_ok=True)
    r = Reader(ckpt, "cuda")
    man = [json.loads(l) for l in open(os.path.join(data, "prep", "manifest.jsonl"), encoding="utf-8")]
    seen = [m for m in man if 2.0 < m["sec"] < 5.0][:: 150][:10]
    jobs = [("seen", i, m["text"], m["id"]) for i, m in enumerate(seen)] + \
           [("novel", i, t, None) for i, t in enumerate(NOVEL)]
    meta = []
    for grp, i, text, rid in jobs:
        y = r.say(text)
        f = f"{grp}_{i:02d}.wav"; sf.write(os.path.join(out, f), y, 48000)
        meta.append({"group": grp, "file": f, "text": text})
        if rid:
            meta.append({"group": "real", "file": os.path.abspath(os.path.join(data, "raw", rid + ".wav")), "text": text})
    json.dump(meta, open(os.path.join(out, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"đã sinh {len(jobs)} file -> {out} (checkpoint bước {r.step})")


def norm(s):
    s = s.lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def asr(out):
    from faster_whisper import WhisperModel
    import jiwer
    sys.stdout.reconfigure(encoding="utf-8")
    meta = json.load(open(os.path.join(out, "meta.json"), encoding="utf-8"))
    wm = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=8)
    res = {}
    for m in meta:
        path = m["file"] if os.path.isabs(m["file"]) else os.path.join(out, m["file"])
        import librosa
        wav, _ = librosa.load(path, sr=16000, mono=True)       # tự đọc: bản av cài sẵn không tương thích
        segs, _ = wm.transcribe(wav, language="vi", beam_size=5)
        hyp = " ".join(s.text for s in segs)
        cer = jiwer.cer(norm(m["text"]), norm(hyp) or "-")
        res.setdefault(m["group"], []).append(cer)
        print(f"[{m['group']:5s}] CER {cer*100:5.1f}%  | {m['text']}\n{'':21s}nghe: {hyp.strip()}")
    print("\n=== CER trung bình (thấp = nghe rõ) ===")
    for g in ("real", "seen", "novel"):
        if g in res:
            print(f"  {g:5s}: {sum(res[g])/len(res[g])*100:5.1f}%  ({len(res[g])} câu)")


if __name__ == "__main__":
    if sys.argv[1] == "gen":
        gen(*sys.argv[2:5])
    else:
        asr(sys.argv[2])
