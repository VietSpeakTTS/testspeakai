"""Đọc văn bản dài bằng bản LiquidCodec (VietSpeak + mã Liquid 24 kHz), KHỚP ĐÚNG tổng thời lượng mục tiêu.

Bước 1 (.venv-tts, sinh mã):
  python doc_dai_liq.py sinh <ckpt> <prosody|none> <văn bản.txt> <giây mục tiêu> <thư mục ra>
    - đọc từng câu ở tốc độ 1.0 -> đo -> tính tốc độ s = (tổng tiếng nói) / (mục tiêu − tổng khoảng nghỉ chuẩn) -> đọc lại ở s
    - khoảng nghỉ: sau dấu chấm/!/? 0,45 s, xuống dòng (hết đoạn) 0,7 s — co giãn cùng tỉ lệ để tổng khớp TỪNG MẪU
Bước 2 (.venv-codec, giải mã + ghép):
  python doc_dai_liq.py giai <thư mục ra> <file wav ra>
"""
import json, os, re, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
SR, KHUNG = 24000, 1920                      # LiquidCodec: 24 kHz, 1 khung = 80 ms


def tach_cau(vb):
    out = []
    for dong in [d.strip() for d in vb.replace("\r", "").split("\n") if d.strip()]:
        cs = [c.strip() for c in re.split(r"(?<=[.!?…])\s+", dong) if c.strip()]
        out += [(c, i == len(cs) - 1) for i, c in enumerate(cs)]          # (câu, hết đoạn?)
    return out


if sys.argv[1] == "sinh":
    ck, pros, f_vb, muc_tieu, O = sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5]), sys.argv[6]
    os.makedirs(O, exist_ok=True)
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from synth_v1 import ReaderV1
    r = ReaderV1(ck); kw = dict(pros=False)
    if pros != "none": r.load_prosody(pros); kw = dict(pros=True, pros_dur=False)
    cau = tach_cau(open(f_vb, encoding="utf-8").read())

    def doc(toc_do):
        C = []
        for i, (c, _) in enumerate(cau):
            torch.manual_seed(i); C.append(r.say(c, cfg=2.0, steps=12, d_temp=1.0, speed=toc_do, **kw))
        return C
    nghi0 = np.array([0.7 if het else 0.45 for _, het in cau]); nghi0[-1] = 0.0
    C = doc(1.0); noi = sum(len(c) for c in C) * KHUNG / SR
    tu_nhien = muc_tieu <= 0                                             # 0 = đọc tốc độ tự nhiên (không khớp thời lượng)
    if tu_nhien: muc_tieu = noi + nghi0.sum()
    s = noi / max(muc_tieu - nghi0.sum(), 1e-3)
    print(f"tốc độ 1.0: tiếng nói {noi:.1f}s + nghỉ {nghi0.sum():.1f}s = {noi+nghi0.sum():.1f}s -> cần tốc độ {s:.3f}", flush=True)
    for lan in range(0 if tu_nhien else 2):                              # chỉnh tốc độ (độ dài gần tuyến tính theo 1/tốc độ)
        C = doc(s); noi = sum(len(c) for c in C) * KHUNG / SR
        s *= noi / max(muc_tieu - nghi0.sum(), 1e-3)
        print(f"lần {lan+1}: tiếng nói {noi:.1f}s (tốc độ tiếp theo {s:.3f})", flush=True)
        if abs(noi + nghi0.sum() - muc_tieu) < 1.0: break
    con = muc_tieu - noi                                                  # phần còn lại chia cho khoảng nghỉ (giữ tỉ lệ)
    nghi = nghi0 * (con / nghi0.sum()) if nghi0.sum() > 0 else nghi0
    np.savez(f"{O}/codes.npz", *[c.astype(np.int16) for c in C])
    json.dump({"nghi": nghi.tolist(), "muc_tieu": muc_tieu, "toc_do": s, "cau": [c for c, _ in cau]}, open(f"{O}/ke_hoach.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"XONG sinh mã {len(C)} câu; nghỉ trung bình {nghi[:-1].mean():.2f}s", flush=True)
else:
    O, ra = sys.argv[2], sys.argv[3]
    import torch, soundfile as sf
    from transformers import AutoModel
    sys.path.insert(0, "D:/phanmem/claude/LearningAI/tools"); import audio_core as ac
    m = AutoModel.from_pretrained("D:/models/liquid-codec", trust_remote_code=True, dtype=torch.float32).eval()
    z = np.load(f"{O}/codes.npz"); kh = json.load(open(f"{O}/ke_hoach.json", encoding="utf-8"))
    parts = []
    for i, k in enumerate(z.files):
        with torch.no_grad():
            y = m.decode(torch.from_numpy(z[k].astype(np.int64)).T[None]).audio_values[0].reshape(-1).numpy()
        parts += [y, np.zeros(int(round(kh["nghi"][i] * SR)), np.float32)]
    y = np.concatenate(parts); n = int(round(kh["muc_tieu"] * SR))
    y = np.pad(y, (0, max(0, n - len(y))))[:n]                            # khớp ĐÚNG số mẫu (sai lệch làm tròn < vài ms)
    y = ac.chuan_hoa_phat(y.astype(np.float32), SR, -16.0, -1.5, -2.0)
    sf.write(ra, y, SR); print(f"{ra}: {len(y)/SR:.2f}s (mục tiêu {kh['muc_tieu']:.2f}s, tốc độ {kh['toc_do']:.3f})")
