"""Chấm bản thử LiquidCodec: sinh MÃ (venv-tts) cho 5 câu ĐÃ HỌC + 10 câu MỚI + 4 câu so sánh -> out_v1/liq_thu/codes.npz
  .venv-tts\Scripts\python research\moss_vietspeak\eval_liq.py [ckpt] [steps] [temp] [cfg] [thư mục prosody | none]
rồi giải mã: .venv-codec\Scripts\python research\moss_vietspeak\eval_liq.py giai_ma
"""
import os, sys, glob, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out_v1", "liq_thu"); os.makedirs(OUT, exist_ok=True)
sys.stdout.reconfigure(encoding="utf-8")
BA = ["Anh gọi vào số không hai ba hai , bốn năm không , sáu bảy không nhé.", "Bước tới Đèo Ngang, bóng xế tà, cỏ cây chen đá, lá chen hoa.",
      "Bầu ơi thương lấy bí cùng, tuy rằng khác giống nhưng chung một giàn.", "Em đã thanh toán hóa đơn giúp bạn từ sáng sớm."]
if sys.argv[1:2] == ["giai_ma"]:
    import torch, soundfile as sf
    from transformers import AutoModel
    m = AutoModel.from_pretrained("D:/models/liquid-codec", trust_remote_code=True, dtype=torch.float32).eval()
    z = np.load(os.path.join(OUT, "codes.npz"))
    for k in z.files:
        with torch.no_grad():
            y = m.decode(torch.from_numpy(z[k].astype(np.int64)).T[None]).audio_values[0].reshape(-1).numpy()
        sys.path.insert(0, "D:/phanmem/claude/LearningAI/tools"); import audio_core as ac
        y = ac.chuan_hoa_phat(y.astype(np.float32), 24000, -16.0, -1.5, -2.0)   # như synth.py VietSpeak (−16 LUFS); dữ liệu train ở −23 dB nên ra nhỏ
        sf.write(os.path.join(OUT, k + ".wav"), y, 24000)
    print("giải mã", len(z.files), "file ->", OUT)
else:
    import torch
    sys.path.insert(0, HERE)
    from synth_v1 import ReaderV1
    from eval_asr import NOVEL
    ck = sys.argv[1] if len(sys.argv) > 1 else "data/nho_ngot_ngao/ckpt_liq/step20000.pt"
    st, tp, cf = (int(sys.argv[2]) if len(sys.argv) > 2 else 12), (float(sys.argv[3]) if len(sys.argv) > 3 else 1.0), (float(sys.argv[4]) if len(sys.argv) > 4 else 2.0)
    DATA = os.path.dirname(os.path.dirname(ck)); PROS = sys.argv[5] if len(sys.argv) > 5 else "data/nho_ngot_ngao/prosody_st"
    r = ReaderV1(ck); kw = dict(pros=False)
    if PROS != "none": r.load_prosody(PROS); kw = dict(pros=True, pros_dur=False)       # ngữ điệu LAI (D-018) nếu có bộ flow của giọng
    hoc = [str(np.load(f)["text"]) for f in sorted(glob.glob(f"{DATA}/liq/*.npz"))[100:600:100]]
    ALL = open(sys.argv[6], encoding="utf-8").read().split("\n") if len(sys.argv) > 6 else hoc + NOVEL + BA   # tuỳ chọn: file câu (19 dòng)
    C = {}
    for i, t in enumerate(ALL):
        torch.manual_seed(0); C[("hoc" if i < 5 else "moi" if i < 15 else "ss") + f"_{i:02d}"] = r.say(t, cfg=cf, steps=st, d_temp=tp, **kw)
    np.savez(os.path.join(OUT, "codes.npz"), **C)
    open(os.path.join(OUT, "text.txt"), "w", encoding="utf-8").write("\n".join(ALL))
    print("sinh mã", len(C), "câu")
