"""NHẤN THẬT trên bản LiquidCodec (khung VietSpeak): kéo dài + nâng cao độ ĐÚNG các âm tiết được chọn, trước khi sinh mã.

  sinh (.venv-tts) : python liq_nhan.py sinh     -> research/dao_dien/liq_nhan/codes.npz + ke_hoach.json
  giải (.venv-codec): python ../moss_vietspeak/eval_liq.py giai_ma  (dùng OUT riêng: xem dưới)  -> wav
  đo  (.venv-tts)  : python liq_nhan.py do       -> độ dài / cao độ của cụm từ được nhấn, so với "thường"

Cách nhấn (hàm say_nhan):
  - G1 cho độ dài từng âm vị (khung 75/s) -> các âm vị thuộc âm tiết được nhấn nhân `dai` (vd 1,3)
  - bộ sinh ngữ điệu flow (LAI, D-018) sinh đường cao độ TRÊN nhịp đã kéo dài -> cộng `cao` nửa cung vào đúng các khung
    của âm tiết đó (vào/ra dốc 3 khung cho mượt)
  - đưa vào nhánh cao độ của đầu sinh mã Liquid (use_f0) -> mã -> LiquidCodec 24 kHz
"""
import json, os, re, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
P = "D:/phanmem/claude/doctiengviet"; OUT = f"{P}/research/dao_dien/liq_nhan"; os.makedirs(OUT, exist_ok=True)
CAU = [("Nàng xinh đẹp tuyệt trần, tính nết hiền hậu.", ["tuyệt", "trần"]),
       ("Vua Hùng băn khoăn lắm, chưa biết chọn ai.", ["băn", "khoăn"])]
CAUHINH = {"thuong": (1.0, 0.0), "dai": (1.3, 0.0), "cao": (1.0, 2.0), "ca_hai": (1.3, 2.0), "manh": (1.5, 3.0)}
N = 3


def am_tiet_cua_am_vi(ph_names, bnd):
    """-> chỉ số âm tiết cho từng âm vị (-1 nếu <sil>/đặc biệt). Âm tiết mới bắt đầu khi bnd >= 1."""
    out, k = [], -1
    for p, b in zip(ph_names, bnd):
        if p.startswith("<"): out.append(-1); continue
        if b >= 1 or k < 0: k += 1
        out.append(k)
    return np.array(out)


def say_nhan(r, text, nhan, dai=1.0, cao=0.0, cfg=2.0, steps=12):
    import torch
    from prosody_flow import g1_feats
    from stress_vi import phone_stress
    from model_v1 import fit_frames, f0_feat, RATIO
    from synth_v1 import MIN_FRAMES, fx, ps
    ph, tone, pos, bnd, cls = r.tokens(text)
    names = [ps.PHONEMES[p] for p in ph[0].tolist()]
    words = [w for w in r._words if not re.match(r"^[^\w]+$", w)]
    muc = set()
    for i in range(len(words) - len(nhan) + 1):                       # tìm cụm từ cần nhấn (liên tiếp)
        if [w.lower() for w in words[i:i + len(nhan)]] == [w.lower() for w in nhan]:
            muc = set(range(i, i + len(nhan))); break
    at = am_tiet_cua_am_vi(names, bnd[0].tolist()); m_ph = np.isin(at, list(muc))
    st = phone_stress(names, bnd[0].tolist(), r._words) if r.pros.use_stress else None
    with torch.no_grad():
        _, dur_log, _, _ = r.vs.g1(ph, tone, pos, bnd, cls)
        d = ((torch.exp(dur_log[0, 0]) - 1.0)).round().long().clamp_min(MIN_FRAMES)
        d[torch.from_numpy(m_ph).to(d.device)] = (d[torch.from_numpy(m_ph).to(d.device)].float() * dai).round().long()
        dur75, lf = r.pros(g1_feats(r.vs, ph, tone, pos, bnd, cls, st), durs_in=d, temp=0.8, cfg=1.5)
        dn = dur75.cpu().numpy(); fm = np.repeat(m_ph, dn).astype(float)  # mặt nạ theo khung 75/s
        if cao and fm.any():
            ker = np.ones(7) / 7; fm = np.clip(np.convolve(fm, ker, "same") * 1.0, 0, 1)   # dốc vào/ra ~3 khung
            lf = lf + fm[: len(lf)] * cao * np.log(2) / 12
        dur100 = torch.from_numpy(fx.dur75_to_dur100(dn)).to(r.dev)
        x, _, f0_75, vuv_75 = r.vs.backbone(ph, tone, pos, bnd, cls, dur75[None], dur100[None])
        T12 = -(-x.shape[-1] // RATIO)
        f0 = f0_feat(lf, vuv_75[0, 0].cpu().numpy(), x.shape[-1], T12, r.f0_mu, r.f0_sd, fill=False).to(r.dev)
        codes = r.head.generate(fit_frames(x.transpose(1, 2), T12), f0=f0, cfg=cfg, temp=1.0, iters=steps).cpu().numpy()
    st_f = np.concatenate([[0], np.cumsum(dn)]); idx = np.where(m_ph)[0]
    vung = (float(st_f[idx.min()]) / 75, float(st_f[idx.max() + 1]) / 75) if len(idx) else (0, 0)
    return codes, vung


if sys.argv[1] == "sinh":
    import torch
    sys.path.insert(0, f"{P}/research/moss_vietspeak"); os.chdir(P)
    from synth_v1 import ReaderV1
    r = ReaderV1("data/ngochuyen/ckpt_liq/step4000.pt"); r.load_prosody("data/ngochuyen/prosody_st")
    C = {}; info = {}; VUNG = {}
    for ci, (c, nhan) in enumerate(CAU):
        for k, (dai, cao) in CAUHINH.items():
            for s in range(N):
                torch.manual_seed(s); C[f"c{ci}_{k}_{s}"], VUNG[f"c{ci}_{k}_{s}"] = say_nhan(r, c, nhan, dai, cao)
    np.savez(f"{OUT}/codes.npz", **C); json.dump(VUNG, open(f"{OUT}/vung.json", "w")); print("sinh xong", len(C))
elif sys.argv[1] == "giai":
    import torch, soundfile as sf
    from transformers import AutoModel
    m = AutoModel.from_pretrained("D:/models/liquid-codec", trust_remote_code=True, dtype=torch.float32).eval()
    z = np.load(f"{OUT}/codes.npz")
    for k in z.files:
        with torch.no_grad():
            y = m.decode(torch.from_numpy(z[k].astype(np.int64)).T[None]).audio_values[0].reshape(-1).numpy()
        sf.write(f"{OUT}/{k}.wav", y, 24000)
    print("giải mã", len(z.files))
else:
    import librosa
    VUNG = json.load(open(f"{OUT}/vung.json"))
    for ci, (c, nhan) in enumerate(CAU):
        print(f"\nCâu: {c}  | nhấn: '{' '.join(nhan)}'")
        base = None
        for k in CAUHINH:
            v = []
            for s in range(N):
                key = f"c{ci}_{k}_{s}"; y, sr = librosa.load(f"{OUT}/{key}.wav", sr=16000); a, b = [int(t * sr) for t in VUNG[key]]
                f0, vv, _ = librosa.pyin(y, fmin=70, fmax=500, sr=sr, frame_length=1024, hop_length=160)
                fz = f0[a // 160: b // 160]; fo = np.concatenate([f0[: a // 160], f0[b // 160:]])
                v.append(((b - a) / sr * 1000, 1200 * np.log2(np.nanmedian(fz) / np.nanmedian(fo)),
                          20 * np.log10(np.sqrt(np.mean(y[a:b] ** 2)) / np.sqrt(np.mean(y ** 2)))))
            m = np.nanmean(np.array(v), 0)
            if base is None: base = m
            print(f"  {k:7s} (dài×{CAUHINH[k][0]}, +{CAUHINH[k][1]} nửa cung = +{CAUHINH[k][1]*100:.0f} cent lệnh): cụm dài {m[0]:.0f} ms ({m[0]-base[0]:+.0f}) | "
                  f"cao hơn phần còn lại {m[1]:+.0f} cent (đạt {m[1]-base[1]:+.0f}) | to {m[2]:+.1f} dB ({m[2]-base[2]:+.1f})")
