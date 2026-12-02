"""Phương án C — tinh chỉnh bộ sinh cao độ flow (F0Flow) để KHÔNG làm phẳng thanh có hình (hỏi/ngã/nặng/sắc).

Khác prosody_flow.py (bản gốc, giữ nguyên):
  1. Trọng số mất mát theo thanh của khung (hỏi/ngã x3, nặng x2, sắc x1,5).
  2. Lấy mẫu câu ưu tiên câu có nhiều âm tiết hỏi/ngã (thanh ngã chỉ 5,8% âm tiết).
  3. (--hinh > 0) Mất mát HÌNH THANH: từ bước flow ước lượng ngay F0 sạch x1 = xt + (1-t)v, chia mỗi âm tiết 5 đoạn,
     so hình (trừ trung bình âm tiết) với F0 thật — phạt khi phẳng/lệch hình. Trọng số theo thanh x t.
Khởi tạo từ f0_flow.pt sẵn có (tinh chỉnh, không train lại từ đầu). dur_flow.pt chép nguyên.

  .venv-tts/Scripts/python research/thanh_dieu/train_flow_thanh.py data/ngochuyen --tu prosody_st --out prosody_st_thanh2 --hinh 0.5
"""
import argparse, glob, os, random, shutil, sys, time
import numpy as np, torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__)); MV = os.path.join(os.path.dirname(HERE), "moss_vietspeak"); sys.path[:0] = [MV]
from prosody_flow import FlowNet, g1_feats, expand, PH_CH            # noqa: E402

TW = {4: 3.0, 3: 3.0, 6: 2.0, 5: 1.5}                                  # id thanh (TONE_NAMES): hỏi 4, ngã 3, nặng 6, sắc 5


def am_tiet(pos):
    """chỉ số âm tiết cho từng âm vị từ pos (0 lặng/dấu, 1 đầu, 2 đệm, 3 chính, 4 cuối); -1 = không thuộc âm tiết."""
    out, s, prev = [], -1, 0
    for p in pos:
        p = int(p)
        if p == 0:
            out.append(-1); prev = 0; continue
        if prev == 0 or p <= prev:
            s += 1
        out.append(s); prev = p
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("--tu", default="prosody_st"); ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=4000); ap.add_argument("--bs", type=int, default=24); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--hinh", type=float, default=0.0, help="trọng số mất mát hình thanh (0 = tắt)")
    ap.add_argument("--uu-tien", type=float, default=0.2, help="lấy mẫu câu theo 1 + uu_tien x số âm tiết hỏi/ngã")
    a = ap.parse_args(); dev = "cuda"; torch.manual_seed(0); random.seed(0); sys.stdout.reconfigure(encoding="utf-8")
    from model_v1 import VietSpeakLPCNet, load_backbone_safe, VS
    from stress_vi import phone_stress
    from vietspeak.frontend.normalizer.normalizer import Normalizer
    from vietspeak.frontend.phonemizer import phoneme_set as ps
    vs = VietSpeakLPCNet(); load_backbone_safe(vs, VS / "training" / "ckpt_D.pt"); vs = vs.to(dev).eval(); vnorm = Normalizer()
    ck = torch.load(os.path.join(a.data, a.tu, "f0_flow.pt"), map_location=dev, weights_only=False)
    CH = ck.get("ph_ch", PH_CH); fm, fs = ck["mu"], ck["sd"]; assert CH > PH_CH, "khuôn gốc phải là bản --stress"
    items = []
    for f in sorted(glob.glob(os.path.join(a.data, "v1", "*.npz"))):
        z = np.load(f); uid = os.path.basename(f)[:-4]; y = np.load(os.path.join(a.data, "vs_feats", uid + ".npz"))
        dur = np.asarray(z["dur75"], np.int64)
        if len(y["logf0"]) != dur.sum() or (y["vuv"] > 0.5).sum() < 5:
            continue
        t = lambda k: torch.from_numpy(np.asarray(z[k], np.int64))[None].to(dev)
        st = phone_stress([ps.PHONEMES[p] for p in z["ph"]], list(z["bnd"]), [w.text for w in vnorm.normalize(str(z["text"]))])
        with torch.no_grad():
            feat = g1_feats(vs, t("ph"), t("tone"), t("pos"), t("bnd"), t("cls"), st)[0]
        lf = y["logf0"].astype(np.float64); on = y["vuv"] > 0.5; i = np.arange(len(lf)); lf = np.interp(i, i[on], lf[on])
        sy = np.asarray(am_tiet(z["pos"])); tn = np.asarray(z["tone"], np.int64)
        fr_sy = np.repeat(sy, dur); fr_tn = np.repeat(tn, dur)
        fr_w = np.array([TW.get(int(x), 1.0) for x in fr_tn], np.float32)
        q = np.zeros(len(fr_sy), np.int64)                              # đoạn 0..4 trong âm tiết
        for s in np.unique(fr_sy[fr_sy >= 0]):
            k = np.where(fr_sy == s)[0]; q[k] = np.minimum((np.arange(len(k)) * 5) // max(len(k), 1), 4)
        n_hn = len({int(s) for s, x in zip(sy, tn) if s >= 0 and int(x) in (3, 4)})
        items.append({"feat": feat.half(), "dur": torch.from_numpy(dur).to(dev), "lf": torch.from_numpy(lf).float().to(dev),
                      "sy": torch.from_numpy(fr_sy).to(dev), "q": torch.from_numpy(q).to(dev), "w": torch.from_numpy(fr_w).to(dev), "hn": n_hn})
    random.shuffle(items); val, train = items[:60], items[60:]
    pw = np.array([1 + a.uu_tien * it["hn"] for it in train]); pw /= pw.sum()
    print(f"{len(items)} câu | logF0 mu {fm:.3f} sd {fs:.3f} | TB hỏi/ngã mỗi câu {np.mean([it['hn'] for it in items]):.2f}", flush=True)

    def batch(b):
        fe = []
        for it in b:
            e, rel = expand(it["feat"][None].float(), it["dur"]); T = e.shape[1]
            pos = (torch.arange(T, device=dev).float() / T)[None, :, None]
            fe.append((torch.cat([e, rel, pos], -1)[0], (it["lf"] - fm) / fs, it))
        T = max(len(y) for _, y, _ in fe); B = len(b)
        C = torch.zeros(B, T, CH + 3, device=dev); Y = torch.zeros(B, T, 1, device=dev); P = torch.ones(B, T, dtype=torch.bool, device=dev)
        Wt = torch.zeros(B, T, device=dev); SG = torch.full((B, T), -1, dtype=torch.long, device=dev); Q = torch.zeros(B, T, dtype=torch.long, device=dev)
        off = 0
        for i, (c, y, it) in enumerate(fe):
            n = len(y); C[i, :n] = c; Y[i, :n, 0] = y; P[i, :n] = False; Wt[i, :n] = it["w"]
            s = it["sy"]; SG[i, :n] = torch.where(s >= 0, s + off, s); Q[i, :n] = it["q"]; off += int(s.max().item()) + 1
        return C, Y, P, Wt, SG, Q, off

    def loss_fn(net, C, Y, P, Wt, SG, Q, nseg, p_uncond=0.1):
        B = Y.shape[0]; c = net.cond(C)
        drop = (torch.rand(B, device=dev) < p_uncond)[:, None, None]; c = torch.where(drop, net.null.expand_as(c), c)
        t = torch.sigmoid(torch.randn(B, device=dev)); tt = t[:, None, None]
        x0 = torch.randn_like(Y); xt = (1 - tt) * x0 + tt * Y; v = net(xt, t, c, P)
        m = (~P).float() * Wt
        l_fm = (((v - (Y - x0)) ** 2)[..., 0] * m).sum() / m.sum()
        if a.hinh <= 0:
            return l_fm, l_fm.detach(), torch.zeros(())
        x1 = (xt + (1 - tt) * v)[..., 0]; ok = (SG >= 0) & ~P
        g = (SG * 5 + Q)[ok]; nb = nseg * 5
        cnt = torch.zeros(nb, device=dev).index_add_(0, g, torch.ones_like(g, dtype=torch.float))
        mx = torch.zeros(nb, device=dev).index_add_(0, g, x1[ok]) / cnt.clamp_min(1)
        my = torch.zeros(nb, device=dev).index_add_(0, g, Y[..., 0][ok]) / cnt.clamp_min(1)
        co = (cnt.view(nseg, 5) > 0).all(1)                               # âm tiết đủ 5 đoạn
        hx = mx.view(nseg, 5); hy = my.view(nseg, 5)
        hx = hx - hx.mean(1, keepdim=True); hy = hy - hy.mean(1, keepdim=True)
        ws = torch.zeros(nseg, device=dev).index_add_(0, SG[ok], (Wt * tt[..., 0].expand_as(Wt))[ok]) / torch.zeros(nseg, device=dev).index_add_(0, SG[ok], torch.ones_like(Wt[ok])).clamp_min(1)
        l_h = ((hx - hy).abs().mean(1) * ws * co).sum() / (ws * co).sum().clamp_min(1e-6)
        return l_fm + a.hinh * l_h, l_fm.detach(), l_h.detach()

    net = FlowNet(CH + 3).to(dev); net.load_state_dict(ck["net"]); opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 200) * max(0.1, 1 - s / a.steps))
    OUT = os.path.join(a.data, a.out); os.makedirs(OUT, exist_ok=True); shutil.copy(os.path.join(a.data, a.tu, "dur_flow.pt"), OUT)
    t0 = time.time(); acc = np.zeros(2); rng = np.random.default_rng(0)
    for step in range(1, a.steps + 1):
        b = [train[i] for i in rng.choice(len(train), a.bs, p=pw)]
        loss, lf_, lh = loss_fn(net, *batch(b))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step(); acc += [lf_.item(), float(lh)]
        if step % 500 == 0:
            net.eval(); vl = []
            with torch.no_grad():
                for sd_ in range(3):
                    torch.manual_seed(sd_); vl += [float(loss_fn(net, *batch(val[i:i + 20]), p_uncond=0)[2 if a.hinh > 0 else 1]) for i in range(0, 60, 20)]
            net.train(); torch.manual_seed(step)
            print(f"bước {step} fm {acc[0]/500:.3f} hình {acc[1]/500:.3f} | val {'hình' if a.hinh > 0 else 'fm'} {np.mean(vl):.3f} {time.time()-t0:.0f}s", flush=True); acc[:] = 0
    torch.save({"net": net.state_dict(), "mu": fm, "sd": fs, "step": a.steps, "ph_ch": CH, "tu": a.tu, "hinh": a.hinh}, os.path.join(OUT, "f0_flow.pt"))
    print("XONG ->", OUT)


if __name__ == "__main__":
    main()
