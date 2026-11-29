"""Hàm dùng chung: đọc manifest + mã MOSS -> mục dữ liệu (slots/tone/bnd/z chuẩn hoá)."""
import json, os
import numpy as np, torch
from transformers import AutoModel

_Q = None


def quantizer(dev="cuda"):
    global _Q
    if _Q is None:
        _Q = AutoModel.from_pretrained(r"D:\models\moss-audio-tokenizer-nano",
                                       trust_remote_code=True).eval().to(dev).quantizer
    return _Q


@torch.no_grad()
def codes_to_lat(c, dev="cuda"):                    # (16,T) int -> (T,512)
    Q = quantizer(dev)
    c = torch.from_numpy(c.astype(np.int64)).to(dev)
    s = torch.zeros(Q.rvq_dim, c.shape[1], device=dev)
    for i, qi in enumerate(Q.quantizers[: c.shape[0]]):
        s += qi.decode_code(c[i][None]).float()[0]
    return s.T.contiguous()


def syllables(r):
    order, S = [], {}
    for ph, tn, ps, bd, si in zip(r["ph_ids"], r["tones"], r["pos"], r["bnd"], r["syl_idx"]):
        if si not in S:
            S[si] = {"slots": [0] * 5, "tone": tn, "bnd": min(bd, 4)}
            order.append(si)
        S[si]["slots"][min(ps, 4)] = ph
    return (np.array([S[i]["slots"] for i in order]), np.array([S[i]["tone"] for i in order]),
            np.array([S[i]["bnd"] for i in order]))


def load_items(data, mean=None, std=None, limit=None, dev="cuda"):
    prep = os.path.join(data, "prep")
    items = []
    for k, line in enumerate(open(os.path.join(prep, "manifest.jsonl"), encoding="utf-8")):
        if limit and k >= limit:
            break
        r = json.loads(line)
        sl, tn, bd = syllables(r)
        if len(sl) > r["T"]:
            continue
        z = codes_to_lat(np.load(os.path.join(prep, "codes", r["id"] + ".npy")), dev)
        items.append({"id": r["id"], "slots": sl, "tone": tn, "bnd": bd, "z": z})
    if mean is not None:
        for it in items:
            it["z"] = (it["z"] - mean) / std
    return items
