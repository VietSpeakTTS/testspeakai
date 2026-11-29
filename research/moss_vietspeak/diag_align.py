"""Chẩn đoán căn chỉnh MAS: mỗi âm tiết được gán bao nhiêu khung 80 ms?"""
import json, os, sys
import numpy as np, torch
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import VietSpeakMOSS, mas, LAT          # noqa: E402
from train_utils import load_items                  # noqa: E402

ck = torch.load(sys.argv[1], map_location="cuda", weights_only=False)
data = sys.argv[2]
m = VietSpeakMOSS().cuda().eval(); m.load_state_dict(ck["model"])
items = load_items(data, ck["mean"].cuda(), ck["std"].cuda(), limit=400)
man = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(data, "prep", "manifest.jsonl"), encoding="utf-8")}
allD = []
for it in items[::40][:8]:
    sl = torch.from_numpy(it["slots"])[None].cuda(); tn = torch.from_numpy(it["tone"])[None].cuda()
    bd = torch.from_numpy(it["bnd"])[None].cuda(); z = it["z"][None]
    N, T = sl.shape[1], z.shape[1]
    with torch.no_grad():
        spad = torch.zeros(1, N, dtype=torch.bool, device="cuda")
        h = m.enc(sl, tn, bd, spad); mu = m.mu_proj(h)
        logp = -0.5 * ((mu[:, :, None] - z[:, None]) ** 2).mean(-1)
        path = mas(logp, torch.tensor([N]), torch.tensor([T]))
        pred = torch.clamp(torch.round(torch.expm1(m.dur(h, spad))), min=1).long()
    d = path.sum(-1)[0].long().tolist(); allD += d
    syl = ["<sil>"] + man[it["id"]]["spoken"].replace(",", " ").replace(".", " ").split() + ["<sil>"]
    print(f"\n{it['id']}: {man[it['id']]['text']}  ({N} âm tiết, {T} khung)")
    print("  MAS :", d)
    print("  đoán:", pred[0].tolist())
print("\nPhân bố số khung/âm tiết (MAS):", np.bincount(allD).tolist())
