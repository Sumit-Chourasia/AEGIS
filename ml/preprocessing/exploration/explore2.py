import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np, torch
from common import load_config, working_dir
from review_sheets import pairs, canonical_rows
cfg = load_config(); wd = working_dir(cfg)
th = np.load(wd / "transform_hashes.npz"); f = np.load(wd / "features.npz")
ids = th["image_id"]; names = th["transform_names"]; rows = canonical_rows()
dev = torch.device("mps")
def bits(h): return torch.from_numpy(np.unpackbits(h.view(np.uint8).reshape(-1, 8), axis=1).astype(np.float32)).to(dev)
A = bits(th["phash_t"][:, 0].copy()); emb = torch.from_numpy(f["embedding"]).to(dev)
res = {}
for t in range(8):
    B = bits(th["phash_t"][:, t].copy())
    best = []; bidx = []
    for s in range(0, len(A), 2048):
        a = A[s:s+2048]; d = a.sum(1, keepdim=True) + B.sum(1)[None] - 2 * a @ B.T
        d[torch.arange(d.shape[0]), torch.arange(s, s+d.shape[0])] = 999
        v, i = d.min(1); best.append(v.round().int().cpu().numpy()); bidx.append(i.cpu().numpy())
    best = np.concatenate(best); bidx = np.concatenate(bidx); res[t] = (best, bidx)
    print(names[t], {k: int((best <= k).sum()) for k in (0, 2, 4, 6, 8, 10, 12)})
np.savez(str(working_dir(load_config()) / "explore_tmatch.npz"), **{f"best{t}": res[t][0] for t in res}, **{f"idx{t}": res[t][1] for t in res})
rng = np.random.default_rng(1)
for t in (1, 2, 4):
    best, bidx = res[t]
    for lo, hi in ((0, 2), (4, 6), (8, 10), (12, 14)):
        c = np.where((best >= lo) & (best <= hi))[0]
        if len(c) == 0: continue
        sel = rng.choice(c, min(3, len(c)), replace=False)
        P = [(ids[i], ids[bidx[i]], f"{names[t]} d={best[i]}") for i in sel]
        pairs(P, f"explore_{names[t]}_d{lo}-{hi}", gap=6)
