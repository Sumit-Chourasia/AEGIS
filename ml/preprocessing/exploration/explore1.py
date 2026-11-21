import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np
from common import load_config, working_dir
from review_sheets import pairs, canonical_rows
cfg = load_config(); wd = working_dir(cfg)
f = np.load(wd / "features.npz"); nb = np.load(wd / "neighbours.npz")
ids = f["image_id"]; rows = canonical_rows()
lab = np.array([rows[i]["label"] for i in ids])
rng = np.random.default_rng(0)
# pHash-identical, distinct bytes
z = np.where(nb["ham"][:, 0] == 0)[0]
sel = rng.choice(z, 6, replace=False)
P = [(ids[i], ids[nb["ham_idx"][i, 0]], f"ham0 cos={nb['cos'][i,0]:.3f}") for i in sel]
for i in sel:
    a = np.asarray(f["edges"][i]).astype(int); j = nb["ham_idx"][i, 0]
    print(rows[ids[i]]["file_id"], rows[ids[j]]["file_id"], "edge mean abs diff", np.abs(a - f["edges"][j].astype(int)).mean().round(2))
print("sheet", pairs(P, "explore_phash0", gap=6))
# phash 0 cross-label
cross = [i for i in z if lab[i] != lab[nb["ham_idx"][i, 0]]]
print("phash0 cross-label count", len(cross))
# adjacency strong candidates
a = np.load(wd / "adjacency_right_to_left.npz")
ratio = a["best"] / np.maximum(a["within"], 1e-3); uniq = a["best"] / np.maximum(a["second"], 1e-3)
cand = np.where((ratio <= 1.0) & (uniq < 0.5))[0]
print("adjacency candidates", len(cand))
sel = rng.choice(cand, 6, replace=False)
print("sheet", pairs([(ids[i], ids[a["best_idx"][i]], f"r={ratio[i]:.2f} u={uniq[i]:.2f}") for i in sel], "explore_adjacency_rl", gap=0))
# a few just above threshold
mid = np.where((ratio > 1.0) & (ratio < 1.5))[0]
sel = rng.choice(mid, 3, replace=False)
print("sheet", pairs([(ids[i], ids[a["best_idx"][i]], f"r={ratio[i]:.2f} u={uniq[i]:.2f}") for i in sel], "explore_adjacency_rl_mid", gap=0))
