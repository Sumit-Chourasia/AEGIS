import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from common import load_config, working_dir, raw_dir
from review_sheets import pairs, canonical_rows
from compute_transform_hashes import TRANSFORMS
cfg = load_config(); wd = working_dir(cfg); root = raw_dir(cfg)
th = np.load(wd / "transform_hashes.npz"); ids = th["image_id"]; rows = canonical_rows()
m = np.load(str(working_dir(load_config()) / "explore_tmatch.npz"))
def arr(i, t=None):
    im = Image.open(root / rows[ids[i]]["relative_path"]).convert("L")
    return np.asarray(im if t is None else im.transpose(t), dtype=np.float32)
rng = np.random.default_rng(2)
for t in (0, 1, 2, 4):
    best, idx = m[f"best{t}"], m[f"idx{t}"]
    print(TRANSFORMS[t][0])
    for d in (0, 2, 4, 6, 8, 10, 12):
        c = np.where(best == d)[0]
        sel = rng.choice(c, min(150, len(c)), replace=False)
        mae = np.array([np.abs(arr(i) - arr(idx[i], TRANSFORMS[t][1])).mean() for i in sel])
        print(f"  d={d:2d} n={len(c):5d} pixelMAE p10/50/90 = {np.percentile(mae,10):5.1f} {np.percentile(mae,50):5.1f} {np.percentile(mae,90):5.1f}  frac<5: {(mae<5).mean():.2f}")
c = np.where((m["best0"] >= 4) & (m["best0"] <= 10))[0]
sel = rng.choice(c, 6, replace=False)
pairs([(ids[i], ids[m["idx0"][i]], f"identity d={m['best0'][i]}") for i in sel], "explore_identity_d4-10", gap=6)
