import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import csv, numpy as np
from common import load_config, working_dir
from review_sheets import pairs
wd = working_dir(load_config())
rel = list(csv.DictReader(open(wd / "relations.csv")))
ov = [r for r in rel if r["relation"] == "overlap_crop"]
rng = np.random.default_rng(3)
for lo, hi in ((1, 2), (2, 3), (3, 4), (4, 5), (5, 6)):
    c = [r for r in ov if lo <= float(r["mae"]) < hi]
    sel = rng.choice(len(c), min(6, len(c)), replace=False)
    print(lo, hi, len(c), pairs([(c[k]["a"], c[k]["b"], f"mae={c[k]['mae']} ov={c[k]['overlap_fraction']} s={c[k]['shift']}") for k in sel], f"explore_overlap_mae{lo}-{hi}", gap=6))
t = [r for r in rel if r["relation"] == "tile_adjacent_candidate"]
sel = rng.choice(len(t), 6, replace=False)
h = [(t[k]["a"], t[k]["b"], f"{t[k]['detail']} rms={t[k]['mae']}") for k in sel if t[k]["detail"] == "right_to_left"]
v = [(t[k]["a"], t[k]["b"], f"{t[k]['detail']} rms={t[k]['mae']}") for k in sel if t[k]["detail"] != "right_to_left"]
if h: print(pairs(h, "explore_tile_candidates_h", horizontal=True, gap=0))
if v: print(pairs(v, "explore_tile_candidates_v", horizontal=False, gap=0, per_row=4))
