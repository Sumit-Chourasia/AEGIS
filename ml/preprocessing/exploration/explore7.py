import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import csv, numpy as np
from common import load_config, working_dir
from review_sheets import pairs
wd = working_dir(load_config())
ov = [r for r in csv.DictReader(open(wd / "relations.csv")) if r["relation"] == "overlap_crop"]
print("ncc>=0.8 total", len(ov))
for lo, hi in ((0, 6), (6, 10), (10, 20), (20, 300)):
    print(f"mae {lo}-{hi}", sum(lo <= float(r["mae"]) < hi for r in ov))
c = [r for r in ov if float(r["mae"]) >= 6]
rng = np.random.default_rng(6)
sel = rng.choice(len(c), min(9, len(c)), replace=False)
print(pairs([(c[k]["a"], c[k]["b"], f"ncc={float(c[k]['ncc']):.2f} mae={c[k]['mae']} ov={c[k]['overlap_fraction']}") for k in sel], "explore_ncc_ge0.8_mae_gt6", gap=6))
