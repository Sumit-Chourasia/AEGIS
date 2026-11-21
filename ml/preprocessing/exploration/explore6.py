import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import csv, numpy as np
from common import load_config, working_dir
from review_sheets import pairs
wd = working_dir(load_config())
ov = [r for r in csv.DictReader(open(wd / "relations.csv")) if r["relation"] == "overlap_crop"]
for lo in (0.5, 0.6, 0.7, 0.8, 0.9):
    print(lo, sum(lo <= float(r["ncc"]) < lo + 0.1 for r in ov))
rng = np.random.default_rng(5)
for lo, hi in ((0.6, 0.7), (0.7, 0.8)):
    c = [r for r in ov if lo <= float(r["ncc"]) < hi]
    sel = rng.choice(len(c), min(6, len(c)), replace=False)
    print(pairs([(c[k]["a"], c[k]["b"], f"ncc={float(c[k]['ncc']):.2f} mae={c[k]['mae']} ov={c[k]['overlap_fraction']}") for k in sel], f"explore_ncc_{lo}-{hi}", gap=6))
