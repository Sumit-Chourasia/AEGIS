import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import csv, numpy as np
from common import load_config, working_dir
from review_sheets import pairs
wd = working_dir(load_config())
ov = [r for r in csv.DictReader(open(wd / "relations.csv")) if r["relation"] == "overlap_crop"]
rng = np.random.default_rng(4)
def show(c, name):
    sel = rng.choice(len(c), min(6, len(c)), replace=False)
    print(name, len(c), pairs([(c[k]["a"], c[k]["b"], f"ncc={float(c[k]['ncc']):.2f} mae={c[k]['mae']} ov={c[k]['overlap_fraction']}") for k in sel], name, gap=6))
show([r for r in ov if 0.80 <= float(r["ncc"]) < 0.90], "explore_ncc_0.80-0.90")
show([r for r in ov if 0.90 <= float(r["ncc"]) < 0.95], "explore_ncc_0.90-0.95")
show([r for r in ov if float(r["ncc"]) >= 0.95 and r["a"] and "neg" in r.get("detail","neg")], "explore_ncc_ge0.95_any")
