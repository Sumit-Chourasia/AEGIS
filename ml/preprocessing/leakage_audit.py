"""Step 6: post-split leakage audit (read-only).

For every val/test image, finds its most similar train image (embedding cosine) and
compares the distribution with the most similar image in its own split from a
*different* verified group, and with a naive random image-level split as a baseline. A residual leak would show up as val/test images that are
much closer to train than unrelated images normally are. The closest cross-split pairs
are rendered for visual inspection.

Writes ml/reports/phase1/leakage_audit.json and review_sheets/leakage_top_cross_split.png.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MANIFEST_DIR, REPORT_DIR, load_config, working_dir  # noqa: E402
from review_sheets import pairs  # noqa: E402

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def nearest(q: torch.Tensor, ref: torch.Tensor, q_groups, ref_groups, exclude_same_group: bool):
    best, idx = [], []
    for s in range(0, len(q), 2048):
        sim = q[s:s + 2048] @ ref.T
        if exclude_same_group:
            sim[q_groups[s:s + 2048, None] == ref_groups[None]] = -2
        v, i = sim.max(1)
        best.append(v.cpu().numpy()); idx.append(i.cpu().numpy())
    return np.concatenate(best), np.concatenate(idx)


def pct(x):
    return {f"p{q}": round(float(np.percentile(x, q)), 4) for q in (50, 90, 99, 99.9)} | {"max": round(float(x.max()), 4)}


def main() -> None:
    cfg = load_config()
    wd = working_dir(cfg)
    f = np.load(wd / "features.npz")
    ids = f["image_id"].tolist()
    with (MANIFEST_DIR / "split_manifest.csv").open() as fh:
        m = {r["image_id"]: r for r in csv.DictReader(fh)}
    split = np.array([m[i]["split"] for i in ids])
    group = torch.tensor([int(m[i]["verified_group"][3:]) for i in ids], device=DEV)
    emb = torch.from_numpy(f["embedding"]).to(DEV)
    tr = np.where(split == "train")[0]
    report, worst = {}, []
    for s in ("val", "test"):
        q = np.where(split == s)[0]
        cross, cidx = nearest(emb[q], emb[tr], group[q], group[tr], exclude_same_group=False)
        within, _ = nearest(emb[q], emb[q], group[q], group[q], exclude_same_group=True)
        report[s] = {
            "nearest_train_cosine": pct(cross),
            "nearest_same_split_other_group_cosine": pct(within),
            "n_nearest_train_ge_0.95": int((cross >= 0.95).sum()),
            "n_nearest_same_split_ge_0.95": int((within >= 0.95).sum()),
            "fraction_closer_to_train_than_to_own_split": round(float((cross > within).mean()), 4),
        }
        order = np.argsort(-cross)[:6]
        worst += [(ids[q[k]], ids[tr[cidx[k]]], f"{s}->train cos={cross[k]:.3f}") for k in order]
    # Baseline: the same statistics for a naive random image-level split of identical sizes.
    rng = np.random.default_rng(cfg["seed"])
    perm = rng.permutation(len(ids))
    n_tr, n_te = len(tr), int((split == "test").sum())
    r_tr, r_te = perm[:n_tr], perm[n_tr:n_tr + n_te]
    cross, _ = nearest(emb[r_te], emb[r_tr], group[r_te], group[r_tr], exclude_same_group=False)
    within, _ = nearest(emb[r_te], emb[r_te], group[r_te], group[r_te], exclude_same_group=True)
    report["baseline_random_image_split_test"] = {
        "nearest_train_cosine": pct(cross),
        "n_nearest_train_ge_0.95": int((cross >= 0.95).sum()),
        "n_nearest_train_ge_0.99": int((cross >= 0.99).sum()),
        "fraction_closer_to_train_than_to_own_split": round(float((cross > within).mean()), 4),
        "verified_groups_crossing_splits": int(len(set(group[r_tr].tolist()) & set(group[r_te].tolist()))),
    }
    sheet = pairs(worst, "leakage_top_cross_split", gap=6)
    report["review_sheet"] = str(sheet.relative_to(REPORT_DIR))
    (REPORT_DIR / "leakage_audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
