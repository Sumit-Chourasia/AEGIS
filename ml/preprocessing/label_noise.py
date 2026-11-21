"""Step 7: label-error estimation (automated flags + blind visual review). No model is trained.

  prepare    - computes the automated flag for every working image:
                 knn_disagreement = fraction of its 10 nearest embedding neighbours
                 (frozen ImageNet ResNet-50 features; neighbours from *other* verified
                 groups only) whose label differs from its own.
               - draws a random sample per class (unbiased error-rate estimate) and the
                 top-flagged images per class (flag precision), shuffles them together and
                 renders numbered sheets WITHOUT labels for blind review.
               - writes the answer key to the working dir (outside the repo).
  summarize  - joins the reviewer's judgements (ml/datasets/review/label_review_judgements.csv:
                 review_id, observed in {crack, no_crack, unclear}, note) with the key and
                 reports agreement rates with Wilson 95% intervals; writes
                 ml/datasets/manifests/uncertain_labels.csv. Labels are never changed.
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MANIFEST_DIR, REPORT_DIR, REPO_ML, load_config, working_dir  # noqa: E402
from review_sheets import grid  # noqa: E402

REVIEW_DIR = REPO_ML / "datasets" / "review"
N_NEIGHBOURS = 10
SHEET_SIZE = 20


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def load_common(cfg):
    wd = working_dir(cfg)
    f = np.load(wd / "features.npz")
    ids = f["image_id"].tolist()
    with (MANIFEST_DIR / "split_manifest.csv").open() as fh:
        m = {r["image_id"]: r for r in csv.DictReader(fh)}
    return wd, ids, m


def prepare(cfg) -> None:
    rv = cfg["label_review"]
    wd, ids, m = load_common(cfg)
    nb = np.load(wd / "neighbours.npz")
    labels = np.array([m[i]["label"] for i in ids])
    group = np.array([m[i]["verified_group"] for i in ids])
    scores = np.zeros(len(ids)); counts = np.zeros(len(ids), dtype=int)
    for k in range(len(ids)):
        nbrs = [j for j in nb["cos_idx"][k] if group[j] != group[k]][:N_NEIGHBOURS]
        counts[k] = len(nbrs)
        scores[k] = np.mean(labels[nbrs] != labels[k]) if nbrs else np.nan
    with (MANIFEST_DIR / "label_flags.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "file_id", "label", "knn_disagreement", "neighbours_used", "auto_flag"])
        for k, i in enumerate(ids):
            w.writerow([i, m[i]["file_id"], labels[k], round(float(scores[k]), 2), counts[k],
                        int(scores[k] >= rv["flag_threshold"])])

    rng = np.random.default_rng(cfg["seed"])
    picked, key = set(), []
    for label in ("crack", "no_crack"):
        idx = np.where(labels == label)[0]
        for k in rng.choice(idx, rv["random_per_class"], replace=False):
            picked.add(k); key.append((k, "random"))
        flagged = [k for k in idx[np.argsort(-scores[idx], kind="stable")] if k not in picked][:rv["flagged_per_class"]]
        for k in flagged:
            picked.add(k); key.append((k, "top_flagged"))
    order = rng.permutation(len(key))
    rows = []
    for n, o in enumerate(order, start=1):
        k, sample = key[o]
        rows.append({"review_id": f"R{n:03d}", "image_id": ids[k], "file_id": m[ids[k]]["file_id"],
                     "given_label": labels[k], "sample": sample, "knn_disagreement": round(float(scores[k]), 2)})
    with (wd / "label_review_key.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    sheets = []
    for s in range(0, len(rows), SHEET_SIZE):
        chunk = rows[s:s + SHEET_SIZE]
        sheets.append(grid([(r["image_id"], r["review_id"]) for r in chunk], 5, f"label_review_{s // SHEET_SIZE + 1:02d}",
                           lambda _i, _row, extra: extra))
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    flagged_n = int((scores >= rv["flag_threshold"]).sum())
    print(json.dumps({"images": len(ids), "auto_flagged": flagged_n, "review_items": len(rows),
                      "sheets": [str(p) for p in sheets]}, indent=2))


def summarize(cfg) -> None:
    rv = cfg["label_review"]
    wd, ids, m = load_common(cfg)
    with (wd / "label_review_key.csv").open() as fh:
        key = {r["review_id"]: r for r in csv.DictReader(fh)}
    with (REVIEW_DIR / "label_review_judgements.csv").open() as fh:
        judged = {r["review_id"]: r for r in csv.DictReader(fh)}
    if set(judged) != set(key):
        sys.exit(f"Judgements missing for {sorted(set(key) - set(judged))[:5]} / extra {sorted(set(judged) - set(key))[:5]}")
    merged = []
    for rid, k in sorted(key.items()):
        j = judged[rid]
        if j["observed"] not in ("crack", "no_crack", "unclear"):
            sys.exit(f"Invalid judgement {j['observed']!r} for {rid}")
        outcome = "unclear" if j["observed"] == "unclear" else "agree" if j["observed"] == k["given_label"] else "disagree"
        merged.append(k | {"observed": j["observed"], "outcome": outcome, "note": j.get("note", ""),
                           "reviewer": rv["reviewer"]})
    with (REVIEW_DIR / "label_review_results.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(merged[0]))
        w.writeheader(); w.writerows(merged)

    summary = {"reviewer": rv["reviewer"], "method": "blind: labels hidden, random + top-flagged items shuffled together"}
    for sample in ("random", "top_flagged"):
        for label in ("crack", "no_crack"):
            items = [r for r in merged if r["sample"] == sample and r["given_label"] == label]
            n = len(items)
            dis = sum(r["outcome"] == "disagree" for r in items)
            unc = sum(r["outcome"] == "unclear" for r in items)
            summary[f"{sample}/{label}"] = {
                "n": n, "disagree": dis, "unclear": unc,
                "disagree_rate": round(dis / n, 4), "disagree_rate_wilson95": wilson(dis, n),
                "disagree_or_unclear_rate": round((dis + unc) / n, 4), "disagree_or_unclear_wilson95": wilson(dis + unc, n),
            }

    # Uncertain-label register: reviewed disagreements/unclear + unreviewed auto-flags. Labels unchanged.
    with (MANIFEST_DIR / "label_flags.csv").open() as fh:
        flags = {r["image_id"]: r for r in csv.DictReader(fh)}
    reviewed = {r["image_id"]: r for r in merged}
    out = []
    for r in merged:
        if r["outcome"] != "agree":
            out.append({"image_id": r["image_id"], "file_id": r["file_id"], "given_label": r["given_label"],
                        "status": f"reviewed_{r['outcome']}", "observed": r["observed"],
                        "knn_disagreement": r["knn_disagreement"], "note": r["note"], "split": m[r["image_id"]]["split"]})
    for i, fl in flags.items():
        if fl["auto_flag"] == "1" and i not in reviewed:
            out.append({"image_id": i, "file_id": fl["file_id"], "given_label": fl["label"], "status": "auto_flagged_unreviewed",
                        "observed": "", "knn_disagreement": fl["knn_disagreement"], "note": "", "split": m[i]["split"]})
    out.sort(key=lambda r: (r["status"], r["image_id"]))
    with (MANIFEST_DIR / "uncertain_labels.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]) if out else ["image_id"])
        w.writeheader(); w.writerows(out)
    summary["uncertain_label_register"] = {s: sum(r["status"] == s for r in out) for s in sorted({r["status"] for r in out})}
    (REPORT_DIR / "label_review_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    {"prepare": prepare, "summarize": summarize}[sys.argv[1]](load_config())
