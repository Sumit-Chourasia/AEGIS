"""Step 8: aggregate Phase 1 outputs into ml/reports/phase1/dataset_stats.json (read-only)."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MANIFEST_DIR, REPORT_DIR, REPO_ML, load_config, working_dir  # noqa: E402


def main() -> None:
    cfg = load_config()
    with (MANIFEST_DIR / "file_index.csv").open() as fh:
        files = list(csv.DictReader(fh))
    with (MANIFEST_DIR / "split_manifest.csv").open() as fh:
        manifest = list(csv.DictReader(fh))
    f = np.load(working_dir(cfg) / "features.npz")
    labels = {r["image_id"]: r["label"] for r in manifest}
    lab = np.array([labels[i] for i in f["image_id"]])
    colour = {}
    for label in ("crack", "no_crack"):
        m = lab == label
        colour[label] = {"rgb_mean": [round(float(v), 1) for v in f["rgb_mean"][m].mean(0)],
                         "rgb_std_mean": [round(float(v), 1) for v in f["rgb_std"][m].mean(0)],
                         "brightness_p5_p50_p95": [round(float(np.percentile(f["rgb_mean"][m].mean(1), q)), 1) for q in (5, 50, 95)]}
    load = lambda name: json.loads((REPORT_DIR / name).read_text())  # noqa: E731
    phase0 = json.loads((REPO_ML / "reports" / "phase0_dataset_audit.json").read_text())
    stats = {
        "dataset": cfg["dataset_name"],
        "source_files": {"total": len(files), "by_class": dict(Counter(r["source_class"] for r in files)),
                         "format": "JPEG baseline RGB, 227x227 (all files)",
                         "corrupt_or_truncated": sum(v["count"] for v in phase0["issues"].values())},
        "exact_duplicates": {"files_excluded": sum(r["is_canonical"] == "0" for r in files),
                             "by_class": dict(Counter(r["label"] for r in files if r["is_canonical"] == "0")),
                             "cross_class": phase0["exact_duplicates"]["cross_class_groups"]},
        "working_set": {"images": len(manifest), "by_label": dict(Counter(r["label"] for r in manifest))},
        "colour_statistics": colour,
        "relations": load("relations_summary.json"),
        "split": load("split_stats.json"),
        "leakage_audit": load("leakage_audit.json"),
        "label_review": load("label_review_summary.json"),
    }
    (REPORT_DIR / "dataset_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: stats[k] for k in ("source_files", "exact_duplicates", "working_set", "colour_statistics")}, indent=2))


if __name__ == "__main__":
    main()
