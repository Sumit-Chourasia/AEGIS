"""Record the model selection made on VALIDATION evidence only, before any test evaluation.

Usage: .venv/bin/python -I ml/evaluation/select_model.py [--check]
Reads ml/evaluation/selection_config.yaml and the completed validation outputs
(ml/reports/phase2/val/), recomputes the evidence for BOTH models, applies the robust-F2
threshold policy, and writes ml/reports/phase2/selection.json deterministically (sorted keys,
no timestamps), so re-running on the same inputs reproduces the file byte for byte.
--check: recompute and compare with the existing file without writing (exit 1 on mismatch).
The test split is never read. Commit selection.json before running final_test.py.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import aegis_ml as A  # noqa: E402

REPORT = A.REPO_ML / "reports" / "phase2"
VAL = REPORT / "val"
CONFIG = A.REPO_ML / "evaluation" / "selection_config.yaml"
SELECTION = REPORT / "selection.json"
RUNS = ["mobilenet_v3_large_v1", "efficientnet_b0_v1"]
PRECISIONS = ["fp32", "fp16"]
SCHEMA_VERSION = 1


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha256_dir(path: Path) -> str:
    """Same definition as ml/export/export_coreml.py (files sorted by relative path)."""
    h = hashlib.sha256()
    for f in sorted(q for q in Path(path).rglob("*") if q.is_file()):
        h.update(f.relative_to(path).as_posix().encode()); h.update(f.read_bytes())
    return h.hexdigest()


def rel(p: Path) -> str:
    return Path(p).resolve().relative_to(A.REPO_ML.parent.resolve()).as_posix()


def confusion(y, p, t) -> dict:
    pr = p >= t
    tp, fp = int((pr & (y == 1)).sum()), int((pr & (y == 0)).sum())
    fn, tn = int((~pr & (y == 1)).sum()), int((~pr & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    nprec = tn / (tn + fn) if tn + fn else 0.0
    nrec = tn / (tn + fp) if tn + fp else 0.0
    def fbeta(b):
        return (1 + b * b) * prec * rec / (b * b * prec + rec) if prec + rec else 0.0
    return {"threshold": float(t), "n": int(len(y)), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "accuracy": (tp + tn) / len(y),
            "crack": {"precision": prec, "recall": rec, "f1": fbeta(1.0), "f2": fbeta(2.0)},
            "no_crack": {"precision": nprec, "recall": nrec},
            "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
            "false_negative_rate": fn / (fn + tp) if fn + tp else 0.0}


def f_beta(y, p, t, beta) -> float:
    pr = p >= t
    tp, fp, fn = (pr & (y == 1)).sum(), (pr & (y == 0)).sum(), (~pr & (y == 1)).sum()
    b2 = beta * beta
    return float((1 + b2) * tp / max((1 + b2) * tp + b2 * fn + fp, 1))


def robust_threshold(y, p, policy) -> dict:
    start, stop, step = policy["grid"]
    grid = np.round(np.arange(start, stop + step / 2, step), 6)
    w, beta = policy["window"], policy["beta"]
    f = {float(t): f_beta(y, p, t, beta) for t in grid}
    score = {t: min(v for u, v in f.items() if abs(u - t) <= w + 1e-9) for t in f}
    best = max(score.values())
    plateau = sorted(t for t, s in score.items() if s >= best - 1e-12)
    assert policy["tie_break"] == "lowest"
    exact_t = max(np.unique(p), key=lambda t: f_beta(y, p, t, beta))
    return {"threshold": plateau[0], "robust_f2": best, "stable_plateau": [plateau[0], plateau[-1]],
            "exact_f2_argmax_threshold": float(exact_t), "exact_f2_max": f_beta(y, p, exact_t, beta)}


def build_selection() -> dict:
    cfg = yaml.safe_load(CONFIG.read_text())
    policy = cfg["threshold_policy"]
    info = json.loads((VAL / "run_info.json").read_text())
    if info.get("limit") is not None or info["fingerprint"]["split"] != "val":
        raise SystemExit("validation outputs are a smoke test or not the validation split")
    pred_path = VAL / "predictions.npz"
    d = np.load(pred_path)
    y, ids = d["label"], d["image_id"]
    val_rows = A.read_manifest("val")
    if list(ids) != [r["image_id"] for r in val_rows]:
        raise SystemExit("validation predictions do not match the current validation manifest")
    unc = A.uncertain_ids()
    clean = np.array([i not in unc for i in ids])
    latency = json.loads((REPORT / "latency.json").read_text())["runs"]
    export_manifest = json.loads((A.REPO_ML / "models" / "coreml" / "export_manifest.json").read_text())
    parity_json = json.loads((VAL / "coreml_parity.json").read_text())
    stats = json.loads((VAL / "stats_baseline.json").read_text())
    variants = list(d["variants"])

    candidates, inputs = {}, {"predictions.npz": sha256_file(pred_path)}
    for run in RUNS:
        P = d[f"p_{run}"]
        p = P[:, 0]
        thr = robust_threshold(y, p, policy)
        t = thr["threshold"]
        pkg = {}
        for prec in PRECISIONS:
            stage = VAL / "stages" / f"parity_{run}_{prec}.npz"
            s = np.load(stage)
            inputs[stage.name] = sha256_file(stage)
            assert list(s["image_id"]) == list(ids)
            pc, pref = s["p_coreml"], s["p_reference"]
            grid_t = np.round(np.arange(policy["grid"][0], policy["grid"][1] + 1e-9, policy["grid"][2]), 6)
            pkg[prec] = {"coreml_confusion_at_threshold": confusion(y, pc, t),
                         "decision_flips_vs_pytorch_at_threshold": int(((pc >= t) != (pref >= t)).sum()),
                         "max_decision_flips_vs_pytorch_over_grid": int(max(((pc >= g) != (pref >= g)).sum() for g in grid_t)),
                         "max_abs_prob_diff": parity_json[f"{run}_{prec}"]["max_abs_diff"],
                         "random_input_max_abs_prob_diff": export_manifest[f"{run}_{prec}.mlpackage"]["random_input_max_abs_prob_diff"],
                         "size_mb": export_manifest[f"{run}_{prec}.mlpackage"]["size_mb"]}
        wrong = (p >= t) != (y == 1)
        conf = np.maximum(p, 1 - p)
        robustness = {v: confusion(y, P[:, i], t) for i, v in enumerate(variants) if v != "base"}
        candidates[run] = {
            "threshold": thr,
            "validation_pytorch": {"all": confusion(y, p, t), "without_uncertain_labels": confusion(y[clean], p[clean], t),
                                   "uncertain_only": confusion(y[~clean], p[~clean], t), "at_default_0.5": confusion(y, p, 0.5)},
            "coreml": pkg,
            "confidence_on_errors": {"n_errors": int(wrong.sum()),
                                     "median": float(np.median(conf[wrong])) if wrong.any() else None,
                                     "n_ge_0.99": int((conf[wrong] >= 0.99).sum())},
            "robustness_recall_at_threshold": {v: r["crack"]["recall"] for v, r in robustness.items()},
            "robustness_fpr_at_threshold": {v: r["false_positive_rate"] for v, r in robustness.items()},
            "latency_mac_ms": {k: v for k, v in latency[run].items() if k.endswith("_ms")},
        }

    sel_run, sel_prec = cfg["selected"]["model_run"], cfg["selected"]["precision"]
    if sel_run not in RUNS or sel_prec not in PRECISIONS:
        raise SystemExit("selected model/precision not among the evaluated candidates")
    ckpt = A.REPO_ML / "models" / "checkpoints" / sel_run / "best.pt"
    pkg_path = A.REPO_ML / "models" / "coreml" / f"{sel_run}_{sel_prec}.mlpackage"
    pkg_sha = sha256_dir(pkg_path)
    if pkg_sha != export_manifest[pkg_path.name]["mlpackage_sha256"]:
        raise SystemExit("Core ML package does not match its export manifest entry")
    chosen = candidates[sel_run]
    t = chosen["threshold"]["threshold"]
    return {
        "schema_version": SCHEMA_VERSION,
        "decision_date": cfg["decision_date"],
        "test_set_used_for_selection": False,
        "model_run": sel_run, "architecture": export_manifest[pkg_path.name]["aegis.architecture"],
        "precision": sel_prec, "coreml_package": pkg_path.name,
        "model_version": export_manifest[pkg_path.name]["aegis.model_id"] + "-" + sel_prec,
        "decision_threshold": t,
        "threshold_policy": policy,
        "selected_metrics_validation": {
            "pytorch_all": chosen["validation_pytorch"]["all"],
            "pytorch_without_uncertain_labels": chosen["validation_pytorch"]["without_uncertain_labels"],
            "coreml_package_all": chosen["coreml"][sel_prec]["coreml_confusion_at_threshold"],
        },
        "error_costs": cfg["error_costs"], "rationale": cfg["rationale"], "limitations": cfg["limitations"],
        "statistics_baseline": stats,
        "candidates": candidates,
        "traceability": {
            "checkpoint": {"path": rel(ckpt), "sha256": sha256_file(ckpt),
                           "config_sha256": sha256_file(ckpt.parent / "config.yaml"),
                           "training_commit": export_manifest[pkg_path.name]["aegis.training_commit"]},
            "coreml_package": {"path": rel(pkg_path), "sha256": pkg_sha,
                               "export_git_commit": export_manifest[pkg_path.name]["export_git_commit"]},
            "validation_manifest": {"path": rel(A.MANIFEST), "sha256": sha256_file(A.MANIFEST), "n_val": int(len(y)),
                                    "val_image_ids_sha256": hashlib.sha256("\n".join(map(str, ids)).encode()).hexdigest()},
            "uncertain_labels_sha256": sha256_file(A.UNCERTAIN),
            "validation_eval_fingerprint": info["fingerprint"],
            "validation_outputs_sha256": inputs,
            "selection_config_sha256": sha256_file(CONFIG),
            "select_model_py_sha256": sha256_file(Path(__file__)),
            "latency_json_sha256": sha256_file(REPORT / "latency.json"),
        },
    }


def render(sel: dict) -> str:
    return json.dumps(sel, indent=2, sort_keys=True) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="verify the existing selection.json reproduces exactly")
    args = ap.parse_args()
    text = render(build_selection())
    if args.check:
        same = SELECTION.exists() and SELECTION.read_text() == text
        print("selection.json reproduces exactly" if same else "selection.json does NOT match a fresh recomputation")
        sys.exit(0 if same else 1)
    SELECTION.write_text(text)
    sel = json.loads(text)
    m = sel["selected_metrics_validation"]["pytorch_all"]
    print(f"selected {sel['model_run']} ({sel['precision']}), threshold {sel['decision_threshold']}: "
          f"TP {m['tp']} FP {m['fp']} FN {m['fn']} TN {m['tn']} | P {m['crack']['precision']:.4f} "
          f"R {m['crack']['recall']:.4f} F1 {m['crack']['f1']:.4f} F2 {m['crack']['f2']:.4f}")


if __name__ == "__main__":
    main()
