"""Analyse validation predictions (no dataset access; runs anywhere).

Input : ml/reports/phase2/val/{predictions.npz, run_info.json, coreml_parity.json, stats_baseline.json}
Output: ml/reports/phase2/val_analysis.json and ml/reports/phase2/figures/*.png

Threshold policy (validation only): the threshold maximising F2 (recall weighted 2x over
precision), reflecting the priority on crack recall while keeping false positives visible.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             precision_recall_curve, roc_auc_score, roc_curve)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import aegis_ml as A  # noqa: E402

RUNS = ["mobilenet_v3_large_v1", "efficientnet_b0_v1"]
LABELS = {"mobilenet_v3_large_v1": "MobileNetV3-Large", "efficientnet_b0_v1": "EfficientNet-B0"}
REPORT = A.REPO_ML / "reports" / "phase2"
COLOURS = {"mobilenet_v3_large_v1": "#2a78d6", "efficientnet_b0_v1": "#eb6834"}   # reference palette slots 1-2
LINES = {"mobilenet_v3_large_v1": "-", "efficientnet_b0_v1": "--"}                   # secondary encoding
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"


def metrics(y, p, t):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    def prf(tp_, fp_, fn_):
        pr = tp_ / (tp_ + fp_) if tp_ + fp_ else 0.0
        rc = tp_ / (tp_ + fn_) if tp_ + fn_ else 0.0
        return {"precision": pr, "recall": rc, "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0}
    out = {"threshold": float(t), "n": int(len(y)), "accuracy": float((pred == y).mean()),
           "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
           "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
           "false_negative_rate": float(fn / (fn + tp)) if fn + tp else 0.0,
           "per_class": {"crack": prf(tp, fp, fn), "no_crack": prf(tn, fn, fp)}}
    if len(set(y)) > 1:
        out |= {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p))}
    return out


def calibration(y, p, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    rows, ece = [], 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            conf, acc = float(p[m].mean()), float(y[m].mean())
            ece += m.mean() * abs(conf - acc)
            rows.append({"bin": [float(edges[b]), float(edges[b + 1])], "n": int(m.sum()), "mean_p": conf, "frac_crack": acc})
    # Confidence of the predicted class, the quantity the app would display.
    conf = np.maximum(p, 1 - p)
    return {"ece_15bin": float(ece), "brier": float(brier_score_loss(y, p)), "bins": rows,
            "share_confidence_ge_0.99": float((conf >= 0.99).mean()),
            "share_confidence_ge_0.999": float((conf >= 0.999).mean())}


def f2_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f2 = 5 * pr * rc / np.maximum(4 * pr + rc, 1e-12)
    i = int(np.argmax(f2[:-1]))
    return float(th[i])


def figures(data, analysis):
    import os
    import tempfile
    # A writable font-cache location (the default ~/.matplotlib is not writable in some sandboxes).
    os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "aegis_mpl"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = REPORT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "font.size": 10,
                         "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "legend.frameon": False})
    y = data["label"]
    # ROC + PR
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for r in RUNS:
        p = data[f"p_{r}"][:, 0]
        fpr, tpr, _ = roc_curve(y, p)
        pr, rc, _ = precision_recall_curve(y, p)
        a = analysis["models"][r]["validation"]["at_0.5"]
        axes[0].plot(fpr, tpr, LINES[r], color=COLOURS[r], lw=2, label=f"{LABELS[r]} (AUC {a['roc_auc']:.4f})")
        axes[1].plot(rc, pr, LINES[r], color=COLOURS[r], lw=2, label=f"{LABELS[r]} (AP {a['pr_auc']:.4f})")
    axes[0].set(xlabel="False-positive rate", ylabel="True-positive rate (crack recall)", title="ROC — validation", xlim=(0, 0.05), ylim=(0.95, 1.001))
    axes[1].set(xlabel="Recall (crack)", ylabel="Precision (crack)", title="Precision–recall — validation", xlim=(0.95, 1.001), ylim=(0.95, 1.001))
    for ax in axes:
        ax.legend(loc="lower right")
    fig.text(0.01, 0.01, "Axes zoomed to the top-left/top-right corner; both models are near the ceiling.", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(fig_dir / "val_roc_pr.png", dpi=150); plt.close(fig)
    # Confusion matrices at chosen threshold
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, r in zip(axes, RUNS):
        m = analysis["models"][r]["validation"]["at_selected_threshold"]
        cm = np.array([[m["confusion_matrix"]["tn"], m["confusion_matrix"]["fp"]], [m["confusion_matrix"]["fn"], m["confusion_matrix"]["tp"]]])
        ax.imshow(np.log1p(cm), cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#eef4fc", "#184f95"]))
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v:,}", ha="center", va="center", color="#ffffff" if np.log1p(v) > np.log1p(cm).max() * 0.6 else INK, fontsize=12)
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["no_crack", "crack"], yticklabels=["no_crack", "crack"],
               xlabel="Predicted", ylabel="Actual", title=f"{LABELS[r]} @ t={m['threshold']:.3f}")
        ax.grid(False)
    fig.tight_layout(); fig.savefig(fig_dir / "val_confusion_matrices.png", dpi=150); plt.close(fig)
    # Reliability
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, label="Perfect calibration")
    for r in RUNS:
        c = analysis["models"][r]["validation"]["calibration"]
        ax.plot([b["mean_p"] for b in c["bins"]], [b["frac_crack"] for b in c["bins"]], LINES[r], marker="o", ms=5,
                color=COLOURS[r], lw=2, label=f"{LABELS[r]} (ECE {c['ece_15bin']:.4f})")
    ax.set(xlabel="Mean predicted P(crack)", ylabel="Observed fraction crack", title="Reliability — validation")
    ax.legend(loc="upper left"); fig.tight_layout(); fig.savefig(fig_dir / "val_reliability.png", dpi=150); plt.close(fig)
    # Training curves
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, r in zip(axes, RUNS):
        h = json.loads((REPORT / f"{r}_history.json").read_text())["history"]
        ep = [e["epoch"] for e in h]
        ax.plot(ep, [e["train"]["loss"] for e in h], "-", color="#2a78d6", lw=2, marker="o", ms=4, label="Train loss")
        ax.plot(ep, [e["val"]["loss"] for e in h], "--", color="#eb6834", lw=2, marker="s", ms=4, label="Validation loss")
        best = min(h, key=lambda e: e["val"]["loss"])
        ax.axvline(best["epoch"], color=MUTED, lw=1, ls=":")
        ax.annotate(f"best epoch {best['epoch']}", (best["epoch"], best["val"]["loss"]), xytext=(5, 12), textcoords="offset points", color=INK, fontsize=8)
        ax.set(title=LABELS[r], xlabel="Epoch", yscale="log"); ax.legend()
    axes[0].set_ylabel("Cross-entropy loss (log scale)")
    fig.tight_layout(); fig.savefig(fig_dir / "training_curves.png", dpi=150); plt.close(fig)


def main() -> None:
    val_dir = REPORT / "val"
    info = json.loads((val_dir / "run_info.json").read_text())
    if info.get("limit"):
        sys.exit("Refusing to analyse a --limit smoke-test run.")
    data = dict(np.load(val_dir / "predictions.npz"))
    variants = list(data["variants"])
    y = data["label"]
    unc = A.uncertain_ids()
    clean = np.array([i not in unc for i in data["image_id"]])
    analysis = {"n_val": int(len(y)), "n_uncertain_excluded": int((~clean).sum()), "threshold_policy": "argmax F2 on validation",
                "coreml_parity": json.loads((val_dir / "coreml_parity.json").read_text()),
                "stats_baseline": json.loads((val_dir / "stats_baseline.json").read_text()), "models": {}}
    latency = json.loads((REPORT / "latency.json").read_text()) if (REPORT / "latency.json").exists() else {}
    for r in RUNS:
        P = data[f"p_{r}"]; p = P[:, 0]
        t = f2_threshold(y, p)
        res = {"validation": {"at_0.5": metrics(y, p, 0.5), "at_selected_threshold": metrics(y, p, t),
                              "without_uncertain_labels": metrics(y[clean], p[clean], t),
                              "uncertain_only": metrics(y[~clean], p[~clean], t), "calibration": calibration(y, p)},
               "robustness": {}, "latency_mac": latency.get("runs", {}).get(r)}
        for vi, v in enumerate(variants[1:], start=1):
            pv = P[:, vi]
            m = metrics(y, pv, t)
            res["robustness"][v] = {"accuracy": m["accuracy"], "crack_recall": m["per_class"]["crack"]["recall"],
                                    "false_positive_rate": m["false_positive_rate"],
                                    "decision_flip_rate_vs_base": float(((pv >= t) != (p >= t)).mean()),
                                    "mean_abs_prob_change": float(np.abs(pv - p).mean())}
        analysis["models"][r] = res
    (REPORT / "val_analysis.json").write_text(json.dumps(analysis, indent=2))
    figures(data, analysis)
    for r in RUNS:
        v = analysis["models"][r]["validation"]; s = v["at_selected_threshold"]
        print(f"{LABELS[r]}: t={s['threshold']:.4f} acc {s['accuracy']:.4f} recall {s['per_class']['crack']['recall']:.4f} "
              f"FPR {s['false_positive_rate']:.4f} FNR {s['false_negative_rate']:.4f} ROC-AUC {s['roc_auc']:.5f} PR-AUC {s['pr_auc']:.5f} "
              f"ECE {v['calibration']['ece_15bin']:.4f} | CM {s['confusion_matrix']}")


if __name__ == "__main__":
    main()
