"""Verify that Phase 2 training runs completed, and write a committable summary.

Usage: .venv/bin/python -I ml/training/verify_runs.py [run_name ...]
Defaults to the two Phase 2 runs. Reads only files inside the repo (no dataset access).
Writes ml/reports/phase2/training_runs.json and <run>_history.json; exits 1 on any failure.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aegis_ml as A  # noqa: E402

RUNS = ["mobilenet_v3_large_v1", "efficientnet_b0_v1"]
REPORT = A.REPO_ML / "reports" / "phase2"


def check(name: str) -> dict:
    d = A.REPO_ML / "models" / "checkpoints" / name
    problems, info = [], {"run": name, "dir": str(d.relative_to(A.REPO_ML.parent))}
    for f in ("history.json", "best.pt", "last.pt", "train.log", "config.yaml"):
        if not (d / f).is_file():
            problems.append(f"missing {f}")
    if problems:
        return info | {"ok": False, "problems": problems}
    h = json.loads((d / "history.json").read_text())
    if not h.get("completed"):
        problems.append("history.json not marked completed (run interrupted?)")
    if h.get("provenance", {}).get("smoke_test"):
        problems.append("run used --max-steps/--max-epochs (smoke test, not a real run)")
    model, ckpt = A.load_checkpoint(d / "best.pt")
    if ckpt["classes"] != A.CLASSES:
        problems.append("class order mismatch")
    best = min(h["history"], key=lambda r: r["val"]["loss"])
    info |= {
        "ok": not problems, "problems": problems,
        "epochs_run": len(h["history"]), "best_epoch": h.get("best_epoch"), "stopped_early": h.get("stopped_early"),
        "total_minutes": round(h.get("total_seconds", 0) / 60, 1), "device": h.get("device"), "torch": h.get("torch"),
        "provenance": h.get("provenance"),
        "best_val": best["val"], "train_at_best_epoch": best["train"],
        "peak_rss_mb": max(r["process_peak_rss_mb"] for r in h["history"]),
        "peak_mps_driver_mb": max((r["mps_driver_allocated_mb"] or 0) for r in h["history"]),
        "parameters": sum(p.numel() for p in model.parameters()),
        "checkpoint_sha256": {f: hashlib.sha256((d / f).read_bytes()).hexdigest() for f in ("best.pt", "last.pt")},
        "checkpoint_mb": round((d / "best.pt").stat().st_size / 2**20, 2),
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    shutil.copy(d / "history.json", REPORT / f"{name}_history.json")
    return info


def main() -> None:
    results = [check(n) for n in (sys.argv[1:] or RUNS)]
    (REPORT / "training_runs.json").write_text(json.dumps(results, indent=2))
    for r in results:
        status = "OK  " if r["ok"] else "FAIL"
        extra = (f"best epoch {r['best_epoch']}/{r['epochs_run']}, val_loss {r['best_val']['loss']:.4f}, "
                 f"val PR-AUC {r['best_val']['pr_auc']:.4f}, {r['total_minutes']} min") if r["ok"] else "; ".join(r["problems"])
        print(f"{status} {r['run']}: {extra}")
    sys.exit(0 if all(r["ok"] for r in results) else 1)


if __name__ == "__main__":
    main()
