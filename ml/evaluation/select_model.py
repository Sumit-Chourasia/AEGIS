"""Record the model selection made on VALIDATION evidence only, before any test evaluation.

Usage: .venv/bin/python -I ml/evaluation/select_model.py <run> <fp16|fp32> "<rationale>"
Writes ml/reports/phase2/selection.json. Commit it before running final_test.py.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import aegis_ml as A  # noqa: E402

REPORT = A.REPO_ML / "reports" / "phase2"


def main() -> None:
    run, precision, rationale = sys.argv[1], sys.argv[2], sys.argv[3]
    analysis_path = REPORT / "val_analysis.json"
    analysis = json.loads(analysis_path.read_text())
    val = analysis["models"][run]["validation"]
    pkg = A.REPO_ML / "models" / "coreml" / f"{run}_{precision}.mlpackage"
    if not pkg.exists():
        sys.exit(f"{pkg} not found")
    sel = {"model_run": run, "coreml_package": pkg.name, "precision": precision,
           "decision_threshold": val["at_selected_threshold"]["threshold"],
           "threshold_policy": analysis["threshold_policy"], "rationale": rationale,
           "selected_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "val_analysis_sha256": hashlib.sha256(analysis_path.read_bytes()).hexdigest(),
           "validation_snapshot": {"at_selected_threshold": val["at_selected_threshold"], "calibration_ece": val["calibration"]["ece_15bin"]},
           "test_set_used_for_selection": False}
    (REPORT / "selection.json").write_text(json.dumps(sel, indent=2))
    print(json.dumps({k: sel[k] for k in ("model_run", "precision", "decision_threshold")}))


if __name__ == "__main__":
    main()
