"""Single-use independent test evaluation of the SELECTED model — run from macOS Terminal.

Order of operations (enforced):
  1. preflight: ml/reports/phase2/selection.json exists and is committed, the working tree is
     clean, and neither test/test_started.json nor test/test_results.json exists.
  2. claim_single_use: test/test_started.json is created atomically and exclusively (complete
     temporary file, then a hard link that fails if the marker already exists).
  3. Only then is the test split loaded and evaluated.
The marker is never deleted or reset by this code — not after success, an exception, an
interruption or a failed evaluation. An interrupted run therefore cannot be silently repeated;
a deliberate re-run requires a human to remove the marker and to document why.
Writes ml/reports/phase2/test/test_results.json, test_predictions.npz and error sheets.
"""
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "preprocessing"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import aegis_ml as A  # noqa: E402
from analyze_val import calibration, metrics  # noqa: E402

REPORT = A.REPO_ML / "reports" / "phase2"
MARKER_NAME = "test_started.json"
RESULTS_NAME = "test_results.json"


def git(*args) -> str:
    return subprocess.run(["git", "-C", str(A.REPO_ML.parent), *args], capture_output=True, text=True).stdout.strip()


def preflight(report: Path, git_fn=git) -> dict:
    """All refusal checks; nothing is written and the test split is not touched."""
    sel_path = report / "selection.json"
    out = report / "test"
    if not sel_path.exists():
        sys.exit("No selection.json — select the model on validation data first.")
    if not git_fn("ls-files", str(sel_path.relative_to(A.REPO_ML.parent) if sel_path.is_relative_to(A.REPO_ML.parent) else sel_path)) \
            or git_fn("status", "--porcelain"):
        sys.exit("selection.json must be committed and the working tree clean before the test split is used.")
    if (out / MARKER_NAME).exists():
        sys.exit(f"{out / MARKER_NAME} exists: a test evaluation was already started. The test split is single-use; "
                 "this run is refused. Do not delete the marker without documenting why.")
    if (out / RESULTS_NAME).exists():
        sys.exit("Test results already exist; the test split is single-use.")
    return json.loads(sel_path.read_text())


def claim_single_use(report: Path, sel: dict, git_fn=git) -> Path:
    """Create test_started.json atomically and exclusively. Raises FileExistsError if it exists."""
    out = report / "test"
    out.mkdir(parents=True, exist_ok=True)
    marker = out / MARKER_NAME
    record = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": socket.gethostname(), "pid": os.getpid(),
              "commit": git_fn("rev-parse", "HEAD"),
              "selection_sha256": hashlib.sha256((report / "selection.json").read_bytes()).hexdigest(),
              "model_run": sel["model_run"], "coreml_package": sel["coreml_package"],
              "decision_threshold": sel["decision_threshold"],
              "note": "Created before the test split was loaded. Never deleted automatically."}
    fd, tmp = tempfile.mkstemp(dir=out, prefix=f".{MARKER_NAME}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(record, f, indent=2); f.flush(); os.fsync(f.fileno())
        os.link(tmp, marker)              # atomic; fails with FileExistsError if the marker exists
    finally:
        os.unlink(tmp)                     # removes only the temporary file, never the marker
    return marker


def main(report: Path = REPORT, git_fn=git) -> None:
    sel = preflight(report, git_fn)
    claim_single_use(report, sel, git_fn)  # must precede any access to the test split
    out = report / "test"
    t = sel["decision_threshold"]
    rows = A.read_manifest("test", allow_test=True)
    dev = A.device()
    model, _ = A.load_checkpoint(A.REPO_ML / "models" / "checkpoints" / sel["model_run"] / "best.pt")
    model = model.to(dev)
    import coremltools as ct
    ml = ct.models.MLModel(str(A.REPO_ML / "models" / "coreml" / sel["coreml_package"]))
    key = ml.get_spec().description.predictedProbabilitiesName
    root = A.raw_dir(A.load_phase1_config())
    p_pt, p_ml, y = [], [], []
    tr = A.eval_transform()
    t0 = time.time()
    for i, r in enumerate(rows):
        img = Image.open(root / r["relative_path"]).convert("RGB")
        with torch.no_grad():
            p_pt.append(torch.softmax(model(tr(img)[None].to(dev)), 1)[0, 1].item())
        p_ml.append(ml.predict({"image": img.resize((A.INPUT_SIZE, A.INPUT_SIZE), Image.BILINEAR)})[key]["crack"])
        y.append(A.CLASSES.index(r["label"]))
        if i % 1000 == 0:
            print(f"{i}/{len(rows)} ({time.time() - t0:.0f}s)", flush=True)
    p_pt, p_ml, y = map(np.array, (p_pt, p_ml, y))
    unc = A.uncertain_ids()
    clean = np.array([r["image_id"] not in unc for r in rows])
    res = {"selection": sel, "commit": git_fn("rev-parse", "HEAD"), "n_test": int(len(y)),
           "pytorch": {"all": metrics(y, p_pt, t), "without_uncertain_labels": metrics(y[clean], p_pt[clean], t),
                       "calibration": calibration(y, p_pt)},
           "coreml": {"all": metrics(y, p_ml, t), "without_uncertain_labels": metrics(y[clean], p_ml[clean], t)},
           "parity": {"max_abs_diff": float(np.abs(p_pt - p_ml).max()), "mean_abs_diff": float(np.abs(p_pt - p_ml).mean()),
                      "decision_agreement": float(((p_pt >= t) == (p_ml >= t)).mean())}}
    np.savez_compressed(out / "test_predictions.npz", image_id=np.array([r["image_id"] for r in rows]), label=y, p_pytorch=p_pt, p_coreml=p_ml)
    (out / "test_results.json").write_text(json.dumps(res, indent=2))
    import review_sheets
    review_sheets.SHEET_DIR = out / "error_sheets"
    for kind, idx in (("false_negatives", [i for i in np.argsort(p_ml) if y[i] == 1 and p_ml[i] < t][:20]),
                      ("false_positives", [i for i in np.argsort(-p_ml) if y[i] == 0 and p_ml[i] >= t][:20])):
        if idx:
            review_sheets.grid([(rows[i]["image_id"], f"{rows[i]['file_id']} p={p_ml[i]:.3f}") for i in idx], 5, kind,
                               lambda _i, _r, extra: extra)
    a = res["coreml"]["all"]
    print(f"TEST ({sel['coreml_package']}, t={t:.4f}): acc {a['accuracy']:.4f} recall {a['per_class']['crack']['recall']:.4f} "
          f"FPR {a['false_positive_rate']:.4f} FNR {a['false_negative_rate']:.4f} | CM {a['confusion_matrix']} | parity {res['parity']}")


if __name__ == "__main__":
    main()
