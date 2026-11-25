"""Model-selection tests: the committed selection is reproducible, traceable and validation-only.

Data-dependent tests skip when the (git-ignored) validation outputs, checkpoints or Core ML
packages are absent. None of these tests reads the test split or runs final_test.py.
Run: .venv/bin/python -I -m pytest ml/tests/test_phase2_selection.py -v
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ML = Path(__file__).resolve().parents[1]
for sub in ("training", "evaluation"):
    sys.path.insert(0, str(REPO_ML / sub))
import aegis_ml as A  # noqa: E402
import select_model as S  # noqa: E402

SEL_PATH = REPO_ML / "reports" / "phase2" / "selection.json"
HAVE_VAL = (REPO_ML / "reports" / "phase2" / "val" / "predictions.npz").exists()
needs_selection = pytest.mark.skipif(not SEL_PATH.exists(), reason="no selection recorded")
needs_val = pytest.mark.skipif(not HAVE_VAL, reason="validation outputs (git-ignored) not present")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def sel():
    return json.loads(SEL_PATH.read_text())


@needs_selection
@needs_val
def test_selection_reproduces_byte_for_byte():
    assert S.render(S.build_selection()) == SEL_PATH.read_text()


@needs_selection
def test_selection_matches_its_config_and_final_test_contract(sel):
    cfg = yaml.safe_load(S.CONFIG.read_text())
    assert sel["model_run"] == cfg["selected"]["model_run"] and sel["precision"] == cfg["selected"]["precision"]
    assert sel["coreml_package"] == f"{sel['model_run']}_{sel['precision']}.mlpackage"
    assert sel["test_set_used_for_selection"] is False
    assert 0.0 < sel["decision_threshold"] < 1.0
    assert sel["threshold_policy"] == cfg["threshold_policy"]
    assert sel["rationale"] == cfg["rationale"] and sel["limitations"] == cfg["limitations"]
    for key in ("model_run", "coreml_package", "decision_threshold"):        # read by final_test.py
        assert key in sel
    assert set(sel["candidates"]) == set(S.RUNS)                              # both models evaluated


@needs_selection
def test_traceability_hashes_match_files_on_disk(sel):
    tr = sel["traceability"]
    root = REPO_ML.parent
    ckpt = root / tr["checkpoint"]["path"]
    if not ckpt.exists():
        pytest.skip("checkpoint (git-ignored) not present")
    assert sha(ckpt) == tr["checkpoint"]["sha256"]
    assert sha(ckpt.parent / "config.yaml") == tr["checkpoint"]["config_sha256"]
    assert sha(root / tr["validation_manifest"]["path"]) == tr["validation_manifest"]["sha256"]
    val_ids = [r["image_id"] for r in A.read_manifest("val")]
    assert len(val_ids) == tr["validation_manifest"]["n_val"] == 5801
    assert hashlib.sha256("\n".join(val_ids).encode()).hexdigest() == tr["validation_manifest"]["val_image_ids_sha256"]
    assert sha(A.UNCERTAIN) == tr["uncertain_labels_sha256"]
    assert sha(S.CONFIG) == tr["selection_config_sha256"]
    assert sha(REPO_ML / "evaluation" / "select_model.py") == tr["select_model_py_sha256"]
    export = json.loads((REPO_ML / "models" / "coreml" / "export_manifest.json").read_text())
    assert export[sel["coreml_package"]]["mlpackage_sha256"] == tr["coreml_package"]["sha256"]
    assert export[sel["coreml_package"]]["aegis.checkpoint_sha256"] == tr["checkpoint"]["sha256"]
    pkg = root / tr["coreml_package"]["path"]
    if pkg.exists():
        assert S.sha256_dir(pkg) == tr["coreml_package"]["sha256"]


@needs_selection
@needs_val
def test_validation_outputs_used_are_the_recorded_ones(sel):
    rec = sel["traceability"]["validation_outputs_sha256"]
    val = REPO_ML / "reports" / "phase2" / "val"
    assert sha(val / "predictions.npz") == rec["predictions.npz"]
    for name, h in rec.items():
        if name != "predictions.npz":
            assert sha(val / "stages" / name) == h, name
    info = json.loads((val / "run_info.json").read_text())
    assert info["fingerprint"] == sel["traceability"]["validation_eval_fingerprint"]
    assert info["fingerprint"]["split"] == "val" and info["limit"] is None


@needs_selection
@needs_val
def test_threshold_satisfies_the_robust_f2_policy(sel):
    pol = sel["threshold_policy"]
    d = np.load(REPO_ML / "reports" / "phase2" / "val" / "predictions.npz")
    y, p = d["label"], d[f"p_{sel['model_run']}"][:, 0]
    t = sel["decision_threshold"]
    grid = np.round(np.arange(pol["grid"][0], pol["grid"][1] + 1e-9, pol["grid"][2]), 6)

    def f2(th):
        pr = p >= th
        tp, fp, fn = (pr & (y == 1)).sum(), (pr & (y == 0)).sum(), (~pr & (y == 1)).sum()
        return 5 * tp / (5 * tp + 4 * fn + fp)
    f = {float(g): f2(g) for g in grid}
    worst = {g: min(v for u, v in f.items() if abs(u - g) <= pol["window"] + 1e-9) for g in f}
    best = max(worst.values())
    assert abs(worst[t] - best) < 1e-12                                     # chosen t is maximally robust
    assert t == min(g for g, v in worst.items() if v >= best - 1e-12)        # lowest such t (tie_break)
    m = sel["selected_metrics_validation"]["pytorch_all"]
    pr = p >= t
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (int((pr & (y == 1)).sum()), int((pr & (y == 0)).sum()),
                                                    int((~pr & (y == 1)).sum()), int((~pr & (y == 0)).sum()))
    assert abs(m["crack"]["f2"] - f2(t)) < 1e-12


@needs_selection
def test_selected_package_decisions_match_pytorch_at_threshold(sel):
    c = sel["candidates"][sel["model_run"]]["coreml"][sel["precision"]]
    assert c["decision_flips_vs_pytorch_at_threshold"] == 0
    assert c["coreml_confusion_at_threshold"] == sel["selected_metrics_validation"]["coreml_package_all"]


def test_selection_code_never_reads_the_test_split():
    src = (REPO_ML / "evaluation" / "select_model.py").read_text()
    assert "allow_test" not in src and 'read_manifest("test"' not in src and "final_test" not in src.split('"""', 2)[2]
