"""Single-use guard for the held-out test evaluation (mocks and temporary folders only).

The real test split is never read: A.read_manifest is replaced by a spy, the git check by a
mock, and every report folder is a pytest temporary directory.
Run: .venv/bin/python -I -m pytest ml/tests/test_phase2_final_test_guard.py -v
"""
import json
import sys
from pathlib import Path

import pytest

REPO_ML = Path(__file__).resolve().parents[1]
for sub in ("training", "evaluation"):
    sys.path.insert(0, str(REPO_ML / sub))
import final_test as FT  # noqa: E402

SELECTION = {"model_run": "mobilenet_v3_large_v1", "coreml_package": "mobilenet_v3_large_v1_fp32.mlpackage",
             "decision_threshold": 0.21}


def clean_git(*args):
    return {"ls-files": "ml/reports/phase2/selection.json", "status": "", "rev-parse": "0" * 40}[args[0]]


def dirty_git(*args):
    return {"ls-files": "ml/reports/phase2/selection.json", "status": "?? something", "rev-parse": "0" * 40}[args[0]]


@pytest.fixture
def report(tmp_path):
    (tmp_path / "selection.json").write_text(json.dumps(SELECTION))
    return tmp_path


class Spy:
    """Stands in for aegis_ml.read_manifest; records calls and whether the marker existed."""

    def __init__(self, report, behaviour):
        self.report, self.behaviour, self.calls, self.marker_seen = report, behaviour, [], []

    def __call__(self, split, allow_test=False):
        self.calls.append((split, allow_test))
        marker = self.report / "test" / FT.MARKER_NAME
        self.marker_seen.append(marker.exists() and json.loads(marker.read_text())["model_run"] == SELECTION["model_run"])
        return self.behaviour()


def raise_(exc):
    def f():
        raise exc
    return f


def test_marker_is_created_before_the_test_split_is_accessed(report, monkeypatch):
    spy = Spy(report, raise_(RuntimeError("simulated evaluation failure")))
    monkeypatch.setattr(FT.A, "read_manifest", spy)
    with pytest.raises(RuntimeError, match="simulated"):
        FT.main(report, clean_git)
    assert spy.calls == [("test", True)]
    assert spy.marker_seen == [True]                     # marker already complete when test data was requested
    m = json.loads((report / "test" / FT.MARKER_NAME).read_text())
    assert m["decision_threshold"] == 0.21 and len(m["selection_sha256"]) == 64


def test_second_run_is_refused_when_the_marker_exists(report, monkeypatch):
    FT.claim_single_use(report, SELECTION, clean_git)
    spy = Spy(report, lambda: [])
    monkeypatch.setattr(FT.A, "read_manifest", spy)
    with pytest.raises(SystemExit, match="single-use"):
        FT.main(report, clean_git)
    assert spy.calls == []                               # refused before any test-split access


def test_interrupted_run_cannot_be_silently_repeated(report, monkeypatch):
    spy = Spy(report, raise_(KeyboardInterrupt()))
    monkeypatch.setattr(FT.A, "read_manifest", spy)
    with pytest.raises(KeyboardInterrupt):
        FT.main(report, clean_git)
    assert (report / "test" / FT.MARKER_NAME).exists()  # not removed by the interruption
    with pytest.raises(SystemExit, match="already started"):
        FT.main(report, clean_git)
    assert len(spy.calls) == 1                           # the test split was requested exactly once


def test_failure_after_loading_cannot_be_silently_repeated(report, monkeypatch):
    spy = Spy(report, lambda: [{"image_id": "synthetic", "relative_path": "x.jpg", "label": "crack"}])
    monkeypatch.setattr(FT.A, "read_manifest", spy)
    monkeypatch.setattr(FT.A, "device", raise_(RuntimeError("simulated failure during evaluation")))
    with pytest.raises(RuntimeError, match="during evaluation"):
        FT.main(report, clean_git)
    assert (report / "test" / FT.MARKER_NAME).exists()
    assert not (report / "test" / FT.RESULTS_NAME).exists()
    with pytest.raises(SystemExit, match="already started"):
        FT.main(report, clean_git)
    assert len(spy.calls) == 1


def test_existing_completed_results_also_prevent_a_run(report, monkeypatch):
    (report / "test").mkdir()
    (report / "test" / FT.RESULTS_NAME).write_text("{}")
    spy = Spy(report, lambda: [])
    monkeypatch.setattr(FT.A, "read_manifest", spy)
    with pytest.raises(SystemExit, match="already exist"):
        FT.main(report, clean_git)
    assert spy.calls == [] and not (report / "test" / FT.MARKER_NAME).exists()


@pytest.mark.parametrize("git_fn", [dirty_git, lambda *a: "" if a[0] == "ls-files" else clean_git(*a)])
def test_unclean_tree_or_uncommitted_selection_is_refused_before_the_marker(report, monkeypatch, git_fn):
    spy = Spy(report, lambda: [])
    monkeypatch.setattr(FT.A, "read_manifest", spy)
    with pytest.raises(SystemExit, match="committed and the working tree clean"):
        FT.main(report, git_fn)
    assert spy.calls == [] and not (report / "test" / FT.MARKER_NAME).exists()


def test_claim_is_exclusive_atomic_and_leaves_no_temporary_files(report):
    marker = FT.claim_single_use(report, SELECTION, clean_git)
    first = marker.read_text()
    with pytest.raises(FileExistsError):
        FT.claim_single_use(report, SELECTION, clean_git)
    assert marker.read_text() == first and json.loads(first)["model_run"] == SELECTION["model_run"]
    assert sorted(p.name for p in (report / "test").iterdir()) == [FT.MARKER_NAME]


def test_code_never_deletes_or_resets_the_marker():
    src = (REPO_ML / "evaluation" / "final_test.py").read_text()
    assert src.count("unlink(") == 1 and "os.unlink(tmp)" in src           # only the temporary file
    for forbidden in ("os.remove", "rmtree", ".unlink(missing_ok", "MARKER_NAME).unlink", "marker.unlink"):
        assert forbidden not in src
    claim = src.index("claim_single_use(report, sel, git_fn)")
    assert claim < src.index('A.read_manifest("test", allow_test=True)')    # claim precedes test-split access
