"""Regression tests for the resumable, memory-safe validation evaluation (synthetic data only).

Uses the real trained checkpoints and Core ML packages, but synthetic images; the synthetic
manifest's test images do not exist, so any access to the test split would crash.
Run: .venv/bin/python -I -m pytest ml/tests/test_phase2_eval.py -v
"""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ML = Path(__file__).resolve().parents[1]
for sub in ("training", "evaluation", "export", "tests"):
    sys.path.insert(0, str(REPO_ML / sub))
import aegis_ml as A  # noqa: E402
import evaluate_val as E  # noqa: E402
from test_phase2_training import make_synthetic_dataset  # noqa: E402

RUNS = E.RUNS
HAVE_MODELS = all((REPO_ML / "models" / "checkpoints" / r / "best.pt").exists() for r in RUNS)
HAVE_COREML = all((REPO_ML / "models" / "coreml" / f"{r}_{p}.mlpackage").exists() for r in RUNS for p in E.PRECISIONS)
needs_models = pytest.mark.skipif(not HAVE_MODELS, reason="trained checkpoints not present")
needs_coreml = pytest.mark.skipif(not HAVE_COREML, reason="Core ML packages not present")
EXPECTED_VARIANTS = ["base", "rot90", "rot180", "rot270", "hflip", "brightness_0.6", "brightness_1.4", "contrast_0.6",
                     "grayscale", "blur_1.5", "jpeg_q30", "downscale_0.5", "zoom_0.8", "patch_shuffle_4", "patch_shuffle_8"]


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic")
    manifest = make_synthetic_dataset(root / "data", n_per_class_split=16)
    (root / "manifests").mkdir()
    rows = list(csv.DictReader(open(manifest)))
    with open(root / "manifests" / "file_index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file_id", "image_id", "relative_path", "label", "is_canonical"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in ("file_id", "image_id", "relative_path", "label")} | {"is_canonical": "1"})
    env = os.environ | {"AEGIS_DATA_ROOT": str(root / "data"), "AEGIS_SPLIT_MANIFEST": str(manifest),
                        "AEGIS_MANIFEST_DIR": str(root / "manifests")}
    return {"root": root, "env": env, "manifest": manifest}


def run_eval(synthetic, out: Path, extra_env=None):
    cmd = [sys.executable, "-I", "-W", "ignore", str(REPO_ML / "evaluation" / "evaluate_val.py"), "--limit", "32",
           "--workers", "2", "--images-per-batch", "4", "--save-every", "1", "--out", str(out)]
    return subprocess.run(cmd, env=synthetic["env"] | (extra_env or {}), capture_output=True, text=True, timeout=900)


# ---------------------------------------------------------------- unit tests

def test_all_planned_variants_models_and_precisions_intact():
    assert list(E.VARIANTS) == EXPECTED_VARIANTS
    assert E.RUNS == ["mobilenet_v3_large_v1", "efficientnet_b0_v1"]
    assert E.PRECISIONS == ["fp32", "fp16"]


def test_evaluation_reads_only_the_validation_split():
    src = (REPO_ML / "evaluation" / "evaluate_val.py").read_text()
    assert "allow_test" not in src and 'read_manifest("test"' not in src
    assert 'A.read_manifest("val")' in src


def image_like_batch(n=60):
    """In-domain-like inputs: smooth grey concrete-like texture, half with a dark crack-like line."""
    from PIL import Image, ImageFilter
    rng = np.random.default_rng(0)
    out = []
    for i in range(n):
        a = rng.normal(170, 10, (227, 227, 3)).clip(0, 255).astype(np.uint8)
        if i % 2:
            a[110:116, :, :] = 50
        out.append(A.eval_transform()(Image.fromarray(a).filter(ImageFilter.GaussianBlur(1))))
    return torch.stack(out)


@needs_models
def test_chunked_inference_equals_unchunked_for_both_models():
    x = image_like_batch(60)                               # = 4 images x 15 variants
    dev = A.device()
    for run in RUNS:
        model = A.load_checkpoint(REPO_ML / "models" / "checkpoints" / run / "best.pt")[0].to(dev)
        whole = E.forward_probs(model, x, dev, {"forward_batch": 60})
        for fb in (7, 16, 64):
            chunked = E.forward_probs(model, x, dev, {"forward_batch": fb})
            assert torch.max(torch.abs(whole - chunked)).item() <= 1e-5, (run, fb)
        del model
        E.release_gpu()


@needs_models
def test_documented_efficientnet_batch_sensitivity_on_out_of_distribution_noise():
    """Not a pass/fail quality gate: records that EfficientNet-B0 (unlike MobileNetV3) is numerically
    batch-size-sensitive on random-noise inputs (CPU and MPS), which is why batch sizes are recorded."""
    torch.manual_seed(0)
    x = torch.rand(60, 3, 224, 224)
    x = (x - torch.tensor(A.IMAGENET_MEAN).view(1, 3, 1, 1)) / torch.tensor(A.IMAGENET_STD).view(1, 3, 1, 1)
    cpu = torch.device("cpu")
    diffs = {}
    for run in RUNS:
        model = A.load_checkpoint(REPO_ML / "models" / "checkpoints" / run / "best.pt")[0]
        whole = E.forward_probs(model, x, cpu, {"forward_batch": 60})
        diffs[run] = torch.max(torch.abs(whole - E.forward_probs(model, x, cpu, {"forward_batch": 7}))).item()
    assert diffs["mobilenet_v3_large_v1"] <= 1e-5
    assert diffs["efficientnet_b0_v1"] > 1e-3


def test_allocation_failure_halves_chunk_and_preserves_results():
    class FlakyModel(torch.nn.Module):
        """Raises an MPS-style OOM for batches above 8; otherwise a deterministic linear map."""

        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(12, 2)

        def forward(self, x):
            if len(x) > 8:
                raise RuntimeError("MPS backend out of memory (simulated)")
            return self.lin(x.flatten(1))
    torch.manual_seed(1)
    m = FlakyModel().eval()
    x = torch.rand(40, 3, 2, 2)
    ref = torch.softmax(m.lin(x.flatten(1)), 1)[:, 1].detach()
    state = {"forward_batch": 64}
    got = E.forward_probs(m, x, torch.device("cpu"), state)
    assert state["forward_batch"] == 8 and torch.allclose(got, ref)

    class AlwaysOOM(torch.nn.Module):
        def forward(self, x):
            raise RuntimeError("MPS backend out of memory (simulated)")
    with pytest.raises(RuntimeError):
        E.forward_probs(AlwaysOOM(), x, torch.device("cpu"), {"forward_batch": 64})   # gives up at the minimum


def test_atomic_writes_never_leave_partial_files(tmp_path, monkeypatch):
    target = tmp_path / "marker.json"
    E.atomic_write_json(target, {"ok": 1})
    with pytest.raises(TypeError):
        E.atomic_write_json(target, {"bad": object()})          # fails during serialisation
    assert json.loads(target.read_text()) == {"ok": 1}

    def failing_replace(src, dst):
        raise OSError("simulated crash before rename")
    monkeypatch.setattr(E.os, "replace", failing_replace)
    with pytest.raises(OSError):
        E.atomic_write_npz(tmp_path / "data.npz", p=np.zeros(3))
    assert not (tmp_path / "data.npz").exists()
    assert [p.name for p in tmp_path.iterdir()] == ["marker.json"]   # no temporary files left behind


def test_stage_marker_is_not_trusted_if_output_changed(tmp_path):
    st = E.Stages(tmp_path)
    out = st.output("pred_x", ".npz")
    sha = E.atomic_write_npz(out, p=np.ones((2, 2)))
    assert sha == E.sha256_file(out)
    fp = {"stage": "pred_x", "v": 1}
    st.mark_complete("pred_x", fp, out, sha)
    assert st.complete("pred_x", fp, out)
    E.atomic_write_npz(out, p=np.zeros((2, 2)))                # output altered after completion
    assert not st.complete("pred_x", fp, out)
    with pytest.raises(E.StageError):
        st.complete("pred_x", fp | {"v": 2}, out)              # different configuration -> refuse


def test_marker_is_refused_when_output_does_not_match_written_bytes(tmp_path):
    st = E.Stages(tmp_path)
    out = st.output("pred_y", ".npz")
    E.atomic_write_npz(out, p=np.ones(3))
    with pytest.raises(E.StageError):
        st.mark_complete("pred_y", {"stage": "pred_y"}, out, "0" * 64)
    assert not (st.stage_dir / "pred_y.done.json").exists()
    assert not st.complete("pred_y", {"stage": "pred_y"}, out)      # no marker -> incomplete -> regenerate


@needs_coreml
def test_final_assembly_rejects_incomplete_or_duplicate_coverage(tmp_path):
    from types import SimpleNamespace
    rows = [{"image_id": f"img_{i}"} for i in range(5)]
    ids = np.array([r["image_id"] for r in rows])
    args = SimpleNamespace(limit=5)

    def write_all(st, mutate=None):
        for r in E.RUNS:
            arrays = {f"pred_{r}": {"p": np.full((5, 15), 0.5), "image_id": ids, "variants": np.array(list(E.VARIANTS))},
                      f"parity_ref_{r}": {"p": np.full(5, 0.5), "image_id": ids}}
            arrays |= {f"parity_{r}_{pr}": {"p_coreml": np.full(5, 0.5), "p_reference": np.full(5, 0.5), "image_id": ids}
                       for pr in E.PRECISIONS}
            for name, a in arrays.items():
                if mutate and name == mutate[0]:
                    a = mutate[1](dict(a))
                E.atomic_write_npz(st.output(name, ".npz"), **a)

    good = E.Stages(tmp_path / "good"); write_all(good)
    E.verify_coverage(good, rows, args)                           # complete coverage passes
    target = f"pred_{E.RUNS[1]}"
    cases = {
        "duplicate": lambda a: a | {"image_id": np.array(["img_0", "img_0", "img_2", "img_3", "img_4"])},
        "missing": lambda a: a | {"p": a["p"][:4], "image_id": a["image_id"][:4]},
        "reordered": lambda a: a | {"image_id": a["image_id"][::-1]},
        "variant": lambda a: a | {"variants": np.array(list(E.VARIANTS)[:-1] + ["other"])},
        "nan": lambda a: a | {"p": np.where(np.arange(75).reshape(5, 15) == 3, np.nan, 0.5)},
        "range": lambda a: a | {"p": np.full((5, 15), 1.5)},
    }
    for case, fn in cases.items():
        st = E.Stages(tmp_path / case); write_all(st, (target, fn))
        with pytest.raises(E.StageError):
            E.verify_coverage(st, rows, args)
    st = E.Stages(tmp_path / "dup_manifest"); write_all(st)
    with pytest.raises(E.StageError):
        E.verify_coverage(st, rows + [{"image_id": "img_0"}], args)


@needs_coreml
def test_coreml_batched_matches_single_and_uses_same_parity_input():
    import coremltools as ct
    from PIL import Image
    rng = np.random.default_rng(0)
    imgs = [Image.fromarray(rng.integers(90, 200, (227, 227, 3), dtype=np.uint8)) for _ in range(6)]
    arrays = np.stack([E.parity_array(im) for im in imgs])
    assert arrays.shape == (6, 224, 224, 3) and arrays.dtype == np.uint8
    for run in RUNS:
        model = A.load_checkpoint(REPO_ML / "models" / "checkpoints" / run / "best.pt")[0].eval()
        with torch.no_grad():
            ref = torch.softmax(model(E.parity_tensor(torch.from_numpy(arrays))), 1)[:, 1].numpy()
        for prec in E.PRECISIONS:
            ml = ct.models.MLModel(str(REPO_ML / "models" / "coreml" / f"{run}_{prec}.mlpackage"))
            key = ml.get_spec().description.predictedProbabilitiesName
            batched = E.coreml_predict_batch(ml, key, arrays)
            single = np.array([ml.predict({"image": Image.fromarray(a)})[key]["crack"] for a in arrays])
            assert np.max(np.abs(batched - single)) <= 1e-6, (run, prec)
            if prec == "fp32":
                assert np.max(np.abs(batched - ref)) <= 1e-3, (run, prec)   # same input, same preprocessing


# ---------------------------------------------------------------- end-to-end resume tests

@needs_models
@needs_coreml
def test_interrupted_run_resumes_to_identical_results(synthetic, tmp_path):
    full = run_eval(synthetic, tmp_path / "full")
    assert full.returncode == 0, full.stdout[-2000:] + full.stderr[-2000:]

    resumed_dir = tmp_path / "resumed"
    first = run_eval(synthetic, resumed_dir, {"AEGIS_EVAL_STOP_AFTER_BATCHES": "3"})
    assert first.returncode == 75, first.stdout[-2000:] + first.stderr[-2000:]
    assert not (resumed_dir / "predictions.npz").exists()               # no falsely complete output
    assert not (resumed_dir / "stages" / f"pred_{RUNS[0]}.done.json").exists()
    assert json.loads((resumed_dir / "partial" / f"pred_{RUNS[0]}.meta.json").read_text())["n_done"] == 12

    second = run_eval(synthetic, resumed_dir)
    assert second.returncode == 0, second.stdout[-2000:] + second.stderr[-2000:]
    assert f"[pred_{RUNS[0]}] resuming from 12/32" in second.stdout

    a, b = np.load(tmp_path / "full" / "predictions.npz"), np.load(resumed_dir / "predictions.npz")
    assert list(a["image_id"]) == list(b["image_id"]) and list(a["variants"]) == EXPECTED_VARIANTS
    for r in RUNS:
        assert a[f"p_{r}"].shape == (32, 15)
        assert np.max(np.abs(a[f"p_{r}"] - b[f"p_{r}"])) <= 1e-5, r
    pa, pb = (json.loads((d / "coreml_parity.json").read_text()) for d in (tmp_path / "full", resumed_dir))
    assert sorted(pa) == sorted(f"{r}_{p}" for r in RUNS for p in E.PRECISIONS)    # separate fp32/fp16 entries
    for k in pa:
        assert abs(pa[k]["max_abs_diff"] - pb[k]["max_abs_diff"]) <= 1e-5
    info = json.loads((resumed_dir / "run_info.json").read_text())
    assert info["fingerprint"]["split"] == "val" and info["fingerprint"]["n_rows"] == 32
    assert info["forward_batch_sizes_used"][f"pred_{RUNS[0]}"] == [64]     # configured chunk size; never reduced (no OOM)

    # A third run reuses every completed stage without recomputation.
    third = run_eval(synthetic, resumed_dir)
    assert third.returncode == 0 and "resuming" not in third.stdout and "complete — reusing" in third.stdout

    # Crash between output and marker: the marker is missing, so the stage is regenerated, not trusted.
    marker = resumed_dir / "stages" / f"pred_{RUNS[1]}.done.json"
    marker.unlink()
    fourth = run_eval(synthetic, resumed_dir)
    assert fourth.returncode == 0, fourth.stdout[-2000:] + fourth.stderr[-2000:]
    assert f"[pred_{RUNS[1]}] complete — reusing" not in fourth.stdout and marker.exists()
    c = np.load(resumed_dir / "predictions.npz")
    assert np.max(np.abs(a[f"p_{RUNS[1]}"] - c[f"p_{RUNS[1]}"])) <= 1e-5


@needs_models
def test_partial_results_from_a_different_configuration_are_refused(synthetic, tmp_path):
    out = tmp_path / "mismatch"
    first = run_eval(synthetic, out, {"AEGIS_EVAL_STOP_AFTER_BATCHES": "1"})
    assert first.returncode == 75
    meta_path = out / "partial" / f"pred_{RUNS[0]}.meta.json"
    for field, value in (("variants", ["base"]), ("checkpoint_sha256", "0" * 64), ("eval_version", "other")):
        meta = json.loads(meta_path.read_text())
        original = meta["fingerprint"][field]
        meta["fingerprint"][field] = value
        meta_path.write_text(json.dumps(meta))
        r = run_eval(synthetic, out)
        assert r.returncode != 0 and "different configuration" in (r.stdout + r.stderr), field
        meta["fingerprint"][field] = original
        meta_path.write_text(json.dumps(meta))
    # Partial data that no longer matches its metadata hash is also refused.
    np.savez(out / "partial" / f"pred_{RUNS[0]}.npz", p=np.zeros((4, 15)), n_done=np.array(4))
    r = run_eval(synthetic, out)
    assert r.returncode != 0 and "does not match its metadata" in (r.stdout + r.stderr)
