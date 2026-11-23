"""Phase 2 training-pipeline tests on SYNTHETIC data (no real dataset is read).

The synthetic manifest's test rows point to files that do not exist, so any attempt by
training/validation code to load the test split would crash the run.
Run: .venv/bin/python -I -m pytest ml/tests/test_phase2_training.py -v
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
from PIL import Image

REPO_ML = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ML / "training"))
import aegis_ml as A  # noqa: E402

RAW_SUBDIR = Path("raw/kaggle_archive/archive")


def make_synthetic_dataset(root: Path, n_per_class_split: int = 8) -> Path:
    """Grey noise for no_crack; noise plus a dark line for crack. Returns the manifest path."""
    rng = np.random.default_rng(0)
    rows = []
    for split in ("train", "val", "test"):
        for label, folder in (("crack", "Positive"), ("no_crack", "Negative")):
            for i in range(n_per_class_split):
                rel = f"{folder}/{split}_{i:03d}.jpg"
                if split != "test":   # test images deliberately absent
                    a = rng.normal(170, 8, (227, 227, 3)).clip(0, 255).astype(np.uint8)
                    if label == "crack":
                        a[100:106, :, :] = 40
                    path = root / RAW_SUBDIR / rel
                    path.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(a).save(path, quality=90)
                rows.append({"image_id": f"img_{split}_{label}_{i:03d}", "file_id": f"{split}_{label}_{i}",
                             "relative_path": rel, "label": label, "split": split,
                             "verified_group": "vg_0", "scene_cluster": "sc_0", "fold": "0"})
    manifest = root / "split_manifest.csv"
    with manifest.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    return manifest


def test_test_split_is_refused():
    with pytest.raises(PermissionError):
        A.read_manifest("test")
    cfg = A.load_yaml(REPO_ML / "training" / "configs" / "mobilenet_v3_large.yaml")
    with pytest.raises(PermissionError):
        A.make_loader("test", cfg, train=False)


def test_train_script_only_requests_train_and_val():
    src = (REPO_ML / "training" / "train.py").read_text()
    assert 'make_loader("train"' in src and 'make_loader("val"' in src
    assert '"test"' not in src and "allow_test" not in src


def test_configs_identical_except_architecture():
    a = A.load_yaml(REPO_ML / "training" / "configs" / "mobilenet_v3_large.yaml")
    b = A.load_yaml(REPO_ML / "training" / "configs" / "efficientnet_b0.yaml")
    for key in ("arch", "name"):
        a.pop(key); b.pop(key)
    assert a == b


def test_eval_transform_is_deterministic_and_resizes_whole_crop():
    img = Image.fromarray(np.random.default_rng(1).integers(0, 255, (227, 227, 3), dtype=np.uint8))
    t = A.eval_transform()
    x1, x2 = t(img), t(img)
    assert x1.shape == (3, 224, 224) and torch.equal(x1, x2)


@pytest.mark.parametrize("arch", ["mobilenet_v3_large", "efficientnet_b0"])
def test_end_to_end_smoke_run(tmp_path, arch):
    manifest = make_synthetic_dataset(tmp_path / "data")
    cfg_path = REPO_ML / "training" / "configs" / f"{arch}.yaml"
    cfg = A.load_yaml(cfg_path)
    cfg["num_workers"] = 2          # exercise worker processes as in the real run
    cfg["batch_size"] = 8
    small_cfg = tmp_path / "cfg.yaml"
    import yaml
    small_cfg.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "run"
    env = os.environ | {"AEGIS_DATA_ROOT": str(tmp_path / "data"), "AEGIS_SPLIT_MANIFEST": str(manifest)}
    r = subprocess.run([sys.executable, "-I", str(REPO_ML / "training" / "train.py"), str(small_cfg),
                        "--max-epochs", "2", "--out", str(out)], env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    hist = json.loads((out / "history.json").read_text())
    assert hist["completed"] and len(hist["history"]) == 2
    assert hist["provenance"]["smoke_test"] is True
    for f in ("best.pt", "last.pt", "train.log", "config.yaml"):
        assert (out / f).is_file(), f
    model, ckpt = A.load_checkpoint(out / "best.pt")
    assert ckpt["classes"] == A.CLASSES
    assert model(torch.zeros(1, 3, 224, 224)).shape == (1, 2)
    for rec in hist["history"]:
        assert rec["val"]["n"] == 16 and rec["train"]["n"] == 16   # only train/val rows were used


# --- Regression: run_phase2_training.sh argument parsing (2026-11-23) ---
# zsh does not word-split "${@:-a b}", so the default architectures were joined into the
# single config path "configs/mobilenet_v3_large efficientnet_b0.yaml".
RUN_SCRIPT = REPO_ML / "training" / "run_phase2_training.sh"


def resolve(*args):
    return subprocess.run(["zsh", str(RUN_SCRIPT), "--resolve-only", *args], capture_output=True, text=True, timeout=60)


def test_run_script_default_resolves_two_separate_configs():
    r = resolve()
    assert r.returncode == 0, r.stdout + r.stderr
    lines = r.stdout.split()
    assert lines == ["ml/training/configs/mobilenet_v3_large.yaml", "ml/training/configs/efficientnet_b0.yaml"]
    for line in lines:
        assert " " not in line and (REPO_ML.parent / line).is_file()


@pytest.mark.parametrize("args", [["mobilenet_v3_large"], ["efficientnet_b0"], ["mobilenet_v3_large", "efficientnet_b0"]])
def test_run_script_explicit_architectures_resolve_independently(args):
    r = resolve(*args)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.split() == [f"ml/training/configs/{a}.yaml" for a in args]


def test_run_script_rejects_unknown_architecture_before_preflight():
    r = resolve("resnet_does_not_exist")
    assert r.returncode == 2 and "Unknown architecture" in r.stdout


# --- Phase 2 evaluation guards ---
EVAL = REPO_ML / "evaluation"


def test_only_final_test_may_open_the_test_split():
    users = [p.name for p in list(EVAL.glob("*.py")) + list((REPO_ML / "training").glob("*.py"))
             + list((REPO_ML / "export").glob("*.py")) if "allow_test=True" in p.read_text()]
    assert users == ["final_test.py"]


def test_final_test_refuses_without_committed_selection():
    if (REPO_ML / "reports" / "phase2" / "selection.json").exists():
        pytest.skip("selection already recorded")
    r = subprocess.run([sys.executable, "-I", str(EVAL / "final_test.py")], capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "selection" in (r.stdout + r.stderr)
