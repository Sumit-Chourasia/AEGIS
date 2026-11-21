"""Phase 1 dataset preparation tests.

Data-dependent tests are skipped (with a reason) when the external dataset is absent.
Run: .venv/bin/python -I -m pytest ml/tests -v
"""
import csv
import filecmp
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from common import MANIFEST_DIR, REPORT_DIR, REPO_ML, load_config, raw_dir, working_dir

CFG = load_config()
RAW = raw_dir(CFG)
PREP = REPO_ML / "preprocessing"
needs_data = pytest.mark.skipif(not RAW.is_dir(), reason=f"raw dataset not found at {RAW}")


def read(name):
    with (MANIFEST_DIR / name).open() as fh:
        return list(csv.DictReader(fh))


@pytest.fixture(scope="module")
def manifest():
    return read("split_manifest.csv")


@pytest.fixture(scope="module")
def split_of(manifest):
    return {r["image_id"]: r["split"] for r in manifest}


def test_every_image_in_exactly_one_split(manifest):
    ids = [r["image_id"] for r in manifest]
    assert len(ids) == len(set(ids))
    assert {r["split"] for r in manifest} == {"train", "val", "test"}
    assert len({r["relative_path"] for r in manifest}) == len(manifest)


def test_working_set_has_no_exact_duplicates(manifest):
    sha = {r["file_id"]: r["sha256"] for r in read("file_index.csv")}
    digests = [sha[r["file_id"]] for r in manifest]
    assert len(digests) == len(set(digests))


def test_excluded_duplicates_map_to_one_working_image(manifest):
    in_manifest = {r["file_id"] for r in manifest}
    excluded = read("excluded_files.csv")
    assert excluded, "expected exact duplicates to be recorded"
    for r in excluded:
        assert r["reason"] == "exact_duplicate"
        assert r["duplicate_of"] in in_manifest
        assert r["file_id"] not in in_manifest
    assert len(excluded) + len(manifest) == len(read("file_index.csv"))


@pytest.mark.parametrize("column", ["verified_group", "scene_cluster"])
def test_no_group_crosses_splits(manifest, column):
    splits = defaultdict(set)
    for r in manifest:
        splits[r[column]].add(r["split"])
    crossing = [g for g, s in splits.items() if len(s) > 1]
    assert crossing == []


def test_no_verified_relation_crosses_splits(split_of):
    used = [r for r in read("relations.csv") if r["relation"] in ("transform_copy", "overlap_crop")]
    assert used, "expected verified relations"
    crossing = [(r["a"], r["b"]) for r in used if split_of[r["a"]] != split_of[r["b"]]]
    assert crossing == []


def test_class_balance_documented(manifest):
    stats = json.loads((REPORT_DIR / "split_stats.json").read_text())["split"]
    for s in ("train", "val", "test"):
        rows = [r for r in manifest if r["split"] == s]
        assert stats[s]["images"] == len(rows)
        assert stats[s]["crack"] == sum(r["label"] == "crack" for r in rows)
        assert stats[s]["no_crack"] == sum(r["label"] == "no_crack" for r in rows)


def test_labels_match_source_folders(manifest):
    """Labels are never changed: each label equals the mapping of its source folder."""
    for r in manifest:
        assert r["label"] == CFG["class_map"][r["relative_path"].split("/")[0]]


def test_uncertain_labels_are_recorded_separately(manifest):
    labels = {r["image_id"]: r["label"] for r in manifest}
    for r in read("uncertain_labels.csv"):
        assert r["given_label"] == labels[r["image_id"]]


@needs_data
def test_all_manifest_paths_resolve_to_indexed_content(manifest):
    sha = {r["file_id"]: r["sha256"] for r in read("file_index.csv")}
    for r in manifest:
        p = RAW / r["relative_path"]
        assert p.is_file(), p
        assert hashlib.sha256(p.read_bytes()).hexdigest() == sha[r["file_id"]]


@needs_data
def test_original_dataset_untouched():
    from source_integrity import verify
    assert verify(RAW, REPO_ML / "datasets" / "source_fingerprint.csv")


@needs_data
def test_raw_dataset_is_read_only():
    assert not os.access(RAW / "Positive", os.W_OK)
    assert not os.access(RAW / "Negative", os.W_OK)


def run_step(script, tmp_manifests, tmp_reports):
    env = os.environ | {"AEGIS_MANIFEST_DIR": str(tmp_manifests), "AEGIS_REPORT_DIR": str(tmp_reports)}
    subprocess.run([sys.executable, "-I", str(PREP / script)], env=env, check=True, capture_output=True)


@needs_data
def test_index_is_reproducible(tmp_path):
    run_step("build_index.py", tmp_path, tmp_path)
    assert filecmp.cmp(tmp_path / "file_index.csv", MANIFEST_DIR / "file_index.csv", shallow=False)


@needs_data
def test_split_is_reproducible(tmp_path):
    for name in ("file_index.csv", "relations.csv"):
        shutil.copy(MANIFEST_DIR / name, tmp_path / name)
    run_step("group_and_split.py", tmp_path, tmp_path)
    for name in ("split_manifest.csv", "groups.csv", "excluded_files.csv"):
        assert filecmp.cmp(tmp_path / name, MANIFEST_DIR / name, shallow=False), name


@needs_data
def test_embeddings_reproducible_on_subset():
    """Recomputes frozen ResNet-50 features for a fixed subset and compares with the stored ones."""
    import torch
    from PIL import Image
    from compute_features import build_model

    f = np.load(working_dir(CFG) / "features.npz")
    paths = {r["image_id"]: r["relative_path"] for r in read("split_manifest.csv")}
    idx = np.random.default_rng(0).choice(len(f["image_id"]), 64, replace=False)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, preprocess = build_model(device)
    batch = torch.stack([preprocess(Image.open(RAW / paths[f["image_id"][i]]).convert("RGB")) for i in idx])
    with torch.no_grad():
        emb = torch.nn.functional.normalize(model(batch.to(device)), dim=1).cpu().numpy()
    assert np.abs(emb - f["embedding"][idx]).max() < 1e-3


# --- Added during migration to ~/Desktop/AEGIS (gaps found in review of the original 15 tests) ---

def test_excluded_duplicates_have_identical_content():
    sha = {r["file_id"]: r["sha256"] for r in read("file_index.csv")}
    for r in read("excluded_files.csv"):
        assert sha[r["file_id"]] == sha[r["duplicate_of"]], r["file_id"]


def test_relations_satisfy_configured_thresholds():
    g = CFG["grouping"]
    rel = read("relations.csv")
    copies = [r for r in rel if r["relation"] == "transform_copy"]
    overlaps = [r for r in rel if r["relation"] == "overlap_crop"]
    assert copies and overlaps
    for r in copies:
        assert int(r["phash_distance"]) <= g["phash_candidate_max"]
        assert float(r["mae"]) <= g["copy_max_mae"]
    for r in overlaps:
        assert float(r["ncc"]) >= g["overlap_min_ncc"]
        assert float(r["overlap_fraction"]) >= g["overlap_min_fraction"]
        if g["overlap_max_mae"] is not None:
            assert float(r["mae"]) <= g["overlap_max_mae"]


def test_label_review_summary_is_derivable_from_committed_results(manifest):
    review = REPO_ML / "datasets" / "review"
    with (review / "label_review_judgements.csv").open() as fh:
        judged = {r["review_id"]: r["observed"] for r in csv.DictReader(fh)}
    with (review / "label_review_results.csv").open() as fh:
        results = list(csv.DictReader(fh))
    labels = {r["image_id"]: r["label"] for r in manifest}
    rv = CFG["label_review"]
    assert len(results) == len(judged) == 2 * (rv["random_per_class"] + rv["flagged_per_class"])
    assert len({r["image_id"] for r in results}) == len(results)
    for r in results:
        assert r["observed"] == judged[r["review_id"]]
        assert r["given_label"] == labels[r["image_id"]]
        expected = "unclear" if r["observed"] == "unclear" else "agree" if r["observed"] == r["given_label"] else "disagree"
        assert r["outcome"] == expected
    summary = json.loads((REPORT_DIR / "label_review_summary.json").read_text())
    for sample in ("random", "top_flagged"):
        for label in ("crack", "no_crack"):
            items = [r for r in results if r["sample"] == sample and r["given_label"] == label]
            s = summary[f"{sample}/{label}"]
            assert s["n"] == len(items)
            assert s["disagree"] == sum(r["outcome"] == "disagree" for r in items)
            assert s["unclear"] == sum(r["outcome"] == "unclear" for r in items)


def test_every_reviewed_non_agreement_is_in_uncertain_register():
    with (REPO_ML / "datasets" / "review" / "label_review_results.csv").open() as fh:
        flagged = {r["image_id"]: r["outcome"] for r in csv.DictReader(fh) if r["outcome"] != "agree"}
    register = {r["image_id"]: r["status"] for r in read("uncertain_labels.csv")}
    for image_id, outcome in flagged.items():
        assert register.get(image_id) == f"reviewed_{outcome}", image_id
