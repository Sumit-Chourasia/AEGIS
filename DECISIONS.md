# AEGIS — Architectural Decisions

## D-001: v1 model is binary crack classification
The only dataset has folder labels (crack / no crack) on 227×227 concrete crops. Detection and segmentation are not supported and will not be simulated. Any spatial feedback comes from tiled classification and is labelled as such.

## D-002: Raw data lives outside the repository, read-only
Raw data: `~/AEGIS_data/raw/` (`chmod a-w`). Derived features: `~/AEGIS_data/working/`. The repo holds scripts, manifests, reports and (later) exported models. Integrity is enforced by the SHA-256 fingerprint and tests.

## D-003: Leakage-aware split over pixel-verified groups and scene clusters
Exact duplicates are excluded by manifest. Flipped/rotated copies and overlapping crops are pixel-verified and grouped. Groups are clustered (k-means, k=250) as a proxy for same-photo relationships, and the split is made over clusters. Residual same-surface leakage is acknowledged (DATASET_AUDIT.md §6).

## D-004: Labels are never edited
Suspected label errors are recorded in `uncertain_labels.csv`. Phase 2 will report metrics with and without them.

## D-005: Phase 1 migrated, not rebuilt (2026-11-21)
The Phase 1 implementation from `~/Developer/AEGIS` was copied unchanged after verification (fingerprint regenerated from the zip, outputs regenerated in place, tests reviewed and extended). The old repo is preserved untouched as a reference.

## D-006: Project configuration
iOS 17.0 minimum (SwiftData / Observation); iPhone and iPad only (visionOS and macOS removed); Swift 6 language mode; Swift Testing for unit tests, XCUITest for UI tests. The test targets declare a dependency on the app target in `project.xcproj` (`"dependencies": ["AEGIS"]`, `TEST_TARGET_NAME`) because the target templates do not add it.

## D-007: Python environment
uv-managed Python 3.12 in the repo-local `.venv` (git-ignored), pinned by `ml/requirements.lock.txt`. Training uses Apple MPS.

## D-008: Phase 2 training runs from macOS Terminal
The Xcode agent's sandbox cannot read `~/AEGIS_data` (reads hang; settings-based allowlists were ineffective and removed). The dataset stays outside the repo (D-002). Training and real-data evaluation run from Terminal via `ml/training/run_phase2_training.sh`; the agent verifies outputs that are saved inside the repo.

## D-009: No class weighting
The train split is 13,805 crack vs 13,082 no_crack (ratio 1.055), so loss weighting is not justified. Unweighted cross-entropy is used; per-class metrics are still reported.

## D-010: Test split locked during development
`read_manifest`/`make_loader` refuse the test split unless `allow_test=True`, which only the final test script may pass after the model and threshold are frozen on validation data. Tested with a synthetic manifest whose test files do not exist.

## D-011: Comparable experiments
Both architectures share the manifests, the preprocessing (resize the full 227×227 crop to 224×224, ImageNet normalisation), the augmentation (train only), the seed and the hyperparameters; only `arch`/`name` differ (enforced by a test). Early stopping and best-checkpoint selection use validation loss.

## D-012: Selected model — MobileNetV3-Large, FP32 Core ML, threshold 0.21 (2026-11-25)
Chosen on validation evidence only (`ml/evaluation/selection_config.yaml` → `ml/reports/phase2/selection.json`, reproducible via `select_model.py --check`). Threshold policy "robust F2": each threshold in 0.01–0.99 is scored by its worst F2 within ±0.05, the lowest maximally robust threshold is used (the exact F2 optimum sat on a single image's probability). EfficientNet-B0 was marginally better in-domain but numerically unstable out of distribution (huge logits, batch-size sensitivity, FP16 flips) and more confident on its errors; FP32 matches PyTorch decisions at every grid threshold, FP16 does not. Validation scores are not calibrated field probabilities; the threshold is an engineering operating point, not a certification. The contrast shortcut and label noise limit what validation can show.
