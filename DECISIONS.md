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
