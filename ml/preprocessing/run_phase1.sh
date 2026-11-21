#!/bin/zsh
# Reproduces the Phase 1 dataset preparation end to end. The raw dataset is only read.
# Usage: ml/preprocessing/run_phase1.sh   (from the repo root; AEGIS_DATA_ROOT optional)
# The blind label review (label_noise.py summarize) needs the reviewer's judgements file.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=".venv/bin/python -I"
RAW="${AEGIS_DATA_ROOT:-$HOME/AEGIS_data}/raw/kaggle_archive/archive"

$PY ml/preprocessing/source_integrity.py verify "$RAW" ml/datasets/source_fingerprint.csv
$PY ml/preprocessing/build_index.py
$PY ml/preprocessing/compute_features.py          # ~18 min on Apple M4 (MPS)
$PY ml/preprocessing/compute_transform_hashes.py
$PY ml/preprocessing/investigate_sources.py
$PY ml/preprocessing/detect_relations.py          # ~5 min
$PY ml/preprocessing/group_and_split.py
$PY ml/preprocessing/leakage_audit.py
$PY ml/preprocessing/label_noise.py prepare
$PY ml/preprocessing/label_noise.py summarize
$PY ml/preprocessing/dataset_report.py
$PY ml/preprocessing/source_integrity.py verify "$RAW" ml/datasets/source_fingerprint.csv
