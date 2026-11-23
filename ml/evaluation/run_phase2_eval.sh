#!/bin/zsh
# Phase 2 evaluation — run from macOS Terminal (the Xcode agent cannot read the dataset).
#   ml/evaluation/run_phase2_eval.sh val    # validation evaluation (both models)
#   ml/evaluation/run_phase2_eval.sh test   # single-use test evaluation of the committed selection
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=".venv/bin/python"
RAW="${AEGIS_DATA_ROOT:-$HOME/AEGIS_data}/raw/kaggle_archive/archive"
STAGE="${1:-}"
[[ $STAGE == val || $STAGE == test ]] || { echo "usage: $0 val|test"; exit 2; }
git diff --quiet HEAD -- ml || { echo "Uncommitted changes under ml/; commit first."; exit 1; }
$PY -I ml/preprocessing/source_integrity.py verify "$RAW" ml/datasets/source_fingerprint.csv
if [[ $STAGE == val ]]; then
  [[ ! -e ml/reports/phase2/val/predictions.npz ]] || { echo "Validation predictions already exist."; exit 1; }
  caffeinate -i $PY -I -W ignore ml/evaluation/evaluate_val.py
else
  caffeinate -i $PY -I -W ignore ml/evaluation/final_test.py
fi
$PY -I ml/preprocessing/source_integrity.py verify "$RAW" ml/datasets/source_fingerprint.csv
echo "== $STAGE evaluation finished"
