#!/bin/zsh
# Phase 2 training — run from macOS Terminal (NOT from the Xcode agent, whose sandbox
# cannot read ~/AEGIS_data). Usage, from the repo root:
#     ml/training/run_phase2_training.sh            # both models, sequentially
#     ml/training/run_phase2_training.sh mobilenet_v3_large   # one model
#     ml/training/run_phase2_training.sh --resolve-only [arch ...]  # print config paths, then exit
# Reads the raw dataset read-only; all outputs go to ml/models/checkpoints/<run>/.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=".venv/bin/python"
RAW="${AEGIS_DATA_ROOT:-$HOME/AEGIS_data}/raw/kaggle_archive/archive"
RESOLVE_ONLY=0
if [[ ${1:-} == --resolve-only ]]; then RESOLVE_ONLY=1; shift; fi
# One array element per architecture. (zsh does not word-split "${@:-a b}", so a
# default written that way became the single element "a b".)
if (( $# > 0 )); then ARCHS=("$@"); else ARCHS=(mobilenet_v3_large efficientnet_b0); fi
for a in "${ARCHS[@]}"; do
  [[ -f ml/training/configs/$a.yaml ]] || { echo "Unknown architecture '$a': ml/training/configs/$a.yaml not found"; exit 2; }
done
if (( RESOLVE_ONLY )); then
  for a in "${ARCHS[@]}"; do echo "ml/training/configs/$a.yaml"; done
  exit 0
fi

echo "== Pre-flight checks"
[[ -x $PY ]] || { echo "Missing .venv — see PROJECT_STATUS.md"; exit 1; }
git diff --quiet HEAD -- ml/training ml/datasets || { echo "Uncommitted changes in ml/training or ml/datasets; commit first so runs are traceable."; exit 1; }
$PY -I -c "from PIL import Image; im=Image.open('$RAW/Positive/00001.jpg'); im.load(); print('dataset readable:', im.format, im.size)"
$PY -I -c "import torch; assert torch.backends.mps.is_available(), 'MPS unavailable'; print('MPS available, torch', torch.__version__)"
$PY -I ml/preprocessing/source_integrity.py verify "$RAW" ml/datasets/source_fingerprint.csv
PYTHONDONTWRITEBYTECODE=1 $PY -I -m pytest ml/tests -q -p no:cacheprovider
for a in $ARCHS; do
  name=$($PY -I -c "import yaml;print(yaml.safe_load(open('ml/training/configs/$a.yaml'))['name'])")
  [[ ! -e ml/models/checkpoints/$name ]] || { echo "ml/models/checkpoints/$name already exists — refusing to overwrite"; exit 1; }
done

for a in $ARCHS; do
  echo "== Training $a  ($(date '+%H:%M:%S'))"
  # caffeinate -i keeps the Mac awake for the duration of this command only.
  caffeinate -i $PY -I -W ignore::UserWarning ml/training/train.py ml/training/configs/$a.yaml
done

echo "== Post-run checks"
$PY -I ml/preprocessing/source_integrity.py verify "$RAW" ml/datasets/source_fingerprint.csv
$PY -I ml/training/verify_runs.py
