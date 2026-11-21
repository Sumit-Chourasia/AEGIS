"""Shared configuration and path helpers for the dataset preparation scripts."""
import os
from pathlib import Path

import yaml

REPO_ML = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ML / "datasets" / "config" / "phase1.yaml"
# Output locations can be redirected (used by the reproducibility tests).
MANIFEST_DIR = Path(os.environ.get("AEGIS_MANIFEST_DIR", REPO_ML / "datasets" / "manifests"))
REPORT_DIR = Path(os.environ.get("AEGIS_REPORT_DIR", REPO_ML / "reports" / "phase1"))


def load_config(path: Path = CONFIG_PATH) -> dict:
    with path.open() as f:
        return yaml.safe_load(f)


def data_root() -> Path:
    return Path(os.environ.get("AEGIS_DATA_ROOT", Path.home() / "AEGIS_data")).expanduser()


def raw_dir(cfg: dict) -> Path:
    return data_root() / cfg["raw_dir"]


def working_dir(cfg: dict) -> Path:
    path = data_root() / cfg["working_dir"]
    path.mkdir(parents=True, exist_ok=True)
    return path
