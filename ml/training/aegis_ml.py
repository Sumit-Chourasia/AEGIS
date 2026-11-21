"""Shared data, model and reproducibility utilities for AEGIS Phase 2.

Both architectures use the same manifests, preprocessing and augmentation so their
results are comparable. Only `train` rows are ever augmented. The test split is not
loadable through `make_loader` unless explicitly requested by the final test script.
"""
import csv
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

REPO_ML = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ML / "preprocessing"))
from common import load_config as load_phase1_config, raw_dir  # noqa: E402

# AEGIS_SPLIT_MANIFEST overrides the manifest for the synthetic smoke test only.
MANIFEST = Path(os.environ.get("AEGIS_SPLIT_MANIFEST", REPO_ML / "datasets" / "manifests" / "split_manifest.csv"))
UNCERTAIN = REPO_ML / "datasets" / "manifests" / "uncertain_labels.csv"
CLASSES = ("no_crack", "crack")          # index 1 = positive class (crack)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INPUT_SIZE = 224


def load_yaml(path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def read_manifest(split: str, allow_test: bool = False) -> list:
    if split == "test" and not allow_test:
        raise PermissionError("The test split is reserved for the final evaluation (final_test.py).")
    if split not in ("train", "val", "test"):
        raise ValueError(f"Unknown split {split!r}")
    with MANIFEST.open() as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    rows.sort(key=lambda r: r["image_id"])
    return rows


def uncertain_ids() -> set:
    with UNCERTAIN.open() as f:
        return {r["image_id"] for r in csv.DictReader(f)}


def eval_transform():
    """Deterministic preprocessing shared by evaluation and (later) Core ML export:
    resize the full 227x227 crop to 224x224 (no cropping), ImageNet normalisation."""
    return transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def train_transform(aug: dict):
    """Training-only augmentation. Flips/rotations reflect that cracks have no canonical
    orientation; photometric jitter and blur approximate field lighting and focus."""
    return transforms.Compose([
        transforms.RandomResizedCrop(INPUT_SIZE, scale=tuple(aug["crop_scale"]), ratio=(0.9, 1.1), antialias=True),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomApply([transforms.RandomRotation(aug["rotation_degrees"])], p=0.5),
        transforms.ColorJitter(brightness=aug["brightness"], contrast=aug["contrast"],
                               saturation=aug["saturation"], hue=aug["hue"]),
        transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, aug["blur_sigma_max"]))], p=aug["blur_p"]),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class CrackDataset(Dataset):
    def __init__(self, rows: list, transform, root: Path | None = None):
        self.rows = rows
        self.transform = transform
        self.root = root or raw_dir(load_phase1_config())
        self.labels = [CLASSES.index(r["label"]) for r in rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        img = Image.open(self.root / self.rows[i]["relative_path"]).convert("RGB")
        return self.transform(img), self.labels[i]


def _worker_init(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def make_loader(split: str, cfg: dict, train: bool, allow_test: bool = False) -> DataLoader:
    rows = read_manifest(split, allow_test=allow_test)
    ds = CrackDataset(rows, train_transform(cfg["augmentation"]) if train else eval_transform())
    g = torch.Generator()
    g.manual_seed(cfg["seed"])
    return DataLoader(ds, batch_size=cfg["batch_size"], shuffle=train, num_workers=cfg["num_workers"],
                      worker_init_fn=_worker_init, generator=g, persistent_workers=cfg["num_workers"] > 0,
                      drop_last=False)


def build_model(arch: str, pretrained: bool = True, dropout: float | None = None) -> torch.nn.Module:
    """ImageNet-pretrained backbone with a fresh 2-class head."""
    if arch == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None)
        if dropout is not None:
            m.classifier[2].p = dropout
        m.classifier[3] = torch.nn.Linear(m.classifier[3].in_features, len(CLASSES))
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        if dropout is not None:
            m.classifier[0].p = dropout
        m.classifier[1] = torch.nn.Linear(m.classifier[1].in_features, len(CLASSES))
    else:
        raise ValueError(f"Unknown architecture {arch}")
    return m


def load_checkpoint(path, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = build_model(ckpt["config"]["arch"], pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    return model.eval(), ckpt
