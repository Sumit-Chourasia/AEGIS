"""Step 2: compute per-image features used for similarity grouping and label-noise flags.

For every canonical image in file_index.csv (ordered as in the index) stores in
<working_dir>/features.npz:
  image_id   (N,)        content ids
  phash      (N,) uint64 64-bit DCT perceptual hash
  dhash      (N,) uint64 64-bit difference hash
  embedding  (N, 2048)   L2-normalised ImageNet ResNet-50 penultimate features
                         (frozen pretrained network; no training is performed)
  edges      (N, 4, 227, 3) uint8 border pixels: top row, bottom row, left col, right col
  inner      (N, 4, 227, 3) uint8 pixels one step inside each border (for continuity tests)
  rgb_mean / rgb_std (N, 3) colour statistics
"""
import csv
import sys
from pathlib import Path

import imagehash
import numpy as np
import torch
from PIL import Image
from torchvision.models import ResNet50_Weights, resnet50

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MANIFEST_DIR, load_config, raw_dir, working_dir  # noqa: E402


def hash_to_int(h: imagehash.ImageHash) -> int:
    return int("".join("1" if b else "0" for b in h.hash.flatten()), 2)


def build_model(device):
    """Frozen ImageNet ResNet-50 with the classifier removed, plus its preprocessing."""
    weights = ResNet50_Weights.IMAGENET1K_V2
    model = resnet50(weights=weights)
    model.fc = torch.nn.Identity()
    return model.eval().to(device), weights.transforms()  # resize 232 -> centre-crop 224 -> normalise


def main() -> None:
    cfg = load_config()
    root = raw_dir(cfg)
    with (MANIFEST_DIR / "file_index.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["is_canonical"] == "1"]

    torch.manual_seed(cfg["seed"])
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, preprocess = build_model(device)

    n = len(rows)
    phash = np.zeros(n, dtype=np.uint64)
    dhash = np.zeros(n, dtype=np.uint64)
    edges = np.zeros((n, 4, 227, 3), dtype=np.uint8)
    inner = np.zeros((n, 4, 227, 3), dtype=np.uint8)
    rgb_mean = np.zeros((n, 3), dtype=np.float32)
    rgb_std = np.zeros((n, 3), dtype=np.float32)
    embedding = np.zeros((n, 2048), dtype=np.float32)

    bs = cfg["features"]["batch_size"]
    for start in range(0, n, bs):
        batch = []
        for i in range(start, min(start + bs, n)):
            img = Image.open(root / rows[i]["relative_path"]).convert("RGB")
            a = np.asarray(img)
            if a.shape != (227, 227, 3):
                sys.exit(f"Unexpected shape {a.shape} for {rows[i]['relative_path']}")
            phash[i] = hash_to_int(imagehash.phash(img))
            dhash[i] = hash_to_int(imagehash.dhash(img))
            edges[i] = [a[0], a[-1], a[:, 0], a[:, -1]]
            inner[i] = [a[1], a[-2], a[:, 1], a[:, -2]]
            rgb_mean[i] = a.reshape(-1, 3).mean(0)
            rgb_std[i] = a.reshape(-1, 3).std(0)
            batch.append(preprocess(img))
        with torch.no_grad():
            feats = model(torch.stack(batch).to(device))
            feats = torch.nn.functional.normalize(feats, dim=1)
        embedding[start:start + len(batch)] = feats.cpu().numpy()
        if (start // bs) % 50 == 0:
            print(f"{start + len(batch)}/{n}", flush=True)

    out = working_dir(cfg) / "features.npz"
    np.savez(out, image_id=np.array([r["image_id"] for r in rows]), phash=phash, dhash=dhash,
             embedding=embedding, edges=edges, inner=inner, rgb_mean=rgb_mean, rgb_std=rgb_std)
    print(f"Saved {n} feature rows -> {out}")


if __name__ == "__main__":
    main()
