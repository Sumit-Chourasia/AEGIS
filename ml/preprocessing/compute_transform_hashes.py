"""Step 2b: perceptual hashes of every canonical image under the 8 dihedral transforms.

Visual review in step 3 showed the data contains mirrored copies of crops (contrary to
the Kaggle description). Matching an image's identity pHash against the transformed
pHashes of all other images detects flipped / rotated / transposed copies.

Output: <working_dir>/transform_hashes.npz with
  image_id (N,), phash_t (N, 8) uint64, transform_names (8,)
Transform order: identity, flip_lr, flip_tb, rot90, rot180, rot270, transpose, transverse.
"""
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MANIFEST_DIR, load_config, raw_dir, working_dir  # noqa: E402

T = Image.Transpose
TRANSFORMS = [("identity", None), ("flip_lr", T.FLIP_LEFT_RIGHT), ("flip_tb", T.FLIP_TOP_BOTTOM),
              ("rot90", T.ROTATE_90), ("rot180", T.ROTATE_180), ("rot270", T.ROTATE_270),
              ("transpose", T.TRANSPOSE), ("transverse", T.TRANSVERSE)]


def hash_to_int(h) -> int:
    return int("".join("1" if b else "0" for b in h.hash.flatten()), 2)


def hashes(path: str) -> list:
    img = Image.open(path).convert("RGB")
    return [hash_to_int(imagehash.phash(img if t is None else img.transpose(t))) for _, t in TRANSFORMS]


def main() -> None:
    cfg = load_config()
    root = raw_dir(cfg)
    with (MANIFEST_DIR / "file_index.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["is_canonical"] == "1"]
    with Pool() as pool:
        out = pool.map(hashes, [str(root / r["relative_path"]) for r in rows], chunksize=256)
    feats = np.load(working_dir(cfg) / "features.npz")
    ids = np.array([r["image_id"] for r in rows])
    if not (ids == feats["image_id"]).all():
        sys.exit("Row order differs from features.npz")
    phash_t = np.array(out, dtype=np.uint64)
    if not (phash_t[:, 0] == feats["phash"]).all():
        sys.exit("Identity pHash differs from features.npz")
    np.savez(working_dir(cfg) / "transform_hashes.npz", image_id=ids, phash_t=phash_t,
             transform_names=np.array([n for n, _ in TRANSFORMS]))
    print(f"Saved {len(rows)} x 8 transform hashes")


if __name__ == "__main__":
    main()
