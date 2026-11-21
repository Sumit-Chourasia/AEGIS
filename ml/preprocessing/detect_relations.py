"""Step 4: detect verified relationships between images (candidate generation + pixel verification).

Relations (each verified at pixel level, thresholds in phase1.yaml -> grouping):
  transform_copy  same crop under identity / flip_lr / flip_tb / rot180 (any of the 8 dihedral
                  transforms is tested): pHash distance <= phash_candidate_max under that
                  transform AND grey-level MAE <= copy_max_mae after applying it.
  overlap_crop    shifted crops of the same surface: candidate = one of the top-k embedding
                  neighbours; translation estimated by phase correlation; verified when the
                  overlapping region covers >= overlap_min_fraction of the crop, its normalised
                  cross-correlation >= overlap_min_ncc and (optionally) its grey-level MAE <= overlap_max_mae.
                  (MAE alone is unreliable on near-featureless surfaces; NCC is contrast-invariant.)
  tile_adjacent   border-continuity match (edge RMS <= within-image step) whose pair is NOT
                  already a transform copy - reported for investigation only.

Outputs ml/datasets/manifests/relations.csv and ml/reports/phase1/relations_summary.json.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MANIFEST_DIR, REPORT_DIR, load_config, raw_dir, working_dir  # noqa: E402
from compute_transform_hashes import TRANSFORMS  # noqa: E402

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_grey(rows, root) -> np.ndarray:
    return np.stack([np.asarray(Image.open(root / r["relative_path"]).convert("L"), dtype=np.uint8) for r in rows])


def bits(h: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.unpackbits(h.view(np.uint8).reshape(-1, 8), axis=1).astype(np.float32)).to(DEV)


def transform_candidates(phash_t: np.ndarray, max_d: int):
    """(i, j, t, d) with hamming(phash_t[i,0], phash_t[j,t]) <= max_d, i != j."""
    a = bits(phash_t[:, 0].copy())
    out = []
    for t in range(phash_t.shape[1]):
        b = bits(phash_t[:, t].copy())
        for s in range(0, len(a), 2048):
            d = a[s:s + 2048].sum(1, keepdim=True) + b.sum(1)[None] - 2 * a[s:s + 2048] @ b.T
            d[torch.arange(d.shape[0]), torch.arange(s, s + d.shape[0])] = 999
            ii, jj = torch.nonzero(d <= max_d + 0.5, as_tuple=True)
            dd = d[ii, jj].round().int()
            for i, j, v in zip((ii + s).tolist(), jj.tolist(), dd.tolist()):
                out.append((i, j, t, v))
    return out


def apply_t(img: np.ndarray, t: int) -> np.ndarray:
    tr = TRANSFORMS[t][1]
    return img if tr is None else np.asarray(Image.fromarray(img).transpose(tr))


def phase_shifts(a: torch.Tensor, b: torch.Tensor):
    """Batched phase correlation; returns integer (dy, dx) such that a(y, x) ~ b(y - dy, x - dx)."""
    fa = torch.fft.fft2(a - a.mean((1, 2), keepdim=True))
    fb = torch.fft.fft2(b - b.mean((1, 2), keepdim=True))
    r = fa * fb.conj()
    r = torch.fft.ifft2(r / (r.abs() + 1e-6)).real
    n = a.shape[-1]
    flat = r.flatten(1).argmax(1)
    dy, dx = flat // n, flat % n
    dy = torch.where(dy > n // 2, dy - n, dy)
    dx = torch.where(dx > n // 2, dx - n, dx)
    return dy.cpu().numpy(), dx.cpu().numpy()


def overlap_stats(a: np.ndarray, b: np.ndarray, dy: int, dx: int):
    """Grey MAE, normalised cross-correlation and area fraction of the overlapping region."""
    n = a.shape[0]
    ay0, ay1 = max(dy, 0), n + min(dy, 0)
    ax0, ax1 = max(dx, 0), n + min(dx, 0)
    ov_a = a[ay0:ay1, ax0:ax1].astype(np.float32)
    ov_b = b[ay0 - dy:ay1 - dy, ax0 - dx:ax1 - dx].astype(np.float32)
    za, zb = ov_a - ov_a.mean(), ov_b - ov_b.mean()
    ncc = float((za * zb).sum() / (np.sqrt((za ** 2).sum() * (zb ** 2).sum()) + 1e-6))
    return float(np.abs(ov_a - ov_b).mean()), ncc, ov_a.size / (n * n)


def main() -> None:
    cfg = load_config()
    g = cfg["grouping"]
    wd = working_dir(cfg)
    with (MANIFEST_DIR / "file_index.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["is_canonical"] == "1"]
    th = np.load(wd / "transform_hashes.npz")
    nb = np.load(wd / "neighbours.npz")
    ids = th["image_id"]
    if [r["image_id"] for r in rows] != ids.tolist():
        sys.exit("Row order mismatch between file_index and features")
    grey = load_grey(rows, raw_dir(cfg))
    relations, summary = [], {}

    # --- transform copies
    cands = transform_candidates(th["phash_t"], g["phash_candidate_max"])
    seen, verified_pairs = set(), set()
    per_t = {n: 0 for n, _ in TRANSFORMS}
    for i, j, t, d in cands:
        key = (min(i, j), max(i, j), t)
        if key in seen:
            continue
        seen.add(key)
        mae = float(np.abs(grey[i].astype(np.int16) - apply_t(grey[j], t).astype(np.int16)).mean())
        if mae <= g["copy_max_mae"]:
            per_t[TRANSFORMS[t][0]] += 1
            verified_pairs.add((min(i, j), max(i, j)))
            relations.append({"a": ids[i], "b": ids[j], "relation": "transform_copy",
                              "detail": TRANSFORMS[t][0], "phash_distance": d, "mae": round(mae, 3),
                              "overlap_fraction": 1.0, "shift": "0,0"})
    summary["transform_copy"] = {"candidates_tested": len(seen), "verified_pairs_by_transform": per_t}

    # --- overlapping shifted crops among top-k embedding neighbours
    k = g["overlap_knn"]
    pairs = {(min(i, j), max(i, j)) for i in range(len(ids)) for j in nb["cos_idx"][i, :k].tolist()}
    pairs = sorted(pairs - verified_pairs)
    maes, nccs, fracs, kept = [], [], [], 0
    gt = torch.from_numpy(grey).float()
    for s in range(0, len(pairs), 512):
        chunk = pairs[s:s + 512]
        ia = [p[0] for p in chunk]; ib = [p[1] for p in chunk]
        dy, dx = phase_shifts(gt[ia].to(DEV), gt[ib].to(DEV))
        for (i, j), y, x in zip(chunk, dy.tolist(), dx.tolist()):
            mae, ncc, frac = overlap_stats(grey[i], grey[j], y, x)
            maes.append(mae); nccs.append(ncc); fracs.append(frac)
            mae_ok = g["overlap_max_mae"] is None or mae <= g["overlap_max_mae"]
            if frac >= g["overlap_min_fraction"] and ncc >= g["overlap_min_ncc"] and mae_ok:
                kept += 1
                relations.append({"a": ids[i], "b": ids[j], "relation": "overlap_crop", "detail": "",
                                  "phash_distance": "", "mae": round(mae, 3), "ncc": round(ncc, 4),
                                  "overlap_fraction": round(frac, 3), "shift": f"{y},{x}"})
    maes, nccs, fracs = np.array(maes), np.array(nccs), np.array(fracs)
    big = fracs >= g["overlap_min_fraction"]
    summary["overlap_crop"] = {
        "pairs_tested": len(pairs), "verified_pairs": kept,
        "mae_histogram_overlap_ge_min": {f"{lo}-{lo + 1}": int(((maes >= lo) & (maes < lo + 1) & big).sum()) for lo in range(0, 20)},
        "ncc_histogram_overlap_ge_min": {f"{lo / 20:.2f}": int(((nccs >= lo / 20) & (nccs < (lo + 1) / 20) & big).sum()) for lo in range(-4, 20)},
    }

    # --- tile adjacency after excluding transform copies
    copy_pairs = verified_pairs
    adj = {}
    for name in ("right_to_left", "bottom_to_top"):
        a = np.load(wd / f"adjacency_{name}.npz")
        ratio = a["best"] / np.maximum(a["within"], 1e-3)
        strong = np.where(ratio <= 1.0)[0]
        non_copy = [i for i in strong if (min(i, a["best_idx"][i]), max(i, a["best_idx"][i])) not in copy_pairs]
        adj[name] = {"best_le_within": int(len(strong)), "of_which_not_transform_copies": len(non_copy)}
        for i in non_copy:
            relations.append({"a": ids[i], "b": ids[a["best_idx"][i]], "relation": "tile_adjacent_candidate",
                              "detail": name, "phash_distance": "", "mae": round(float(a["best"][i]), 3),
                              "overlap_fraction": 0.0, "shift": ""})
    summary["tile_adjacency"] = adj

    with (MANIFEST_DIR / "relations.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["a", "b", "relation", "detail", "phash_distance", "mae", "ncc", "overlap_fraction", "shift"])
        w.writeheader(); w.writerows(relations)
    (REPORT_DIR / "relations_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
