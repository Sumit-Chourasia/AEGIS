"""Step 3: investigate whether source-photo relationships can be reconstructed.

Read-only analysis over features.npz. Writes <working_dir>/neighbours.npz (kNN tables
reused by grouping and label-noise steps) and ml/reports/phase1/source_investigation.json.

Tests:
  A. Filename sequence  - are consecutively numbered files more similar than random pairs?
  B. Near duplicates    - pHash Hamming and embedding-cosine nearest-neighbour distributions.
  C. Tile adjacency     - does one crop's border continue into another crop's opposite border
                          as smoothly as adjacent pixel columns inside a single crop?
"""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MANIFEST_DIR, REPORT_DIR, load_config, working_dir  # noqa: E402

K = 20


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def knn_cosine(emb: np.ndarray, k: int):
    x = torch.from_numpy(emb).to(device())
    sims, idx = [], []
    for s in range(0, len(x), 2048):
        sim = x[s:s + 2048] @ x.T
        sim[torch.arange(sim.shape[0]), torch.arange(s, s + sim.shape[0])] = -2  # exclude self
        v, i = sim.topk(k, dim=1)
        sims.append(v.cpu().numpy()); idx.append(i.cpu().numpy())
    return np.concatenate(sims), np.concatenate(idx)


def knn_hamming(h: np.ndarray, k: int):
    bits = np.unpackbits(h.view(np.uint8).reshape(-1, 8), axis=1).astype(np.float32)  # (N,64)
    x = torch.from_numpy(bits).to(device())
    d_all, i_all = [], []
    for s in range(0, len(x), 2048):
        a = x[s:s + 2048]
        # Hamming = popcount(a xor b) = |a| + |b| - 2 a.b for 0/1 vectors
        d = a.sum(1, keepdim=True) + x.sum(1)[None] - 2 * (a @ x.T)
        d[torch.arange(d.shape[0]), torch.arange(s, s + d.shape[0])] = 999
        v, i = d.topk(k, dim=1, largest=False)
        d_all.append(v.round().cpu().numpy().astype(np.int16)); i_all.append(i.cpu().numpy())
    return np.concatenate(d_all), np.concatenate(i_all)


def edge_match(edges: np.ndarray, inner: np.ndarray, side_a: int, side_b: int, inner_a: int):
    """Best match of side_a of every image against side_b of every other image (grey RMS difference)."""
    grey = lambda e: e.astype(np.float32).mean(-1)  # noqa: E731
    a = torch.from_numpy(grey(edges[:, side_a])).to(device())
    b = torch.from_numpy(grey(edges[:, side_b])).to(device())
    # Natural within-image step: border vs. one pixel inside the same border.
    within = np.sqrt(((grey(edges[:, side_a]) - grey(inner[:, inner_a])) ** 2).mean(1))
    best, second, best_idx = [], [], []
    for s in range(0, len(a), 1024):
        d = torch.cdist(a[s:s + 1024], b, compute_mode="use_mm_for_euclid_dist") / a.shape[1] ** 0.5
        d[torch.arange(d.shape[0]), torch.arange(s, s + d.shape[0])] = 1e9
        v, i = d.topk(2, dim=1, largest=False)
        best.append(v[:, 0].cpu().numpy()); second.append(v[:, 1].cpu().numpy()); best_idx.append(i[:, 0].cpu().numpy())
    return np.concatenate(best), np.concatenate(second), np.concatenate(best_idx), within


def pct(x, qs=(1, 5, 25, 50, 75, 95, 99)):
    return {f"p{q}": round(float(np.percentile(x, q)), 4) for q in qs}


def main() -> None:
    cfg = load_config()
    wd = working_dir(cfg)
    f = np.load(wd / "features.npz")
    ids = f["image_id"]
    with (MANIFEST_DIR / "file_index.csv").open() as fh:
        canon = {r["image_id"]: r for r in csv.DictReader(fh) if r["is_canonical"] == "1"}
    labels = np.array([canon[i]["label"] for i in ids])
    rng = np.random.default_rng(cfg["seed"])
    report = {}

    # B. nearest neighbours
    cos, cos_idx = knn_cosine(f["embedding"], K)
    ham, ham_idx = knn_hamming(f["phash"], K)
    np.savez(wd / "neighbours.npz", cos=cos, cos_idx=cos_idx, ham=ham, ham_idx=ham_idx)
    emb = torch.from_numpy(f["embedding"]).to(device())
    ra, rb = rng.integers(0, len(ids), 20000), rng.integers(0, len(ids), 20000)
    rand_cos = (emb[ra] * emb[rb]).sum(1).cpu().numpy()
    report["nearest_neighbour"] = {
        "embedding_top1_cosine": pct(cos[:, 0]),
        "embedding_random_pair_cosine": pct(rand_cos),
        "phash_top1_hamming_hist": {str(d): int((ham[:, 0] == d).sum()) for d in range(0, 21)},
        "phash_top1_hamming_gt20": int((ham[:, 0] > 20).sum()),
        "top1_same_label_fraction_embedding": round(float((labels[cos_idx[:, 0]] == labels).mean()), 4),
    }

    # A. filename sequence
    seq = {}
    for cls in ("Negative", "Positive"):
        for suffix in ("", "_1"):
            pat = re.compile(rf"^{cls}/(\d+){re.escape(suffix)}\.jpg$")
            items = sorted((int(m.group(1)), j) for j, i in enumerate(ids)
                           if (m := pat.match(canon[i]["relative_path"])))
            if len(items) < 100:
                continue
            order = np.array([j for _, j in items])
            lag_cos = {}
            for lag in (1, 2, 5, 10, 50, 500):
                lag_cos[str(lag)] = round(float((emb[order[:-lag]] * emb[order[lag:]]).sum(1).mean().cpu()), 4)
            seq[f"{cls}{suffix or '_plain'}"] = {"n": len(order), "mean_cosine_by_index_lag": lag_cos}
    report["filename_sequence"] = seq
    report["random_pair_mean_cosine"] = round(float(rand_cos.mean()), 4)

    # C. tile adjacency (right->left and bottom->top)
    adj = {}
    for name, sa, sb, ia in (("right_to_left", 3, 2, 3), ("bottom_to_top", 1, 0, 1)):
        best, second, bidx, within = edge_match(f["edges"], f["inner"], sa, sb, ia)
        ratio = best / np.maximum(within, 1e-3)
        adj[name] = {
            "within_image_step_rms": pct(within),
            "best_cross_image_rms": pct(best),
            "best_over_within_ratio": pct(ratio),
            "best_over_second_ratio": pct(best / np.maximum(second, 1e-3)),
            "n_best_le_1.5x_within": int((ratio <= 1.5).sum()),
            "n_best_le_1.0x_within": int((ratio <= 1.0).sum()),
        }
        np.savez(wd / f"adjacency_{name}.npz", best=best, second=second, best_idx=bidx, within=within)
    report["tile_adjacency"] = adj

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "source_investigation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
