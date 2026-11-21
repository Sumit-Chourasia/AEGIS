"""Step 5: build leakage-aware groups and the train/val/test split manifests.

Level 1 - verified groups: connected components over pixel-verified relations
          (exact duplicates are already collapsed; transform_copy + overlap_crop edges).
          Tile-adjacency candidates are NOT used (visual review: coincidental matches).
Level 2 - scene clusters: k-means over verified groups (size-weighted group means of
          appearance features). Each verified group lies entirely inside one cluster.
          This is a proxy for "same source photo" relationships that cannot be verified
          at pixel level (non-overlapping crops of one photo).
Split   - StratifiedGroupKFold over scene clusters into `n_folds` folds; folds are
          assigned to test / val / train to approximate the configured ratios, stratified
          by label.

Outputs (ml/datasets/manifests/):
  split_manifest.csv   one row per working-set image (canonical files only)
  excluded_files.csv   exact-duplicate files left out of the working set
  groups.csv           verified group -> scene cluster -> split
and ml/reports/phase1/split_stats.json.
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MANIFEST_DIR, REPORT_DIR, load_config, working_dir  # noqa: E402

GROUPING_RELATIONS = {"transform_copy", "overlap_crop"}


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def scene_features(f, seed: int, pca_dims: int, colour_weight: float) -> np.ndarray:
    emb = PCA(n_components=pca_dims, random_state=seed).fit_transform(f["embedding"])
    emb /= emb.std(0).mean()
    colour = np.concatenate([f["rgb_mean"], f["rgb_std"]], 1)
    colour = (colour - colour.mean(0)) / colour.std(0)
    return np.concatenate([emb, colour_weight * colour], 1).astype(np.float64)


def cluster_groups(x: np.ndarray, group_idx: np.ndarray, n_groups: int, k: int, seed: int) -> np.ndarray:
    """Size-weighted k-means on verified-group mean features; returns cluster id per image."""
    sums = np.zeros((n_groups, x.shape[1])); sizes = np.bincount(group_idx, minlength=n_groups)
    np.add.at(sums, group_idx, x)
    centres = sums / sizes[:, None]
    km = KMeans(n_clusters=k, n_init=4, random_state=seed).fit(centres, sample_weight=sizes)
    return km.labels_[group_idx]


def co_cluster_rate(cluster: np.ndarray, pairs: np.ndarray) -> float:
    return float((cluster[pairs[:, 0]] == cluster[pairs[:, 1]]).mean())


def main() -> None:
    cfg = load_config()
    sc = cfg["scene_clustering"]
    sp = cfg["split"]
    seed = cfg["seed"]
    wd = working_dir(cfg)
    with (MANIFEST_DIR / "file_index.csv").open() as fh:
        all_rows = list(csv.DictReader(fh))
    rows = [r for r in all_rows if r["is_canonical"] == "1"]
    f = np.load(wd / "features.npz")
    ids = f["image_id"].tolist()
    if [r["image_id"] for r in rows] != ids:
        sys.exit("Row order mismatch between file_index and features")
    pos = {i: k for k, i in enumerate(ids)}
    labels = np.array([r["label"] for r in rows])

    # Level 1: verified groups
    uf = UnionFind(len(ids))
    edges = Counter()
    with (MANIFEST_DIR / "relations.csv").open() as fh:
        for r in csv.DictReader(fh):
            if r["relation"] in GROUPING_RELATIONS:
                uf.union(pos[r["a"]], pos[r["b"]])
                edges[r["relation"]] += 1
    roots = np.array([uf.find(k) for k in range(len(ids))])
    # Deterministic group ids: ordered by the smallest image_id in each group.
    members = defaultdict(list)
    for k, root in enumerate(roots):
        members[root].append(ids[k])
    ordered = sorted(members.values(), key=min)
    group_of = {}
    for g, m in enumerate(ordered):
        for i in m:
            group_of[i] = g
    group_idx = np.array([group_of[i] for i in ids])
    n_groups = len(ordered)

    # Proxy pairs for evaluating scene clustering: filename-adjacent positives
    # (shown in source_investigation.json to share source more often than random pairs),
    # excluding pairs already in the same verified group.
    num = lambda r: (r["relative_path"].endswith("_1.jpg"), int(Path(r["relative_path"]).stem.split("_")[0]))  # noqa: E731
    pos_rows = sorted((num(r), k) for k, r in enumerate(rows) if r["label"] == "crack")
    lag1 = np.array([(a[1], b[1]) for a, b in zip(pos_rows, pos_rows[1:]) if a[0][0] == b[0][0]
                     and b[0][1] - a[0][1] == 1 and group_idx[a[1]] != group_idx[b[1]]])
    rng = np.random.default_rng(seed)
    rand = rng.choice(np.where(labels == "crack")[0], size=(len(lag1), 2))

    evaluation = []
    chosen = None
    for k in sc["k_candidates"]:
        for cw in sc["colour_weight_candidates"]:
            x = scene_features(f, seed, sc["pca_dims"], cw)
            cl = cluster_groups(x, group_idx, n_groups, k, seed)
            e = {"k": k, "colour_weight": cw, "lag1_co_cluster": round(co_cluster_rate(cl, lag1), 4),
                 "random_co_cluster": round(co_cluster_rate(cl, rand), 4),
                 "largest_cluster_images": int(np.bincount(cl).max())}
            e["lift"] = round(e["lag1_co_cluster"] / max(e["random_co_cluster"], 1e-6), 2)
            evaluation.append(e)
            print(e, flush=True)
            if k == sc["k"] and cw == sc["colour_weight"]:
                chosen = cl
    if chosen is None:
        sys.exit("Configured k / colour_weight must be among the candidates")
    cluster = chosen

    # Split over scene clusters
    n_folds = sp["n_folds"]
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.empty(len(ids), dtype=int)
    for fi, (_, test_idx) in enumerate(sgkf.split(np.zeros(len(ids)), labels, groups=cluster)):
        fold[test_idx] = fi
    n_test = round(sp["ratios"]["test"] * n_folds)
    n_val = round(sp["ratios"]["val"] * n_folds)
    split_of_fold = {fi: "test" if fi < n_test else "val" if fi < n_test + n_val else "train" for fi in range(n_folds)}
    split = np.array([split_of_fold[x] for x in fold])

    # Manifests
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    out_rows = []
    for k, r in enumerate(rows):
        out_rows.append({"image_id": r["image_id"], "file_id": r["file_id"], "relative_path": r["relative_path"],
                         "label": r["label"], "split": split[k], "verified_group": f"vg_{group_idx[k]:05d}",
                         "scene_cluster": f"sc_{cluster[k]:04d}", "fold": int(fold[k])})
    out_rows.sort(key=lambda r: r["image_id"])
    with (MANIFEST_DIR / "split_manifest.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        w.writeheader(); w.writerows(out_rows)
    with (MANIFEST_DIR / "excluded_files.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file_id", "relative_path", "label", "reason", "duplicate_of"])
        w.writeheader()
        for r in all_rows:
            if r["is_canonical"] == "0":
                w.writerow({"file_id": r["file_id"], "relative_path": r["relative_path"], "label": r["label"],
                            "reason": "exact_duplicate", "duplicate_of": r["duplicate_of"]})
    grp = {}
    for r in out_rows:
        g = grp.setdefault(r["verified_group"], {"verified_group": r["verified_group"], "scene_cluster": r["scene_cluster"],
                                                  "split": r["split"], "n_images": 0, "n_crack": 0, "n_no_crack": 0})
        g["n_images"] += 1
        g["n_crack" if r["label"] == "crack" else "n_no_crack"] += 1
    with (MANIFEST_DIR / "groups.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(next(iter(grp.values()))))
        w.writeheader(); w.writerows(sorted(grp.values(), key=lambda g: g["verified_group"]))

    # Stats
    gsize = np.bincount(group_idx)
    stats = {
        "working_images": len(ids),
        "excluded_exact_duplicate_files": sum(r["is_canonical"] == "0" for r in all_rows),
        "grouping_edges": dict(edges),
        "verified_groups": {"count": n_groups, "singletons": int((gsize == 1).sum()),
                            "images_in_multi_member_groups": int(gsize[gsize > 1].sum()),
                            "largest": int(gsize.max()),
                            "size_histogram": {str(s): int((gsize == s).sum()) for s in range(1, 11)} | {">10": int((gsize > 10).sum())},
                            "mixed_label_groups": int(sum(len({labels[pos[i]] for i in m}) > 1 for m in ordered))},
        "scene_clustering": {"chosen": {"k": sc["k"], "colour_weight": sc["colour_weight"]}, "evaluation": evaluation,
                             "proxy_pairs": int(len(lag1))},
        "split": {s: {"images": int((split == s).sum()),
                      "crack": int(((split == s) & (labels == "crack")).sum()),
                      "no_crack": int(((split == s) & (labels == "no_crack")).sum()),
                      "fraction": round(float((split == s).mean()), 4),
                      "crack_fraction": round(float((labels[split == s] == "crack").mean()), 4),
                      "scene_clusters": int(len(set(cluster[split == s]))),
                      "verified_groups": int(len(set(group_idx[split == s])))}
                  for s in ("train", "val", "test")},
    }
    (REPORT_DIR / "split_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "scene_clustering"}, indent=2))


if __name__ == "__main__":
    main()
