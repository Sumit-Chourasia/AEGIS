"""Step 1: build the file index and the exact-duplicate-free working set.

Writes ml/datasets/manifests/file_index.csv with one row per source file:
  file_id        stable per-file id derived from class + filename (e.g. pos_10000_1)
  image_id       stable content id: "img_" + first 16 hex of SHA-256 (identical bytes -> same id)
  relative_path  path relative to the raw dataset root
  source_class   original folder label (Negative/Positive)
  label          mapped label (no_crack/crack)
  sha256         full content hash
  is_canonical   1 for the single file kept per image_id in the working set, else 0
  duplicate_of   file_id of the canonical file when is_canonical == 0

The raw files are only read. Exact duplicates are excluded from the working set by
manifest, never deleted.
"""
import csv
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MANIFEST_DIR, load_config, raw_dir  # noqa: E402

FIELDS = ["file_id", "image_id", "relative_path", "source_class", "label", "sha256", "is_canonical", "duplicate_of"]


def main() -> None:
    cfg = load_config()
    root = raw_dir(cfg)
    rows = []
    for source_class, label in cfg["class_map"].items():
        prefix = "pos" if label == "crack" else "neg"
        for p in sorted((root / source_class).glob("*.jpg")):
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            rows.append({
                "file_id": f"{prefix}_{p.stem}",
                "image_id": f"img_{digest[:16]}",
                "relative_path": p.relative_to(root).as_posix(),
                "source_class": source_class,
                "label": label,
                "sha256": digest,
            })
    by_hash = defaultdict(list)
    for r in rows:
        by_hash[r["sha256"]].append(r)
    for group in by_hash.values():
        if len({r["label"] for r in group}) > 1:
            sys.exit(f"Identical bytes with conflicting labels: {[r['file_id'] for r in group]}")
        group.sort(key=lambda r: r["relative_path"])
        for i, r in enumerate(group):
            r["is_canonical"] = int(i == 0)
            r["duplicate_of"] = "" if i == 0 else group[0]["file_id"]
    # 16-hex prefix must still be unique across distinct contents.
    if len({r["image_id"] for r in rows}) != len(by_hash):
        sys.exit("image_id prefix collision; increase prefix length")
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    out = MANIFEST_DIR / "file_index.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    canon = [r for r in rows if r["is_canonical"]]
    print(f"{len(rows)} files, {len(canon)} unique images "
          f"(crack {sum(r['label'] == 'crack' for r in canon)}, no_crack {sum(r['label'] == 'no_crack' for r in canon)}) -> {out}")


if __name__ == "__main__":
    main()
