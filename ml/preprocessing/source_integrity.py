"""Source dataset integrity: fingerprint the raw images and verify them against the original archive.

Usage:
  python -I source_integrity.py fingerprint <raw_root> <archive.zip> <out_csv>
  python -I source_integrity.py verify      <raw_root> <fingerprint_csv>

`fingerprint` checks every extracted file against the CRC32 and size stored in the
original zip (proving the extraction is byte-identical), then records SHA-256 per file.
`verify` recomputes SHA-256, size and file set and fails on any difference.
Neither command writes to <raw_root>.
"""
import csv
import hashlib
import sys
import zipfile
import zlib
from pathlib import Path

ARCHIVE_PREFIX = "archive/"  # top-level folder inside the Kaggle zip


def iter_images(raw_root: Path):
    for p in sorted(raw_root.rglob("*")):
        if p.is_file() and not p.name.startswith("."):
            yield p


def fingerprint(raw_root: Path, archive: Path, out_csv: Path) -> None:
    with zipfile.ZipFile(archive) as zf:
        entries = {
            i.filename[len(ARCHIVE_PREFIX):]: i
            for i in zf.infolist()
            if i.filename.startswith(ARCHIVE_PREFIX) and not i.is_dir()
        }
    rows, mismatches = [], []
    seen = set()
    for p in iter_images(raw_root):
        rel = p.relative_to(raw_root).as_posix()
        data = p.read_bytes()
        info = entries.get(rel)
        if info is None or info.file_size != len(data) or info.CRC != (zlib.crc32(data) & 0xFFFFFFFF):
            mismatches.append(rel)
        seen.add(rel)
        rows.append({"relative_path": rel, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    missing = sorted(set(entries) - seen)
    if mismatches or missing:
        sys.exit(f"Archive mismatch: {len(mismatches)} differing, {len(missing)} missing, e.g. {(mismatches + missing)[:5]}")
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["relative_path", "bytes", "sha256"])
        w.writeheader()
        w.writerows(rows)
    print(f"OK: {len(rows)} files match archive CRC32/size; fingerprint written to {out_csv}")


def verify(raw_root: Path, fingerprint_csv: Path) -> bool:
    with fingerprint_csv.open() as f:
        expected = {r["relative_path"]: r for r in csv.DictReader(f)}
    actual = {p.relative_to(raw_root).as_posix(): p for p in iter_images(raw_root)}
    problems = [f"missing {k}" for k in expected.keys() - actual.keys()]
    problems += [f"unexpected {k}" for k in actual.keys() - expected.keys()]
    for rel in expected.keys() & actual.keys():
        data = actual[rel].read_bytes()
        if len(data) != int(expected[rel]["bytes"]) or hashlib.sha256(data).hexdigest() != expected[rel]["sha256"]:
            problems.append(f"modified {rel}")
    if problems:
        print(f"FAIL: {len(problems)} problems, e.g. {problems[:5]}")
        return False
    print(f"OK: {len(expected)} source files unchanged")
    return True


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "fingerprint":
        fingerprint(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    elif cmd == "verify":
        sys.exit(0 if verify(Path(sys.argv[2]), Path(sys.argv[3])) else 1)
    else:
        sys.exit(__doc__)
