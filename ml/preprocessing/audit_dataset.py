"""Phase 0 dataset audit (stdlib only; read-only on the source data).

Usage: python3 -I audit_dataset.py <dataset_root> <output_json>

Treats each immediate subdirectory of <dataset_root> as a class folder and
reports per-file format, dimensions, colour components, JPEG integrity
(SOI/EOI markers) and exact duplicates (SHA-256), within and across classes.
"""
import hashlib
import json
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

SOF_MARKERS = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}


def jpeg_info(data: bytes):
    """Return (width, height, components, progressive) from the first SOF segment, or None."""
    if data[:2] != b"\xff\xd8":
        return None
    i = 2
    while i + 4 <= len(data):
        if data[i] != 0xFF:
            return None
        marker = data[i + 1]
        if marker == 0xFF:  # fill byte
            i += 1
            continue
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        (length,) = struct.unpack(">H", data[i + 2:i + 4])
        if marker in SOF_MARKERS:
            h, w = struct.unpack(">HH", data[i + 5:i + 9])
            return w, h, data[i + 9], marker == 0xC2
        i += 2 + length
    return None


def main(root: Path, out: Path):
    report = {"root": str(root), "classes": {}, "issues": defaultdict(list)}
    hashes = defaultdict(list)
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        dims, comps, exts, sizes = Counter(), Counter(), Counter(), []
        progressive = 0
        files = sorted(f for f in class_dir.iterdir() if f.is_file())
        for f in files:
            data = f.read_bytes()
            sizes.append(len(data))
            exts[f.suffix.lower()] += 1
            hashes[hashlib.sha256(data).hexdigest()].append(f"{class_dir.name}/{f.name}")
            info = jpeg_info(data)
            if info is None:
                report["issues"]["unparseable"].append(f"{class_dir.name}/{f.name}")
                continue
            w, h, c, prog = info
            dims[f"{w}x{h}"] += 1
            comps[c] += 1
            progressive += prog
            if not data.rstrip(b"\x00").endswith(b"\xff\xd9"):
                report["issues"]["missing_eoi_possibly_truncated"].append(f"{class_dir.name}/{f.name}")
        sizes.sort()
        report["classes"][class_dir.name] = {
            "count": len(files),
            "extensions": dict(exts),
            "dimensions": dict(dims.most_common()),
            "colour_components": {str(k): v for k, v in comps.items()},
            "progressive_jpegs": progressive,
            "bytes_min_median_max": [sizes[0], sizes[len(sizes) // 2], sizes[-1]] if sizes else None,
        }
    dup_groups = [v for v in hashes.values() if len(v) > 1]
    cross = [g for g in dup_groups if len({p.split("/")[0] for p in g}) > 1]
    report["exact_duplicates"] = {
        "groups": len(dup_groups),
        "files_in_groups": sum(len(g) for g in dup_groups),
        "cross_class_groups": len(cross),
        "examples": dup_groups[:20],
        "cross_class_examples": cross[:20],
    }
    report["issues"] = {k: {"count": len(v), "examples": v[:20]} for k, v in report["issues"].items()}
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "root"}, indent=2)[:4000])


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
