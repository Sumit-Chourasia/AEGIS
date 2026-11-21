"""Render labelled image sheets for visual review (read-only on the raw data).

Functions are imported by the investigation / label-review steps; sheets are written
to ml/reports/phase1/review_sheets/ so a human reviewer can re-check every judgement.
"""
import csv
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MANIFEST_DIR, REPORT_DIR, load_config, raw_dir  # noqa: E402

SHEET_DIR = REPORT_DIR / "review_sheets"
CAPTION_H = 16


def canonical_rows() -> dict:
    with (MANIFEST_DIR / "file_index.csv").open() as f:
        return {r["image_id"]: r for r in csv.DictReader(f) if r["is_canonical"] == "1"}


def load(image_id: str, rows: dict) -> Image.Image:
    return Image.open(raw_dir(load_config()) / rows[image_id]["relative_path"]).convert("RGB")


def caption(img: Image.Image, text: str) -> Image.Image:
    out = Image.new("RGB", (img.width, img.height + CAPTION_H), "white")
    out.paste(img, (0, CAPTION_H))
    ImageDraw.Draw(out).text((3, 2), text, fill="black")
    return out


def grid(items: list, cols: int, name: str, tile_caption) -> Path:
    """items: list of (image_id, extra_text). tile_caption(image_id, row, extra) -> str."""
    rows = canonical_rows()
    tiles = [caption(load(i, rows), tile_caption(i, rows[i], extra)) for i, extra in items]
    w, h = tiles[0].size
    sheet = Image.new("RGB", (cols * (w + 4), ((len(tiles) + cols - 1) // cols) * (h + 4)), "white")
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % cols) * (w + 4), (k // cols) * (h + 4)))
    SHEET_DIR.mkdir(parents=True, exist_ok=True)
    path = SHEET_DIR / f"{name}.jpg"
    sheet.save(path, quality=90)
    return path


def pairs(pairs_list: list, name: str, horizontal: bool = True, gap: int = 0, per_row: int = 3) -> Path:
    """Render (a_id, b_id, text) pairs. gap=0 stitches the two crops edge-to-edge."""
    rows = canonical_rows()
    panels = []
    for a, b, text in pairs_list:
        ia, ib = load(a, rows), load(b, rows)
        if horizontal:
            p = Image.new("RGB", (ia.width + ib.width + gap, ia.height), "red")
            p.paste(ia, (0, 0)); p.paste(ib, (ia.width + gap, 0))
        else:
            p = Image.new("RGB", (ia.width, ia.height + ib.height + gap), "red")
            p.paste(ia, (0, 0)); p.paste(ib, (0, ia.height + gap))
        panels.append(caption(p, f"{rows[a]['file_id']}|{rows[b]['file_id']} {text}"))
    w = max(p.width for p in panels); h = max(p.height for p in panels)
    sheet = Image.new("RGB", (per_row * (w + 8), ((len(panels) + per_row - 1) // per_row) * (h + 8)), "white")
    for k, p in enumerate(panels):
        sheet.paste(p, ((k % per_row) * (w + 8), (k // per_row) * (h + 8)))
    SHEET_DIR.mkdir(parents=True, exist_ok=True)
    path = SHEET_DIR / f"{name}.jpg"
    sheet.save(path, quality=90)
    return path
