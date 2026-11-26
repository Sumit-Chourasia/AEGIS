"""Generate a synthetic preprocessing-parity fixture for the iOS tests (no dataset images).

Reference pipeline (as used for Core ML evaluation, ml/evaluation/final_test.py): upright RGB
photo -> crop the inspector's square region -> PIL bilinear resize to 224x224 -> uint8 RGB into
the Core ML model (normalisation inside the model). torchvision Resize on PIL images, used in
training, calls the same PIL bilinear filter.

Writes into AEGISTests/Fixtures/:
  prep_photo.png          1024x768 synthetic upright photo (lossless)
  prep_photo_exif6.jpg    the same photo stored rotated with EXIF orientation 6 (q=95, 4:4:4)
  prep_ref_<n>.png        PIL reference 224x224 model input for each square region
  prep_rect_<n>.png       PIL reference 224x224 input for non-square crops (not produced by the
                          app, which only uses square regions; checks the resampler in general)
  prep_orient_base.png    160x120 upright crop; prep_orient_<o>.tif stores it losslessly with
                          TIFF/EXIF orientation o (1-8) so that applying o gives the base image
  prep_jpeg_region.png    PIL's own decode (exif_transpose) of a region of prep_photo_exif6.jpg
  prep_expected.json      regions, reference Core ML crack scores (coremltools, selected package)
                          and the JPEG decode error measured by PIL, for comparison with iOS.
Usage: .venv/bin/python -I ml/export/make_ios_preprocessing_fixture.py
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "AEGISTests" / "Fixtures"
W, H, SIZE = 1024, 768, 224
# (x, y, side) in upright pixels: large and mid downscales, a non-integer ratio, identity, upscale.
REGIONS = [(0, 0, 768), (300, 100, 600), (123, 77, 333), (500, 300, 224), (700, 400, 112),
           (40, 600, 50), (790, 23, 225), (402, 515, 227)]
# (x, y, width, height): horizontal-first, vertical-first (height shrinks >2x more than width)
# and a tall strip.
RECTS = [(100, 50, 300, 200), (600, 200, 150, 400), (900, 0, 100, 700)]
ORIENT_BOX = (420, 260, 580, 380)                          # 160x120 crop for orientation tests
JPEG_REGION = (600, 120, 300)                              # x, y, side in upright pixels
# Inverse of the transpose PIL's exif_transpose applies for each orientation.
STORE_OP = {1: None, 2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
            4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE, 6: Image.Transpose.ROTATE_90,
            7: Image.Transpose.TRANSVERSE, 8: Image.Transpose.ROTATE_270}


def synthetic_photo() -> Image.Image:
    """Smooth concrete-like texture with dark crack-like polylines and a colour gradient, so
    channel order and orientation errors are visible."""
    rng = np.random.default_rng(2026)
    base = rng.normal(0, 14, (H // 4, W // 4, 3))
    img = Image.fromarray((base + 150).clip(0, 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)
    a = np.asarray(img.filter(ImageFilter.GaussianBlur(1.0)), dtype=np.float32)
    a[..., 0] += np.linspace(-30, 30, W)[None, :]          # red increases left -> right
    a[..., 2] += np.linspace(-25, 25, H)[:, None]          # blue increases top -> bottom
    a = a.clip(0, 255).astype(np.uint8)
    for k, (y0, amp) in enumerate([(150, 20), (420, 35), (650, 15)]):
        xs = np.arange(W)
        ys = (y0 + amp * np.sin(xs / (60 + 25 * k)) + 0.08 * xs).astype(int)
        for x, y in zip(xs, ys):
            a[max(0, y - 2):min(H, y + 2), x, :] = 40
    return Image.fromarray(a, "RGB")


def main() -> None:
    import coremltools as ct
    sel = json.loads((REPO / "ml" / "reports" / "phase2" / "selection.json").read_text())
    model = ct.models.MLModel(str(REPO / sel["traceability"]["coreml_package"]["path"]))
    key = model.get_spec().description.predictedProbabilitiesName
    OUT.mkdir(parents=True, exist_ok=True)

    photo = synthetic_photo()
    photo.save(OUT / "prep_photo.png")
    photo = Image.open(OUT / "prep_photo.png").convert("RGB")

    # Stored pixels are the upright photo rotated 90 deg counter-clockwise; EXIF 6 tells a reader
    # to rotate 90 deg clockwise to display it upright.
    exif = Image.Exif()
    exif[0x0112] = 6
    photo.transpose(Image.Transpose.ROTATE_90).save(OUT / "prep_photo_exif6.jpg", quality=95, subsampling=0, exif=exif)
    upright_jpeg = ImageOps.exif_transpose(Image.open(OUT / "prep_photo_exif6.jpg")).convert("RGB")
    assert upright_jpeg.size == photo.size
    jpeg_err = np.abs(np.asarray(upright_jpeg, np.int16) - np.asarray(photo, np.int16))

    # PIL pads out-of-bounds crops with black; the app refuses them, so every box must fit.
    assert all(x + side <= W and y + side <= H for x, y, side in REGIONS)
    assert all(x + w <= W and y + h <= H for x, y, w, h in RECTS)
    cases = []
    for i, (x, y, side) in enumerate(REGIONS):
        ref = photo.crop((x, y, x + side, y + side)).resize((SIZE, SIZE), Image.BILINEAR)
        name = f"prep_ref_{i}.png"
        ref.save(OUT / name)
        score = float(model.predict({"image": Image.open(OUT / name).convert("RGB")})[key]["crack"])
        cases.append({"reference": name, "x": x, "y": y, "side": side, "expected_crack_score": score,
                      "png_sha256": hashlib.sha256((OUT / name).read_bytes()).hexdigest()})
        print(name, (x, y, side), round(score, 6))

    rects = []
    for i, (x, y, w, h) in enumerate(RECTS):
        ref = photo.crop((x, y, x + w, y + h)).resize((SIZE, SIZE), Image.BILINEAR)
        name = f"prep_rect_{i}.png"
        ref.save(OUT / name)
        score = float(model.predict({"image": Image.open(OUT / name).convert("RGB")})[key]["crack"])
        rects.append({"reference": name, "x": x, "y": y, "width": w, "height": h, "expected_crack_score": score})
        print(name, (x, y, w, h), round(score, 6))

    base = photo.crop(ORIENT_BOX)
    base.save(OUT / "prep_orient_base.png")
    orientations = []
    for o, op in STORE_OP.items():
        stored = base if op is None else base.transpose(op)
        name = f"prep_orient_{o}.tif"
        exif = Image.Exif()
        exif[0x0112] = o
        stored.save(OUT / name, compression="tiff_deflate", exif=exif)
        back = ImageOps.exif_transpose(Image.open(OUT / name)).convert("RGB")
        assert np.array_equal(np.asarray(back), np.asarray(base)), f"orientation {o} does not round-trip in PIL"
        orientations.append({"file": name, "orientation": o})

    jx, jy, js = JPEG_REGION
    jpeg_region = upright_jpeg.crop((jx, jy, jx + js, jy + js))
    jpeg_region.save(OUT / "prep_jpeg_region.png")
    jpeg_input = jpeg_region.resize((SIZE, SIZE), Image.BILINEAR)
    jpeg_score = float(model.predict({"image": jpeg_input})[key]["crack"])

    (OUT / "prep_expected.json").write_text(json.dumps({
        "coreml_package": sel["coreml_package"], "coreml_package_sha256": sel["traceability"]["coreml_package"]["sha256"],
        "reference_pipeline": "upright RGB -> crop square region -> PIL Image.resize((224, 224), BILINEAR) -> uint8 RGB -> Core ML",
        "note": "Synthetic image only; scores are the Core ML package outputs from coremltools on macOS.",
        "photo": "prep_photo.png", "photo_width": W, "photo_height": H,
        "photo_sha256": hashlib.sha256((OUT / "prep_photo.png").read_bytes()).hexdigest(),
        "exif_photo": "prep_photo_exif6.jpg", "exif_orientation": 6,
        "pil_jpeg_upright_mean_abs_error": float(jpeg_err.mean()),
        "pil_jpeg_upright_max_abs_error": int(jpeg_err.max()),
        "cases": cases, "rects": rects,
        "orientation_base": "prep_orient_base.png", "orientations": orientations,
        "jpeg_region": {"reference": "prep_jpeg_region.png", "x": jx, "y": jy, "side": js,
                        "expected_crack_score": jpeg_score}}, indent=2) + "\n")
    print("PIL JPEG upright error mean", jpeg_err.mean(), "max", jpeg_err.max())
    for f in sorted(OUT.glob("prep_*")):
        print(f.name, f.stat().st_size)


if __name__ == "__main__":
    main()
