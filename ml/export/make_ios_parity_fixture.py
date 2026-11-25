"""Generate a synthetic Core ML parity fixture for the iOS tests (no dataset images).

Writes AEGISTests/Fixtures/parity_<n>.png (224x224 RGB, seeded synthetic textures) and
AEGISTests/Fixtures/parity_expected.json with the crack score the SELECTED Core ML package
returns for each image via coremltools on macOS. The Swift test feeds the same pixels to the
bundled model (no resizing, since the images already have the model input size) and must
reproduce these scores.
Usage: .venv/bin/python -I ml/export/make_ios_parity_fixture.py
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "AEGISTests" / "Fixtures"


def synthetic(seed: int, crack: bool) -> Image.Image:
    rng = np.random.default_rng(seed)
    a = rng.normal(168, 9, (224, 224, 3)).clip(0, 255).astype(np.uint8)
    img = Image.fromarray(a).filter(ImageFilter.GaussianBlur(1.2))
    if crack:
        b = np.asarray(img).copy()
        ys = (np.linspace(30, 190, 224) + 8 * np.sin(np.linspace(0, 9, 224))).astype(int)
        for x, y in enumerate(ys):
            b[y - 2:y + 3, x, :] = 45
        img = Image.fromarray(b)
    return img


def main() -> None:
    import coremltools as ct
    sel = json.loads((REPO / "ml" / "reports" / "phase2" / "selection.json").read_text())
    pkg = REPO / sel["traceability"]["coreml_package"]["path"]
    model = ct.models.MLModel(str(pkg))
    key = model.get_spec().description.predictedProbabilitiesName
    OUT.mkdir(parents=True, exist_ok=True)
    cases = []
    for i, (seed, crack) in enumerate([(11, False), (12, True), (13, False), (14, True)]):
        img = synthetic(seed, crack)
        name = f"parity_{i}.png"
        img.save(OUT / name)
        score = float(model.predict({"image": Image.open(OUT / name).convert("RGB")})[key]["crack"])
        cases.append({"file": name, "synthetic_crack_line": crack, "expected_crack_score": score,
                      "png_sha256": hashlib.sha256((OUT / name).read_bytes()).hexdigest()})
        print(name, crack, round(score, 6))
    (OUT / "parity_expected.json").write_text(json.dumps({
        "coreml_package": sel["coreml_package"], "coreml_package_sha256": sel["traceability"]["coreml_package"]["sha256"],
        "note": "Synthetic textures only; scores are the Core ML package outputs from coremltools on macOS.",
        "cases": cases}, indent=2) + "\n")


if __name__ == "__main__":
    main()
