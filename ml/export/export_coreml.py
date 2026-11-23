"""Export trained checkpoints to Core ML (.mlpackage, ML Program, iOS 17+).

Usage: .venv/bin/python -I ml/export/export_coreml.py <run_name> [--precision fp16|fp32] [--threshold T]

The exported model takes a 224x224 RGB image (Vision: imageCropAndScaleOption = .scaleFill,
matching training's resize of the whole crop) and outputs class probabilities for
["no_crack", "crack"]. ImageNet normalisation and softmax are inside the model.
Probabilities are raw softmax outputs; see the calibration report before treating them
as probabilities. Writes ml/models/coreml/<run>_<precision>.mlpackage + export_manifest.json.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import coremltools as ct
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import aegis_ml as A  # noqa: E402

OUT_DIR = A.REPO_ML / "models" / "coreml"


class ProbabilityModel(torch.nn.Module):
    """RGB in [0, 1] -> softmax probabilities; normalisation baked in."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(A.IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(A.IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x):
        return torch.softmax(self.model((x - self.mean) / self.std), dim=1)


def sha256_dir(path: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(p for p in path.rglob("*") if p.is_file()):
        h.update(f.relative_to(path).as_posix().encode()); h.update(f.read_bytes())
    return h.hexdigest()


def export(run: str, precision: str, threshold: float | None) -> Path:
    ckpt_path = A.REPO_ML / "models" / "checkpoints" / run / "best.pt"
    model, ckpt = A.load_checkpoint(ckpt_path)
    wrapped = ProbabilityModel(model).eval()
    example = torch.rand(1, 3, A.INPUT_SIZE, A.INPUT_SIZE)
    program = torch.export.export(wrapped, (example,)).run_decompositions({})
    mlmodel = ct.convert(
        program,
        inputs=[ct.ImageType(name="image", shape=(1, 3, A.INPUT_SIZE, A.INPUT_SIZE), scale=1 / 255.0,
                             color_layout=ct.colorlayout.RGB)],
        classifier_config=ct.ClassifierConfig(list(A.CLASSES)),
        minimum_deployment_target=ct.target.iOS17,
        compute_precision=ct.precision.FLOAT16 if precision == "fp16" else ct.precision.FLOAT32,
    )
    train_commit = json.loads((ckpt_path.parent / "history.json").read_text())["provenance"]["git_commit"]
    mlmodel.author = "AEGIS project"
    mlmodel.license = "Model weights trained on Özgenel (2019) Concrete Crack Images, CC BY 4.0 (commercial clearance pending)"
    mlmodel.version = f"{run}-{precision}"
    mlmodel.short_description = ("Binary concrete surface-crack classifier for 227x227-scale crops. Assists inspectors; "
                                 "not validated for field use or other defect types.")
    mlmodel.input_description["image"] = "RGB image, scaled to 224x224 (whole crop, no centre crop)"
    meta = {
        "aegis.model_id": run, "aegis.architecture": ckpt["config"]["arch"], "aegis.precision": precision,
        "aegis.classes": ",".join(A.CLASSES), "aegis.positive_class": "crack",
        "aegis.decision_threshold": "" if threshold is None else f"{threshold:.6f}",
        "aegis.preprocessing": "resize full image to 224x224 (scaleFill); RGB; normalisation inside model",
        "aegis.training_commit": train_commit, "aegis.best_epoch": str(ckpt["epoch"]),
        "aegis.checkpoint_sha256": hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
        "aegis.probabilities_calibrated": "see ml/reports/phase2 calibration analysis",
    }
    mlmodel.user_defined_metadata.update(meta)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{run}_{precision}.mlpackage"
    mlmodel.save(str(out))

    # Sanity parity on random inputs (real-image parity runs in evaluate_val.py from Terminal).
    rng = np.random.default_rng(0)
    from PIL import Image
    max_diff = 0.0
    for _ in range(8):
        arr = rng.integers(0, 256, (A.INPUT_SIZE, A.INPUT_SIZE, 3), dtype=np.uint8)
        with torch.no_grad():
            p_torch = wrapped(torch.from_numpy(arr).permute(2, 0, 1)[None].float() / 255.0)[0, 1].item()
        p_ml = mlmodel.predict({"image": Image.fromarray(arr)})[mlmodel.get_spec().description.predictedProbabilitiesName]["crack"]
        max_diff = max(max_diff, abs(p_torch - p_ml))
    manifest_path = OUT_DIR / "export_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest[out.name] = meta | {"coremltools": ct.__version__, "torch": torch.__version__, "export_path": "torch.export",
                                 "mlpackage_sha256": sha256_dir(out),
                                 "size_mb": round(sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 2**20, 2),
                                 "random_input_max_abs_prob_diff": round(max_diff, 6),
                                 "export_git_commit": subprocess.run(["git", "-C", str(A.REPO_ML), "rev-parse", "HEAD"],
                                                                     capture_output=True, text=True).stdout.strip()}
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"{out.name}: {manifest[out.name]['size_mb']} MB, random-input max |Δp| = {max_diff:.2e}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--threshold", type=float, default=None)
    a = ap.parse_args()
    export(a.run, a.precision, a.threshold)
