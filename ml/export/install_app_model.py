"""Install the SELECTED Core ML model into the iOS app and generate its configuration.

Single source of truth: ml/reports/phase2/selection.json (+ ml/models/coreml/export_manifest.json).
  - Verifies the selected .mlpackage against the SHA-256 recorded in the selection and manifest.
  - Copies it to AEGIS/Resources/MLModels/<package> (git-ignored; Xcode compiles it into the app).
  - Writes AEGIS/Resources/MLModels/AEGISModelConfiguration.json (committed), which the app reads
    for the decision threshold, labels, input/output names and provenance.
Usage: .venv/bin/python -I ml/export/install_app_model.py [--check]
  --check  verify the installed package and configuration match the selection; write nothing.
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SELECTION = REPO / "ml" / "reports" / "phase2" / "selection.json"
EXPORT_MANIFEST = REPO / "ml" / "models" / "coreml" / "export_manifest.json"
APP_MODEL_DIR = REPO / "AEGIS" / "Resources" / "MLModels"
CONFIG_PATH = APP_MODEL_DIR / "AEGISModelConfiguration.json"
SCHEMA_VERSION = 1


def sha256_dir(path: Path) -> str:
    """Same definition as ml/export/export_coreml.py."""
    h = hashlib.sha256()
    for f in sorted(q for q in Path(path).rglob("*") if q.is_file()):
        h.update(f.relative_to(path).as_posix().encode()); h.update(f.read_bytes())
    return h.hexdigest()


def build_config() -> dict:
    sel = json.loads(SELECTION.read_text())
    entry = json.loads(EXPORT_MANIFEST.read_text())[sel["coreml_package"]]
    pkg_sha = sel["traceability"]["coreml_package"]["sha256"]
    if entry["mlpackage_sha256"] != pkg_sha:
        sys.exit("export manifest and selection disagree on the Core ML package hash")
    import coremltools as ct  # only needed to read the interface; no conversion happens
    spec = ct.models.MLModel(str(REPO / sel["traceability"]["coreml_package"]["path"]), skip_model_load=True).get_spec()
    image_input = spec.description.input[0]
    classes = entry["aegis.classes"].split(",")
    metrics = sel["selected_metrics_validation"]["pytorch_all"]
    return {
        "schemaVersion": SCHEMA_VERSION,
        "modelID": sel["model_run"],
        "modelVersion": sel["model_version"],
        "architecture": sel["architecture"],
        "precision": sel["precision"],
        "resourceName": Path(sel["coreml_package"]).stem,
        "coremlPackageSHA256": pkg_sha,
        "checkpointSHA256": sel["traceability"]["checkpoint"]["sha256"],
        "selectionSHA256": hashlib.sha256(SELECTION.read_bytes()).hexdigest(),
        "decisionThreshold": sel["decision_threshold"],
        "thresholdPolicy": sel["threshold_policy"]["name"],
        "classes": classes,
        "positiveClass": entry["aegis.positive_class"],
        "inputName": image_input.name,
        "inputWidth": image_input.type.imageType.width,
        "inputHeight": image_input.type.imageType.height,
        "labelOutputName": spec.description.predictedFeatureName,
        "probabilitiesOutputName": spec.description.predictedProbabilitiesName,
        "preprocessing": ("Inspector-selected square region of the upright photo, resized to "
                          f"{image_input.type.imageType.width}x{image_input.type.imageType.height} RGB "
                          "(whole region, no centre crop); ImageNet normalisation is inside the model."),
        "intendedUse": ("AI-assisted binary crack / no-crack classification of an inspector-selected "
                        "close-up region of a concrete surface. Every result requires inspector verification."),
        "notIntendedFor": ["structural safety assessment", "engineering certification", "crack segmentation or measurement",
                           "defect types other than surface cracks", "materials other than concrete"],
        "scoreInterpretation": ("The crack score is the model's softmax output. It is not a calibrated "
                                "probability of a crack and says nothing about structural safety."),
        "validationSummary": {"n": metrics["n"], "precision": round(metrics["crack"]["precision"], 4),
                              "recall": round(metrics["crack"]["recall"], 4), "f2": round(metrics["crack"]["f2"], 4)},
        "limitations": sel["limitations"],
    }


def render(cfg: dict) -> str:
    return json.dumps(cfg, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    sel = json.loads(SELECTION.read_text())
    src = REPO / sel["traceability"]["coreml_package"]["path"]
    dst = APP_MODEL_DIR / sel["coreml_package"]
    cfg_text = render(build_config())
    if args.check:
        ok = CONFIG_PATH.exists() and CONFIG_PATH.read_text() == cfg_text
        ok_pkg = dst.exists() and sha256_dir(dst) == sel["traceability"]["coreml_package"]["sha256"]
        print(f"configuration {'matches' if ok else 'DOES NOT match'} the selection; "
              f"installed package {'verified' if ok_pkg else 'missing or different'}")
        sys.exit(0 if ok and ok_pkg else 1)
    if sha256_dir(src) != sel["traceability"]["coreml_package"]["sha256"]:
        sys.exit(f"{src} does not match the selected package hash; not installing")
    APP_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        shutil.rmtree(dst)                      # only the app's installed copy, never the source export
    shutil.copytree(src, dst)
    if sha256_dir(dst) != sel["traceability"]["coreml_package"]["sha256"]:
        sys.exit("copied package does not verify")
    CONFIG_PATH.write_text(cfg_text)
    print(f"installed {dst.relative_to(REPO)} (verified) and wrote {CONFIG_PATH.relative_to(REPO)}")


if __name__ == "__main__":
    main()
