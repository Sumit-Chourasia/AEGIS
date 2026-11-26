# AEGIS

AI-assisted infrastructure inspection for iPhone and iPad. Inspectors record assets, inspections
and photo evidence; an on-device Core ML model classifies an inspector-selected region of a
concrete surface as crack / no crack, and every result requires inspector verification. It is not
a structural safety assessment, crack measurement or engineering certification.

Project records: `PROJECT_STATUS.md`, `DECISIONS.md`, `DATASET_AUDIT.md`, `PROJECT_ASSESSMENT.md`.

## Installing the Core ML model into the app

The selected model (MobileNetV3-Large FP32, decision threshold from the selection record) is not
stored in Git: `*.mlpackage` folders are git-ignored. A fresh clone builds and runs without it, but
the app then reports **"Model unavailable"** and produces no classification. Install it before
building:

**Prerequisites**

- macOS with Xcode (iOS 17+ SDK).
- [uv](https://docs.astral.sh/uv/), used to create and install the Python environment below.
- The repo-local Python environment, `.venv` (uv-managed Python 3.12, pinned by
  `ml/requirements.lock.txt`). It needs `coremltools`, which is only used to read the model
  interface; nothing is converted or retrained.
- The exported, selected package at
  `ml/models/coreml/mobilenet_v3_large_v1_fp32.mlpackage`. This file is also git-ignored and must be
  copied from the machine that produced it. Its SHA-256 is recorded in
  `ml/reports/phase2/selection.json` and `ml/models/coreml/export_manifest.json`. A re-export from
  the checkpoint is not guaranteed to reproduce the same hash, so the installer would refuse it.

**Commands** (from the repository root)

```sh
uv venv --python 3.12 .venv                                       # once, if .venv does not exist
uv pip install --python .venv/bin/python -r ml/requirements.lock.txt
.venv/bin/python -I ml/export/install_app_model.py                # verify, copy, write configuration
.venv/bin/python -I ml/export/install_app_model.py --check        # verify only; exit 0 when installed
```

The installer:

1. Reads `ml/reports/phase2/selection.json`, the single source of truth.
2. Verifies the source package against the recorded SHA-256.
3. Copies the package to `AEGIS/Resources/MLModels/` (git-ignored), and verifies the copy.
4. Writes `AEGIS/Resources/MLModels/AEGISModelConfiguration.json`, which is committed.

Then build in Xcode: Xcode compiles the package into the app.

At launch the app reads the decision threshold, labels, input/output names and provenance only
from `AEGISModelConfiguration.json`. It checks the bundled model against that configuration
(input, output, model ID, classes, checkpoint hash), and reports a mismatch as unavailable rather
than using the model.

Two tests guard the configuration:

- `ml/tests/test_app_model_config.py` (Python, `.venv/bin/python -I -m pytest ml/tests/test_app_model_config.py`)
  checks that `AEGISModelConfiguration.json` is derived exactly from the committed selection record
  (threshold, model version, package and checkpoint hashes, limitations).
- `ModelConfigurationTests` (Swift) checks that the configuration bundled in the app decodes and has
  the expected values (model ID, version, FP32, threshold 0.21, classes, input/output names). It does
  not read `selection.json`.

## Running the app

1. Install the model as described above (otherwise the app runs but reports "Model unavailable").
2. Open `AEGIS.xcodeproj` in Xcode.
3. Select the `AEGIS` scheme and an iPhone or iPad simulator as the run destination.
4. Choose Product > Run.

The bundle identifier is the local placeholder `local.aegis.dev` and the minimum deployment target is
iOS 17.0. The simulator needs no signing. To run on a physical iPhone or iPad, select your own
development team under Signing & Capabilities (and a bundle identifier your team can use).

## Tests

Run the `AEGIS` scheme's test plan in Xcode. Unit tests use Swift Testing, UI tests use
XCUITest, and the UI tests run against an isolated in-memory store.

Install the model first: the Core ML tests (`CoreMLCrackClassifierTests`, `PreprocessingParityTests`,
`LargeImageMemoryTests`) and the UI test of the model screen load the bundled model and fail without
it.

Parity fixtures are synthetic and contain no dataset images. They are regenerated with
`ml/export/make_ios_parity_fixture.py` and `ml/export/make_ios_preprocessing_fixture.py`, which
need the installed environment and the selected package.
