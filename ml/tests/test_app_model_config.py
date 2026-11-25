"""The iOS app's model configuration must be derived exactly from the committed selection."""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ml" / "export"))
import install_app_model as I  # noqa: E402

SEL = json.loads(I.SELECTION.read_text())
SRC_PKG = REPO / SEL["traceability"]["coreml_package"]["path"]


@pytest.mark.skipif(not SRC_PKG.exists(), reason="selected Core ML package (git-ignored) not present")
def test_app_configuration_regenerates_exactly_from_selection():
    assert I.CONFIG_PATH.read_text() == I.render(I.build_config())


def test_app_configuration_carries_selected_threshold_and_provenance():
    cfg = json.loads(I.CONFIG_PATH.read_text())
    assert cfg["decisionThreshold"] == SEL["decision_threshold"] == 0.21
    assert cfg["modelVersion"] == SEL["model_version"] and cfg["precision"] == SEL["precision"] == "fp32"
    assert cfg["coremlPackageSHA256"] == SEL["traceability"]["coreml_package"]["sha256"]
    assert cfg["checkpointSHA256"] == SEL["traceability"]["checkpoint"]["sha256"]
    assert cfg["limitations"] == SEL["limitations"]


def test_parity_fixture_is_tied_to_the_selected_package():
    fixture = json.loads((REPO / "AEGISTests" / "Fixtures" / "parity_expected.json").read_text())
    assert fixture["coreml_package_sha256"] == SEL["traceability"]["coreml_package"]["sha256"]
    assert len(fixture["cases"]) == 4
