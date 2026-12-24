"""Contract tests for the `export-tests-desktop` checks in tests-unit.yml."""

from pathlib import Path

import yaml


WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/tests-unit.yml"


def test_each_desktop_export_check_is_named_for_its_runner_alone():
    # Anything that looks a check up by name, such as a required status check,
    # expects one check per desktop OS under exactly this name.
    job = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["export-tests-desktop"]

    assert job["name"] == "export-tests-desktop (${{ matrix.os }})"
    assert job["strategy"]["matrix"] == {"os": ["windows-latest", "macos-latest"]}
