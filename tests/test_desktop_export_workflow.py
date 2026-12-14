"""Contract tests for the `export-tests-desktop` checks in tests-unit.yml."""

from pathlib import Path

import yaml


WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/tests-unit.yml"


def test_each_desktop_export_check_is_named_for_its_runner_alone():
    # Without the name, GitHub appends every matrix value to the check's name,
    # the Windows job's native case included. The name keeps each check under
    # the name it had before the matrix gained that case, so anything that
    # looks a check up by name still finds it.
    job = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["export-tests-desktop"]

    assert job["name"] == "export-tests-desktop (${{ matrix.os }})"
    assert [entry["os"] for entry in job["strategy"]["matrix"]["include"]] == ["windows-latest", "macos-latest"]
