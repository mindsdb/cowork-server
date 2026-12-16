"""Contract tests for the `macos-unit-tests` check in tests-macos.yml.

The job runs the macOS-relevant unit tests on each pull request to staging,
and nightly-macos-unit.yml runs the whole suite against staging. Its inventory
check requires each case that skips everywhere but macOS to pass, so a green
check shows that the macOS-only cases ran.
"""

import ast
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import yaml

from scripts.macos_tests import required_cases


ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
WORKFLOW = ROOT / ".github/workflows/tests-macos.yml"
NIGHTLY = ROOT / ".github/workflows/nightly-macos-unit.yml"
JOB = "macos-unit-tests"
CHECK_STEP = "Check the inventory and require the native cases to pass"
PLATFORMS = ("darwin", "linux", "win32")

# These skip themselves at run time on a case-sensitive volume, which every
# Linux runner has, so no marker names macOS. The both-ways rows and the
# rewrite from NFD to NFC also skip away from APFS's one spelling of a name in
# NFC and NFD, and the both-ways rows from macOS's /var link, which a
# pytest.param can't mark.
_BOTH_WAYS = "tests/factory/test_library_folder_both_ways.py::test_each_row_gets_what_it_must"
_VOLUME_NAMES = "tests/factory/test_library_folder_volume_names.py"
_NFD_TO_NFC = (
    f"{_VOLUME_NAMES}::test_a_name_rewritten_from_nfd_to_nfc_stays_one_page_where_the_volume_opens_both_as_one_file"
)
CASE_INSENSITIVE_VOLUME_CASES = frozenset({
    "tests/test_artifact_workspace_identity_gate.py::test_a_case_mismatched_primary_reports_the_disk_spelling",
    "tests/test_artifact_workspace_identity_gate.py::test_the_recorded_primary_is_accepted_on_a_case_insensitive_volume",
    f"{_BOTH_WAYS}[the-notes-by-macos-var-spelling]",
    f"{_BOTH_WAYS}[the-data-folder-in-another-case]",
    f"{_BOTH_WAYS}[another-projects-folder-in-another-case]",
    f"{_BOTH_WAYS}[a-different-file-at-that-path-in-another-case]",
    f"{_BOTH_WAYS}[a-folder-named-with-an-accent-picked-in-nfd]",
    f"{_BOTH_WAYS}[look-after-a-case-only-rename-of-the-folder]",
    f"{_VOLUME_NAMES}::test_another_spelling_of_a_folder_is_that_folder_where_the_volume_folds_case",
    # pytest spells a node ID's characters outside ASCII as escapes.
    _NFD_TO_NFC + r"[tmp_path-\ud55c\uae00\uba54\ubaa8]",
    _NFD_TO_NFC + r"[tmp_path-\u30c7\u30fc\u30bf]",
    _NFD_TO_NFC + r"[tmp_path-\u041d\u043e\u0432\u044b\u0439 \u043f\u043b\u0430\u043d]",
    _NFD_TO_NFC + r"[tmp_path-caf\xe9 \u65e5\u672c]",
})
# These skip themselves at run time where no Data volume holds the system's
# folders, as everywhere but macOS, so no marker names macOS.
_DATA_VOLUME_REFUSAL = f"{_VOLUME_NAMES}::test_a_save_refuses_the_data_volumes_path_to_a_folder_as_that_folder"
DATA_VOLUME_CASES = frozenset({
    *(f"{_DATA_VOLUME_REFUSAL}[{row}]" for row in (
        "the-library-folder", "inside-it", "holding-it", "inside-the-project-folder", "holding-the-project-folder",
    )),
    f"{_VOLUME_NAMES}::test_a_save_of_the_data_volumes_path_to_the_projects_own_folder_answers_its_setting",
    "tests/factory/test_library_memory_folder.py::"
    "test_a_memory_folder_by_the_data_volumes_path_into_a_library_folder_is_refused",
    "tests/factory/test_library_memory_folder.py::"
    "test_a_save_of_the_data_volumes_path_to_the_notes_that_hold_a_memory_folder_is_refused",
    "tests/factory/test_library_agent_config_folder.py::"
    "test_a_save_of_the_data_volumes_path_to_an_agents_config_folder_is_refused",
})
#: Every macOS-only case no ``skipif`` marks.
RUN_TIME_CASES = CASE_INSENSITIVE_VOLUME_CASES | DATA_VOLUME_CASES
# A macOS-only case the job doesn't require, mapped to the reason.
NOT_REQUIRED: dict[str, str] = {
    "tests/test_desktop_sandbox.py::test_a_real_cell_under_the_servers_sandbox_is_refused_the_data_home": (
        "It also needs anton.core.backends.seatbelt, which no anton release ships yet, so it "
        "skips on macOS too. Require it once the lock names an anton with the Seatbelt sandbox."
    ),
}


def _workflow(path: Path = WORKFLOW) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _job() -> dict:
    return _workflow()["jobs"][JOB]


def _step(name: str) -> dict:
    return next(step for step in _job()["steps"] if step.get("name") == name)


def _skip_conditions(*, node: ast.Call) -> list[ast.expr]:
    """The conditions of one ``skipif`` call, read the way pytest reads them.

    pytest takes ``condition=`` alone when the call names it and every
    positional argument otherwise. It evaluates a string condition as an
    expression, so this parses the string in its place.
    """
    keyword = next((item.value for item in node.keywords if item.arg == "condition"), None)
    conditions = [keyword] if keyword is not None else list(node.args)
    return [
        ast.parse(condition.value, mode="eval").body
        if isinstance(condition, ast.Constant) and isinstance(condition.value, str)
        else condition
        for condition in conditions
    ]


def _is_macos_only_skip(*, node: ast.AST) -> bool:
    """Whether ``node`` is a ``skipif`` that skips on Linux and Windows but not on macOS.

    pytest skips when any of a mark's conditions is true, so the mark counts
    when its conditions together skip on Linux and Windows but not on macOS.
    A mark whose conditions read ``sys.platform`` is evaluated with each
    platform's value, so `sys.platform != "darwin"` counts, and so does any
    condition with the same effect. ``os`` is this machine's module, for a
    condition that also asks whether the tests run as root. Any other name
    fails the test.
    """
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "skipif"):
        return False
    sources = [ast.unparse(condition) for condition in _skip_conditions(node=node)]
    if not any("sys.platform" in source for source in sources):
        return False
    skipped_on = {
        platform
        for platform in PLATFORMS
        if any(
            eval(source, {"__builtins__": {}, "os": os}, {"sys": SimpleNamespace(platform=platform)})
            for source in sources
        )
    }
    return skipped_on == {"linux", "win32"}


def _macos_only_prefixes(*, module: str, source: str) -> set[str]:
    """The node ID prefixes that a macOS-only ``skipif`` marks in one test file."""
    tree = ast.parse(source)
    placed: dict[ast.AST, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "pytestmark" for target in node.targets
        ):
            marks = node.value.elts if isinstance(node.value, (ast.List, ast.Tuple)) else [node.value]
            placed.update((mark, module) for mark in marks)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            placed.update((mark, f"{module}::{node.name}") for mark in node.decorator_list)
        if isinstance(node, ast.ClassDef):
            for method in node.body:
                if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    prefix = f"{module}::{node.name}::{method.name}"
                    placed.update((mark, prefix) for mark in method.decorator_list)
    skips = [node for node in ast.walk(tree) if _is_macos_only_skip(node=node)]
    # A skip this scan can't tie to a node ID, such as one in pytest.param or
    # in a shared variable, would leave its cases out of the check.
    unplaced = [ast.unparse(skip) for skip in skips if skip not in placed]
    assert unplaced == [], f"{module}: put each macOS-only skipif on a test, a class or pytestmark: {unplaced}"
    return {placed[skip] for skip in skips}


def _marked(*, nodeid: str, prefixes: set[str]) -> bool:
    name = nodeid.split("[", 1)[0]
    return any(name == prefix or name.startswith(f"{prefix}::") for prefix in prefixes)


def _collect(*, modules: set[str]) -> set[str]:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", *sorted(modules)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return {line for line in result.stdout.splitlines() if line.startswith("tests/")}


def test_the_check_runs_on_every_pull_request_to_staging_but_not_on_an_edit():
    # `edited` would restart the suite on every title or body edit. A retarget
    # then runs nothing until the next push or a reopen, so the required check
    # stays expected and holds the merge. `ready_for_review` runs a draft once
    # it can merge.
    workflow = _workflow()

    assert workflow[True] == {
        "pull_request": {
            "branches": ["staging"],
            "types": ["opened", "reopened", "synchronize", "ready_for_review"],
        },
        "workflow_call": {
            "inputs": {
                "ref": {
                    "description": "The branch whose whole unit suite runs on macOS",
                    "type": "string",
                    "required": True,
                }
            }
        },
    }


def test_the_job_skips_only_a_draft_so_its_check_never_passes_unrun():
    # GitHub reports a skipped job as a passing check, so an `if:` that is
    # false or a `needs:` that fails would turn the required check green. A
    # draft can't merge, and `ready_for_review` runs the job before it can.
    # The job id is the check's name.
    job = _job()

    assert job["if"] == "${{ github.event_name != 'pull_request' || !github.event.pull_request.draft }}"
    assert "needs" not in job
    assert "name" not in job
    assert "continue-on-error" not in job


def test_a_pull_request_runs_the_chosen_files_and_the_nightly_runs_the_whole_suite():
    choose = _step("Choose the tests")["run"]

    assert 'if [ "$GITHUB_EVENT_NAME" = pull_request ]; then' in choose
    assert 'python -m scripts.macos_tests > "$report_dir/selection.txt"' in choose
    assert 'echo tests/ > "$report_dir/selection.txt"' in choose
    assert 'pytest "${selection[@]}" --ignore=tests/integration -n 4' in _step("Run the unit tests on macOS")["run"]


def test_the_check_requires_each_case_in_the_committed_list():
    check = _step(CHECK_STEP)

    assert check["if"] == "always()"
    assert "done < scripts/macos_required_cases.txt" in check["run"]
    assert '"${required[@]}"' in check["run"]
    # A case named in the step instead of the list would escape the scan below.
    assert "::" not in check["run"]


def test_the_nightly_runs_the_whole_suite_against_staging_and_posts_a_failure():
    nightly = _workflow(NIGHTLY)

    assert set(nightly[True]) == {"schedule", "workflow_dispatch"}
    assert len(nightly[True]["schedule"]) == 1
    assert nightly["jobs"]["macos-unit"]["uses"] == "mindsdb/cowork-server/.github/workflows/tests-macos.yml@staging"
    assert nightly["jobs"]["macos-unit"]["with"] == {"ref": "staging"}
    notify = nightly["jobs"]["notify"]
    assert notify["needs"] == ["macos-unit"]
    assert notify["uses"] == "mindsdb/github-actions/.github/workflows/notify-main-failure.yml@main"
    assert notify["with"]["status"] == "${{ contains(needs.*.result, 'failure') && 'failed' || 'recovered' }}"
    assert notify["permissions"] == {"contents": "read", "actions": "read"}


def test_the_check_requires_every_macos_only_case_to_pass():
    prefixes: set[str] = set()
    for path in TESTS.rglob("*.py"):
        if path.relative_to(TESTS).parts[0] == "integration":
            continue
        source = path.read_text(encoding="utf-8")
        if "skipif" in source:
            prefixes |= _macos_only_prefixes(module=path.relative_to(ROOT).as_posix(), source=source)
    modules = {prefix.split("::")[0] for prefix in prefixes | RUN_TIME_CASES}
    collected = _collect(modules=modules)
    # A mark on a class pytest doesn't collect, such as a base class, reaches
    # its cases under the subclass's name, which this scan can't follow.
    unmatched = sorted(
        prefix for prefix in prefixes if not any(_marked(nodeid=nodeid, prefixes={prefix}) for nodeid in collected)
    )
    assert unmatched == [], f"these macOS-only skips mark no collected case: {unmatched}"
    macos_only = {nodeid for nodeid in collected if _marked(nodeid=nodeid, prefixes=prefixes)}
    macos_only |= RUN_TIME_CASES

    assert RUN_TIME_CASES <= collected
    assert set(NOT_REQUIRED) <= macos_only
    assert set(required_cases(ROOT)) == macos_only - set(NOT_REQUIRED)
