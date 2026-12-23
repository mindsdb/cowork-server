"""Small, deterministic checks of the workspace benchmark and regression gates."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import benchmark_workspaces as bench


@pytest.mark.parametrize(
    ("operation", "outcome", "workspace", "baseline", "fails"),
    [
        ("fork", "ok", True, True, True),
        ("seed_legacy", "ok", True, True, False),
        ("fork", "ok", True, False, False),
        ("create", "refused", False, True, True),
        ("fork", "refused", True, False, True),
        ("create", "refused", False, False, False),
    ],
)
def test_managed_storage_changes_are_checked_even_with_flat_disk_usage(
    tmp_path, monkeypatch, operation, outcome, workspace, baseline, fails
):
    monkeypatch.setattr(bench, "free", lambda _: 1024)
    ws = SimpleNamespace(
        worktrees_root=tmp_path / "workspaces",
        legacy_worktrees_root=tmp_path / "worktrees",
        local_copies=SimpleNamespace(baselines_root=tmp_path / "baselines", legacy_copies_root=tmp_path / "copies"),
    )
    ws.local_copies.baselines_root.mkdir()
    report = {"errors": []}
    cycle = {"operations": []}
    with bench.measure(report, cycle, ws, operation) as row:
        row["outcome"] = outcome
        if workspace:
            (ws.worktrees_root / "task").mkdir(parents=True)
        if baseline:
            (ws.local_copies.baselines_root / "task").mkdir()
    assert bool(report["errors"]) is fails
    assert row["before"] == row["after"] == 1024


def test_peak_and_residual_are_measured_against_original_baseline():
    report = {
        "baseline": 100,
        "cycles": [
            {"task_count": 2, "operations": [{"before": 100, "after": 70, "ms": 5}], "settled": 90},
            {"task_count": 2, "operations": [{"before": 50, "after": 65, "ms": 7}], "settled": 82},
            {"task_count": 0, "operations": [{"before": 82, "after": 95, "ms": 3}], "settled": 105},
        ],
        "errors": [],
    }
    limits = {"max_peak_bytes": 50, "max_residual_bytes": 18, "max_operation_ms": 7}
    bench.summarize(report, limits)
    assert report["errors"] == []
    assert report["task_count"] == 4
    bench.summarize(report, {key: value - 1 for key, value in limits.items()})
    assert len(report["errors"]) == 3


@pytest.mark.parametrize("platform", ["darwin", "linux", "win32"])
@pytest.mark.parametrize("shape", bench.SHAPES)
def test_disk_limits_keep_legacy_storage_separate(platform, shape):
    path = Path(bench.__file__).with_name("workspace_budgets.json")
    budgets = json.loads(path.read_text(encoding="utf-8"))[platform]
    report = {
        "baseline": (96 if platform == "win32" else 24) * 1024**2,
        "cycles": [{"task_count": 1, "operations": [], "settled": 0}],
        "errors": [],
    }
    bench.summarize(report, bench.scenario_limits(budgets, shape))
    metrics = [error.split()[0] for error in report["errors"]]
    assert metrics == ([] if shape == "legacy" else ["peak_bytes", "residual_bytes"])


def test_ignored_dependencies_fail_even_with_flat_disk_usage(tmp_path):
    report = {"errors": []}
    (tmp_path / "node_modules").mkdir()
    bench.check_worktree(tmp_path, "restore", report)
    assert report["errors"] == ["restore included ignored dependencies in the worktree"]


def test_cleanup_timeout_is_fatal_and_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "managed", lambda _: (set(), set()))
    ws = SimpleNamespace(
        worktrees_root=tmp_path,
        pending_removals=SimpleNamespace(wait=lambda timeout: False),
    )
    cycle = {"operations": []}
    with pytest.raises(TimeoutError):
        bench.settle(SimpleNamespace(workspaces=ws), {"errors": []}, cycle)
    assert cycle["operations"][0]["outcome"] == "timeout"


def test_git_cycle_releases_restores_and_preserves_history(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "FILES", 3)
    monkeypatch.setattr(bench, "BLOCK_SIZE", 256)
    monkeypatch.setattr(bench, "CYCLES", 1)
    report = {"shape": "git", "cycles": [], "errors": []}
    bench.benchmark(tmp_path / "run", report, None)
    assert report["errors"] == []
    assert report["cycles"][0]["histories_readable"] == 2
    assert [r["name"] for r in report["cycles"][0]["operations"]] == [
        "create",
        "edit",
        "fork",
        "archive",
        "archive",
        "cleanup",
        "restore",
        "rearchive",
        "cleanup",
    ]


@pytest.mark.parametrize("shape", ["folder_of_repos", "non_git", "legacy"])
def test_worktree_only_platform_refuses_plain_folders_but_exercises_legacy_tasks(tmp_path, monkeypatch, shape):
    from cowork.coding import workspace_mode

    # Exercise Windows mode selection without changing filesystem behavior.
    windows = SimpleNamespace(platform="win32")
    monkeypatch.setattr(workspace_mode, "sys", windows)
    monkeypatch.setattr(bench, "sys", windows)
    monkeypatch.setattr(bench, "FILES", 3)
    monkeypatch.setattr(bench, "BLOCK_SIZE", 256)
    monkeypatch.setattr(bench, "CYCLES", 1)
    report = {"shape": shape, "cycles": [], "errors": []}
    bench.benchmark(tmp_path / "run", report, None)
    cycle = report["cycles"][0]
    first = cycle["operations"][0]
    if shape == "legacy":
        assert first["kind"] == "local_copy"
        fork = next(op for op in cycle["operations"] if op["name"] == "fork")
        assert fork["outcome"] == "refused"
        assert fork["new_workspaces"] == fork["new_baselines"] == 0
        assert cycle["histories_readable"] == cycle["task_count"] == 1
        assert cycle["remaining_workspaces"] == cycle["remaining_baselines"] == 1
        assert report["errors"] == []
    else:
        assert first["outcome"] == "refused"
        assert cycle["remaining_workspaces"] == cycle["remaining_baselines"] == cycle["task_count"] == 0
        assert report["errors"] == []
