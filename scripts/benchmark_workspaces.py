"""Exercise the local coding service in a disposable home with a fake model."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

CYCLES = 3
SHAPES = ("git", "folder_of_repos", "non_git", "legacy")
BLOCK_SIZE = 8 * 1024 * 1024
FILES = 3072
CLEANUP_TIMEOUT = 60
PREPARATION_TIMEOUT = 120


def filesystem(path: Path) -> str:
    if sys.platform == "linux":
        return subprocess.check_output(["stat", "-f", "-c", "%T", str(path)], text=True).strip()
    import psutil

    device = path.stat().st_dev
    for partition in psutil.disk_partitions(all=True):
        try:
            if Path(partition.mountpoint).stat().st_dev == device:
                return partition.fstype
        except OSError:  # e.g. an empty removable drive
            continue
    raise RuntimeError(f"Cannot identify filesystem for {path}")


def fixture(folder: Path, shape: str) -> dict:
    from tests.support.coding.service_fakes import git

    folder.mkdir()
    nested = shape in ("folder_of_repos", "legacy")
    for index in range(3):
        project = folder / f"project-{index}" if nested else folder
        project.mkdir(exist_ok=True)
        (project / ".gitignore").write_text("node_modules/\n", encoding="utf-8")
        (project / f"source-{index}.py").write_text("value = 1\n", encoding="utf-8")
        deps = project / "node_modules" / f"package-{index}"
        deps.mkdir(parents=True)
        (deps / "data.bin").write_bytes(os.urandom(BLOCK_SIZE))
        for number in range(FILES // 3):
            (deps / f"{number}.js").write_bytes(b"export default 42;\n")
        if nested or (shape == "git" and index == 2):
            git(project, "init")
            git(project, "config", "user.name", "Benchmark")
            git(project, "config", "user.email", "benchmark@example.invalid")
            git(project, "config", "maintenance.auto", "false")
            git(project, "add", ".")
            git(project, "commit", "-m", "fixture")
    return {
        "repositories": 3 if nested else int(shape == "git"),
        "ignored_small_files": FILES,
        "random_bytes": 3 * BLOCK_SIZE,
        "logical_bytes": sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()),
    }


def managed(workspaces) -> tuple[set[Path], set[Path]]:
    copies = workspaces.local_copies
    roots = (workspaces.worktrees_root, workspaces.legacy_worktrees_root, copies.legacy_copies_root)
    return (
        {item for root in roots if root.exists() for item in root.iterdir()},
        set(copies.baselines_root.iterdir()),
    )


def free(path: Path) -> int:
    return shutil.disk_usage(path).free


@contextmanager
def measure(report, cycle, workspaces, name):
    initial = managed(workspaces)
    row = {"name": name, "before": free(workspaces.worktrees_root)}
    cycle["operations"].append(row)
    start = time.perf_counter()
    try:
        yield row
    except Exception:
        row.setdefault("outcome", "error")
        raise
    finally:
        row["ms"] = round((time.perf_counter() - start) * 1000, 3)
        row["after"] = free(workspaces.worktrees_root)
        row.setdefault("outcome", "ok")
        current = managed(workspaces)
        row["new_workspaces"] = len(current[0] - initial[0])
        row["new_baselines"] = len(current[1] - initial[1])
        if row["outcome"] == "refused" and (row["new_workspaces"] or row["new_baselines"]):
            report["errors"].append(f"{name} allocated storage despite refusal")
        if row["new_workspaces"] and row["new_baselines"] and name != "seed_legacy":
            report["errors"].append(f"{name} created a workspace and baseline pair")


def settle(service, report, cycle):
    with measure(report, cycle, service.workspaces, "cleanup") as row:
        if not service.workspaces.pending_removals.wait(CLEANUP_TIMEOUT):
            row["outcome"] = "timeout"
            raise TimeoutError("cleanup did not drain")


def check_worktree(path: Path, operation: str, report: dict):
    if (path / "node_modules").exists():
        report["errors"].append(f"{operation} included ignored dependencies in the worktree")


def run_cycle(service, folder, report, cycle):
    from cowork.coding.contracts import SessionCreateRequest, SessionStatus, WorkspaceKind, WorkspaceMode
    from cowork.coding.control_errors import StateConflict
    from cowork.coding.workspace import WorkspaceError
    from tests.support.coding.service_fakes import CREDS, wait_for_turn_thread

    shape = report["shape"]
    mode = WorkspaceMode.worktree if shape in ("git", "legacy") else None
    request = SessionCreateRequest(path=str(folder), prompt="Benchmark task", workspace_mode=mode)
    ws = service.workspaces

    def operation(name):
        return measure(report, cycle, ws, name)

    with operation("seed_legacy" if shape == "legacy" else "create") as row:
        try:
            task = service.create_session(request, CREDS, "fake", "fake-model")
        except WorkspaceError as exc:
            if mode or sys.platform != "win32" or "Initialize Git" not in str(exc):
                raise
            row.update(outcome="refused", reason=str(exc))
            return
        # A full legacy seed can exceed the unit fixture's ten-second wait.
        # Include the wait in the timed operation and enforce its budget.
        deadline = time.monotonic() + PREPARATION_TIMEOUT
        while True:
            parent = service.get_session(task.id)
            if parent.status == SessionStatus.completed:
                break
            if parent.status not in (SessionStatus.ready, SessionStatus.running):
                raise RuntimeError(f"fixture turn ended with {parent.status.value}")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"fixture turn still {parent.status.value} after {PREPARATION_TIMEOUT}s")
            time.sleep(0.01)
        wait_for_turn_thread(parent.id)
        row["kind"] = parent.workspace_kind.value
        if shape == "git" and parent.workspace_kind != WorkspaceKind.git_worktree:
            raise RuntimeError("worktree request did not create a worktree")
        if shape == "legacy" and parent.workspace_kind != WorkspaceKind.local_copy:
            raise RuntimeError("legacy fixture did not create a folder copy")
    if shape == "git":
        check_worktree(Path(parent.workspace_path), "create", report)
    tasks = [parent]
    cycle["task_count"] = 1
    edit = f"cycle {cycle['number']}".encode()
    with operation("edit"):
        (Path(parent.workspace_path) / "edit.txt").write_bytes(edit)
    with operation("fork") as row:
        try:
            child = service.fork_session(parent.id, CREDS)
        except StateConflict as exc:
            if shape == "git" or not str(exc).startswith("Fork isn't available"):
                raise
            row.update(outcome="refused", reason=str(exc))
        else:
            tasks.append(child)
            row["kind"] = child.workspace_kind.value

    if shape == "git" and len(tasks) == 2:
        check_worktree(Path(tasks[1].workspace_path), "fork", report)
    cycle["task_count"] = len(tasks)
    for task in tasks:
        with operation("archive") as row:
            archived = service.set_archived(task.id, True)
            row.update(released=archived.workspace_released_at is not None, kept=archived.workspace_kept_reason)
            if shape == "git" and not row["released"]:
                report["errors"].append("archive did not release worktree")

    if shape == "git":
        settle(service, report, cycle)
        with operation("restore"):
            service.ensure_workspace(parent.id)
            if (Path(parent.workspace_path) / "edit.txt").read_bytes() != edit:
                raise RuntimeError("restore lost edit")
        check_worktree(Path(parent.workspace_path), "restore", report)
        with operation("rearchive"):
            if not service.set_archived(parent.id, True).workspace_released_at:
                report["errors"].append("restored worktree was not released")
    cycle["histories"] = [t.id for t in tasks]


def scenario_limits(budgets: dict, shape: str) -> dict:
    disk = budgets["disk_bytes"][shape]
    return {"max_peak_bytes": disk, "max_residual_bytes": disk, "max_operation_ms": budgets["max_operation_ms"]}


def summarize(report: dict, limits: dict | None):
    baseline = report["baseline"]
    rows = [row for cycle in report["cycles"] for row in cycle["operations"]]
    readings = [row[key] for row in rows for key in ("before", "after")]
    readings.extend(cycle["settled"] for cycle in report["cycles"])
    report["task_count"] = sum(c["task_count"] for c in report["cycles"])
    report["peak_bytes"] = baseline - min([baseline, *readings])
    report["residual_bytes"] = max([0, *(baseline - c["settled"] for c in report["cycles"])])
    report["operation_ms"] = max((row["ms"] for row in rows), default=0)
    if limits is not None:
        for metric in ("peak_bytes", "residual_bytes", "operation_ms"):
            limit = limits[f"max_{metric}"]
            if not math.isfinite(limit) or limit < 0:
                raise ValueError(f"invalid {metric} limit")
            if report[metric] > limit:
                report["errors"].append(f"{metric} {report[metric]} exceeds {limit}")


def benchmark(root, report, limits):
    from tests.support.coding.service_fakes import FakeEngine, close_services, copy_folders_without_git, service_with

    folder = root / "source"
    root.mkdir()
    report["fixture"] = fixture(folder, report["shape"])
    service = service_with(root, FakeEngine())
    ws = service.workspaces
    try:
        if report["shape"] == "legacy":
            copy_folders_without_git(ws)
        report["filesystem"] = filesystem(ws.worktrees_root)
        report["baseline"] = free(ws.worktrees_root)
        for number in range(1, CYCLES + 1):
            cycle = {"number": number, "operations": [], "task_count": 0, "histories": []}
            report["cycles"].append(cycle)
            try:
                run_cycle(service, folder, report, cycle)
                settle(service, report, cycle)
                cycle["histories_readable"] = 0
                for task_id in cycle["histories"]:
                    if not service.get_session(task_id).archived or not service.events(task_id).items:
                        report["errors"].append("archived history missing")
                    else:
                        cycle["histories_readable"] += 1
            finally:
                cycle["settled"] = free(ws.worktrees_root)
                cycle["residual_bytes"] = report["baseline"] - cycle["settled"]
                archive = next((op for op in cycle["operations"] if op["name"] == "archive"), None)
                if archive:
                    cleanup = next((op for op in cycle["operations"] if op["name"] == "cleanup"), None)
                    if cleanup:
                        cycle["recovered_bytes"] = cleanup["after"] - archive["before"]
                cycle["remaining_workspaces"], cycle["remaining_baselines"] = map(len, managed(ws))
                if report["shape"] != "legacy" and (cycle["remaining_workspaces"] or cycle["remaining_baselines"]):
                    report["errors"].append("managed storage remained after cleanup")
    finally:
        close_services()
        summarize(report, limits)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budgets", type=Path)
    args = parser.parse_args()
    budgets = json.loads(args.budgets.read_text(encoding="utf-8"))[sys.platform] if args.budgets else None
    with tempfile.TemporaryDirectory(prefix="cw-bench-") as tmp:
        root = Path(tmp).resolve()
        os.environ.update(
            ENV="test",
            COWORK_HOME=str(root),
            DATABASE_URI=f"sqlite:///{root / 'test.db'}",
            MASTER_KEY_PATH=str(root / "master.key"),
            COWORK_FILES_DIR=str(root / "files"),
            COWORK_SHARED_DIR=str(root / "shared"),
            COWORK_PROJECTS_DIR=str(root / "projects"),
            GIT_CONFIG_GLOBAL=os.devnull,
            GIT_CONFIG_NOSYSTEM="1",
            GIT_CEILING_DIRECTORIES=str(root),
        )
        data = dict(platform=sys.platform, filesystem=filesystem(root), cycles=CYCLES, budgets=budgets, results=[])
        for shape in SHAPES:
            limits = scenario_limits(budgets, shape) if budgets is not None else None
            report = dict(shape=shape, limits=limits, cycles=[], errors=[])
            data["results"].append(report)
            try:
                benchmark(root / shape, report, limits)
            except Exception:
                report["errors"].append(traceback.format_exc())
            args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            print(shape, report.get("peak_bytes"), report["errors"], flush=True)
        return int(any(item["errors"] for item in data["results"]))


if __name__ == "__main__":
    raise SystemExit(main())
