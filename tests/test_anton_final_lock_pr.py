"""Exercise refresh decisions against real Git trees, and the PR lifecycle."""

import importlib.util
import json
import re
from pathlib import Path
import subprocess
import sys

import pytest

SPEC = importlib.util.spec_from_file_location(
    "anton_final_lock_pr", Path(__file__).resolve().parents[1] / "scripts/anton_final_lock_pr.py"
)
pr = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pr)
TITLE = "fix(deps): lock anton-agent's final 1.0 instead of 1.0rc1"
FLOOR = '[project]\ndependencies = ["anton-agent>={},<3"]\n'
REAL_LOCK = pr.lock


@pytest.fixture(autouse=True)
def lock_through_run(monkeypatch):
    # Send the lock through pr.run, which most tests replace; the lock's own tests use REAL_LOCK.
    monkeypatch.setattr(pr, "lock", lambda version: pr.run("uv", "lock", "--upgrade-package", f"anton-agent=={version}"))


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pr.run("git", "init", "-q")
    pr.run("git", "config", "user.name", "Test")
    pr.run("git", "config", "user.email", "test@example.com")
    (tmp_path / "cowork").mkdir()
    write_lock("1.0rc1", "1")
    Path("pyproject.toml").write_text(FLOOR.format("1.0rc1"))
    pr.run("git", "add", ".")
    pr.run("git", "commit", "-qm", "base")
    return pr.run("git", "rev-parse", "HEAD")


def write_lock(anton, other):
    text = f"anton-agent=={anton}\nother=={other}\n"
    Path("uv.lock").write_text(text)
    Path("cowork/release-requirements.txt").write_text(text)


def test_identical_proposal_does_not_restart_ci(repo):
    write_lock("1.0", "1")
    assert pr.prepare_commit(repo, "", "bump")
    previous = pr.run("git", "rev-parse", "HEAD")
    pr.run("git", "checkout", "--detach", repo)
    write_lock("1.0", "1")
    assert not pr.prepare_commit(repo, previous, "bump")
    assert pr.run("git", "rev-parse", "HEAD") == repo


def test_moved_staging_refreshes_same_version_and_preserves_other_changes(repo):
    write_lock("1.0", "1")
    pr.prepare_commit(repo, "", "same title")
    previous = pr.run("git", "rev-parse", "HEAD")
    pr.run("git", "checkout", "--detach", repo)
    write_lock("1.0rc1", "2")
    pr.run("git", "commit", "-qam", "another dependency")
    base = pr.run("git", "rev-parse", "HEAD")
    write_lock("1.0", "2")
    assert pr.prepare_commit(base, previous, "same title")
    assert pr.run("git", "rev-parse", "HEAD^") == base
    assert "other==2" in pr.run("git", "show", "HEAD:uv.lock")


def test_same_parent_but_changed_resolution_refreshes(repo):
    write_lock("1.0", "1")
    pr.prepare_commit(repo, "", "bump")
    previous = pr.run("git", "rev-parse", "HEAD")
    pr.run("git", "checkout", "--detach", repo)
    write_lock("1.0.post1", "1")
    assert pr.prepare_commit(repo, previous, "new final")


def test_empty_relock_is_refused(repo):
    with pytest.raises(RuntimeError, match="no change"):
        pr.prepare_commit(repo, "", "empty")


@pytest.mark.parametrize("frozen, reason", [
    ("true", "staging is frozen and locks `1.0`"), ("false", "anton has no newer release candidate"),
])
def test_an_open_pr_with_nothing_to_propose_is_closed(monkeypatch, frozen, reason):
    calls = []
    bot = "123+test[bot]@users.noreply.github.com"
    def run(*args):
        calls.append(args)
        if args[:3] == ("git", "rev-parse", "HEAD"):
            return "base"
        if args[:3] == ("gh", "pr", "list"):
            return '[{"number": 42}]'
        if args[:2] == ("git", "log"):
            return f"{bot} {bot}"
        return "123" if args[:2] == ("gh", "api") else ""
    monkeypatch.setattr(pr, "run", run)
    monkeypatch.setattr(pr, "remote_head", lambda branch: "base")
    for key, value in {"REPO": "mindsdb/cowork-server", "BRANCH": "bot/anton-final-lock",
                       "LOCKED": "1.0", "VERSION": "", "FROZEN": frozen, "APP_SLUG": "test"}.items():
        monkeypatch.setenv(key, value)
    pr.main()
    closes = [c for c in calls if c[:3] == ("gh", "pr", "close")]
    assert len(closes) == 1 and reason in closes[0][-1]


def test_staging_race_stops_before_any_pr_mutation(monkeypatch):
    monkeypatch.setenv("REPO", "mindsdb/cowork-server")
    monkeypatch.setenv("BRANCH", "bot/anton-final-lock")
    monkeypatch.setenv("LOCKED", "1.0rc1")
    monkeypatch.setattr(pr, "run", lambda *args: "old-base")
    monkeypatch.setattr(pr, "remote_head", lambda branch: "new-base")
    with pytest.raises(RuntimeError, match="Staging moved"):
        pr.main()


def test_explicit_lease_rejects_concurrent_branch_edit(repo, tmp_path):
    remote = tmp_path / "remote.git"
    pr.run("git", "init", "--bare", "-q", str(remote))
    pr.run("git", "remote", "add", "origin", str(remote))
    pr.run("git", "push", "origin", "HEAD:refs/heads/bot/anton-final-lock")
    write_lock("1.0", "1")
    pr.prepare_commit(repo, "", "bump")
    pr.run("git", "push", "origin", "HEAD:refs/heads/bot/anton-final-lock")
    with pytest.raises(subprocess.CalledProcessError):
        pr.run("git", "push", f"--force-with-lease=refs/heads/bot/anton-final-lock:{repo}",
               "origin", f"{repo}:refs/heads/bot/anton-final-lock")


def test_reconcile_pushes_once_then_refreshes_from_new_staging(repo, tmp_path, monkeypatch):
    remote = tmp_path / "remote.git"
    pr.run("git", "init", "--bare", "-q", str(remote))
    pr.run("git", "remote", "add", "origin", str(remote))
    pr.run("git", "push", "origin", "HEAD:refs/heads/staging")
    real_run, calls = pr.run, []
    def run(*args):
        if args[0] != "gh":
            return real_run(*args)
        calls.append(args)
        if args[1:3] == ("pr", "list"):
            if "closed" in args:
                return "[]"
            return '[{"number": 42}]' if any(c[1:3] == ("pr", "create") for c in calls) else '[]'
        if args[1] == "api":
            return "123"
        return ""
    monkeypatch.setattr(pr, "run", run)
    for key, value in {"REPO": "mindsdb/cowork-server", "BRANCH": "bot/anton-final-lock",
                       "LOCKED": "1.0rc1", "VERSION": "1.0", "APP_SLUG": "test",
                       "RUNNER_TEMP": str(tmp_path)}.items():
        monkeypatch.setenv(key, value)
    write_lock("1.0", "1")
    pr.main()
    first = pr.remote_head("bot/anton-final-lock")
    pr.run("git", "checkout", "--detach", repo)
    write_lock("1.0", "1")
    pr.main()
    assert pr.remote_head("bot/anton-final-lock") == first
    assert sum(c[1:3] == ("pr", "create") for c in calls) == 1
    pr.run("git", "reset", "--hard", repo)
    write_lock("1.0rc1", "2")
    pr.run("git", "commit", "-qam", "staging moves")
    base = pr.run("git", "rev-parse", "HEAD")
    pr.run("git", "push", "origin", "HEAD:refs/heads/staging")
    write_lock("1.0", "2")
    pr.main()
    assert pr.remote_head("bot/anton-final-lock") != first
    assert pr.run("git", "rev-parse", "HEAD^") == base
    assert "other==2" in pr.run("git", "show", "HEAD:uv.lock")


@pytest.mark.parametrize("closed, proposes", [
    # Closed unmerged with this exact title: declined, so not reopened.
    ([{"number": 7, "title": TITLE, "mergedAt": None}], False),
    # Merged earlier, or a different final or candidate: still proposed.
    ([{"number": 7, "title": TITLE, "mergedAt": "2026-11-16T00:00:00Z"}], True),
    ([{"number": 7, "title": TITLE.replace("1.0rc1", "0.9rc1"), "mergedAt": None}], True),
    ([], True),
])
@pytest.mark.parametrize("closer, active", [("reviewer", False), ("test[bot]", False), ("reviewer", True)])
def test_a_declined_proposal_is_not_reopened(repo, tmp_path, monkeypatch, closed, proposes, closer, active):
    remote = tmp_path / "remote.git"
    pr.run("git", "init", "--bare", "-q", str(remote))
    pr.run("git", "remote", "add", "origin", str(remote))
    pr.run("git", "push", "origin", "HEAD:refs/heads/staging")
    real_run, calls = pr.run, []
    def run(*args):
        if args[0] != "gh":
            return real_run(*args)
        calls.append(args)
        if args[1:3] == ("pr", "list"):
            return json.dumps(closed) if "closed" in args else ('[{"number": 42}]' if active else "[]")
        if args[1] == "api" and args[2].startswith("repos/"):
            return closer
        return "123" if args[1] == "api" else ""
    monkeypatch.setattr(pr, "run", run)
    for key, value in {"REPO": "mindsdb/cowork-server", "BRANCH": "bot/anton-final-lock",
                       "LOCKED": "1.0rc1", "VERSION": "1.0", "APP_SLUG": "test",
                       "RUNNER_TEMP": str(tmp_path)}.items():
        monkeypatch.setenv(key, value)
    write_lock("1.0", "1")
    pr.main()
    expected = proposes or closer == "test[bot]" or active
    action = "edit" if active else "create"
    assert any(c[1:3] == ("pr", action) for c in calls) == expected
    assert bool(pr.remote_head("bot/anton-final-lock")) == expected
    if active:
        assert not any(c[1:3] == ("pr", "list") and "closed" in c for c in calls)


@pytest.mark.parametrize("new_locked, expected", [("1.1rc1", "1.2rc1"), ("1.1", "1.2rc1"), ("1.2rc1", "")])
def test_retry_uses_fresh_staging_lock_and_replaces_old_decision(repo, tmp_path, monkeypatch, new_locked, expected):
    remote = tmp_path / "remote.git"
    pr.run("git", "init", "--bare", "-q", str(remote))
    pr.run("git", "remote", "add", "origin", str(remote))
    # A merge lands while the original attempt waits for PyPI.
    write_lock(new_locked, "2")
    pr.run("git", "commit", "-qam", "staging advances during wait")
    fresh = pr.run("git", "rev-parse", "HEAD")
    pr.run("git", "push", "origin", "HEAD:refs/heads/staging")
    pr.run("git", "checkout", "--detach", repo)
    write_lock("1.0", "1")
    # Also cover a race detected after prepare_commit has created a local commit.
    pr.prepare_commit(repo, "", "obsolete generated bump")
    monkeypatch.setattr(pr.selection, "CONTRACT", tmp_path / "cowork/release-requirements.txt")
    announcements = []
    def releases(announced):
        announcements.append(announced)
        return {"1.0": [{"yanked": False}], "1.1": [{"yanked": False}], "1.2rc1": [{"yanked": False}]}
    monkeypatch.setattr(pr.selection, "releases_listing", releases)
    real_run, calls = pr.run, []
    def run(*args):
        calls.append(args)
        if args[0] == "git":
            return real_run(*args)
        if args[0] == "uv":
            assert args == ("uv", "lock", "--upgrade-package", f"anton-agent=={expected}")
            assert pr.run("git", "rev-parse", "HEAD") == fresh
            write_lock(expected, "2")
            return ""
        if args[0] == sys.executable:
            return ""
        if args[:3] == ("gh", "pr", "list"):
            return "[]" if expected or "closed" in args else '[{"number": 42}]'
        return "123" if args[1] == "api" else ""
    monkeypatch.setattr(pr, "run", run)
    for key, value in {"REPO": "mindsdb/cowork-server", "BRANCH": "bot/anton-final-lock",
                       "LOCKED": "1.0rc1", "VERSION": "1.0", "APP_SLUG": "test",
                       "ANNOUNCED_VERSION": "1.1", "FROZEN": "false",
                       "RUNNER_TEMP": str(tmp_path)}.items():
        monkeypatch.setenv(key, value)
    pr.retry_staging()
    assert pr.os.environ["LOCKED"] == new_locked
    assert pr.os.environ["VERSION"] == expected
    # Outside the freeze an announced final isn't waited for.
    assert announcements == [None]
    if expected:
        assert pr.remote_head("bot/anton-final-lock") == pr.run("git", "rev-parse", "HEAD")
        assert pr.run("git", "rev-parse", "HEAD^") == fresh
        assert "other==2" in pr.run("git", "show", "HEAD:uv.lock")
        # A candidate leaves the floor alone.
        assert pr.run("git", "show", "HEAD:pyproject.toml") == FLOOR.format("1.0rc1").strip()
        assert (sys.executable, "scripts/release_contract.py") in calls
        assert (sys.executable, "scripts/release_contract.py", "--check") in calls
    else:
        assert not pr.remote_head("bot/anton-final-lock")
        assert any(c[:3] == ("gh", "pr", "close") for c in calls)
        assert not any(c[0] == "uv" for c in calls)


def test_repeated_staging_changes_stop_after_three_attempts(monkeypatch):
    calls, refreshes = [], []
    def reconcile():
        calls.append(1)
        raise pr.StagingMoved("Staging moved")
    monkeypatch.setattr(pr, "main", reconcile)
    monkeypatch.setattr(pr, "refresh_staging", lambda: refreshes.append(1))
    with pytest.raises(pr.StagingMoved):
        pr.retry_staging()
    assert len(calls) == 3
    assert len(refreshes) == 2


def test_relock_raises_a_candidate_floor_before_locking(repo, monkeypatch):
    calls = []
    def run(*args):
        calls.append(args)
        if args[0] == "uv":
            assert Path("pyproject.toml").read_text() == FLOOR.format("1.0")
        return ""
    monkeypatch.setattr(pr, "run", run)
    pr.relock("1.0")
    assert calls == [
        ("uv", "lock", "--upgrade-package", "anton-agent==1.0"),
        (sys.executable, "scripts/release_contract.py"),
        (sys.executable, "scripts/release_contract.py", "--check"),
    ]


def test_relock_drops_anton_agents_allowance_before_locking(repo, monkeypatch):
    allowance = '\n[tool.cowork.release.allow-prerelease]\nanton-agent = "1.0rc1"\n'
    Path("pyproject.toml").write_text(FLOOR.format("1.0rc1") + allowance)
    def run(*args):
        if args[0] == "uv":
            assert Path("pyproject.toml").read_text() == FLOOR.format("1.0") + "\n[tool.cowork.release.allow-prerelease]\n"
        return ""
    monkeypatch.setattr(pr, "run", run)
    pr.relock("1.0")


def test_the_raised_floor_is_committed(repo):
    Path("pyproject.toml").write_text(FLOOR.format("1.0"))
    assert pr.prepare_commit(repo, "", "floor")
    assert pr.run("git", "show", "HEAD:pyproject.toml") == FLOOR.format("1.0").strip()


def test_retry_does_not_reset_checkout_for_non_staging_failure(monkeypatch):
    def reconcile():
        raise subprocess.CalledProcessError(1, ["git", "push", "--force-with-lease"])
    def refresh():
        pytest.fail("A rejected push lease must not trigger a reset/retry")
    monkeypatch.setattr(pr, "main", reconcile)
    monkeypatch.setattr(pr, "refresh_staging", refresh)
    with pytest.raises(subprocess.CalledProcessError):
        pr.retry_staging()


def rerun_calls(monkeypatch, *, prs, runs, jobs, should_pass=True, rerun_fails=False, sleeps=None):
    """Drive rerun_release_check; `runs` and `jobs` may be lists of successive answers."""
    calls, answers = [], {"runs": list(runs) if runs and isinstance(runs[0], list) else [runs]}
    def run(*args):
        calls.append(args)
        if args[1:3] == ("pr", "list"):
            return json.dumps(prs)
        if "--method" in args:
            if rerun_fails:
                raise subprocess.CalledProcessError(1, list(args))
            return ""
        if "/jobs?" in args[2]:
            return json.dumps(jobs[args[2].split("/runs/")[1].split("/")[0]])
        current = answers["runs"][0]
        if len(answers["runs"]) > 1:
            answers["runs"].pop(0)
        return json.dumps(current)
    monkeypatch.setattr(pr, "run", run)
    monkeypatch.setattr(pr, "release_should_pass", lambda repo, sha: should_pass)
    pr.rerun_release_check("mindsdb/cowork-server", sleep=(sleeps if sleeps is not None else []).append,
                           attempts=3, interval=1)
    return [c[4] for c in calls if "--method" in c]


RELEASE_PR = [{"number": 1160, "headRefOid": "abc"}]
DONE = [{"id": 1, "status": "completed"}]


@pytest.mark.parametrize("conclusion, should_pass, reruns", [
    # A stale green: anton published a newer final since the check ran.
    ("success", False, True),
    # A stale red: staging relocked, or the final became installable.
    ("failure", True, True),
    # Current either way: no rerun, so the 50-rerun cap isn't spent.
    ("success", True, False),
    ("failure", False, False),
])
def test_the_release_check_is_rerun_only_when_out_of_date(monkeypatch, conclusion, should_pass, reruns):
    jobs = {"1": [{"id": 10, "status": "completed", "conclusion": conclusion}]}
    done = rerun_calls(monkeypatch, prs=RELEASE_PR, runs=DONE, jobs=jobs, should_pass=should_pass)
    assert done == (["repos/mindsdb/cowork-server/actions/jobs/10/rerun"] if reruns else [])


def test_the_newest_run_that_ran_the_check_is_used(monkeypatch):
    runs = [{"id": 2, "status": "completed"}, {"id": 1, "status": "completed"}]
    jobs = {"2": [{"id": 20, "status": "completed", "conclusion": "skipped"}],
            "1": [{"id": 10, "status": "completed", "conclusion": "success"}]}
    reruns = rerun_calls(monkeypatch, prs=RELEASE_PR, runs=runs, jobs=jobs, should_pass=False)
    assert reruns == ["repos/mindsdb/cowork-server/actions/jobs/10/rerun"]


def test_a_run_in_progress_is_waited_for_then_rerun(monkeypatch):
    # The check finishes in minutes while the run's tests go on; GitHub reruns only finished runs.
    running = [{"id": 1, "status": "in_progress"}]
    jobs = {"1": [{"id": 10, "status": "completed", "conclusion": "success"}]}
    sleeps = []
    reruns = rerun_calls(monkeypatch, prs=RELEASE_PR, runs=[running, running, DONE], jobs=jobs,
                         should_pass=False, sleeps=sleeps)
    assert sleeps == [1, 1]
    assert reruns == ["repos/mindsdb/cowork-server/actions/jobs/10/rerun"]


def test_a_run_that_never_finishes_is_left_to_the_next_run(monkeypatch, capsys):
    jobs = {"1": [{"id": 10, "status": "completed", "conclusion": "success"}]}
    reruns = rerun_calls(monkeypatch, prs=RELEASE_PR, runs=[{"id": 1, "status": "in_progress"}], jobs=jobs,
                         should_pass=False)
    assert reruns == []
    assert "::warning::#1160's run 1 is still in progress" in capsys.readouterr().err


@pytest.mark.parametrize("prs, jobs", [
    ([], {}),
    (RELEASE_PR, {"1": [{"id": 10, "status": "completed", "conclusion": "cancelled"}]}),
])
def test_nothing_is_rerun_without_a_release_pr_or_a_check(monkeypatch, prs, jobs):
    assert rerun_calls(monkeypatch, prs=prs, runs=DONE, jobs=jobs, should_pass=False) == []


def test_a_refused_rerun_fails_the_step(monkeypatch):
    # For example GitHub's 50-rerun cap: a stale green must not pass silently.
    jobs = {"1": [{"id": 10, "status": "completed", "conclusion": "success"}]}
    with pytest.raises(subprocess.CalledProcessError):
        rerun_calls(monkeypatch, prs=RELEASE_PR, runs=DONE, jobs=jobs, should_pass=False, rerun_fails=True)


def test_the_rerun_targets_the_release_prs_pipeline(monkeypatch):
    calls = []
    def run(*args):
        calls.append(args)
        return json.dumps(RELEASE_PR) if args[1:3] == ("pr", "list") else "[]"
    monkeypatch.setattr(pr, "run", run)
    pr.rerun_release_check("mindsdb/cowork-server")
    assert ("--base", "main", "--head", "staging") == calls[0][5:9]
    assert calls[1][2].startswith(
        "repos/mindsdb/cowork-server/actions/workflows/dev-build-deploy.yml/runs?head_sha=abc&event=pull_request")


def test_only_the_newest_final_step_is_compared(monkeypatch):
    # The pre-release step failed on its own; a rerun can't change it, so none is spent.
    steps = [{"name": "Refuse a lock that pins a pre-release", "conclusion": "failure"},
             {"name": pr.CHECK_STEP, "conclusion": "success"}]
    jobs = {"1": [{"id": 10, "status": "completed", "conclusion": "failure", "steps": steps}]}
    assert rerun_calls(monkeypatch, prs=RELEASE_PR, runs=DONE, jobs=jobs, should_pass=True) == []
    assert rerun_calls(monkeypatch, prs=RELEASE_PR, runs=DONE, jobs=jobs, should_pass=False) == [
        "repos/mindsdb/cowork-server/actions/jobs/10/rerun"]


def test_the_jobs_listing_reads_past_the_first_page(monkeypatch):
    asked = []
    def run(*args):
        asked.append(args[2])
        return json.dumps(DONE) if "/runs?" in args[2] else "[]"
    monkeypatch.setattr(pr, "run", run)
    pr.latest_check("mindsdb/cowork-server", "abc")
    assert any("jobs?filter=latest&per_page=100" in path for path in asked)


def test_a_moved_head_stops_the_wait(monkeypatch):
    heads = iter([RELEASE_PR, [{"number": 1160, "headRefOid": "def"}]])
    calls = []
    def run(*args):
        calls.append(args)
        if args[1:3] == ("pr", "list"):
            return json.dumps(next(heads))
        if "/jobs?" in args[2]:
            return json.dumps([{"id": 10, "status": "completed", "conclusion": "success"}])
        return json.dumps([{"id": 1, "status": "in_progress"}])
    monkeypatch.setattr(pr, "run", run)
    monkeypatch.setattr(pr, "release_should_pass", lambda repo, sha: False)
    pr.rerun_release_check("mindsdb/cowork-server", sleep=lambda _: None, attempts=3, interval=0)
    assert not any("--method" in c for c in calls)


def test_a_fork_pr_from_a_branch_named_staging_is_ignored(monkeypatch):
    fork = [{"number": 9, "headRefOid": "x", "isCrossRepository": True}]
    monkeypatch.setattr(pr, "run", lambda *args: json.dumps(fork + RELEASE_PR))
    assert pr.release_pr("mindsdb/cowork-server") == (1160, "abc")


def test_the_verdict_reads_the_release_prs_own_files(monkeypatch):
    files = {
        "cowork/release-requirements.txt": "anton-agent==1.1rc1 \\\n    --hash=sha256:b\n",
        "pyproject.toml": '[project]\ndependencies = []\n[tool.cowork.release.allow-prerelease]\nanton-agent = "1.1rc1"\n',
    }
    asked = []
    def run(*args):
        asked.append(args[-1])
        return files[args[-1].split("contents/")[1].split("?")[0]]
    monkeypatch.setattr(pr, "run", run)
    listing = {"1.0": [{"yanked": False, "upload-time": "2026-12-07T00:43:00Z"}],
               "1.1rc1": [{"yanked": False, "upload-time": "2026-12-07T13:24:00Z"}]}
    monkeypatch.setattr(pr.selection, "fetch_releases", lambda: listing)
    assert pr.release_should_pass("mindsdb/cowork-server", "abc")
    assert all(path.endswith("?ref=abc") for path in asked)
    listing["1.1"] = [{"yanked": False, "upload-time": "2026-12-08T00:00:00Z"}]
    assert not pr.release_should_pass("mindsdb/cowork-server", "abc")


def test_a_frozen_retry_relocks_only_a_candidate_uploaded_before_the_final(repo, tmp_path, monkeypatch):
    """refresh_staging applies the freeze rule: upload order, not version order."""
    remote = tmp_path / "remote.git"
    pr.run("git", "init", "--bare", "-q", str(remote))
    pr.run("git", "remote", "add", "origin", str(remote))
    write_lock("1.0.1rc1", "1")
    pr.run("git", "commit", "-qam", "candidate cut after the final")
    pr.run("git", "push", "origin", "HEAD:refs/heads/staging")
    monkeypatch.setattr(pr.selection, "CONTRACT", tmp_path / "cowork/release-requirements.txt")
    listing = {"1.0": [{"yanked": False, "upload-time": "2026-12-07T00:43:00Z"}],
               "1.0.1rc1": [{"yanked": False, "upload-time": "2026-12-07T13:24:00Z"}]}
    monkeypatch.setattr(pr.selection, "releases_listing", lambda announced: listing)
    monkeypatch.setattr(pr, "relock", lambda version: None)
    for frozen, expected in (("false", ""), ("true", "")):
        monkeypatch.setenv("FROZEN", frozen)
        pr.refresh_staging()
        assert pr.os.environ["VERSION"] == expected
    # Uploaded before the final: the freeze relocks it.
    listing["1.0.1rc1"] = [{"yanked": False, "upload-time": "2026-12-06T21:00:00Z"}]
    pr.refresh_staging()
    assert pr.os.environ["VERSION"] == "1.0"
    monkeypatch.setenv("FROZEN", "false")
    pr.refresh_staging()
    assert pr.os.environ["VERSION"] == ""


ALLOWED = '\n[tool.cowork.release.allow-prerelease]\nanton-agent = "{}"\n'


@pytest.mark.parametrize("allowance, kept", [("1.0rc1", False), ("1.1rc1", True), (None, False)])
def test_a_candidate_relock_keeps_the_floor_and_drops_a_stale_allowance(repo, monkeypatch, allowance, kept):
    start = FLOOR.format("1.0rc1") + (ALLOWED.format(allowance) if allowance else "")
    Path("pyproject.toml").write_text(start)
    def run(*args):
        if args[0] == "uv":
            text = Path("pyproject.toml").read_text()
            assert text.startswith(FLOOR.format("1.0rc1"))
            assert ('anton-agent = "1.1rc1"' in text) is kept
        return ""
    monkeypatch.setattr(pr, "run", run)
    pr.relock("1.1rc1")


def reconcile(repo, tmp_path, monkeypatch, version):
    remote = tmp_path / "remote.git"
    pr.run("git", "init", "--bare", "-q", str(remote))
    pr.run("git", "remote", "add", "origin", str(remote))
    pr.run("git", "push", "origin", "HEAD:refs/heads/staging")
    real_run, calls = pr.run, []
    def run(*args):
        if args[0] != "gh":
            return real_run(*args)
        calls.append(args)
        if args[1:3] == ("pr", "list"):
            return "[]"
        return "123" if args[1] == "api" else ""
    monkeypatch.setattr(pr, "run", run)
    output = tmp_path / "output"
    for key, value in {"REPO": "mindsdb/cowork-server", "BRANCH": "bot/anton-final-lock",
                       "LOCKED": "1.0rc1", "VERSION": version, "APP_SLUG": "test",
                       "RUNNER_TEMP": str(tmp_path), "GITHUB_OUTPUT": str(output)}.items():
        monkeypatch.setenv(key, value)
    write_lock(version, "1")
    pr.main()
    return calls, output


def test_a_candidate_proposal_says_the_app_merges_it(repo, tmp_path, monkeypatch):
    calls, _ = reconcile(repo, tmp_path, monkeypatch, "1.1rc1")
    create = next(c for c in calls if c[1:3] == ("pr", "create"))
    assert create[create.index("--title") + 1] == (
        "fix(deps): lock anton-agent's release candidate 1.1rc1 instead of 1.0rc1")
    body = Path(create[create.index("--body-file") + 1]).read_text()
    assert not re.search(r"\b[A-Z]+-\d+\b", body)
    assert "release-train App once every check passes" in body


def test_the_reconcile_names_the_commit_it_built_and_then_confirms_it(repo, tmp_path, monkeypatch):
    _, output = reconcile(repo, tmp_path, monkeypatch, "1.1rc1")
    head = pr.remote_head("bot/anton-final-lock")
    assert output.read_text() == f"head={head}\n"
    # The next run finds the same proposal on the same staging and names it again.
    pr.run("git", "checkout", "--detach", repo)
    write_lock("1.1rc1", "1")
    pr.main()
    assert output.read_text() == f"head={head}\nhead={head}\n"


LOCK_TEXT = "anton-agent=={} \\\n    --hash=sha256:b\nother==1 \\\n    --hash=sha256:c\n"
GOOD = {
    "pr": [{"number": 50, "headRefOid": "h1", "title": "lock rc", "isCrossRepository": False}],
    "locks": {"h1": LOCK_TEXT.format("1.1rc1"), "s1": LOCK_TEXT.format("1.0rc1")},
    "commits": [{"sha": "h1", "parents": ["s1"]}],
    "files": ["uv.lock", "cowork/release-requirements.txt"],
    "staging": "s1",
    "blobs": {},
    "required": [{"context": "macos-unit-tests", "app": 15368}, {"context": "migration-freshness", "app": 15368}],
    "checks": None,
    "statuses": [{"context": "security/snyk (MindsDB)", "state": "success"}],
    "frozen": "false",
}


def checks(**conclusions):
    """Check runs on the head, oldest first; a None conclusion is still running."""
    named = {"PR tests": "success", "macos-unit-tests": "success", "migration-freshness": "success",
             "final-release-lock": "skipped", **conclusions}
    return [{"id": i, "name": n, "status": "in_progress" if c is None else "completed", "conclusion": c,
             "app": 15368} for i, (n, c) in enumerate(named.items())]


def merge_with(monkeypatch, proposed="h1", refuse=None, sleeps=None, **changes):
    """Drive merge_candidate against a fake GitHub; returns the merge requests made."""
    state = {**GOOD, "checks": [checks()], **changes}
    def run(*args):
        path = next((a for a in args[2:] if a.startswith("repos/")), "")
        if args[1:3] == ("pr", "list"):
            reads = state.get("pr_reads")
            return json.dumps(reads.pop(0) if reads else state["pr"])
        if "contents/cowork/release-requirements.txt?ref=" in path:
            return state["locks"][path.rsplit("=", 1)[1]]
        if "/contents" in path:
            commit = path.rsplit("=", 1)[1]
            names = ["cowork/release-requirements.txt"] if "contents/cowork?" in path else ["pyproject.toml", "uv.lock"]
            return json.dumps([{"path": n, "sha": state["blobs"].get((commit, n), n)} for n in names])
        if path.endswith("/commits"):
            return json.dumps(state["commits"])
        if path.endswith("/files"):
            return json.dumps(state["files"])
        if path.endswith("git/ref/heads/staging"):
            return state["staging"]
        if path.endswith("rules/branches/staging"):
            return json.dumps(state["required"])
        if "/check-runs" in path:
            current = state["checks"][0]
            if len(state["checks"]) > 1:
                state["checks"].pop(0)
            return "\n".join(json.dumps(check) for check in current)
        if path.endswith("/status"):
            return json.dumps(state["statuses"])
        if path.endswith("properties/values"):
            return state["frozen"]
        raise AssertionError(args)
    merges = []
    def fake_run(args, capture_output, text, env):
        merges.append((args, env["GH_TOKEN"]))
        return subprocess.CompletedProcess(args, 1 if refuse else 0, "", refuse or "")
    monkeypatch.setattr(pr, "run", run)
    monkeypatch.setattr(pr.subprocess, "run", fake_run)
    monkeypatch.setenv("MERGE_TOKEN", "app-token")
    pr.merge_candidate("mindsdb/cowork-server", "bot/anton-final-lock", proposed,
                       sleep=(sleeps if sleeps is not None else []).append, attempts=3, interval=1)
    return merges


def test_a_green_candidate_pr_is_merged_by_the_app(monkeypatch):
    [(args, token)] = merge_with(monkeypatch)
    assert token == "app-token"
    assert args[:5] == ["gh", "api", "--method", "PUT", "repos/mindsdb/cowork-server/pulls/50/merge"]
    assert "sha=h1" in args and "merge_method=squash" in args and "commit_title=lock rc (#50)" in args


def test_the_merge_waits_for_running_checks(monkeypatch):
    sleeps = []
    merges = merge_with(monkeypatch, sleeps=sleeps, checks=[checks(**{"PR tests": None}), checks()])
    assert sleeps == [1] and len(merges) == 1


def test_a_staging_move_that_leaves_the_lock_files_alone_still_merges(monkeypatch):
    assert len(merge_with(monkeypatch, staging="s2")) == 1


def test_the_newest_run_of_a_check_counts(monkeypatch):
    rerun = checks(**{"PR tests": "failure"}) + [
        {"id": 99, "name": "PR tests", "status": "completed", "conclusion": "success", "app": 15368}]
    assert len(merge_with(monkeypatch, checks=[rerun])) == 1


@pytest.mark.parametrize("proposed, changes", [
    # No open PR, or its head isn't the commit this run built (a person pushed).
    ("h1", {"pr": []}),
    ("", {}),
    ("h0", {}),
    # A final relock waits for a person.
    ("h1", {"locks": {"h1": LOCK_TEXT.format("1.1"), "s1": LOCK_TEXT.format("1.0rc1")}}),
    # The candidate moves another pin.
    ("h1", {"locks": {"h1": LOCK_TEXT.format("1.1rc1").replace("other==1", "other==2"),
                      "s1": LOCK_TEXT.format("1.0rc1")}}),
    # More than the bot's one commit, or a file besides the lock files.
    ("h1", {"commits": [{"sha": "h0", "parents": ["s1"]}, {"sha": "h1", "parents": ["h0"]}]}),
    ("h1", {"files": ["uv.lock", ".github/workflows/x.yml"]}),
    # Removing a person's allowance from pyproject.toml is theirs to undo.
    ("h1", {"files": ["uv.lock", "cowork/release-requirements.txt", "pyproject.toml"]}),
    # A green status can't stand in for a required check run from its app.
    ("h1", {"checks": [checks(**{"macos-unit-tests": "failure"})],
            "statuses": [{"context": "macos-unit-tests", "state": "success"}]}),
    ("h1", {"checks": [[c for c in checks() if c["name"] != "PR tests"]],
            "statuses": [{"context": "PR tests", "state": "success"}]}),
    ("h1", {"pr": [{**GOOD["pr"][0], "latestReviews": [{"state": "CHANGES_REQUESTED"}]}]}),
    # Staging changed a lock file since the PR's parent.
    ("h1", {"staging": "s2", "blobs": {("s2", "uv.lock"): "newer"}}),
    # A check failed or never finished, a required one is missing or skipped, or a status isn't green.
    ("h1", {"checks": [checks(**{"PR tests": "failure"})]}),
    ("h1", {"checks": [checks(codeql="cancelled")]}),
    ("h1", {"checks": [checks(**{"PR tests": None})]}),
    ("h1", {"checks": [checks(**{"PR tests": "skipped"})]}),
    ("h1", {"checks": [[c for c in checks() if c["name"] != "macos-unit-tests"]]}),
    ("h1", {"checks": [[{**c, "app": 1} if c["name"] == "macos-unit-tests" else c for c in checks()]]}),
    ("h1", {"statuses": [{"context": "security/snyk (MindsDB)", "state": "pending"}]}),
    ("h1", {"statuses": [{"context": "security/snyk (MindsDB)", "state": "failure"}]}),
    # The freeze started while the checks ran.
    ("h1", {"frozen": "true"}),
])
def test_the_app_merges_nothing_unsafe(monkeypatch, proposed, changes):
    assert merge_with(monkeypatch, proposed=proposed, **changes) == []


@pytest.mark.parametrize("refuse", [
    "gh: Pull Request is not mergeable (HTTP 405)",
    "gh: Base branch was modified. Review and try the merge again. (HTTP 405)",
    "gh: Head branch was modified. Review and try the merge again. (HTTP 409)",
])
def test_a_merge_github_isnt_ready_for_is_left_to_the_next_run(monkeypatch, capsys, refuse):
    merge_with(monkeypatch, refuse=refuse)
    assert "::warning::GitHub didn't merge #50 yet" in capsys.readouterr().err


@pytest.mark.parametrize("refuse", [
    "gh: Resource not accessible by integration (HTTP 403)",
    # The App lost its ruleset bypass: retrying hourly would hide it.
    "gh: Repository rule violations found (HTTP 405)",
])
def test_a_refused_merge_fails_the_step(monkeypatch, refuse):
    with pytest.raises(subprocess.CalledProcessError):
        merge_with(monkeypatch, refuse=refuse)


@pytest.mark.parametrize("later", [
    {"reviewDecision": "CHANGES_REQUESTED"},
    {"latestReviews": [{"state": "CHANGES_REQUESTED"}]},
    {"isDraft": True},
    {"headRefOid": "h2"},
])
def test_a_person_acting_while_the_checks_run_stops_the_merge(monkeypatch, later):
    first = GOOD["pr"]
    merges = merge_with(monkeypatch, checks=[checks(**{"PR tests": None}), checks()],
                        pr_reads=[first, [{**first[0], **later}]])
    assert merges == []


def test_other_pin_changes_are_named():
    before = "anton-agent==1.0rc1 \\\n    --hash=sha256:a\nother==1 \\\n    --hash=sha256:b\ngone==3\n"
    after = "anton-agent==1.1rc1 \\\n    --hash=sha256:c\nother==2 \\\n    --hash=sha256:d\nnew==1\n"
    assert pr.other_pin_changes(before, after) == [
        "removed `gone==3`", "removed `other==1`", "added `new==1`", "added `other==2`"]


@pytest.mark.parametrize("after", [
    # Only the Intel-Mac pin of a package pinned per platform moves.
    "cryptography==49.0.0 ; platform_machine == 'x86_64' and sys_platform == 'darwin'\n"
    "cryptography==50.0.0 ; platform_machine != 'x86_64' or sys_platform != 'darwin'\n",
    # Only a marker changes.
    "cryptography==48.0.1 ; sys_platform == 'win32'\n"
    "cryptography==50.0.0 ; platform_machine != 'x86_64' or sys_platform != 'darwin'\n",
])
def test_a_change_to_one_of_a_packages_platform_pins_counts(after):
    before = ("cryptography==48.0.1 ; platform_machine == 'x86_64' and sys_platform == 'darwin'\n"
              "cryptography==50.0.0 ; platform_machine != 'x86_64' or sys_platform != 'darwin'\n")
    assert pr.other_pin_changes(before, after)
    assert not pr.other_pin_changes(before, before)


def test_a_staging_move_that_leaves_the_lock_files_alone_keeps_the_proposal(repo):
    write_lock("1.0", "1")
    pr.prepare_commit(repo, "", "bump")
    previous = pr.run("git", "rev-parse", "HEAD")
    pr.run("git", "checkout", "--detach", repo)
    Path("README.md").write_text("an unrelated change")
    pr.run("git", "add", "README.md")
    pr.run("git", "commit", "-qm", "unrelated")
    base = pr.run("git", "rev-parse", "HEAD")
    write_lock("1.0", "1")
    assert not pr.prepare_commit(base, previous, "bump")


def test_an_open_pr_a_person_pushed_to_is_left_alone(repo, tmp_path, monkeypatch):
    _, output = reconcile(repo, tmp_path, monkeypatch, "1.1rc1")
    pr.run("git", "checkout", "-q", "--detach", pr.remote_head("bot/anton-final-lock"))
    pr.run("git", "-c", "user.email=dev@example.com", "commit", "-q", "--allow-empty", "-m", "fix a test")
    pr.run("git", "push", "-q", "origin", "HEAD:refs/heads/bot/anton-final-lock")
    taken = pr.remote_head("bot/anton-final-lock")
    pr.run("git", "checkout", "-q", "--detach", repo)
    write_lock("1.2rc1", "1")
    monkeypatch.setenv("VERSION", "1.2rc1")
    real_run = pr.run
    monkeypatch.setattr(pr, "run", lambda *args: '[{"number": 42}]' if args[1:3] == ("pr", "list")
                        else ("123" if args[:2] == ("gh", "api") else real_run(*args)))
    pr.main()
    assert pr.remote_head("bot/anton-final-lock") == taken
    assert output.read_text().count("head=") == 1


def test_the_candidate_body_hands_other_pin_changes_to_a_person():
    body = pr.candidate_body("1.0rc1", "1.1rc1", ["added `other==2`"])
    assert "a person reviews and merges it" in body and "- added `other==2`" in body
    assert "release-train App" not in body


def test_the_candidate_body_says_the_app_merges_it():
    assert "release-train App" in pr.candidate_body("1.0rc1", "1.1rc1", [])


def test_bot_bodies_name_no_ticket():
    # Linear links a PR that names a ticket ID and reopens the ticket.
    bodies = [pr.final_body("1.0rc1", "1.0"), pr.candidate_body("1.0rc1", "1.1rc1", ["added `x==1`"])]
    assert not any(re.search(r"\b[A-Z]+-\d+\b", b) for b in bodies)


CANDIDATE_TITLE = "fix(deps): lock anton-agent's release candidate 1.1rc1 instead of 1.0rc1"


@pytest.mark.parametrize("version, title, proposes", [
    # The bot merged this candidate and staging moved back, for example by a revert: leave it.
    ("1.1rc1", CANDIDATE_TITLE, False),
    # A merged final relock is still proposed again, as before; a person merges it.
    ("1.0", TITLE, True),
])
def test_a_merged_proposal_staging_moved_off(repo, tmp_path, monkeypatch, version, title, proposes):
    remote = tmp_path / "remote.git"
    pr.run("git", "init", "--bare", "-q", str(remote))
    pr.run("git", "remote", "add", "origin", str(remote))
    pr.run("git", "push", "origin", "HEAD:refs/heads/staging")
    real_run, calls = pr.run, []
    merged = [{"number": 7, "title": title, "mergedAt": "2026-12-18T00:00:00Z"}]
    def run(*args):
        if args[0] != "gh":
            return real_run(*args)
        calls.append(args)
        if args[1:3] == ("pr", "list"):
            return json.dumps(merged) if "closed" in args else "[]"
        return "123" if args[1] == "api" else ""
    monkeypatch.setattr(pr, "run", run)
    for key, value in {"REPO": "mindsdb/cowork-server", "BRANCH": "bot/anton-final-lock",
                       "LOCKED": "1.0rc1", "VERSION": version, "APP_SLUG": "test",
                       "RUNNER_TEMP": str(tmp_path)}.items():
        monkeypatch.setenv(key, value)
    write_lock(version, "1")
    pr.main()
    assert any(c[1:3] == ("pr", "create") for c in calls) is proposes


def take_over(repo, tmp_path, monkeypatch):
    """A bot candidate PR #42 that a person then pushed a commit to."""
    reconcile(repo, tmp_path, monkeypatch, "1.1rc1")
    pr.run("git", "checkout", "-q", "--detach", pr.remote_head("bot/anton-final-lock"))
    pr.run("git", "-c", "user.email=dev@example.com", "commit", "-q", "--allow-empty", "-m", "fix a test")
    pr.run("git", "push", "-q", "origin", "HEAD:refs/heads/bot/anton-final-lock")
    pr.run("git", "checkout", "-q", "--detach", repo)
    real_run, calls = pr.run, []
    def run(*args):
        if args[0] != "gh":
            return real_run(*args)
        calls.append(args)
        if args[1:3] == ("pr", "list"):
            return "[]" if "closed" in args else '[{"number": 42}]'
        return "123" if args[1] == "api" else ""
    monkeypatch.setattr(pr, "run", run)
    return pr.remote_head("bot/anton-final-lock"), calls


def test_outside_the_freeze_a_taken_over_pr_is_left_with_a_warning(repo, tmp_path, monkeypatch, capsys):
    taken, calls = take_over(repo, tmp_path, monkeypatch)
    write_lock("1.2rc1", "1")
    monkeypatch.setenv("VERSION", "1.2rc1")
    pr.main()
    assert pr.remote_head("bot/anton-final-lock") == taken
    assert not any(c[1:3] in (("pr", "close"), ("pr", "edit"), ("pr", "create")) for c in calls)
    assert "::warning::#42 has a commit from someone else" in capsys.readouterr().err


def test_the_freezes_final_relock_replaces_a_taken_over_candidate_pr(repo, tmp_path, monkeypatch):
    taken, calls = take_over(repo, tmp_path, monkeypatch)
    write_lock("1.0", "1")
    monkeypatch.setenv("VERSION", "1.0")
    monkeypatch.setenv("FROZEN", "true")
    pr.main()
    assert [c[3] for c in calls if c[1:3] == ("pr", "close")] == ["42"]
    assert any(c[1:3] == ("pr", "create") for c in calls)
    assert pr.remote_head("bot/anton-final-lock") not in ("", taken)


def test_an_unchanged_proposal_is_not_edited(repo, tmp_path, monkeypatch):
    calls, _ = reconcile(repo, tmp_path, monkeypatch, "1.1rc1")
    create = next(c for c in calls if c[1:3] == ("pr", "create"))
    current = {"number": 42, "title": create[create.index("--title") + 1],
               "body": Path(create[create.index("--body-file") + 1]).read_text()}
    real_run, later = pr.run, []
    def run(*args):
        if args[0] != "gh":
            return real_run(*args)
        later.append(args)
        if args[1:3] == ("pr", "list"):
            return json.dumps([current])
        return "123" if args[1] == "api" else ""
    monkeypatch.setattr(pr, "run", run)
    pr.run("git", "checkout", "-q", "--detach", repo)
    write_lock("1.1rc1", "1")
    pr.main()
    assert not any(c[1:3] == ("pr", "edit") for c in later)


@pytest.mark.parametrize("flags", [{"isDraft": True}, {"reviewDecision": "CHANGES_REQUESTED"}])
def test_a_draft_or_changes_requested_stops_the_merge(monkeypatch, flags):
    assert merge_with(monkeypatch, pr=[{**GOOD["pr"][0], **flags}]) == []


def test_outside_the_freeze_nothing_to_propose_leaves_a_taken_over_pr_open(repo, tmp_path, monkeypatch, capsys):
    taken, calls = take_over(repo, tmp_path, monkeypatch)
    monkeypatch.setenv("VERSION", "")
    monkeypatch.setenv("FROZEN", "false")
    pr.main()
    assert not any(c[1:3] == ("pr", "close") for c in calls)
    assert "::warning::#42 has a commit from someone else" in capsys.readouterr().err


def test_a_proposal_that_drops_an_allowance_goes_to_a_person(repo, tmp_path, monkeypatch):
    Path("pyproject.toml").write_text(FLOOR.format("1.0rc1") + ALLOWED.format("1.0rc1"))
    pr.run("git", "commit", "-qam", "allow 1.0rc1")
    repo = pr.run("git", "rev-parse", "HEAD")
    Path("pyproject.toml").write_text(FLOOR.format("1.0rc1") + "\n[tool.cowork.release.allow-prerelease]\n")
    calls, _ = reconcile(repo, tmp_path, monkeypatch, "1.1rc1")
    create = next(c for c in calls if c[1:3] == ("pr", "create"))
    body = Path(create[create.index("--body-file") + 1]).read_text()
    assert "removes anton-agent's pre-release allowance" in body and "release-train App" not in body


def test_an_unchanged_proposal_keeps_its_allowance_note(repo, tmp_path, monkeypatch):
    Path("pyproject.toml").write_text(FLOOR.format("1.0rc1") + ALLOWED.format("1.0rc1"))
    pr.run("git", "commit", "-qam", "allow 1.0rc1")
    base = pr.run("git", "rev-parse", "HEAD")
    Path("pyproject.toml").write_text(FLOOR.format("1.0rc1") + "\n[tool.cowork.release.allow-prerelease]\n")
    calls, _ = reconcile(base, tmp_path, monkeypatch, "1.1rc1")
    # The next run finds the same proposal, commits nothing, and still names the allowance.
    pr.run("git", "checkout", "-q", "--detach", base)
    Path("pyproject.toml").write_text(FLOOR.format("1.0rc1") + "\n[tool.cowork.release.allow-prerelease]\n")
    write_lock("1.1rc1", "1")
    pr.main()
    last = [c for c in calls if "--body-file" in c][-1]
    assert "removes anton-agent's pre-release allowance" in Path(last[last.index("--body-file") + 1]).read_text()


UNSEEN = """  x No solution found when resolving dependencies:
  `-> Because there is no version of anton-agent==1.1 and your
      project depends on anton-agent==1.1, we can conclude that your
      project's requirements are unsatisfiable.
"""


def lock_with(monkeypatch, answers):
    calls, waits = [], []
    def fake_run(args, **kwargs):
        calls.append(tuple(args))
        code, stderr = answers.pop(0)
        return subprocess.CompletedProcess(args, code, "", stderr)
    monkeypatch.setattr(pr.subprocess, "run", fake_run)
    return calls, waits


def test_a_version_uv_cant_see_yet_is_retried_with_a_fresh_index(monkeypatch, capsys):
    calls, waits = lock_with(monkeypatch, [(1, UNSEEN), (1, UNSEEN), (0, "")])
    REAL_LOCK("1.1", sleep=waits.append)
    first = ("uv", "lock", "--upgrade-package", "anton-agent==1.1")
    retry = ("uv", "lock", "--refresh-package", "anton-agent", "--upgrade-package", "anton-agent==1.1")
    assert calls == [first, retry, retry]
    assert waits == [pr.LOCK_WAIT_SECONDS] * 2
    assert "can't see anton-agent==1.1 yet" in capsys.readouterr().err


def test_a_version_uv_never_sees_fails_after_the_last_attempt(monkeypatch):
    calls, waits = lock_with(monkeypatch, [(1, UNSEEN)] * 3)
    with pytest.raises(subprocess.CalledProcessError):
        REAL_LOCK("1.1", sleep=waits.append, attempts=3)
    assert len(calls) == 3 and len(waits) == 2


@pytest.mark.parametrize("stderr", [
    "error: Failed to parse `pyproject.toml`",
    # Another version's absence isn't the lag this waits out.
    UNSEEN.replace("anton-agent==1.1", "other==2"),
    UNSEEN.replace("anton-agent==1.1", "anton-agent==1.10"),
])
def test_any_other_lock_failure_fails_at_once(monkeypatch, capsys, stderr):
    calls, waits = lock_with(monkeypatch, [(1, stderr)])
    with pytest.raises(subprocess.CalledProcessError):
        REAL_LOCK("1.1", sleep=waits.append)
    assert len(calls) == 1 and waits == []
    assert stderr in capsys.readouterr().err
