"""Exercise refresh decisions against real Git trees, and the PR lifecycle."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

SPEC = importlib.util.spec_from_file_location(
    "anton_final_lock_pr", Path(__file__).resolve().parents[1] / "scripts/anton_final_lock_pr.py"
)
pr = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pr)
TITLE = "fix(deps): lock anton-agent's final 1.0 instead of 1.0rc1 (ENG-4355)"
FLOOR = '[project]\ndependencies = ["anton-agent>={},<3"]\n'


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


@pytest.mark.parametrize("final, reason", [
    ("true", "which nothing replaces now"), ("false", "which no final replaces"),
])
def test_an_open_pr_with_nothing_to_propose_is_closed(monkeypatch, final, reason):
    calls = []
    def run(*args):
        calls.append(args)
        if args[:3] == ("git", "rev-parse", "HEAD"):
            return "base"
        if args[:3] == ("gh", "pr", "list"):
            return '[{"number": 42}]'
        return ""
    monkeypatch.setattr(pr, "run", run)
    monkeypatch.setattr(pr, "remote_head", lambda branch: "base")
    for key, value in {"REPO": "mindsdb/cowork-server", "BRANCH": "bot/anton-final-lock",
                       "LOCKED": "1.0", "VERSION": "", "LOCKED_FINAL": final}.items():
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


@pytest.mark.parametrize("new_locked, expected", [("1.1rc1", "1.1"), ("1.1", ""), ("1.2rc1", "")])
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
        return {"1.0": [{"yanked": False}], "1.1": [{"yanked": False}]}
    monkeypatch.setattr(pr.selection, "releases_listing", releases)
    real_run, calls = pr.run, []
    def run(*args):
        calls.append(args)
        if args[0] == "git":
            return real_run(*args)
        if args[0] == "uv":
            assert args == ("uv", "lock", "--upgrade-package", "anton-agent==1.1")
            assert pr.run("git", "rev-parse", "HEAD") == fresh
            write_lock("1.1", "2")
            return ""
        if args[0] == sys.executable:
            return ""
        if args[:3] == ("gh", "pr", "list"):
            return "[]" if expected or "closed" in args else '[{"number": 42}]'
        return "123" if args[1] == "api" else ""
    monkeypatch.setattr(pr, "run", run)
    for key, value in {"REPO": "mindsdb/cowork-server", "BRANCH": "bot/anton-final-lock",
                       "LOCKED": "1.0rc1", "VERSION": "1.0", "APP_SLUG": "test",
                       "LOCKED_FINAL": "false", "ANNOUNCED_VERSION": "1.1",
                       "RUNNER_TEMP": str(tmp_path)}.items():
        monkeypatch.setenv(key, value)
    pr.retry_staging()
    assert pr.os.environ["LOCKED"] == new_locked
    assert pr.os.environ["VERSION"] == expected
    assert pr.os.environ["LOCKED_FINAL"] == str(new_locked == "1.1").lower()
    assert announcements == ([] if new_locked == "1.1" else ["1.1"])
    if expected:
        assert pr.remote_head("bot/anton-final-lock") == pr.run("git", "rev-parse", "HEAD")
        assert pr.run("git", "rev-parse", "HEAD^") == fresh
        assert "other==2" in pr.run("git", "show", "HEAD:uv.lock")
        assert pr.run("git", "show", "HEAD:pyproject.toml") == FLOOR.format("1.1").strip()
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
