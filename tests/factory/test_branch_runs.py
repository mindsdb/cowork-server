"""Where a Start's branch step stands in each repository, as the window reads it from the run route."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest

from cowork.coding.workspace import GitRunner
from cowork.factory import work_item_branch
from cowork.factory.branch_runs import branch_run, last_branch_run
from cowork.factory.contract import FACTORY_SIGNED_IN_HEADER
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.work_item_contracts import WorkItemRepository
from tests.factory.test_work_item_branch import api, branch_name, git, local_branches  # noqa: F401


def _run(api, work_item_id: str) -> dict | None:  # noqa: F811
    response = api.http.get(f"/api/v1/factory/work-items/{work_item_id}/branch-run")
    assert response.status_code == 200, response.text
    return response.json()["run"]


def _pick(api, work_item_id: str, *names: str):  # noqa: F811
    """The person's change of the work item's repositories, as any window sends it."""
    return api.http.patch(f"/api/v1/factory/work-items/{work_item_id}", headers={FACTORY_SIGNED_IN_HEADER: "1"},
                          json={"repositories": [{"resource_id": name} for name in names]})


def _phases(run: dict | None) -> dict[str, str]:
    assert run is not None
    return {repository["resource_id"]: repository["phase"] for repository in run["repositories"]}


def test_the_run_names_each_step_while_git_runs_and_stays_after_it_ends(api, monkeypatch):  # noqa: F811
    first, second = api.repository("first"), api.repository("second")
    item = api.work_item()
    ask_id = api.ask(item)
    names = {first.checkout: "first", second.checkout: "second"}
    seen: dict[str, dict[str, str]] = {}
    run_git = GitRunner.run

    def watched(self, cwd, *args, **options):
        # Each command's own repository, as a window that reads the run during the command sees it.
        name = names[Path(cwd)]
        now = last_branch_run(work_item_id=item)
        assert now is not None and now.running and now.ask_id == ask_id
        phases = {repository.resource_id: repository.phase for repository in now.repositories}
        seen.setdefault(args[0], {})[name] = phases[name]
        if args[0] == "update-ref" and name == "first":
            seen["second while first is made"] = {"second": phases["second"]}
        return run_git(self, cwd, *args, **options)

    assert _run(api, item) is None
    monkeypatch.setattr(GitRunner, "run", watched)
    created = api.create(item, ask_id=ask_id)

    assert created.status_code == 200, created.text
    assert seen["ls-remote"] == {"first": "checking", "second": "checking"}
    assert seen["fetch"] == {"first": "fetching", "second": "fetching"}
    assert seen["update-ref"] == {"first": "making", "second": "making"}
    assert seen["second while first is made"] == {"second": "waiting"}
    ended = _run(api, item)
    assert ended == {
        "id": ended["id"], "ask_id": ask_id, "running": False, "repositories": [
            {"resource_id": "first", "repo": "example/first", "phase": "done"},
            {"resource_id": "second", "repo": "example/second", "phase": "done"},
        ],
    }


def test_a_refused_start_leaves_the_repository_that_stopped_it_failed_and_a_retry_is_a_newer_run(api):  # noqa: F811
    api.repository("first")
    second = api.repository("second")
    origin = str(second.remote)
    git(second.checkout, "remote", "set-url", "origin", str(second.remote.parent / "absent.git"))
    item = api.work_item()

    assert api.create(item).status_code == 503
    refused = _run(api, item)
    assert (refused["running"], _phases(refused)) == (False, {"first": "waiting", "second": "failed"})

    git(second.checkout, "remote", "set-url", "origin", origin)
    staging = git(second.seed, "rev-parse", "staging")
    git(second.seed, "push", "-q", "origin", ":staging")
    assert api.create(item).status_code == 503
    unfetched = _run(api, item)
    assert (unfetched["running"], _phases(unfetched)) == (False, {"first": "waiting", "second": "failed"})
    assert unfetched["id"] > refused["id"]

    git(second.seed, "push", "-q", "origin", f"{staging}:refs/heads/staging")
    assert api.create(item).status_code == 200
    assert _phases(_run(api, item)) == {"first": "done", "second": "done"}


def test_a_partial_creation_leaves_the_recorded_repository_done_and_a_retry_starts_from_there(api, monkeypatch):  # noqa: F811
    api.repository("first")
    api.repository("second")
    item = api.work_item()
    make_one = work_item_branch._make_one

    def fail_second(git_, *, name, start):
        repository = git_.checkout.repository
        if repository.resource_id == "second":
            raise work_item_branch.GitFailed([work_item_branch._failure(repository, "fixture failure")])
        return make_one(git_, name=name, start=start)

    monkeypatch.setattr(work_item_branch, "_make_one", fail_second)
    assert api.create(item).status_code == 503
    assert _phases(_run(api, item)) == {"first": "done", "second": "failed"}

    def recorded_already(git_, *, name, start):
        now = last_branch_run(work_item_id=item)
        assert now is not None and _phases(now.model_dump()) == {"first": "done", "second": "making"}
        return make_one(git_, name=name, start=start)

    monkeypatch.setattr(work_item_branch, "_make_one", recorded_already)
    assert api.create(item).status_code == 200


@pytest.mark.parametrize("stops", [False, True], ids=["every-branch-made", "one-branch-fails-too"])
def test_a_failed_record_is_failed_in_the_repositories_its_refusal_names(api, monkeypatch, stops):  # noqa: F811
    """The second repository holds the branch from a Start that stopped before it recorded it, so this Start makes it
    in the third and the fourth, and only there can it have been removed again."""
    repositories = [api.repository(name) for name in ("first", "second", "third", "fourth")]
    item = api.work_item()
    name = branch_name(item)
    locks = [repository.checkout / ".git" / "refs" / "heads" / f"{name}.lock" for repository in repositories]
    for lock in locks[1:]:
        lock.parent.mkdir(parents=True)
    # Git holds this lock while it writes the ref, so the first Start makes and records the first branch only.
    locks[1].touch()
    assert api.create(item).status_code == 503
    locks[1].unlink()
    git(repositories[1].checkout, "branch", "--no-track", name, "origin/staging")
    if stops:
        locks[3].touch()

    def locked(**_):
        raise RuntimeError("database is locked")

    with monkeypatch.context() as patched:
        patched.setattr(work_item_branch, "record_branch", locked)
        failed = api.create(item)

    named = ["third", "fourth"] if stops else ["third"]
    assert [failure["resource_id"] for failure in failed.json()["failures"]] == named
    assert _phases(_run(api, item)) == {
        "first": "done", "second": "waiting", "third": "failed", "fourth": "failed" if stops else "waiting",
    }
    assert [name in local_branches(repository.checkout) for repository in repositories] == [True, True, False, False]
    locks[3].unlink(missing_ok=True)
    assert api.create(item).status_code == 200


@pytest.mark.parametrize("later", [False, True], ids=["first-start", "later-start"])
def test_a_running_start_keeps_the_work_items_repositories(api, monkeypatch, later):  # noqa: F811
    """Another window's change can't leave the Start with branches it can't record."""
    _, second, third = (api.repository(name) for name in ("first", "second", "third"))
    item = api.work_item()
    if later:
        # A Start that made the branch in the first repository, and stopped where another Git process held the ref.
        lock = second.checkout / ".git" / "refs" / "heads" / f"{branch_name(item)}.lock"
        lock.parent.mkdir(parents=True)
        lock.touch()
        assert api.create(item).status_code == 503
        lock.unlink()
    picks = []
    run_git = GitRunner.run

    def watched(self, cwd, *args, **options):
        if args[0] == "fetch" and Path(cwd) == third.checkout:
            picks.extend(_pick(api, item, *names) for names in (("first", "second"), ("first", "second", "third")))
        return run_git(self, cwd, *args, **options)

    monkeypatch.setattr(GitRunner, "run", watched)
    created = api.create(item)

    refused, unchanged = picks
    assert (refused.status_code, refused.json()) == (409, {"error": "repositories_fixed"})
    assert unchanged.status_code == 200, unchanged.text
    assert created.status_code == 200, created.text
    assert all(repository.branch_created_at for repository in api.item(item).repositories)


def test_a_start_that_ended_lets_a_repository_come_off(api):  # noqa: F811
    api.repository("first")
    second = api.repository("second")
    item = api.work_item()
    git(second.checkout, "remote", "set-url", "origin", str(second.remote.parent / "absent.git"))
    assert api.create(item).status_code == 503

    assert _pick(api, item, "first").status_code == 200
    assert api.create(item).status_code == 200


def test_a_repository_that_already_holds_the_name_is_failed(api):  # noqa: F811
    api.repository("first")
    second = api.repository("second")
    item = api.work_item()
    second.push_remote_branch(branch_name(item))

    assert api.create(item).json()["error"] == "branch_taken"
    assert _phases(_run(api, item)) == {"first": "waiting", "second": "failed"}


def test_a_checkout_that_is_not_here_fails_with_no_git(api, monkeypatch):  # noqa: F811
    server = api.repository("server")
    item = api.work_item()
    server.checkout.rename(server.checkout.with_name("moved"))

    assert api.create(item).json()["error"] == "repository_missing"
    assert _phases(_run(api, item)) == {"server": "failed"}


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_a_run_ends_whatever_its_step_raises(error):
    work_item_id = str(uuid4())
    repositories = [WorkItemRepository(resource_id=name, repo=f"example/{name}", base_branch="main")
                    for name in ("checked", "made", "idle", "recorded")]

    with pytest.raises(error):
        with branch_run(work_item_id=work_item_id, ask_id="ask", repositories=repositories) as report:
            report("checked", "checking")
            report("made", "making")
            report("recorded", "done")
            raise error("the step stopped")

    run = last_branch_run(work_item_id=work_item_id)
    assert run is not None and not run.running
    assert [repository.phase for repository in run.repositories] == ["failed", "failed", "waiting", "done"]


def test_an_error_no_refusal_names_still_ends_the_run(api, monkeypatch):  # noqa: F811
    api.repository("server")
    item = api.work_item()

    def broken(*_, **__):
        raise RuntimeError("a defect in the fetch")

    monkeypatch.setattr(work_item_branch, "_restart_point", broken)
    with pytest.raises(RuntimeError, match="a defect in the fetch"):
        api.create(item)
    ended = _run(api, item)
    assert (ended["running"], _phases(ended)) == (False, {"server": "failed"})


def test_only_the_owner_reads_a_work_items_run(api, monkeypatch):  # noqa: F811
    api.repository("server")
    item = api.work_item()
    path = f"/api/v1/factory/work-items/{item}/branch-run"
    assert api.create(item).status_code == 200
    # A read needs no window proof.
    assert api.http.get(path, headers={"X-Cowork-Window-Proof": ""}).status_code == 200
    missing = api.http.get(f"/api/v1/factory/work-items/{uuid4()}/branch-run")
    assert (missing.status_code, missing.json()["detail"]) == (404, "work_item_not_found")

    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "someone-else")
    other = api.http.get(path)
    assert (other.status_code, other.json()["detail"]) == (404, "work_item_not_found")
    monkeypatch.delenv(FACTORY_OWNER_USER_ID_VAR)
    assert api.http.get(path).status_code == 401


def test_a_shared_deployment_serves_no_run(api, monkeypatch):  # noqa: F811
    item = api.work_item()
    monkeypatch.setattr("cowork.db.scoped.tenant_scope_required", lambda: True)
    assert api.http.get(f"/api/v1/factory/work-items/{item}/branch-run").status_code == 403


def test_a_start_refused_before_git_and_a_check_start_no_run(api):  # noqa: F811
    empty = api.work_item()
    assert api.create(empty).json() == {"error": "no_repository"}
    assert _run(api, empty) is None

    api.repository("server")
    item = api.work_item()
    assert api.check(item).status_code == 200
    review = api.ask(item, flow_agent="review")
    assert api.create(item, ask_id=review).json() == {"error": "ask_changed"}
    assert api.create(item, name="not a branch").json() == {"error": "invalid_branch_name"}
    assert _run(api, item) is None

    # In a Project with several repositories, an empty list waits for the person's pick.
    api.repository("client")
    assert api.create(empty).json() == {"error": "no_repository_selected"}
    assert _run(api, empty) is None
