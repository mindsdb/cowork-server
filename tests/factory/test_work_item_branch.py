"""The work item's branch check and creation, over desktop main's HTTP API, against real Git repositories.

Each repository is a clone of a bare remote on disk, with its base branch
``staging``. Nothing here touches a network.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlmodel import SQLModel

from cowork import app_secret
from cowork.coding.project_models import RepositoryResource
from cowork.coding.workspace import GitRunner
from cowork.common.settings.app_settings import get_app_settings
from cowork.db import session as db_session
from cowork.factory import branch_prefix, branch_routes, checkout_threads, work_item_branch
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Ask, Proposal
from cowork.factory.contract import GO_CHECK_PATH
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import events_after, stream_position
from cowork.factory.go_records import GoPick, record_go
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.records import read_session_record
from cowork.factory.work_item_branch import FETCH_TIMEOUT_SECONDS, GIT_TIMEOUT_SECONDS, NOT_RECORDED, NOT_RECORDED_KEPT
from cowork.factory.work_item_contracts import (
    CODE_FIRST_AGENTS,
    RepositorySelection,
    SourceLink,
    WorkItemCreate,
    WorkItemPatch,
    short_work_item_id,
)
from cowork.factory.work_items import WorkItemNotFound, create_work_item, get_work_item, patch_work_item, record_branch
from cowork.models.setting import Setting
from cowork.server import create_app
from tests._launch_handoff import PROOF, SECRET, TOKEN
from tests.factory.branch_fakes import GitHub

TITLE = "Fix the flaky login test"
DESKTOP_ENV = {"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", "/"), "GIT_TERMINAL_PROMPT": "1"}


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", *args],
        cwd=repo, check=True, capture_output=True, text=True,
    ).stdout.strip()


def branch_name(work_item_id: str, *, prefix: str = "jdoe") -> str:
    """The name a start proposes for the work item: its prefix, then ``wi-``, its short ID and its title."""
    name = f"wi-{short_work_item_id(work_item_id=work_item_id)}-fix-the-flaky-login-test"
    return f"{prefix}/{name}" if prefix else name


def snapshot(repo: Path) -> dict[str, str]:
    """What the user's checkout keeps: HEAD, the current branch and its status."""
    return {
        "head": git(repo, "rev-parse", "HEAD"),
        "branch": git(repo, "branch", "--show-current"),
        "status": git(repo, "status", "--porcelain", "--untracked-files=all"),
    }


def local_branches(repo: Path) -> list[str]:
    return git(repo, "for-each-ref", "--format=%(refname:short)", "refs/heads").splitlines()


class Repository:
    """A bare remote, a seed clone that pushes to it, and the user's checkout on main.

    A single-branch checkout is a clone of main alone, as ``--single-branch`` and ``--depth`` make it."""

    def __init__(self, root: Path, name: str, *, single_branch: bool = False) -> None:
        self.name = name
        self.remote = root / f"{name}.git"
        self.seed = root / f"{name}-seed"
        self.checkout = root / name
        git(root, "init", "-q", "--bare", "-b", "main", str(self.remote))
        git(root, "init", "-q", "-b", "main", str(self.seed))
        (self.seed / "README.md").write_text("one\n")
        git(self.seed, "add", ".")
        git(self.seed, "commit", "-q", "-m", "one")
        git(self.seed, "branch", "staging")
        git(self.seed, "remote", "add", "origin", str(self.remote))
        git(self.seed, "push", "-q", "origin", "main", "staging")
        if single_branch:
            git(root, "clone", "-q", "--single-branch", "-b", "main", str(self.remote), str(self.checkout))
        else:
            git(root, "clone", "-q", str(self.remote), str(self.checkout))
            git(self.checkout, "branch", "-q", "staging", "origin/staging")
        (self.checkout / "notes.txt").write_text("the user's own edit\n")

    def push_remote_branch(self, name: str) -> None:
        git(self.seed, "push", "-q", "origin", f"staging:refs/heads/{name}")

    def advance_remote_staging(self) -> str:
        git(self.seed, "checkout", "-q", "staging")
        (self.seed / "README.md").write_text("two\n")
        git(self.seed, "commit", "-q", "-am", "two")
        git(self.seed, "push", "-q", "origin", "staging")
        return git(self.seed, "rev-parse", "staging")


@pytest.fixture
def api(factory_home, factory_work_item_project, add_work_item_project_resources, tmp_path, monkeypatch, handoff_held):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "owner")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.delenv("FACTORY_BRANCH_PREFIX", raising=False)
    # A remote that refuses the check is asked again at once.
    monkeypatch.setattr(checkout_threads, "REMOTE_RETRY_PAUSE", 0)
    get_app_settings.cache_clear()
    monkeypatch.setattr(db_session.settings.database, "uri", factory_home.db_uri)
    run_factory_migrations(db_uri=factory_home.db_uri)
    SQLModel.metadata.create_all(db_session.get_engine(factory_home.db_uri), tables=[Setting.__table__])
    client = TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 12345))
    client.headers["Authorization"] = f"Bearer {TOKEN}"
    client.headers[app_secret.WINDOW_PROOF_HEADER] = PROOF
    root = tmp_path / "repos"
    root.mkdir()

    def set_prefix(prefix: str) -> None:
        assert client.put("/api/v1/factory/branch-prefix", json={"branch_prefix": prefix}).status_code == 200

    set_prefix("jdoe")

    class Api:
        db_uri = factory_home.db_uri
        project_id = factory_work_item_project
        http = client
        prefix = staticmethod(set_prefix)

        @staticmethod
        def repository(name: str, *, single_branch: bool = False) -> Repository:
            repository = Repository(root, name, single_branch=single_branch)
            add_work_item_project_resources(RepositoryResource(
                id=name, name=name, source_url=f"https://github.com/example/{name}",
                local_path=str(repository.checkout), default_branch="staging",
            ))
            return repository

        @staticmethod
        def work_item(*, sources: list[SourceLink] | None = None) -> str:
            return create_work_item(
                db_uri=factory_home.db_uri, owner_user_id="owner", project_id=factory_work_item_project,
                item=WorkItemCreate(title=TITLE, work_kind="small_fix", sources=sources or []),
            ).id

        @staticmethod
        def check(
            work_item_id: str, *, name: str | None = None, flow_agent: str = "build", headers=None, environment=None,
        ):
            return client.post(f"/api/v1/factory/work-items/{work_item_id}/branch-check", headers=headers, json={
                "flow_agent": flow_agent, "name": name, "environment": environment or DESKTOP_ENV,
            })

        @staticmethod
        def ask(work_item_id: str, *, flow_agent: str = "build") -> str:
            """Open the next-agent ask a start answers, as the coordinator does."""
            ask_id = f"next-{uuid4()}"
            get_ask_broker(db_uri=factory_home.db_uri).open(
                ask=Ask(
                    ask_id=ask_id, kind="next_agent", summary=flow_agent, answerable_in=["inbox"],
                    work_item_id=work_item_id, proposal=Proposal(
                        flow_agent=flow_agent, work_item_id=work_item_id, start_line="Start", harness="claude_code",
                        launch_mode="own_login", working_folder="/tmp/work",
                    ),
                ),
                user_id="owner", project_id=factory_work_item_project, source="sidecar",
            )
            return ask_id

        @staticmethod
        def create(
            work_item_id: str, *, name: str | None = None, flow_agent: str = "build", environment=None,
            ask_id: str | None = None,
        ):
            return client.post(f"/api/v1/factory/work-items/{work_item_id}/branch", json={
                "flow_agent": flow_agent, "name": name, "environment": environment or DESKTOP_ENV,
                "ask_id": ask_id or Api.ask(work_item_id, flow_agent=flow_agent),
            })

        @staticmethod
        def item(work_item_id: str):
            return get_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", work_item_id=work_item_id)

        @staticmethod
        def events_since(position) -> list[tuple[str, dict]]:
            """The work item events since ``position``: the asks a test opens for its starts aren't the branch's."""
            return [
                (row.kind, row.data) for row in events_after(db_uri=factory_home.db_uri, after=position.last_seq)
                if row.kind.startswith("work_item.")
            ]

    try:
        yield Api
    finally:
        client.close()


def test_the_check_proposes_the_name_and_finds_it_free(api):
    api.repository("server")
    item = api.work_item()
    response = api.check(item)
    assert response.status_code == 200, response.text
    assert response.json() == {
        "name": branch_name(item), "own": False, "refusal": None, "startable": True,
        "repositories": [{"resource_id": "server", "repo": "example/server", "state": "free", "git": None}],
    }


def test_a_linear_source_gives_the_ticket_id(api):
    api.repository("server")
    linear = SourceLink(provider="linear", ref="ENG-123", url="https://linear.app/acme/issue/ENG-123")
    assert api.check(api.work_item(sources=[linear])).json()["name"] == "jdoe/ENG-123-fix-the-flaky-login-test"


def test_a_name_the_remote_holds_is_taken_and_creation_makes_nothing(api):
    server = api.repository("server")
    item = api.work_item()
    name = branch_name(item)
    server.push_remote_branch(name)
    before = local_branches(server.checkout)

    [repository] = api.check(item).json()["repositories"]
    assert (repository["state"], repository["resource_id"]) == ("taken", "server")
    assert f"refs/heads/{name}" in repository["git"]
    assert api.check(item).json()["startable"] is False

    position = stream_position(db_uri=api.db_uri)
    refused = api.create(item)
    assert refused.status_code == 409
    assert refused.json()["error"] == "branch_taken"
    assert [entry["state"] for entry in refused.json()["repositories"]] == ["taken"]
    assert local_branches(server.checkout) == before
    assert api.item(item).branch is None
    assert api.events_since(position) == []

    edited = api.check(item, name=f"jdoe/wi-{short_work_item_id(work_item_id=item)}-login-flake").json()
    assert (edited["startable"], edited["repositories"][0]["state"]) == (True, "free")


def test_a_branch_at_a_leading_path_of_the_name_on_the_remote_blocks_it(api):
    server = api.repository("server")
    server.push_remote_branch("jdoe")
    [repository] = api.check(api.work_item()).json()["repositories"]
    assert repository["state"] == "taken"
    assert "'refs/heads/jdoe' exists; cannot create" in repository["git"]


def test_a_branch_under_the_name_blocks_it(api):
    server = api.repository("server")
    item = api.work_item()
    server.push_remote_branch(f"{branch_name(item)}/part-a")
    [repository] = api.check(item).json()["repositories"]
    assert repository["state"] == "taken"


def test_a_local_branch_that_differs_only_in_case_is_taken(api):
    server = api.repository("server")
    item = api.work_item()
    git(server.checkout, "branch", branch_name(item).upper(), "staging")
    [repository] = api.check(item).json()["repositories"]
    assert repository["state"] == "taken"
    assert "already exists" in repository["git"]


def test_an_unreachable_remote_lets_start_retry_and_creation_answers_git_failed(api):
    server = api.repository("server")
    git(server.checkout, "remote", "set-url", "origin", str(server.remote.parent / "absent.git"))
    item = api.work_item()

    checked = api.check(item).json()
    assert checked["startable"] is True
    [repository] = checked["repositories"]
    assert repository["state"] == "unreachable"
    assert repository["git"]

    before = local_branches(server.checkout)
    position = stream_position(db_uri=api.db_uri)
    failed = api.create(item)
    assert failed.status_code == 503
    body = failed.json()
    [failure] = body["failures"]
    assert (body["error"], failure["resource_id"], failure["repo"]) == ("git_failed", "server", "example/server")
    assert failure["git"]
    assert local_branches(server.checkout) == before
    assert api.item(item).branch is None
    assert api.events_since(position) == []


def test_creation_makes_the_branch_at_the_remote_base_with_no_checkout_and_no_upstream(api):
    server = api.repository("server")
    local_staging = git(server.checkout, "rev-parse", "staging")
    remote_staging = server.advance_remote_staging()
    assert local_staging != remote_staging
    item = api.work_item()
    name = branch_name(item)
    before = snapshot(server.checkout)
    position = stream_position(db_uri=api.db_uri)

    created = api.create(item)

    assert created.status_code == 200, created.text
    assert created.json() == {
        "branch": name, "repositories": [{"resource_id": "server", "repo": "example/server", "state": "created", "git": None}],
    }
    assert snapshot(server.checkout) == before
    assert git(server.checkout, "rev-parse", name) == remote_staging
    assert git(server.checkout, "rev-parse", "staging") == local_staging
    unset = subprocess.run(["git", "config", "--get", f"branch.{name}.merge"], cwd=server.checkout, capture_output=True)
    assert unset.returncode == 1
    [(kind, data)] = api.events_since(position)
    assert kind == "work_item.changed"
    assert data["branch"] == {"old": None, "new": name}
    [repository] = data["repositories"]["new"]
    assert repository["branch_created_at"] is not None
    record = api.item(item)
    assert record.branch == name and record.repositories[0].branch_created_at is not None


def test_the_work_items_own_branch_passes_and_a_later_start_makes_nothing(api):
    server = api.repository("server")
    item = api.work_item()
    name = branch_name(item)
    assert api.create(item).status_code == 200
    # The branch is pushed, as Build's work goes up for review.
    git(server.checkout, "push", "-q", "origin", name)
    position = stream_position(db_uri=api.db_uri)

    checked = api.check(item, name="jdoe/another-name").json()
    assert checked == {
        "name": name, "own": True, "refusal": None, "startable": True,
        "repositories": [{"resource_id": "server", "repo": "example/server", "state": "own", "git": None}],
    }
    again = api.create(item, name="jdoe/another-name")
    assert again.status_code == 200
    assert again.json()["repositories"][0]["state"] == "own"
    assert "jdoe/another-name" not in local_branches(server.checkout)
    assert api.events_since(position) == []


def test_a_base_the_second_repository_cant_fetch_makes_no_branch_in_either(api):
    first, second = api.repository("first"), api.repository("second")
    staging = git(second.seed, "rev-parse", "staging")
    git(second.seed, "push", "-q", "origin", ":staging")
    item = api.work_item()
    position = stream_position(db_uri=api.db_uri)

    failed = api.create(item)

    assert failed.status_code == 503, failed.text
    assert (failed.json()["error"], [failure["resource_id"] for failure in failed.json()["failures"]]) == (
        "git_failed", ["second"],
    )
    assert branch_name(item) not in local_branches(first.checkout)
    assert branch_name(item) not in local_branches(second.checkout)
    assert api.item(item).branch is None
    assert api.events_since(position) == []

    git(second.seed, "push", "-q", "origin", f"{staging}:refs/heads/staging")
    retried = api.create(item)
    assert retried.status_code == 200, retried.text
    assert [repository["state"] for repository in retried.json()["repositories"]] == ["created", "created"]


def test_one_start_makes_the_branch_in_every_repository_in_one_change(api):
    first, second = api.repository("first"), api.repository("second")
    tips = {"first": first.advance_remote_staging(), "second": second.advance_remote_staging()}
    item = api.work_item()
    position = stream_position(db_uri=api.db_uri)

    created = api.create(item)

    assert created.status_code == 200, created.text
    assert [repository["state"] for repository in created.json()["repositories"]] == ["created", "created"]
    assert git(first.checkout, "rev-parse", branch_name(item)) == tips["first"]
    assert git(second.checkout, "rev-parse", branch_name(item)) == tips["second"]
    [(kind, data)] = api.events_since(position)
    assert kind == "work_item.changed"
    assert [repository["branch_created_at"] is not None for repository in data["repositories"]["new"]] == [True, True]
    assert all(repository.branch_created_at is not None for repository in api.item(item).repositories)


def test_a_retry_after_git_branch_failed_in_the_second_repository_keeps_the_first_as_its_own(api):
    item, second, _ = _failed_in_second(api)
    name = branch_name(item)
    record = api.item(item)
    assert record.branch == name
    assert [repository.branch_created_at is not None for repository in record.repositories] == [True, False]

    checked = api.check(item).json()
    assert [repository["state"] for repository in checked["repositories"]] == ["own", "free"]
    position = stream_position(db_uri=api.db_uri)
    retried = api.create(item, name="jdoe/ignored")
    assert retried.status_code == 200, retried.text
    assert retried.json()["branch"] == name
    assert [repository["state"] for repository in retried.json()["repositories"]] == ["own", "created"]
    assert name in local_branches(second.checkout)
    assert all(repository.branch_created_at is not None for repository in api.item(item).repositories)
    assert len(api.events_since(position)) == 1


def test_a_work_item_with_no_repository_keeps_a_code_agent_from_starting(api):
    item = api.work_item()
    checked = api.check(item).json()
    assert (checked["refusal"], checked["startable"], checked["repositories"]) == ("no_repository", False, [])
    refused = api.create(item)
    assert (refused.status_code, refused.json()) == (409, {"error": "no_repository"})
    started = api.check(item, flow_agent="start_work").json()
    assert (started["refusal"], started["startable"]) == (None, True)


def test_a_work_item_with_no_repository_waits_for_a_pick_in_a_project_with_several(
    api, add_work_item_project_resources, monkeypatch,
):
    item = api.work_item()
    api.repository("server")
    # A repository with no default branch counts, though no work item can take it as it is.
    add_work_item_project_resources(RepositoryResource(
        id="client", name="client", source_url="https://github.com/example/client",
    ))

    def no_git(*_, **__):
        raise AssertionError("the refusal comes before any Git")

    monkeypatch.setattr(GitRunner, "run", no_git)
    checked = api.check(item).json()
    assert (checked["refusal"], checked["startable"], checked["repositories"]) == ("no_repository_selected", False, [])
    refused = api.create(item)
    assert (refused.status_code, refused.json()) == (409, {"error": "no_repository_selected"})
    assert api.check(item, flow_agent="answer").json()["startable"] is True


def test_the_projects_only_repository_with_no_default_branch_reads_as_none(api, add_work_item_project_resources):
    item = api.work_item()
    add_work_item_project_resources(RepositoryResource(
        id="client", name="client", source_url="https://github.com/example/client",
    ))
    assert api.check(item).json()["refusal"] == "no_repository"
    assert api.create(item).json() == {"error": "no_repository"}


def test_a_repository_added_while_git_ran_records_nothing_for_a_work_item_with_none(api, monkeypatch):
    """The Project's only repository is the work item's until another one joins the Project, so the person picks."""
    item = api.work_item()
    server = api.repository("server")
    make_one = work_item_branch._make_one

    def joined_meanwhile(git_, *, name, start):
        made = make_one(git_, name=name, start=start)
        api.repository("client")
        return made

    monkeypatch.setattr(work_item_branch, "_make_one", joined_meanwhile)
    failed = api.create(item)

    assert [failure["git"] for failure in failed.json()["failures"]] == [NOT_RECORDED]
    assert (api.item(item).branch, api.item(item).repositories) == (None, [])
    assert branch_name(item) not in local_branches(server.checkout)


def test_a_repository_added_to_the_project_later_lets_the_work_item_start(api):
    item = api.work_item()
    assert api.check(item).json()["refusal"] == "no_repository"
    server = api.repository("server")

    checked = api.check(item).json()

    assert (checked["refusal"], checked["startable"]) == (None, True)
    assert [(repository["resource_id"], repository["state"]) for repository in checked["repositories"]] == [
        ("server", "free"),
    ]
    assert api.item(item).repositories == []
    position = stream_position(db_uri=api.db_uri)
    created = api.create(item)
    assert created.status_code == 200, created.text
    assert branch_name(item) in local_branches(server.checkout)
    [repository] = api.item(item).repositories
    assert (repository.resource_id, repository.base_branch) == ("server", "staging")
    assert repository.branch_created_at is not None
    [(kind, data)] = api.events_since(position)
    assert kind == "work_item.changed"
    assert set(data) >= {"branch", "repositories"}


@pytest.mark.parametrize("flow_agent", ["start_work", "review", "answer", "pr_review", "coordinator"])
def test_an_agent_outside_the_code_first_agents_runs_no_git(api, flow_agent, monkeypatch):
    api.repository("server")
    item = api.work_item()

    def no_git(*args, **kwargs):
        raise AssertionError("no Git may run")

    monkeypatch.setattr(GitRunner, "run", no_git)
    assert flow_agent not in CODE_FIRST_AGENTS
    checked = api.check(item, flow_agent=flow_agent).json()
    assert (checked["refusal"], checked["startable"], checked["repositories"]) == (None, True, [])
    invalid = api.check(item, flow_agent=flow_agent, name="bad..name")
    assert (invalid.status_code, invalid.json()["startable"]) == (200, True)
    created = api.create(item, flow_agent=flow_agent)
    assert (created.status_code, created.json()) == (200, {"branch": None, "repositories": []})
    assert api.item(item).branch is None


def test_debug_makes_the_branch_too(api):
    server = api.repository("server")
    item = api.work_item()
    assert api.create(item, flow_agent="debug").status_code == 200
    assert branch_name(item) in local_branches(server.checkout)


def test_an_invalid_name_is_refused(api):
    api.repository("server")
    item = api.work_item()
    for name in ("bad..name", "-leading", "has space", "ends/"):
        assert (api.check(item, name=name).status_code, api.check(item, name=name).json()) == (
            422, {"error": "invalid_branch_name"},
        )
        assert api.create(item, name=name).json() == {"error": "invalid_branch_name"}


def test_the_branch_routes_take_the_windows_proof(api):
    api.repository("server")
    item = api.work_item()
    refused = api.check(item, headers={app_secret.WINDOW_PROOF_HEADER: "12" * 32})
    assert (refused.status_code, refused.headers["X-Cowork-Reason"]) == (403, "window_proof_required")


def test_git_runs_with_the_desktop_environment_and_prompts_off(api, monkeypatch):
    api.repository("server")
    item = api.work_item()
    environments: list[dict[str, str]] = []
    run = GitRunner.run

    def recorded(self, cwd, *args, environment=None, **options):
        environments.append(dict(environment or {}))
        return run(self, cwd, *args, environment=environment, **options)

    monkeypatch.setattr(GitRunner, "run", recorded)
    assert api.check(item).status_code == 200
    assert environments
    assert all(env["GIT_TERMINAL_PROMPT"] == "0" and env["PATH"] == DESKTOP_ENV["PATH"] for env in environments)


def test_a_single_branch_clone_branches_at_the_remotes_base(api):
    server = api.repository("server", single_branch=True)
    remote_staging = server.advance_remote_staging()
    # A tag named like the base must not stand in for it.
    git(server.seed, "push", "-q", "origin", "main:refs/tags/staging")
    item = api.work_item()

    created = api.create(item)

    assert created.status_code == 200, created.text
    assert git(server.checkout, "rev-parse", branch_name(item)) == remote_staging


def test_git_works_in_the_checkout_whatever_repository_the_environment_names(api, tmp_path):
    server = api.repository("server")
    elsewhere = tmp_path / "elsewhere"
    git(tmp_path, "init", "-q", "-b", "main", str(elsewhere))
    git(elsewhere, "commit", "-q", "--allow-empty", "-m", "elsewhere")
    environment = {
        **DESKTOP_ENV, "GIT_DIR": str(elsewhere / ".git"), "GIT_WORK_TREE": str(elsewhere),
        "GIT_INDEX_FILE": str(elsewhere / ".git" / "index"),
    }
    item = api.work_item()

    assert api.check(item, environment=environment).json()["repositories"][0]["state"] == "free"
    created = api.create(item, environment=environment)

    assert created.status_code == 200, created.text
    assert branch_name(item) in local_branches(server.checkout)
    assert local_branches(elsewhere) == ["main"]


def test_git_works_in_the_checkout_whatever_repository_the_sidecars_own_environment_names(api, tmp_path, monkeypatch):
    server = api.repository("server")
    elsewhere = tmp_path / "elsewhere"
    git(tmp_path, "init", "-q", "-b", "main", str(elsewhere))
    git(elsewhere, "commit", "-q", "--allow-empty", "-m", "elsewhere")
    item = api.work_item()
    monkeypatch.setenv("GIT_DIR", str(elsewhere / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(elsewhere))

    assert api.check(item).json()["repositories"][0]["state"] == "free"
    created = api.create(item)

    assert created.status_code == 200, created.text
    monkeypatch.delenv("GIT_DIR")
    monkeypatch.delenv("GIT_WORK_TREE")
    assert branch_name(item) in local_branches(server.checkout)
    assert local_branches(elsewhere) == ["main"]


def test_each_git_command_runs_with_its_timeout(api, monkeypatch):
    api.repository("server")
    item = api.work_item()
    timeouts: list[tuple[str, int]] = []
    run = GitRunner.run

    def recorded(self, cwd, *args, timeout=120, **options):
        timeouts.append((args[0], timeout))
        return run(self, cwd, *args, timeout=timeout, **options)

    monkeypatch.setattr(GitRunner, "run", recorded)
    assert api.create(item).status_code == 200

    assert ("fetch", FETCH_TIMEOUT_SECONDS) in timeouts
    assert ("ls-remote", GIT_TIMEOUT_SECONDS) in timeouts
    assert all(timeout == (FETCH_TIMEOUT_SECONDS if command == "fetch" else GIT_TIMEOUT_SECONDS) for command, timeout in timeouts)


@pytest.mark.parametrize("held", ["jdoe", "{name}/part-a"])
def test_a_local_branch_at_a_leading_path_of_the_name_or_under_it_is_taken(api, held):
    server = api.repository("server")
    item = api.work_item()
    held = held.format(name=branch_name(item))
    git(server.checkout, "branch", held, "staging")
    [repository] = api.check(item).json()["repositories"]
    assert repository["state"] == "taken"
    assert f"'refs/heads/{held}' exists" in repository["git"]


def test_a_name_part_longer_than_the_file_system_takes_is_refused(api):
    api.repository("server")
    item = api.work_item()
    name = "jdoe/" + "a" * 251
    assert (api.check(item, name=name).status_code, api.check(item, name=name).json()) == (
        422, {"error": "invalid_branch_name"},
    )
    assert api.check(item, name="jdoe/" + "a" * 250).status_code == 200


def test_the_check_answers_404_when_the_work_items_project_is_gone(api, monkeypatch):
    api.repository("server")
    item = api.work_item()

    def gone(session, *, project_id):
        raise WorkItemNotFound

    monkeypatch.setattr(work_item_branch, "project_repositories", gone)
    assert (api.check(item).status_code, api.check(item).json()) == (404, {"error": "work_item_not_found"})


def test_a_branch_is_made_only_for_the_start_its_ask_proposes(api):
    server = api.repository("server")
    item, other = api.work_item(), api.work_item()
    debug_ask, other_ask = api.ask(item, flow_agent="debug"), api.ask(other)
    answered = api.ask(item)
    pick = GoPick(flow_agent="build", harness="claude_code", launch_mode="own_login", mode="manual")
    record_go(db_uri=api.db_uri, ask_id=answered, pick=pick, start_line="Start", go_by="click")
    get_ask_broker(db_uri=api.db_uri).withdraw(ask_id=debug_ask, reason="replaced")
    position = stream_position(db_uri=api.db_uri)

    for ask_id in ("no-such-ask", debug_ask, other_ask):
        refused = api.create(item, ask_id=ask_id)
        assert (refused.status_code, refused.json()) == (409, {"error": "ask_changed"}), ask_id
    assert local_branches(server.checkout) == ["main", "staging"]
    assert api.events_since(position) == []
    # The answer path records the go before desktop main makes the branch.
    assert api.create(item, ask_id=answered).status_code == 200


def test_a_creation_leaves_no_lock_behind(api):
    api.repository("server")
    item = api.work_item()
    assert api.create(item).status_code == 200
    assert api.create(item).status_code == 200
    from cowork.factory.work_item_lock import _locks
    assert _locks == {}


def test_the_branch_routes_run_git_on_the_setup_threads(api, monkeypatch):
    api.repository("server")
    item = api.work_item()
    ran: list[str] = []
    off = branch_routes.off_the_shared_threads

    async def counted(work):
        ran.append(work.func.__name__)
        return await off(work)

    monkeypatch.setattr(branch_routes, "off_the_shared_threads", counted)
    assert api.check(item).status_code == 200
    assert api.create(item).status_code == 200
    assert ran == ["check_branch", "create_branch"]


def test_a_repository_with_no_remote_checks_and_branches_locally(api, monkeypatch):
    server = api.repository("server")
    git(server.checkout, "remote", "remove", "origin")
    local_staging = git(server.checkout, "rev-parse", "staging")
    item = api.work_item()
    commands: list[str] = []
    run = GitRunner.run

    def recorded(self, cwd, *args, **options):
        commands.append(args[0])
        return run(self, cwd, *args, **options)

    monkeypatch.setattr(GitRunner, "run", recorded)
    assert api.check(item).json()["repositories"][0]["state"] == "free"
    created = api.create(item)

    assert created.status_code == 200, created.text
    assert git(server.checkout, "rev-parse", branch_name(item)) == local_staging
    assert "fetch" not in commands and "ls-remote" not in commands


def test_a_branch_a_linked_worktree_holds_is_taken(api, tmp_path):
    server = api.repository("server")
    linked = tmp_path / "linked"
    git(server.checkout, "worktree", "add", "-q", "--detach", str(linked), "staging")
    item = api.work_item()
    # A worktree on a branch with no commit yet: Git lists the branch, and refs/heads has none.
    git(linked, "symbolic-ref", "HEAD", f"refs/heads/{branch_name(item)}")
    assert branch_name(item) not in local_branches(server.checkout)

    [repository] = api.check(item).json()["repositories"]

    assert repository["state"] == "taken"
    assert "already used by worktree" in repository["git"]


@pytest.mark.parametrize("gone", ["checkout", "repository"])
def test_a_missing_checkout_or_repository_keeps_start_off_and_creation_makes_nothing(api, gone, monkeypatch):
    first, server = api.repository("first"), api.repository("server")
    item = api.work_item()
    if gone == "checkout":
        shutil.rmtree(server.checkout)
        words = "is missing"
    else:
        project_repositories = work_item_branch.project_repositories

        def without_server(session, *, project_id):
            resources = project_repositories(session, project_id=project_id)
            resources.pop("server")
            return resources

        monkeypatch.setattr(work_item_branch, "project_repositories", without_server)
        words = "is no longer in this Project"

    checked = api.check(item).json()
    assert checked["startable"] is False
    assert [repository["state"] for repository in checked["repositories"]] == ["free", "missing"]
    assert words in checked["repositories"][1]["git"]

    position = stream_position(db_uri=api.db_uri)
    refused = api.create(item)
    assert refused.status_code == 409
    assert refused.json()["error"] == "repository_missing"
    assert [repository["state"] for repository in refused.json()["repositories"]] == ["free", "missing"]
    assert branch_name(item) not in local_branches(first.checkout)
    assert api.item(item).branch is None
    assert api.events_since(position) == []


def _failed_in_second(api) -> tuple[str, Repository, str]:
    """A work item whose branch was made and recorded in its first repository,
    and that ``git branch`` failed to make in its second."""
    api.repository("first")
    second = api.repository("second")
    staging = git(second.seed, "rev-parse", "staging")
    item = api.work_item()
    # Git holds this lock while it writes the ref, so ``git branch`` fails and the check sees nothing.
    lock = second.checkout / ".git" / "refs" / "heads" / f"{branch_name(item)}.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text("")
    failed = api.create(item)
    assert failed.status_code == 503, failed.text
    assert [failure["resource_id"] for failure in failed.json()["failures"]] == ["second"]
    lock.unlink()
    return item, second, staging


def test_the_work_items_own_branch_left_unrecorded_in_a_repository_is_taken_as_its_own(api):
    item, second, staging = _failed_in_second(api)
    # A retry made the branch here, and the sidecar stopped before it recorded it.
    git(second.checkout, "branch", "--no-track", branch_name(item), "origin/staging")

    checked = api.check(item).json()
    assert (checked["startable"], [repository["state"] for repository in checked["repositories"]]) == (
        True, ["own", "own"],
    )
    position = stream_position(db_uri=api.db_uri)
    created = api.create(item)

    assert created.status_code == 200, created.text
    assert [repository["state"] for repository in created.json()["repositories"]] == ["own", "created"]
    assert git(second.checkout, "rev-parse", branch_name(item)) == staging
    assert all(repository.branch_created_at is not None for repository in api.item(item).repositories)
    assert len(api.events_since(position)) == 1


@pytest.mark.parametrize("held", ["unrelated", "tracking"])
def test_a_branch_with_the_work_items_name_that_it_did_not_make_stays_taken(api, held):
    item, second, _ = _failed_in_second(api)
    name = branch_name(item)
    if held == "unrelated":
        git(second.checkout, "branch", name, git(second.checkout, "commit-tree", "HEAD^{tree}", "-m", "unrelated"))
    else:
        git(second.checkout, "branch", "--track", name, "origin/staging")

    checked = api.check(item).json()

    assert (checked["startable"], [repository["state"] for repository in checked["repositories"]]) == (
        False, ["own", "taken"],
    )
    position = stream_position(db_uri=api.db_uri)
    assert api.create(item).json()["error"] == "branch_taken"
    assert api.events_since(position) == []


@pytest.mark.parametrize("moved_on", [False, True])
def test_a_branch_whose_log_cannot_be_read_is_removed_again_and_its_repository_is_named(api, moved_on, monkeypatch):
    """Git writes through a link in its folder, and Cowork never follows one."""
    api.repository("first")
    second = api.repository("second")
    item = api.work_item()
    name = branch_name(item)
    logs = second.checkout / ".git" / "logs"
    logs.rename(second.checkout / ".git" / "moved-logs")
    logs.symlink_to("moved-logs")
    read = work_item_branch.branch_generation

    def commit_first(common, branch, **options):
        if moved_on and common == second.checkout / ".git":
            # Another tool commits on the new branch before Cowork reads its log.
            tree = git(second.checkout, "rev-parse", f"{branch}^{{tree}}")
            git(second.checkout, "update-ref", f"refs/heads/{branch}",
                git(second.checkout, "commit-tree", tree, "-p", branch, "-m", "work"))
        return read(common, branch, **options)

    monkeypatch.setattr(work_item_branch, "branch_generation", commit_first)
    failed = api.create(item)

    assert failed.status_code == 503, failed.text
    [failure] = failed.json()["failures"]
    assert failure["resource_id"] == "second" and failure["git"].startswith("Cowork could not read this checkout's Git folder")
    # The branch made before it is recorded, and a retry makes the missing one.
    assert [repository.branch_created_at is not None for repository in api.item(item).repositories] == [True, False]
    assert (name in local_branches(second.checkout)) == moved_on
    if not moved_on:
        logs.unlink()
        (second.checkout / ".git" / "moved-logs").rename(logs)
        assert api.create(item).status_code == 200


def test_a_checkout_whose_git_folder_cannot_be_read_gets_no_branch(api, monkeypatch):
    server = api.repository("server")
    item = api.work_item()
    commands = []
    run = GitRunner.run

    def recorded(self, cwd, *args, **options):
        commands.append(args[0])
        return run(self, cwd, *args, **options)

    def unreadable(common):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(GitRunner, "run", recorded)
    monkeypatch.setattr(work_item_branch, "checkout_identity", unreadable)
    failed = api.create(item)

    assert [failure["git"] for failure in failed.json()["failures"]] == [
        "Cowork could not read this checkout's Git folder: Permission denied"]
    assert "update-ref" not in commands and branch_name(item) not in local_branches(server.checkout)


def test_a_failed_record_answers_git_failed_after_git_made_the_branch(api, monkeypatch):
    server = api.repository("server")
    item = api.work_item()

    def locked(**_):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(work_item_branch, "record_branch", locked)
    position = stream_position(db_uri=api.db_uri)
    failed = api.create(item)

    assert (failed.status_code, failed.json()) == (503, {
        "error": "git_failed",
        "failures": [{"resource_id": "server", "repo": "example/server", "git": NOT_RECORDED}],
    })
    assert branch_name(item) not in local_branches(server.checkout)
    assert api.item(item).branch is None
    assert api.events_since(position) == []
    monkeypatch.setattr(work_item_branch, "record_branch", record_branch)
    assert api.create(item).status_code == 200
    assert branch_name(item) in local_branches(server.checkout)


def test_a_failed_record_keeps_a_branch_that_moved_on_meanwhile(api, monkeypatch):
    server = api.repository("server")
    item = api.work_item()
    name = branch_name(item)

    def committed_meanwhile(**_):
        # Another tool commits on the new branch before Cowork's record fails.
        tree = git(server.checkout, "rev-parse", f"{name}^{{tree}}")
        moved = git(server.checkout, "commit-tree", tree, "-p", name, "-m", "work")
        git(server.checkout, "update-ref", f"refs/heads/{name}", moved)
        raise RuntimeError("database is locked")

    monkeypatch.setattr(work_item_branch, "record_branch", committed_meanwhile)
    failed = api.create(item)

    assert (failed.status_code, [failure["git"] for failure in failed.json()["failures"]]) == (503, [NOT_RECORDED_KEPT])
    assert name in local_branches(server.checkout)


def test_repositories_changed_as_the_run_starts_record_nothing(api, monkeypatch):
    """A change is refused from the run's start on, so only one between the Start's read and its run gets here."""
    first = api.repository("first")
    api.repository("second")
    item = api.work_item()
    branch_run = work_item_branch.branch_run

    def narrowed_first(**run):
        patch_work_item(
            db_uri=api.db_uri, owner_user_id="owner", work_item_id=item,
            patch=WorkItemPatch(repositories=[RepositorySelection(resource_id="second")]),
        )
        return branch_run(**run)

    monkeypatch.setattr(work_item_branch, "branch_run", narrowed_first)
    failed = api.create(item)

    assert (failed.status_code, failed.json()["error"]) == (503, "git_failed")
    assert [failure["git"] for failure in failed.json()["failures"]] == [NOT_RECORDED]
    record = api.item(item)
    assert record.branch is None
    assert [repository.resource_id for repository in record.repositories] == ["second"]
    assert record.repositories[0].branch_created_at is None
    assert branch_name(item) not in local_branches(first.checkout)


def test_the_first_build_session_record_carries_the_branch(api):
    api.repository("server")
    item = api.work_item()
    start_line = "Build the fix"
    get_ask_broker(db_uri=api.db_uri).open(
        ask=Ask(
            ask_id="next-build", kind="next_agent", summary="Build", answerable_in=["inbox"], work_item_id=item,
            proposal=Proposal(
                flow_agent="build", work_item_id=item, start_line=start_line, harness="claude_code",
                launch_mode="own_login", working_folder="/tmp/work",
            ),
        ),
        user_id="owner", project_id=api.project_id, source="sidecar",
    )
    assert api.create(item, ask_id="next-build").status_code == 200
    pick = GoPick(flow_agent="build", harness="claude_code", launch_mode="own_login", mode="manual")
    record_go(db_uri=api.db_uri, ask_id="next-build", pick=pick, start_line=start_line, go_by="click")
    session = str(uuid4())

    checked = api.http.post(GO_CHECK_PATH, headers={app_secret.HEADER: SECRET}, json={
        "ask_id": "next-build", "session_id": session, "telemetry": "cowork", "harness_version": None,
    })

    assert checked.status_code == 200, checked.text
    assert read_session_record(db_uri=api.db_uri, session_id=session).branch == branch_name(item)


def test_the_base_branchs_configured_remote_is_the_one_checked(api, tmp_path):
    server = api.repository("server")
    upstream = tmp_path / "upstream.git"
    git(tmp_path, "clone", "-q", "--bare", str(server.remote), str(upstream))
    item = api.work_item()
    git(server.seed, "push", "-q", str(upstream), f"staging:refs/heads/{branch_name(item)}")
    git(server.checkout, "remote", "add", "upstream", str(upstream))
    git(server.checkout, "config", "branch.staging.remote", "upstream")

    [repository] = api.check(item).json()["repositories"]

    assert repository["state"] == "taken"
    assert repository["git"].startswith(f"upstream has refs/heads/{branch_name(item)}")


def test_a_lone_remote_not_named_origin_is_checked_and_branched_from(api):
    server = api.repository("server")
    git(server.checkout, "remote", "rename", "origin", "fork")
    # Without a configured remote for the base, the only remote is the one used.
    git(server.checkout, "config", "--unset", "branch.staging.remote")
    remote_staging = server.advance_remote_staging()
    server.push_remote_branch("jdoe/held")
    item = api.work_item()

    [held] = api.check(item, name="jdoe/held").json()["repositories"]
    assert held["state"] == "taken"
    assert held["git"].startswith("fork has refs/heads/jdoe/held")

    created = api.create(item)

    assert created.status_code == 200, created.text
    assert git(server.checkout, "rev-parse", "refs/remotes/fork/staging") == remote_staging
    assert git(server.checkout, "rev-parse", branch_name(item)) == remote_staging


def test_a_new_prefix_names_new_work_and_leaves_a_made_branch_alone(api):
    server = api.repository("server")
    first = api.work_item()
    name = branch_name(first)
    assert api.create(first).status_code == 200
    made = git(server.checkout, "rev-parse", name)

    api.prefix("jd")
    second = api.work_item()

    assert api.check(second).json()["name"] == branch_name(second, prefix="jd")
    checked = api.check(first).json()
    assert (checked["name"], checked["own"]) == (name, True)
    assert api.item(first).branch == name
    assert git(server.checkout, "rev-parse", name) == made
    assert [branch for branch in local_branches(server.checkout) if branch.startswith("jd/")] == []


def test_a_start_never_waits_on_a_prefix(api, factory_home, monkeypatch):
    """A branch left to the server takes the stored prefix as it is, here never
    filled, and no GitHub call fills it first."""
    server = api.repository("server")
    github = GitHub()
    monkeypatch.setattr(branch_prefix, "DeveloperIntegrationService", github.service)
    with closing(factory_home.connect()) as connection:
        connection.execute("DELETE FROM settings WHERE key = 'factory_branch_prefix'")
        connection.commit()
    item = api.work_item()

    created = api.create(item)

    assert created.status_code == 200, created.text
    assert created.json()["branch"] == branch_name(item, prefix="")
    assert github.calls == []
    assert branch_name(item, prefix="") in local_branches(server.checkout)


def test_the_branch_routes_409_names_each_refusal(api):
    route = api.http.app.openapi()["paths"]["/api/v1/factory/work-items/{work_item_id}/branch"]["post"]
    assert route["responses"]["409"]["content"]["application/json"]["schema"]["anyOf"] == [
        {"$ref": "#/components/schemas/BranchBlockedRefusal"}, {"$ref": "#/components/schemas/NoRepositoryRefusal"},
        {"$ref": "#/components/schemas/AskChangedRefusal"}, {"$ref": "#/components/schemas/WorktreeUnavailableRefusal"},
        {"$ref": "#/components/schemas/AutoDeclinedRefusal"}, {"$ref": "#/components/schemas/QueueWaitsRefusal"},
    ]
