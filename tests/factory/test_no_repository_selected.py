"""A work item with no repository in a Project with several: the person or Plan picks before an agent makes its
branch, so a hand-off's Start, a to-do's Start, Auto and Plan's sign-off never take the whole list. A Project with
one repository keeps using it, and a to-do whose agents make no branch takes them all."""

from uuid import UUID, uuid4

import pytest
from sqlmodel import Session, delete

from cowork.coding.project_models import RepositoryResource
from cowork.coding.workspace import GitRunner
from cowork.db import session as db_session
from cowork.factory import auto_mode
from cowork.factory.ask_records import AutoAnswer, proposal_of
from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH
from cowork.factory.event_stream import stream_position
from cowork.factory.models import AskRow
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_contracts import RepositorySelection, WorkItemPatch
from cowork.factory.work_items import get_work_item, get_work_item_in_transaction, patch_work_item
from cowork.factory.write_path import read_transaction
from cowork.models.project import Project
from cowork.models.project_repository import ProjectRepository
from tests.factory import test_factory_mcp as mcp, test_start_box
from tests.factory.test_auto_mode import (
    OWN_CODEX_ENGINE, _auto_next_ask, _card, _edit, _item, _log, _offer, _opened_on, _row,
)
from tests.factory.test_factory_mcp import caller  # noqa: F401 - a fixture
from tests.factory.test_handoff_answers import _answer, _branch_start, _gate, _next_gates, _only_card, _start_item
from tests.factory.test_handoffs import asks, running
from tests.factory.test_launch_go import OWNER
from tests.factory.test_start_box import PICK, START
from tests.factory.test_worktrees import git, make_repository

api = test_start_box.api
body = test_start_box.body

BRANCH = "work-item-fixture"


@pytest.fixture
def add_repository(add_work_item_project_resources, tmp_path):
    """Give the Project a repository with a remote and a checkout, and answer the checkout. ``default_branch`` None
    is a repository that no work item can take until the person fixes it in the Project."""
    def add(name: str, *, default_branch: str | None = "staging"):
        checkout = make_repository(tmp_path, name)
        add_work_item_project_resources(RepositoryResource(
            id=name, name=name, source_url=f"https://github.com/example/{name}", local_path=str(checkout),
            default_branch=default_branch,
        ))
        return checkout

    return add


@pytest.fixture
def git_commands(monkeypatch) -> list[tuple[str, ...]]:
    """Every Git command Cowork runs."""
    commands: list[tuple[str, ...]] = []
    run = GitRunner.run

    def recorded(self, cwd, *args, **options):
        commands.append(args)
        return run(self, cwd, *args, **options)

    monkeypatch.setattr(GitRunner, "run", recorded)
    return commands


def _held(home, item_id: str) -> list[str]:
    item = get_work_item(db_uri=home.db_uri, owner_user_id=OWNER, work_item_id=item_id)
    return [repository.resource_id for repository in item.repositories]


# A hand-off's Start


@pytest.mark.parametrize("client_default", ["staging", None], ids=["both-usable", "one-with-no-default-branch"])
async def test_a_hand_offs_start_with_no_repository_waits_for_a_pick_and_runs_no_git(
    api, body, factory_home, add_repository, git_commands, client_default,
):
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        card = _only_card(factory_home)
        checkouts = [add_repository("parser"), add_repository("client", default_branch=client_default)]
        git_commands.clear()

        refused = await _branch_start(client, card, pick=PICK)

        assert (refused.status_code, refused.json()) == (409, {"error": "no_repository_selected"})
        assert git_commands == []
        assert all(git(checkout, "branch", "--list", BRANCH) == "" for checkout in checkouts)
        assert _only_card(factory_home).opened_seq == card.opened_seq
        item = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=item_id)
        assert (item.branch, item.repositories) == (None, [])

        # The person picks one, and the Start makes the branch there alone.
        patched = await client.patch(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}", headers=START,
                                     json={"repositories": [{"resource_id": "parser"}]})
        assert patched.status_code == 200, patched.text
        started = await _branch_start(client, _only_card(factory_home), pick=PICK)
        assert started.status_code == 200, started.text
        assert [bool(git(checkout, "branch", "--list", BRANCH)) for checkout in checkouts] == [True, False]


async def test_a_hand_offs_start_with_no_repository_takes_the_projects_only_one(api, body, factory_home, add_repository):
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        checkout = add_repository("parser")
        started = await _branch_start(client, _only_card(factory_home), pick=PICK)
        assert started.status_code == 200, started.text
    assert _held(factory_home, item_id) == ["parser"]
    assert git(checkout, "branch", "--list", BRANCH)


async def test_generals_answer_starts_with_no_repository_in_a_project_with_several(
    api, body, factory_home, add_repository, git_commands,
):
    async with api as client:
        item_id, _ = await _start_item(client, body, "general")
        await _gate(client, item_id)
        add_repository("parser")
        add_repository("client")
        git_commands.clear()
        card = _only_card(factory_home)
        assert card.proposal.flow_agent == "answer"
        assert (await _answer(client, card, "start", pick=PICK)).status_code == 200
    assert git_commands == [] and _held(factory_home, item_id) == []


# A to-do's Start


async def _captured_todo(client, body) -> str:
    """A to-do captured while the Project has no repository."""
    captured = await client.post(f"{FACTORY_WORK_ITEMS_PATH}/todos", headers=START,
                                 json={"title": "Bump the lint config", "project_id": body["project_id"]})
    assert captured.status_code == 201, captured.text
    return captured.json()["id"]


async def _start_todo(client, body, item_id: str, kind: str | None, *, prepares: bool = True):
    return await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={
        **body, "request_id": str(uuid4()), "work_item_id": item_id, "work_kind": kind, "coordinator_prepares": prepares,
    })


@pytest.mark.parametrize("client_default", ["staging", None], ids=["both-usable", "one-with-no-default-branch"])
@pytest.mark.parametrize(("kind", "prepares"), [
    ("feature", True), ("feature", False), ("debug", True), ("docs", True), (None, True),
], ids=["feature", "feature-with-its-go", "debug", "docs", "no-kind-yet"])
async def test_the_start_of_a_todo_with_no_repository_waits_for_a_pick_in_a_project_with_several(
    api, body, factory_home, add_repository, kind, prepares, client_default,
):
    async with api as client:
        item_id = await _captured_todo(client, body)
        add_repository("parser")
        add_repository("client", default_branch=client_default)
        before = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=item_id)
        written = stream_position(db_uri=factory_home.db_uri)

        refused = await _start_todo(client, body, item_id, kind, prepares=prepares)

        assert (refused.status_code, refused.json()) == (422, {
            "detail": "This to-do has no repository, and its project has several. Select one, then start it.",
            "reason": "no_repository_selected",
        })
        assert get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=item_id) == before
        assert before.item_type == "todo" and stream_position(db_uri=factory_home.db_uri) == written
        assert read_factory_state(db_uri=factory_home.db_uri).open_asks == []

        patched = await client.patch(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}", headers=START,
                                     json={"repositories": [{"resource_id": "parser"}]})
        assert patched.status_code == 200, patched.text
        started = await _start_todo(client, body, item_id, kind)
        assert started.status_code == 201, started.text
    assert _held(factory_home, item_id) == ["parser"]


async def test_the_start_of_a_todo_says_what_to_fix_where_no_repository_is_usable(
    api, body, factory_home, add_repository,
):
    async with api as client:
        item_id = await _captured_todo(client, body)
        add_repository("parser", default_branch=None)
        add_repository("client", default_branch=None)
        written = stream_position(db_uri=factory_home.db_uri)

        refused = await _start_todo(client, body, item_id, "feature")

    assert (refused.status_code, refused.json()) == (422, {"detail": (
        "Repository parser (parser) is missing its default branch. Repository client (client) is missing its default"
        " branch"
    )})
    assert stream_position(db_uri=factory_home.db_uri) == written


@pytest.mark.parametrize("kind", ["general", "pr_review"])
async def test_a_todo_whose_agents_make_no_branch_takes_every_repository(api, body, factory_home, add_repository, kind):
    async with api as client:
        item_id = await _captured_todo(client, body)
        add_repository("parser")
        add_repository("client")
        started = await _start_todo(client, body, item_id, kind)
        assert started.status_code == 201, started.text
    assert _held(factory_home, item_id) == ["parser", "client"]


@pytest.mark.parametrize("names", [("parser",), ()], ids=["one-repository", "no-repository"])
@pytest.mark.parametrize("kind", ["feature", None], ids=["feature", "no-kind-yet"])
async def test_a_todo_with_no_repository_starts_on_what_a_project_with_at_most_one_has(
    api, body, factory_home, add_repository, names, kind,
):
    async with api as client:
        item_id = await _captured_todo(client, body)
        for name in names:
            add_repository(name)
        started = await _start_todo(client, body, item_id, kind)
        assert started.status_code == 201, started.text
    assert _held(factory_home, item_id) == list(names)


# Auto


async def test_auto_waits_for_a_pick_before_it_starts_a_writer_with_no_repository(
    api, body, factory_home, add_repository, git_commands,
):
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home, own=OWN_CODEX_ENGINE, kind="feature")
        # With no repository in the Project, Auto's Start is still the card's, and its branch step answers why.
        assert _card(factory_home, ask_id).auto == AutoAnswer(decision="start")
        checkouts = [add_repository("parser")]
        assert _card(factory_home, ask_id).auto == AutoAnswer(decision="start")
        checkouts.append(add_repository("client"))
        git_commands.clear()

        card = _card(factory_home, ask_id)
        assert card.auto is None and card.proposal.flow_agent == "build"
        pick = {**_opened_on(card), "engine_permission_mode": "supervised"}
        declined = await _branch_start(client, card, pick=pick, by_auto=True)
        assert (declined.status_code, declined.json()) == (409, {"error": "auto_declined"})
        assert git_commands == [] and _log(factory_home, item_id) == []
        assert all(git(checkout, "branch", "--list", BRANCH) == "" for checkout in checkouts)

        patched = await client.patch(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}", headers=START,
                                     json={"repositories": [{"resource_id": "client"}]})
        assert patched.status_code == 200, patched.text
        assert _card(factory_home, ask_id).auto == AutoAnswer(decision="start")


async def test_auto_starts_an_agent_that_makes_no_branch_with_no_repository(api, body, factory_home, add_repository):
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home)
        add_repository("parser")
        add_repository("client")
        card = _card(factory_home, ask_id)
        assert (card.proposal.flow_agent, card.auto) == ("answer", AutoAnswer(decision="start"))
        started = await _answer(client, card, "start", by_auto=True, pick=_opened_on(card))
        assert started.status_code == 200, started.text
    assert _held(factory_home, item_id) == []


async def test_auto_starts_no_writer_in_a_project_that_is_gone(api, body, factory_home):
    async with api as client:
        _, ask_id = await _auto_next_ask(client, body, factory_home, own=OWN_CODEX_ENGINE, kind="feature")
    assert _offer(factory_home, ask_id) == AutoAnswer(decision="start")
    gone = str(uuid4())
    _edit(factory_home, ask_id, _item(project_id=gone))
    _edit(factory_home, ask_id, _row(project_id=gone))
    assert _offer(factory_home, ask_id) is None
    # The project's other settings can't be read either, so the repository check is also read alone.
    with read_transaction(db_uri=factory_home.db_uri) as session:
        row = session.get(AskRow, ask_id)
        item = get_work_item_in_transaction(session=session, owner_user_id=OWNER, work_item_id=row.work_item_id)
        assert auto_mode._waits_for_a_repository(session=session, item=item, proposal=proposal_of(row=row))


# Plan's sign-off


@pytest.fixture
def named(add_work_item_project_resources, tmp_path):
    """Give the Project a repository with a remote for each name."""
    def add(*names: str) -> None:
        add_work_item_project_resources(*(
            RepositoryResource(id=f"repo-{name}", name=name, source_url=f"https://github.com/example/{name}",
                               local_path=str(tmp_path / name), default_branch="staging")
            for name in names
        ))

    return add


def _select(scope, item_id: str, *names: str) -> None:
    patch_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item_id, patch=WorkItemPatch(
        repositories=[RepositorySelection(resource_id=f"repo-{name}") for name in names],
    ))


async def _sign_off(client, token, **fields):
    return await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Fix the parser", **fields)


async def test_plans_sign_off_names_a_repository_before_a_writer_that_would_stop_for_one(
    caller, factory_work_item_project, named,  # noqa: F811
):
    item, scope, _, token, client = running(caller, factory_work_item_project)
    named("parser", "client")

    refused = await _sign_off(client, token)

    assert refused == (
        "invalid_argument: This work item has no repository yet, and Build needs one for its branch. Send repositories"
        " with your sign-off, one or more of: example/parser, example/client."
    )
    assert asks(scope) == []

    receipt = await _sign_off(client, token, repositories=["client"])
    sign_off, = asks(scope)
    assert receipt == {"gate_ask_id": sign_off.ask_id}
    held = get_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id).repositories
    assert [repository.resource_id for repository in held] == ["repo-client"]


async def test_plans_sign_off_that_names_a_repository_no_work_item_can_take_is_refused_with_its_reason(
    caller, factory_work_item_project, named, add_work_item_project_resources,  # noqa: F811
):
    item, scope, _, token, client = running(caller, factory_work_item_project)
    named("parser")
    add_work_item_project_resources(RepositoryResource(
        id="repo-client", name="client", source_url="https://github.com/example/client",
    ))
    # The hint names only what the next sign-off can take.
    assert (await _sign_off(client, token)).endswith("one or more of: example/parser.")

    refused = await _sign_off(client, token, repositories=["client"])

    assert refused == (
        "invalid_argument: Repository client (repo-client) is missing its default branch. Tell the person to fix it in"
        " Project settings, then sign off again."
    )
    assert asks(scope) == []
    held = get_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id).repositories
    assert held == []


async def test_plans_sign_off_takes_each_name_its_hint_lists_where_two_repositories_share_one(
    caller, factory_work_item_project, add_work_item_project_resources,  # noqa: F811
):
    item, scope, _, token, client = running(caller, factory_work_item_project)
    add_work_item_project_resources(*(
        RepositoryResource(id=owner, name="api", source_url=f"https://github.com/{owner}/api", default_branch=default)
        for owner, default in (("legacy", None), ("example", "staging"))
    ))

    refused = await _sign_off(client, token)
    assert refused.endswith("one or more of: example/api."), refused

    assert set(await _sign_off(client, token, repositories=["example/api"])) == {"gate_ask_id"}
    held = get_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id).repositories
    assert [repository.resource_id for repository in held] == ["example"]


async def test_plans_sign_off_says_what_to_fix_where_no_repository_is_usable(
    caller, factory_work_item_project, add_work_item_project_resources,  # noqa: F811
):
    _, scope, _, token, client = running(caller, factory_work_item_project)
    add_work_item_project_resources(*(
        RepositoryResource(id=f"repo-{name}", name=name, source_url=f"https://github.com/example/{name}")
        for name in ("parser", "client")
    ))

    assert await _sign_off(client, token) == (
        "invalid_argument: Repository parser (repo-parser) is missing its default branch. Repository client"
        " (repo-client) is missing its default branch. Tell the person to fix it in Project settings, then sign off again."
    )
    assert asks(scope) == []


@pytest.mark.parametrize(("kind", "projects", "selected"), [
    ("general", ("parser", "client"), ()),
    ("feature", ("parser",), ()),
    ("feature", (), ()),
    ("feature", ("parser", "client"), ("parser",)),
], ids=["general", "one-repository", "no-repository", "already-selected"])
async def test_plans_sign_off_needs_no_repository_where_no_start_would_stop_for_one(
    caller, factory_work_item_project, named, kind, projects, selected,  # noqa: F811
):
    item, scope, _, token, client = running(caller, factory_work_item_project, kind=kind)
    named(*projects)
    if selected:
        _select(scope, item.id, *selected)

    receipt = await _sign_off(client, token)

    sign_off, = asks(scope)
    assert receipt == {"gate_ask_id": sign_off.ask_id}


async def test_plans_pick_of_the_kind_decides_whether_its_sign_off_names_a_repository(
    caller, factory_work_item_project, named,  # noqa: F811
):
    item, scope, _, token, client = running(caller, factory_work_item_project, kind=None)
    named("parser", "client")

    refused = await _sign_off(client, token, work_kind="debug")

    assert "Debug needs one for its branch" in refused
    # The refused call keeps nothing, so Plan can still pick another kind.
    assert get_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id).work_kind is None
    assert set(await _sign_off(client, token, work_kind="general")) == {"gate_ask_id"}


async def test_plans_sign_off_goes_through_once_its_project_is_gone(
    caller, factory_home, factory_work_item_project, named,  # noqa: F811
):
    _, scope, _, token, client = running(caller, factory_work_item_project)
    named("parser", "client")
    with Session(db_session.get_engine(factory_home.db_uri)) as session:
        session.exec(delete(ProjectRepository))
        session.exec(delete(Project).where(Project.id == UUID(factory_work_item_project)))
        session.commit()

    # A name can't be checked any more, so the hint says to sign off without one.
    refused = await _sign_off(client, token, repositories=["client"])
    assert refused == (
        "invalid_argument: The work item's project is gone, so it has no repository to name. Sign off without"
        " repositories."
    )
    assert asks(scope) == []

    receipt = await _sign_off(client, token)
    sign_off, = asks(scope)
    assert receipt == {"gate_ask_id": sign_off.ask_id}


async def test_a_writers_sign_off_needs_no_repository(caller, factory_work_item_project, named):  # noqa: F811
    _, scope, _, token, client = running(caller, factory_work_item_project, role="debug", kind="debug")
    named("parser", "client")
    assert set(await _sign_off(client, token)) == {"gate_ask_id"}


async def test_a_repeat_of_an_answered_sign_off_still_answers_its_ask(
    caller, factory_work_item_project, named, api,  # noqa: F811
):
    item, scope, _, token, client = running(caller, factory_work_item_project)
    receipt = await _sign_off(client, token)
    sign_off, = asks(scope)
    async with api as web:
        assert (await _answer(web, sign_off, "sign_off")).status_code == 200
    named("parser", "client")
    assert await _sign_off(client, token) == receipt
    assert len(_next_gates(scope.db_uri, item.id)) == 1
