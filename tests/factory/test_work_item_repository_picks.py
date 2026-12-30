"""A work item's repositories come from the work: the coordinator picks them when it prepares the work item, they
become the work item's own while the person hasn't changed its list, and Plan's sign-off adds the ones its plan
names. Each agent then gets folders only there."""

from dataclasses import replace
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from sqlmodel import select

from cowork.coding.project_models import RepositoryResource
from cowork.factory.launches import fail_launch
from cowork.factory.models import AskRow, FactoryCoordinatorSuggestionRow
from cowork.factory.snapshot import read_factory_state
from cowork.factory.start_box import (
    FactoryProposalStart, FactoryStartRequest, answer_first_proposal, start_work_item,
)
from cowork.factory.todos import capture_todo
from cowork.factory.work_item_contracts import RepositorySelection, TodoCapture, WorkItemCreate, WorkItemPatch
from cowork.factory.work_items import create_work_item, get_work_item, patch_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_factory_mcp as mcp
from tests.factory.test_factory_mcp import agent_token, call, caller  # noqa: F401 - caller is a fixture
from tests.factory.test_coordinator import api  # noqa: F401 - a fixture
from tests.factory.test_handoff_answers import _answer, _next_gates
from tests.factory.test_handoffs import asks, running
from tests.factory.test_work_item_suggest import COORDINATOR, OPUS, SONNET, _menu

REASON = "The login flake lives in the server's auth tests."
NAMES = ("cowork-server", "cowork", "anton")


@pytest.fixture
def repositories(add_work_item_project_resources, tmp_path) -> dict[str, str]:
    """Give the Project three repositories with remotes and a checkout each, and answer their ids by name."""
    add_work_item_project_resources(*(
        RepositoryResource(id=f"repo-{name}", name=name, source_url=f"https://github.com/mindsdb/{name}",
                           local_path=str(tmp_path / name), default_branch="staging")
        for name in NAMES
    ))
    return {name: f"repo-{name}" for name in NAMES}


@pytest.fixture
def coordinator(caller, factory_work_item_project, repositories):
    scope, _, client = caller
    scope = replace(scope, project_id=factory_work_item_project, harness="claude_code", launch_mode="own_login")
    token = agent_token(scope, COORDINATOR, flow_agent="coordinator", work_item_id=None)
    from cowork.factory.model_menu import record_model_menu

    record_model_menu(db_uri=scope.db_uri, owner=scope.user_id, menu=_menu(OPUS, SONNET))
    return scope, token, client


def _work_item(scope):
    return create_work_item(
        db_uri=scope.db_uri, owner_user_id=scope.user_id, project_id=scope.project_id,
        item=WorkItemCreate(title="Fix the flaky login test"),
    )


def _create(scope, **fields):
    """A Create, whose first agent's card waits for the user's Start."""
    return start_work_item(db_uri=scope.db_uri, owner=scope.user_id, request=FactoryStartRequest(**{
        "request_id": uuid4(), "project_id": scope.project_id, "text": "Fix the flaky login test",
        "work_kind": "small_fix", "pick": {"model": SONNET, "effort": "medium", "ultracode": False},
        "memory_level": None, "coordinator_prepares": True, **fields,
    }))


def _ids(scope, item_id: str) -> list[str]:
    return [repo.resource_id for repo in get_work_item(
        db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item_id,
    ).repositories]


def _stored_pick(scope, item_id: str) -> tuple[list[str] | None, str | None]:
    with read_transaction(db_uri=scope.db_uri) as session:
        row = session.get(FactoryCoordinatorSuggestionRow, item_id)
        return row.repositories, row.repositories_from


async def test_the_coordinators_pick_becomes_the_work_items_repositories_and_the_window_reads_its_source(
    coordinator, repositories,
):
    scope, token, client = coordinator
    item = _work_item(scope)
    # A new work item takes every repository with a remote, until someone picks.
    assert _ids(scope, item.id) == list(repositories.values())
    read = await call(client, token, "work_item_get", work_item_id=item.id)
    assert read["project_repositories"] == [{"name": name, "repo": f"mindsdb/{name}"} for name in NAMES]

    # One name as Project settings lists it, one as owner/name, in another case; the pick keeps the coordinator's order.
    stored = await call(client, token, "work_item_suggest", work_item_id=item.id, reason=REASON,
                        repositories=["mindsdb/Cowork-Server", "anton"], repositories_from="ticket")
    assert stored == {"stored": True, "repositories": "applied"}
    picked = [repositories["cowork-server"], repositories["anton"]]
    assert _ids(scope, item.id) == picked
    assert _stored_pick(scope, item.id) == (picked, "ticket")
    window, = read_factory_state(db_uri=scope.db_uri, owner_user_id=scope.user_id).work_items
    assert (window.suggestion.repositories, window.suggestion.repositories_from) == (picked, "ticket")

    # A newer pick replaces the older one while the person hasn't changed the list.
    await call(client, token, "work_item_suggest", work_item_id=item.id, reason=REASON,
               repositories=["cowork-server"], repositories_from="start_text")
    assert _ids(scope, item.id) == [repositories["cowork-server"]]


@pytest.mark.parametrize("own", [["cowork"], []], ids=["one-repository", "emptied"])
async def test_a_pick_never_overrides_the_persons_own_list(coordinator, repositories, own):
    scope, token, client = coordinator
    item = _work_item(scope)
    patch_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id, patch=WorkItemPatch(
        repositories=[RepositorySelection(resource_id=repositories[name]) for name in own],
    ))
    stored = await call(client, token, "work_item_suggest", work_item_id=item.id, reason=REASON,
                        repositories=["cowork-server"], repositories_from="context")
    assert stored == {"stored": True, "repositories": "user_changed"}
    # The suggestion keeps the pick, so the Start card can count it, and the person's list stays.
    assert _ids(scope, item.id) == [repositories[name] for name in own]
    assert _stored_pick(scope, item.id) == ([repositories["cowork-server"]], "context")


async def test_a_bad_pick_is_refused_whole(coordinator, repositories):
    scope, token, client = coordinator
    item = _work_item(scope)
    unknown = await mcp.library_call(client, token, "work_item_suggest", work_item_id=item.id, reason=REASON,
                                     repositories=["mindshub_frontend"], repositories_from="ticket")
    assert unknown == ("invalid_argument: 'mindshub_frontend' is not a repository of this project. Name one of: "
                       "cowork-server, cowork, anton.")
    unsourced = await mcp.library_call(client, token, "work_item_suggest", work_item_id=item.id, reason=REASON,
                                       repositories=["cowork"])
    assert unsourced.startswith("invalid_argument")
    with read_transaction(db_uri=scope.db_uri) as session:
        assert session.exec(select(FactoryCoordinatorSuggestionRow)).all() == []
    assert _ids(scope, item.id) == list(repositories.values())


async def test_a_pick_the_project_cannot_supply_is_refused_with_its_reason(
    coordinator, repositories, add_work_item_project_resources, tmp_path,
):
    """A repository with no default branch can't be a work item's, which the tool says, as work_item_create does."""
    scope, token, client = coordinator
    item = _work_item(scope)
    await call(client, token, "work_item_suggest", work_item_id=item.id, reason=REASON,
               repositories=["cowork"], repositories_from="ticket")
    add_work_item_project_resources(RepositoryResource(
        id="repo-new", name="new", source_url="https://github.com/mindsdb/new", local_path=str(tmp_path / "new"),
    ))
    refused = await mcp.library_call(client, token, "work_item_suggest", work_item_id=item.id, reason=REASON,
                                     repositories=["new"], repositories_from="ticket")
    assert refused == "repository_unavailable: Repository new (repo-new) is missing its default branch"
    assert _stored_pick(scope, item.id) == ([repositories["cowork"]], "ticket")
    assert _ids(scope, item.id) == [repositories["cowork"]]


def _captured(scope):
    return capture_todo(db_uri=scope.db_uri, owner=scope.user_id,
                        capture=TodoCapture(title="Bump the lint config", project_id=scope.project_id))


async def test_a_pick_for_a_todo_becomes_its_repositories_while_the_person_has_not_changed_them(
    coordinator, repositories,
):
    scope, token, client = coordinator
    untouched, picked = _captured(scope), _captured(scope)
    patch_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=picked.id, patch=WorkItemPatch(
        repositories=[RepositorySelection(resource_id=repositories["anton"])],
    ))
    for todo in (untouched, picked):
        await call(client, token, "work_item_suggest", work_item_id=todo.id, reason=REASON, work_kind="small_fix",
                   repositories=["cowork"], repositories_from="start_text")
        assert _stored_pick(scope, todo.id) == ([repositories["cowork"]], "start_text")
    assert _ids(scope, untouched.id) == [repositories["cowork"]]
    assert _ids(scope, picked.id) == [repositories["anton"]]
    # The to-do stays a to-do with no kind and no card.
    item = get_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=untouched.id)
    assert (item.item_type, item.work_kind) == ("todo", None)
    with read_transaction(db_uri=scope.db_uri) as session:
        assert session.exec(select(AskRow)).all() == []


def _click_start(scope, ask_id: str) -> None:
    with write_transaction(db_uri=scope.db_uri) as session:
        row = session.get(AskRow, ask_id)
        answer_first_proposal(session=session, db_uri=scope.db_uri, row=row, answer=FactoryProposalStart(
            decision="start", opened_seq=row.opened_seq, memory_level=None,
            pick={"model": SONNET, "effort": "medium", "ultracode": False},
        ))


@pytest.mark.parametrize("launched", [False, True], ids=["go-not-used", "go-used"])
async def test_a_pick_after_the_users_start_is_not_applied(coordinator, repositories, launched):
    """The agents work in the repositories the card showed when the user clicked Start, before and after its launch."""
    scope, token, client = coordinator
    receipt = _create(scope)
    _click_start(scope, receipt.proposal_ask_id)
    if launched:
        with write_transaction(db_uri=scope.db_uri) as session:
            session.get(AskRow, receipt.proposal_ask_id).go_used_at = datetime.now(UTC)
    stored = await call(client, token, "work_item_suggest", work_item_id=receipt.id, reason=REASON,
                        repositories=["cowork-server"], repositories_from="ticket")
    assert stored == {"stored": True, "repositories": "started"}
    # The suggestion names only a pick its card can show, so the window never reads one the agent didn't start on.
    assert _stored_pick(scope, receipt.id) == (None, None)
    assert _ids(scope, receipt.id) == list(repositories.values())
    with read_transaction(db_uri=scope.db_uri) as session:
        row = session.get(AskRow, receipt.proposal_ask_id)
        assert (row.state, row.go_recorded_at is not None) == ("answered", True)


@pytest.mark.parametrize("person_changed", [False, True], ids=["coordinators-list", "persons-list"])
async def test_a_pick_applies_again_once_a_failed_launch_reopened_the_card(coordinator, repositories, person_changed):
    """A pick sent while the Start waited leaves the applied pick on record, so the list still reads as the
    coordinator's. The person's own list stays theirs."""
    scope, token, client = coordinator
    receipt = _create(scope)

    async def pick(name: str, outcome: str = "applied") -> None:
        stored = await call(client, token, "work_item_suggest", work_item_id=receipt.id, reason=REASON,
                            repositories=[name], repositories_from="ticket")
        assert stored == {"stored": True, "repositories": outcome}

    await pick("cowork-server")
    _click_start(scope, receipt.proposal_ask_id)
    await pick("cowork", "started")
    assert _ids(scope, receipt.id) == [repositories["cowork-server"]]
    assert _stored_pick(scope, receipt.id) == ([repositories["cowork-server"]], "ticket")
    fail_launch(db_uri=scope.db_uri, session_id=str(uuid4()), reason="go_check_unanswered",
                ask_id=receipt.proposal_ask_id)
    with read_transaction(db_uri=scope.db_uri) as session:
        assert session.get(AskRow, receipt.proposal_ask_id).state == "open"
    if person_changed:
        patch_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=receipt.id, patch=WorkItemPatch(
            repositories=[RepositorySelection(resource_id=repositories["anton"])],
        ))
    await pick("cowork", "user_changed" if person_changed else "applied")
    assert _ids(scope, receipt.id) == [repositories["anton" if person_changed else "cowork"]]


async def test_a_pick_reopens_the_waiting_start_card_on_the_picked_repositories(coordinator, repositories):
    scope, token, client = coordinator
    receipt = _create(scope)

    def card() -> AskRow:
        with read_transaction(db_uri=scope.db_uri) as session:
            return session.exec(select(AskRow).where(
                AskRow.work_item_id == receipt.id, AskRow.kind == "next_agent", AskRow.state == "open",
            )).one()

    assert [repo["resource_id"] for repo in card().proposal["repositories"]] == list(repositories.values())
    await call(client, token, "work_item_suggest", work_item_id=receipt.id, reason=REASON,
               repositories=["cowork-server"], repositories_from="ticket")
    assert [repo["resource_id"] for repo in card().proposal["repositories"]] == [repositories["cowork-server"]]


async def test_plans_sign_off_adds_the_repositories_its_plan_names(caller, factory_work_item_project, repositories, api):
    item, scope, _, token, client = running(caller, factory_work_item_project, kind="small_fix")
    patch_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id, patch=WorkItemPatch(
        repositories=[RepositorySelection(resource_id=repositories["cowork-server"])],
    ))
    # Only the sign-off carries them, and an unknown name is refused with the project's names.
    early = await mcp.library_call(client, token, "step_done", agent_step="draft", repositories=["cowork"])
    assert early == ("invalid_argument: Send repositories only with the Plan agent's sign-off. To work in another"
                     " repository later, ask for it with repository_add.")
    unknown = await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Fix it",
                                     repositories=["mindshub_frontend"])
    assert unknown.startswith("invalid_argument: 'mindshub_frontend' is not a repository of this project.")
    assert _ids(scope, item.id) == [repositories["cowork-server"]] and asks(scope) == []

    # A name the work item has changes nothing, and a new one joins after the work item's own.
    receipt = await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Fix it",
                                     repositories=["cowork-server", "mindsdb/anton", "cowork"])
    sign_off, = asks(scope)
    assert receipt == {"gate_ask_id": sign_off.ask_id}
    assert _ids(scope, item.id) == [repositories[name] for name in ("cowork-server", "anton", "cowork")]
    async with api as web:
        assert (await _answer(web, sign_off, "sign_off")).status_code == 200
    # Build's card opens on all three, so Build gets a folder in each.
    following, = _next_gates(scope.db_uri, item.id)
    assert [repo.resource_id for repo in following.proposal.repositories] == [
        repositories[name] for name in ("cowork-server", "anton", "cowork")
    ]


def _branch_made(scope, item_id: str) -> None:
    """Mark the work item's branch made in its first repository, as Build's first start does."""
    from cowork.factory.models import FactoryWorkItemRepositoryRow

    with write_transaction(db_uri=scope.db_uri) as session:
        row = session.exec(select(FactoryWorkItemRepositoryRow).where(
            FactoryWorkItemRepositoryRow.work_item_id == item_id,
        ).order_by(FactoryWorkItemRepositoryRow.position)).first()
        row.branch_created_at = datetime.now(UTC)
        session.add(row)


@pytest.mark.parametrize("picked", ["cowork", "cowork-server"], ids=["without-the-branch", "with-the-branch"])
async def test_a_pick_waits_once_the_branch_exists(coordinator, repositories, picked):
    """The person can still take off a repository that has no branch, and the coordinator's pick takes none off."""
    scope, token, client = coordinator
    item = _work_item(scope)
    _branch_made(scope, item.id)
    stored = await call(client, token, "work_item_suggest", work_item_id=item.id, reason=REASON,
                        repositories=[picked], repositories_from="ticket")
    assert stored == {"stored": True, "repositories": "fixed"}
    assert _ids(scope, item.id) == list(repositories.values())


async def test_plans_sign_off_is_refused_its_repositories_once_the_branch_exists(
    caller, factory_work_item_project, repositories,
):
    item, scope, _, token, client = running(caller, factory_work_item_project, kind="small_fix")
    before = _ids(scope, item.id)
    patch_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id, patch=WorkItemPatch(
        repositories=[RepositorySelection(resource_id=repositories["cowork-server"])],
    ))
    _branch_made(scope, item.id)
    refused = await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Fix it",
                                     repositories=["cowork"])
    assert refused.startswith("invalid_argument: The work item's repositories are fixed now.")
    assert _ids(scope, item.id) == [repositories["cowork-server"]] != before and asks(scope) == []
