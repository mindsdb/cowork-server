"""Create opens a work item's first agent's card with no go, for every kind of work, from the Start box, a to-do or
the coordinator, and whatever the project's coordinator is doing. No agent starts until the user's Start on the card,
which needs a clone of each repository the work item holds. A to-do keeps its repositories and its mode."""

from typing import get_args
from uuid import UUID, uuid4

import pytest
from sqlmodel import Session

from cowork.coding.project_models import RepositoryResource
from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory import events, start_box
from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH
from cowork.factory.coordinator import project_coordinator_launch
from cowork.factory.event_stream import append_event
from cowork.factory.first_start import first_agent
from cowork.factory.launches import fail_launch
from cowork.factory.models import AskRow, FactorySessionRow
from cowork.factory.project_modes import remember_mode
from cowork.factory.snapshot import read_factory_state
from cowork.factory.start_box import AgentProposal, ProposedAgent, add_coordinator_work_item, propose_agent
from cowork.factory.work_item_contracts import PR_FIX, WorkItemRepository, WorkKind
from cowork.factory.work_item_repositories import uncloned_repositories
from cowork.factory.work_items import get_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.schemas.project_repositories import ProjectResourcePatch
from cowork.services.project_repositories import ProjectRepositoryService
from cowork.services.projects import ProjectService
from tests.factory import test_start_box
from tests.factory.test_coordinator_prepares import COORDINATOR, _launch_coordinator, _start_the_card
from tests.factory.test_launch_go import OWNER, check
from tests.factory.test_pr_fix_start import TARGET as PR_TARGET
from tests.factory.test_pr_fix_start import pr_body  # noqa: F401 - a fixture
from tests.factory.test_start_box import PICK, START, _events, _todo, _work_item_rows

api = test_start_box.api
body = test_start_box.body

CLONE = "Clone this repository to start an agent on it."


def _stop_coordinator(home, project_id: str, *, state: str) -> None:
    """Leave the project's running coordinator ``stopped``, or the project with none after a clean end."""
    if state == "none":
        append_event(db_uri=home.db_uri, event=events.SessionEnded(
            user_id=OWNER, project_id=project_id, session_id=COORDINATOR, harness="claude_code", source="launcher",
            data=events.ReasonData(reason="exited"),
        ))
    else:
        with write_transaction(db_uri=home.db_uri) as session:
            row = session.get(FactorySessionRow, COORDINATOR)
            row.projection = {**row.projection, "state": state}


def _coordinator_state(home, project_id: str) -> str:
    with read_transaction(db_uri=home.db_uri) as session:
        launch = project_coordinator_launch(session=session, owner=OWNER, project_id=project_id)
        if launch is None:
            return "none"
        state = session.get(FactorySessionRow, launch.session_id).projection["state"]
        return "stopped" if state == "stopped" else "running"


def _ask(home, ask_id: str) -> AskRow:
    with read_transaction(db_uri=home.db_uri) as session:
        row = session.get(AskRow, ask_id)
        session.expunge(row)
        return row


def _item(home, item_id: str):
    return get_work_item(db_uri=home.db_uri, owner_user_id=OWNER, work_item_id=item_id)


def _held(home, item_id: str) -> list[tuple[str, str]]:
    return [(repo.resource_id, repo.base_branch) for repo in _item(home, item_id).repositories]


async def _first_start(client, item_id: str) -> dict:
    read = await client.get(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}/first-start", headers=START)
    assert read.status_code == 200, read.text
    return read.json()


async def _click_start(client, ask: AskRow):
    return await client.post(f"/api/v1/factory/asks/{ask.ask_id}/answer", headers=START, json={
        "decision": "start", "opened_seq": ask.opened_seq, "pick": PICK, "memory_level": None,
    })


KINDS: tuple[WorkKind | None, ...] = (None, *get_args(WorkKind))


@pytest.mark.parametrize("coordinator", ["none", "running", "stopped"])
@pytest.mark.parametrize(("source", "kind"), [
    *(("box", kind) for kind in KINDS), *(("todo", kind) for kind in KINDS),
    # The coordinator adds work with no kind, and the user's pick on its page can't make it Fix my PR, which starts
    # from the Start box's PR link alone.
    *(("coordinator", kind) for kind in KINDS if kind != PR_FIX),
], ids=lambda value: value or "no-kind")
async def test_no_agent_starts_before_the_users_start_and_that_start_works(
    api, pr_body, factory_home, monkeypatch, source, kind, coordinator,  # noqa: F811
):
    monkeypatch.setattr(start_box, "check_own_pr", lambda **kwargs: PR_TARGET)
    project_id = pr_body["project_id"]
    if source == "coordinator" or coordinator != "none":
        _launch_coordinator(factory_home.db_uri, project_id)
    if source != "coordinator" and coordinator == "stopped":
        _stop_coordinator(factory_home, project_id, state=coordinator)
    async with api as client:
        if source == "coordinator":
            item_id = add_coordinator_work_item(
                db_uri=factory_home.db_uri, owner=OWNER, project_id=project_id, session_id=COORDINATOR,
                title="Fix the login test", description="It fails one run in ten.", source=None,
            ).id
            if coordinator != "running":
                _stop_coordinator(factory_home, project_id, state=coordinator)
            if kind is not None:
                patched = await client.patch(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}", headers=START, json={"work_kind": kind})
                assert patched.status_code == 200, patched.text
        else:
            request = {**pr_body, "work_kind": kind, "coordinator_prepares": True}
            if source == "todo":
                request["work_item_id"] = (await _todo(client, project_id))["id"]
            posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=request)
            assert posted.status_code == 201, posted.text
            item_id = posted.json()["id"]
            # A replay answers the same work item and card, and writes nothing.
            written = len(_events(home=factory_home))
            replay = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=request)
            assert (replay.status_code, replay.json()) == (201, posted.json())
            assert len(_events(home=factory_home)) == written
            assert _work_item_rows(factory_home) == [item_id]
        assert _coordinator_state(factory_home, project_id) == coordinator

        stage = await _first_start(client, item_id)
        assert (stage["state"], stage["flow_agent"], stage["work_kind"]) == ("open", first_agent(kind), kind)
        ask = _ask(factory_home, stage["ask_id"])
        assert (ask.state, ask.go_recorded_at, ask.go_used_at, ask.go_pick) == ("open", None, None, None)
        assert (await check(client, session_id=str(uuid4()), ask_id=ask.ask_id)).status_code == 404
        item = _item(factory_home, item_id)
        assert (item.item_type, item.state, item.session_ids) == ("work_item", "draft", [])
        of_item = [event.kind for event in _events(home=factory_home) if event.work_item_id == item_id]
        assert "ask.opened" in of_item
        assert not {"ask.answered", "session.launching"} & set(of_item)

        session_id = await _start_the_card(client, factory_home, {"proposal_ask_id": ask.ask_id}, PICK)
        if source != "coordinator":
            # A replay after the Start starts no second agent and still answers the first receipt.
            late = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=request)
            assert late.status_code == 201
            assert {key: late.json()[key] for key in ("id", "proposal_ask_id", "last_seq")} == {
                key: posted.json()[key] for key in ("id", "proposal_ask_id", "last_seq")}
    item = _item(factory_home, item_id)
    assert (item.state, item.session_ids) == ("in_progress", [session_id])


def _propose_beside(home, body: dict, item_id: str, flow_agent: str = "pr_review", work_kind: str | None = None) -> ProposedAgent:
    return propose_agent(
        db_uri=home.db_uri, owner=OWNER, project_id=body["project_id"], proposed_by_session_id=COORDINATOR,
        proposed_by_name="coord-alpha",
        proposal=AgentProposal(flow_agent=flow_agent, work_item_id=item_id, work_kind=work_kind, start_line="Work on it."),
    )


def _next_agent_asks(home, item_id: str) -> list[str]:
    return [ask.ask_id for ask in read_factory_state(db_uri=home.db_uri).open_asks
            if ask.work_item_id == item_id and ask.kind == "next_agent"]


def _set_ask_state(home, ask_id: str, state: str) -> None:
    with write_transaction(db_uri=home.db_uri) as session:
        session.get(AskRow, ask_id).state = state


@pytest.mark.parametrize("source", ["box", "coordinator"])
@pytest.mark.parametrize(("flow_agent", "work_kind"), [("start_work", None), ("start_work", "small_fix"), ("pr_review", "pr_review"),
                                                       ("build", None)])
async def test_a_proposal_on_a_draft_whose_card_waits_opens_no_second_card(api, body, factory_home, source, flow_agent, work_kind):
    _launch_coordinator(factory_home.db_uri, body["project_id"])
    async with api as client:
        if source == "box":
            posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**body, "work_kind": None, "coordinator_prepares": True})
            assert posted.status_code == 201, posted.text
            item_id = posted.json()["id"]
        else:
            item_id = add_coordinator_work_item(
                db_uri=factory_home.db_uri, owner=OWNER, project_id=body["project_id"], session_id=COORDINATOR, title="Fix the export",
                description="The export drops its last row.", source=None,
            ).id
        (own,) = _next_agent_asks(factory_home, item_id)
        assert _propose_beside(factory_home, body, item_id, flow_agent, work_kind) == ProposedAgent(ask_id=own, waiting_agent="start_work")
        assert _next_agent_asks(factory_home, item_id) == [own]
        # Its allowed twin: once no card waits, the proposal opens its own.
        _set_ask_state(factory_home, own, "withdrawn")
        opened = _propose_beside(factory_home, body, item_id, flow_agent, work_kind)
        assert (opened.already_open, _next_agent_asks(factory_home, item_id)) == (False, [opened.ask_id])
        # A work item with no kind takes no Start from a proposal, so its own card is the only one that could work.
        refused = await _click_start(client, _ask(factory_home, opened.ask_id))
        assert (refused.status_code, refused.json()["detail"]) == (422, "unsupported_start_proposal")


@pytest.mark.parametrize("kind", [None, "pr_review"])
async def test_a_proposal_after_the_users_start_and_before_its_launch_opens_no_second_card(api, body, factory_home, kind):
    """The app can quit, or a launch check can hold the start, between the click and the launch."""
    _launch_coordinator(factory_home.db_uri, body["project_id"])
    agent = first_agent(kind)
    async with api as client:
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**body, "work_kind": kind, "coordinator_prepares": True})
        assert posted.status_code == 201, posted.text
        item_id, own = posted.json()["id"], posted.json()["proposal_ask_id"]
        assert (await _click_start(client, _ask(factory_home, own))).status_code == 200
        assert _propose_beside(factory_home, body, item_id, agent) == ProposedAgent(ask_id=own, waiting_agent=agent)
        assert _next_agent_asks(factory_home, item_id) == []
        # The go the user gave still starts the agent, and only then does a proposal open a card.
        launch = await check(client, session_id=str(uuid4()), ask_id=own)
        assert launch.status_code == 200, launch.text
        opened = _propose_beside(factory_home, body, item_id, "build")
        assert (opened.already_open, _next_agent_asks(factory_home, item_id)) == (False, [opened.ask_id])


async def test_a_card_that_can_start_nothing_holds_up_no_proposal(api, body, factory_home):
    """A store an earlier build wrote can keep the own card open after a coordinator's proposal started the item."""
    _launch_coordinator(factory_home.db_uri, body["project_id"])
    async with api as client:
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START,
                                   json={**body, "work_kind": "pr_review", "coordinator_prepares": True})
        item_id, own = posted.json()["id"], posted.json()["proposal_ask_id"]
        _set_ask_state(factory_home, own, "withdrawn")
        proposed = _propose_beside(factory_home, body, item_id).ask_id
        assert (await _click_start(client, _ask(factory_home, proposed))).status_code == 200
        assert (await check(client, session_id=str(uuid4()), ask_id=proposed)).status_code == 200
        _set_ask_state(factory_home, own, "open")
        opened = _propose_beside(factory_home, body, item_id, "build")
        assert (opened.already_open, opened.ask_id == own) == (False, False)


@pytest.mark.parametrize("source", ["box", "todo"])
async def test_auto_leaves_the_first_agents_card_to_the_user(api, body, factory_home, source):
    pick = {**PICK, "launch_mode": "mindshub"}
    async with api as client:
        request = {**body, "pick": pick, "mode": "auto", "coordinator_prepares": True}
        if source == "todo":
            request["work_item_id"] = (await _todo(client, body["project_id"]))["id"]
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=request)
        assert posted.status_code == 201, posted.text
        assert _item(factory_home, posted.json()["id"]).mode == "auto"
        # Auto answers only an ask whose snapshot row carries its answer, and the sidecar refuses one sent anyway.
        (ask,) = read_factory_state(db_uri=factory_home.db_uri).open_asks
        assert (ask.ask_id, ask.auto) == (posted.json()["proposal_ask_id"], None)
        by_auto = await client.post(f"/api/v1/factory/asks/{ask.ask_id}/answer", headers=START, json={
            "decision": "start", "opened_seq": ask.opened_seq, "memory_level": None, "pick": pick, "by_auto": True,
        })
        assert by_auto.status_code == 422, by_auto.text
        assert _next_agent_asks(factory_home, posted.json()["id"]) == [ask.ask_id]
        await _start_the_card(client, factory_home, posted.json(), pick)


@pytest.mark.parametrize("starts", ["own-card", "proposal"])
@pytest.mark.parametrize("fails", ["before-the-close", "while-closed", "never"])
@pytest.mark.parametrize("action", ["drop", "done"])
async def test_a_close_and_undo_around_a_failed_first_launch_keeps_one_start(
    api, body, factory_home, starts, fails, action,
):
    _launch_coordinator(factory_home.db_uri, body["project_id"])
    async with api as client:
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START,
                                   json={**body, "work_kind": "pr_review", "coordinator_prepares": True})
        item_id, card = posted.json()["id"], posted.json()["proposal_ask_id"]
        if starts == "proposal":
            _set_ask_state(factory_home, card, "withdrawn")
            card = _propose_beside(factory_home, body, item_id).ask_id
        assert (await _click_start(client, _ask(factory_home, card))).status_code == 200
        session_id = str(uuid4())
        assert (await check(client, session_id=session_id, ask_id=card)).status_code == 200

        def fail():
            fail_launch(db_uri=factory_home.db_uri, session_id=session_id, reason="spawn_failed")

        if fails == "before-the-close":
            fail()
        root = f"{FACTORY_WORK_ITEMS_PATH}/{item_id}/{action}"
        closed = (await client.post(root, headers=START)).json()
        if closed["undo_token"] is None:
            closed = (await client.post(root, headers=START, json={"confirm": True, "confirmation_token": closed["confirmation_token"]})).json()
        assert _item(factory_home, item_id).state == ("dropped" if action == "drop" else "done"), closed
        if fails == "while-closed":
            fail()
        undone = await client.post(FACTORY_WORK_ITEMS_PATH + "/bulk/undo", headers=START, json={"undo_token": closed["undo_token"]})
        assert undone.json()["results"][0]["state"] == "in_progress"
        if fails == "never":
            assert _next_agent_asks(factory_home, item_id) == []
            return
        assert _next_agent_asks(factory_home, item_id) == [card]
        reopened = _ask(factory_home, card)
        assert reopened.launch_failure_reason == "spawn_failed"
        assert (await _click_start(client, reopened)).status_code == 200
        assert (await check(client, session_id=str(uuid4()), ask_id=card)).status_code == 200


@pytest.mark.parametrize("starts", ["proposal", "own-card"])
async def test_the_coordinators_proposal_that_starts_a_draft_withdraws_the_drafts_own_card(
    api, body, factory_home, starts,
):
    _launch_coordinator(factory_home.db_uri, body["project_id"])
    async with api as client:
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START,
                                   json={**body, "work_kind": "pr_review", "coordinator_prepares": True})
        assert posted.status_code == 201, posted.text
        own = posted.json()["proposal_ask_id"]
        # A store an earlier build wrote can hold both cards, which wait until an agent starts.
        _set_ask_state(factory_home, own, "withdrawn")
        proposed = _propose_beside(factory_home, body, posted.json()["id"]).ask_id
        _set_ask_state(factory_home, own, "open")
        assert [_ask(factory_home, ask_id).state for ask_id in (own, proposed)] == ["open", "open"]
        if starts == "own-card":
            await _start_the_card(client, factory_home, {"proposal_ask_id": own}, PICK)
            assert [_ask(factory_home, ask_id).state for ask_id in (own, proposed)] == ["answered", "open"]
            return
        assert (await _click_start(client, _ask(factory_home, proposed))).status_code == 200
        assert _ask(factory_home, own).state == "open"
        session_id = str(uuid4())
        launch = await check(client, session_id=session_id, ask_id=proposed)
        assert launch.status_code == 200, launch.text
        assert _ask(factory_home, own).state == "withdrawn"
        closed = await _click_start(client, _ask(factory_home, own))
        assert (closed.status_code, closed.json()) == (409, {"reason": "ask_closed"})
        # A failed launch reopens the card that started the work item, and that card alone.
        fail_launch(db_uri=factory_home.db_uri, session_id=session_id, reason="worktree_failed")
        assert [_ask(factory_home, ask_id).state for ask_id in (own, proposed)] == ["withdrawn", "open"]


# Repositories with no clone on this computer


def _patch_resource(home, project_id: str, resource_id: str, **fields) -> None:
    with Session(db_session.get_engine(home.db_uri)) as session:
        scoped = ScopedSession(session, LOCAL_SCOPE)
        ProjectRepositoryService(scoped).update_resource(
            ProjectService(scoped).get_project(UUID(project_id)), resource_id=resource_id,
            patch=ProjectResourcePatch(**fields), from_this_machine=True,
        )


def _clone(home, project_id: str, resource_id: str, path) -> None:
    path.mkdir()
    _patch_resource(home, project_id, resource_id, local_path=str(path))


def _remove(home, project_id: str, resource_id: str) -> None:
    with Session(db_session.get_engine(home.db_uri)) as session:
        scoped = ScopedSession(session, LOCAL_SCOPE)
        ProjectRepositoryService(scoped).remove_resource(
            ProjectService(scoped).get_project(UUID(project_id)), resource_id=resource_id,
        )


@pytest.fixture
def two_repositories(add_work_item_project_resources, tmp_path):
    """A project with ``cloned``, which has a checkout here, and ``remote``, which has none."""
    cloned = tmp_path / "cloned"
    cloned.mkdir()
    add_work_item_project_resources(
        RepositoryResource(id="cloned", name="Cloned", source_url="https://github.com/acme/cloned",
                           local_path=str(cloned), default_branch="main"),
        RepositoryResource(id="remote", name="Remote only", source_url="https://github.com/acme/widgets",
                           default_branch="main"),
    )


@pytest.mark.parametrize("source", ["box", "todo", "coordinator"])
async def test_create_needs_no_clone_and_start_waits_for_one(
    api, body, factory_home, two_repositories, tmp_path, source,
):
    _launch_coordinator(factory_home.db_uri, body["project_id"])
    async with api as client:
        if source == "coordinator":
            item_id = add_coordinator_work_item(
                db_uri=factory_home.db_uri, owner=OWNER, project_id=body["project_id"], session_id=COORDINATOR,
                title="Fix the login test", description="It fails one run in ten.", source=None,
            ).id
        else:
            todo = {"work_item_id": (await _todo(client, body["project_id"]))["id"]} if source == "todo" else {}
            posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START,
                                       json={**body, **todo, "coordinator_prepares": True})
            assert posted.status_code == 201, posted.text
            item_id = posted.json()["id"]
            assert posted.json()["started"] is not None
        assert _held(factory_home, item_id) == [("cloned", "main"), ("remote", "main")]
        shown, = read_factory_state(db_uri=factory_home.db_uri, owner_user_id=OWNER).work_items
        assert [repo.resource_id for repo in shown.repositories] == ["cloned", "remote"]
        ask = _ask(factory_home, (await _first_start(client, item_id))["ask_id"])
        written = len(_events(home=factory_home))
        refused = await _click_start(client, ask)
        assert (refused.status_code, refused.json()) == (422, {
            "detail": CLONE, "reason": "repository_not_cloned", "repositories": ["Remote only"],
        })
        kept = _ask(factory_home, ask.ask_id)
        assert (kept.state, kept.opened_seq, kept.go_recorded_at) == ("open", ask.opened_seq, None)
        assert len(_events(home=factory_home)) == written
        # The same card's Start works once the repository has a clone.
        _clone(factory_home, body["project_id"], "remote", tmp_path / "widgets")
        await _start_the_card(client, factory_home, {"proposal_ask_id": ask.ask_id}, PICK)


async def test_a_repository_the_work_item_does_not_hold_needs_no_clone(api, body, factory_home, two_repositories):
    async with api as client:
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**body, "coordinator_prepares": True})
        assert posted.status_code == 201, posted.text
        patched = await client.patch(f"{FACTORY_WORK_ITEMS_PATH}/{posted.json()['id']}", headers=START,
                                     json={"repositories": [{"resource_id": "cloned"}]})
        assert patched.status_code == 200, patched.text
        await _start_the_card(client, factory_home, posted.json(), PICK)


async def _failed_first_launch(client, home, request: dict) -> tuple[str, str]:
    """Create a work item, click its Start and fail that launch: the work item is In progress and its card waits."""
    posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**request, "coordinator_prepares": True})
    assert posted.status_code == 201, posted.text
    item_id, card = posted.json()["id"], posted.json()["proposal_ask_id"]
    assert (await _click_start(client, _ask(home, card))).status_code == 200
    session_id = str(uuid4())
    assert (await check(client, session_id=session_id, ask_id=card)).status_code == 200
    fail_launch(db_uri=home.db_uri, session_id=session_id, reason="worktree_failed")
    assert (_item(home, item_id).state, _ask(home, card).state) == ("in_progress", "open")
    return item_id, card


def _card_repositories(home, card: str) -> list[str]:
    return [repo["resource_id"] for repo in _ask(home, card).proposal["repositories"]]


@pytest.mark.parametrize("launch", ["never-started", "failed"])
async def test_a_start_leaves_out_a_repository_the_project_no_longer_holds(
    api, body, factory_home, cloned_repositories, launch,
):
    async with api as client:
        if launch == "failed":
            item_id, card = await _failed_first_launch(client, factory_home, body)
        else:
            posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**body, "coordinator_prepares": True})
            item_id, card = posted.json()["id"], posted.json()["proposal_ask_id"]
        assert _held(factory_home, item_id) == [("alpha", "main"), ("beta", "main")]
        _remove(factory_home, body["project_id"], "alpha")
        shown = _ask(factory_home, card)
        assert (await _click_start(client, shown)).status_code == 200
        # The work item and its card name what the agent gets, and the click's go stands on the opening it answered.
        assert (_held(factory_home, item_id), _card_repositories(factory_home, card)) == ([("beta", "main")], ["beta"])
        clicked = _ask(factory_home, card)
        assert (clicked.state, clicked.opened_seq) == ("answered", shown.opened_seq)
        assert (await check(client, session_id=str(uuid4()), ask_id=card)).status_code == 200


async def test_a_start_with_no_repository_left_asks_for_one(api, body, factory_home, cloned_repositories):
    async with api as client:
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**body, "coordinator_prepares": True})
        item_id, card = posted.json()["id"], posted.json()["proposal_ask_id"]
        patched = await client.patch(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}", headers=START,
                                     json={"repositories": [{"resource_id": "alpha"}]})
        assert patched.status_code == 200, patched.text
        _remove(factory_home, body["project_id"], "alpha")
        refused = await _click_start(client, _ask(factory_home, card))
        assert (refused.status_code, refused.json()) == (422, {
            "detail": "The project no longer has this work item's repositories. Select one to start an agent on it.",
        })
        assert (_ask(factory_home, card).state, _held(factory_home, item_id)) == ("open", [("alpha", "main")])
        # The same card starts once the user picks one the project holds.
        await client.patch(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}", headers=START,
                           json={"repositories": [{"resource_id": "beta"}]})
        await _start_the_card(client, factory_home, posted.json(), PICK)


@pytest.mark.parametrize("kind", [None, "small_fix"], ids=["kind-picked-after", "kind-from-create"])
async def test_a_repository_change_after_a_failed_first_launch_reaches_the_card(
    api, body, factory_home, cloned_repositories, kind,
):
    async with api as client:
        item_id, card = await _failed_first_launch(client, factory_home, {**body, "work_kind": kind})
        if kind is None:
            picked = await client.patch(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}", headers=START, json={"work_kind": "small_fix"})
            assert picked.status_code == 200, picked.text
        changed = await client.patch(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}", headers=START,
                                     json={"repositories": [{"resource_id": "beta"}]})
        assert changed.status_code == 200, changed.text
        assert _card_repositories(factory_home, card) == ["beta"]
        assert (await _click_start(client, _ask(factory_home, card))).status_code == 200
        assert (await check(client, session_id=str(uuid4()), ask_id=card)).status_code == 200


async def test_a_repository_change_after_the_first_agent_started_opens_no_card(
    api, body, factory_home, cloned_repositories,
):
    async with api as client:
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**body, "coordinator_prepares": True})
        item_id, card = posted.json()["id"], posted.json()["proposal_ask_id"]
        await _start_the_card(client, factory_home, posted.json(), PICK)
        changed = await client.patch(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}", headers=START,
                                     json={"repositories": [{"resource_id": "beta"}]})
        assert changed.status_code == 200, changed.text
    assert (_held(factory_home, item_id), _ask(factory_home, card).state) == ([("beta", "main")], "answered")


def test_a_project_that_is_gone_has_no_repository_to_clone(factory_home, factory_work_item_project):
    with read_transaction(db_uri=factory_home.db_uri) as session:
        assert uncloned_repositories(session=session, project_id=str(uuid4()), repositories=[
            WorkItemRepository(resource_id="alpha", repo="acme/alpha", base_branch="main"),
        ]) == []


async def test_a_start_without_the_field_still_needs_every_clone_its_work_item_takes(
    api, body, factory_home, two_repositories,
):
    async with api as client:
        refused = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=body)
        assert (refused.status_code, refused.json()["detail"]) == (422, CLONE)
    assert (_work_item_rows(factory_home), _events(home=factory_home)) == ([], [])


async def test_a_draft_on_a_repository_with_no_clone_can_be_dropped(api, body, factory_home, two_repositories):
    async with api as client:
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**body, "coordinator_prepares": True})
        dropped = await client.post(f"{FACTORY_WORK_ITEMS_PATH}/{posted.json()['id']}/drop", headers=START)
        assert (dropped.status_code, dropped.json()["dropped"]) == (200, True), dropped.text


# A to-do's own repositories and mode


@pytest.fixture
def cloned_repositories(add_work_item_project_resources, tmp_path):
    for name in ("alpha", "beta"):
        (tmp_path / name).mkdir()
        add_work_item_project_resources(RepositoryResource(
            id=name, name=f"acme/{name}", source_url=f"https://github.com/acme/{name}", local_path=str(tmp_path / name),
            default_branch="main",
        ))


@pytest.mark.parametrize("prepares", [True, False], ids=["create", "older-window"])
async def test_a_todos_start_keeps_its_repositories(api, body, factory_home, cloned_repositories, prepares):
    request = {**body, "coordinator_prepares": prepares}
    async with api as client:
        todo = await _todo(client, body["project_id"])
        patched = await client.patch(f"{FACTORY_WORK_ITEMS_PATH}/{todo['id']}", headers=START,
                                     json={"repositories": [{"resource_id": "beta", "base_branch": "release"}]})
        assert patched.status_code == 200, patched.text
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**request, "work_item_id": todo["id"]})
        assert posted.status_code == 201, posted.text
        # The card lists them too, and new work still takes every repository of the project.
        card = _ask(factory_home, posted.json()["proposal_ask_id"])
        assert [repo["resource_id"] for repo in card.proposal["repositories"]] == ["beta"]
        fresh = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**request, "request_id": str(uuid4())})
        assert fresh.status_code == 201, fresh.text
    assert _held(factory_home, todo["id"]) == [("beta", "release")]
    assert _held(factory_home, fresh.json()["id"]) == [("alpha", "main"), ("beta", "main")]


async def test_a_todos_start_leaves_out_a_repository_the_project_no_longer_holds(
    api, body, factory_home, cloned_repositories,
):
    async with api as client:
        todo = await _todo(client, body["project_id"])
        _remove(factory_home, body["project_id"], "alpha")
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START,
                                   json={**body, "work_item_id": todo["id"], "coordinator_prepares": True})
        assert posted.status_code == 201, posted.text
    assert _held(factory_home, todo["id"]) == [("beta", "main")]


@pytest.mark.parametrize("had_one", [False, True], ids=["captured-with-none", "every-one-left"])
@pytest.mark.parametrize("prepares", [True, False], ids=["create", "older-window"])
async def test_a_todo_with_no_repository_left_takes_the_projects(
    api, body, factory_home, add_work_item_project_resources, tmp_path, prepares, had_one,
):
    def add(name: str) -> None:
        (tmp_path / name).mkdir()
        add_work_item_project_resources(RepositoryResource(
            id=name, name=name, source_url=f"https://github.com/acme/{name}", local_path=str(tmp_path / name),
            default_branch="main",
        ))

    if had_one:
        add("old")
    async with api as client:
        todo = await _todo(client, body["project_id"])
        assert _held(factory_home, todo["id"]) == ([("old", "main")] if had_one else [])
        if had_one:
            _remove(factory_home, body["project_id"], "old")
        add("new")
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={
            **body, "work_item_id": todo["id"], "coordinator_prepares": prepares,
        })
        assert posted.status_code == 201, posted.text
    assert _held(factory_home, todo["id"]) == [("new", "main")]


async def test_a_todos_start_leaves_out_a_repository_that_lost_its_remote(
    api, body, factory_home, cloned_repositories, tmp_path,
):
    """New work leaves a checkout with no remote off its list too, and its agent works in it as a plain folder."""
    async with api as client:
        todo = await _todo(client, body["project_id"])
        assert _held(factory_home, todo["id"]) == [("alpha", "main"), ("beta", "main")]
        _patch_resource(factory_home, body["project_id"], "alpha", source_url=str(tmp_path / "alpha"))
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START,
                                   json={**body, "work_item_id": todo["id"], "coordinator_prepares": True})
        assert posted.status_code == 201, posted.text
    assert _held(factory_home, todo["id"]) == [("beta", "main")]


async def test_fix_my_pr_on_a_todo_takes_the_prs_repository(
    api, body, factory_home, cloned_repositories, monkeypatch,
):
    monkeypatch.setattr(start_box, "check_own_pr", lambda **kwargs: PR_TARGET)
    async with api as client:
        todo = await _todo(client, body["project_id"])
        await client.patch(f"{FACTORY_WORK_ITEMS_PATH}/{todo['id']}", headers=START,
                           json={"repositories": [{"resource_id": "beta"}]})
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={
            **body, "work_kind": PR_FIX, "work_item_id": todo["id"], "coordinator_prepares": True,
        })
        assert posted.status_code == 201, posted.text
    assert _held(factory_home, todo["id"]) == [(PR_TARGET.resource_id, PR_TARGET.base)]


def _project_mode(home, project_id: str, mode: str) -> None:
    with write_transaction(db_uri=home.db_uri) as session:
        remember_mode(session=session, project_id=UUID(project_id), mode=mode)


async def test_a_todo_starts_in_the_mode_its_page_shows(api, body, factory_home):
    """Capture gives the to-do the project's starting mode, and a Start on its card keeps the to-do's own mode over a
    later change of the project's."""
    _project_mode(factory_home, body["project_id"], "auto")
    request = {**body, "coordinator_prepares": True}
    async with api as client:
        todo = await _todo(client, body["project_id"])
        assert todo["mode"] == "auto"
        _project_mode(factory_home, body["project_id"], "manual")
        stale = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START,
                                  json={**request, "work_item_id": todo["id"], "shown_mode": "manual"})
        assert (stale.status_code, stale.json()) == (409, {"reason": "mode_changed", "mode": "auto"})
        assert _item(factory_home, todo["id"]).item_type == "todo"
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START,
                                   json={**request, "work_item_id": todo["id"], "shown_mode": "auto"})
        assert posted.status_code == 201, posted.text
        assert _item(factory_home, todo["id"]).mode == "auto"
        # New work, and a to-do an older window starts, whose pill shows the project's mode, still take the project's.
        fresh = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START,
                                  json={**request, "request_id": str(uuid4()), "shown_mode": "manual"})
        assert fresh.status_code == 201, fresh.text
        _project_mode(factory_home, body["project_id"], "auto")
        older = await _todo(client, body["project_id"])
        _project_mode(factory_home, body["project_id"], "manual")
        at_once = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={
            **body, "request_id": str(uuid4()), "work_item_id": older["id"], "shown_mode": "manual",
        })
        assert at_once.status_code == 201, at_once.text
    assert _item(factory_home, fresh.json()["id"]).mode == "manual"
    assert _item(factory_home, older["id"]).mode == "manual"


async def test_a_create_on_a_todo_that_is_gone_answers_404(api, body, factory_home):
    async with api as client:
        refused = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START,
                                    json={**body, "work_item_id": str(uuid4()), "coordinator_prepares": True})
    assert (refused.status_code, refused.json()) == (404, {"detail": "work_item_not_found"})
    assert _events(home=factory_home) == []
