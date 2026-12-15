"""Auto answers an open ask only from its allow-list, only when the window sends the answer it offers."""

from datetime import UTC, datetime
from typing import Any, get_args
from uuid import uuid4

import pytest
from pydantic import ValidationError
from sqlmodel import Session, select

from cowork.capability_tokens import SessionScope
from cowork.coding.contracts import PermissionMode
from cowork.coding.project_models import RepositoryResource
from cowork.common.settings import runtime_credential
from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE
from cowork.dev_setup import run_dev_setup
from cowork.factory import launch_routes, snapshot
from cowork.factory.ask_answers import PlanAnswer, QuestionAnswer
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Ask, AutoAnswer, WorkItemChange
from cowork.factory.auto_mode import (
    GO_MODE_CHANGED, GO_WORK_ITEM_CLOSED, NOT_STARTED_BECAUSE, NOT_STARTED_REASONS, NotStartedReason, auto_answer,
)
from cowork.factory.anton_launch import AntonReopenReason, reopen_refused_anton_go
from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH, GO_CHECK_PATH, SESSION_END_PATH, LaunchFailedReason
from cowork.factory.events import END_AGENT_REASON
from cowork.factory.findings_section import read_needs_your_word
from cowork.factory.handoff_answers import FactoryPlanAnswer, HandoffAnswer, HandoffStart
from cowork.factory.handoffs import StepDoneInput, step_done
from cowork.factory.kind_pick_contract import FACTORY_KIND_OF_WORK_PATH
from cowork.factory.launches import fail_launch
from cowork.factory.library import append_auto_decision, publish_pending_page
from cowork.factory.library_contracts import AUTO_LOG_INTRO
from cowork.factory.models import AskRow, FactoryWorkItemRow, LibraryPageRow, PageBlobRow, PageVersionRow
from cowork.factory.permission_contracts import EnginePermission
from cowork.factory.records import read_session_record
from cowork.factory.session_launches import active_launch_in_transaction
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_contracts import FLOW_AGENT_LABELS
from cowork.factory.work_items import get_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.services.settings import SettingService
from tests.factory import test_anton_launch, test_start_box
from tests.factory.both_ways_engine import set_project_mode
from tests.factory.test_engine_launch import _prepare
from tests.factory.test_handoff_answers import (
    _answer, _branch_start, _gate, _launch_writer, _next_gates, _only_card, _start_item,
)
from tests.factory.test_launch_go import BEARER, DESKTOP, OWNER, check
from tests.factory.test_start_box import PICK, START
from tests.factory.test_worktrees import git, make_repository

api = test_start_box.api
body = test_start_box.body
starts = test_anton_launch.starts

#: A start on Claude · MindsHub, which Auto may answer for; ``PICK`` alone is the user's own sign-in.
MINDSHUB = {**PICK, "launch_mode": "mindshub"}

_ROW = {"model": None, "effort": None, "ultracode": False, "mode": "manual"}
#: The person's own picks for a kind of work, which each next agent's ask of that kind opens on.
OWN_MINDSHUB = {**_ROW, "harness": "claude_code", "launch_mode": "mindshub"}
OWN_SIGN_IN = {**_ROW, "harness": "claude_code", "launch_mode": "own_login"}
OWN_CODEX_TAB = {**_ROW, "harness": "codex_tab"}
OWN_CODEX_ENGINE = {**_ROW, "harness": "codex_engine"}
OWN_ANTON = {**_ROW, "harness": "anton"}


async def _set_mode(client, item_id: str, mode: str) -> None:
    changed = await client.patch(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}", headers=START, json={"mode": mode})
    assert changed.status_code == 200, changed.text
    assert changed.json()["mode"] == mode


def _card(home, ask_id: str):
    return next(ask for ask in read_factory_state(db_uri=home.db_uri).open_asks if ask.ask_id == ask_id)


def _opened_on(card) -> dict[str, Any]:
    """The picks ``card``'s proposal opened on, as a Start's pick."""
    return {name: getattr(card.proposal, name) for name in ("harness", "launch_mode", "model", "effort", "ultracode")}


def _offer(home, ask_id: str) -> AutoAnswer | None:
    with read_transaction(db_uri=home.db_uri) as db:
        return auto_answer(session=db, row=db.get(AskRow, ask_id))


def _edit(home, ask_id: str, change) -> None:
    """Apply ``change`` to the stored ask and its work item, as a different history would have left them."""
    with write_transaction(db_uri=home.db_uri) as db:
        row = db.get(AskRow, ask_id)
        change(row, db.get(FactoryWorkItemRow, row.work_item_id))
        db.add(row)


def _proposal(**fields):
    def change(row: AskRow, item: FactoryWorkItemRow) -> None:
        row.proposal = {**row.proposal, **fields}
    return change


def _row(**fields):
    def change(row: AskRow, item: FactoryWorkItemRow) -> None:
        for name, value in fields.items():
            setattr(row, name, value)
    return change


def _handoff(**fields):
    def change(row: AskRow, item: FactoryWorkItemRow) -> None:
        row.handoff = {**row.handoff, **fields}
    return change


def _item(**fields):
    def change(row: AskRow, item: FactoryWorkItemRow) -> None:
        for name, value in fields.items():
            setattr(item, name, value)
    return change


def _own(**fields):
    """Change the picks the ask would open on with no suggestion, which are the person's own."""
    def change(row: AskRow, item: FactoryWorkItemRow) -> None:
        row.start_opening = {**row.start_opening, "prefill": {**row.start_opening["prefill"], **fields}}
    return change


def _sign_off_ask(home, item_id: str, session_id: str, **fields):
    """The open Your sign-off ask of the work item's current agent, whose report carries ``fields``."""
    item = get_work_item(db_uri=home.db_uri, owner_user_id=OWNER, work_item_id=item_id)
    with read_transaction(db_uri=home.db_uri) as db:
        launch = active_launch_in_transaction(session=db, session_id=session_id)
    scope = SessionScope(db_uri=home.db_uri, user_id=OWNER, project_id=item.project_id, work_item_id=item.id,
                         harness=launch.harness, flow_agent=item.flow_step, launch_mode=launch.data.get("launch_mode"),
                         launch_seq=launch.seq)
    receipt = step_done(session_id=session_id, scope=scope,
                        args=StepDoneInput(agent_step="sign_off", summary="Draft for the next agent", **fields))
    return _card(home, receipt["gate_ask_id"])


async def _own_picks(client, pick: dict[str, Any], *, kind: str = "general") -> None:
    """Save ``pick`` as the person's own picks for ``kind``, the General kind unless named."""
    saved = await client.put(f"{FACTORY_KIND_OF_WORK_PATH}/{kind}", headers=START, json=pick)
    assert saved.status_code == 200, saved.text


async def _auto_next_ask(
    client, body, home, *, pick=MINDSHUB, mode_first=True, own=OWN_MINDSHUB, recommended_harness=None,
    kind: str = "general",
) -> tuple[str, str]:
    """A work item of ``kind`` in Auto whose Start work, on ``pick``, suggested high effort and handed off: the
    open next-agent ask, for Answer on the General kind. ``own`` is the person's own picks for the kind, which
    that ask opens on under the suggestion. With ``mode_first`` off, the user switches to Auto only once that ask
    is open."""
    await _own_picks(client, own, kind=kind)
    item_id, first = await _start_item(client, {**body, "pick": pick}, kind)
    if mode_first:
        await _set_mode(client, item_id, "auto")
    sign_off = _sign_off_ask(home, item_id, first, recommended_harness=recommended_harness, recommended_effort="high")
    assert sign_off.auto is None
    assert (await _answer(client, sign_off, "sign_off")).status_code == 200
    successor, = _next_gates(home.db_uri, item_id)
    if not mode_first:
        await _set_mode(client, item_id, "auto")
    return item_id, successor.ask_id


def _log_page(home, item_id: str) -> str | None:
    """The Markdown of the work item's Auto decision log, or None when it has no log."""
    with read_transaction(db_uri=home.db_uri) as db:
        page = db.exec(select(LibraryPageRow).where(
            LibraryPageRow.work_item_id == item_id, LibraryPageRow.kind == "findings",
        )).first()
        if page is None:
            return None
        head = db.exec(select(PageVersionRow).where(
            PageVersionRow.page_id == page.page_id, PageVersionRow.version == page.head_version,
        )).one()
        assert (page.writer_session_id, page.writer_flow_agent, head.actor) == (None, None, {"kind": "auto", "id": None})
        return db.get(PageBlobRow, head.sha256).body.decode()


def _log(home, item_id: str) -> list[str]:
    """The lines of the work item's Auto decision log, newest first, or none when it has no log. The page asks
    the person nothing."""
    text = _log_page(home, item_id)
    if text is None:
        return []
    assert read_needs_your_word(text) == []
    return [line.split(" · ", 1)[1] for line in text.splitlines() if line.startswith("**")]


def _log_pending(home, item_id: str) -> bool | None:
    """Whether the work item's Auto decision log still waits for its newest line's publish, or None with no log."""
    with read_transaction(db_uri=home.db_uri) as db:
        page = db.exec(select(LibraryPageRow).where(
            LibraryPageRow.work_item_id == item_id, LibraryPageRow.kind == "findings",
        )).first()
        return None if page is None else page.pending_version is not None


@pytest.fixture
def mindshub_signed_in():
    """The desktop holds the person's MindsHub sign-in, so each role of their Anton turns calls MindsHub: the
    desktop's Anthropic default has no key, and a role with no key resolves to MindsHub."""
    runtime_credential.set_minds_credential("mdb_test-sign-in")
    yield
    runtime_credential.clear_minds_credential()


def anton_on_own_key(home) -> None:
    """Save the person's own Anthropic key, so the roles of their Anton turns, on the desktop's Anthropic default,
    call Anthropic on that key and not MindsHub."""
    with Session(db_session.get_engine(home.db_uri)) as db:
        SettingService(db, LOCAL_SCOPE).upsert_setting("anthropic_api_key", "sk-ant-test-own-key")


#: The line Auto's start of ``_auto_next_ask``'s ask writes, which names Start work's suggestion.
STARTED_ANSWER = "Started Answer on Claude · MindsHub, high effort, as Start work suggested."


async def test_auto_starts_the_next_agent_on_the_picks_the_ask_opened_on(api, body, factory_home):
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home)
        card = _card(factory_home, ask_id)
        assert card.auto == AutoAnswer(decision="start")
        opened = _opened_on(card)
        assert (opened["harness"], opened["launch_mode"]) == ("claude_code", "mindshub")

        # Any other pick, an edited line and a click's body marked by_auto are not Auto's answer.
        other = {**opened, "effort": "low" if opened["effort"] != "low" else "medium"}
        for refused in ({"pick": other}, {"pick": opened, "start_line": "Do something else."},
                        {"pick": {**opened, "ask_first": True}}):
            declined = await _answer(client, card, "start", by_auto=True, **refused)
            assert (declined.status_code, declined.json()) == (409, {"reason": "auto_declined"}), refused
        assert _log(factory_home, item_id) == []

        started = await _answer(client, card, "start", by_auto=True, pick=opened)
        assert started.status_code == 200, started.text
        with read_transaction(db_uri=factory_home.db_uri) as db:
            row = db.get(AskRow, ask_id)
            assert (row.state, row.decision, row.go_by, row.answered_in) == ("answered", "start", "auto", "auto")
        assert _log(factory_home, item_id) == ["Started Answer on Claude · MindsHub, high effort, as Start work suggested."]
        launched = await check(client, session_id=str(uuid4()), ask_id=ask_id, expected_opened_seq=card.opened_seq)
        assert launched.status_code == 200, launched.text


#: Each row is one way the ask of ``_auto_next_ask`` could stand instead, and whether Auto still starts it.
#: Before Auto's allow-list existed every one of these waited on the user's click.
NEXT_ASK_CASES: list[tuple[str, Any, bool]] = [
    ("as the hand-off opened it", None, True),
    ("the work item is in Manual", _item(mode="manual"), False),
    ("the work item is done", _item(state="done"), False),
    ("the next agent runs on the user's own Claude sign-in", _proposal(launch_mode="own_login"), False),
    ("the next agent runs in a Codex tab", _proposal(harness="codex_tab", launch_mode=None, model=None, effort="high"), False),
    ("the next agent runs on Codex · MindsHub", _proposal(harness="codex_engine", launch_mode=None, model=None, effort=None), True),
    ("the next agent runs on Anton", _proposal(harness="anton", launch_mode=None, model=None, effort=None), True),
    ("the person's own picks for the agent run on their Claude sign-in", _own(launch_mode="own_login"), False),
    ("the person's own picks for the agent run in a Codex tab", _own(harness="codex_tab", launch_mode=None), False),
    ("the start failed and its ask opened again", _row(launch_failure_reason="spawn_failed"), False),
    ("a coordinator proposed the agent", _proposal(proposed_by_session_id="coordinator-1"), False),
    ("the agent ended without a hand-off", _handoff(kind="ended"), False),
    ("a send back opened a run again", _handoff(redo_of="start_work-1"), False),
    ("the user opened the ask from the work item's page", _row(source="window"), False),
    ("the ask answers in its tab only", _row(answerable_in=["tab"]), False),
    ("the ask is secret", _row(secret=True), False),
    ("an answer is already on its way", _row(sent_at=datetime.now(UTC)), False),
]


@pytest.mark.parametrize(("case", "change", "starts"), NEXT_ASK_CASES, ids=[case for case, _, _ in NEXT_ASK_CASES])
async def test_auto_starts_only_the_next_agent_asks_its_rules_cover(
    mindshub_signed_in, api, body, factory_home, case, change, starts,
):
    async with api as client:
        _, ask_id = await _auto_next_ask(client, body, factory_home)
        if change is not None:
            _edit(factory_home, ask_id, change)
        assert (_offer(factory_home, ask_id) == AutoAnswer(decision="start")) is starts


#: Each row is the person's own picks for the next agent, and the Claude path the card opens on when Start work,
#: on Claude · MindsHub, suggests Claude Code. On neither does the agent's suggestion get an Auto start.
MOVES_ONTO_MINDSHUB = [
    ("their own Claude sign-in keeps its path", OWN_SIGN_IN, "own_login"),
    ("a Codex tab has no Claude path to keep", OWN_CODEX_TAB, "mindshub"),
]


@pytest.mark.parametrize(("case", "own", "opens_on"), MOVES_ONTO_MINDSHUB, ids=[case for case, _, _ in MOVES_ONTO_MINDSHUB])
async def test_no_suggestion_moves_an_auto_start_onto_mindshub(api, body, factory_home, case, own, opens_on):
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home, own=own, recommended_harness="claude_code")
        card = _card(factory_home, ask_id)
        opened = _opened_on(card)
        assert (opened["harness"], opened["launch_mode"], card.proposal.suggested_by) == ("claude_code", opens_on, "start_work")
        assert card.auto is None
        declined = await _answer(client, card, "start", by_auto=True, pick=opened)
        assert (declined.status_code, declined.json()) == (409, {"reason": "auto_declined"})
        # The person's own click starts it where they choose.
        assert (await _answer(client, card, "start", pick={**opened, "launch_mode": "mindshub"})).status_code == 200
        assert _log(factory_home, item_id) == []


@pytest.mark.parametrize("by_auto", [True, False], ids=["Auto's start", "a click's start"])
async def test_a_start_that_failed_waits_on_the_person(api, body, factory_home, by_auto):
    """The go's launch fails, and its ask opens again for the person's own Start. Auto's log said it started the
    agent, so the write that records the failure adds that the start did not happen. A click's start wrote no
    line, and its failure writes none."""
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home)
        card = _card(factory_home, ask_id)
        marked = {"by_auto": True} if by_auto else {}
        assert (await _answer(client, card, "start", pick=_opened_on(card), **marked)).status_code == 200
        session_id = str(uuid4())
        assert (await check(client, session_id=session_id, ask_id=ask_id, expected_opened_seq=card.opened_seq)).status_code == 200
        fail_launch(db_uri=factory_home.db_uri, session_id=session_id, reason="spawn_failed", ask_id=ask_id,
                    expected_opened_seq=card.opened_seq)
        logged = ["Answer did not start, because its launch failed.", STARTED_ANSWER] if by_auto else []
        # A click's start leaves the work item with no log at all.
        assert (_log(factory_home, item_id), _log_pending(factory_home, item_id)) == (
            logged, False if by_auto else None,
        )
        again = _card(factory_home, ask_id)
        assert (again.launch_failure_reason, again.auto) == ("spawn_failed", None)
        declined = await _answer(client, again, "start", by_auto=True, pick=_opened_on(again))
        assert (declined.status_code, declined.json()) == (409, {"reason": "auto_declined"})
        assert (await _answer(client, again, "start", pick=_opened_on(again))).status_code == 200
        # The person's own start writes no line.
        assert _log(factory_home, item_id) == logged


async def test_autos_start_whose_launch_failed_after_its_work_item_closed_says_it_did_not_start(api, body, factory_home):
    """Auto's go launches, the work item closes, and the launch then fails. The ask stays closed, since the
    work item takes no start, and the log still says the agent did not start."""
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home)
        card = _card(factory_home, ask_id)
        assert (await _answer(client, card, "start", by_auto=True, pick=_opened_on(card))).status_code == 200
        session_id = str(uuid4())
        assert (await check(client, session_id=session_id, ask_id=ask_id, expected_opened_seq=card.opened_seq)).status_code == 200
        _edit(factory_home, ask_id, _item(state="done"))
        fail_launch(db_uri=factory_home.db_uri, session_id=session_id, reason="spawn_failed", ask_id=ask_id,
                    expected_opened_seq=card.opened_seq)
        with read_transaction(db_uri=factory_home.db_uri) as db:
            assert (db.get(AskRow, ask_id).state, db.get(AskRow, ask_id).launch_session_id) == ("answered", session_id)
        assert (_log(factory_home, item_id), _log_pending(factory_home, item_id)) == (
            ["Answer did not start, because its launch failed.", STARTED_ANSWER], False,
        )


async def _drop(client, item_id: str) -> None:
    """The person drops the work item from its page, and confirms when the page asks."""
    url = f"{FACTORY_WORK_ITEMS_PATH}/{item_id}/drop"
    dropped = (await client.post(url, headers=START, json={})).json()
    if dropped["needs_confirm"]:
        dropped = (await client.post(url, headers=START, json={
            "confirm": True, "confirmation_token": dropped["confirmation_token"],
        })).json()
    assert dropped["dropped"], dropped


@pytest.mark.parametrize("by_auto", [True, False], ids=["Auto's go", "the person's click"])
async def test_a_go_whose_work_item_closed_before_it_launched(api, body, factory_home, by_auto):
    """The go is recorded, the person drops the work item, and the go check then refuses the go with
    ``go_work_item_closed``. Auto's go closes with its ask in a write after the refusal, and that write adds to the
    log that the agent did not start. A go the person clicked stays as it was and writes no line."""
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home)
        card = _card(factory_home, ask_id)
        marked = {"by_auto": True} if by_auto else {}
        assert (await _answer(client, card, "start", pick=_opened_on(card), **marked)).status_code == 200
        await _drop(client, item_id)
        checked = await check(client, session_id=str(uuid4()), ask_id=ask_id, expected_opened_seq=card.opened_seq)
        assert (checked.status_code, checked.json()) == (409, {"detail": "go_work_item_closed"})
        with read_transaction(db_uri=factory_home.db_uri) as db:
            row = db.get(AskRow, ask_id)
            stored = (row.state, row.go_by)
        if not by_auto:
            assert stored == ("answered", "click")
            assert (_log(factory_home, item_id), _log_pending(factory_home, item_id)) == ([], None)
            return
        assert stored == ("withdrawn", "auto")
        logged = ["Answer did not start, because the work item closed.", STARTED_ANSWER]
        assert (_log(factory_home, item_id), _log_pending(factory_home, item_id)) == (logged, False)
        # The ask is closed, so another check finds no go, and the log takes no second line.
        again = await check(client, session_id=str(uuid4()), ask_id=ask_id, expected_opened_seq=card.opened_seq)
        assert (again.status_code, again.json()) == (404, {"detail": "go_not_found"})
        assert _log(factory_home, item_id) == logged


async def _auto_next_ask_on_a_picked_kind(client, body, home) -> tuple[str, str]:
    """A work item started with no kind of work and put in Auto, whose Start work, on Claude · MindsHub, picks
    General with its sign-off and suggests high effort: the open next-agent ask for Answer that the person's
    sign-off opened. Start work picked the kind, so it isn't fixed before Answer starts and the person may
    still change it."""
    await _own_picks(client, OWN_MINDSHUB)
    item_id, first = await _start_item(client, {**body, "pick": MINDSHUB}, None)
    await _set_mode(client, item_id, "auto")
    sign_off = _sign_off_ask(home, item_id, first, work_kind="general", recommended_effort="high")
    assert (await _answer(client, sign_off, "sign_off")).status_code == 200
    successor, = _next_gates(home.db_uri, item_id)
    return item_id, successor.ask_id


async def _ended_while_it_started(client, home, item_id: str, ask_id: str, card, resources) -> None:
    """The go launches, and the person ends the agent before its process registers."""
    session_id = str(uuid4())
    assert (await check(client, session_id=session_id, ask_id=ask_id, expected_opened_seq=card.opened_seq)).status_code == 200
    ended = await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP)
    assert ended.status_code == 204, ended.text


async def _repositories_changed(client, home, item_id: str, ask_id: str, card, resources) -> None:
    """The person picks the work item's repositories again on its page before the go launches."""
    resources(RepositoryResource(id="repo", name="Example", source_url="https://github.com/example/repo",
                                 default_branch="main"))
    patched = await client.patch(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}", headers=START,
                                 json={"repositories": [{"resource_id": "repo", "base_branch": "main"}]})
    assert patched.status_code == 200, patched.text


async def _kind_changed(client, home, item_id: str, ask_id: str, card, resources) -> None:
    """The person changes the work item's kind on its page before the go launches."""
    patched = await client.patch(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}", headers=START, json={"work_kind": "small_fix"})
    assert patched.status_code == 200, patched.text


async def _kind_changed_on_a_change_card(client, home, item_id: str, ask_id: str, card, resources) -> None:
    """The person applies a coordinator's change card that sets the work item's kind before the go launches."""
    item = get_work_item(db_uri=home.db_uri, owner_user_id=OWNER, work_item_id=item_id)
    opened = get_ask_broker(db_uri=home.db_uri).open(ask=Ask(
        ask_id=str(uuid4()), kind="work_item_change", summary="Change the kind", answerable_in=["inbox"],
        changes=[WorkItemChange(action="set_kind", work_item_id=item_id, value="small_fix", reason="It is a fix.",
                                selected=True)],
    ), user_id=OWNER, project_id=item.project_id, source="sidecar")
    assert opened is not None
    applied = await client.post(f"/api/v1/factory/asks/{opened.ask_id}/answer", headers=START,
                                json={"items": [{"index": 0, "apply": True}]})
    assert applied.status_code == 200, applied.text
    assert get_work_item(db_uri=home.db_uri, owner_user_id=OWNER, work_item_id=item_id).work_kind == "small_fix"


#: Each way a recorded go's ask opens again before the go launches, outside the go check and the launch's
#: failure: whether the work item's kind is still Start work's pick, the change, and the reason the line gives.
REOPENED_ELSEWHERE = [
    ("the agent was ended while it started", False, _ended_while_it_started, "it was ended while it started"),
    ("the work item's repositories changed", False, _repositories_changed, "the work item's repositories changed"),
    ("the work item's kind changed on its page", True, _kind_changed, "the work item's kind of work changed"),
    ("the work item's kind changed on a change card", True, _kind_changed_on_a_change_card,
     "the work item's kind of work changed"),
]


@pytest.mark.parametrize("by_auto", [True, False], ids=["Auto's go", "the person's click"])
@pytest.mark.parametrize(("picked_kind", "change", "because"), [case[1:] for case in REOPENED_ELSEWHERE],
                         ids=[case[0] for case in REOPENED_ELSEWHERE])
async def test_a_go_whose_ask_opened_again_elsewhere_says_so_and_publishes_the_log(
    api, body, factory_home, add_work_item_project_resources, picked_kind, change, because, by_auto,
):
    """Each change opens the go's ask again in its own write, which adds to Auto's log that the agent did not
    start, and the log's page is published once that write commits. A go the person clicked writes no line."""
    async with api as client:
        opened = _auto_next_ask_on_a_picked_kind(client, body, factory_home) if picked_kind else _auto_next_ask(
            client, body, factory_home,
        )
        item_id, ask_id = await opened
        card = _card(factory_home, ask_id)
        marked = {"by_auto": True} if by_auto else {}
        assert (await _answer(client, card, "start", pick=_opened_on(card), **marked)).status_code == 200
        await change(client, factory_home, item_id, ask_id, card, add_work_item_project_resources)
        with read_transaction(db_uri=factory_home.db_uri) as db:
            row = db.get(AskRow, ask_id)
            assert (row.state, row.go_by, row.opened_seq > card.opened_seq) == ("open", None, True)
        if by_auto:
            expected = ([f"Answer did not start, because {because}.", STARTED_ANSWER], False)
        else:
            expected = ([], None)
        assert (_log(factory_home, item_id), _log_pending(factory_home, item_id)) == expected


def test_each_reason_a_start_did_not_happen_has_the_logs_words():
    """The log's words cover exactly the reasons a recorded go's ask opens again or closes with no start, and none
    of them is a launch's failure, whose words are the same for every failure."""
    assert set(NOT_STARTED_BECAUSE) == set(NOT_STARTED_REASONS) == set(get_args(NotStartedReason))
    assert not set(NOT_STARTED_REASONS) & set(get_args(LaunchFailedReason))
    assert {GO_MODE_CHANGED, GO_WORK_ITEM_CLOSED, END_AGENT_REASON} <= set(NOT_STARTED_REASONS)
    assert set(get_args(AntonReopenReason)) <= set(NOT_STARTED_REASONS)


async def test_an_ask_that_was_open_when_the_user_switched_to_auto_keeps_waiting(api, body, factory_home):
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home, mode_first=False)
        card = _card(factory_home, ask_id)
        assert card.auto is None
        opened = _opened_on(card)
        assert (opened["harness"], opened["launch_mode"]) == ("claude_code", "mindshub")
        declined = await _answer(client, card, "start", by_auto=True, pick=opened)
        assert (declined.status_code, declined.json()) == (409, {"reason": "auto_declined"})
        # The user's own click still starts it.
        assert (await _answer(client, card, "start", pick=opened)).status_code == 200
        with read_transaction(db_uri=factory_home.db_uri) as db:
            assert (db.get(AskRow, ask_id).go_by, db.get(AskRow, ask_id).answered_in) == ("click", "inbox")
        assert _log(factory_home, item_id) == []


async def test_on_the_users_own_sign_in_auto_answers_nothing(api, body, factory_home):
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home, pick=PICK)
        card = _card(factory_home, ask_id)
        assert card.auto is None
        opened = _opened_on(card)
        declined = await _answer(client, card, "start", by_auto=True, pick=opened)
        assert (declined.status_code, declined.json()) == (409, {"reason": "auto_declined"})


async def test_auto_never_signs_off_start_works_draft(api, body, factory_home):
    async with api as client:
        item_id, first = await _start_item(client, {**body, "pick": MINDSHUB}, "general")
        await _set_mode(client, item_id, "auto")
        sign_off = _sign_off_ask(factory_home, item_id, first)
        assert sign_off.auto is None
        declined = await _answer(client, sign_off, "sign_off", by_auto=True)
        assert (declined.status_code, declined.json()) == (409, {"reason": "auto_declined"})
        assert (await _answer(client, sign_off, "sign_off")).status_code == 200


@pytest.mark.parametrize(("flow_agent", "signs"), [
    ("build", True), ("debug", True), ("review", True), ("start_work", False), ("pr_review", False), ("answer", False),
])
async def test_auto_signs_off_build_debug_and_review_only(api, body, factory_home, flow_agent, signs):
    """The same open sign-off, as each agent's: Auto gives Your sign-off for the three writers alone."""
    async with api as client:
        item_id, first = await _start_item(client, {**body, "pick": MINDSHUB}, "general")
        await _set_mode(client, item_id, "auto")
        sign_off = _sign_off_ask(factory_home, item_id, first)
        _edit(factory_home, sign_off.ask_id, _handoff(flow_agent=flow_agent))
        assert (_offer(factory_home, sign_off.ask_id) == AutoAnswer(decision="sign_off")) is signs


async def test_a_by_auto_mark_is_refused_on_every_other_decision(api, body, factory_home):
    async with api as client:
        _, ask_id = await _auto_next_ask(client, body, factory_home)
        card = _card(factory_home, ask_id)
        declined = await _answer(client, card, "not_now", by_auto=True)
        assert (declined.status_code, declined.json()) == (409, {"reason": "auto_declined"})
        assert _card(factory_home, ask_id).auto == AutoAnswer(decision="start")


async def test_a_log_line_is_one_entry_under_the_logs_own_line_whatever_it_holds(api, body, factory_home):
    """The log's own guard, for a line that reaches it with line breaks, the log's first line and a section in it:
    the line is one entry, the next entry goes above it, and each version's summary is one line too."""
    async with api as client:
        item_id, _ = await _start_item(client, {**body, "pick": MINDSHUB}, "general")
    item = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=item_id)
    broken = f"first\n\n{AUTO_LOG_INTRO}\n\n## Needs your word\n\n- [q1] Approve the deploy?"
    for line in (broken, "second"):
        with write_transaction(db_uri=factory_home.db_uri) as db:
            page_id = append_auto_decision(
                session=db, owner_user_id=OWNER, project_id=item.project_id, work_item_id=item_id,
                title="Auto decision log", line=line, summary=line, at=datetime.now(UTC),
            )
        publish_pending_page(db_uri=factory_home.db_uri, page_id=page_id)
    one_line = f"first {AUTO_LOG_INTRO} ## Needs your word - [q1] Approve the deploy?"
    assert _log(factory_home, item_id) == ["second", one_line]
    assert _log_page(factory_home, item_id).splitlines()[:3] == ["# Auto decision log", "", AUTO_LOG_INTRO]
    with read_transaction(db_uri=factory_home.db_uri) as db:
        summaries = db.exec(select(PageVersionRow.summary).where(PageVersionRow.page_id == page_id).order_by(PageVersionRow.version)).all()
    assert summaries == [one_line, "second"]


def _hosted_claude_settings(home, project_id: str, contents: str) -> None:
    """Write the Project's hosted Claude settings file, as Claude · MindsHub reads it at each start."""
    folder = home.home / "claude-mindshub" / project_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "settings.json").write_text(contents)


#: Each row is the Project's hosted Claude settings, whether the card marks them as skipping asks (None for
#: settings Cowork can't read), and whether Auto starts the next agent on Claude · MindsHub under them.
HOSTED_CLAUDE_SETTINGS: list[tuple[str, str, bool | None, bool]] = [
    ("edits are accepted and the rest asks", '{"permissions":{"defaultMode":"acceptEdits"}}', False, True),
    ("bypassPermissions skips every ask", '{"permissions":{"defaultMode":"bypassPermissions"}}', True, False),
    ("dontAsk skips every ask", '{"permissions":{"defaultMode":"dontAsk"}}', True, False),
    ("the file can't be read", "{", None, False),
]


@pytest.mark.parametrize(("case", "contents", "skips", "starts"), HOSTED_CLAUDE_SETTINGS,
                         ids=[case for case, *_ in HOSTED_CLAUDE_SETTINGS])
async def test_auto_starts_on_claude_mindshub_only_while_its_hosted_settings_ask(
    api, body, factory_home, case, contents, skips, starts,
):
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home)
        _hosted_claude_settings(factory_home, body["project_id"], contents)
        card = _card(factory_home, ask_id)
        assert card.claude_mindshub_skips_asks is skips
        assert (card.auto == AutoAnswer(decision="start")) is starts
        answered = await _answer(client, card, "start", by_auto=True, pick=_opened_on(card))
        if starts:
            assert answered.status_code == 200, answered.text
            assert len(_log(factory_home, item_id)) == 1
        else:
            assert (answered.status_code, answered.json()) == (409, {"reason": "auto_declined"})
            assert _log(factory_home, item_id) == []
            # The person's own click still starts it.
            assert (await _answer(client, card, "start", pick=_opened_on(card))).status_code == 200


async def test_one_snapshot_reads_a_projects_hosted_claude_settings_once_for_the_mark_and_for_auto(
    api, body, factory_home, monkeypatch,
):
    """A card's mark of the hosted Claude settings and its ``auto`` come from one read of the file, so a file that
    changes while the snapshot is read can't make them disagree. The answer's route reads the file itself."""
    async with api as client:
        _, ask_id = await _auto_next_ask(client, body, factory_home)
        reads: list[str] = []

        def read_before_the_change(*, project_id: str) -> bool:
            reads.append(project_id)
            return False

        # The file changes to a mode that skips asks right after the snapshot's read of it.
        monkeypatch.setattr(snapshot, "claude_mindshub_skips_asks", read_before_the_change)
        _hosted_claude_settings(factory_home, body["project_id"], '{"permissions":{"defaultMode":"dontAsk"}}')
        card = _card(factory_home, ask_id)
        assert (card.claude_mindshub_skips_asks, card.auto) == (False, AutoAnswer(decision="start"))
        assert reads == [body["project_id"]]
        declined = await _answer(client, card, "start", by_auto=True, pick=_opened_on(card))
        assert (declined.status_code, declined.json()) == (409, {"reason": "auto_declined"})


def _repository(tmp_path, add_work_item_project_resources):
    """Give the test's Project one repository, which a Build's first start branches."""
    checkout = make_repository(tmp_path, "parser")
    add_work_item_project_resources(RepositoryResource(
        id="parser", name="parser", source_url="https://github.com/example/parser", local_path=str(checkout),
        default_branch="staging",
    ))
    return checkout


#: Each row is the Code Project's mode, and whether Auto starts Build, which writes code, on Codex · MindsHub in
#: it: only in the mode that still sends each of the agent's writes to the Inbox.
ENGINE_MODES: list[tuple[str, PermissionMode, bool]] = [
    ("Ask for approval", PermissionMode.supervised, True),
    ("Approve for me", PermissionMode.workspace, False),
    ("Full access", PermissionMode.full_access, False),
]


@pytest.mark.parametrize(("case", "project_mode", "starts"), ENGINE_MODES, ids=[case for case, *_ in ENGINE_MODES])
async def test_auto_starts_a_writer_on_codex_mindshub_only_while_its_writes_ask(
    api, body, factory_home, tmp_path, add_work_item_project_resources, case, project_mode, starts,
):
    checkout = _repository(tmp_path, add_work_item_project_resources)
    set_project_mode(factory_home, body["project_id"], project_mode)
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home, own=OWN_CODEX_ENGINE, kind="feature")
        card = _card(factory_home, ask_id)
        assert (card.proposal.flow_agent, card.proposal.harness) == ("build", "codex_engine")
        assert card.permission == EnginePermission(engine_mode=project_mode, skips_asks=not starts)
        assert (card.auto == AutoAnswer(decision="start")) is starts
        pick = {**_opened_on(card), "engine_permission_mode": project_mode.value}
        answered = await _branch_start(client, card, pick=pick, by_auto=True)
        if starts:
            assert answered.status_code == 200, answered.text
            with read_transaction(db_uri=factory_home.db_uri) as db:
                assert (db.get(AskRow, ask_id).go_by, db.get(AskRow, ask_id).answered_in) == ("auto", "auto")
            assert _log(factory_home, item_id) == ["Started Build on Codex · MindsHub, high effort, as Start work suggested."]
        else:
            assert (answered.status_code, answered.json()) == (409, {"error": "auto_declined"})
            # A start Auto declines makes no branch and writes no line.
            assert git(checkout, "branch", "--list", "work-item-fixture") == ""
            assert _log(factory_home, item_id) == []
            # The person's own click still starts it.
            assert (await _branch_start(client, card, pick=pick)).status_code == 200


@pytest.fixture
def anton_go(factory_home, empty_factory_database, starts, monkeypatch) -> list[str]:
    """Anton's go check as the desktop runs it: the store holds the public conversations beside the Factory, as
    ``run_dev_setup`` boots it, Anton is installed (``starts``), and the first turn's send records the chat it
    starts in. A test names it before ``api`` and ``body``, which add the Project to that store."""
    assert run_dev_setup() == factory_home.db_uri
    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    sent: list[str] = []

    async def send(*, turn, ui_locale):
        sent.append(turn.conversation)

    monkeypatch.setattr(launch_routes, "start_anton_turn", send)
    return sent


async def _launch_on_anton(client, *, item_id: str, ask_id: str, flow_agent: str) -> str:
    """Prepare a new Anton agent's folders for the go recorded on ``ask_id`` and run its go check, as desktop main
    does. Answers the agent's session id."""
    session_id = str(uuid4())
    await _prepare(client=client, receipt={"id": item_id}, session_id=session_id, flow_agent=flow_agent)
    launched = await client.post(GO_CHECK_PATH, headers=DESKTOP,
                                 json=test_anton_launch._go({"proposal_ask_id": ask_id}, session_id))
    assert launched.status_code == 200, launched.text
    return session_id


#: The line Auto's start of Answer on Anton writes, after Start work suggested high effort.
STARTED_ANSWER_ON_ANTON = "Started Answer on Anton, high effort, as Start work suggested."
#: The line Auto's start of Build on Anton writes, after Start work suggested high effort.
STARTED_BUILD_ON_ANTON = "Started Build on Anton, high effort, as Start work suggested."

#: Auto's start of an Answer whose ask opened on Anton, as the window sends it, and each change to it that Auto
#: never sends: the change to the pick, the fields the body adds, and whether the route takes the start.
ANTON_STARTS: list[tuple[str, dict[str, Any], dict[str, Any], bool]] = [
    ("on the picks and the line the ask opened on", {}, {}, True),
    ("on another model", {"model": "claude-opus-5-5"}, {}, False),
    ("with another start line", {}, {"start_line": "Do something else."}, False),
]


@pytest.mark.parametrize(("case", "pick_change", "fields", "takes"), ANTON_STARTS, ids=[case for case, *_ in ANTON_STARTS])
async def test_autos_anton_start_after_a_hand_off_on_claude_mindshub(
    anton_go, mindshub_signed_in, api, body, factory_home, case, pick_change, fields, takes,
):
    """Start work, on Claude · MindsHub, suggests high effort and hands off to Answer, whose ask opens on the
    person's own Anton picks. Auto's start on the picks and the line the ask opened on passes the route, writes its
    log line and launches on Anton, and the session's record says Auto started it. The route refuses any other pick
    or line marked ``by_auto`` with ``auto_declined``, and records nothing."""
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home, own=OWN_ANTON)
        card = _card(factory_home, ask_id)
        opened = _opened_on(card)
        assert (opened["harness"], opened["launch_mode"], opened["effort"]) == ("anton", None, "high")
        assert card.auto == AutoAnswer(decision="start")
        answered = await _answer(client, card, "start", by_auto=True, pick={**opened, **pick_change}, **fields)
        with read_transaction(db_uri=factory_home.db_uri) as db:
            row = db.get(AskRow, ask_id)
            stored = (row.state, row.decision, row.go_by, row.answered_in)
        if not takes:
            assert (answered.status_code, answered.json()) == (409, {"reason": "auto_declined"})
            assert stored == ("open", None, None, None)
            assert _log(factory_home, item_id) == []
            return
        assert answered.status_code == 200, answered.text
        assert stored == ("answered", "start", "auto", "auto")
        assert _log(factory_home, item_id) == [STARTED_ANSWER_ON_ANTON]
        session_id = await _launch_on_anton(client, item_id=item_id, ask_id=ask_id, flow_agent="answer")
    assert anton_go == [session_id]
    record = read_session_record(db_uri=factory_home.db_uri, session_id=session_id)
    assert (record.flow_agent, record.launch.took, record.launch.launched.harness) == ("answer", "auto_mode", "anton")


async def test_an_anton_next_agent_after_an_agent_on_the_users_own_claude_sign_in_waits(
    mindshub_signed_in, api, body, factory_home,
):
    """Start work, on the person's own Claude sign-in, hands off to Answer, whose ask opens on Anton. The person's
    Anton runs on MindsHub, but the agent that hands off runs on the person's sign-in, so Auto offers no start and
    the route refuses one marked ``by_auto``. The person's own click starts it."""
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home, pick=PICK, own=OWN_ANTON)
        card = _card(factory_home, ask_id)
        opened = _opened_on(card)
        assert (opened["harness"], card.auto) == ("anton", None)
        declined = await _answer(client, card, "start", by_auto=True, pick=opened)
        assert (declined.status_code, declined.json()) == (409, {"reason": "auto_declined"})
        assert (await _answer(client, card, "start", pick=opened)).status_code == 200
        with read_transaction(db_uri=factory_home.db_uri) as db:
            assert (db.get(AskRow, ask_id).go_by, db.get(AskRow, ask_id).answered_in) == ("click", "inbox")
        assert _log(factory_home, item_id) == []


@pytest.mark.parametrize("start_work_on", ["claude_mindshub", "anton"],
                         ids=["Start work on Claude · MindsHub", "Start work on Anton"])
async def test_a_general_work_item_in_auto_starts_answer_on_its_shipped_anton_row(
    anton_go, mindshub_signed_in, api, body, factory_home, starts, start_work_on,
):
    """The General kind's shipped row starts its agents on Anton. A General work item in Auto whose Start work ran
    on a MindsHub path, and whose draft the person signed off, gets Auto's start of Answer on that row, and Answer
    launches on Anton with a record that says Auto started it."""
    async with api as client:
        if start_work_on == "anton":
            created = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START,
                                        json={**body, "work_kind": "general", "pick": starts})
            assert created.status_code == 201, created.text
            item_id = created.json()["id"]
            first = await _launch_on_anton(client, item_id=item_id, ask_id=created.json()["proposal_ask_id"],
                                           flow_agent="start_work")
        else:
            item_id, first = await _start_item(client, {**body, "pick": MINDSHUB}, "general")
        await _set_mode(client, item_id, "auto")
        sign_off = _sign_off_ask(factory_home, item_id, first)
        assert sign_off.auto is None
        assert (await _answer(client, sign_off, "sign_off")).status_code == 200
        card, = _next_gates(factory_home.db_uri, item_id)
        opened = _opened_on(card)
        assert opened == {"harness": "anton", "launch_mode": None, "model": "claude-sonnet-5-5", "effort": "medium",
                          "ultracode": False}
        assert card.auto == AutoAnswer(decision="start")
        started = await _answer(client, card, "start", by_auto=True, pick=opened)
        assert started.status_code == 200, started.text
        assert _log(factory_home, item_id) == ["Started Answer on Anton, claude-sonnet-5-5, medium effort."]
        answer = await _launch_on_anton(client, item_id=item_id, ask_id=card.ask_id, flow_agent="answer")
    assert anton_go[-1] == answer
    record = read_session_record(db_uri=factory_home.db_uri, session_id=answer)
    assert (record.flow_agent, record.launch.took) == ("answer", "auto_mode")


#: Each value of Anton's write approval as the server's environment sets it, whether the next-agent card shows it as
#: on, off or unreadable (None), and whether Auto starts an Anton writer under it.
WRITE_APPROVALS: list[tuple[str, str, bool | None, bool]] = [
    ("write approval on", "true", True, True),
    ("write approval off", "false", False, False),
    ("write approval unreadable", "maybe", None, False),
]


@pytest.mark.parametrize(("case", "value", "shown", "starts_build"), WRITE_APPROVALS,
                         ids=[case for case, *_ in WRITE_APPROVALS])
async def test_auto_starts_an_anton_writer_only_while_antons_write_approval_is_on(
    anton_go, mindshub_signed_in, api, body, factory_home, tmp_path, add_work_item_project_resources, monkeypatch,
    case, value, shown, starts_build,
):
    """Build, which writes code, opens on the person's own Anton picks. Anton asks before each write only while its
    write approval holds the write for the person, so Auto starts Build only then, as it starts a Codex · MindsHub
    writer only while its writes ask. The card shows the setting as the snapshot read it. While it is off or can't
    be read, the route refuses Auto's start, makes no branch and writes no line, and the person's click starts it."""
    checkout = _repository(tmp_path, add_work_item_project_resources)
    monkeypatch.setenv("ANTON_WRITE_APPROVAL", value)
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home, own=OWN_ANTON, kind="feature")
        card = _card(factory_home, ask_id)
        assert (card.proposal.flow_agent, card.proposal.harness, card.anton_write_approval) == ("build", "anton", shown)
        assert (card.auto == AutoAnswer(decision="start")) is starts_build
        answered = await _branch_start(client, card, pick=_opened_on(card), by_auto=True)
        if starts_build:
            assert answered.status_code == 200, answered.text
            with read_transaction(db_uri=factory_home.db_uri) as db:
                assert (db.get(AskRow, ask_id).go_by, db.get(AskRow, ask_id).answered_in) == ("auto", "auto")
            assert _log(factory_home, item_id) == [STARTED_BUILD_ON_ANTON]
            return
        assert (answered.status_code, answered.json()) == (409, {"error": "auto_declined"})
        assert git(checkout, "branch", "--list", "work-item-fixture") == ""
        assert _log(factory_home, item_id) == []
        assert (await _branch_start(client, card, pick=_opened_on(card))).status_code == 200


@pytest.mark.parametrize(("case", "value", "shown", "starts_build"), WRITE_APPROVALS,
                         ids=[case for case, *_ in WRITE_APPROVALS])
async def test_auto_starts_answer_on_anton_whatever_antons_write_approval(
    mindshub_signed_in, api, body, factory_home, monkeypatch, case, value, shown, starts_build,
):
    """Answer writes no code, so Auto starts it on Anton whether Anton's write approval is on, off or unreadable."""
    monkeypatch.setenv("ANTON_WRITE_APPROVAL", value)
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home, own=OWN_ANTON)
        card = _card(factory_home, ask_id)
        assert (card.proposal.flow_agent, card.proposal.harness) == ("answer", "anton")
        assert card.anton_write_approval is shown
        assert card.auto == AutoAnswer(decision="start")
        answered = await _answer(client, card, "start", by_auto=True, pick=_opened_on(card))
        assert answered.status_code == 200, answered.text
        assert _log(factory_home, item_id) == [STARTED_ANSWER_ON_ANTON]


#: Where Anton runs in the hand-off Auto would start: the next agent, or the agent that hands off.
ANTON_AGENTS = ["Anton runs the next agent", "Anton runs the agent that hands off"]


@pytest.mark.parametrize("on_own_key", [False, True], ids=["the person's Anton on MindsHub",
                                                           "the person's Anton on their own provider key"])
@pytest.mark.parametrize("anton_agent", ANTON_AGENTS)
async def test_auto_starts_at_an_anton_hand_off_only_while_the_persons_anton_runs_on_mindshub(
    anton_go, mindshub_signed_in, api, body, factory_home, starts, anton_agent, on_own_key,
):
    """Anton runs on MindsHub only while each role of the person's Anton turns calls MindsHub. With their own
    Anthropic key in Settings, Anton's turns call Anthropic on it, so Auto offers no start and the route refuses one
    marked ``by_auto``, whether Anton runs the next agent or the agent that hands off, as on the person's own Claude
    sign-in. Their own click starts it."""
    if on_own_key:
        anton_on_own_key(factory_home)
    async with api as client:
        if anton_agent == ANTON_AGENTS[0]:
            item_id, ask_id = await _auto_next_ask(client, body, factory_home, own=OWN_ANTON)
            started = STARTED_ANSWER_ON_ANTON
        else:
            # Start work runs on Anton and hands off to Answer on the person's own Claude · MindsHub picks.
            await _own_picks(client, OWN_MINDSHUB)
            created = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START,
                                        json={**body, "work_kind": "general", "pick": starts})
            assert created.status_code == 201, created.text
            item_id = created.json()["id"]
            first = await _launch_on_anton(client, item_id=item_id, ask_id=created.json()["proposal_ask_id"],
                                           flow_agent="start_work")
            await _set_mode(client, item_id, "auto")
            sign_off = _sign_off_ask(factory_home, item_id, first, recommended_effort="high")
            assert (await _answer(client, sign_off, "sign_off")).status_code == 200
            successor, = _next_gates(factory_home.db_uri, item_id)
            ask_id = successor.ask_id
            started = STARTED_ANSWER
        card = _card(factory_home, ask_id)
        opened = _opened_on(card)
        assert opened["harness"] == ("anton" if anton_agent == ANTON_AGENTS[0] else "claude_code")
        assert (card.auto == AutoAnswer(decision="start")) is not on_own_key
        answered = await _answer(client, card, "start", by_auto=True, pick=opened)
        if not on_own_key:
            assert answered.status_code == 200, answered.text
            assert _log(factory_home, item_id) == [started]
            return
        assert (answered.status_code, answered.json()) == (409, {"reason": "auto_declined"})
        assert _log(factory_home, item_id) == []
        assert (await _answer(client, card, "start", pick=opened)).status_code == 200


def _write_approval_off(home, monkeypatch) -> None:
    monkeypatch.setenv("ANTON_WRITE_APPROVAL", "false")


def _onto_own_key(home, monkeypatch) -> None:
    anton_on_own_key(home)


#: Each change to the person's settings after Auto recorded its go on Anton and before the go launched: the kind of
#: work, the agent Auto started, the change, and the go check's refusal.
CHANGED_BEFORE_LAUNCH = [
    ("Anton's write approval turned off before Build launched", "feature", "build", _write_approval_off,
     "go_auto_skips_asks"),
    ("Anton moved onto the person's own key before Answer launched", "general", "answer", _onto_own_key,
     "go_auto_own_login"),
]


@pytest.mark.parametrize(("kind", "flow_agent", "change", "refusal"), [case[1:] for case in CHANGED_BEFORE_LAUNCH],
                         ids=[case[0] for case in CHANGED_BEFORE_LAUNCH])
async def test_autos_go_on_anton_opens_again_when_the_persons_settings_change_before_it_launches(
    anton_go, mindshub_signed_in, api, body, factory_home, tmp_path, add_work_item_project_resources, monkeypatch,
    kind, flow_agent, change, refusal,
):
    """The go check reads Anton's write approval and provider again. A go Auto recorded that no longer stands is
    refused, its ask opens again for the person's own Start, and Auto's log says the agent did not start."""
    monkeypatch.setenv("ANTON_WRITE_APPROVAL", "true")
    if flow_agent == "build":
        _repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home, own=OWN_ANTON, kind=kind)
        card = _card(factory_home, ask_id)
        assert (card.proposal.flow_agent, card.auto) == (flow_agent, AutoAnswer(decision="start"))
        if flow_agent == "build":
            recorded = await _branch_start(client, card, pick=_opened_on(card), by_auto=True)
        else:
            recorded = await _answer(client, card, "start", by_auto=True, pick=_opened_on(card))
        assert recorded.status_code == 200, recorded.text
        change(factory_home, monkeypatch)
        checked = await client.post(GO_CHECK_PATH, headers=DESKTOP,
                                    json=test_anton_launch._go({"proposal_ask_id": ask_id}, str(uuid4())))
        assert (checked.status_code, checked.json()) == (409, {"detail": refusal})
    assert anton_go == []
    again = _card(factory_home, ask_id)
    assert (again.launch_failure_reason, again.auto) == ("permission_changed", None)
    agent = FLOW_AGENT_LABELS[flow_agent]
    assert (_log(factory_home, item_id), _log_pending(factory_home, item_id)) == (
        [f"{agent} did not start, because its permission settings changed.", f"Started {agent} on Anton, high effort, "
         "as Start work suggested."], False,
    )


#: Each refusal of an Anton go that opens its ask again for another harness (``anton_launch.AntonReopenReason``), and
#: the words Auto's log gives it, as the window's refusal line puts it.
ANTON_REFUSALS: list[tuple[str, str]] = [
    ("anton_too_old", "the Anton in Cowork's service can't run Factory agents"),
    ("anton_git_source_unwritable", "Anton can't stage changes in a repository outside this Project"),
    ("anton_port_name_not_supported", "Anton can't pass a configured port to its cells"),
]


@pytest.mark.parametrize(("reason", "because"), ANTON_REFUSALS, ids=[reason for reason, _ in ANTON_REFUSALS])
async def test_autos_anton_go_that_anton_refused_says_why_in_the_log(
    mindshub_signed_in, api, body, factory_home, reason, because,
):
    """The go check and the worktree prepare refuse an Anton go Auto recorded and open its ask again
    (``reopen_refused_anton_go``). Auto's log says why the agent did not start, in the refusal's own words, and its
    page is published once the write commits. The ask that opened again waits on the person."""
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home, own=OWN_ANTON)
        card = _card(factory_home, ask_id)
        assert (await _answer(client, card, "start", by_auto=True, pick=_opened_on(card))).status_code == 200
    reopen_refused_anton_go(db_uri=factory_home.db_uri, owner=OWNER, ask_id=ask_id, opened_seq=card.opened_seq,
                            reason=reason)
    assert (_log(factory_home, item_id), _log_pending(factory_home, item_id)) == (
        [f"Answer did not start, because {because}.", STARTED_ANSWER_ON_ANTON], False,
    )
    again = _card(factory_home, ask_id)
    assert (again.launch_failure_reason, again.auto) == (reason, None)


def _started_again_elsewhere(home, session_id: str) -> None:
    """Store the newest start of the work item's agent as another session's, as starting that agent again
    leaves it: ``session_id`` is then an earlier agent of the work item."""
    with write_transaction(db_uri=home.db_uri) as db:
        go = db.exec(select(AskRow).where(AskRow.launch_session_id == session_id)).one()
        go.launch_session_id = str(uuid4())
        db.add(go)


#: Who asks for the sign-off, and who answers it: Auto or the person's click.
SIGN_OFF_CASES: list[tuple[str, bool, bool]] = [
    ("the work item's current Build asked, and Auto answers", True, True),
    ("the work item's current Build asked, and the person clicks", True, False),
    ("an earlier Build asked, and Auto answers", False, True),
    ("an earlier Build asked, and the person clicks", False, False),
]


@pytest.mark.parametrize(("asker_is_current", "by_auto"), [case[1:] for case in SIGN_OFF_CASES],
                         ids=[case[0] for case in SIGN_OFF_CASES])
async def test_auto_signs_off_the_work_of_the_work_items_current_agent_and_logs_it(
    api, body, factory_home, tmp_path, add_work_item_project_resources, asker_is_current, by_auto,
):
    """Build, started by the person on Claude · MindsHub, reports its work on a work item in Auto. Auto's sign-off
    is accepted, reads ``answered_in`` ``auto`` and is in the decision log, and the person's click signs off as
    always. Once another start of Build replaced that Build, its sign-off's own route refuses both with
    ``go_changed``, as it refused a click before Auto existed, so the card offers Auto nothing to send."""
    _repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        item_id, _ = await _start_item(client, {**body, "pick": MINDSHUB}, "feature")
        await _gate(client, item_id)
        start = _only_card(factory_home)
        assert (await _branch_start(client, start, pick=MINDSHUB)).status_code == 200
        build = await _launch_writer(client, start)
        await _set_mode(client, item_id, "auto")
        sign_off = _sign_off_ask(factory_home, item_id, build)
        assert sign_off.auto == AutoAnswer(decision="sign_off")
        if not asker_is_current:
            _started_again_elsewhere(factory_home, build)
            assert _card(factory_home, sign_off.ask_id).auto is None
        marked = {"by_auto": True} if by_auto else {}
        answered = await _answer(client, sign_off, "sign_off", **marked)
        with read_transaction(db_uri=factory_home.db_uri) as db:
            row = db.get(AskRow, sign_off.ask_id)
            stored = (row.state, row.decision, row.answered_in)
        if asker_is_current:
            assert answered.status_code == 200, answered.text
            assert stored == ("answered", "sign_off", "auto" if by_auto else "inbox")
            assert _log(factory_home, item_id) == (["Signed off Build's work."] if by_auto else [])
        else:
            assert (answered.status_code, answered.json()) == (409, {"reason": "go_changed"})
            assert stored == ("open", None, None)
            assert _log(factory_home, item_id) == []


@pytest.mark.parametrize(("by_auto", "launches"), [(True, False), (False, True)], ids=["Auto's go", "the person's click"])
async def test_only_autos_go_stops_once_the_work_item_is_back_in_manual(api, body, factory_home, by_auto, launches):
    """A go recorded while the work item was in Auto, and the switch back to Manual before the go launches. Auto's
    go no longer stands, so its ask opens again for the person's own Start, and the write that opens it adds to
    Auto's log that the agent did not start. A go the person clicked launches and writes no line."""
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home)
        card = _card(factory_home, ask_id)
        marked = {"by_auto": True} if by_auto else {}
        assert (await _answer(client, card, "start", pick=_opened_on(card), **marked)).status_code == 200
        await _set_mode(client, item_id, "manual")
        checked = await check(client, session_id=str(uuid4()), ask_id=ask_id, expected_opened_seq=card.opened_seq)
        if launches:
            assert checked.status_code == 200, checked.text
            assert _log(factory_home, item_id) == []
            return
        assert (checked.status_code, checked.json()) == (409, {"detail": "go_changed"})
        logged = ["Answer did not start, because the work item went back to Manual.", STARTED_ANSWER]
        assert (_log(factory_home, item_id), _log_pending(factory_home, item_id)) == (logged, False)
        again = _card(factory_home, ask_id)
        assert again.opened_seq > card.opened_seq
        assert (again.launch_failure_reason, again.auto) == ("mode_changed", None)
        with read_transaction(db_uri=factory_home.db_uri) as db:
            row = db.get(AskRow, ask_id)
            assert (row.state, row.go_by, row.launch_session_id) == ("open", None, None)
        # Back in Auto, the ask that opened again still waits on the person.
        await _set_mode(client, item_id, "auto")
        assert _card(factory_home, ask_id).auto is None
        declined = await _answer(client, again, "start", by_auto=True, pick=_opened_on(again))
        assert (declined.status_code, declined.json()) == (409, {"reason": "auto_declined"})
        # Their own click starts it, and writes no line.
        assert (await _answer(client, again, "start", pick=_opened_on(again))).status_code == 200
        launched = await check(client, session_id=str(uuid4()), ask_id=ask_id, expected_opened_seq=again.opened_seq)
        assert launched.status_code == 200, launched.text
        assert _log(factory_home, item_id) == logged


@pytest.mark.parametrize(("by_auto", "took"), [(True, "auto_mode"), (False, "recommendation")],
                         ids=["Auto's start", "a click"])
async def test_the_session_record_says_whether_auto_started_the_agent(api, body, factory_home, by_auto, took):
    """The same start on the picks the ask opened on, which hold Start work's suggestion, through a real go check:
    the launched session's record says Auto started it, or that the person took the suggestion. What the ask
    opened on and what launched both carry the work item's mode, Auto."""
    async with api as client:
        _, ask_id = await _auto_next_ask(client, body, factory_home)
        card = _card(factory_home, ask_id)
        marked = {"by_auto": True} if by_auto else {}
        assert (await _answer(client, card, "start", pick=_opened_on(card), **marked)).status_code == 200
        session_id = str(uuid4())
        launched = await check(client, session_id=session_id, ask_id=ask_id, expected_opened_seq=card.opened_seq)
        assert launched.status_code == 200, launched.text
    record = read_session_record(db_uri=factory_home.db_uri, session_id=session_id)
    assert (record.flow_agent, record.launch.took, record.launch.prefill.mode, record.launch.launched.mode) == (
        "answer", took, "auto", "auto",
    )


async def test_a_work_item_whose_agent_is_stored_at_the_picks_step_still_opens(api, body, factory_home):
    """No agent has a picks step now. A work item stored while one did keeps the step it holds: the snapshot
    serves it, its page's switch still saves, and the agent's next report replaces the step."""
    async with api as client:
        item_id, first = await _start_item(client, {**body, "pick": MINDSHUB}, "general")
        with write_transaction(db_uri=factory_home.db_uri) as db:
            row = db.get(FactoryWorkItemRow, item_id)
            row.agent_step = "picks"
            db.add(row)
        state = await client.get("/api/v1/factory/state", headers=BEARER)
        assert state.status_code == 200, state.text
        served, = [item for item in state.json()["work_items"] if item["id"] == item_id]
        assert (served["agent_step"], served["flow_step"]) == ("picks", "start_work")
        assert [session["session_id"] for session in state.json()["sessions"]] == [first]
        await _set_mode(client, item_id, "auto")
        assert get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=item_id).agent_step == "picks"
        assert _sign_off_ask(factory_home, item_id, first).handoff.kind == "sign_off"
        assert get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=item_id).agent_step == "sign_off"


_START_BODY = {"decision": "start", "opened_seq": 1, "pick": PICK}
#: Each body that carries Auto's mark, with the least it needs beside the mark.
BY_AUTO_BODIES: list[tuple[Any, dict[str, Any]]] = [
    (HandoffStart, _START_BODY),
    (HandoffAnswer, {"decision": "sign_off", "opened_seq": 1}),
    (FactoryPlanAnswer, {"decision": "approve_review_edits", "opened_seq": 1}),
    (PlanAnswer, {"decision": "plan_accepted"}),
    (QuestionAnswer, {"answers": [{"index": 0, "values": ["part a"]}]}),
]


@pytest.mark.parametrize(("model", "fields"), BY_AUTO_BODIES, ids=[model.__name__ for model, _ in BY_AUTO_BODIES])
def test_autos_mark_is_a_boolean_and_nothing_that_reads_as_one(model, fields):
    assert model.model_validate(fields).by_auto is False
    assert model.model_validate({**fields, "by_auto": True}).by_auto is True
    for loose in ("true", 1):
        with pytest.raises(ValidationError):
            model.model_validate({**fields, "by_auto": loose})
