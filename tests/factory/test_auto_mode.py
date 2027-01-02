"""Auto answers an open ask only from its allow-list, only when the window sends the answer it offers."""

import logging
import os
import time
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, NamedTuple, get_args
from uuid import UUID, uuid4

import httpx
import pytest
from pydantic import ValidationError
from sqlmodel import Session, col, select

from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.coding.contracts import CodingSession, PermissionMode
from cowork.coding.project_models import RepositoryResource
from cowork.coding.store import CodingStore
from cowork.common.encryption import UnopenableSettingError
from cowork.common.paths import desktop_coding_root
from cowork.common.settings import runtime_credential
from cowork.common.settings.app_settings import get_app_settings
from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE
from cowork.dev_setup import run_dev_setup
from cowork.factory import (
    ask_routes, branch_worktrees, handoff_answers, launch_routes, mcp_tools, snapshot, suggested_picks,
)
from cowork.factory.ask_answers import PlanAnswer, QuestionAnswer
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Ask, AutoAnswer, ProposedPart, WorkItemChange
from cowork.factory.auto_mode import (
    GO_MODE_CHANGED, GO_WORK_ITEM_CLOSED, NOT_STARTED_BECAUSE, NOT_STARTED_REASONS, NotStartedReason, auto_answer,
)
from cowork.factory.anton_launch import AntonReopenReason, reopen_refused_anton_go
from cowork.factory.contract import (
    CLAUDE_CODE_INBOX_ANSWERS_VERSION, COWORK_WRITE_TOOLS, FACTORY_COORDINATOR_PATH, FACTORY_WORK_ITEMS_PATH,
    GO_CHECK_PATH, HOSTED_TAB_PATH, SESSION_END_PATH, LaunchFailedReason,
)
from cowork.factory.events import END_AGENT_REASON, SessionLaunchingData
from cowork.factory.findings_section import read_needs_your_word
from cowork.factory.go_records import AutoGoNeedsClick
from cowork.factory.handoff_answers import FactoryPlanAnswer, HandoffAnswer, HandoffStart
from cowork.factory.handoffs import HandoffError, StepDoneInput, step_done
from cowork.factory.kind_pick_contract import FACTORY_KIND_OF_WORK_PATH, StartPrefill
from cowork.factory.launches import fail_launch
from cowork.factory.library import append_auto_decision, auto_log_value, publish_pending_page, save_page_version
from cowork.factory.findings_document import findings_page_id
from cowork.factory.event_stream import events_after
from cowork.factory.mcp_questions import QuestionInput, QuestionRequest, question_calls
from cowork.factory.models import (
    AskRow, FactorySessionRow, FactoryWorkItemRow, KindOfWorkRow, LibraryPageRow, PageBlobRow, PageVersionRow,
)
from cowork.factory.permission_contracts import AntonWriteApproval, EnginePermission
from cowork.factory.project_modes import remember_mode
from cowork.factory.records import read_session_record
from cowork.factory.claude_permission_asks import ClaudePermissions
from cowork.factory.session_launches import active_launch_in_transaction, last_launch_state_in_transaction, launch_scope
from cowork.factory.session_state import SessionProjection
from cowork.factory.snapshot import read_factory_state
from cowork.factory.suggested_picks import read_anton_on_mindshub
from cowork.factory.work_item_contracts import FLOW_AGENT_LABELS, FlowAgent, WorkItemCreate
from cowork.factory.work_items import create_work_item_in_transaction, get_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.harnesses.anton_harness import settings as anton_settings
from cowork.services.settings import SettingService
from tests.factory import test_anton_launch, test_start_box
from tests.factory.both_ways_auto import Bench, _propose, plant
from tests.factory.both_ways_engine import set_project_mode
from tests.factory.claude_hook_driver import LaunchedAgent
from tests.factory.draft_pr_tool import offer_draft_pr
from tests.factory.test_coordinator import _start as _coordinator_start
from tests.factory.test_factory_mcp import caller, library_call  # noqa: F401 - the agent's MCP fixture.
from tests.factory.test_handoffs import running
from tests.factory.test_engine_launch import _prepare
from tests.factory.test_handoff_answers import (
    _answer, _branch_start, _gate, _launch, _launch_writer, _next_gates, _only_card, _set_state, _start_item,
)
from tests.factory.test_handoff_engine_roles import prepare, start_engine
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
    """A work item of ``kind`` in Auto whose Plan suggests high effort on the saved harness or on the named
    alternative. With ``mode_first`` off, the user switches to Auto only once the next-agent ask is open."""
    await _own_picks(client, own, kind=kind)
    item_id, first = await _start_item(client, {**body, "pick": pick}, kind)
    if mode_first:
        await _set_mode(client, item_id, "auto")
    sign_off = _sign_off_ask(home, item_id, first, recommended_harness=recommended_harness or own["harness"],
                             recommended_effort="high")
    assert sign_off.auto is None
    assert (await _answer(client, sign_off, "sign_off")).status_code == 200
    successor, = _next_gates(home.db_uri, item_id)
    if not mode_first:
        await _set_mode(client, item_id, "auto")
    return item_id, successor.ask_id


def _log_page(home, item_id: str) -> str | None:
    """The Markdown of the work item's Auto decision log, or None when it has no log."""
    with read_transaction(db_uri=home.db_uri) as db:
        page = db.get(LibraryPageRow, findings_page_id(item_id))
        if page is None:
            return None
        head = db.exec(select(PageVersionRow).where(
            PageVersionRow.page_id == page.page_id, PageVersionRow.version == page.head_version,
        )).one()
        assert (page.writer_session_id, page.writer_flow_agent) == (None, None)
        return db.get(PageBlobRow, head.sha256).body.decode()


def _log(home, item_id: str) -> list[str]:
    """The lines of the work item's Auto decision log, newest first, or none when it has no log. The page asks
    the person nothing."""
    text = _log_page(home, item_id)
    if text is None:
        return []
    decisions = text.partition("\n## Decisions\n")[2].split("\n## ", 1)[0]
    assert read_needs_your_word(decisions) == []
    return [line.split(" · ", 1)[1] for line in decisions.splitlines() if line.startswith("**")]


def _log_pending(home, item_id: str) -> bool | None:
    """Whether the work item's Auto decision log still waits for its newest line's publish, or None with no log."""
    with read_transaction(db_uri=home.db_uri) as db:
        page = db.get(LibraryPageRow, findings_page_id(item_id))
        if page is None or db.exec(select(PageVersionRow.version).where(
            PageVersionRow.page_id == page.page_id, col(PageVersionRow.actor)["kind"].as_string() == "auto",
        ).limit(1)).first() is None:
            return None
        return page.pending_version is not None


@pytest.fixture
def mindshub_signed_in():
    """The desktop holds the person's MindsHub sign-in, so each role of their Anton turns calls MindsHub: the
    desktop's Anthropic default has no key, and a role with no key resolves to MindsHub."""
    runtime_credential.set_minds_credential("mdb_test-sign-in")
    yield
    runtime_credential.clear_minds_credential()


def _set_anton_holds_writes(monkeypatch, *, can: bool) -> None:
    monkeypatch.setattr(anton_settings, "asks_before_outside_writes", lambda: can)


@pytest.fixture
def anton_writes_ask(monkeypatch):
    """The installed Anton can hold a write outside Cowork, whichever build the tests run on, its check is taken to
    find each one, and questions are on, as Auto needs before it starts an Anton agent. As it ships, the check isn't
    (``WRITE_APPROVALS``)."""
    _set_anton_holds_writes(monkeypatch, can=True)
    monkeypatch.setattr(anton_settings, "WRITE_CHECK_FINDS_EVERY_WRITE", True)


def anton_on_own_key(home) -> None:
    """Save the person's own Anthropic key, so the roles of their Anton turns, on the desktop's Anthropic default,
    call Anthropic on that key and not MindsHub."""
    with Session(db_session.get_engine(home.db_uri)) as db:
        SettingService(db, LOCAL_SCOPE).upsert_setting("anthropic_api_key", "sk-ant-test-own-key")


#: The line Auto's start of ``_auto_next_ask``'s ask writes, which names Start work's suggestion.
STARTED_ANSWER = "Started Answer on Claude · MindsHub, high effort, as Plan suggested."


async def test_auto_starts_the_next_agent_on_the_picks_the_ask_opened_on(api, body, factory_home):
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home)
        card = _card(factory_home, ask_id)
        assert card.auto == AutoAnswer(decision="start")
        assert "auto_start_hold" not in card.model_dump()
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
        assert _log(factory_home, item_id) == ["Started Answer on Claude · MindsHub, high effort, as Plan suggested."]
        launched = await check(client, session_id=str(uuid4()), ask_id=ask_id, expected_opened_seq=card.opened_seq)
        assert launched.status_code == 200, launched.text


async def test_autos_start_that_its_go_refuses_gets_the_gates_reason(api, body, factory_home, monkeypatch):
    """The gate passes Auto's Start, and then the go's own record refuses it, as for an agent that could now write
    without asking. Auto's answer gets ``auto_declined``, the reason the gate names, and records nothing."""
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home)
        card = _card(factory_home, ask_id)

        def refuse(**_kwargs):
            raise AutoGoNeedsClick("the agent could write without asking")

        monkeypatch.setattr(handoff_answers, "record_go_in_transaction", refuse)
        declined = await _answer(client, card, "start", by_auto=True, pick=_opened_on(card))
        assert (declined.status_code, declined.json()) == (409, {"reason": "auto_declined"})
        with read_transaction(db_uri=factory_home.db_uri) as db:
            assert (db.get(AskRow, ask_id).state, _log(factory_home, item_id)) == ("open", [])


async def test_auto_explains_the_kind_row_when_both_agents_use_their_own_sign_in(api, body, factory_home):
    async with api as client:
        _, ask_id = await _auto_next_ask(client, body, factory_home, pick=PICK, own=OWN_SIGN_IN)
        card = _card(factory_home, ask_id)
        assert card.proposal.work_kind == "general"
        assert card.auto is None
        assert card.model_dump()["auto_start_hold"] == "kind_own_login"
        assert "auto_start_hold_personal_row" not in card.model_dump()
        declined = await _answer(client, card, "start", by_auto=True, pick=_opened_on(card))
        assert (declined.status_code, declined.json()) == (409, {"reason": "auto_declined"})


@pytest.mark.parametrize(("override", "personal_link"), [
    (OWN_CODEX_TAB, None),
    ({**OWN_CODEX_ENGINE, "model": "limited", "effort": "xhigh"}, True),
], ids=["usable project row", "skipped project row"])
async def test_held_starts_point_settings_at_the_effective_kind_row(
    api, body, factory_home, monkeypatch, override, personal_link,
):
    # The Codex model no longer offers the effort saved in its override.
    levels = SimpleNamespace(ids=["limited"], efforts={"limited": {"efforts": ["low", "high"]}})
    monkeypatch.setattr("cowork.factory.kind_of_work.cached_minds_models", lambda url, *, api_key: levels)
    with write_transaction(db_uri=factory_home.db_uri) as db:
        db.add(KindOfWorkRow(
            id=str(uuid4()), owner_user_id=OWNER, project_id=body["project_id"], work_kind="feature", **override,
        ))
    async with api as client:
        _, ask_id = await _auto_next_ask(client, body, factory_home, own=OWN_SIGN_IN, kind="feature")
        card = _card(factory_home, ask_id)
        assert (card.proposal.harness, card.proposal.launch_mode) == ("claude_code", "mindshub")
        assert card.auto is None and card.auto_start_hold == "kind_own_login"
        assert card.model_dump().get("auto_start_hold_personal_row") is personal_link
        with read_transaction(db_uri=factory_home.db_uri) as db:
            stored = db.get(AskRow, ask_id).start_opening
            assert stored["prefill"]["personal_row_behind_override"] is bool(personal_link)
            # The original public StartPrefill contract strips the private storage metadata.
            public_opening = StartPrefill.model_validate(stored).model_dump()
            assert "personal_row_behind_override" not in public_opening["prefill"]
            assert "kind_pick" not in public_opening["prefill"]
            assert stored["prefill"]["kind_pick"]["harness"] == ("claude_code" if personal_link else "codex_tab")
        # Make the skipped Codex override usable, or remove the usable override. Each old target stays put.
        path = f"{FACTORY_KIND_OF_WORK_PATH}/feature"
        params = {"project_id": body["project_id"]}
        if personal_link:
            saved = await client.put(path, headers=START, params=params, json={**override, "effort": "low"})
            assert saved.status_code == 200, saved.text
        else:
            removed = await client.delete(path, headers=START, params=params)
            assert removed.status_code == 204, removed.text
        get_ask_broker(db_uri=factory_home.db_uri).recover()
        recovered = _card(factory_home, ask_id)
        assert (recovered.auto, recovered.auto_start_hold) == (None, "kind_own_login")
        assert recovered.model_dump().get("auto_start_hold_personal_row") is personal_link
        refused = await _branch_start(client, recovered, pick=_opened_on(recovered), by_auto=True)
        assert (refused.status_code, refused.json()) == (409, {"error": "auto_declined"})


async def test_old_held_start_resolves_its_scope_from_current_rows(api, body, factory_home):
    async with api as client:
        _, ask_id = await _auto_next_ask(client, body, factory_home, own=OWN_SIGN_IN, pick=PICK)
        with write_transaction(db_uri=factory_home.db_uri) as db:
            ask = db.get(AskRow, ask_id)
            ask.start_opening = StartPrefill.model_validate(ask.start_opening).model_dump(mode="json")
            db.add(KindOfWorkRow(
                id=str(uuid4()), owner_user_id=OWNER, project_id=body["project_id"], work_kind="general",
                **{**OWN_CODEX_ENGINE, "effort": "unsupported"},
            ))
        held = _card(factory_home, ask_id)
        assert (held.auto_start_hold, held.auto_start_hold_personal_row) == ("kind_own_login", True)


#: Each row is one way the ask of ``_auto_next_ask`` could stand instead, and whether Auto still starts it.
#: Before Auto's allow-list existed every one of these waited on the user's click.
NEXT_ASK_CASES: list[tuple[str, Any, bool]] = [
    ("as the hand-off opened it", None, True),
    ("the work item is in Manual", _item(mode="manual"), False),
    ("the work item is done", _item(state="done"), False),
    ("the next agent runs on the user's own Claude sign-in", _proposal(launch_mode="own_login"), False),
    ("the next agent runs in a Codex tab", _proposal(harness="codex_tab", launch_mode=None, model=None, effort="high"), False),
    ("the next agent runs on Codex · MindsHub", _proposal(harness="codex_engine", launch_mode=None, model=None, effort=None), True),
    ("the next agent runs on Anton, whose write approval holds every write",
     _proposal(harness="anton", launch_mode=None, model=None, effort=None), True),
    ("the person's own picks for the agent run on their Claude sign-in", _own(launch_mode="own_login"), False),
    ("the person's own picks for the agent run in a Codex tab", _own(harness="codex_tab", launch_mode=None), False),
    ("the start failed and its ask opened again", _row(launch_failure_reason="spawn_failed"), False),
    ("the person changed the work item's repositories while the ask waited",
     _row(launch_failure_reason="repositories_changed"), True),
    ("the person changed the work item's kind of work while the ask waited",
     _row(launch_failure_reason="work_kind_changed"), True),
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
    anton_writes_ask, mindshub_signed_in, api, body, factory_home, case, change, starts,
):
    async with api as client:
        _, ask_id = await _auto_next_ask(client, body, factory_home)
        if change is not None:
            _edit(factory_home, ask_id, change)
        assert (_offer(factory_home, ask_id) == AutoAnswer(decision="start")) is starts


@pytest.mark.parametrize("own", [OWN_SIGN_IN, OWN_CODEX_TAB], ids=["personal Claude", "personal Codex"])
async def test_no_suggestion_moves_an_auto_start_onto_mindshub(api, body, factory_home, own):
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home, own=own, recommended_harness="claude_code")
        card = _card(factory_home, ask_id)
        opened = _opened_on(card)
        assert (opened["harness"], opened["launch_mode"], card.proposal.suggested_by) == ("claude_code", "mindshub", "start_work")
        assert card.auto is None
        assert card.model_dump()["auto_start_hold"] == "kind_own_login"
        declined = await _answer(client, card, "start", by_auto=True, pick=opened)
        assert (declined.status_code, declined.json()) == (409, {"reason": "auto_declined"})
        with read_transaction(db_uri=factory_home.db_uri) as db:
            row = db.get(AskRow, ask_id)
            assert (row.state, row.decision, row.go_by) == ("open", None, None)
        assert (await _answer(client, card, "start", pick=opened)).status_code == 200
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


async def test_a_waiting_ask_that_the_persons_repositories_change_opens_again_stays_autos(
    api, body, factory_home, add_work_item_project_resources,
):
    """Auto has not sent its Start yet, and the person picks the work item's repositories again on its page, which
    opens the ask again. No start failed and the person ended nothing, so Auto still offers the start."""
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home)
        card = _card(factory_home, ask_id)
        assert card.auto == AutoAnswer(decision="start")
        await _repositories_changed(client, factory_home, item_id, ask_id, card, add_work_item_project_resources)
        again = _card(factory_home, ask_id)
        assert (again.opened_seq > card.opened_seq, again.launch_failure_reason) == (True, "repositories_changed")
        assert again.auto == AutoAnswer(decision="start")


async def test_a_carried_mindshub_start_still_needs_a_click_after_a_retry_and_repository_change(
    api, body, factory_home, add_work_item_project_resources,
):
    async with api as client:
        await _own_picks(client, OWN_SIGN_IN)
        item_id, first = await _start_item(client, {**body, "pick": MINDSHUB}, "general")
        await _set_mode(client, item_id, "auto")
        signed = await _answer(client, _sign_off_ask(factory_home, item_id, first), "sign_off")
        assert signed.status_code == 200, signed.text
        card, = _next_gates(factory_home.db_uri, item_id)
        opened = _opened_on(card)
        assert (opened["launch_mode"], card.auto, card.auto_start_hold) == ("mindshub", None, "kind_own_login")
        assert (await _answer(client, card, "start", pick=opened)).status_code == 200
        attempt = str(uuid4())
        checked = await check(client, session_id=attempt, ask_id=card.ask_id, expected_opened_seq=card.opened_seq)
        assert checked.status_code == 200, checked.text
        fail_launch(db_uri=factory_home.db_uri, session_id=attempt, reason="spawn_failed", ask_id=card.ask_id,
                    expected_opened_seq=card.opened_seq)
        retry = _card(factory_home, card.ask_id)
        assert (retry.launch_failure_reason, retry.auto, retry.auto_start_hold) == ("spawn_failed", None, "kind_own_login")
        declined = await _answer(client, retry, "start", by_auto=True, pick=opened)
        assert (declined.status_code, declined.json()) == (409, {"reason": "auto_declined"})
        # A repository edit makes an ordinary hand-off eligible again. Keep the original kind's hold.
        await _repositories_changed(client, factory_home, item_id, card.ask_id, retry, add_work_item_project_resources)
        edited = _card(factory_home, card.ask_id)
        assert edited.launch_failure_reason == "repositories_changed"
        assert (_opened_on(edited), edited.auto, edited.auto_start_hold) == (opened, None, "kind_own_login")
        declined = await _answer(client, edited, "start", by_auto=True, pick=opened)
        assert (declined.status_code, declined.json()) == (409, {"reason": "auto_declined"})
        assert _log(factory_home, item_id) == []


async def test_a_kind_edit_rechecks_the_new_rows_payer_on_the_original_launch(api, body, factory_home):
    async with api as client:
        item_id, ask_id = await _auto_next_ask_on_a_picked_kind(client, body, factory_home)
        card = _card(factory_home, ask_id)
        assert card.auto == AutoAnswer(decision="start")
        await _kind_changed(client, factory_home, item_id, ask_id, card, None)
        edited = _card(factory_home, ask_id)
        assert (edited.proposal.flow_agent, edited.proposal.launch_mode) == ("build", "mindshub")
        assert (edited.auto, edited.auto_start_hold) == (None, "kind_own_login")
        declined = await _branch_start(client, edited, by_auto=True, pick=_opened_on(edited))
        assert (declined.status_code, declined.json()) == (409, {"error": "auto_declined"})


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
        assert "auto_start_hold" not in card.model_dump()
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
    """The same open sign-off, as each agent's: Auto gives Your sign-off for the three writers alone, Review's with
    no high finding open."""
    async with api as client:
        item_id, first = await _start_item(client, {**body, "pick": MINDSHUB}, "general")
        await _set_mode(client, item_id, "auto")
        sign_off = _sign_off_ask(factory_home, item_id, first)
        _edit(factory_home, sign_off.ask_id, _handoff(flow_agent=flow_agent, open_high_findings=0))
        assert (_offer(factory_home, sign_off.ask_id) == AutoAnswer(decision="sign_off")) is signs


@pytest.mark.parametrize(("open_high", "signs"), [(0, True), (1, False), (None, False)])
async def test_auto_signs_off_review_only_with_no_high_finding_open(
    api, body, factory_home, tmp_path, open_high, signs,
):
    """Review's report through its own ``step_done``. With a high finding open the person answers, and so they do on
    a sign-off stored with no count, as a sidecar from before the count stored it."""
    async with api as client:
        bench = Bench(web=client, db_uri=factory_home.db_uri, project_id=body["project_id"], folder=tmp_path)
        review = plant(bench, kind="feature", flow_agent="review", asker="claude_mindshub")
        await _set_mode(client, review.item_id, "auto")
        receipt = step_done(session_id=review.session_id, scope=review.scope, args=StepDoneInput(
            agent_step="sign_off", summary="Reviewed.", open_high_findings=open_high or 0,
        ))
        if open_high is None:
            _edit(factory_home, receipt["gate_ask_id"], _handoff(open_high_findings=None))
        card = _card(factory_home, receipt["gate_ask_id"])
        assert card.handoff.open_high_findings == open_high
        assert card.auto == (AutoAnswer(decision="sign_off") if signs else None)
        by_auto = await _answer(client, card, "sign_off", by_auto=True)
        assert by_auto.status_code == (200 if signs else 409), by_auto.text
        if not signs:
            assert by_auto.json() == {"reason": "auto_declined"}
            assert (await _answer(client, card, "sign_off")).status_code == 200


async def test_auto_refuses_a_review_sign_off_that_leaves_out_the_count(api, body, factory_home, tmp_path):
    async with api as client:
        bench = Bench(web=client, db_uri=factory_home.db_uri, project_id=body["project_id"], folder=tmp_path)
        review = plant(bench, kind="feature", flow_agent="review", asker="claude_mindshub")
        await _set_mode(client, review.item_id, "auto")
        report = StepDoneInput(agent_step="sign_off", summary="Reviewed.")
        with pytest.raises(HandoffError) as refused:
            step_done(session_id=review.session_id, scope=review.scope, args=report)
        assert str(refused.value) == "invalid_argument" and "open_high_findings" in refused.value.hint
        # The step alone is progress, not a report, and the same report with its count opens the sign-off.
        step_done(session_id=review.session_id, scope=review.scope, args=StepDoneInput(agent_step="sign_off"))
        sent = report.model_copy(update={"open_high_findings": 0})
        assert step_done(session_id=review.session_id, scope=review.scope, args=sent)["gate_ask_id"]


async def test_only_reviews_sign_off_carries_the_count(api, body, factory_home, tmp_path):
    async with api as client:
        bench = Bench(web=client, db_uri=factory_home.db_uri, project_id=body["project_id"], folder=tmp_path)
        for agent, step in (("build", "sign_off"), ("review", "fix_plan")):
            planted = plant(bench, kind="feature", flow_agent=agent, asker="claude_mindshub")
            with pytest.raises(HandoffError) as refused:
                step_done(session_id=planted.session_id, scope=planted.scope,
                          args=StepDoneInput(agent_step=step, summary="Done.", open_high_findings=0))
            assert "only with Review's sign-off" in refused.value.hint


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
    broken = "first\n\n## Decisions\n\n## Needs your word\n\n- [q1] Approve the deploy?"
    for line in (broken, "second"):
        with write_transaction(db_uri=factory_home.db_uri) as db:
            page_id = append_auto_decision(
                session=db, item=item, line=line, summary=line, at=datetime.now(UTC),
            )
        publish_pending_page(db_uri=factory_home.db_uri, page_id=page_id)
    one_line = "first ## Decisions ## Needs your word - [q1] Approve the deploy?"
    assert _log(factory_home, item_id) == ["second", one_line]
    assert _log_page(factory_home, item_id).count("\n## Decisions\n") == 1
    with read_transaction(db_uri=factory_home.db_uri) as db:
        summaries = db.exec(select(PageVersionRow.summary).where(
            PageVersionRow.page_id == page_id, col(PageVersionRow.actor)["kind"].as_string() == "auto",
        ).order_by(PageVersionRow.version)).all()
    assert summaries == [one_line, "second"]


@pytest.fixture
def new_york_time():
    """The server's local time is New York's, five hours behind UTC in December."""
    before = os.environ.get("TZ")
    os.environ["TZ"] = "America/New_York"
    time.tzset()
    yield
    if before is None:
        os.environ.pop("TZ")
    else:
        os.environ["TZ"] = before
    time.tzset()


def _logged(home, item, *, line: str, at: datetime) -> str:
    """Add an Auto decision and publish the shared document."""
    with write_transaction(db_uri=home.db_uri) as db:
        page_id = append_auto_decision(session=db, item=item, line=line, summary=line, at=at)
    publish_pending_page(db_uri=home.db_uri, page_id=page_id)
    return page_id


@pytest.mark.parametrize("heading_edited", [False, True],
                         ids=["the heading the log wrote", "a heading the person edited"])
async def test_the_shared_document_dates_auto_decisions_in_local_time_and_keeps_its_heading(
    new_york_time, api, body, factory_home, heading_edited,
):
    """Auto adds its dated decisions to the same document and respects the user's edited heading."""
    async with api as client:
        item_id, _ = await _start_item(client, {**body, "pick": MINDSHUB}, "general")
    item = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=item_id)
    page_id = _logged(factory_home, item, line="first",
                      at=datetime(2026, 12, 15, 3, 30, tzinfo=UTC))
    heading = _log_page(factory_home, item_id).splitlines()[0]
    if heading_edited:
        original = heading
        heading = "# Decisions on the login fix"
        with read_transaction(db_uri=factory_home.db_uri) as db:
            base = db.get(LibraryPageRow, page_id).head_version
        edited = _log_page(factory_home, item_id).replace(original, heading, 1)
        save_page_version(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=page_id, base_version=base,
                          markdown=edited, summary="Rename the heading", save_id=str(uuid4()))
    _logged(factory_home, item, line="second",
            at=datetime(2026, 12, 15, 4, 0, tzinfo=UTC))
    text = _log_page(factory_home, item_id)
    assert text.splitlines()[0] == heading
    assert [line for line in text.splitlines() if line.startswith("**")] == [
        "**2026-12-14 23:00** · second", "**2026-12-14 22:30** · first",
    ]
    with read_transaction(db_uri=factory_home.db_uri) as db:
        assert db.get(LibraryPageRow, page_id).title == f"Findings · {item.title}"


#: Each value an agent or the person wrote, and how a line on the log's page shows it: as a code span, inside which
#: no Markdown, link or address reads as one.
LOGGED_VALUES: list[tuple[str, str, str]] = [
    ("a URL", "see https://example.com/fix", "`see https://example.com/fix`"),
    ("an email address", "ask ops@example.com", "`ask ops@example.com`"),
    ("emphasis and a link", "**now** [here](https://example.com)", "`**now** [here](https://example.com)`"),
    ("a backtick inside", "run `ls` first", "``run `ls` first``"),
    ("backticks at its ends", "`ls`", "`` `ls` ``"),
    ("nothing", "", ""),
]


@pytest.mark.parametrize(("text", "shown"), [case[1:] for case in LOGGED_VALUES],
                         ids=[case[0] for case in LOGGED_VALUES])
def test_a_logged_value_is_a_code_span_that_the_page_shows_as_written(text, shown):
    assert auto_log_value(text=text, markdown=True) == shown
    # The version's summary is text already.
    assert auto_log_value(text=text, markdown=False) == text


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


#: The Code Project modes that let an agent write. Build, which writes code, builds in Ask for approval on Codex ·
#: MindsHub in each of them.
WRITING_MODES = {
    "Ask for approval": PermissionMode.supervised,
    "Approve for me": PermissionMode.workspace,
    "Full access": PermissionMode.full_access,
}


@pytest.mark.parametrize("project_mode", list(PermissionMode), ids=lambda mode: mode.value)
async def test_auto_starts_a_writer_on_codex_mindshub_whatever_its_projects_mode(
    api, body, factory_home, tmp_path, add_work_item_project_resources, project_mode,
):
    _repository(tmp_path, add_work_item_project_resources)
    set_project_mode(factory_home, body["project_id"], project_mode)
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home, own=OWN_CODEX_ENGINE, kind="feature")
        card = _card(factory_home, ask_id)
        assert (card.proposal.flow_agent, card.proposal.harness) == ("build", "codex_engine")
        assert card.permission == EnginePermission(engine_mode=project_mode, skips_asks=False)
        assert "auto_start_hold" not in card.model_dump()
        assert card.auto == AutoAnswer(decision="start")
        pick = {**_opened_on(card), "engine_permission_mode": project_mode.value}
        answered = await _branch_start(client, card, pick=pick, by_auto=True)
        assert answered.status_code == 200, answered.text
        with read_transaction(db_uri=factory_home.db_uri) as db:
            row = db.get(AskRow, ask_id)
            assert (row.go_by, row.answered_in, row.go_pick["ask_first"]) == ("auto", "auto", True)
        assert _log(factory_home, item_id) == ["Started Build on Codex · MindsHub, high effort, as Plan suggested."]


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
STARTED_ANSWER_ON_ANTON = "Started Answer on Anton, high effort, as Plan suggested."
#: The line Auto's start of Build on Anton writes, after Start work suggested high effort.
STARTED_BUILD_ON_ANTON = "Started Build on Anton, high effort, as Plan suggested."

#: Auto's start of an Answer whose ask opened on Anton, as the window sends it, and each change to it that Auto
#: never sends: the change to the pick, the fields the body adds, and whether the route takes the start.
ANTON_STARTS: list[tuple[str, dict[str, Any], dict[str, Any], bool]] = [
    ("on the picks and the line the ask opened on", {}, {}, True),
    ("on another model", {"model": "claude-opus-5-5"}, {}, False),
    ("with another start line", {}, {"start_line": "Do something else."}, False),
]


@pytest.mark.parametrize(("case", "pick_change", "fields", "takes"), ANTON_STARTS, ids=[case for case, *_ in ANTON_STARTS])
async def test_autos_anton_start_after_a_hand_off_on_claude_mindshub(
    anton_go, anton_writes_ask, mindshub_signed_in, api, body, factory_home, case, pick_change, fields, takes,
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
    anton_go, anton_writes_ask, mindshub_signed_in, api, body, factory_home, starts, start_work_on,
):
    """A General Plan on Anton uses the shipped row. A Claude Plan can explicitly recommend Anton instead.
    Both leave Answer eligible for Auto on MindsHub."""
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
        suggestion = {} if start_work_on == "anton" else {
            "recommended_harness": "anton", "recommended_model": starts["model"], "recommended_effort": starts["effort"],
        }
        sign_off = _sign_off_ask(factory_home, item_id, first, **suggestion)
        assert sign_off.auto is None
        assert (await _answer(client, sign_off, "sign_off")).status_code == 200
        card, = _next_gates(factory_home.db_uri, item_id)
        opened = _opened_on(card)
        assert opened == {"harness": "anton", "launch_mode": None, "model": "claude-sonnet-5-5", "effort": "medium",
                          "ultracode": False}
        assert card.auto == AutoAnswer(decision="start")
        started = await _answer(client, card, "start", by_auto=True, pick=opened)
        assert started.status_code == 200, started.text
        suffix = ", as Plan suggested" if suggestion else ""
        assert _log(factory_home, item_id) == [f"Started Answer on Anton, `claude-sonnet-5-5`, medium effort{suffix}."]
        answer = await _launch_on_anton(client, item_id=item_id, ask_id=card.ask_id, flow_agent="answer")
    assert anton_go[-1] == answer
    record = read_session_record(db_uri=factory_home.db_uri, session_id=answer)
    assert (record.flow_agent, record.launch.took) == ("answer", "auto_mode")


class WriteApprovalCase(NamedTuple):
    """Whether the installed Anton can hold a write outside Cowork, whether the server has questions on, the server's
    own ANTON_WRITE_APPROVAL and ANTON_WRITE_APPROVAL_UNCHECKED, and whether Anton's check is taken to find every
    write; then what the next-agent card carries (None for an Anton that can't hold one), and whether Auto starts an
    Anton agent."""

    case: str
    can_hold: bool
    questions_on: bool
    server_setting: tuple[str, str]
    finds_every_write: bool
    shown: AntonWriteApproval | None
    starts: bool


#: A Factory agent asks before a write outside Cowork whatever the server's own setting says. Auto leaves an Anton
#: start to the person where Anton's check may miss one, as it ships, where Anton can't hold one, and where the server
#: can't ask.
WRITE_APPROVALS: list[WriteApprovalCase] = [
    WriteApprovalCase("the server's own setting is off", True, True, ("false", "all"), True,
                      AntonWriteApproval(on=True, unchecked="all"), True),
    WriteApprovalCase("the server's own setting lets some writes run", True, True, ("true", "own"), True,
                      AntonWriteApproval(on=True, unchecked="all"), True),
    WriteApprovalCase("as it ships", True, True, ("true", "all"), anton_settings.WRITE_CHECK_FINDS_EVERY_WRITE,
                      AntonWriteApproval(on=True, unchecked=None), False),
    WriteApprovalCase("questions are off", True, False, ("true", "all"), True,
                      AntonWriteApproval(on=False, unchecked="all"), False),
    WriteApprovalCase("Anton can't hold a write outside Cowork", False, True, ("true", "all"), True, None, False),
]


def _set_write_approval(monkeypatch, case: WriteApprovalCase) -> None:
    _set_anton_holds_writes(monkeypatch, can=case.can_hold)
    monkeypatch.setattr(anton_settings, "WRITE_CHECK_FINDS_EVERY_WRITE", case.finds_every_write)
    monkeypatch.setattr(get_app_settings(), "ask_user_enabled", case.questions_on)
    monkeypatch.setenv("ANTON_WRITE_APPROVAL", case.server_setting[0])
    monkeypatch.setenv("ANTON_WRITE_APPROVAL_UNCHECKED", case.server_setting[1])


@pytest.mark.parametrize("case", WRITE_APPROVALS, ids=[case.case for case in WRITE_APPROVALS])
async def test_auto_starts_an_anton_writer_only_where_each_write_outside_cowork_asks(
    anton_go, mindshub_signed_in, api, body, factory_home, tmp_path, add_work_item_project_resources, monkeypatch,
    case,
):
    """Build, which writes code, opens on the person's own Anton picks. Auto starts it only where Anton is known to
    hold each write outside Cowork and the server can ask, as it starts a Codex · MindsHub writer only while its writes ask. The card
    carries both. Otherwise the route refuses Auto's start, makes no branch and writes no line, and the person's click
    is recorded."""
    checkout = _repository(tmp_path, add_work_item_project_resources)
    _set_write_approval(monkeypatch, case)
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home, own=OWN_ANTON, kind="feature")
        card = _card(factory_home, ask_id)
        assert (card.proposal.flow_agent, card.proposal.harness) == ("build", "anton")
        assert card.anton_write_approval == case.shown
        assert (card.auto == AutoAnswer(decision="start")) is case.starts
        answered = await _branch_start(client, card, pick=_opened_on(card), by_auto=True)
        if case.starts:
            assert answered.status_code == 200, answered.text
            with read_transaction(db_uri=factory_home.db_uri) as db:
                assert (db.get(AskRow, ask_id).go_by, db.get(AskRow, ask_id).answered_in) == ("auto", "auto")
            assert _log(factory_home, item_id) == [STARTED_BUILD_ON_ANTON]
            return
        assert (answered.status_code, answered.json()) == (409, {"error": "auto_declined"})
        assert git(checkout, "branch", "--list", "work-item-fixture") == ""
        assert _log(factory_home, item_id) == []
        assert (await _branch_start(client, card, pick=_opened_on(card))).status_code == 200


@pytest.mark.parametrize("case", WRITE_APPROVALS, ids=[case.case for case in WRITE_APPROVALS])
async def test_auto_starts_answer_on_anton_only_where_each_write_outside_cowork_asks(
    mindshub_signed_in, api, body, factory_home, monkeypatch, case,
):
    """Answer writes no code, but an Anton cell can still change something outside Cowork, so Auto starts Answer on
    Anton only where it starts Build. Otherwise the route refuses Auto's start and writes no line, and the person's
    click is recorded."""
    _set_write_approval(monkeypatch, case)
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home, own=OWN_ANTON)
        card = _card(factory_home, ask_id)
        assert (card.proposal.flow_agent, card.proposal.harness) == ("answer", "anton")
        assert card.anton_write_approval == case.shown
        assert (card.auto == AutoAnswer(decision="start")) is case.starts
        answered = await _answer(client, card, "start", by_auto=True, pick=_opened_on(card))
        if case.starts:
            assert answered.status_code == 200, answered.text
            assert _log(factory_home, item_id) == [STARTED_ANSWER_ON_ANTON]
            return
        assert (answered.status_code, answered.json()) == (409, {"reason": "auto_declined"})
        assert _log(factory_home, item_id) == []
        assert (await _answer(client, card, "start", pick=_opened_on(card))).status_code == 200


async def test_autos_approval_of_an_anton_builds_plan_names_its_effort_and_no_ultracode(
    anton_go, mindshub_signed_in, api, body, factory_home, tmp_path, add_work_item_project_resources, monkeypatch,
):
    """Auto starts Build on the person's Anton on MindsHub, where each write outside Cowork asks, and
    Build splits its plan. Auto approves the plan, and its log line names the high effort Build launched at and no
    Ultracode, which only Claude Code takes, though Build's launch records Ultracode off."""
    _repository(tmp_path, add_work_item_project_resources)
    _set_write_approval(monkeypatch, WRITE_APPROVALS[0])
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home, own=OWN_ANTON, kind="feature")
        card = _card(factory_home, ask_id)
        assert (card.proposal.flow_agent, card.auto) == ("build", AutoAnswer(decision="start"))
        started = await _branch_start(client, card, pick=_opened_on(card), by_auto=True)
        assert started.status_code == 200, started.text
        build = str(uuid4())
        assert (await prepare(client, card, build)).status_code == 200
        launched = await client.post(GO_CHECK_PATH, headers=DESKTOP,
                                     json=test_anton_launch._go({"proposal_ask_id": ask_id}, build))
        assert launched.status_code == 200, launched.text
        part =ProposedPart(label="Retry", behavior="The sync job retries once.", low_hours=1, high_hours=2,
                            repository_ids=[])
        plan = _card(factory_home, _agent_done(factory_home, build, agent_step="plan", summary="Patch the retry.",
                                               parts=[part]).ask_id)
        assert (plan.kind, plan.harness, plan.auto) == (
            "plan_review", "anton", AutoAnswer(decision="approve_review_edits"),
        )
        approved = await _send_auto(client, plan)
        assert approved.status_code == 200, approved.text
    with read_transaction(db_uri=factory_home.db_uri) as db:
        assert SessionLaunchingData.model_validate(
            last_launch_state_in_transaction(session=db, session_id=build)[0].data,
        ).ultracode is False
    assert _log(factory_home, item_id) == ["Approved Build's plan, for a build at high effort.", STARTED_BUILD_ON_ANTON]


async def test_one_snapshot_reads_where_the_persons_anton_runs_once(
    anton_writes_ask, mindshub_signed_in, api, body, factory_home, monkeypatch,
):
    """Answer's ask opens on the person's own Anton picks, so Auto weighs where their Anton runs for the picks the
    ask opened on and for their own. One snapshot reads it once."""
    async with api as client:
        _, ask_id = await _auto_next_ask(client, body, factory_home, own=OWN_ANTON)
    reads: list[bool | None] = []

    def counted(*, session: Session) -> bool | None:
        reads.append(read_anton_on_mindshub(session=session))
        return reads[-1]

    monkeypatch.setattr(snapshot, "read_anton_on_mindshub", counted)
    assert _card(factory_home, ask_id).auto == AutoAnswer(decision="start")
    assert reads == [True]


async def test_where_the_persons_anton_runs_unread_leaves_its_start_to_the_person(
    anton_writes_ask, mindshub_signed_in, api, body, factory_home, monkeypatch, caplog,
):
    """The person's settings can't be read, such as for a stored secret the server's key doesn't open. The
    snapshot still serves the Inbox, Auto offers no start on Anton, and the route refuses one marked ``by_auto``.
    The person's own click starts it."""
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home, own=OWN_ANTON)

        def unreadable(*, session: Session) -> bool:
            raise UnopenableSettingError(key="anthropic_api_key")

        monkeypatch.setattr(suggested_picks, "anton_on_mindshub", unreadable)
        with caplog.at_level(logging.WARNING, logger="cowork.factory.suggested_picks"):
            card = _card(factory_home, ask_id)
        assert (card.auto, card.auto_start_hold, card.auto_start_hold_personal_row) == (None, None, False)
        assert [record.levelno for record in caplog.records if record.name == "cowork.factory.suggested_picks"] == [
            logging.WARNING,
        ]
        declined = await _answer(client, card, "start", by_auto=True, pick=_opened_on(card))
        assert (declined.status_code, declined.json()) == (409, {"reason": "auto_declined"})
        assert _log(factory_home, item_id) == []


#: Where Anton runs in the hand-off Auto would start: the next agent, or the agent that hands off.
ANTON_AGENTS = ["Anton runs the next agent", "Anton runs the agent that hands off"]


@pytest.mark.parametrize("on_own_key", [False, True], ids=["the person's Anton on MindsHub",
                                                           "the person's Anton on their own provider key"])
@pytest.mark.parametrize("anton_agent", ANTON_AGENTS)
async def test_auto_starts_at_an_anton_hand_off_only_while_the_persons_anton_runs_on_mindshub(
    anton_go, anton_writes_ask, mindshub_signed_in, api, body, factory_home, starts, anton_agent, on_own_key,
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
            sign_off = _sign_off_ask(factory_home, item_id, first, recommended_harness="claude_code",
                                     recommended_effort="high")
            assert (await _answer(client, sign_off, "sign_off")).status_code == 200
            successor, = _next_gates(factory_home.db_uri, item_id)
            ask_id = successor.ask_id
            started = STARTED_ANSWER
        card = _card(factory_home, ask_id)
        opened = _opened_on(card)
        assert opened["harness"] == ("anton" if anton_agent == ANTON_AGENTS[0] else "claude_code")
        assert (card.auto == AutoAnswer(decision="start")) is not on_own_key
        expected_hold = "kind_anton_outside_mindshub" if on_own_key and anton_agent == ANTON_AGENTS[0] else None
        assert card.auto_start_hold == expected_hold
        answered = await _answer(client, card, "start", by_auto=True, pick=opened)
        if not on_own_key:
            assert answered.status_code == 200, answered.text
            assert _log(factory_home, item_id) == [started]
            return
        assert (answered.status_code, answered.json()) == (409, {"reason": "auto_declined"})
        assert _log(factory_home, item_id) == []
        assert (await _answer(client, card, "start", pick=opened)).status_code == 200


async def test_open_anton_hand_off_explains_the_current_keyless_provider(
    anton_writes_ask, mindshub_signed_in, api, body, factory_home,
):
    async with api as client:
        _, ask_id = await _auto_next_ask(client, body, factory_home, own=OWN_ANTON)
        first = _card(factory_home, ask_id)
        assert (first.auto, first.auto_start_hold) == (AutoAnswer(decision="start"), None)
        with Session(db_session.get_engine(factory_home.db_uri)) as db:
            SettingService(db, LOCAL_SCOPE).save_all({
                "openai_base_url": "http://127.0.0.1:1234/v1", "planning_provider": "openai_compatible",
            })
        held = _card(factory_home, ask_id)
        assert (held.opened_seq, held.auto, held.auto_start_hold) == (first.opened_seq, None, "kind_anton_outside_mindshub")
        refused = await _answer(client, held, "start", by_auto=True, pick=_opened_on(held))
        assert (refused.status_code, refused.json()) == (409, {"reason": "auto_declined"})


def _questions_off(home, item_id: str, ask_id: str, monkeypatch) -> None:
    monkeypatch.setattr(get_app_settings(), "ask_user_enabled", False)


def _anton_cant_hold_writes(home, item_id: str, ask_id: str, monkeypatch) -> None:
    _set_anton_holds_writes(monkeypatch, can=False)


def _onto_own_key(home, item_id: str, ask_id: str, monkeypatch) -> None:
    anton_on_own_key(home)


def _go_stored_on_claude_sign_in(home, item_id: str, ask_id: str, monkeypatch) -> None:
    """Store Auto's go on Claude · your sign-in, a go ``record_go`` never records, as another way of storing it
    would leave it."""
    with write_transaction(db_uri=home.db_uri) as db:
        row = db.get(AskRow, ask_id)
        row.go_pick = {**row.go_pick, "launch_mode": "own_login"}
        db.add(row)


class GoChange(NamedTuple):
    """A change after Auto recorded its go and before the go launched: the kind of work, the person's own picks for
    it, the agent Auto started, the change, the harness the go check launches, its refusal, and the reason the ask
    opens again with."""

    case: str
    kind: str
    own: dict[str, Any]
    flow_agent: str
    change: Any
    harness: str
    refusal: str
    reason: str
    suggested_harness: str | None = None


#: The go check refuses Build or Answer once a write outside Cowork can no longer ask. It also refuses
#: a go on a personal sign-in or key, whether the kind row or a suggestion picked the harness.
CHANGED_BEFORE_LAUNCH: list[GoChange] = [
    GoChange("questions turned off before Build launched", "feature", OWN_ANTON, "build",
             _questions_off, "anton", "go_auto_skips_asks", "permission_changed"),
    GoChange("questions turned off before Answer launched", "general", OWN_ANTON, "answer",
             _questions_off, "anton", "go_auto_skips_asks", "permission_changed"),
    GoChange("Anton came to be one that can't hold a write before Build launched", "feature", OWN_ANTON, "build",
             _anton_cant_hold_writes, "anton", "go_auto_skips_asks", "permission_changed"),
    GoChange("Anton moved onto the person's own key before Answer launched", "general", OWN_ANTON, "answer",
             _onto_own_key, "anton", "go_auto_own_login", "own_login_changed"),
    GoChange("suggested Anton moved outside MindsHub before Answer launched", "general", OWN_MINDSHUB, "answer",
             _onto_own_key, "anton", "go_auto_own_login", "own_login_changed", "anton"),
    GoChange("Auto's go is stored on Claude · your sign-in", "general", OWN_MINDSHUB, "answer",
             _go_stored_on_claude_sign_in, "claude_code", "go_auto_own_login", "own_login_changed"),
]
#: The words Auto's log gives each reason the ask opens again with.
REOPENED_BECAUSE = {
    "permission_changed": "its permission settings changed",
    "own_login_changed": "its harness now runs on your own sign-in or key",
}


@pytest.mark.parametrize("go_change", CHANGED_BEFORE_LAUNCH, ids=[change.case for change in CHANGED_BEFORE_LAUNCH])
async def test_autos_go_opens_again_when_its_harness_or_write_approval_changes_before_it_launches(
    anton_go, anton_writes_ask, mindshub_signed_in, api, body, factory_home, tmp_path, add_work_item_project_resources, monkeypatch,
    go_change,
):
    """The go check reads again whether Auto's go runs on MindsHub and whether an Anton agent asks before each write
    outside Cowork. A go Auto recorded that no longer stands is refused, its ask opens again for the person's own
    Start with the reason, and Auto's log says the agent did not start, and why."""
    if go_change.flow_agent == "build":
        _repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home, own=go_change.own, kind=go_change.kind,
                                               recommended_harness=go_change.suggested_harness)
        card = _card(factory_home, ask_id)
        assert (card.proposal.flow_agent, card.auto) == (go_change.flow_agent, AutoAnswer(decision="start"))
        if go_change.flow_agent == "build":
            recorded = await _branch_start(client, card, pick=_opened_on(card), by_auto=True)
        else:
            recorded = await _answer(client, card, "start", by_auto=True, pick=_opened_on(card))
        assert recorded.status_code == 200, recorded.text
        started, = _log(factory_home, item_id)
        go_change.change(factory_home, item_id, ask_id, monkeypatch)
        if go_change.harness == "anton":
            checked = await client.post(GO_CHECK_PATH, headers=DESKTOP,
                                        json=test_anton_launch._go({"proposal_ask_id": ask_id}, str(uuid4())))
        else:
            checked = await check(client, session_id=str(uuid4()), ask_id=ask_id, expected_opened_seq=card.opened_seq)
        assert (checked.status_code, checked.json()) == (409, {"detail": go_change.refusal})
        again = _card(factory_home, ask_id)
        expected_hold = (
            "kind_anton_outside_mindshub" if go_change.reason == "own_login_changed" and go_change.own == OWN_ANTON else None
        )
        assert (again.launch_failure_reason, again.auto, again.auto_start_hold) == (go_change.reason, None, expected_hold)
        if go_change.reason == "own_login_changed":
            refused = await _answer(client, again, "start", by_auto=True, pick=_opened_on(again))
            assert (refused.status_code, refused.json()) == (409, {"reason": "auto_declined"})
            if go_change.harness == "anton":
                # Restoring the payer clears the explanation. The reopened Start still needs the person's click.
                with Session(db_session.get_engine(factory_home.db_uri)) as db:
                    assert SettingService(db, LOCAL_SCOPE).delete_setting("anthropic_api_key")
                    assert read_anton_on_mindshub(session=db) is True
                restored = _card(factory_home, ask_id)
                assert (restored.auto, restored.auto_start_hold) == (None, None)
                refused = await _answer(client, restored, "start", by_auto=True, pick=_opened_on(restored))
                assert (refused.status_code, refused.json()) == (409, {"reason": "auto_declined"})
                assert (await _answer(client, restored, "start", pick=_opened_on(restored))).status_code == 200
    assert anton_go == []
    agent = FLOW_AGENT_LABELS[go_change.flow_agent]
    assert (_log(factory_home, item_id), _log_pending(factory_home, item_id)) == (
        [f"{agent} did not start, because {REOPENED_BECAUSE[go_change.reason]}.", started], False,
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
    anton_writes_ask, mindshub_signed_in, api, body, factory_home, reason, because,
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


async def test_an_auto_sign_off_does_not_waive_the_personal_kind_click_for_review(
    api, body, factory_home, tmp_path, add_work_item_project_resources, monkeypatch,
):
    offer_draft_pr(monkeypatch, offered=False)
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
        signed = await _answer(client, sign_off, "sign_off", by_auto=True)
        assert signed.status_code == 200, signed.text
        review, = _next_gates(factory_home.db_uri, item_id)
        assert (review.proposal.flow_agent, review.proposal.launch_mode) == ("review", "mindshub")
        assert (review.auto, review.auto_start_hold) == (None, "kind_own_login")
        declined = await _answer(client, review, "start", by_auto=True, pick=_opened_on(review))
        assert (declined.status_code, declined.json()) == (409, {"reason": "auto_declined"})
        assert _log(factory_home, item_id) == ["Signed off Build's work."]


async def test_switching_to_manual_while_an_agent_runs_makes_its_next_sign_off_wait(
    api, body, factory_home, tmp_path, add_work_item_project_resources,
):
    """Build runs on Claude · MindsHub on a work item in Auto, and the person switches the work item to Manual. The
    sign-off Build opens next waits on the person: the snapshot offers no answer, the route refuses Auto's, and the
    person's click signs it off."""
    _repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        item_id, _ = await _start_item(client, {**body, "pick": MINDSHUB}, "feature")
        await _gate(client, item_id)
        start = _only_card(factory_home)
        assert (await _branch_start(client, start, pick=MINDSHUB)).status_code == 200
        build = await _launch_writer(client, start)
        await _set_mode(client, item_id, "auto")
        await _set_mode(client, item_id, "manual")
        sign_off = _sign_off_ask(factory_home, item_id, build)
        assert sign_off.auto is None
        declined = await _answer(client, sign_off, "sign_off", by_auto=True)
        assert (declined.status_code, declined.json()) == (409, {"reason": "auto_declined"})
        assert (await _answer(client, sign_off, "sign_off")).status_code == 200
        with read_transaction(db_uri=factory_home.db_uri) as db:
            row = db.get(AskRow, sign_off.ask_id)
            assert (row.state, row.decision, row.answered_in) == ("answered", "sign_off", "inbox")
        assert _log(factory_home, item_id) == []


def _agent_done(home, session_id: str, **args) -> AskRow:
    """The agent's ``step_done`` call, through the scope of its newest launch, as its Cowork tool makes it: the ask
    it opened."""
    with read_transaction(db_uri=home.db_uri) as db:
        launch = active_launch_in_transaction(session=db, session_id=session_id)
        scope = launch_scope(db_uri=home.db_uri, launch=launch)
    receipt = step_done(session_id=session_id, scope=scope, args=StepDoneInput(**args))
    with read_transaction(db_uri=home.db_uri) as db:
        return db.get(AskRow, receipt["gate_ask_id"])


def _created_engine_task(*, body, factory_workspace) -> None:
    """Code mode's task creation, which binds the go before its engine starts and confirms the writer's checkout as
    the task takes it. No engine runs in this test."""
    factory_workspace.before_start("0" * 64)
    with write_transaction(db_uri=factory_workspace.db_uri) as db:
        launch = active_launch_in_transaction(session=db, session_id=factory_workspace.session_id)
        branch_worktrees.confirm(session=db, session_id=factory_workspace.session_id, owner=launch.user_id,
                                 project_id=launch.project_id, work_item_id=launch.work_item_id)


def _hooks_of(home, session_id: str, flow_agent: FlowAgent) -> LaunchedAgent:
    """The hooks of the Claude Code agent of ``session_id``'s newest launch, as its hook route stores them."""
    with read_transaction(db_uri=home.db_uri) as db:
        launch = active_launch_in_transaction(session=db, session_id=session_id)
    return LaunchedAgent(
        db_uri=home.db_uri, session_id=session_id, name=launch.data["name"], flow_agent=flow_agent,
        work_item_id=launch.work_item_id, launched_at=datetime.now(UTC), launch_seq=launch.seq,
        capability=CapabilityRecord(purpose="hooks", session_id=session_id,
                                    scope=launch_scope(db_uri=home.db_uri, launch=launch)),
        permissions=ClaudePermissions(home.db_uri),
    )


async def _send_auto(client, card) -> httpx.Response:
    """The answer the snapshot offers ``card``, sent through the click's route marked ``by_auto``, as the window's
    Auto sender sends it."""
    assert card.auto is not None, card
    if card.auto.decision == "start":
        pick = _opened_on(card)
        if card.permission is not None and pick["harness"] == "codex_engine":
            pick["engine_permission_mode"] = card.permission.engine_mode.value
        if card.proposal.flow_agent == "build":
            return await _branch_start(client, card, pick=pick, by_auto=True)
        return await _answer(client, card, "start", pick=pick, by_auto=True)
    if card.auto.decision == "plan_accepted":
        return await client.post(f"/api/v1/factory/asks/{card.ask_id}/answer", headers=START,
                                 json={"decision": "plan_accepted", "by_auto": True})
    return await _answer(client, card, card.auto.decision, by_auto=True)


async def test_auto_runs_the_tickets_chain_from_start_work_to_reviews_sign_off(
    api, body, factory_home, tmp_path, add_work_item_project_resources, monkeypatch,
):
    """The ticket's chain, through the routes the window and the agents call. A coordinator on Claude · MindsHub
    proposes Start work, which the person starts. In Auto, Start work on Claude · MindsHub suggests Build on Codex ·
    MindsHub in a Code Project that asks for approval, and the person signs off its draft. Auto starts Build,
    approves its plan and signs it off. Build hands off to Review on Claude · MindsHub, and Auto starts Review,
    approves its Fix plan and signs it off. Each start Auto made records ``took`` ``auto_mode``, and the log holds
    each decision, newest first."""
    _repository(tmp_path, add_work_item_project_resources)
    set_project_mode(factory_home, body["project_id"], PermissionMode.supervised)
    # No engine runs: Code mode's task creation binds the go, and the plan go's build turn and the sign-off's line,
    # which an engine takes after the answer, send nothing.
    monkeypatch.setattr(launch_routes, "engine_task_creator", lambda *, db_uri: _created_engine_task)
    monkeypatch.setattr(ask_routes, "reconcile_writer_now", lambda **_: None)
    monkeypatch.setattr(ask_routes, "send_engine_sign_off_line_now", lambda **_: None)
    async with api as client:
        await _own_picks(client, OWN_MINDSHUB, kind="feature")
        with write_transaction(db_uri=factory_home.db_uri) as db:
            item = create_work_item_in_transaction(session=db, owner_user_id=OWNER, project_id=body["project_id"],
                                                   item=WorkItemCreate(title="Fix the login test", work_kind="feature"))
        bench = Bench(web=client, db_uri=factory_home.db_uri, project_id=body["project_id"], folder=tmp_path)
        proposal = _card(factory_home, _propose(bench, item.id, "start_work"))
        assert proposal.auto is None
        # The person starts it on Claude · MindsHub.
        clicked = await _answer(client, proposal, "start", pick={**_opened_on(proposal), "launch_mode": "mindshub"},
                                memory_level=None)
        assert clicked.status_code == 200, clicked.text
        start_work = await _launch(client, proposal.ask_id)
        await _set_mode(client, item.id, "auto")

        # Start work's draft waits on the person, who signs it off.
        sign_off = _sign_off_ask(factory_home, item.id, start_work, recommended_harness="codex_engine",
                                 recommended_effort="high")
        assert sign_off.auto is None
        assert (await _answer(client, sign_off, "sign_off")).status_code == 200

        # Build on Codex · MindsHub.
        card, = _next_gates(factory_home.db_uri, item.id)
        assert (card.proposal.flow_agent, card.proposal.harness) == ("build", "codex_engine")
        assert (await _send_auto(client, card)).status_code == 200
        build = str(uuid4())
        assert (await prepare(client, card, build)).status_code == 200
        assert (await start_engine(client, card, build)).status_code == 200
        plan = _card(factory_home, _agent_done(factory_home, build, agent_step="plan", summary="Patch the retry.")
                     .ask_id)
        assert (await _send_auto(client, plan)).status_code == 200
        build_sign_off = _card(factory_home, _agent_done(factory_home, build, agent_step="sign_off",
                                                         summary="Retry patched.").ask_id)
        assert (await _send_auto(client, build_sign_off)).status_code == 200
        handoff = _agent_done(factory_home, build, summary="Ready for Review.", next="review",
                              recommended_harness="claude_code")
        # The suggestion overrides Build's launch. Plan ran on Claude and no longer chooses the harness.
        opening = StartPrefill.model_validate(handoff.start_opening)
        assert (opening.prefill_source, opening.prefill.harness, opening.prefill.effort) == (
            "previous_launch", "codex_engine", "high",
        )

        # Review on Claude · MindsHub.
        card, = _next_gates(factory_home.db_uri, item.id)
        assert _opened_on(card) == {"harness": "claude_code", "launch_mode": "mindshub", "model": None,
                                    "effort": None, "ultracode": False}
        assert (await _send_auto(client, card)).status_code == 200
        # A Claude Code release whose dialogs the Inbox answers.
        review = str(uuid4())
        launched = await check(client, session_id=review, ask_id=card.ask_id, expected_opened_seq=card.opened_seq,
                               harness_version=CLAUDE_CODE_INBOX_ANSWERS_VERSION)
        assert launched.status_code == 200, launched.text
        # Review takes Build's checkout once Build is idle, and desktop main registers Review's process there, which
        # reports its hooks from this conversation.
        _set_state(factory_home, build, "idle")
        prepared = await prepare(client, card, review, build)
        assert prepared.status_code == 200, prepared.text
        folders = prepared.json()["worktrees"]
        conversation = str(uuid4())
        spawned = await client.put(HOSTED_TAB_PATH.format(session_id=review), headers=DESKTOP, json={
            "harness_session_id": conversation, "pid": 1234, "cwd": folders[0]["path"],
            "worktree": folders[0]["worktree_id"], "extra_dirs": [entry["path"] for entry in folders[1:]],
            "resume_effort": None, "permission_pick": None, "cowork_tools": "flags",
        })
        assert spawned.status_code == 204, spawned.text
        hooks = _hooks_of(factory_home, review, "review")
        common = {"session_id": conversation, "cwd": "/work", "transcript_path": str(tmp_path / "review.jsonl")}
        hooks.send(received_at=datetime.now(UTC), fields={**common, "hook_event_name": "SessionStart",
                                                           "source": "startup"})
        hooks.send(received_at=datetime.now(UTC), fields={
            **common, "hook_event_name": "UserPromptSubmit", "prompt": "Review the work item.", "prompt_id": "p1",
            "permission_mode": "plan",
        })
        wait = hooks.send(received_at=datetime.now(UTC), fields={
            **common, "hook_event_name": "PermissionRequest", "prompt_id": "p1", "tool_name": "ExitPlanMode",
            "tool_input": {"plan": "# Fix plan\n\n1. Fix the flaky wait."}, "permission_mode": "plan",
        })
        assert wait is not None
        fix_plan = _card(factory_home, wait.ask_id)
        assert (await _send_auto(client, fix_plan)).status_code == 200
        review_sign_off = _card(factory_home, _agent_done(factory_home, review, agent_step="sign_off",
                                                          summary="Reviewed.", open_high_findings=0).ask_id)
        assert (await _send_auto(client, review_sign_off)).status_code == 200
    for session_id, flow_agent in ((build, "build"), (review, "review")):
        record = read_session_record(db_uri=factory_home.db_uri, session_id=session_id)
        assert (record.flow_agent, record.launch.took) == (flow_agent, "auto_mode")
    assert read_session_record(db_uri=factory_home.db_uri, session_id=start_work).launch.took != "auto_mode"
    assert _log(factory_home, item.id) == [
        "Signed off Review's work.", "Approved Review's plan, for a build with Ultracode off.",
        "Started Review on Claude · MindsHub, as Build suggested.", "Signed off Build's work.",
        "Approved Build's plan, for a build at high effort.",
        "Started Build on Codex · MindsHub, high effort, as Plan suggested.",
    ]


@pytest.mark.parametrize("project_mode", WRITING_MODES.values(), ids=WRITING_MODES)
async def test_auto_starts_the_build_on_codex_mindshub_a_hand_off_suggests(
    api, body, factory_home, tmp_path, add_work_item_project_resources, project_mode,
):
    """Start work, on Claude · MindsHub, suggests Build on Codex · MindsHub, off the person's own Claude · MindsHub
    picks. The next-agent ask opens on the suggestion with the Code Project's mode and no warning, and Auto starts
    Build in each mode, since Build asks before it pushes in all of them."""
    _repository(tmp_path, add_work_item_project_resources)
    set_project_mode(factory_home, body["project_id"], project_mode)
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home, own=OWN_MINDSHUB, kind="feature",
                                               recommended_harness="codex_engine")
        card = _card(factory_home, ask_id)
        assert (card.proposal.flow_agent, card.proposal.harness, card.proposal.suggested_by) == (
            "build", "codex_engine", "start_work",
        )
        assert card.permission == EnginePermission(engine_mode=project_mode, skips_asks=False)
        assert "auto_start_hold" not in card.model_dump()
        assert card.auto == AutoAnswer(decision="start")
        pick = {**_opened_on(card), "engine_permission_mode": project_mode.value}
        answered = await _branch_start(client, card, pick=pick, by_auto=True)
        assert answered.status_code == 200, answered.text
        assert _log(factory_home, item_id) == ["Started Build on Codex · MindsHub, high effort, as Plan suggested."]


async def test_a_codex_builds_plan_shows_no_rows_and_its_approval_leaves_ultracode_off(
    api, body, factory_home, tmp_path, add_work_item_project_resources, monkeypatch,
):
    """A Codex · MindsHub Build's plan ask carries no ``plan_picks``: Ultracode is a Claude Code setting, and the
    card shows the build's effort as text. Approve takes no rows, so an approval with any is refused, and the
    approval leaves the agent's pick as it started: no effort change and Ultracode off."""
    _repository(tmp_path, add_work_item_project_resources)
    set_project_mode(factory_home, body["project_id"], PermissionMode.supervised)
    monkeypatch.setattr(launch_routes, "engine_task_creator", lambda *, db_uri: _created_engine_task)
    monkeypatch.setattr(ask_routes, "reconcile_writer_now", lambda **_: None)
    async with api as client:
        await _own_picks(client, OWN_CODEX_ENGINE, kind="feature")
        item_id, first = await _start_item(client, {**body, "pick": MINDSHUB}, "feature")
        sign_off = _sign_off_ask(factory_home, item_id, first, recommended_harness="codex_engine")
        assert (await _answer(client, sign_off, "sign_off")).status_code == 200
        card, = _next_gates(factory_home.db_uri, item_id)
        pick = {**_opened_on(card), "engine_permission_mode": PermissionMode.supervised.value}
        assert (await _branch_start(client, card, pick=pick)).status_code == 200
        build = str(uuid4())
        assert (await prepare(client, card, build)).status_code == 200
        assert (await start_engine(client, card, build)).status_code == 200
        plan = _card(factory_home, _agent_done(factory_home, build, agent_step="plan", summary="Patch the retry.")
                     .ask_id)
        assert (plan.kind, plan.harness, plan.plan_picks) == ("plan_review", "codex_engine", None)
        url = f"/api/v1/factory/asks/{plan.ask_id}/answer"
        with_rows = await client.post(url, headers=START, json={
            "decision": "approve_review_edits", "opened_seq": plan.opened_seq,
            "restart": {"effort": "high", "ultracode": True},
        })
        assert with_rows.status_code == 422, with_rows.text
        approved = await client.post(url, headers=START,
                                     json={"decision": "approve_review_edits", "opened_seq": plan.opened_seq})
        assert approved.status_code == 200, approved.text
        assert "restart" not in approved.json()
    with read_transaction(db_uri=factory_home.db_uri) as db:
        projection = SessionProjection.model_validate(db.get(FactorySessionRow, build).projection)
        assert (db.get(AskRow, plan.ask_id).decision, projection.pick.ultracode) == ("approve_review_edits", False)
    assert [event for event in events_after(db_uri=factory_home.db_uri, after=0)
            if event.session_id == build and event.kind == "effort.changed"] == []


@pytest.mark.parametrize(("project_mode", "approves"), [
    *[(mode, True) for mode in WRITING_MODES.values()], (PermissionMode.read_only, False),
], ids=[*WRITING_MODES, "Read only"])
async def test_auto_approves_a_codex_mindshub_writers_plan_unless_its_project_is_read_only(
    api, body, factory_home, tmp_path, add_work_item_project_resources, monkeypatch, project_mode, approves,
):
    """The plan's go sets the mode the writer builds in from its Project's mode now, not from the launch's go: Ask for
    approval, which Auto approves, or Read only, in which it can't build, so that plan waits on the person."""
    _repository(tmp_path, add_work_item_project_resources)
    monkeypatch.setattr(launch_routes, "engine_task_creator", lambda *, db_uri: _created_engine_task)
    monkeypatch.setattr(ask_routes, "reconcile_writer_now", lambda **_: None)
    set_project_mode(factory_home, body["project_id"], PermissionMode.supervised)
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home, own=OWN_CODEX_ENGINE, kind="feature")
        card = _card(factory_home, ask_id)
        pick = {**_opened_on(card), "engine_permission_mode": PermissionMode.supervised.value}
        assert (await _branch_start(client, card, pick=pick, by_auto=True)).status_code == 200
        build = str(uuid4())
        assert (await prepare(client, card, build)).status_code == 200
        assert (await start_engine(client, card, build)).status_code == 200
        set_project_mode(factory_home, body["project_id"], project_mode)
        plan = _card(factory_home, _agent_done(factory_home, build, agent_step="plan", summary="Patch the retry.")
                     .ask_id)
        assert plan.auto == (AutoAnswer(decision="approve_review_edits") if approves else None)
        if approves:
            assert (await _send_auto(client, plan)).status_code == 200
    approval = ["Approved Build's plan, for a build at high effort."] if approves else []
    assert _log(factory_home, item_id) == [
        *approval, "Started Build on Codex · MindsHub, high effort, as Plan suggested.",
    ]


@pytest.mark.parametrize(("permission_mode", "next_mode", "picked", "approves"), [
    ("supervised", None, True, True), ("full_access", None, True, False), ("workspace", None, True, False),
    ("read_only", None, True, False), ("supervised", "full_access", True, False),
    ("full_access", "supervised", True, True), ("read_only", None, False, True),
], ids=["ask_for_approval", "full_access", "approve_for_me", "read_only", "full_access_next", "ask_for_approval_next",
        "no_pick"])
async def test_auto_leaves_a_codex_mindshub_writers_plan_to_the_person_who_picked_another_mode(
    api, body, factory_home, tmp_path, add_work_item_project_resources, monkeypatch, permission_mode, next_mode, picked,
    approves,
):
    """The build keeps the permission the person picked in the agent's Chat, so Auto approves its plan only when that
    is Ask for approval. A pick made while the plan's turn runs counts before the turn ends."""
    _repository(tmp_path, add_work_item_project_resources)
    monkeypatch.setattr(launch_routes, "engine_task_creator", lambda *, db_uri: _created_engine_task)
    monkeypatch.setattr(ask_routes, "reconcile_writer_now", lambda **_: None)
    async with api as client:
        _, ask_id = await _auto_next_ask(client, body, factory_home, own=OWN_CODEX_ENGINE, kind="feature")
        card = _card(factory_home, ask_id)
        pick = {**_opened_on(card), "engine_permission_mode": card.permission.engine_mode.value}
        assert (await _branch_start(client, card, pick=pick, by_auto=True)).status_code == 200
        build = str(uuid4())
        assert (await prepare(client, card, build)).status_code == 200
        assert (await start_engine(client, card, build)).status_code == 200
        CodingStore(desktop_coding_root()).save_session(CodingSession(
            id=build, title="Build", engine_id="codex", engine_adapter_version="1", model="gpt", source_path="/parser", workspace_path="/parser",
            workspace_kind="direct_folder", factory_owned=True, task_mode="plan", permission_mode=permission_mode,
            next_permission_mode=next_mode, permission_picked=picked,
        ))
        plan = _card(factory_home, _agent_done(factory_home, build, agent_step="plan", summary="Patch the retry.")
                     .ask_id)
        assert plan.auto == (AutoAnswer(decision="approve_review_edits") if approves else None)
        if approves:
            assert (await _send_auto(client, plan)).status_code == 200


async def test_auto_leaves_a_codex_mindshub_writers_plan_to_the_person_when_its_task_cannot_be_read(
    api, body, factory_home, tmp_path, add_work_item_project_resources, monkeypatch,
):
    """The person's pick is in the agent's Code task, so an unreadable one leaves the plan to them, and its card still
    shows."""
    _repository(tmp_path, add_work_item_project_resources)
    monkeypatch.setattr(launch_routes, "engine_task_creator", lambda *, db_uri: _created_engine_task)
    async with api as client:
        _, ask_id = await _auto_next_ask(client, body, factory_home, own=OWN_CODEX_ENGINE, kind="feature")
        card = _card(factory_home, ask_id)
        pick = {**_opened_on(card), "engine_permission_mode": card.permission.engine_mode.value}
        assert (await _branch_start(client, card, pick=pick, by_auto=True)).status_code == 200
        build = str(uuid4())
        assert (await prepare(client, card, build)).status_code == 200
        assert (await start_engine(client, card, build)).status_code == 200
    store = CodingStore(desktop_coding_root())
    store.save_session(CodingSession(
        id=build, title="Build", engine_id="codex", engine_adapter_version="1", model="gpt", source_path="/parser",
        workspace_path="/parser", workspace_kind="direct_folder", factory_owned=True, task_mode="plan",
    ))
    saved, = store.root.rglob(f"{build}/session.json")
    saved.write_text("{not json")
    plan = _card(factory_home, _agent_done(factory_home, build, agent_step="plan", summary="Patch the retry.").ask_id)
    assert plan.auto is None


async def _claude_agent_with_hooks(client, home, *, ask_id: str, opened_seq: int | None = None,
                                   flow_agent: FlowAgent) -> tuple[str, LaunchedAgent, dict[str, str]]:
    """Launch the go recorded on ``ask_id`` on a Claude Code release whose dialogs the Inbox answers, and register
    its process, which reports its hooks from a conversation of its own. Answers the agent's session id, its hooks,
    and the fields each of its hooks carries."""
    session_id, conversation = str(uuid4()), str(uuid4())
    launched = await check(client, session_id=session_id, ask_id=ask_id, expected_opened_seq=opened_seq,
                           harness_version=CLAUDE_CODE_INBOX_ANSWERS_VERSION)
    assert launched.status_code == 200, launched.text
    spawned = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=DESKTOP, json={
        "harness_session_id": conversation, "pid": 1234, "cwd": "/work", "worktree": None, "extra_dirs": [],
        "resume_effort": None, "permission_pick": None, "cowork_tools": "flags",
    })
    assert spawned.status_code == 204, spawned.text
    hooks = _hooks_of(home, session_id, flow_agent)
    common = {"session_id": conversation, "cwd": "/work", "transcript_path": f"/work/{conversation}.jsonl"}
    hooks.send(received_at=datetime.now(UTC), fields={**common, "hook_event_name": "SessionStart", "source": "startup"})
    hooks.send(received_at=datetime.now(UTC), fields={
        **common, "hook_event_name": "UserPromptSubmit", "prompt": "Go on.", "prompt_id": "p1",
        "permission_mode": "default",
    })
    return session_id, hooks, common


#: A read tool of each of the user's own MCP servers that the hosted session's settings make ask first (cowork's
#: src/main/factory/ask-rules.ts): Linear's and GitHub's, each with an input the Inbox's card can show whole, so the
#: Inbox may answer it. An input the card can't show keeps the ask in the agent's tab.
OWN_MCP_READS: list[tuple[str, dict[str, Any]]] = [
    ("mcp__linear__get_issue", {"url": "https://linear.app/example/issue/ENG-4"}),
    ("mcp__github__get_pull_request", {"url": "https://github.com/example/parser/pull/4"}),
]


@pytest.mark.parametrize("mode", ["manual", "auto"])
@pytest.mark.parametrize(("tool", "tool_input"), OWN_MCP_READS, ids=[tool for tool, _ in OWN_MCP_READS])
async def test_a_read_of_the_users_own_linear_or_github_mcp_server_asks_in_manual_and_in_auto(
    api, body, factory_home, mode, tool, tool_input,
):
    """Claude Code asks before each tool of the user's own Linear or GitHub MCP server, a read included, and the
    sidecar opens its permission ask, which waits on the person in either mode: Auto offers no answer and its send
    is refused, and the person's click answers it."""
    async with api as client:
        created = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START,
                                    json={**body, "work_kind": "general", "pick": MINDSHUB, "mode": mode})
        assert created.status_code == 201, created.text
        item_id = created.json()["id"]
        _, hooks, common = await _claude_agent_with_hooks(
            client, factory_home, ask_id=created.json()["proposal_ask_id"], flow_agent="start_work",
        )
        # Claude Code offers the tool's own allow rule beside its ask, as it does for a tool its server doesn't mark
        # as one that needs the user.
        suggestions = [{"type": "addRules", "rules": [{"toolName": tool}], "behavior": "allow",
                        "destination": "localSettings"}]
        wait = hooks.send(received_at=datetime.now(UTC), fields={
            **common, "hook_event_name": "PermissionRequest", "prompt_id": "p1", "tool_name": tool,
            "tool_input": tool_input, "permission_mode": "default", "permission_suggestions": suggestions,
        })
        assert wait is not None
        card = _card(factory_home, wait.ask_id)
        assert (card.kind, card.work_item_id, card.auto) == ("permission", item_id, None)
        # A permission answer takes no ``by_auto`` mark, so Auto's send is refused as an invalid answer.
        declined = await client.post(f"/api/v1/factory/asks/{card.ask_id}/answer", headers=START,
                                     json={"decision": "allow_once", "by_auto": True})
        assert declined.status_code == 422, declined.text
        assert _card(factory_home, card.ask_id).state == "open"
        allowed = await client.post(f"/api/v1/factory/asks/{card.ask_id}/answer", headers=START,
                                    json={"decision": "allow_once"})
        assert allowed.status_code == 200, allowed.text
    assert _log(factory_home, item_id) == []


@pytest.mark.parametrize("kind", ["question", "plan_review"])
async def test_auto_answers_no_question_or_plan_of_a_coordinator_in_auto(
    api, factory_home, factory_work_item_project, kind,
):
    """Auto answers for a work item in Auto, and a coordinator holds none. So its question with a suggested option and
    its plan both wait on the person, even on MindsHub in a project whose Mode is Auto: each card offers no answer,
    and Auto's send is refused and leaves it open."""
    with write_transaction(db_uri=factory_home.db_uri) as db:
        remember_mode(session=db, project_id=UUID(factory_work_item_project), mode="auto")
    async with api as client:
        opened = await client.post(FACTORY_COORDINATOR_PATH, headers=START,
                                   json=_coordinator_start(factory_work_item_project, pick=MINDSHUB))
        assert opened.status_code == 201, opened.text
        session_id, hooks, common = await _claude_agent_with_hooks(
            client, factory_home, ask_id=opened.json()["proposal_ask_id"], flow_agent="coordinator",
        )
        with read_transaction(db_uri=factory_home.db_uri) as db:
            launch = active_launch_in_transaction(session=db, session_id=session_id)
        assert (launch.data["mode"], launch.data["launch_mode"]) == ("auto", "mindshub")
        if kind == "question":
            wait = question_calls(db_uri=factory_home.db_uri).open(
                session_id=session_id, scope=hooks.capability.scope,
                request=QuestionRequest(client="cowork-test", request_id=uuid4().hex, retry=False),
                args=QuestionInput(question="Which to-do goes first?", options=["The login fix", "The docs"],
                                   suggested="The docs"),
            )
            answer = {"answers": [{"index": 0, "values": ["The docs"]}], "by_auto": True}
        else:
            wait = hooks.send(received_at=datetime.now(UTC), fields={
                **common, "hook_event_name": "PermissionRequest", "prompt_id": "p1", "tool_name": "ExitPlanMode",
                "tool_input": {"plan": "# Plan\n\n1. Start the login fix."}, "permission_mode": "plan",
            })
            answer = {"decision": "plan_accepted", "by_auto": True}
        assert wait is not None
        card = _card(factory_home, wait.ask_id)
        assert (card.kind, card.work_item_id, card.auto) == (kind, None, None)
        assert _offer(factory_home, card.ask_id) is None
        declined = await client.post(f"/api/v1/factory/asks/{card.ask_id}/answer", headers=START, json=answer)
        assert (declined.status_code, declined.json()) == (409, {"reason": "auto_declined"})
        assert _card(factory_home, card.ask_id).state == "open"


#: Cowork's own reads of Linear and GitHub, which no ask stands before.
COWORK_READS: list[tuple[str, dict[str, Any]]] = [
    ("linear_issue_get", {"id": "ENG-4"}),
    ("github_issue_get", {"repo": "example/parser", "number": 3}),
    ("github_pr_status", {"repo": "example/parser", "number": 4}),
]


@pytest.mark.parametrize("mode", ["manual", "auto"])
async def test_cowork_reads_of_linear_and_github_open_no_ask_in_manual_or_in_auto(
    caller, factory_work_item_project, api, factory_home, monkeypatch, mode,
):
    """``linear_issue_get``, ``github_issue_get`` and ``github_pr_status`` aren't among the Cowork tools whose call
    asks (``COWORK_WRITE_TOOLS``), so a hosted session's settings allow them and an engine session approves them.
    Each call answers its read and opens no ask, on a work item in Manual and in Auto."""
    assert {name for name, _ in COWORK_READS}.isdisjoint(COWORK_WRITE_TOOLS)
    read: list[str] = []

    class Reader:
        """The provider read, which needs a connected account this test has none of."""

        def __init__(self, **_):
            pass

        def call(self, *, name: str, arguments: dict) -> dict:
            read.append(name)
            return {"read": name}

    monkeypatch.setattr(mcp_tools, "connector_read_scope", lambda **_: (None, None))
    monkeypatch.setattr(mcp_tools, "FactoryConnectorReader", Reader)
    async with api as web:
        item, scope, _, token, client = running(caller, factory_work_item_project, role="answer", kind="general")
        await _set_mode(web, item.id, mode)
        for name, arguments in COWORK_READS:
            assert mcp_tools.TOOLS[name].annotations == {"readOnlyHint": True}
            assert await library_call(client, token, name, **arguments) == {"read": name}
    assert read == [name for name, _ in COWORK_READS]
    with read_transaction(db_uri=factory_home.db_uri) as db:
        assert db.exec(select(AskRow).where(AskRow.work_item_id == item.id)).all() == []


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


@pytest.mark.parametrize("by_auto", [True, False], ids=["Auto's go", "the person's click"])
async def test_a_go_recorded_in_auto_stops_once_the_work_item_is_back_in_manual(api, body, factory_home, by_auto):
    """A go recorded while the work item was in Auto, and the switch back to Manual before the go launches. Auto's
    go does not stand, so its ask opens again for the person's own Start, and the write that opens it adds to
    Auto's log that the agent did not start. A go the person clicked opens its card again too, since the permission
    mode it recorded differs from the one Manual gives, and writes no line."""
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home)
        card = _card(factory_home, ask_id)
        marked = {"by_auto": True} if by_auto else {}
        assert (await _answer(client, card, "start", pick=_opened_on(card), **marked)).status_code == 200
        await _set_mode(client, item_id, "manual")
        checked = await check(client, session_id=str(uuid4()), ask_id=ask_id, expected_opened_seq=card.opened_seq)
        assert (checked.status_code, checked.json()) == (409, {"detail": "go_changed"})
        if not by_auto:
            assert _log(factory_home, item_id) == []
            reopened = _card(factory_home, ask_id)
            assert reopened.opened_seq > card.opened_seq
            assert reopened.launch_failure_reason == "work_item_mode_changed"
            return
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
