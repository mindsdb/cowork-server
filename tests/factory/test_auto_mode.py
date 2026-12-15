"""Auto answers an open ask only from its allow-list, only when the window sends the answer it offers."""

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest
from sqlmodel import select

from cowork.capability_tokens import SessionScope
from cowork.factory.ask_records import AutoAnswer
from cowork.factory.auto_mode import auto_answer
from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH
from cowork.factory.handoffs import StepDoneInput, step_done
from cowork.factory.kind_pick_contract import FACTORY_KIND_OF_WORK_PATH
from cowork.factory.launches import fail_launch
from cowork.factory.models import AskRow, FactoryWorkItemRow, LibraryPageRow, PageBlobRow, PageVersionRow
from cowork.factory.session_launches import active_launch_in_transaction
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_items import get_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_start_box
from tests.factory.test_handoff_answers import _answer, _next_gates, _start_item
from tests.factory.test_launch_go import OWNER, check
from tests.factory.test_start_box import PICK, START

api = test_start_box.api
body = test_start_box.body

#: A start on Claude · MindsHub, which Auto may answer for; ``PICK`` alone is the user's own sign-in.
MINDSHUB = {**PICK, "launch_mode": "mindshub"}

_ROW = {"model": None, "effort": None, "ultracode": False, "mode": "manual"}
#: The person's own picks for a kind of work, which each next agent's ask of that kind opens on.
OWN_MINDSHUB = {**_ROW, "harness": "claude_code", "launch_mode": "mindshub"}
OWN_SIGN_IN = {**_ROW, "harness": "claude_code", "launch_mode": "own_login"}
OWN_CODEX_TAB = {**_ROW, "harness": "codex_tab"}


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


async def _own_picks(client, pick: dict[str, Any]) -> None:
    """Save ``pick`` as the person's own picks for the General kind."""
    saved = await client.put(f"{FACTORY_KIND_OF_WORK_PATH}/general", headers=START, json=pick)
    assert saved.status_code == 200, saved.text


async def _auto_next_ask(
    client, body, home, *, pick=MINDSHUB, mode_first=True, own=OWN_MINDSHUB, recommended_harness=None,
) -> tuple[str, str]:
    """A General work item in Auto whose Start work, on ``pick``, suggested high effort and handed off: the open
    next-agent ask for Answer. ``own`` is the person's own picks for the kind, which that ask opens on under
    the suggestion. With ``mode_first`` off, the user switches to Auto only once that ask is open."""
    await _own_picks(client, own)
    item_id, first = await _start_item(client, {**body, "pick": pick}, "general")
    if mode_first:
        await _set_mode(client, item_id, "auto")
    sign_off = _sign_off_ask(home, item_id, first, recommended_harness=recommended_harness, recommended_effort="high")
    assert sign_off.auto is None
    assert (await _answer(client, sign_off, "sign_off")).status_code == 200
    successor, = _next_gates(home.db_uri, item_id)
    if not mode_first:
        await _set_mode(client, item_id, "auto")
    return item_id, successor.ask_id


def _log(home, item_id: str) -> list[str]:
    """The lines of the work item's Auto decision log, newest first, or none when it has no log."""
    with read_transaction(db_uri=home.db_uri) as db:
        page = db.exec(select(LibraryPageRow).where(
            LibraryPageRow.work_item_id == item_id, LibraryPageRow.kind == "findings",
        )).first()
        if page is None:
            return []
        head = db.exec(select(PageVersionRow).where(
            PageVersionRow.page_id == page.page_id, PageVersionRow.version == page.head_version,
        )).one()
        assert (page.writer_session_id, page.writer_flow_agent, head.actor) == (None, None, {"kind": "auto", "id": None})
        text = db.get(PageBlobRow, head.sha256).body.decode()
    assert "Needs your word" not in text
    return [line.split(" · ", 1)[1] for line in text.splitlines() if line.startswith("**")]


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
async def test_auto_starts_only_the_next_agent_asks_its_rules_cover(api, body, factory_home, case, change, starts):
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


async def test_a_start_that_failed_waits_on_the_person(api, body, factory_home):
    async with api as client:
        item_id, ask_id = await _auto_next_ask(client, body, factory_home)
        card = _card(factory_home, ask_id)
        assert (await _answer(client, card, "start", by_auto=True, pick=_opened_on(card))).status_code == 200
        session_id = str(uuid4())
        assert (await check(client, session_id=session_id, ask_id=ask_id, expected_opened_seq=card.opened_seq)).status_code == 200
        fail_launch(db_uri=factory_home.db_uri, session_id=session_id, reason="spawn_failed", ask_id=ask_id,
                    expected_opened_seq=card.opened_seq)
        again = _card(factory_home, ask_id)
        assert (again.launch_failure_reason, again.auto) == ("spawn_failed", None)
        declined = await _answer(client, again, "start", by_auto=True, pick=_opened_on(again))
        assert (declined.status_code, declined.json()) == (409, {"reason": "auto_declined"})
        assert (await _answer(client, again, "start", pick=_opened_on(again))).status_code == 200
        assert len(_log(factory_home, item_id)) == 1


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
