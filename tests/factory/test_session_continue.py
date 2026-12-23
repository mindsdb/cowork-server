"""Continue on an agent's page carries a person's Sign off to the agent again, once, when its line never reached it.

The line is due while the agent's newest sign-off is a Sign off that asked for it (``continue_line``) and no turn
that moved the agent on came after that answer: a turn the line, or the person in the tab, started means the agent
went on, while one that Cowork's send of the person's chat message started doesn't. A hosted tab's Continue re-arms the line's claim, so desktop main's next
``sign_off_delivery`` send record types it, unless the line is still on its way: a record of the agent's newest launch
waits in desktop main's queue, or Cowork's Enter typed one within the submit check. A Codex engine agent's Continue
claims the line and gives it to Code, so neither the answer route's retries nor the sweep send it a second time. Each
agent is planted and signed off through the routes and calls desktop uses (both_ways_sign_off.py).
"""

from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Literal, get_args
from uuid import uuid4

import pytest

from cowork.capability_tokens import SessionScope
from cowork.coding.control_errors import EngineRecordsDeleted, NoActiveTurn
from cowork.factory import ask_routes, sign_off_line
from cowork.factory.ask_records import Handoff, Harness
from cowork.factory.contract import (
    CONTINUE_NOT_DUE,
    CONTINUE_ON_ITS_WAY,
    CONTINUE_UNAVAILABLE,
    ERROR_CODE_HEADER,
    FACTORY_SEND_RECORD_PATH,
    SESSION_CONTINUE_PATH,
)
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event
from cowork.factory.events import TurnOpener, TurnStarted, TurnStartedData
from cowork.factory.handoffs import StepDoneInput, step_done
from cowork.factory.measurement_contracts import FindingCounts
from cowork.factory.models import AskRow, FactorySendRecordRow
from cowork.factory.send_record_contracts import SIGN_OFF_LINE
from cowork.factory.session_launches import active_launch_in_transaction
from cowork.factory.sign_off_line import send_due_sign_off_lines, send_engine_line
from cowork.factory.snapshot import read_factory_state
from cowork.factory.tray_joins import SUBMIT_CHECK
from cowork.factory.work_item_contracts import FlowAgent, WorkKind
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.both_ways_sign_off import (
    MAIN,
    Decision,
    RecordingCode,
    SignOffCell,
    _answer,
    _launch,
    _set_agent,
    api,  # noqa: F401 - the routes' client, a fixture
    open_sign_off,
    plant_agent,
)
from tests.factory.draft_pr_tool import offer_draft_pr
from tests.factory.test_launch_go import OWNER
from tests.factory.test_start_box import START
from tests.support.coding.service_fakes import CREDS


@dataclass(frozen=True)
class _Agent:
    """An agent planted on a work item of its own, and the sign-off it opened."""

    db_uri: str
    project_id: str
    item_id: str
    session_id: str
    flow_agent: FlowAgent
    harness: Harness
    sign_off: AskRow

    @property
    def path(self) -> str:
        return SESSION_CONTINUE_PATH.format(session_id=self.session_id)

    def _scope(self) -> SessionScope:
        with read_transaction(db_uri=self.db_uri) as db:
            launch = active_launch_in_transaction(session=db, session_id=self.session_id)
        assert launch is not None
        return SessionScope(db_uri=self.db_uri, user_id=OWNER, project_id=self.project_id, work_item_id=self.item_id,
                            harness=self.harness, flow_agent=self.flow_agent,
                            launch_mode=launch.data.get("launch_mode"), launch_seq=launch.seq)

    def turn_starts(self, *, index: int = 1, opened_by: TurnOpener = "user") -> None:
        """A turn of the agent starts, as its harness reports one: a hook of a hosted tab, or Code's engine."""
        append_event(db_uri=self.db_uri, event=TurnStarted(
            user_id=OWNER, project_id=self.project_id, session_id=self.session_id, work_item_id=self.item_id,
            harness=self.harness, source="engine" if self.harness == "codex_engine" else "hook",
            data=TurnStartedData(turn_index=index, opened_by=opened_by),
        ))

    def hands_off(self, *, next_agent: FlowAgent | None) -> None:
        """The agent's own ``step_done`` that hands off: to ``next_agent``, or the final one with none. A
        reviewer's hand-off carries its findings counts, as its MCP call must."""
        reviewer = self.flow_agent in {"review", "pr_review"}
        step_done(session_id=self.session_id, scope=self._scope(),
                  args=StepDoneInput(summary="Opened the draft PR and reported.", next=next_agent,
                                     findings=FindingCounts(raised=2, confirmed=2, refuted=0) if reviewer else None))

    def opens_sign_off(self) -> AskRow:
        """The agent opens a new sign-off on a new report, as its MCP call does; the sign-off it opened."""
        opened = step_done(session_id=self.session_id, scope=self._scope(),
                           args=StepDoneInput(agent_step="sign_off", summary="One more finding, fixed too."))
        assert opened["gate_ask_id"] != self.sign_off.ask_id
        with read_transaction(db_uri=self.db_uri) as db:
            return db.get_one(AskRow, opened["gate_ask_id"])

    def relaunches(self) -> None:
        """A restore after Cowork quit opens a new launch of the agent."""
        _launch(db_uri=self.db_uri, project_id=self.project_id, item_id=self.item_id, session_id=self.session_id,
                harness=self.harness, flow_agent=self.flow_agent)

    def go_used_at(self) -> datetime | None:
        with read_transaction(db_uri=self.db_uri) as db:
            return db.get_one(AskRow, self.sign_off.ask_id).go_used_at

    def mark(self, used_at: datetime | None) -> None:
        with write_transaction(db_uri=self.db_uri) as db:
            db.get_one(AskRow, self.sign_off.ask_id).go_used_at = used_at


async def _plant(client, factory_home, project_id, monkeypatch, *, kind: WorkKind = "feature",
                 flow_agent: FlowAgent = "review", harness: Harness = "claude_code", draft_pr: bool = False,
                 decision: Decision | None = "sign_off") -> _Agent:
    """An agent that opened its sign-off, answered with ``decision`` through the answer route. The route's own send
    of a Codex engine agent's line goes nowhere, as with no MindsHub key, so the line stays due."""
    offer_draft_pr(monkeypatch, offered=draft_pr)
    monkeypatch.setattr(ask_routes, "send_engine_sign_off_line_now", lambda **call: None)
    cell = SignOffCell(work_kind=kind, flow_agent=flow_agent, harness=harness, draft_pr=draft_pr,
                       decisions=("sign_off",))
    db_uri = factory_home.db_uri
    item_id, session_id = plant_agent(db_uri=db_uri, project_id=project_id, cell=cell)
    sign_off = open_sign_off(db_uri=db_uri, project_id=project_id, item_id=item_id, session_id=session_id,
                             flow_agent=flow_agent)
    agent = _Agent(db_uri=db_uri, project_id=project_id, item_id=item_id, session_id=session_id,
                   flow_agent=flow_agent, harness=harness, sign_off=sign_off)
    if decision is not None:
        answered = await _answer(client=client, sign_off=sign_off, decision=decision)
        assert answered.status == 200
    return agent


async def _due(client, agent: _Agent) -> dict:
    read = await client.get(agent.path, headers=START)
    assert read.status_code == 200, read.text
    return read.json()


def _new_record() -> str:
    return f"rec_{uuid4().hex}"


def _record_path(record_id: str) -> str:
    return FACTORY_SEND_RECORD_PATH.replace("{record_id}", record_id)


async def _type_line(client, agent: _Agent, record_id: str | None = None) -> int:
    """Desktop main's create of a ``sign_off_delivery`` send record for the sign-off: its status."""
    created = await client.put(_record_path(record_id or _new_record()), headers=MAIN,
                               json={"state": "queued", "session_id": agent.session_id, "box": "sign_off_delivery",
                                     "text": SIGN_OFF_LINE, "ask_id": agent.sign_off.ask_id})
    return created.status_code


async def _record_moves(client, agent: _Agent, record_id: str, **write) -> None:
    """Desktop main's later write of the line's send record, as ``write`` names it."""
    moved = await client.put(_record_path(record_id), headers=MAIN,
                             json={"session_id": agent.session_id, "box": "sign_off_delivery", **write})
    assert moved.status_code == 200, moved.text


async def _line_typed(client, agent: _Agent, record_id: str) -> None:
    """Cowork's Enter types the line's queued record now."""
    await _record_moves(client, agent, record_id, state="written", entered_at=datetime.now(UTC).isoformat())


def _submit_check_passes(agent: _Agent, record_id: str) -> None:
    """Twice the submit check passes after the answer and the line's typing, and no turn starts: both moments move
    that far back."""
    with write_transaction(db_uri=agent.db_uri) as db:
        ask = db.get_one(AskRow, agent.sign_off.ask_id)
        record = db.get_one(FactorySendRecordRow, record_id)
        assert ask.answered_at is not None and record.written_at is not None
        ask.answered_at -= 2 * SUBMIT_CHECK
        record.written_at -= 2 * SUBMIT_CHECK


#: How a hosted line's send record ends without the line reaching the agent (_line_never_reaches).
_LineEnd = Literal["restarted", "not_delivered", "tab_gone", "typed_and_no_turn"]


async def _line_never_reaches(client, agent: _Agent, record_id: str, how: _LineEnd) -> None:
    """The line's queued record ends without reaching the agent: Cowork quit or the account switched (``restarted``),
    Cowork's typing stopped after its first key (``not_delivered``), the tab was gone (``tab_gone``), or Cowork's Enter
    typed it and no turn started within the submit check (``typed_and_no_turn``)."""
    if how == "typed_and_no_turn":
        await _line_typed(client, agent, record_id)
        _submit_check_passes(agent, record_id)
    elif how == "tab_gone":
        await _record_moves(client, agent, record_id, state="tab_gone")
    else:
        await _record_moves(client, agent, record_id, state="removed", reason=how)


def _refused(response, status: int, code: str) -> None:
    assert response.status_code == status, response.text
    assert response.json()["detail"] == code
    assert response.headers[ERROR_CODE_HEADER] == code


def _engine(monkeypatch, code) -> None:
    """The desktop's Code service, as ``code``, and its credentials."""
    monkeypatch.setattr(sign_off_line, "desktop_code_service", lambda **_: code)
    monkeypatch.setattr(sign_off_line, "desktop_credentials", lambda: CREDS)


async def test_a_signed_off_agent_whose_line_never_reached_it_is_due(api, factory_home, factory_work_item_project,
                                                                     monkeypatch):
    async with api as client:
        agent = await _plant(client, factory_home, factory_work_item_project, monkeypatch)
        assert await _due(client, agent) == {"due": True, "ask_id": agent.sign_off.ask_id, "line": "sign_off"}
        # The read writes nothing, so it needs no window proof.
        bare = await client.get(agent.path, headers={"Authorization": START["Authorization"]})
        assert bare.json() == {"due": True, "ask_id": agent.sign_off.ask_id, "line": "sign_off"}


@pytest.mark.parametrize("case", [
    "turn_before_the_answer",
    "codex_engine",
    "codex_tab",
])
async def test_continue_is_due_whatever_came_before_the_answer(api, factory_home, factory_work_item_project,
                                                               monkeypatch, case):
    """A turn that started before the answer, such as the one that opened the sign-off, keeps the line due."""
    harness: Harness = "claude_code" if case == "turn_before_the_answer" else case
    async with api as client:
        agent = await _plant(client, factory_home, factory_work_item_project, monkeypatch, harness=harness,
                             decision=None)
        agent.turn_starts()
        assert (await _answer(client=client, sign_off=agent.sign_off, decision="sign_off")).status == 200
        assert await _due(client, agent) == {"due": True, "ask_id": agent.sign_off.ask_id, "line": "sign_off"}


@pytest.mark.parametrize("case", [
    # The line's turn ran: it started, whatever it reported after.
    "line_turn_started",
    # Build with a draft PR due drafts the PR in the line's turn and hands off to Review.
    "build_handed_off_next",
    # Debug on a Codex tab does the same.
    "debug_handed_off_next",
    # Review's line turn hands off final without reporting its Ask for reviews step.
    "review_handed_off_final",
])
async def test_a_turn_after_the_answer_ends_continue(api, factory_home, factory_work_item_project, monkeypatch, case):
    cell = {
        "line_turn_started": dict(kind="feature", flow_agent="review", harness="claude_code"),
        "build_handed_off_next": dict(kind="feature", flow_agent="build", harness="claude_code", draft_pr=True),
        "debug_handed_off_next": dict(kind="debug", flow_agent="debug", harness="codex_tab", draft_pr=True),
        "review_handed_off_final": dict(kind="feature", flow_agent="review", harness="claude_code"),
    }[case]
    async with api as client:
        agent = await _plant(client, factory_home, factory_work_item_project, monkeypatch, **cell)
        assert (await _due(client, agent))["due"] is True
        agent.turn_starts()
        if case.endswith("next"):
            agent.hands_off(next_agent="review")
        elif case.endswith("final"):
            agent.hands_off(next_agent=None)
        assert await _due(client, agent) == {"due": False, "ask_id": None, "line": None}
        _refused(await client.post(agent.path, headers=START), 409, CONTINUE_NOT_DUE)


@pytest.mark.parametrize(
    ("box", "due_after_its_turn"), [("chat_view", True), ("mail_delivery", True), ("kept_ask", False)],
)
async def test_a_turn_a_chat_message_started_after_the_answer_keeps_continue(
    api, factory_home, factory_work_item_project, monkeypatch, box, due_after_its_turn,
):
    """Cowork typed the person's chat message, or another agent's mail, after the Sign off, and its prompt's typed mark
    keeps that turn as the send's reading turn: the turn carries no answer, so the line stays due. A kept card's line
    carries the person's answer to its ask, so its turn moves the agent on, as a turn typed in the tab does."""
    async with api as client:
        agent = await _plant(client, factory_home, factory_work_item_project, monkeypatch)
        now = datetime.now(UTC)
        with write_transaction(db_uri=agent.db_uri) as db:
            launch = active_launch_in_transaction(session=db, session_id=agent.session_id)
            assert launch is not None
            db.add(FactorySendRecordRow(
                record_id=f"rec_{uuid4().hex}", owner_user_id=OWNER, project_id=agent.project_id,
                session_id=agent.session_id, agent_name=agent.flow_agent, harness=agent.harness, box=box,
                state="answered", text_sha256="0" * 64, text_length=12, launch_seq=launch.seq, typed_at=now,
                written_at=now, reading_turn_index=1, created_at=now, updated_at=now,
            ))
        agent.turn_starts(index=1)
        due = {"due": True, "ask_id": agent.sign_off.ask_id, "line": "sign_off"}
        not_due = {"due": False, "ask_id": None, "line": None}
        assert await _due(client, agent) == (due if due_after_its_turn else not_due)
        agent.turn_starts(index=2)
        assert await _due(client, agent) == {"due": False, "ask_id": None, "line": None}


async def test_a_turn_another_claude_code_session_opened_keeps_continue(
    api, factory_home, factory_work_item_project, monkeypatch,
):
    async with api as client:
        agent = await _plant(client, factory_home, factory_work_item_project, monkeypatch)
        agent.turn_starts(index=1, opened_by="peer_message")
        assert await _due(client, agent) == {"due": True, "ask_id": agent.sign_off.ask_id, "line": "sign_off"}
        agent.turn_starts(index=2)
        assert await _due(client, agent) == {"due": False, "ask_id": None, "line": None}


@pytest.mark.parametrize("case", ["send_back", "no_line_asked", "answer_without_the_mark", "newer_sign_off_open",
                                  "anton", "open"])
async def test_continue_is_not_due_without_a_sign_off_that_asked_for_the_line(
    api, factory_home, factory_work_item_project, monkeypatch, case,
):
    async with api as client:
        if case == "send_back":
            agent = await _plant(client, factory_home, factory_work_item_project, monkeypatch, decision="send_back")
        elif case == "no_line_asked":
            # Build's Sign off with no draft PR tool offers Review, and asks for no line.
            agent = await _plant(client, factory_home, factory_work_item_project, monkeypatch, kind="small_fix",
                                 flow_agent="build")
        elif case == "open":
            agent = await _plant(client, factory_home, factory_work_item_project, monkeypatch, decision=None)
        else:
            agent = await _plant(client, factory_home, factory_work_item_project, monkeypatch,
                                 harness="anton" if case == "anton" else "claude_code")
            if case == "newer_sign_off_open":
                agent.opens_sign_off()
            else:
                # A Review's answered Sign off whose hand-off has no ``continue_line``, and an Anton agent's Sign off
                # marked by hand: neither has a line Cowork sends.
                with write_transaction(db_uri=agent.db_uri) as db:
                    row = db.get(AskRow, agent.sign_off.ask_id)
                    handoff = Handoff.model_validate(row.handoff)
                    row.handoff = handoff.model_copy(update={"continue_line": case == "anton"}).model_dump(mode="json")
        assert await _due(client, agent) == {"due": False, "ask_id": None, "line": None}
        before = agent.go_used_at()
        _refused(await client.post(agent.path, headers=START), 409, CONTINUE_NOT_DUE)
        assert agent.go_used_at() == before


async def test_another_accounts_agent_and_an_unknown_one_are_not_found(api, factory_home, factory_work_item_project,
                                                                       monkeypatch):
    async with api as client:
        agent = await _plant(client, factory_home, factory_work_item_project, monkeypatch)
        unknown = SESSION_CONTINUE_PATH.format(session_id=str(uuid4()))
        assert (await client.get(unknown, headers=START)).json() == {"detail": "session_not_found"}
        assert (await client.post(unknown, headers=START)).json() == {"detail": "session_not_found"}
        # The window signs in to another account: the agent isn't one of its own.
        monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "someone-else")
        read = await client.get(agent.path, headers=START)
        assert (read.status_code, read.json()) == (404, {"detail": "session_not_found"})
        sent = await client.post(agent.path, headers=START)
        assert (sent.status_code, sent.json()) == (404, {"detail": "session_not_found"})
    assert agent.go_used_at() is None


async def test_continue_writes_only_with_the_window_proof(api, factory_home, factory_work_item_project, monkeypatch):
    async with api as client:
        agent = await _plant(client, factory_home, factory_work_item_project, monkeypatch)
        first = _new_record()
        assert await _type_line(client, agent, first) == 200
        await _line_never_reaches(client, agent, first, "restarted")
        claimed = agent.go_used_at()
        refused = await client.post(agent.path, headers={"Authorization": START["Authorization"]})
        assert refused.status_code == 403, refused.text
    assert agent.go_used_at() == claimed


@pytest.mark.parametrize("how", get_args(_LineEnd))
@pytest.mark.parametrize("harness", ["claude_code", "codex_tab"])
async def test_a_hosted_continue_re_arms_the_line_for_one_more_typed_send(
    api, factory_home, factory_work_item_project, monkeypatch, harness, how,
):
    async with api as client:
        agent = await _plant(client, factory_home, factory_work_item_project, monkeypatch, harness=harness)
        # Desktop main's send of the answer claimed the line, and the line never reached the agent.
        first = _new_record()
        assert await _type_line(client, agent, first) == 200
        await _line_never_reaches(client, agent, first, how)
        assert agent.go_used_at() is not None
        assert await _type_line(client, agent) == 409
        assert (await _due(client, agent))["due"] is True
        sent = await client.post(agent.path, headers=START)
        assert sent.status_code == 200, sent.text
        assert sent.json() == {"delivery": "window", "ask_id": agent.sign_off.ask_id, "line": "sign_off"}
        assert agent.go_used_at() is None
        # The window's queued line claims it again, and only once.
        assert await _type_line(client, agent) == 200
        assert await _type_line(client, agent) == 409


@pytest.mark.parametrize("way", ["queued", "typed_just_now"])
async def test_a_hosted_continue_keeps_the_claim_while_the_line_is_on_its_way(
    api, factory_home, factory_work_item_project, monkeypatch, way,
):
    """Desktop main holds the line for unsent text or a dialog, or Cowork's Enter typed it and the hook hasn't reported
    its turn yet: the line may still reach the agent, so Continue re-arms nothing. The read still answers due, so
    Continue works once the line can no longer reach the agent."""
    async with api as client:
        agent = await _plant(client, factory_home, factory_work_item_project, monkeypatch)
        first = _new_record()
        assert await _type_line(client, agent, first) == 200
        if way == "typed_just_now":
            await _line_typed(client, agent, first)
        claimed = agent.go_used_at()
        _refused(await client.post(agent.path, headers=START), 409, CONTINUE_ON_ITS_WAY)
        assert agent.go_used_at() == claimed
        assert await _type_line(client, agent) == 409
        assert await _due(client, agent) == {"due": True, "ask_id": agent.sign_off.ask_id, "line": "sign_off"}
        if way == "queued":
            await _line_never_reaches(client, agent, first, "not_delivered")
        else:
            _submit_check_passes(agent, first)
        sent = await client.post(agent.path, headers=START)
        assert sent.status_code == 200, sent.text
        assert agent.go_used_at() is None


async def test_a_second_hosted_continue_waits_for_the_line_the_first_queued(
    api, factory_home, factory_work_item_project, monkeypatch,
):
    async with api as client:
        agent = await _plant(client, factory_home, factory_work_item_project, monkeypatch)
        first = _new_record()
        assert await _type_line(client, agent, first) == 200
        await _line_never_reaches(client, agent, first, "restarted")
        assert (await client.post(agent.path, headers=START)).status_code == 200
        # The window queues Continue's line, and the person clicks Continue again before it goes.
        assert await _type_line(client, agent) == 200
        claimed = agent.go_used_at()
        _refused(await client.post(agent.path, headers=START), 409, CONTINUE_ON_ITS_WAY)
        assert agent.go_used_at() == claimed
        assert await _type_line(client, agent) == 409


async def test_a_line_an_earlier_launch_left_queued_holds_nothing_after_a_restore(
    api, factory_home, factory_work_item_project, monkeypatch,
):
    """Cowork quit while the line waited in the queue, and a restore opened a new launch, whose desktop main holds no
    line."""
    async with api as client:
        agent = await _plant(client, factory_home, factory_work_item_project, monkeypatch)
        assert await _type_line(client, agent) == 200
        agent.relaunches()
        sent = await client.post(agent.path, headers=START)
        assert sent.status_code == 200, sent.text
        assert sent.json() == {"delivery": "window", "ask_id": agent.sign_off.ask_id, "line": "sign_off"}
        assert await _type_line(client, agent) == 200


async def test_a_line_typed_for_an_earlier_sign_off_holds_nothing(
    api, factory_home, factory_work_item_project, monkeypatch,
):
    """The earlier Sign off's line was typed moments ago, and its turn opened a new sign-off that the person signed off
    too: that typing is no line of the new answer's."""
    async with api as client:
        agent = await _plant(client, factory_home, factory_work_item_project, monkeypatch)
        first = _new_record()
        assert await _type_line(client, agent, first) == 200
        await _line_typed(client, agent, first)
        agent.turn_starts()
        newer = replace(agent, sign_off=agent.opens_sign_off())
        assert (await _answer(client=client, sign_off=newer.sign_off, decision="sign_off")).status == 200
        sent = await client.post(newer.path, headers=START)
        assert sent.status_code == 200, sent.text
        assert sent.json() == {"delivery": "window", "ask_id": newer.sign_off.ask_id, "line": "sign_off"}


async def test_a_hosted_continue_after_the_lines_turn_started_keeps_the_claim(
    api, factory_home, factory_work_item_project, monkeypatch,
):
    async with api as client:
        agent = await _plant(client, factory_home, factory_work_item_project, monkeypatch)
        assert await _type_line(client, agent) == 200
        claimed = agent.go_used_at()
        agent.turn_starts()
        _refused(await client.post(agent.path, headers=START), 409, CONTINUE_NOT_DUE)
        assert agent.go_used_at() == claimed
        assert await _type_line(client, agent) == 409


@pytest.mark.parametrize("earlier", ["none", "a_send_whose_turn_never_ran"])
async def test_a_codex_engine_continue_claims_the_line_and_gives_it_once(
    api, factory_home, factory_work_item_project, monkeypatch, earlier,
):
    async with api as client:
        agent = await _plant(client, factory_home, factory_work_item_project, monkeypatch, harness="codex_engine")
        if earlier != "none":
            # A send claimed the line and queued it, and the task changed after, but the queued turn never ran.
            agent.mark(datetime.now(UTC) - timedelta(minutes=1))
        code = RecordingCode(session_id=agent.session_id, running=False)
        _engine(monkeypatch, code)
        clicked = datetime.now(UTC)
        sent = await client.post(agent.path, headers=START)
        assert sent.status_code == 200, sent.text
        assert sent.json() == {"delivery": "sent", "ask_id": agent.sign_off.ask_id, "line": "sign_off"}
    assert code.took == [(agent.session_id, "started")]
    # The claim is Continue's own, taken before Code took the line.
    claimed = agent.go_used_at()
    assert claimed is not None and clicked <= claimed <= code.changed[agent.session_id]
    # Neither the answer route's retry nor the sweep sends the line again.
    assert send_engine_line(db_uri=agent.db_uri, ask_id=agent.sign_off.ask_id, service=code, credentials=CREDS) is False
    send_due_sign_off_lines(db_uri=agent.db_uri)
    assert code.took == [(agent.session_id, "started")]
    assert agent.go_used_at() == claimed


async def test_the_planted_codex_engine_line_is_one_the_sweep_sends(
    api, factory_home, factory_work_item_project, monkeypatch,
):
    """The planted answer's line stays due, so the sweep sends it, and the test above shows Continue's own claim, not
    the planting, keeps the sweep's line out."""
    async with api as client:
        agent = await _plant(client, factory_home, factory_work_item_project, monkeypatch, harness="codex_engine")
    code = RecordingCode(session_id=agent.session_id, running=False)
    _engine(monkeypatch, code)
    send_due_sign_off_lines(db_uri=agent.db_uri)
    assert code.took == [(agent.session_id, "started")]


@pytest.mark.parametrize("case", ["turn_running", "stopped", "turn_started_after_the_answer"])
async def test_a_codex_engine_continue_refuses_an_agent_that_cant_take_the_line(
    api, factory_home, factory_work_item_project, monkeypatch, case,
):
    async with api as client:
        agent = await _plant(client, factory_home, factory_work_item_project, monkeypatch, harness="codex_engine")
        code = RecordingCode(session_id=agent.session_id, running=case == "turn_running")
        _engine(monkeypatch, code)
        if case == "stopped":
            _set_agent(db_uri=agent.db_uri, session_id=agent.session_id, state="stopped")
        elif case == "turn_started_after_the_answer":
            agent.turn_starts()
        _refused(await client.post(agent.path, headers=START), 409, CONTINUE_NOT_DUE)
    assert code.took == []
    assert agent.go_used_at() is None


@pytest.mark.parametrize("case", ["no_code_service", "no_key"])
async def test_a_codex_engine_continue_without_code_or_a_key_claims_nothing(
    api, factory_home, factory_work_item_project, monkeypatch, case,
):
    async with api as client:
        agent = await _plant(client, factory_home, factory_work_item_project, monkeypatch, harness="codex_engine")
        code = RecordingCode(session_id=agent.session_id, running=False)
        _engine(monkeypatch, None if case == "no_code_service" else code)
        if case == "no_key":
            monkeypatch.setattr(sign_off_line, "desktop_credentials", lambda: replace(CREDS, minds_api_key=""))
        _refused(await client.post(agent.path, headers=START), 503, CONTINUE_UNAVAILABLE)
    assert code.took == []
    assert agent.go_used_at() is None


class _Refusing(RecordingCode):
    """Code that refuses the line's turn with ``error``, after the task read."""

    def __init__(self, *, session_id: str, error: Exception) -> None:
        super().__init__(session_id=session_id, running=False)
        self.error = error

    def queue_turn(self, session_id, prompt, attachments=(), *, factory_input=None, first=False):
        raise NoActiveTurn

    def submit_turn(self, session_id, prompt, credentials, attachments=(), *, factory_input=None):
        raise self.error


@pytest.mark.parametrize("earlier", [None, datetime(2026, 12, 14, 16, 43, tzinfo=UTC)])
async def test_a_codex_engine_continue_whose_send_fails_puts_the_earlier_mark_back(
    api, factory_home, factory_work_item_project, monkeypatch, earlier,
):
    async with api as client:
        agent = await _plant(client, factory_home, factory_work_item_project, monkeypatch, harness="codex_engine")
        agent.mark(earlier)
        _engine(monkeypatch, _Refusing(session_id=agent.session_id, error=RuntimeError("engine closed")))
        _refused(await client.post(agent.path, headers=START), 503, CONTINUE_UNAVAILABLE)
    assert agent.go_used_at() == earlier


class _Deleted(RecordingCode):
    """Code whose task is gone: its read raises ``KeyError``."""

    def get_session(self, session_id):
        raise KeyError(session_id)


@pytest.mark.parametrize("case", ["task_read", "turn_key_error", "turn_records_deleted"])
async def test_a_codex_engine_continue_on_a_deleted_task_answers_records_deleted(
    api, factory_home, factory_work_item_project, monkeypatch, case,
):
    async with api as client:
        agent = await _plant(client, factory_home, factory_work_item_project, monkeypatch, harness="codex_engine")
        code = {
            "task_read": lambda: _Deleted(session_id=agent.session_id, running=False),
            "turn_key_error": lambda: _Refusing(session_id=agent.session_id, error=KeyError(agent.session_id)),
            "turn_records_deleted": lambda: _Refusing(session_id=agent.session_id, error=EngineRecordsDeleted()),
        }[case]()
        _engine(monkeypatch, code)
        _refused(await client.post(agent.path, headers=START), 409, EngineRecordsDeleted.code)
    # A task read that fails claims nothing; a turn Code refuses for good keeps its claim, since nothing reads the line.
    assert (agent.go_used_at() is None) is (case == "task_read")


def _handoff_under_way(agent: _Agent) -> bool:
    """The snapshot's ``SnapshotWorkItem.handoff_under_way`` for the agent's work item."""
    item, = (row for row in read_factory_state(db_uri=agent.db_uri, owner_user_id=OWNER).work_items
             if row.id == agent.item_id)
    return item.handoff_under_way


def _answer_ages(agent: _Agent) -> None:
    """Twice the submit check passes after the answer and any claim of its line."""
    with write_transaction(db_uri=agent.db_uri) as db:
        ask = db.get_one(AskRow, agent.sign_off.ask_id)
        assert ask.answered_at is not None
        ask.answered_at -= 2 * SUBMIT_CHECK
        if ask.go_used_at is not None:
            ask.go_used_at -= 2 * SUBMIT_CHECK


@pytest.mark.parametrize("harness", ["claude_code", "codex_engine"])
async def test_a_sign_offs_line_is_under_way_until_the_agents_next_turn(
    api, factory_home, factory_work_item_project, monkeypatch, harness,
):
    """The person's Sign off leaves the agent idle until its line starts the next turn, so the snapshot says a
    hand-off is under way through that wait."""
    async with api as client:
        agent = await _plant(client, factory_home, factory_work_item_project, monkeypatch, harness=harness)
        assert _handoff_under_way(agent)
        agent.turn_starts(index=2)
        assert not _handoff_under_way(agent)


async def test_a_queued_line_stays_under_way_past_the_submit_check(api, factory_home, factory_work_item_project,
                                                                   monkeypatch):
    """Desktop main holds the line until the tab is free, which may take longer than the submit check."""
    async with api as client:
        agent = await _plant(client, factory_home, factory_work_item_project, monkeypatch)
        record = _new_record()
        assert await _type_line(client, agent, record) == 200
        _answer_ages(agent)
        assert _handoff_under_way(agent)
        await _line_typed(client, agent, record)
        assert _handoff_under_way(agent)
        _submit_check_passes(agent, record)
        assert not _handoff_under_way(agent)


@pytest.mark.parametrize("how", ["restarted", "tab_gone"])
async def test_a_line_that_never_reaches_the_agent_ends_the_hand_off(api, factory_home, factory_work_item_project,
                                                                      monkeypatch, how):
    """Once the line can no longer arrive on its own, Continue carries it, and the work item no longer waits on it."""
    async with api as client:
        agent = await _plant(client, factory_home, factory_work_item_project, monkeypatch)
        record = _new_record()
        assert await _type_line(client, agent, record) == 200
        await _line_never_reaches(client, agent, record, how)
        _answer_ages(agent)
        assert not _handoff_under_way(agent)


async def test_an_unclaimed_line_waits_one_submit_check(api, factory_home, factory_work_item_project, monkeypatch):
    """A line the window never queued stops counting once the submit check has passed since the answer."""
    async with api as client:
        agent = await _plant(client, factory_home, factory_work_item_project, monkeypatch)
        _answer_ages(agent)
        assert not _handoff_under_way(agent)


async def test_a_send_back_sends_no_line_and_holds_no_hand_off(api, factory_home, factory_work_item_project,
                                                               monkeypatch):
    async with api as client:
        agent = await _plant(client, factory_home, factory_work_item_project, monkeypatch, decision="send_back")
        assert not _handoff_under_way(agent)


async def test_a_line_an_earlier_launch_left_queued_holds_no_hand_off_after_a_restore(
    api, factory_home, factory_work_item_project, monkeypatch,
):
    """Cowork quit while the line waited in the queue, and a restore opened a new launch, whose desktop main holds no
    line, so the line arrives only through Continue."""
    async with api as client:
        agent = await _plant(client, factory_home, factory_work_item_project, monkeypatch)
        assert await _type_line(client, agent) == 200
        agent.relaunches()
        _answer_ages(agent)
        assert not _handoff_under_way(agent)
