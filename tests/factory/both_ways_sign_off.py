"""Both ways for the Sign off line: every sign-off a flow agent reaches, answered through the routes desktop calls.

A cell (``SignOffCell``) is one work kind, one agent of that kind's flow that opens a sign-off (every one but Answer;
the coordinator is in no flow), the agent's harness, whether Build and Debug are offered the draft PR tool, the
person's answers in order, and what the agent is doing when the person answers. ``CELLS`` holds every such cell with
one answer, Sign off, or Send back where the answer route takes it (Start work and the writers). ``EDGE_CELLS`` adds a
Sign off while a Codex engine agent's turn runs, a Sign off to a stopped agent, a second Sign off on the same ask, and
a Sign off on an ask already sent back.

Each cell plants its agent on a new work item as a go joins it (``work_items.start_work_item`` and the launcher's
``session.launching``), after the writer a Send back runs again when the agent is a later one. The agent opens its
sign-off with ``step_done``, as its MCP call does, and each answer goes through the answer route. Then desktop main's
send queue asks twice to type the line into the agent's hosted tab, through the send record route. A recorder
stands over the answer route's send of a Codex engine agent's line (``ask_routes.send_engine_sign_off_line_now``):
it records that the route scheduled it and, where the head has the send, runs it with a Code service that records
each line it takes. The sweep after a credential push runs after it, where the head has one. The cell's outcome
(``SignOffOutcome``) records each receipt's status and ``continue_line``, the asks open on the work item after the
answers, how many of the two creates were accepted, whether the route scheduled an engine send, and each line Code
took.

The module imports only what 4ce9ed78f had, and reads each name the head added with ``getattr`` or guards its
import. test_sign_off_both_ways.py runs it at the head. The same module ran in an export of 4ce9ed78f, which sends no
line, to capture fixtures/sign_off_both_ways_4ce9ed78f.json: run there as a test file, with SIGN_OFF_BOTH_WAYS_CAPTURE
naming the fixture's path and SIGN_OFF_BOTH_WAYS_COMMIT the commit, ``test_capture_outcomes`` runs every cell, each
kind's cells and the edge cells in a Cowork home of their own (``CELL_GROUPS``), and writes the fixture once all of them
ran.
"""

import importlib
import os
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, get_args
from uuid import uuid4

import httpx
import pytest
from pydantic import BaseModel, ConfigDict

from cowork import app_secret
from cowork.capability_tokens import SessionScope
from cowork.coding.contracts import SessionStatus
from cowork.coding.control_errors import NoActiveTurn
from cowork.factory import ask_routes, send_record_contracts
from cowork.factory.ask_records import Harness
from cowork.factory.contract import FACTORY_SEND_RECORD_PATH
from cowork.factory.event_stream import append_event
from cowork.factory.events import HarnessPick, SessionLaunching, SessionLaunchingData
from cowork.factory.handoffs import StepDoneInput, first_writer, flow_agents, step_done
from cowork.factory.library import publish_pending_page
from cowork.factory.models import AskRow, FactorySessionRow
from cowork.factory.records import launch_pick
from cowork.factory.session_launches import active_launch_in_transaction
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_contracts import PR_FIX, WRITERS, FlowAgent, WorkItemCreate, WorkKind
from cowork.factory.work_items import create_work_item_in_transaction, start_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_start_box
from tests.factory.draft_pr_tool import offer_draft_pr
from tests.factory.test_launch_go import HANDOFF, OWNER
from tests.factory.test_start_box import START
from tests.support.coding.service_fakes import CREDS

try:
    sign_off_line = importlib.import_module("cowork.factory.sign_off_line")
except ModuleNotFoundError:
    # The base sends no line.
    sign_off_line = None
#: The answer route's own send of a Codex engine agent's line, read before any cell stands a recorder over it.
_SEND_NOW = getattr(ask_routes, "send_engine_sign_off_line_now", None)

api = test_start_box.api

#: The harnesses a cell's agent runs on, in ``CELLS`` order.
HARNESSES: tuple[Harness, ...] = get_args(Harness)
#: The agents whose sign-off the answer route takes Send back on (``handoff_answers._decide``).
SEND_BACK_AGENTS: frozenset[FlowAgent] = frozenset({"start_work", *WRITERS})
#: The fixed line, which the base names nowhere.
SIGN_OFF_LINE = getattr(send_record_contracts, "SIGN_OFF_LINE",
                        "Sign off is recorded. Read sign_off with work_item_get and go on.")
#: Desktop main's headers on a send record write: the window's and the launch's app secret.
MAIN = {**START, app_secret.HEADER: HANDOFF.app_secret}
#: The capture's settings: the fixture's path, and the commit the run is at.
CAPTURE_PATH_VAR = "SIGN_OFF_BOTH_WAYS_CAPTURE"
CAPTURE_COMMIT_VAR = "SIGN_OFF_BOTH_WAYS_COMMIT"

Decision = Literal["sign_off", "send_back"]
AgentState = Literal["idle", "turn_running", "stopped"]
CodeTook = Literal["queued", "started"]


class SignOffCell(BaseModel):
    """One sign-off, its agent's harness and state, the draft PR tool's offer, and the person's answers in order."""

    model_config = ConfigDict(frozen=True)

    work_kind: WorkKind
    flow_agent: FlowAgent
    harness: Harness
    draft_pr: bool
    decisions: tuple[Decision, ...]
    agent: AgentState = "idle"


class AnswerResult(BaseModel):
    """One answer route call's status, and its receipt's ``continue_line``. A receipt with none, as the base's,
    reads False."""

    status: int
    continue_line: bool


class OpenAsk(BaseModel):
    """An ask open on the cell's work item, and the agent it names: a next-agent ask's proposal, or a hand-off's."""

    model_config = ConfigDict(frozen=True)

    kind: str
    flow_agent: FlowAgent | None


class SignOffOutcome(BaseModel):
    """What one cell's answers did."""

    cell: SignOffCell
    answers: list[AnswerResult]
    open_asks: list[OpenAsk]
    #: How many of desktop main's two ``sign_off_delivery`` creates for the sign-off the send record route accepted.
    deliveries_accepted: int
    #: Whether the answer route scheduled the sidecar's send of a Codex engine agent's line.
    engine_send_scheduled: bool
    #: How Code took each line the sidecar sent, after the route's send and a sweep.
    engine_lines: list[CodeTook]

    @property
    def lines(self) -> int:
        """Every line the agent got, typed or given by the sidecar."""
        return self.deliveries_accepted + len(self.engine_lines)


class SignOffOutcomes(BaseModel):
    """A fixture: every cell's outcome in ``ALL_CELLS`` order, with the commit they ran at."""

    commit: str
    outcomes: list[SignOffOutcome]


def _sign_off_agents(kind: WorkKind) -> tuple[FlowAgent, ...]:
    """The agents of ``kind``'s flow that open a sign-off: every one but Answer."""
    return tuple(agent for agent in flow_agents(kind) if agent != "answer")


CELLS = [
    SignOffCell(work_kind=kind, flow_agent=agent, harness=harness, draft_pr=draft_pr, decisions=(decision,))
    for kind in get_args(WorkKind) for agent in _sign_off_agents(kind)
    for decision in (("sign_off", "send_back") if agent in SEND_BACK_AGENTS else ("sign_off",))
    for harness in HARNESSES for draft_pr in (False, True)
]
EDGE_CELLS = [
    *(SignOffCell(work_kind=kind, flow_agent=agent, harness="codex_engine", draft_pr=draft_pr, decisions=("sign_off",),
                  agent=state)
      for state in ("turn_running", "stopped")
      for kind, agent, draft_pr in (("feature", "review", False), ("pr_review", "pr_review", False),
                                    ("debug", "debug", True))),
    SignOffCell(work_kind="feature", flow_agent="review", harness="claude_code", draft_pr=False,
                decisions=("sign_off",), agent="stopped"),
    *(SignOffCell(work_kind="feature", flow_agent="review", harness=harness, draft_pr=False,
                  decisions=("sign_off", "sign_off")) for harness in HARNESSES),
    *(SignOffCell(work_kind="feature", flow_agent="review", harness=harness, draft_pr=False,
                  decisions=("send_back", "sign_off")) for harness in ("claude_code", "codex_engine")),
]
ALL_CELLS = [*CELLS, *EDGE_CELLS]
#: The cells that run in one Cowork home, each on a work item of its own: each kind's, and the edge cells.
CELL_GROUPS: dict[str, list[SignOffCell]] = {
    **{kind: [cell for cell in CELLS if cell.work_kind == kind] for kind in get_args(WorkKind)},
    "edge": EDGE_CELLS,
}


def cell_id(cell: SignOffCell) -> str:
    draft = "draft-pr" if cell.draft_pr else "no-draft-pr"
    return f"{cell.work_kind}-{cell.flow_agent}-{cell.harness}-{draft}-{'-then-'.join(cell.decisions)}-{cell.agent}"


class RecordingCode:
    """The part of Code's service the sidecar gives a line to, recording how each task took each one. The cell's
    own task runs a turn or none, as the cell says, and queues the line behind a running turn or starts a turn on it,
    as Code does. Every other task, an earlier cell's, runs none and last changed when its line went."""

    def __init__(self, *, session_id: str, running: bool) -> None:
        self.session_id = session_id
        self.running = running
        self.took: list[tuple[str, CodeTook]] = []
        self.changed = {session_id: datetime.now(UTC)}

    def _running(self, session_id: str) -> bool:
        return self.running and session_id == self.session_id

    def get_session(self, session_id: str) -> SimpleNamespace:
        status = SessionStatus.running if self._running(session_id) else SessionStatus.completed
        changed = self.changed.get(session_id, datetime.now(UTC))
        return SimpleNamespace(id=session_id, status=status, updated_at=changed, queued_instructions=[])

    def _took(self, session_id: str, how: CodeTook) -> None:
        self.took.append((session_id, how))
        self.changed[session_id] = datetime.now(UTC)

    def queue_turn(self, session_id: str, prompt: str, attachments=(), *, factory_input=None, first=False):
        if not self._running(session_id):
            raise NoActiveTurn
        assert prompt == SIGN_OFF_LINE
        self._took(session_id, "queued")

    def submit_turn(self, session_id: str, prompt: str, credentials, attachments=(), *, factory_input=None):
        assert prompt == SIGN_OFF_LINE
        self._took(session_id, "started")


def _launch(*, db_uri: str, project_id: str, item_id: str, session_id: str, harness: Harness,
            flow_agent: FlowAgent) -> None:
    """The launcher's launch of ``flow_agent`` on ``harness``, with the start's picks, so it writes a session
    record."""
    pick = HarnessPick(harness=harness, mode="manual", launch_mode="own_login" if harness == "claude_code" else None)
    append_event(db_uri=db_uri, event=SessionLaunching(
        user_id=OWNER, project_id=project_id, session_id=session_id, harness_session_id=session_id,
        work_item_id=item_id, harness=harness, source="launcher", data=SessionLaunchingData(
            name=f"{flow_agent}-{session_id[:8]}", flow_agent=flow_agent, launch_mode=pick.launch_mode, mode="manual",
            launch=launch_pick(launched=pick), started_by="user",
        ),
    ))


def plant_agent(*, db_uri: str, project_id: str, cell: SignOffCell) -> tuple[str, str]:
    """A new work item of the cell's kind, joined by the cell's agent as a go joins it; the item's id and the agent's
    session. A later agent's item also holds the launch of the writer a Send back runs again, as its flow ran it."""
    with write_transaction(db_uri=db_uri) as db:
        item = create_work_item_in_transaction(
            session=db, owner_user_id=OWNER, project_id=project_id,
            item=WorkItemCreate(title="Retry the sync job", work_kind=cell.work_kind),
            branch="fix/sync-retry" if cell.work_kind == PR_FIX else None,
        )
    assert item.notes_page_id is not None
    publish_pending_page(db_uri=db_uri, page_id=item.notes_page_id)
    writer = first_writer(cell.work_kind) if cell.flow_agent in WRITERS else None
    if writer is not None and writer != cell.flow_agent:
        _launch(db_uri=db_uri, project_id=project_id, item_id=item.id, session_id=str(uuid4()), harness=cell.harness,
                flow_agent=writer)
    session_id = str(uuid4())
    start_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=item.id, session_id=session_id,
                    flow_step=cell.flow_agent, launch_id=f"go-{session_id}", start_line="Go on with the work item.")
    _launch(db_uri=db_uri, project_id=project_id, item_id=item.id, session_id=session_id, harness=cell.harness,
            flow_agent=cell.flow_agent)
    return item.id, session_id


def open_sign_off(*, db_uri: str, project_id: str, item_id: str, session_id: str, flow_agent: FlowAgent) -> AskRow:
    """The agent's ``step_done`` on its sign-off, as its MCP call makes it; the sign-off it opened."""
    with read_transaction(db_uri=db_uri) as db:
        launch = active_launch_in_transaction(session=db, session_id=session_id)
    assert launch is not None
    scope = SessionScope(db_uri=db_uri, user_id=OWNER, project_id=project_id, work_item_id=item_id,
                         harness=launch.harness, flow_agent=flow_agent, launch_mode=launch.data.get("launch_mode"),
                         launch_seq=launch.seq)
    receipt = step_done(session_id=session_id, scope=scope,
                        args=StepDoneInput(agent_step="sign_off", summary="Two findings, both fixed."))
    with read_transaction(db_uri=db_uri) as db:
        return db.get(AskRow, receipt["gate_ask_id"])


def _set_agent(*, db_uri: str, session_id: str, state: AgentState) -> None:
    """Put the agent's row in Stopped, as a Stop's events would. A running turn is Code's to know."""
    if state != "stopped":
        return
    with write_transaction(db_uri=db_uri) as db:
        row = db.get(FactorySessionRow, session_id)
        assert row is not None
        row.projection = {**row.projection, "state": "stopped", "state_since": datetime.now(UTC).isoformat()}
        db.add(row)


async def _answer(*, client: httpx.AsyncClient, sign_off: AskRow, decision: Decision) -> AnswerResult:
    body = {"decision": decision, "opened_seq": sign_off.opened_seq}
    if decision == "send_back":
        body["note"] = "Retry three times before failing."
    answered = await client.post(f"/api/v1/factory/asks/{sign_off.ask_id}/answer", headers=START, json=body)
    receipt = answered.json()
    return AnswerResult(status=answered.status_code,
                        continue_line=isinstance(receipt, dict) and receipt.get("continue_line", False) is True)


async def _deliveries(*, client: httpx.AsyncClient, ask_id: str, session_id: str) -> int:
    """How many of desktop main's two creates of a ``sign_off_delivery`` record for the sign-off were accepted."""
    accepted = 0
    for _ in range(2):
        created = await client.put(FACTORY_SEND_RECORD_PATH.replace("{record_id}", f"rec_{uuid4().hex}"), headers=MAIN,
                                   json={"state": "queued", "session_id": session_id, "box": "sign_off_delivery",
                                         "text": SIGN_OFF_LINE, "ask_id": ask_id})
        accepted += created.status_code == 200
    return accepted


def _open_asks(*, db_uri: str, item_id: str, session_id: str) -> list[OpenAsk]:
    asks = [ask for ask in read_factory_state(db_uri=db_uri).open_asks
            if ask.work_item_id == item_id or ask.session_id == session_id]
    named = [OpenAsk(kind=ask.kind, flow_agent=(ask.proposal.flow_agent if ask.proposal is not None
                                                else ask.handoff.flow_agent if ask.handoff is not None else None))
             for ask in asks]
    return sorted(named, key=lambda ask: (ask.kind, ask.flow_agent or ""))


async def run_sign_off_cell(
    *, client: httpx.AsyncClient, db_uri: str, project_id: str, cell: SignOffCell, monkeypatch: pytest.MonkeyPatch,
) -> SignOffOutcome:
    """Plant the cell's agent on a work item of its own, open its sign-off, answer it, try to type its line, and
    record what happened to it."""
    offer_draft_pr(monkeypatch, offered=cell.draft_pr)
    item_id, session_id = plant_agent(db_uri=db_uri, project_id=project_id, cell=cell)
    code = RecordingCode(session_id=session_id, running=cell.agent == "turn_running")
    scheduled: list[str] = []

    def record_engine_send(**call) -> None:
        scheduled.append(call["ask_id"])
        if _SEND_NOW is not None:
            _SEND_NOW(**call)

    monkeypatch.setattr(ask_routes, "send_engine_sign_off_line_now", record_engine_send, raising=False)
    if sign_off_line is not None:
        monkeypatch.setattr(sign_off_line, "desktop_code_service", lambda **_: code)
        monkeypatch.setattr(sign_off_line, "desktop_credentials", lambda: CREDS)
    sign_off = open_sign_off(db_uri=db_uri, project_id=project_id, item_id=item_id, session_id=session_id,
                              flow_agent=cell.flow_agent)
    _set_agent(db_uri=db_uri, session_id=session_id, state=cell.agent)
    answers = [await _answer(client=client, sign_off=sign_off, decision=decision) for decision in cell.decisions]
    accepted = await _deliveries(client=client, ask_id=sign_off.ask_id, session_id=session_id)
    sweep = getattr(sign_off_line, "send_due_sign_off_lines", None)
    if sweep is not None:
        sweep(db_uri=db_uri)
    return SignOffOutcome(
        cell=cell, answers=answers, open_asks=_open_asks(db_uri=db_uri, item_id=item_id, session_id=session_id),
        deliveries_accepted=accepted, engine_send_scheduled=sign_off.ask_id in scheduled,
        engine_lines=[how for took_by, how in code.took if took_by == session_id],
    )


async def run_sign_off_cells(
    *, client: httpx.AsyncClient, db_uri: str, project_id: str, cells: list[SignOffCell],
    monkeypatch: pytest.MonkeyPatch,
) -> list[SignOffOutcome]:
    """Run each of ``cells`` in one Cowork home, in order."""
    return [await run_sign_off_cell(client=client, db_uri=db_uri, project_id=project_id, cell=cell,
                                    monkeypatch=monkeypatch) for cell in cells]


def sign_off_fixture(*, commit: str, outcomes: list[SignOffOutcome]) -> SignOffOutcomes:
    """``outcomes`` as a fixture, in ``ALL_CELLS`` order."""
    order = {cell: index for index, cell in enumerate(ALL_CELLS)}
    return SignOffOutcomes(commit=commit, outcomes=sorted(outcomes, key=lambda outcome: order[outcome.cell]))


_captured: list[SignOffOutcome] = []


@pytest.fixture(scope="module")
def _capture_file():
    """Write the fixture once every cell ran, and nothing when one failed or was left out."""
    yield
    if len(_captured) == len(ALL_CELLS):
        fixture = sign_off_fixture(commit=os.environ[CAPTURE_COMMIT_VAR], outcomes=_captured)
        Path(os.environ[CAPTURE_PATH_VAR]).write_text(fixture.model_dump_json(indent=2) + "\n", encoding="utf-8")


@pytest.mark.skipif(CAPTURE_PATH_VAR not in os.environ, reason=f"captures the fixture only with {CAPTURE_PATH_VAR} set")
@pytest.mark.parametrize("group", CELL_GROUPS)
async def test_capture_outcomes(api, factory_home, factory_work_item_project, monkeypatch, _capture_file, group):
    async with api as client:
        _captured.extend(await run_sign_off_cells(
            client=client, db_uri=factory_home.db_uri, project_id=factory_work_item_project, cells=CELL_GROUPS[group],
            monkeypatch=monkeypatch,
        ))
