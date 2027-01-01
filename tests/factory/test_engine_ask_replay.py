"""Replayed Codex engine sessions open each Inbox card they should, and close each one as what settled it.

Each case writes the records a Codex engine task writes into a Code store, through CodingService's own record
writers and the engine's own ApprovalBroker and QuestionBroker, which decide every answer. The real
EngineEventAdapter, with EngineAsks as CodingService wires it, drains the records into the Factory store, beside
the Claude Code and MCP asks on the same work items. Each case then proves, from the Factory's asks and events:

- each engine approval and question the case expects opens one card, and no other card opens;
- each close says what settled its card: an Inbox answer reads as the Inbox's, a Chat answer as the Chat's, and
  a Stop, a quit, a crash, the engine's deadline or its withdrawal reads as no one's answer and loses none;
- the Inbox never refuses an answer to an ask that is not the engine's own because an older ask is open, and no
  such ask queues behind only asks the Inbox can't answer or a hand-off card;
- each agent's replayed projection matches the stored one, an agent with no card never needs the person, and a
  closed card leaves no agent waiting and no ask window open.
"""

from __future__ import annotations

import shlex
import threading
from collections import Counter, deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import count
from typing import Any, Literal
from uuid import uuid4

import pytest
from pydantic import BaseModel
from sqlmodel import col, select

from cowork.capability_tokens import SessionScope
from cowork.coding import contracts as code_contracts
from cowork.coding.approvals import ApprovalBroker, read_only_refusal
from cowork.coding.contracts import (
    STOPPING_TASK, ApprovalDecision, CodingEvent, EventType, PendingApproval, PermissionMode, SessionStatus,
)
from cowork.coding.engines.codex_events import map_codex_notification
from cowork.coding.input_request import InputRequest
from cowork.coding.questions import PendingQuestion, QuestionBroker, QuestionResponse
from cowork.coding.service import CodingService
from cowork.coding.service_questions import USER_INPUT_METHOD
from cowork.coding.store import CodingStore
from cowork.coding.turns import RunningTurn, fail_turn, interrupt_turn
from cowork.factory import ask_broker as ask_broker_module
from cowork.factory import engine_events as engine_events_module
from cowork.factory import snapshot as snapshot_module
from cowork.factory.ask_answers import AskError
from cowork.factory.ask_broker import AGENT_INTERRUPTED, COWORK_RESTARTED, HOLD_LOST, get_ask_broker
from cowork.factory.ask_records import NONBLOCKING_ASK_KINDS, Ask, AskOption, AskQuestion, Grant, OpenAsk
from cowork.factory.claude_permission_asks import PermissionWait
from cowork.factory.engine_asks import EngineAsks
from cowork.factory.engine_event_map import settings_event
from cowork.factory.engine_events import EngineEventAdapter
from cowork.factory.event_stream import append_event
from cowork.factory.events import HarnessPick, ReasonData, SessionEnded, SessionLaunching, SessionLaunchingData
from cowork.factory.handoff_answers import answer_gate
from cowork.factory.handoffs import StepDoneInput, step_done
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.mcp_bridge import MAX_MESSAGE_BYTES
from cowork.factory.mcp_questions import QuestionCalls, QuestionError, QuestionHold, QuestionInput, QuestionRequest
from cowork.factory.models import AskRow, FactoryEventRow, FactorySessionRow, MeasurementAskWindow
from cowork.factory.records import launch_pick
from cowork.factory.session_state import SessionProjection, reduce_session
from cowork.factory.snapshot import read_factory_state
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_engine_asks import QUESTIONS, until
from tests.factory.test_engine_events import launch as launch_engine_agent, task as code_task
from tests.support.coding.service_fakes import FakeEngine, service_with
from tests.test_coding_command_approvals import METHOD as COMMAND, request as codex_command

# The owner launch_engine_agent records for every launch.
USER = "user"
FILE_CHANGE = "item/fileChange/requestApproval"
PERMISSIONS = "item/permissions/requestApproval"
ELICITATION = "mcpServer/elicitation/request"
AGENT_ENDED = "Agent ended"
AGENT_RELAUNCHED = "Agent relaunched"
CLOSE_KINDS = ("ask.answered", "ask.withdrawn", "ask.expired")

SECRET_QUESTIONS = {"questions": [
    {"id": "token", "header": "Token", "question": "Paste the deploy token", "isSecret": True},
    {"id": "region", "header": "Region", "question": "Which region?", "isOther": False,
     "options": [{"label": "us-east-1"}, {"label": "eu-west-1"}]},
]}
PICK = [{"index": 0, "values": ["strict"]}, {"index": 1, "text": "Keep the old flags"}]
PICK_IN_CHAT = {"parser": "strict", "notes": "Keep the old flags"}
YES = {"answers": [{"index": 0, "values": ["yes"]}]}
_DECISIONS = {"allow_once": ApprovalDecision.approve_once, "deny": ApprovalDecision.deny}

# What actually settled a card: the user on the Inbox card, the user in the agent's Chat or Terminal, or no
# answer at all. "interrupted" is an ask that the agent's interrupted turn closes, not one of the engine's own.
# "ended" and "relaunched" are the Factory ending or relaunching the agent. "fault" is an Inbox answer the
# engine's waiter dropped when it could not record it.
Outcome = Literal[
    "inbox", "chat", "stop", "quit", "crash", "expiry", "withdrawal", "interrupted", "ended", "relaunched", "fault",
]


def command_request(script: str = "npm test", prefix: list[str] | None = None, **updates: Any) -> dict:
    """Codex's command approval request, which runs in the task's own folder unless ``updates`` name a cwd."""
    return codex_command(script, prefix, **{"cwd": None, **updates})


class CodeRecords:
    """CodingService's own broker callbacks, which write Code's approval and question records, over a bare Code store.

    Borrowing them keeps the replay's records the ones a running task writes. What they read is all
    that is here: the store, the service's lock, and the running turns, whose Stop or quit refuses
    later input.
    """

    _approval_opened = CodingService._approval_opened
    _approval_closed = CodingService._approval_closed
    _question_opened = CodingService._question_opened
    _question_closed = CodingService._question_closed
    _active_command_grants = CodingService._active_command_grants
    _require_active_approval_turn = CodingService._require_active_approval_turn
    _open_approval = staticmethod(CodingService._open_approval)
    _close_approval = staticmethod(CodingService._close_approval)

    def __init__(self, store: CodingStore) -> None:
        self.store = store
        self._lock = threading.RLock()
        self._running: dict[str, RunningTurn] = {}

    def _emit(self, session_id: str, event: CodingEvent, update: Callable | None = None) -> CodingEvent:
        # CodingService also syncs its Task Run, which no Factory reader uses.
        return self.store.append_event(session_id, event, update)


@dataclass
class _OpenInput:
    request: InputRequest
    withdrawn: threading.Event


class ReplayEngine:
    """A Codex engine task's records, written through CodingService's writers over the engine's real brokers.

    Codex's own notifications go through ``map_codex_notification``. The Stop, quit and startup
    markers keep the shapes cowork/coding/service_turns.py and turns.py write. Like LocalCodexClient,
    it opens one input per task at a time and queues the rest. The Inbox's holds resolve the same two
    brokers directly.
    """

    def __init__(self, code: CodingStore, *, approval_timeout: float, question_timeout: float) -> None:
        self.code = code
        self.records = CodeRecords(code)
        self.approvals = ApprovalBroker(
            self._approval_opened, self.records._approval_closed, self.records._active_command_grants,
            is_read_only=lambda session_id: code.load_session(session_id).permission_mode == PermissionMode.read_only,
            on_refuse=lambda session_id, pending: self.records._emit(session_id, read_only_refusal(pending)),
            timeout=approval_timeout,
        )
        self.questions = QuestionBroker(self._question_opened, self.records._question_closed, timeout=question_timeout)
        self._open: dict[str, _OpenInput] = {}
        self._queued: dict[str, deque[tuple[str, dict]]] = {}
        self._turns: dict[str, str] = {}
        self._opened: str | None = None
        self._ids = count(1)

    def _approval_opened(self, session_id: str, pending: PendingApproval) -> None:
        self.records._approval_opened(session_id, pending)
        self._opened = pending.id

    def _question_opened(self, session_id: str, pending: PendingQuestion) -> None:
        self.records._question_opened(session_id, pending)
        self._opened = pending.id

    # The user in the agent's Chat, as Code mode's routes answer.

    def chat_decides(self, session_id: str, decision: ApprovalDecision) -> None:
        pending = self.code.load_session(session_id).pending_approval
        assert pending is not None
        self.approvals.resolve(session_id, pending.id, decision)

    def chat_answers(self, session_id: str, values: dict[str, str]) -> None:
        pending = self.code.load_session(session_id).pending_question
        assert pending is not None
        self.questions.resolve(session_id, pending.id, QuestionResponse(answers={key: [value] for key, value in values.items()}))

    # The task's turns and Codex's own records.

    def codex(self, session_id: str, method: str, **params: Any) -> CodingEvent:
        raw = map_codex_notification(method, params)
        assert raw is not None
        return self.code.append_event(session_id, raw)

    def turn(self, session_id: str, prompt: str) -> None:
        """The user's message, then the engine's new turn."""
        turn_id = f"turn-{next(self._ids)}"
        self._turns[session_id] = turn_id
        self.records._running[session_id] = RunningTurn(engine=None, turn_id=turn_id, thread=threading.current_thread())
        self.code.append_event(
            session_id, CodingEvent(type=EventType.user_message, title="You", text=prompt, phase="completed"),
            lambda current: setattr(current, "status", SessionStatus.running),
        )
        self.codex(session_id, "turn/started", turnId=turn_id)

    def work(self, session_id: str, *commands: str, status: str = "completed") -> None:
        """The agent's own work between asks: its reasoning, each command it runs, and a message."""
        turn_id = self._turns[session_id]
        self.codex(session_id, "item/completed", turnId=turn_id,
                   item={"id": f"item-{next(self._ids)}", "type": "reasoning", "summary": ["Working out the next step"]})
        for command in commands:
            item = {"id": f"item-{next(self._ids)}", "type": "commandExecution",
                    "command": shlex.join(["/bin/zsh", "-lc", command]), "status": "inProgress"}
            self.codex(session_id, "item/started", turnId=turn_id, item=item)
            self.codex(session_id, "item/completed", turnId=turn_id, item={
                **item, "status": status, "exitCode": 0 if status == "completed" else 1, "aggregatedOutput": "output",
            })
        self.codex(session_id, "item/completed", turnId=turn_id,
                   item={"id": f"item-{next(self._ids)}", "type": "agentMessage", "text": "Done with this step."})

    def plan(self, session_id: str, text: str) -> None:
        turn_id = self._turns[session_id]
        self.codex(session_id, "turn/plan/updated", turnId=turn_id, plan=[{"step": text, "status": "inProgress"}])
        self.codex(session_id, "item/completed", turnId=turn_id, item={"id": f"item-{next(self._ids)}", "type": "plan", "text": text})

    def spawn(self, session_id: str, child: str) -> None:
        """A sub-agent the agent starts. Its approvals and questions reach the parent task's own brokers."""
        self.codex(session_id, "item/completed", turnId=self._turns[session_id], item={
            "id": f"item-{next(self._ids)}", "type": "collabAgentToolCall", "tool": "spawnAgent",
            "status": "completed", "receiverThreadIds": [child],
        })

    def review(self, session_id: str, status: str, command: str) -> None:
        """Codex's approval reviewer decides for an Approve for me task, with no card of the engine's own."""
        self.codex(session_id, "item/autoApprovalReview/completed", turnId=self._turns[session_id],
                   reviewId=f"review-{next(self._ids)}", review={"status": status, "rationale": "Checked", "riskLevel": "low"},
                   action={"type": "command", "command": command})

    def end_turn(self, session_id: str, status: str = "completed") -> None:
        self.codex(session_id, "turn/completed", turn={"id": self._turns[session_id], "status": status})
        self.records._running.pop(session_id, None)
        if status == "completed":
            self.code.update_session(session_id, lambda current: setattr(current, "status", SessionStatus.completed))

    def set_mode(self, session_id: str, mode: PermissionMode) -> None:
        """update_session_config: Code records the change and applies it, which forgets remembered grants."""
        values = {"permission_mode": mode}
        changed = settings_event(task=self.code.load_session(session_id), values=values)
        assert changed is not None
        self.code.append_event(session_id, changed, lambda current: CodingService._apply_config_update(current, values))

    # Codex's requests, one open at a time per task.

    def request(self, session_id: str, method: str, params: dict) -> str | None:
        """Codex asks, and gets the id of the approval or question it opened, or None when it opened none.

        A request that arrives while the task's last one is still open waits in the queue.
        """
        active = self._open.get(session_id)
        if active is not None and not active.request.future.done():
            self._queued.setdefault(session_id, deque()).append((method, params))
            return None
        return self._begin(session_id, method, params)

    def next_queued(self, session_id: str) -> str | None:
        """LocalCodexClient's input worker opens the next queued request once the open one has closed."""
        active = self._open.get(session_id)
        assert active is None or active.request.future.done()
        queued = self._queued.get(session_id)
        return self._begin(session_id, *queued.popleft()) if queued else None

    def _begin(self, session_id: str, method: str, params: dict) -> str | None:
        if method == COMMAND and params.get("cwd") is None:
            params = {**params, "cwd": self.code.load_session(session_id).workspace_path}
        withdrawn = threading.Event()
        self._opened = None
        try:
            if method == USER_INPUT_METHOD:
                request = self.questions.begin_request(session_id, params, withdrawn=withdrawn)
            else:
                request = self.approvals.begin_request(session_id, method, params, withdrawn=withdrawn)
        except RuntimeError:
            # A turn that is stopping takes no more input: LocalCodexClient replies with an error.
            return None
        self._open[session_id] = _OpenInput(request=request, withdrawn=withdrawn)
        return self._opened

    def codex_withdraws(self, session_id: str) -> None:
        """Codex's serverRequest/resolved for the open request, as LocalCodexClient handles it.

        LocalCodexClient's disconnect abandons the open request the same way: it marks it withdrawn,
        and both brokers' abandon is their withdraw.
        """
        active = self._open[session_id]
        active.withdrawn.set()
        active.request.withdraw()

    def codex_exits(self, session_id: str, *, failure_first: bool = False) -> None:
        """The Codex process exits: the client abandons the open request, and the turn records its failure.

        ``failure_first`` writes the failure before the abandoned request's record.
        """
        def fail() -> None:
            message = "Codex exited before the turn finished."
            self.code.append_event(session_id, CodingEvent(
                type=EventType.error, title="Coding agent failed", text=message, phase="failed",
            ), lambda current: fail_turn(current, False, message))

        if failure_first:
            fail()
            self.codex_withdraws(session_id)
        else:
            self.codex_withdraws(session_id)
            fail()

    def wait_for(self, session_id: str, title: str) -> None:
        until(lambda: any(event.title == title for event in self.code.events_after(session_id)))

    # Stop, quit and the next start.

    def stop(self, session_id: str, *, between: Callable[[], None] | None = None) -> None:
        """cancel: its marker, then the question's and the approval's cancels as its ExitStack unwinds, then the engine's end.

        ``between`` runs after the marker and before the cancels.
        """
        self.records._running[session_id].cancel_requested = True
        self._queued.pop(session_id, None)
        self.code.append_event(session_id, CodingEvent(
            type=EventType.session, title=STOPPING_TASK, phase="pending",
            text="Cancellation requested. The agent is cleaning up the active turn.",
        ))
        if between is not None:
            between()
        self.questions.cancel_session(session_id)
        self.approvals.cancel_session(session_id)
        self.end_turn(session_id, status="interrupted")
        # A stopped task is no longer running, so the next start marks no interruption for it.
        self.code.update_session(session_id, lambda current: setattr(current, "status", SessionStatus.cancelled))

    def quit(self, session_id: str) -> None:
        """prepare_shutdown: turns.interrupt writes its marker, then the question's cancel and the approval's withdrawal."""
        self.records._running[session_id].cancel_requested = True
        self._queued.pop(session_id, None)
        self.code.append_event(session_id, CodingEvent(
            type=EventType.session, title="Task interrupted", phase="failed",
            text="Cowork closed while this task was running. Send a follow-up to resume from the saved working copy.",
        ), interrupt_turn)
        self.questions.cancel_session(session_id)
        self.approvals.cancel_session(session_id, shutdown=True)

    def record_startup_interruption(self, session_id: str, *, start: int) -> None:
        """Code's startup recovery marks a task whose turn was still running when the last process died."""
        if self.code.load_session(session_id).status not in (SessionStatus.running, SessionStatus.awaiting_approval):
            return
        self.code.append_event(session_id, CodingEvent(
            type=EventType.session, title="Task interrupted", phase="failed",
            text="The app stopped while this task was running. Send a follow-up to resume the same coding session.",
            source_event_id=f"startup-interruption:run-{session_id}:{start}",
        ), interrupt_turn)


def wired_adapter(*, db_uri: str, code: CodingStore, engine: ReplayEngine) -> EngineEventAdapter:
    """The adapter as CodingService.__init__ builds it, over the replay's brokers.

    test_the_replay_wires_the_adapter_and_its_writers_as_codingservice_does checks that the service builds it the same way.
    """
    asks = EngineAsks(approvals=engine.approvals, questions=engine.questions)
    return EngineEventAdapter(db_uri=db_uri, store=code, observe_ask=asks.observe)


def later_clock(by: timedelta) -> type[datetime]:
    """``datetime`` as a module reads it once the wall clock has moved by ``by``, as after a laptop sleeps."""

    class Later(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) + by

    return Later


class _ClaudeObserver:
    """The two calls PermissionWait makes on the Claude hook's observer."""

    def sent_answer(self, key: tuple[int, str], ask_id: str) -> None:
        return None

    def clear_sent(self, key: tuple[int, str], ask_id: str) -> None:
        return None


def _inbox_can_answer(ask: OpenAsk) -> bool:
    """Whether the Inbox can answer this ask at all: it is not tab-only, not secret, and not a hand-off card."""
    return "inbox" in ask.answerable_in and not ask.secret and ask.kind != "next_agent"


@dataclass
class Card:
    """A card the case expects, and what in the end settled its ask."""

    label: str
    engine: bool
    outcome: Outcome | None = None


class Flags(BaseModel):
    """What no case may show. Every count stays zero."""

    false_cards: int = 0
    wrong_closes: int = 0
    lost_answers: int = 0
    mismatches: int = 0
    left_open: int = 0
    duplicates: int = 0
    shape_mismatches: int = 0
    #: Inbox answers to asks that are not the engine's own, refused behind an older ask.
    blocked_others: int = 0
    #: Asks that are not the engine's own, queued behind only asks the Inbox can't answer.
    stuck_others: int = 0
    folded_others: int = 0
    refused_retries: int = 0
    errors: int = 0
    free_needs_you: int = 0
    stuck_needs_you: int = 0
    projection_drift: int = 0
    open_windows: int = 0


class CaseOutcome(BaseModel):
    expected_cards: int
    catches: int
    flags: Flags
    inbox: list[str]
    closes: list[str]


class Replay:
    """One Factory, its Code store and the engine, replayed in one process until a restart replaces the process."""

    def __init__(self, *, home, project: str, monkeypatch, approval_timeout: float, question_timeout: float) -> None:
        run_factory_migrations(db_uri=home.db_uri)
        self.home = home
        self.project = project
        self.monkeypatch = monkeypatch
        self.db_uri = home.db_uri
        self.timeouts = {"approval_timeout": approval_timeout, "question_timeout": question_timeout}
        self.code = CodingStore(home.home / "coding")
        self.engine = ReplayEngine(self.code, **self.timeouts)
        self.adapter = wired_adapter(db_uri=self.db_uri, code=self.code, engine=self.engine)
        self.code.on_event_written = self.adapter.signal
        self.calls = QuestionCalls(db_uri=self.db_uri)
        self.starts = 1
        self.agents: list[str] = []
        self.work_items: dict[str, str | None] = {}
        self.launches: dict[str, int] = {}
        self.cards: dict[str, Card] = {}
        self.inbox_log: list[str] = []
        self.flags = Flags()
        self.stuck_others: set[str] = set()
        self.folded_others: set[str] = set()

    def close(self) -> None:
        if self.code.on_event_written == self.adapter.signal:
            self.code.on_event_written = None

    # Agents and the other asks on their work items.

    def agent(self, name: str, *, mode: PermissionMode = PermissionMode.supervised, work_item: bool = True,
              owned: bool = True) -> str:
        """A Codex engine task: a work item's agent, the coordinator (no work item), or Code mode's own task (not owned)."""
        code_task(code=self.code, project=self.project, name=name, owned=owned)
        # The launch creates the task in its permission mode, before its first record.
        self.code.update_session(name, lambda current: setattr(current, "permission_mode", mode))
        if owned:
            scope = launch_engine_agent(db=self.home, task=self.code.load_session(name), coordinator=not work_item)
            self.work_items[name] = scope["work_item_id"]
            self.launches[name] = self._launch_seq(name)
        self.agents.append(name)
        return name

    def relaunch(self, session_id: str) -> None:
        """The Factory launches the agent's work item again on the same task."""
        append_event(db_uri=self.db_uri, event=SessionLaunching(
            user_id=USER, project_id=self.project, session_id=session_id, work_item_id=self.work_items[session_id],
            harness="codex_engine", source="launcher", data=SessionLaunchingData(
                name="Engine", flow_agent="start_work", mode="manual",
                launch=launch_pick(launched=HarnessPick(harness="codex_engine", mode="manual")), started_by="user",
            ),
        ))
        self.launches[session_id] = self._launch_seq(session_id)

    def end_agent(self, session_id: str) -> None:
        """The Factory ends the agent."""
        append_event(db_uri=self.db_uri, event=SessionEnded(
            user_id=USER, project_id=self.project, session_id=session_id, work_item_id=self.work_items[session_id],
            harness="codex_engine", source="launcher", data=ReasonData(reason="end_agent"),
        ))

    def hand_off(self, session_id: str) -> None:
        """The agent submits its draft and the person signs off, opening the hand-off card to Build."""
        scope = SessionScope(db_uri=self.db_uri, user_id=USER, project_id=self.project,
                             work_item_id=self.work_items[session_id], harness="codex_engine", flow_agent="start_work",
                             launch_mode=None, launch_seq=self.launches[session_id])
        draft = step_done(session_id=session_id, scope=scope,
                          args=StepDoneInput(agent_step="sign_off", summary="The plan is ready"))
        ask_id = draft["gate_ask_id"]
        with read_transaction(db_uri=self.db_uri) as session:
            opened_seq = session.get(AskRow, ask_id).opened_seq
        answer_gate(db_uri=self.db_uri, owner=USER, ask_id=ask_id,
                    body={"decision": "sign_off", "opened_seq": opened_seq})

    def claude_agent(self, name: str, *, work_item_id: str) -> str:
        """A Claude Code agent launched on a work item, beside an engine agent."""
        self.work_items[name] = work_item_id
        self.launches[name] = append_event(db_uri=self.db_uri, event=SessionLaunching(
            user_id=USER, project_id=self.project, session_id=name, work_item_id=work_item_id, harness="claude_code",
            source="launcher", data=SessionLaunchingData(name="Review", flow_agent="review", mode="manual"),
        )).row.seq
        return name

    def claude_permission(self, session_id: str, *, command: str) -> str:
        """A Claude Code permission prompt the window can answer, held by the Claude hook's PermissionWait."""
        broker = get_ask_broker(db_uri=self.db_uri)
        ask_id = str(uuid4())
        grant = Grant(type="command", command=command)
        hold = PermissionWait(broker, ask_id, [], from_subagent=False, observer=_ClaudeObserver(),
                              key=(self.launches[session_id], "conversation"))
        ask = Ask(ask_id=ask_id, kind="permission", summary="Bash", grant=grant, session_id=session_id,
                  work_item_id=self.work_items[session_id], harness="claude_code", answerable_in=["inbox", "tab"])
        admitted = broker.open(ask=ask, user_id=USER, project_id=self.project, source="hook", hold=hold,
                               tool_name="Bash", launch_seq=self.launches[session_id])
        assert admitted is not None
        self.cards[ask_id] = Card(label="claude permission", engine=False)
        return ask_id

    def mcp_question(self, session_id: str, *, text: str, options: list[str]) -> str:
        """An engine agent's ask_user call, opened as QuestionCalls.open opens it, with its ten-minute deadline."""
        now = datetime.now(UTC)
        expires_at = now + timedelta(minutes=10)
        ask_id = str(uuid4())
        ask = Ask(ask_id=ask_id, kind="question", session_id=session_id, harness="codex_engine",
                  work_item_id=self.work_items[session_id], summary=text,
                  questions=[AskQuestion(text=text, options=[AskOption(label=option) for option in options])],
                  answerable_in=["inbox", "tab"], opened_at=now, expires_at=expires_at, expiry_effect="no_answer")
        hold = QuestionHold(ask_id=ask_id, request_id=7, limit=None, on_release=lambda: None,
                            on_unconfirmed=lambda: None)
        admitted = get_ask_broker(db_uri=self.db_uri).open(
            ask=ask, user_id=USER, project_id=self.project, source="mcp", launch_seq=self.launches[session_id],
            hold=hold, tool_name="ask_user",
        )
        assert admitted is not None
        self.cards[ask_id] = Card(label="mcp question", engine=False)
        return ask_id

    def claude_ask_user(self, session_id: str, *, question: str, options: list[str], retry: bool) -> str | None:
        """A Claude Code agent's ask_user call through this process's QuestionCalls, or None when it is refused."""
        scope = SessionScope(db_uri=self.db_uri, user_id=USER, project_id=self.project,
                             work_item_id=self.work_items[session_id], harness="claude_code", flow_agent="review",
                             launch_mode=None, launch_seq=self.launches[session_id])
        label = "ask_user retry" if retry else "ask_user"
        try:
            wait = self.calls.open(session_id=session_id, scope=scope, request=QuestionRequest("bridge", 7, retry),
                                   args=QuestionInput(question=question, options=options))
        except QuestionError as refused:
            self.flags.refused_retries += 1
            self.inbox_log.append(f"{label}: refused {refused}")
            return None
        self.cards[wait.ask_id] = Card(label=label, engine=False)
        return wait.ask_id

    def leave_is_other_out(self, ask_id: str) -> None:
        """Store the ask's questions as a build that had no ``is_other`` wrote them."""
        with write_transaction(db_uri=self.db_uri) as db:
            row = db.get(AskRow, ask_id)
            row.questions = [{key: value for key, value in item.items() if key != "is_other"} for item in row.questions]
            db.add(row)

    def _launch_seq(self, session_id: str) -> int:
        with read_transaction(db_uri=self.db_uri) as db:
            return db.exec(select(FactoryEventRow.seq).where(
                FactoryEventRow.session_id == session_id, FactoryEventRow.kind == "session.launching",
            ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).one()

    # The engine cards the case expects.

    def card(self, key: str | None, label: str) -> str:
        """Expect an engine card for the approval or question ``key`` the engine just opened."""
        assert key is not None, f"the engine opened no {label}"
        self.cards[key] = Card(label=label, engine=True)
        return key

    def settled(self, key: str, outcome: Outcome) -> None:
        self.cards[key].outcome = outcome

    def row(self, key: str) -> AskRow | None:
        with read_transaction(db_uri=self.db_uri) as db:
            return db.exec(select(AskRow).where((AskRow.question_id == key) | (AskRow.ask_id == key))).first()

    def check(self, key: str, **expected: Any) -> None:
        """Compare a card's shape with what the window must show."""
        row = self.row(key)
        assert row is not None, f"no card for {self.cards[key].label}"
        actual = {
            "answerable_in": row.answerable_in, "secret": row.secret, "source": row.source,
            "grant_command": (row.grant or {}).get("command"), "questions": len(row.questions),
            "is_other": [question.get("is_other", True) for question in row.questions],
            "options": [question["options"] for question in row.questions],
        }
        self.flags.shape_mismatches += sum(actual[name] != value for name, value in expected.items())

    @contextmanager
    def code_clock(self, by: timedelta) -> Iterator[None]:
        """Code's wall clock, which stamps every record, moved by ``by``. The engine's timers keep monotonic time."""
        with self.monkeypatch.context() as clock:
            clock.setattr(code_contracts, "datetime", later_clock(by))
            yield

    # The Factory.

    def drain(self, *session_ids: str) -> None:
        """The adapter drains these agents, or every agent."""
        for session_id in session_ids or self.agents:
            self.adapter.drain(session_id=session_id)

    def inbox(self, key: str, body: dict) -> int:
        """The window's answer on the card for ``key``, and the status the Inbox gets."""
        card = self.cards[key]
        row = self.row(key)
        if row is None:
            self.inbox_log.append(f"{card.label}: no card")
            return 404
        try:
            # The window is signed in as the work items' owner, which an MCP question's answer needs.
            get_ask_broker(db_uri=self.db_uri).answer(ask_id=row.ask_id, body=body, owner_for_mcp=lambda: USER)
        except AskError as refused:
            reason = refused.body.get("reason") or refused.body.get("state") or refused.body.get("detail")
            self.inbox_log.append(f"{card.label}: {refused.status_code} {reason}")
            if refused.status_code == 409 and reason == "older_ask_open" and not card.engine:
                self.flags.blocked_others += 1
            return refused.status_code
        except Exception as failed:  # noqa: BLE001 - the route answers any other error with a 500.
            self.inbox_log.append(f"{card.label}: 500 {type(failed).__name__}")
            self.flags.errors += 1
            return 500
        self.inbox_log.append(f"{card.label}: 200")
        return 200

    def inbox_with_fault(self, key: str, body: dict) -> int:
        """The Inbox's answer while the Code store's next "Approval resolved" write fails once."""
        code = self.engine.code
        append = code.append_event
        armed = [True]

        def failing(session_id: str, event: CodingEvent, update=None) -> CodingEvent:
            if armed[0] and event.title == "Approval resolved":
                armed[0] = False
                raise OSError("No space left on device")
            return append(session_id, event, update)

        with self.monkeypatch.context() as fault:
            fault.setattr(code, "append_event", failing)
            return self.inbox(key, body)

    def answered_in_inbox(self, key: str, body: dict) -> int:
        """An Inbox answer to a question the sidecar holds, and the bridge's receipt that confirms it."""
        status = self.inbox(key, body)
        if status == 200:
            get_ask_broker(db_uri=self.db_uri).confirm(ask_id=self.row(key).ask_id)
            self.settled(key, "inbox")
        return status

    def _tab_only(self, key: str) -> bool:
        row = self.row(key)
        return row is not None and "inbox" not in row.answerable_in

    def decide(self, session_id: str, key: str, decision: Literal["allow_once", "deny"]) -> None:
        """The user's answer to an approval: on its Inbox card when the card takes it, otherwise in the agent's Chat.

        A card the Inbox cannot answer shows no buttons there, so the user goes to the Chat at once.
        """
        if not self._tab_only(key) and self.inbox(key, {"decision": decision}) == 200:
            self.settled(key, "inbox")
        else:
            self.engine.chat_decides(session_id, _DECISIONS[decision])
            self.settled(key, "chat")

    def answer(self, session_id: str, key: str) -> None:
        """The user's answer to the parser question: on its Inbox card when the card takes it, otherwise in the Chat."""
        if not self._tab_only(key) and self.inbox(key, {"answers": PICK}) == 200:
            self.settled(key, "inbox")
        else:
            self.engine.chat_answers(session_id, PICK_IN_CHAT)
            self.settled(key, "chat")

    def snapshot(self, *, later: timedelta = timedelta(0)) -> None:
        """The window reads the snapshot, which settles any deadline the Factory's own clock owns."""
        with self.monkeypatch.context() as clock:
            clock.setattr(snapshot_module, "datetime", later_clock(later))
            clock.setattr(ask_broker_module, "datetime", later_clock(later))
            state = read_factory_state(db_uri=self.db_uri, owner_user_id=USER)
        shown = Counter(ask.ask_id for ask in state.open_asks)
        self.flags.duplicates += sum(times - 1 for times in shown.values())
        # The snapshot lists each agent's asks in queue order.
        earlier: dict[str | None, list[OpenAsk]] = {}
        for ask in state.open_asks:
            ahead = earlier.setdefault(ask.session_id, [])
            if ask.source != "engine":
                if ask.repeatedly_asking:
                    self.folded_others.add(ask.ask_id)
                if ask.queue_blocked and not any(_inbox_can_answer(other) for other in ahead):
                    self.stuck_others.add(ask.ask_id)
            if ask.kind not in NONBLOCKING_ASK_KINDS:
                ahead.append(ask)

    def restart(self) -> None:
        """A crash, then the next start in cowork/server.py's order.

        Code's startup recovery marks the tasks it finds running and starts the new adapter, which
        registers itself. The ask broker's recover() then replays each agent with an open engine card
        through it, and closes only what is left. The old process's waiters, brokers, question calls
        and adapter are gone.
        """
        self.close()
        self.starts += 1
        self.code = CodingStore(self.home.home / "coding")
        self.engine = ReplayEngine(self.code, **self.timeouts)
        self.calls = QuestionCalls(db_uri=self.db_uri)
        for session_id in self.agents:
            self.engine.record_startup_interruption(session_id, start=self.starts)
        self.adapter = wired_adapter(db_uri=self.db_uri, code=self.code, engine=self.engine)
        self.code.on_event_written = self.adapter.signal
        # EngineEventAdapter.start registers the adapter; the replay drives its drains itself.
        self.monkeypatch.setitem(engine_events_module._adapters, self.db_uri, self.adapter)
        get_ask_broker(db_uri=self.db_uri).recover()
        self.drain()

    # The count.

    def _agent_checks(self, *, rows: list[AskRow], carded: set[str]) -> None:
        """Replay each launched agent's projection, and read its ask windows.

        An agent with no expected card must never need the person. After any close that leaves an
        agent no blocking ask, it must not still need the person, and a closed ask keeps no open window.
        """
        sessions = list(self.launches)
        open_sessions = {row.session_id for row in rows if row.state == "open"}
        with read_transaction(db_uri=self.db_uri) as db:
            history = {session_id: list(db.exec(select(FactoryEventRow).where(
                FactoryEventRow.session_id == session_id,
            ).order_by(col(FactoryEventRow.seq))).all()) for session_id in sessions}
            stored = {session_id: db.get(FactorySessionRow, session_id) for session_id in sessions}
            windows = {
                (window.session_id, window.ask_id): window
                for window in db.exec(select(MeasurementAskWindow).where(col(MeasurementAskWindow.session_id).in_(sessions)))
            }
        for session_id in sessions:
            projection: SessionProjection | None = None
            entered = False
            for event in history[session_id]:
                if (event.user_id, event.project_id) != (USER, self.project):
                    continue
                updated = reduce_session(projection, event)
                if updated is None:
                    continue
                entered |= updated.state == "needs_you"
                projection = updated
                if event.kind in CLOSE_KINDS and projection.state == "needs_you" and not projection.blocking_asks:
                    self.flags.stuck_needs_you += 1
            if entered and session_id not in carded:
                self.flags.free_needs_you += 1
            row = stored[session_id]
            if projection is not None and row is not None:
                self.flags.projection_drift += projection.state != row.projection["state"]
                if row.projection["state"] == "needs_you" and session_id not in open_sessions:
                    self.flags.stuck_needs_you += 1
        for row in rows:
            window = windows.get((row.session_id, row.ask_id))
            if row.state != "open" and window is not None and window.resolved_at is None:
                self.flags.open_windows += 1

    def outcome(self) -> CaseOutcome:
        with read_transaction(db_uri=self.db_uri) as db:
            rows = list(db.exec(select(AskRow).order_by(col(AskRow.opened_seq))))
            recorded = list(db.exec(select(FactoryEventRow).where(col(FactoryEventRow.kind).startswith("ask."))))
        openings = Counter(event.data["ask_id"] for event in recorded if event.kind == "ask.opened")
        closes = Counter(event.data["ask_id"] for event in recorded if event.kind != "ask.opened")
        reasons = {event.data["ask_id"]: event.data.get("reason") for event in recorded if event.kind == "ask.withdrawn"}
        expected_engine = {key for key, card in self.cards.items() if card.engine}
        found: set[str] = set()
        carded: set[str] = set()
        verdicts: Counter[str] = Counter()
        close_lines = []
        for row in rows:
            if row.handoff is not None:
                # A hand-off card waits for the person's Start; no engine record opens or closes it.
                continue
            original = self.cards.get(row.kept_from)
            if row.kind == "kept_ask" and original is not None and original.outcome in ("expiry", "interrupted"):
                # The copy of an MCP question that its time limit or a quit cut off.
                continue
            key = row.question_id if row.question_id in self.cards else row.ask_id
            card = self.cards.get(key)
            if card is None:
                self.flags.false_cards += 1
                close_lines.append(f"unexpected {row.kind} ({row.source}): {row.state}")
                continue
            found.add(key)
            carded.add(row.session_id)
            assert card.outcome is not None, f"the case never says what settled {card.label}"
            verdict = _verdict(outcome=card.outcome, row=row, reason=reasons.get(row.ask_id))
            verdicts[verdict] += 1
            shown = row.state + (f"/{row.answered_in}" if row.answered_in else "")
            shown += f" · {reasons[row.ask_id]}" if row.ask_id in reasons else ""
            close_lines.append(f"{card.label} [{card.outcome}]: {shown}" + ("" if verdict == "right" else f" ({verdict})"))
        self.flags.duplicates += sum(times - 1 for times in openings.values()) + sum(times - 1 for times in closes.values())
        self.flags.wrong_closes = verdicts["wrong_close"]
        self.flags.lost_answers = verdicts["lost_answer"]
        self.flags.mismatches = verdicts["mismatch"]
        self.flags.left_open = verdicts["left_open"]
        self.flags.stuck_others = len(self.stuck_others)
        self.flags.folded_others = len(self.folded_others)
        self._agent_checks(rows=rows, carded=carded)
        return CaseOutcome(expected_cards=len(expected_engine), catches=len(found & expected_engine), flags=self.flags,
                           inbox=self.inbox_log, closes=close_lines)


def _verdict(*, outcome: Outcome, row: AskRow, reason: str | None) -> str:
    """Whether a card's close says what settled it.

    A wrong close reads as an answer the user never gave there: any answer after a Stop, a quit, a
    crash, the engine's deadline, the engine's own withdrawal, a dropped delivery, or the Factory
    ending or relaunching the agent, and an Inbox answer after a Chat answer. A lost answer is the
    other way round: the user answered, and the record says nobody did.
    """
    if row.state == "open":
        return "left_open"
    if outcome == "inbox":
        return "right" if (row.state, row.answered_in) == ("answered", "inbox") else "lost_answer"
    if outcome == "chat":
        return {"answered_in_tab": "right", "answered": "wrong_close"}.get(row.state, "lost_answer")
    if row.state in ("answered", "answered_in_tab"):
        return "wrong_close"
    expected = {
        "stop": row.state == "withdrawn" and reason == AGENT_INTERRUPTED,
        "interrupted": row.state == "withdrawn" and reason == AGENT_INTERRUPTED,
        "quit": row.state == "withdrawn" and reason == COWORK_RESTARTED,
        "crash": row.state == "withdrawn" and reason == COWORK_RESTARTED,
        "expiry": row.state == "expired",
        "withdrawal": row.state == "withdrawn" and reason not in (AGENT_INTERRUPTED, COWORK_RESTARTED),
        "ended": row.state == "withdrawn" and reason == AGENT_ENDED,
        "relaunched": row.state == "withdrawn" and reason == AGENT_RELAUNCHED,
        "fault": row.state == "withdrawn" and reason == HOLD_LOST,
    }
    return "right" if expected[outcome] else "mismatch"


# The cases. Each one replays what a person and an engine do, in order.


def long_build_chat(r: Replay) -> None:
    agent = r.agent("build")
    e = r.engine
    e.turn(agent, "Look around the repository")
    e.work(agent, "ls", "git status --short", "cat package.json")
    e.end_turn(agent)
    r.drain()
    e.turn(agent, "Check that the site answers")
    e.work(agent, "rg -n fetch src")
    curl = r.card(e.request(agent, COMMAND, command_request("curl -sI https://example.com", prefix=["curl", "-sI"])), "curl")
    r.drain()
    r.check(curl, source="engine", grant_command="curl -sI https://example.com", answerable_in=["inbox", "tab"])
    r.decide(agent, curl, "allow_once")
    e.work(agent, "curl -sI https://example.com")
    # A sandboxed command that needs the network asks as a command, with the host beside it. Its Allow once
    # also grants the network, which the card can't show, so only the agent's Chat answers it.
    fetch = r.card(e.request(agent, COMMAND, command_request(
        "npm view react version", prefix=["npm", "view"], networkApprovalContext={"host": "registry.npmjs.org"},
    )), "npm view")
    r.drain()
    r.check(fetch, grant_command=None, answerable_in=["tab"])
    r.decide(agent, fetch, "allow_once")
    e.work(agent, "npm view react version")
    e.end_turn(agent)
    r.drain()
    e.turn(agent, "Run the tests, then push")
    e.work(agent, "npm ci")
    tests = r.card(e.request(agent, COMMAND, command_request("npm test")), "npm test")
    r.drain()
    r.decide(agent, tests, "allow_once")
    e.work(agent, "npm test")
    push = r.card(e.request(agent, COMMAND, command_request("git push origin HEAD", prefix=["git", "push"])), "git push")
    r.drain()
    r.decide(agent, push, "deny")
    e.end_turn(agent)
    r.drain()


def plan_mode_question(r: Replay) -> None:
    # Start work runs in Plan mode and Read only. Questions are not gated by either.
    agent = r.agent("start", mode=PermissionMode.read_only)
    e = r.engine
    e.turn(agent, "Plan the parser change")
    e.plan(agent, "Read the parser")
    e.work(agent, "rg -n parse src", "cat src/parser.ts")
    question = r.card(e.request(agent, USER_INPUT_METHOD, QUESTIONS), "parser question")
    r.drain()
    r.check(question, source="engine", answerable_in=["inbox", "tab"], secret=False, questions=2, is_other=[False, True],
            options=[[{"label": "fast", "description": "Quick"}, {"label": "strict", "description": "Careful"}], []])
    # Typed text on a question that takes one of its options only, two answers to one question,
    # and a typed answer longer than the engine takes.
    r.inbox(question, {"answers": [{"index": 0, "text": "my own parser"}, {"index": 1, "text": "x"}]})
    r.inbox(question, {"answers": [{"index": 0, "values": ["fast"]}, {"index": 0, "values": ["strict"]}, {"index": 1, "text": "x"}]})
    r.inbox(question, {"answers": [{"index": 0, "values": ["fast"]}, {"index": 1, "text": "x" * 8_001}]})
    r.answer(agent, question)
    e.plan(agent, "Switch to the strict parser")
    e.end_turn(agent)
    r.drain()


def tab_only_approvals(r: Replay) -> None:
    agent = r.agent("build")
    e = r.engine
    e.turn(agent, "Update the lockfile and fetch the schema")
    e.work(agent, "cat package-lock.json")
    files = r.card(e.request(agent, FILE_CHANGE, {"itemId": "patch-1", "reason": "Edit package-lock.json outside the worktree"}),
                   "file change")
    r.drain()
    r.check(files, answerable_in=["tab"])
    r.decide(agent, files, "allow_once")
    e.work(agent)
    network = r.card(e.request(agent, PERMISSIONS, {"reason": "Reach api.example.com", "permissions": {"network": {"enabled": True}}}),
                     "network")
    r.drain()
    r.check(network, answerable_in=["tab"])
    r.decide(agent, network, "deny")
    elicitation = r.card(e.request(agent, ELICITATION, {"serverName": "linear", "message": "Allow the Linear tool?"}),
                         "mcp elicitation")
    r.drain()
    r.check(elicitation, answerable_in=["tab"])
    r.decide(agent, elicitation, "allow_once")
    e.work(agent, "npm run schema")
    e.end_turn(agent)
    r.drain()


def secret_question(r: Replay) -> None:
    agent = r.agent("build")
    e = r.engine
    e.turn(agent, "Deploy the preview")
    e.work(agent, "make build")
    secret = r.card(e.request(agent, USER_INPUT_METHOD, SECRET_QUESTIONS), "secret question")
    r.drain()
    r.check(secret, answerable_in=["tab"], secret=True, questions=2)
    r.inbox(secret, {"answers": [{"index": 0, "text": "not-a-real-token"}, {"index": 1, "values": ["us-east-1"]}]})
    e.chat_answers(agent, {"token": "not-a-real-token", "region": "us-east-1"})
    r.settled(secret, "chat")
    e.work(agent, "make deploy")
    e.end_turn(agent)
    r.drain()


def two_agents_a_subagent_and_the_coordinator(r: Replay) -> None:
    first, second = r.agent("build-a"), r.agent("build-b")
    coordinator = r.agent("coordinator", work_item=False)
    e = r.engine
    for agent in (first, second, coordinator):
        e.turn(agent, "Go on")
    e.spawn(first, "helper-1")
    e.work(first, "npm run build")
    migrate = r.card(e.request(first, COMMAND, command_request("make migrate", prefix=["make", "migrate"])), "make migrate")
    question = r.card(e.request(second, USER_INPUT_METHOD, QUESTIONS), "parser question")
    # The coordinator has no work item, so its asks stay in its own Chat.
    assert e.request(coordinator, COMMAND, command_request("git fetch", prefix=["git", "fetch"])) is not None
    r.drain()
    r.decide(first, migrate, "allow_once")
    e.chat_decides(coordinator, ApprovalDecision.approve_once)
    e.chat_answers(second, PICK_IN_CHAT)
    r.settled(question, "chat")
    assert e.request(coordinator, USER_INPUT_METHOD, QUESTIONS) is not None
    e.work(first, "make migrate")
    r.drain()
    e.chat_answers(coordinator, PICK_IN_CHAT)
    for agent in (first, second, coordinator):
        e.end_turn(agent)
    r.drain()


def claude_and_mcp_asks_beside_engine_asks(r: Replay) -> None:
    agent = r.agent("build")
    claude = r.claude_agent("claude-review", work_item_id=r.work_items[agent])
    e = r.engine
    e.turn(agent, "Fix the flaky test")
    e.work(agent, "npm test")
    r.drain()
    branch = r.mcp_question(agent, text="Which branch should I base this on?", options=["main", "release"])
    deploy = r.claude_permission(claude, command="make deploy")
    lint = r.card(e.request(agent, COMMAND, command_request("make lint", prefix=["make", "lint"])), "make lint")
    r.drain()
    r.snapshot()
    # The agent's older MCP question comes first, so the Inbox cannot answer the approval yet.
    r.decide(agent, lint, "allow_once")
    assert r.inbox(deploy, {"decision": "allow_once"}) == 200
    # The Claude hook confirms the delivered answer.
    get_ask_broker(db_uri=r.db_uri).confirm(ask_id=deploy)
    r.settled(deploy, "inbox")
    e.work(agent, "make lint")
    r.drain()
    # An hour later the Factory's clock expires the MCP question.
    r.snapshot(later=timedelta(hours=1, minutes=5))
    r.settled(branch, "expiry")
    squash = r.mcp_question(agent, text="Squash the commits?", options=["yes", "no"])
    assert r.inbox(squash, YES) == 200
    # The MCP bridge's receipt confirms the delivered answer.
    get_ask_broker(db_uri=r.db_uri).confirm(ask_id=squash)
    r.settled(squash, "inbox")
    second = r.card(e.request(agent, COMMAND, command_request("make deploy", prefix=["make", "deploy"])), "make deploy")
    r.drain()
    ship = r.mcp_question(agent, text="Ship it now?", options=["yes", "no"])
    r.snapshot()
    e.quit(agent)
    r.settled(second, "quit")
    # The quit's turn end withdraws the agent's MCP question, as it did before the engine had cards.
    r.settled(ship, "interrupted")
    r.drain()


def laptop_sleep(r: Replay) -> None:
    agent = r.agent("build")
    e = r.engine
    e.turn(agent, "Run the migration")
    e.work(agent, "cat migrations/0042.sql")
    migrate = r.card(e.request(agent, COMMAND, command_request("make migrate", prefix=["make", "migrate"])), "make migrate")
    r.drain()
    # The laptop sleeps for two hours. The wall clock moves on and the engine's monotonic clock does not,
    # so the engine still waits on the approval when the user wakes it and answers in the Inbox.
    sleep = timedelta(hours=2)
    r.snapshot(later=sleep)
    with r.monkeypatch.context() as clock:
        clock.setattr(ask_broker_module, "datetime", later_clock(sleep))
        r.decide(agent, migrate, "allow_once")
    e.work(agent, "make migrate")
    e.end_turn(agent)
    r.drain()
    r.snapshot(later=sleep)


def read_only_declines(r: Replay) -> None:
    agent = r.agent("build", mode=PermissionMode.read_only)
    e = r.engine
    for prompt in ("Fix the build", "Try again"):
        e.turn(agent, prompt)
        e.work(agent, "npm run build", status="failed")
        assert e.request(agent, COMMAND, command_request("npm install")) is None
        assert e.request(agent, FILE_CHANGE, {"itemId": "patch", "reason": "Edit the lockfile"}) is None
        assert e.request(agent, PERMISSIONS, {"reason": "Reach registry.npmjs.org"}) is None
        assert e.request(agent, ELICITATION, {"serverName": "linear", "message": "Allow the Linear tool?"}) is None
        e.work(agent, "git diff")
        e.end_turn(agent)
        r.drain()


def reviewer_grants(r: Replay) -> None:
    agent = r.agent("build")
    e = r.engine
    e.turn(agent, "Ship the fix")
    e.work(agent, "git status --short")
    e.end_turn(agent)
    # The user switches the agent to Approve for me, and Codex's reviewer decides from then on.
    e.set_mode(agent, PermissionMode.workspace)
    e.turn(agent, "Go on")
    for status, command in (("approved", "npm test"), ("denied", "rm -rf build"), ("approved", "git commit -am fix"),
                            ("timedOut", "curl https://example.com"), ("aborted", "make deploy")):
        e.review(agent, status, command)
        e.work(agent, command, status="completed" if status == "approved" else "declined")
    e.end_turn(agent)
    r.drain()


def remembered_grants(r: Replay) -> None:
    agent = r.agent("build")
    e = r.engine
    e.turn(agent, "Run the tests")
    tests = r.card(e.request(agent, COMMAND, command_request("npm test")), "npm test")
    r.drain()
    # The agent's Chat keeps its "Always allow".
    e.chat_decides(agent, ApprovalDecision.approve_session)
    r.settled(tests, "chat")
    e.work(agent, "npm test")
    # The engine's broker allows each of these by the remembered rule, so Code writes no record and no card opens.
    for script in ("npm test -- --reporter=verbose", "npm test src/parser.test.js", "npm test -- --bail"):
        assert e.request(agent, COMMAND, command_request(script)) is None
        e.work(agent, script)
    r.drain()
    publish = r.card(e.request(agent, COMMAND, command_request("npm publish", prefix=["npm", "publish"])), "npm publish")
    r.drain()
    e.chat_decides(agent, ApprovalDecision.deny)
    r.settled(publish, "chat")
    e.end_turn(agent)
    r.drain()


def code_mode_task(r: Replay) -> None:
    # Code mode's own task has no Factory launch, so its records open no card.
    task = r.agent("code-task", owned=False)
    e = r.engine
    e.turn(task, "Tidy the imports")
    assert e.request(task, COMMAND, command_request("ruff check --fix", prefix=["ruff", "check"])) is not None
    r.drain()
    e.chat_decides(task, ApprovalDecision.approve_once)
    e.work(task, "ruff check --fix")
    assert e.request(task, USER_INPUT_METHOD, QUESTIONS) is not None
    r.drain()
    e.chat_answers(task, PICK_IN_CHAT)
    assert e.request(task, COMMAND, command_request("git push", prefix=["git", "push"])) is not None
    e.stop(task)
    r.drain()


def coordinator_session(r: Replay) -> None:
    coordinator = r.agent("coordinator", work_item=False)
    e = r.engine
    e.turn(coordinator, "Split the epic into work items")
    e.work(coordinator, "gh issue list")
    assert e.request(coordinator, COMMAND, command_request("gh issue create", prefix=["gh", "issue"])) is not None
    r.drain()
    e.chat_decides(coordinator, ApprovalDecision.approve_once)
    assert e.request(coordinator, USER_INPUT_METHOD, QUESTIONS) is not None
    r.drain()
    e.chat_answers(coordinator, PICK_IN_CHAT)
    e.end_turn(coordinator)
    e.turn(coordinator, "One more")
    assert e.request(coordinator, COMMAND, command_request("gh pr list", prefix=["gh", "pr"])) is not None
    e.stop(coordinator)
    e.turn(coordinator, "And another")
    assert e.request(coordinator, USER_INPUT_METHOD, QUESTIONS) is not None
    e.quit(coordinator)
    r.drain()


def plan_mode_without_requests(r: Replay) -> None:
    # Plan mode tells Codex to ask for no approval, so a command the sandbox refuses just fails.
    agent = r.agent("start", mode=PermissionMode.read_only)
    e = r.engine
    e.turn(agent, "Plan the change")
    e.plan(agent, "Read the code")
    e.work(agent, "rg -n TODO src", "npm install", status="declined")
    e.plan(agent, "Propose the change")
    e.end_turn(agent)
    r.drain()


def stop_with_an_open_approval_then_resume(r: Replay) -> None:
    agent = r.agent("build")
    e = r.engine
    e.turn(agent, "Run the tests")
    tests = r.card(e.request(agent, COMMAND, command_request("npm test")), "npm test")
    r.drain()
    r.decide(agent, tests, "allow_once")
    e.work(agent, "npm test")
    e.end_turn(agent)
    e.turn(agent, "Deploy it")
    deploy = r.card(e.request(agent, COMMAND, command_request("make deploy", prefix=["make", "deploy"])), "make deploy")
    r.drain()
    e.stop(agent)
    r.settled(deploy, "stop")
    # The Inbox answers before the adapter reads the Stop.
    r.inbox(deploy, {"decision": "allow_once"})
    r.drain()
    e.turn(agent, "Deploy to staging instead")
    staging = r.card(e.request(agent, COMMAND, command_request("make staging", prefix=["make", "staging"])), "make staging")
    r.drain()
    e.chat_decides(agent, ApprovalDecision.deny)
    r.settled(staging, "chat")
    e.end_turn(agent)
    r.drain()


def stop_drained_between_marker_and_deny(r: Replay) -> None:
    agent = r.agent("build")
    e = r.engine
    e.turn(agent, "Deploy it")
    deploy = r.card(e.request(agent, COMMAND, command_request("make deploy", prefix=["make", "deploy"])), "make deploy")
    r.drain()
    e.stop(agent, between=r.drain)
    r.settled(deploy, "stop")
    r.drain()


def stop_with_an_open_question(r: Replay) -> None:
    agent = r.agent("build")
    e = r.engine
    e.turn(agent, "Pick a parser")
    e.work(agent, "ls src")
    question = r.card(e.request(agent, USER_INPUT_METHOD, QUESTIONS), "parser question")
    r.drain()
    e.stop(agent)
    r.settled(question, "stop")
    r.drain()


def quit_with_an_open_approval_then_restart(r: Replay) -> None:
    agent = r.agent("build")
    e = r.engine
    e.turn(agent, "Deploy it")
    e.work(agent, "make build")
    deploy = r.card(e.request(agent, COMMAND, command_request("make deploy", prefix=["make", "deploy"])), "make deploy")
    r.drain()
    e.quit(agent)
    r.settled(deploy, "quit")
    r.drain()
    r.restart()
    e = r.engine
    e.turn(agent, "Resume the deploy")
    again = r.card(e.request(agent, COMMAND, command_request("make deploy", prefix=["make", "deploy"])), "make deploy again")
    r.drain()
    r.decide(agent, again, "allow_once")
    e.work(agent, "make deploy")
    e.end_turn(agent)
    r.drain()


def quit_with_an_open_question(r: Replay) -> None:
    agent = r.agent("build")
    e = r.engine
    e.turn(agent, "Pick a parser")
    question = r.card(e.request(agent, USER_INPUT_METHOD, QUESTIONS), "parser question")
    r.drain()
    e.quit(agent)
    r.settled(question, "quit")
    r.drain()
    r.restart()


def engine_deadlines(r: Replay) -> None:
    agent = r.agent("build")
    e = r.engine
    e.turn(agent, "Deploy it")
    # The adapter reads the turn first, so the drain below reads the opening well before the engine's deadline.
    r.drain()
    deploy = r.card(e.request(agent, COMMAND, command_request("make deploy", prefix=["make", "deploy"])), "make deploy")
    # Codex asks its question while the approval waits.
    assert e.request(agent, USER_INPUT_METHOD, QUESTIONS) is None
    r.drain()
    e.wait_for(agent, "Approval expired")
    r.settled(deploy, "expiry")
    # The Inbox answers after the engine's deadline, before the adapter reads its record.
    r.inbox(deploy, {"decision": "allow_once"})
    r.drain()
    question = r.card(e.next_queued(agent), "parser question")
    r.drain()
    e.wait_for(agent, "Question cancelled")
    r.settled(question, "expiry")
    r.drain()
    r.snapshot()
    e.end_turn(agent)
    r.drain()


def codex_withdraws(r: Replay) -> None:
    agent = r.agent("build")
    e = r.engine
    e.turn(agent, "Format the code")
    fmt = r.card(e.request(agent, COMMAND, command_request("npm run format", prefix=["npm", "run"])), "npm run format")
    r.drain()
    e.codex_withdraws(agent)
    r.settled(fmt, "withdrawal")
    r.inbox(fmt, {"decision": "allow_once"})
    r.drain()
    question = r.card(e.request(agent, USER_INPUT_METHOD, QUESTIONS), "parser question")
    r.drain()
    e.codex_withdraws(agent)
    r.settled(question, "withdrawal")
    r.drain()
    e.end_turn(agent)
    r.drain()


def chat_first_approvals(r: Replay) -> None:
    agent = r.agent("build")
    e = r.engine
    e.turn(agent, "Clean up")
    clean = r.card(e.request(agent, COMMAND, command_request("make clean", prefix=["make", "clean"])), "make clean")
    r.drain()
    e.chat_decides(agent, ApprovalDecision.deny)
    r.settled(clean, "chat")
    # The Inbox tries to answer before the adapter reads the Chat's answer, then once after.
    r.inbox(clean, {"decision": "allow_once"})
    r.inbox(clean, {"decision": "deny"})
    r.drain()
    r.inbox(clean, {"decision": "allow_once"})
    lint = r.card(e.request(agent, COMMAND, command_request("make lint", prefix=["make", "lint"])), "make lint")
    r.drain()
    e.chat_decides(agent, ApprovalDecision.approve_session)
    r.settled(lint, "chat")
    r.inbox(lint, {"decision": "deny"})
    e.work(agent, "make lint")
    e.end_turn(agent)
    r.drain()


def chat_first_question(r: Replay) -> None:
    agent = r.agent("build")
    e = r.engine
    e.turn(agent, "Pick a parser")
    question = r.card(e.request(agent, USER_INPUT_METHOD, QUESTIONS), "parser question")
    r.drain()
    e.chat_answers(agent, {"parser": "fast", "notes": "From the chat"})
    r.settled(question, "chat")
    r.inbox(question, {"answers": PICK})
    r.drain()
    e.end_turn(agent)
    r.drain()


def crash_before_the_opening_is_read(r: Replay) -> None:
    agent = r.agent("build")
    e = r.engine
    e.turn(agent, "Deploy it")
    e.work(agent, "make build")
    r.drain()
    deploy = r.card(e.request(agent, COMMAND, command_request("make deploy", prefix=["make", "deploy"])), "make deploy")
    # Cowork dies before the adapter reads the approval. The replay finds no waiter for it.
    r.settled(deploy, "crash")
    r.restart()
    e = r.engine
    e.turn(agent, "Pick a parser first")
    question = r.card(e.request(agent, USER_INPUT_METHOD, QUESTIONS), "parser question")
    r.settled(question, "crash")
    r.restart()
    e = r.engine
    e.turn(agent, "Deploy it now")
    again = r.card(e.request(agent, COMMAND, command_request("make deploy", prefix=["make", "deploy"])), "make deploy again")
    r.drain()
    r.decide(agent, again, "deny")
    e.end_turn(agent)
    r.drain()


def crash_after_the_opening_is_read(r: Replay) -> None:
    agent = r.agent("build")
    e = r.engine
    e.turn(agent, "Deploy it")
    deploy = r.card(e.request(agent, COMMAND, command_request("make deploy", prefix=["make", "deploy"])), "make deploy")
    r.drain()
    r.settled(deploy, "crash")
    r.restart()
    r.drain()


def crash_after_the_inbox_answer_reached_the_engine(r: Replay) -> None:
    agent = r.agent("build")
    e = r.engine
    e.turn(agent, "Deploy it")
    deploy = r.card(e.request(agent, COMMAND, command_request("make deploy", prefix=["make", "deploy"])), "make deploy")
    r.drain()
    r.decide(agent, deploy, "allow_once")
    e.work(agent, "make deploy")
    # Cowork dies after the engine took the answer and before the adapter read its record. The next
    # start's recover() replays the record before it closes anything.
    r.restart()


def second_queued_approval(r: Replay) -> None:
    agent = r.agent("build")
    e = r.engine
    e.turn(agent, "Run both checks")
    tests = r.card(e.request(agent, COMMAND, command_request("npm test")), "npm test")
    assert e.request(agent, COMMAND, command_request("npm run lint", prefix=["npm", "run"])) is None
    r.drain()
    r.decide(agent, tests, "allow_once")
    lint = r.card(e.next_queued(agent), "npm run lint")
    r.drain()
    e.chat_decides(agent, ApprovalDecision.deny)
    r.settled(lint, "chat")
    r.inbox(lint, {"decision": "allow_once"})
    e.work(agent, "npm test")
    e.end_turn(agent)
    r.drain()


def inbox_allow_lands_between_the_stop_marker_and_its_cancel(r: Replay) -> None:
    agent = r.agent("build")
    e = r.engine
    e.turn(agent, "Deploy it")
    deploy = r.card(e.request(agent, COMMAND, command_request("make deploy", prefix=["make", "deploy"])), "make deploy")
    r.drain()
    e.stop(agent, between=lambda: r.decide(agent, deploy, "allow_once"))
    r.drain()


def chat_deny_lands_between_the_stop_marker_and_its_cancel(r: Replay) -> None:
    agent = r.agent("build")
    e = r.engine
    e.turn(agent, "Deploy it")
    deploy = r.card(e.request(agent, COMMAND, command_request("make deploy", prefix=["make", "deploy"])), "make deploy")
    r.drain()

    def chat_denies() -> None:
        # Code tags only Stop's own deny, so the Chat's deny after the marker still reads as the Chat's.
        e.chat_decides(agent, ApprovalDecision.deny)
        r.settled(deploy, "chat")

    e.stop(agent, between=chat_denies)
    r.drain()


def a_day_with_one_agent(r: Replay) -> None:
    """Six turns of one agent: Inbox and Chat answers, a queue, a Stop, a crash and a quit."""
    agent = r.agent("build")
    e = r.engine
    e.turn(agent, "Set up the project")
    e.work(agent, "ls", "cat package.json", "npm ci")
    install = r.card(e.request(agent, COMMAND, command_request("npm install left-pad", prefix=["npm", "install"])), "npm install")
    r.drain()
    r.decide(agent, install, "allow_once")
    e.work(agent, "npm install left-pad")
    e.end_turn(agent)
    r.drain()
    e.turn(agent, "Pick the parser, then run the tests and the linter")
    question = r.card(e.request(agent, USER_INPUT_METHOD, QUESTIONS), "parser question")
    r.drain()
    r.answer(agent, question)
    tests = r.card(e.request(agent, COMMAND, command_request("npm test")), "npm test")
    assert e.request(agent, COMMAND, command_request("npm run lint", prefix=["npm", "run"])) is None
    r.drain()
    e.chat_decides(agent, ApprovalDecision.approve_session)
    r.settled(tests, "chat")
    lint = r.card(e.next_queued(agent), "npm run lint")
    r.drain()
    r.decide(agent, lint, "deny")
    e.work(agent, "npm test")
    e.end_turn(agent)
    r.drain()
    e.turn(agent, "Deploy")
    deploy = r.card(e.request(agent, COMMAND, command_request("make deploy", prefix=["make", "deploy"])), "make deploy")
    r.drain()
    e.stop(agent)
    r.settled(deploy, "stop")
    r.inbox(deploy, {"decision": "allow_once"})
    r.drain()
    e.turn(agent, "Deploy to staging")
    staging = r.card(e.request(agent, COMMAND, command_request("make staging", prefix=["make", "staging"])), "make staging")
    r.settled(staging, "crash")
    r.restart()
    e = r.engine
    e.turn(agent, "Try staging again")
    again = r.card(e.request(agent, COMMAND, command_request("make staging", prefix=["make", "staging"])), "make staging again")
    r.drain()
    r.decide(agent, again, "allow_once")
    e.work(agent, "make staging")
    e.end_turn(agent)
    r.drain()
    e.turn(agent, "Wrap up")
    last = r.card(e.request(agent, USER_INPUT_METHOD, QUESTIONS), "last question")
    r.drain()
    e.quit(agent)
    r.settled(last, "quit")
    r.drain()
    r.restart()


def mcp_question_behind_an_open_engine_card(r: Replay) -> None:
    agent = r.agent("build")
    e = r.engine
    e.turn(agent, "Fix the parser, with a helper on the tests")
    e.spawn(agent, "helper-1")
    e.work(agent, "rg -n parse src")
    # The helper's file change reaches the agent's own broker. Its event names no path, so its card is tab-only.
    patch = r.card(e.request(agent, FILE_CHANGE, {"itemId": "helper-patch", "reason": "Edit tests/parser.test.ts"}),
                   "helper file change")
    r.drain()
    branch = r.mcp_question(agent, text="Which branch should I base this on?", options=["main", "release"])
    r.snapshot()
    # The person answers the agent's question in the Inbox first, then the helper's change in the Chat.
    assert r.answered_in_inbox(branch, {"answers": [{"index": 0, "values": ["main"]}]}) == 200
    e.chat_decides(agent, ApprovalDecision.approve_once)
    r.settled(patch, "chat")
    r.drain()
    e.work(agent, "npm test")
    e.end_turn(agent)
    r.drain()


UNTRACKED_EDITS = 20


def every_write_asks_on_an_untracked_folder(r: Replay) -> None:
    # A Factory start works in place. In a folder with no starting commit, Code holds every write for the
    # person (writes_allowed is false), and prepare_launch hands the requests to the person even under
    # Approve for me. So each edit of a build turn is a file-change request.
    agent = r.agent("build", mode=PermissionMode.workspace)
    r.code.update_session(agent, lambda current: setattr(current, "writes_allowed", False))
    e = r.engine
    e.turn(agent, "Build the parser change")
    e.work(agent, "ls src", "cat src/parser.ts")
    for index in range(UNTRACKED_EDITS):
        edit = r.card(e.request(agent, FILE_CHANGE, {"itemId": f"patch-{index}", "reason": f"Edit src/parser/part{index}.ts"}),
                      f"edit {index}")
        r.drain()
        r.check(edit, answerable_in=["tab"])
        r.decide(agent, edit, "allow_once")
        e.work(agent)
        # The adapter keeps up: it reads the Chat's answer before the next edit.
        r.drain()
    ready = r.mcp_question(agent, text="Ready for review?", options=["yes", "not yet"])
    r.snapshot()
    assert r.answered_in_inbox(ready, YES) == 200
    e.end_turn(agent)
    r.drain()


def more_than_ten_engine_openings_in_a_minute(r: Replay) -> None:
    lagging, restarted = r.agent("build-a"), r.agent("build-b")
    e = r.engine
    for agent in (lagging, restarted):
        e.turn(agent, "Run every check")
    r.drain()
    # The adapter lags: eleven requests per agent open and close in the Chat before it drains.
    for agent in (lagging, restarted):
        for index in range(11):
            check = r.card(e.request(agent, COMMAND, command_request(f"make check-{index}", prefix=["make", f"check-{index}"])),
                           f"make check-{index} ({agent})")
            e.chat_decides(agent, ApprovalDecision.approve_once)
            r.settled(check, "chat")
            e.work(agent, f"make check-{index}")
    for agent in (lagging, restarted):
        e.end_turn(agent)
    # build-a's backlog drains at once. Then its ask_user call opens.
    r.drain(lagging)
    question = r.mcp_question(lagging, text="Ship the checks?", options=["yes", "no"])
    r.snapshot()
    assert r.answered_in_inbox(question, YES) == 200
    # Cowork dies before build-b's backlog is read, and the next start's replay reads all of it at once.
    r.restart()
    e = r.engine
    e.turn(restarted, "Ship them")
    r.drain()
    after = r.mcp_question(restarted, text="Ship the checks?", options=["yes", "no"])
    r.snapshot()
    assert r.answered_in_inbox(after, YES) == 200
    e.end_turn(restarted)
    r.drain()


def card_opens_and_closes_in_one_drain(r: Replay) -> None:
    agent = r.agent("build")
    e = r.engine
    e.turn(agent, "Run the tests")
    r.drain()
    tests = r.card(e.request(agent, COMMAND, command_request("npm test")), "npm test")
    # The person answers in the Chat before the adapter reads the request.
    e.chat_decides(agent, ApprovalDecision.approve_once)
    r.settled(tests, "chat")
    r.drain()
    e.work(agent, "npm test")
    e.end_turn(agent)
    r.drain()


def older_question_flows_through_the_edited_shared_code(r: Replay) -> None:
    agent = r.agent("build")
    claude = r.claude_agent("claude-merge", work_item_id=r.work_items[agent])
    e = r.engine
    e.turn(agent, "Merge the release branch")
    r.drain()
    # An MCP question with options still takes a typed answer.
    branch = r.mcp_question(agent, text="Which branch should I base this on?", options=["main", "release"])
    assert r.answered_in_inbox(branch, {"answers": [{"index": 0, "text": "Base it on develop"}]}) == 200
    # An answer too large for the bridge is refused before anything is reserved, and a short one then goes through.
    notes = r.mcp_question(agent, text="Paste the release notes", options=[])
    assert r.inbox(notes, {"answers": [{"index": 0, "text": "x" * (MAX_MESSAGE_BYTES + 1)}]}) == 413
    assert r.answered_in_inbox(notes, {"answers": [{"index": 0, "text": "Fixes the parser"}]}) == 200
    e.end_turn(agent)
    r.drain()
    # A Claude Code agent's ask_user call, stored by a build whose questions carry no is_other, then a crash.
    first = r.claude_ask_user(claude, question="Squash the commits?", options=["yes", "no"], retry=False)
    assert first is not None
    r.leave_is_other_out(first)
    r.restart()
    r.settled(first, "crash")
    # The bridge retries the call whose response the crash lost.
    retry = r.claude_ask_user(claude, question="Squash the commits?", options=["yes", "no"], retry=True)
    assert retry is not None
    assert r.answered_in_inbox(retry, YES) == 200


def question_open_across_a_sleep_then_codex_withdraws(r: Replay) -> None:
    withdrawn, exited = r.agent("build-a"), r.agent("build-b")
    e = r.engine
    keys = {}
    for agent in (withdrawn, exited):
        e.turn(agent, "Pick a parser")
        keys[agent] = r.card(e.request(agent, USER_INPUT_METHOD, QUESTIONS), f"parser question ({agent})")
    r.drain()
    # The laptop sleeps two hours. Code's wall clock moves on; the engine's question timer counts
    # monotonic time and does not, so neither question has expired when Codex lets go of it.
    with r.code_clock(timedelta(hours=2)):
        e.codex_withdraws(withdrawn)
        r.settled(keys[withdrawn], "withdrawal")
        e.codex_exits(exited)
        r.settled(keys[exited], "withdrawal")
        r.drain()
        e.work(withdrawn, "ls src")
        e.end_turn(withdrawn)
        r.drain()


def question_expires_after_the_clock_steps_back(r: Replay) -> None:
    agent = r.agent("build")
    e = r.engine
    e.turn(agent, "Pick a parser")
    r.drain()
    question = r.card(e.request(agent, USER_INPUT_METHOD, QUESTIONS), "parser question")
    r.drain()
    # The clock syncs two hours back while the question waits. The engine's own timer still fires on time.
    with r.code_clock(-timedelta(hours=2)):
        e.wait_for(agent, "Question cancelled")
        r.settled(question, "expiry")
        r.drain()
        e.end_turn(agent)
        r.drain()


def factory_ends_or_relaunches_the_agent_with_an_open_engine_card(r: Replay) -> None:
    ended, relaunched, asked = r.agent("build-a"), r.agent("build-b"), r.agent("build-c")
    e = r.engine
    for agent in (ended, relaunched, asked):
        e.turn(agent, "Deploy it")
    deploy = r.card(e.request(ended, COMMAND, command_request("make deploy", prefix=["make", "deploy"])), "make deploy")
    staging = r.card(e.request(relaunched, COMMAND, command_request("make staging", prefix=["make", "staging"])), "make staging")
    question = r.card(e.request(asked, USER_INPUT_METHOD, QUESTIONS), "parser question")
    r.drain()
    r.end_agent(ended)
    r.settled(deploy, "ended")
    # The person still finds the request in the ended agent's Chat and allows it.
    e.chat_decides(ended, ApprovalDecision.approve_once)
    r.relaunch(relaunched)
    r.settled(staging, "relaunched")
    # The old launch's turn stops, which denies its open request after the relaunch.
    e.stop(relaunched)
    r.end_agent(asked)
    r.settled(question, "ended")
    e.chat_answers(asked, PICK_IN_CHAT)
    r.drain()


def agent_turn_fails_or_codex_exits_with_an_open_card(r: Replay) -> None:
    agents = [r.agent(f"build-{name}") for name in "abcde"]
    e = r.engine
    for agent in agents:
        e.turn(agent, "Deploy it")
    first, second, third, fourth, fifth = agents
    keys = [
        r.card(e.request(first, COMMAND, command_request("make deploy", prefix=["make", "deploy"])), "make deploy (exit)"),
        r.card(e.request(second, COMMAND, command_request("make deploy", prefix=["make", "deploy"])), "make deploy (failure first)"),
        r.card(e.request(third, USER_INPUT_METHOD, QUESTIONS), "parser question (exit)"),
        r.card(e.request(fourth, USER_INPUT_METHOD, QUESTIONS), "parser question (failure first)"),
        r.card(e.request(fifth, COMMAND, command_request("make deploy", prefix=["make", "deploy"])), "make deploy (failed turn)"),
    ]
    r.drain()
    # Codex exits. LocalCodexClient abandons the open request, and the turn records its failure, in either order.
    e.codex_exits(first)
    e.codex_exits(second, failure_first=True)
    e.codex_exits(third)
    e.codex_exits(fourth, failure_first=True)
    # Codex ends the turn failed while its request is still open, and the person then allows it in the Chat.
    e.end_turn(fifth, status="failed")
    r.drain()
    e.chat_decides(fifth, ApprovalDecision.approve_once)
    for key in keys:
        r.settled(key, "withdrawal")
    r.drain()


def inbox_delivery_fails_with_an_unexpected_error(r: Replay) -> None:
    agent = r.agent("build")
    e = r.engine
    e.turn(agent, "Deploy it")
    deploy = r.card(e.request(agent, COMMAND, command_request("make deploy", prefix=["make", "deploy"])), "make deploy")
    r.drain()
    # The Code store cannot write the engine's "Approval resolved" while the Inbox's allow reaches it.
    # The engine's waiter closes with a decline and no record, and the card closes as the lost hold.
    assert r.inbox_with_fault(deploy, {"decision": "allow_once"}) == 409
    r.settled(deploy, "fault")
    e.work(agent, "make status")
    lint = r.card(e.request(agent, COMMAND, command_request("make lint", prefix=["make", "lint"])), "make lint")
    r.drain()
    r.decide(agent, lint, "allow_once")
    e.work(agent, "make lint")
    branch = r.mcp_question(agent, text="Which branch next?", options=["main", "release"])
    assert r.answered_in_inbox(branch, {"answers": [{"index": 0, "values": ["main"]}]}) == 200
    e.end_turn(agent)
    r.drain()


def stop_or_chat_answer_then_quit_before_the_adapter_drains(r: Replay) -> None:
    stopped, approved, answered, quitted = r.agent("build-a"), r.agent("build-b"), r.agent("build-c"), r.agent("build-d")
    e = r.engine
    for agent in (stopped, approved, answered, quitted):
        e.turn(agent, "Deploy it")
    deploy = r.card(e.request(stopped, COMMAND, command_request("make deploy", prefix=["make", "deploy"])), "make deploy (stop)")
    staging = r.card(e.request(approved, COMMAND, command_request("make staging", prefix=["make", "staging"])), "make staging (chat)")
    question = r.card(e.request(answered, USER_INPUT_METHOD, QUESTIONS), "parser question (chat)")
    release = r.card(e.request(quitted, COMMAND, command_request("make release", prefix=["make", "release"])), "make release (chat, quit)")
    r.drain()
    # The person stops one agent and answers the others in their Chats. Cowork then dies, or quits,
    # before the adapter reads any of it. The next start's recover() replays each agent first, so the
    # Stop's card reads as the interruption and each Chat answer as answered there.
    e.stop(stopped)
    r.settled(deploy, "stop")
    e.chat_decides(approved, ApprovalDecision.approve_once)
    r.settled(staging, "chat")
    e.chat_answers(answered, PICK_IN_CHAT)
    r.settled(question, "chat")
    e.chat_decides(quitted, ApprovalDecision.deny)
    r.settled(release, "chat")
    e.quit(quitted)
    r.restart()


# The Inbox's queue beside other harnesses: an older ask the Inbox can't answer, or a hand-off card,
# leaves the agent's later asks free for the Inbox.


def a_claude_permission_turns_tab_only_then_its_agent_asks(r: Replay) -> None:
    agent = r.agent("build")
    claude = r.claude_agent("claude-review", work_item_id=r.work_items[agent])
    e = r.engine
    e.turn(agent, "Fix the flaky test")
    e.work(agent, "npm test")
    r.drain()
    deploy = r.claude_permission(claude, command="make deploy")
    # Claude Code's hook call ends before anyone answers (PermissionWait.disconnect), so only its Terminal still asks.
    get_ask_broker(db_uri=r.db_uri).release(ask_id=deploy)
    r.check(deploy, answerable_in=["tab"])
    squash = r.claude_ask_user(claude, question="Squash the commits?", options=["yes", "no"], retry=False)
    assert squash is not None
    r.snapshot()
    first = r.answered_in_inbox(squash, YES)
    # The person allows the command in Claude Code's Terminal, and the hook that reports it closes the ask there.
    get_ask_broker(db_uri=r.db_uri).answered_in_tab(ask_id=deploy, source="hook")
    r.settled(deploy, "chat")
    if first != 200:
        assert r.answered_in_inbox(squash, YES) == 200
    e.end_turn(agent)
    r.drain()


def the_agent_asks_while_its_hand_off_card_waits(r: Replay) -> None:
    agent = r.agent("start")
    e = r.engine
    e.turn(agent, "Plan the parser change")
    e.work(agent, "rg -n parse src")
    r.drain()
    # The agent hands off to Build. Its next-agent card waits for the person's Start while the agent keeps working.
    r.hand_off(agent)
    flags = r.mcp_question(agent, text="Should Build keep the old flags?", options=["yes", "no"])
    r.snapshot()
    if r.answered_in_inbox(flags, YES) != 200:
        # Only the hand-off's Start closes the card ahead of it, so the question waits out its ten minutes.
        r.snapshot(later=timedelta(minutes=11))
        r.settled(flags, "expiry")
    e.end_turn(agent)
    r.drain()


def the_agent_asks_while_its_secret_engine_question_waits(r: Replay) -> None:
    agent = r.agent("build")
    e = r.engine
    e.turn(agent, "Deploy the preview, with a helper on the release notes")
    e.spawn(agent, "helper-1")
    e.work(agent, "make build")
    # The agent's own secret question waits in its Chat, while the helper's ask_user call asks something else.
    secret = r.card(e.request(agent, USER_INPUT_METHOD, SECRET_QUESTIONS), "secret question")
    r.drain()
    r.check(secret, answerable_in=["tab"], secret=True)
    notes = r.mcp_question(agent, text="Publish the release notes too?", options=["yes", "no"])
    r.snapshot()
    first = r.answered_in_inbox(notes, YES)
    e.chat_answers(agent, {"token": "not-a-real-token", "region": "us-east-1"})
    r.settled(secret, "chat")
    if first != 200:
        assert r.answered_in_inbox(notes, YES) == 200
    e.work(agent, "make deploy")
    e.end_turn(agent)
    r.drain()


@dataclass(frozen=True)
class Case:
    play: Callable[[Replay], None]
    approval_timeout: float = 3600
    question_timeout: float = 3600


CASES = [
    Case(long_build_chat),
    Case(plan_mode_question),
    Case(tab_only_approvals),
    Case(secret_question),
    Case(two_agents_a_subagent_and_the_coordinator),
    Case(claude_and_mcp_asks_beside_engine_asks),
    Case(laptop_sleep),
    Case(read_only_declines),
    Case(reviewer_grants),
    Case(remembered_grants),
    Case(code_mode_task),
    Case(coordinator_session),
    Case(plan_mode_without_requests),
    Case(stop_with_an_open_approval_then_resume),
    Case(stop_drained_between_marker_and_deny),
    Case(stop_with_an_open_question),
    Case(quit_with_an_open_approval_then_restart),
    Case(quit_with_an_open_question),
    Case(engine_deadlines, approval_timeout=1.0, question_timeout=1.2),
    Case(codex_withdraws),
    Case(chat_first_approvals),
    Case(chat_first_question),
    Case(crash_before_the_opening_is_read),
    Case(crash_after_the_opening_is_read),
    Case(crash_after_the_inbox_answer_reached_the_engine),
    Case(second_queued_approval),
    Case(inbox_allow_lands_between_the_stop_marker_and_its_cancel),
    Case(chat_deny_lands_between_the_stop_marker_and_its_cancel),
    Case(a_day_with_one_agent),
    Case(mcp_question_behind_an_open_engine_card),
    Case(every_write_asks_on_an_untracked_folder),
    Case(more_than_ten_engine_openings_in_a_minute),
    Case(card_opens_and_closes_in_one_drain),
    Case(older_question_flows_through_the_edited_shared_code),
    Case(question_open_across_a_sleep_then_codex_withdraws),
    Case(question_expires_after_the_clock_steps_back, question_timeout=2.0),
    Case(factory_ends_or_relaunches_the_agent_with_an_open_engine_card),
    Case(agent_turn_fails_or_codex_exits_with_an_open_card),
    Case(inbox_delivery_fails_with_an_unexpected_error),
    Case(stop_or_chat_answer_then_quit_before_the_adapter_drains),
    Case(a_claude_permission_turns_tab_only_then_its_agent_asks),
    Case(the_agent_asks_while_its_hand_off_card_waits),
    Case(the_agent_asks_while_its_secret_engine_question_waits),
]


def test_the_replay_wires_the_adapter_and_its_writers_as_codingservice_does(factory_home, tmp_path):
    run_factory_migrations(db_uri=factory_home.db_uri)
    service = service_with(tmp_path, FakeEngine(), factory_db_uri=factory_home.db_uri)
    observe = service.engine_events.observe_ask
    assert isinstance(observe.__self__, EngineAsks) and observe.__func__ is EngineAsks.observe
    assert vars(observe.__self__) == {"_approvals": service.approvals, "_questions": service.questions}
    # The service's brokers write through the same record writers the replay borrows.
    assert [callback.__func__ for callback in (
        service.approvals._on_open, service.approvals._on_close, service.approvals._get_command_grants,
        service.questions._on_open, service.questions._on_close,
    )] == [CodeRecords._approval_opened, CodeRecords._approval_closed, CodeRecords._active_command_grants,
           CodeRecords._question_opened, CodeRecords._question_closed]


@pytest.mark.parametrize("case", CASES, ids=[case.play.__name__ for case in CASES])
def test_each_engine_ask_opens_one_card_that_closes_as_what_settled_it(
    case, factory_home, factory_work_item_project, monkeypatch,
):
    replay = Replay(home=factory_home, project=factory_work_item_project, monkeypatch=monkeypatch,
                    approval_timeout=case.approval_timeout, question_timeout=case.question_timeout)
    try:
        case.play(replay)
        replay.drain()
        replay.snapshot()
        outcome = replay.outcome()
    finally:
        replay.close()
    assert (outcome.catches, outcome.flags) == (outcome.expected_cards, Flags()), outcome
