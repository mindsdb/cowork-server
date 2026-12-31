"""A Pause's note on a Code mode engine agent. A Pause that waits for the running turn queues the fixed text into the
engine at the click, the turn it opens reads as the wrap-up, and its end stops the row (cowork.factory.engine_wrap_up)."""

import threading
from datetime import timedelta
from types import SimpleNamespace

import pytest
from sqlmodel import Session, create_engine, select

from cowork.coding.contracts import CodingEvent, CodingSession, EventType, QueuedInstruction, WorkspaceKind
from cowork.coding.control_errors import NoActiveTurn
from cowork.coding.engines.base import EngineCredentials
from cowork.coding.turns import RunningTurn, TurnExecutor
from cowork.factory import engine_wrap_up, events, session_wrap_up
from cowork.factory.contract import STOP_ALL_NOW_PATH, STOP_NOW_PATH, STOP_READY_PATH, WRAP_UP_TEXT
from cowork.factory.engine_capture import compact_ranges
from cowork.factory.engine_event_map import project_engine_event
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.input_contracts import EngineSubmission
from cowork.factory.models import EngineAdapterCursor, FactoryEventRow, FactorySessionRow
from cowork.factory.stop_commands import StopCommand
from tests.factory.test_stop_commands import HEADERS, agent, desktop  # noqa: F401  (fixture)
from tests.factory.waiting_pause import waiting_pause

CREDENTIALS = EngineCredentials(minds_url="https://minds.test", minds_api_key="key")


class FakeCode:
    """Code's service as the wrap-up uses it: it records each queued instruction, new turn and withdrawn text.
    ``queue`` may start with instructions the user queued before the Stop."""

    def __init__(self, queue: list[QueuedInstruction] | None = None) -> None:
        self.turn_running = True
        self.refusal: str | None = None
        self.queue: list[QueuedInstruction] = list(queue or [])
        self.queued: list[tuple[str, str, EngineSubmission | None]] = []
        self.turns: list[tuple[str, str, EngineCredentials, EngineSubmission | None]] = []
        self.removed: list[str] = []

    def get_session(self, session_id):
        return SimpleNamespace(id=session_id, queued_instructions=list(self.queue), pending_approval=None, pending_question=None)

    def queue_turn(self, session_id, prompt, attachments=(), *, factory_input=None, first=False):
        if self.refusal:
            raise RuntimeError(self.refusal)
        if not self.turn_running:
            # Worded apart from Code's own message, so only the refusal's type sends the text as a new turn.
            raise NoActiveTurn("No turn runs right now")
        instruction = QueuedInstruction(id=f"queued-{len(self.queued)}", prompt=prompt, factory_input=factory_input)
        self.queue.insert(0 if first else len(self.queue), instruction)
        self.queued.append((session_id, prompt, factory_input))

    def submit_turn(self, session_id, prompt, credentials, attachments=(), *, factory_input=None):
        if self.refusal:
            raise RuntimeError(self.refusal)
        self.turns.append((session_id, prompt, credentials, factory_input))

    def withdraw_wrap_up(self, session_id):
        self.removed += [item.id for item in self.queue if item.wrap_up_attempt_id is not None]
        self.queue = [item for item in self.queue if item.wrap_up_attempt_id is None]


@pytest.fixture
def code(monkeypatch):
    fake = FakeCode()
    monkeypatch.setattr(engine_wrap_up, "desktop_code_service", lambda **_: fake)
    monkeypatch.setattr(engine_wrap_up, "desktop_credentials", lambda: CREDENTIALS)
    return fake


def _row(uri: str, session_id: str) -> dict:
    with Session(create_engine(uri)) as db:
        return db.get(FactorySessionRow, session_id).projection


def _stop(client, session_id: str, how: str = "wrap_up") -> dict:
    response = client.post(STOP_NOW_PATH, headers=HEADERS, json={"session_id": session_id, "how": how})
    assert response.status_code == 200, response.text
    return response.json()


def _ready(client) -> dict:
    return client.post(STOP_READY_PATH, headers=HEADERS).json()


def _stopped(uri: str) -> list[tuple[str, str, bool]]:
    return [(r.session_id, r.data["how"], r.data.get("wrote_note", False))
            for r in events_after(db_uri=uri, after=0) if r.kind == "stopped"]


class _CodeLog:
    """The Code store's event log, as the turn executor appends a turn's start to it."""

    def __init__(self) -> None:
        self.events: list[CodingEvent] = []

    def append_event(self, session_id, event, mutate=None):
        self.events.append(event)


def _agent_started(task: CodingSession, turn_id: str, factory_input: EngineSubmission | None) -> CodingEvent:
    """The "Agent started" Code's turn executor records when it starts a queued instruction's turn."""
    log = _CodeLog()
    running = {task.id: RunningTurn(engine=None, turn_id="", thread=threading.Thread(target=lambda: None))}
    executor = TurnExecutor(runtimes=None, store=log, running=running, state_lock=threading.Lock(),
                            get_session=lambda _: task, emit=lambda *_: task, run_next_queued=lambda *_: task,
                            deliver_pending_steer=lambda *_: None)
    executor._activate_turn(task, turn_id, compaction=False, factory_input=factory_input)
    started, = log.events
    return started


class _Engine:
    """Feeds Code's raw events through the engine event map into the journal, as the engine adapter does."""

    def __init__(self, uri: str, session_id: str) -> None:
        self.uri = uri
        with Session(create_engine(uri)) as db:
            self.launch = db.exec(select(FactoryEventRow).where(
                FactoryEventRow.session_id == session_id, FactoryEventRow.kind == "session.launching",
            )).one()
        self.task = CodingSession(
            id=session_id, project_id="project", factory_owned=True, title="Task", model="m", engine_id="codex",
            engine_adapter_version="1", permission_mode="read_only", source_path="/test/source",
            workspace_path="/test/tree", workspace_kind=WorkspaceKind.git_worktree, skill_roots=[],
        )
        # The agent() helper's first turn, already open.
        self.cursor = EngineAdapterCursor(session_id=session_id, last_seq=1, last_at=self.launch.at,
                                          turn_index=1, turn_open=True, turn_id="native-1")
        self.seq = 1
        self.mapped: list[events.FactoryEvent] = []

    def send(self, raw: CodingEvent) -> None:
        """Map one of Code's observations as engine_events does, after engine_capture keeps only the fields the map reads."""
        self.seq += 1
        (_, kept), = compact_ranges([raw.model_copy(update={"seq": self.seq})])
        for saved in kept:
            for event in project_engine_event(task=self.task, launch=self.launch, cursor=self.cursor, raw=saved, gap=False):
                self.mapped.append(event)
                append_event(db_uri=self.uri, event=event)

    def end_turn(self, turn_id: str) -> None:
        self.send(CodingEvent(type=EventType.session, title="Turn finished", phase="completed", turn_id=turn_id,
                              data={"factory_terminal_status": "completed"}))

    def start_queued(self, instruction: QueuedInstruction, turn_id: str) -> None:
        self.send(CodingEvent(type=EventType.user_message, title="You", text=instruction.prompt, phase="completed"))
        self.send(_agent_started(self.task, turn_id, instruction.factory_input))


def test_stop_on_a_working_engine_agent_queues_the_text_once_and_gives_desktop_main_no_command(desktop, factory_home, code):
    uri = factory_home.db_uri
    agent(uri, "engine", harness="codex_engine")
    assert waiting_pause(uri=uri, session_id="engine").commands == []
    (session_id, prompt, submission), = code.queued
    attempt = _row(uri, "engine")["stop_attempt"]
    assert (session_id, prompt) == ("engine", WRAP_UP_TEXT)
    assert submission.wrap_up_attempt_id == attempt["id"] and submission.spans == []
    assert code.turns == []
    row = _row(uri, "engine")
    assert (row["state"], row["line_code"], row["action_code"]) == ("stopping", "stopping_wrap_up", "stop_now")
    assert row["stop_attempt"]["phase"] == "dispatched"
    assert _stop(desktop, "engine")["commands"] == []
    assert _ready(desktop)["commands"] == []
    assert len(code.queued) == 1 and code.turns == []


def test_a_retried_delivery_finds_its_text_queued_and_queues_nothing(desktop, factory_home, code):
    uri = factory_home.db_uri
    agent(uri, "engine", harness="codex_engine")
    waiting_pause(uri=uri, session_id="engine")
    attempt = _row(uri, "engine")["stop_attempt"]
    engine_wrap_up._give_text(db_uri=uri, command=StopCommand(
        session_id="engine", attempt_id=attempt["id"], harness="codex_engine", how="wrap_up", force=False,
        turn_index=1, harness_session_id="conversation", engine_turn_id="native-1",
    ))
    assert len(code.queued) == 1 and code.turns == []


def test_with_no_turn_running_the_text_starts_one_new_turn(desktop, factory_home, code):
    uri = factory_home.db_uri
    agent(uri, "engine", harness="codex_engine")
    code.turn_running = False
    assert waiting_pause(uri=uri, session_id="engine").commands == []
    assert code.queued == []
    (session_id, prompt, credentials, submission), = code.turns
    assert (session_id, prompt, credentials) == ("engine", WRAP_UP_TEXT, CREDENTIALS)
    assert submission.wrap_up_attempt_id == _row(uri, "engine")["stop_attempt"]["id"]
    assert _row(uri, "engine")["stop_attempt"]["phase"] == "dispatched"
    assert _ready(desktop)["commands"] == [] and len(code.turns) == 1


@pytest.mark.parametrize("card", [True, False])
def test_the_queued_text_opens_the_wrap_up_turn_and_its_end_stops_the_row(desktop, factory_home, code, card):
    uri = factory_home.db_uri
    scope = agent(uri, "engine", harness="codex_engine")
    waiting_pause(uri=uri, session_id="engine")
    instruction, = code.queue
    engine = _Engine(uri, "engine")
    engine.end_turn("native-1")
    assert _row(uri, "engine")["state"] == "stopping"
    engine.start_queued(instruction, "native-2")
    started = [event for event in engine.mapped if event.kind == "turn.started"]
    assert [(event.data.turn_index, event.data.opened_by) for event in started] == [(2, "wrap_up")]
    assert _row(uri, "engine")["stop_attempt"]["phase"] == "wrap_up_running"
    if card:
        append_event(db_uri=uri, event=events.ResumeCardWritten(
            **scope, data=events.ResumeCardWrittenData(page_id="page-1", version=1),
        ))
    engine.end_turn("native-2")
    row = _row(uri, "engine")
    assert (row["state"], row["line_code"]) == ("stopped", "stopped_wrote_note" if card else "stopped_no_note")
    assert _stopped(uri) == [("engine", "wrap_up", card)]
    assert len(code.queued) == 1 and code.turns == []


def test_a_users_queued_prompt_still_opens_a_user_turn(desktop, factory_home, code):
    uri = factory_home.db_uri
    agent(uri, "engine", harness="codex_engine")
    engine = _Engine(uri, "engine")
    engine.end_turn("native-1")
    engine.start_queued(QueuedInstruction(id="mine", prompt=WRAP_UP_TEXT), "native-2")
    started, = [event for event in engine.mapped if event.kind == "turn.started"]
    assert started.data.opened_by == "user"


def test_the_text_goes_ahead_of_instructions_the_user_queued_before_the_stop(desktop, factory_home, code):
    uri = factory_home.db_uri
    agent(uri, "engine", harness="codex_engine")
    code.queue = [QueuedInstruction(id="mine", prompt="Then add its test")]
    waiting_pause(uri=uri, session_id="engine")
    assert [(item.prompt, item.wrap_up_attempt_id) for item in code.queue] == [
        (WRAP_UP_TEXT, _row(uri, "engine")["stop_attempt"]["id"]), ("Then add its test", None),
    ]


def test_a_refused_text_is_claimed_again_after_the_retry_wait(desktop, factory_home, code, monkeypatch):
    uri = factory_home.db_uri
    agent(uri, "engine", harness="codex_engine")
    code.refusal = "This coding task is being updated. Try again in a moment"
    assert waiting_pause(uri=uri, session_id="engine").commands == []
    row = _row(uri, "engine")
    assert (row["state"], row["line_code"], row["stop_attempt"]["phase"]) == ("stopping", "stopping_wrap_up", "ready")
    assert _ready(desktop) == {"commands": [], "pending": True, "watches": []}
    assert code.queued == [] and code.turns == []
    code.refusal = None
    monkeypatch.setattr(session_wrap_up, "WRAP_UP_RETRY_AFTER", timedelta(0))
    assert _ready(desktop)["commands"] == []
    (_, prompt, submission), = code.queued
    assert prompt == WRAP_UP_TEXT and submission.wrap_up_attempt_id == _row(uri, "engine")["stop_attempt"]["id"]
    assert _row(uri, "engine")["stop_attempt"]["phase"] == "dispatched"
    assert _ready(desktop)["commands"] == [] and len(code.queued) == 1 and code.turns == []


def test_stop_now_during_an_engine_wrap_up_withdraws_its_queued_text(desktop, factory_home, code):
    uri = factory_home.db_uri
    agent(uri, "engine", harness="codex_engine")
    code.queue = [QueuedInstruction(id="mine", prompt="Then add its test")]
    waiting_pause(uri=uri, session_id="engine")
    instruction = code.queue[0]
    attempt = _row(uri, "engine")["stop_attempt"]["id"]
    assert engine_wrap_up.wrap_up_is_current(db_uri=uri, session_id="engine", attempt_id=attempt) is True
    command, = _stop(desktop, "engine", how="now")["commands"]
    assert (command["harness"], command["how"], command["engine_turn_id"]) == ("codex_engine", "now", "native-1")
    assert [item.id for item in code.queue] == ["mine"] and code.removed == [instruction.id]
    assert engine_wrap_up.wrap_up_is_current(db_uri=uri, session_id="engine", attempt_id=attempt) is False


def test_a_wrap_up_is_current_only_while_its_attempt_is_the_rows_wrap_up(desktop, factory_home, code):
    uri = factory_home.db_uri
    agent(uri, "engine", harness="codex_engine")
    assert engine_wrap_up.wrap_up_is_current(db_uri=uri, session_id="engine", attempt_id="attempt") is False
    _stop(desktop, "engine")
    attempt = _row(uri, "engine")["stop_attempt"]["id"]
    assert engine_wrap_up.wrap_up_is_current(db_uri=uri, session_id="engine", attempt_id=attempt) is True
    assert engine_wrap_up.wrap_up_is_current(db_uri=uri, session_id="engine", attempt_id="another") is False
    assert engine_wrap_up.wrap_up_is_current(db_uri=uri, session_id="nobody", attempt_id=attempt) is False


@pytest.mark.parametrize("status", ["failed", "interrupted"])
def test_a_wrap_up_ends_when_the_turn_it_waits_on_does_not_complete(desktop, factory_home, code, status):
    uri = factory_home.db_uri
    agent(uri, "engine", harness="codex_engine")
    _stop(desktop, "engine")
    attempt = _row(uri, "engine")["stop_attempt"]["id"]
    _Engine(uri, "engine").send(CodingEvent(type=EventType.session, title="Turn finished", phase="completed",
                                            turn_id="native-1", data={"factory_terminal_status": status}))
    row = _row(uri, "engine")
    assert (row["state"], row["stop_attempt"]) == (status, None)
    assert engine_wrap_up.wrap_up_is_current(db_uri=uri, session_id="engine", attempt_id=attempt) is False


def test_stop_on_an_idle_engine_agent_stops_it_with_nothing_sent(desktop, factory_home, code):
    uri = factory_home.db_uri
    agent(uri, "engine", state="idle", harness="codex_engine")
    assert _stop(desktop, "engine")["commands"] == []
    assert _row(uri, "engine")["state"] == "stopped"
    assert _stopped(uri) == [("engine", "wrap_up", False)]
    assert code.queued == [] and code.turns == []


def test_stop_all_wraps_up_a_working_engine_agent_and_stops_an_idle_one(desktop, factory_home, code):
    uri = factory_home.db_uri
    agent(uri, "busy", harness="codex_engine")
    agent(uri, "rest", state="idle", harness="codex_engine")
    response = desktop.post(STOP_ALL_NOW_PATH, headers=HEADERS, json={"how": "wrap_up"})
    assert response.status_code == 200, response.text
    assert [(c["session_id"], c["step"], c["engine_turn_id"]) for c in response.json()["commands"]] == [
        ("busy", "interrupt", "native-1"),
    ]
    assert code.queued == [] and code.turns == []
    assert _row(uri, "busy")["state"] == "stopping"
    assert _row(uri, "rest")["state"] == "stopped"
    assert _stopped(uri) == [("rest", "wrap_up", False)]


def test_stop_all_with_no_body_stops_an_idle_engine_agent_with_no_cancel(desktop, factory_home, code):
    uri = factory_home.db_uri
    agent(uri, "rest", state="idle", harness="codex_engine")
    response = desktop.post(STOP_ALL_NOW_PATH, headers=HEADERS)
    assert response.status_code == 200, response.text
    assert response.json()["commands"] == []
    assert _row(uri, "rest")["state"] == "stopped"
    assert _stopped(uri) == [("rest", "now", False)]
    # The idle agent's stop reserved no cancel: no claim was recorded for it.
    claims = [r.data["outcome"] for r in events_after(db_uri=uri, after=0) if r.kind == "stop.updated"]
    assert claims == [] and code.queued == [] and code.turns == []
