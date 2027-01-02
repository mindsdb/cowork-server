"""The person's Pause on an agent inside a turn: a key stops the turn, then the agent writes its note
(cowork.factory.wrap_up_interrupt), on every harness and in either order of the key's receipt and the turn's end."""

import pytest
from sqlmodel import Session, create_engine, select

from cowork.factory import events
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Ask, Grant, Handoff
from cowork.factory.contract import STOP_NOW_PATH, STOP_OBSERVATION_PATH, STOP_READY_PATH, WRAP_UP_TEXT
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.models import AskRow, FactoryInterventionRecordRow, FactorySessionRow, FactoryTurnRecordRow
from cowork.factory.records import launch_pick
from cowork.factory.session_wrap_up import text_typed
from tests.factory.both_ways_wrap_up_limit import World
from tests.factory.test_engine_wrap_up import code  # noqa: F401 - fixture
from tests.factory.test_stop_commands import HEADERS, desktop  # noqa: F401 - fixture

TABS = ["claude_code", "codex_tab"]
STREAMS = ["codex_engine", "anton"]


class PauseWorld(World):
    """The routes' world, with the person's own Pause and the ends a key makes."""

    def pause(self, name: str) -> dict | None:
        response = self.client.post(STOP_NOW_PATH, headers=HEADERS, json={"session_id": name, "how": "wrap_up"})
        assert response.status_code == 200, response.text
        return next(iter(response.json()["commands"]), None)

    def row(self, name: str) -> dict:
        with Session(create_engine(self.uri)) as db:
            return db.get(FactorySessionRow, name).projection

    def shown(self, name: str) -> tuple[str, str, str | None]:
        row = self.row(name)
        return row["state"], row["line_code"], row["action_code"]

    def unfinished(self, name: str) -> str | None:
        row = self.row(name)
        return row["line_args"]["cause"] if row["line_code"] == "stop_wrap_up_unfinished" else None

    def refused(self, command: dict, outcome: str) -> int:
        """The status of a receipt the sidecar may refuse."""
        step = {"step": command["step"]} if command.get("step") else {}
        return self.client.post(STOP_OBSERVATION_PATH, headers=HEADERS, json={
            "session_id": command["session_id"], "attempt_id": command["attempt_id"], "outcome": outcome,
            "at": self.at.isoformat(), **step,
        }).status_code

    def send_key(self, command: dict) -> None:
        assert (command["how"], command["step"], command["force"]) == ("wrap_up", "interrupt", False)
        self.receipt(command, "authorized")
        self.receipt(command, "dispatched")

    def interrupted(self, scope: dict, index: int, *, source: str | None = None, reason: str = "interrupt",
                    historical: bool = False) -> None:
        append_event(db_uri=self.uri, event=events.TurnEnded(
            **scope, source=source or events.STREAM_SOURCES.get(scope["harness"], "hook"),
            harness_session_id="conversation", at=self.at,
            data=events.TurnEndedData(turn_index=index, reason=reason, historical=historical),
        ))

    def card(self, scope: dict) -> None:
        append_event(db_uri=self.uri, event=events.ResumeCardWritten(
            **scope, at=self.at, data=events.ResumeCardWrittenData(page_id="page-1", version=1),
        ))

    def pending(self) -> bool:
        return self.client.post(STOP_READY_PATH, headers=HEADERS).json()["pending"]

    def interventions(self, name: str) -> list[str]:
        with Session(create_engine(self.uri)) as db:
            return [row.kind for row in db.exec(select(FactoryInterventionRecordRow).where(
                FactoryInterventionRecordRow.session_id == name))]

    def stops(self) -> list[tuple[str, bool]]:
        return [(r.data["how"], r.data.get("wrote_note", False))
                for r in events_after(db_uri=self.uri, after=0) if r.kind == "stopped"]


@pytest.fixture
def world(desktop, factory_home, monkeypatch, code) -> PauseWorld:  # noqa: F811 - the imported fixtures
    return PauseWorld(client=desktop, uri=factory_home.db_uri, monkeypatch=monkeypatch)


@pytest.mark.parametrize("order", ["receipt-first", "end-first"])
@pytest.mark.parametrize("harness", TABS)
def test_pause_stops_the_running_turn_at_once_then_the_agent_writes_its_note(world, harness, order):
    scope = world.agent("build", harness=harness)
    key = world.pause("build")
    assert (key["step"], key["turn_index"]) == ("interrupt", 1)
    assert world.shown("build") == ("stopping", "stopping_turn", "stop_now")
    world.receipt(key, "authorized")
    if order == "receipt-first":
        world.receipt(key, "dispatched")
        assert world.shown("build") == ("stopping", "stopping_turn", "stop_now") and world.pending()
    world.interrupted(scope, 1)
    if order == "end-first":
        assert world.refused(key, "dispatched") == 409
    assert world.shown("build") == ("stopping", "stopping_wrap_up", "stop_now")
    note = world.claim("build")
    assert (note["step"], note["attempt_id"], note["turn_index"]) == ("note", key["attempt_id"], 1)
    world.receipt(note, "authorized")
    world.receipt(note, "dispatched")
    world.turn(scope, 2, opened_by="wrap_up", prompt=WRAP_UP_TEXT)
    assert world.shown("build") == ("stopping", "stopping_wrap_up", "stop_now")
    world.card(scope)
    world.end(scope, 2)
    assert world.shown("build") == ("stopped", "stopped_wrote_note", "resume")
    assert world.stops() == [("wrap_up", True)]


@pytest.mark.parametrize("receipt", ["dispatched", "awaiting_confirmation"])
def test_pause_cancels_a_code_mode_turn_then_the_sidecar_gives_the_text(world, code, receipt):  # noqa: F811
    scope = world.agent("engine", harness="codex_engine")
    key = world.pause("engine")
    assert (key["step"], key["engine_turn_id"]) == ("interrupt", "native-1")
    assert code.queued == [] and code.turns == []
    world.receipt(key, "authorized")
    world.receipt(key, receipt)
    assert world.row("engine")["stop_attempt"]["phase"] == "dispatched"
    world.interrupted(scope, 1)
    assert world.shown("engine") == ("stopping", "stopping_wrap_up", "stop_now")
    code.turn_running = False
    assert world.claim("engine") is None
    (_, prompt, _, submission), = code.turns
    assert (prompt, submission.wrap_up_attempt_id) == (WRAP_UP_TEXT, key["attempt_id"])
    world.turn(scope, 2, opened_by="wrap_up", prompt=prompt)
    world.card(scope)
    world.end(scope, 2)
    assert world.shown("engine") == ("stopped", "stopped_wrote_note", "resume")


@pytest.mark.parametrize("harness", STREAMS)
def test_a_cancelled_stream_turn_leaves_the_row_pausing_never_stopped(world, harness):
    scope = world.agent("stream", harness=harness)
    key = world.pause("stream")
    assert key["harness"] == harness
    world.interrupted(scope, 1)
    assert world.shown("stream") == ("stopping", "stopping_wrap_up", "stop_now")
    assert world.stops() == []


def test_the_agent_lists_end_of_the_turn_counts_when_no_hook_reported_it(world):
    scope = world.agent("build")
    world.send_key(world.pause("build"))
    assert world.row("build")["seen_hook"] is True
    world.interrupted(scope, 1, source="agent_view", reason="unknown")
    assert world.claim("build")["step"] == "note"


def test_background_work_the_turn_left_does_not_hold_the_note(world):
    scope = world.agent("build")
    world.pause("build")
    append_event(db_uri=world.uri, event=events.TurnEnded(
        **scope, source="hook", harness_session_id="conversation", at=world.at,
        data=events.TurnEndedData(turn_index=1, reason="stop", background_tasks=events.BackgroundTasks(count=1)),
    ))
    assert world.shown("build") == ("stopping", "stopping_wrap_up", "stop_now")
    assert world.claim("build")["step"] == "note"


@pytest.mark.parametrize("decision", ["allow", "deny"])
def test_an_open_permission_holds_the_key_and_an_allowed_tool_runs_first(world, decision):
    scope = world.agent("build")
    world.ask(scope, "ask-1")
    assert world.pause("build") is None
    assert world.shown("build") == ("needs_you", "stop_wrap_up_waits_ask", "stop_now")
    with Session(create_engine(world.uri)) as db:
        opened = max(int(seq) for seq in db.get(FactorySessionRow, "build").projection["blocking_asks"])
    append_event(db_uri=world.uri, event=events.AskAnswered(**scope, source="hook", at=world.at, data=events.AskAnsweredData(
        ask_id="ask-1", opened_seq=opened, decision=decision, answered_in="tab",
    )))
    assert world.shown("build") == ("stopping", "stopping_turn", "stop_now")
    if decision == "allow":
        assert world.claim("build") is None
        append_event(db_uri=world.uri, event=events.ToolUsed(**scope, source="hook", at=world.at, data=events.ToolUsedData(
            tool_name="Write", tool_use_id="tool-ask-1", success=True,
        )))
    assert world.claim("build")["step"] == "interrupt"


@pytest.mark.parametrize("opens", ["before", "after"])
@pytest.mark.parametrize("harness", [*TABS, *STREAMS])
def test_an_open_sign_off_holds_no_key_and_stays_in_the_inbox(world, harness, opens):
    scope = world.agent("signer", harness=harness)

    def sign_off() -> None:
        append_event(db_uri=world.uri, event=events.AskOpened(**scope, source="mcp", at=world.at, data=events.AskOpenedData(
            ask_id="sign-off", kind="sign_off", summary="Start Build?", answerable_in=["inbox"],
        )))

    if opens == "before":
        sign_off()
    assert world.pause("signer")["step"] == "interrupt"
    if opens == "after":
        sign_off()
    assert world.shown("signer") == ("stopping", "stopping_turn", "stop_now")
    world.interrupted(scope, 1)
    assert world.shown("signer") == ("stopping", "stopping_wrap_up", "stop_now")
    assert [ask["ask_id"] for ask in world.row("signer")["released_asks"].values()] == ["sign-off"]


def _limit_resumed(world, scope) -> None:
    append_event(db_uri=world.uri, event=events.LimitResumed(**scope, source="hook", at=world.at, data=events.NoData()))


@pytest.mark.parametrize("prompt_first", [True, False], ids=["prompt-then-resumed", "resumed-then-prompt"])
def test_a_usage_limit_holds_the_key_until_the_turn_goes_on(world, prompt_first):
    scope = world.agent("build")
    world.limit(scope)
    assert world.pause("build") is None
    assert world.shown("build") == ("limit_reached", "stop_wrap_up_waits_limit", None)
    if prompt_first:
        # Claude Code's own continuation, which its hook reports as the user's.
        world.turn(scope, 2)
        _limit_resumed(world, scope)
    else:
        _limit_resumed(world, scope)
        assert world.shown("build") == ("stopping", "stopping_turn", "stop_now")
        world.turn(scope, 2)
    key = world.claim("build")
    assert (key["step"], key["turn_index"]) == ("interrupt", 2)


def test_a_limit_that_cut_the_turn_after_the_key_went_gets_a_new_key_when_it_passes(world):
    scope = world.agent("build")
    world.send_key(world.pause("build"))
    world.limit(scope)
    world.advance(600)
    assert world.pending() and world.unfinished("build") is None
    _limit_resumed(world, scope)
    assert world.claim("build")["step"] == "interrupt"


def test_a_pause_before_the_start_line_stops_the_first_turn(world):
    """Cowork gave the agent that line before the click, so its turn isn't the person's own prompt."""
    scope = world.agent("build")
    world.pause("build")
    world.turn(scope, 2, opened_by="start_line", prompt="Start work item 00000012.")
    assert world.shown("build") == ("stopping", "stopping_turn", "stop_now")
    key = world.claim("build")
    assert (key["step"], key["turn_index"]) == ("interrupt", 2)


@pytest.mark.parametrize("key", ["due", "sent"])
def test_a_prompt_sent_just_before_the_click_is_the_turn_the_pause_stops(world, key):
    scope = world.agent("build")
    first = world.pause("build")
    world.receipt(first, "authorized")
    if key == "sent":
        world.receipt(first, "dispatched")
    else:
        world.receipt(first, "unconfirmed")
    world.advance(-2)
    world.turn(scope, 2, prompt="Sent as the click came")
    world.advance(2)
    assert world.shown("build") == ("stopping", "stopping_turn", "stop_now")
    if key == "sent":
        # The one key may have ended that turn, so no second one goes before the turn's end or its limit says so.
        assert world.claim("build") is None
        world.interrupted(scope, 2)
        assert world.claim("build")["step"] == "note"
    else:
        again = world.claim("build")
        assert (again["step"], again["turn_index"]) == ("interrupt", 2)


def test_a_turn_that_opens_by_itself_ends_at_once_when_the_pause_waited_outside_the_turn(world):
    scope = world.agent("build")
    _end_with_background_task(world, scope, 1)
    assert world.pause("build") is None
    assert world.shown("build") == ("waiting_outside", "stop_wrap_up_waits_outside", "stop_now")
    world.turn(scope, 2, opened_by="task_notification", prompt="The task finished")
    key = world.claim("build")
    assert (key["step"], key["turn_index"]) == ("interrupt", 2)


def test_a_turn_that_opens_by_itself_after_the_notes_text_went_starts_no_second_note(world):
    scope = world.agent("build")
    _write_note(world, scope)
    _end_with_background_task(world, scope, 2)
    assert world.row("build")["stop_attempt"]["phase"] == "pending_outside"
    world.turn(scope, 3, opened_by="task_notification", prompt="The task finished")
    assert world.claim("build") is None
    world.end(scope, 3)
    assert world.shown("build")[0] == "stopped" and world.stops() == [("wrap_up", False)]


@pytest.mark.parametrize("wrote", [True, False])
def test_a_paused_agent_stays_paused_when_its_background_task_finishes(world, wrote):
    scope = world.agent("build")
    _write_note(world, scope)
    if wrote:
        world.card(scope)
        _end_with_background_task(world, scope, 2)
    else:
        world.end(scope, 2)
    paused = ("stopped", "stopped_wrote_note" if wrote else "stopped_no_note", "resume")
    assert world.shown("build") == paused
    counted = world.interventions("build")
    world.turn(scope, 3, opened_by="task_notification", prompt="The task finished")
    assert world.shown("build") == ("stopping", "stopping_turn", "stop_now")
    assert world.pending()
    key = world.claim("build")
    assert key is None or (key["step"], key["turn_index"]) == ("interrupt", 3)
    world.interrupted(scope, 3)
    assert world.shown("build") == paused
    assert world.claim("build") is None
    assert (world.interventions("build"), world.stops()) == (counted, [("wrap_up", wrote)])


@pytest.mark.parametrize(("opener", "line"), [("user", "working"), ("peer_message", "working")])
def test_a_prompt_or_another_sessions_message_still_wakes_a_paused_agent(world, opener, line):
    scope = world.agent("build")
    _write_note(world, scope)
    world.card(scope)
    world.end(scope, 2)
    world.turn(scope, 3, opened_by=opener, prompt="Go on")
    assert world.shown("build")[:2] == ("working", line)
    assert world.claim("build") is None


def test_a_background_task_still_wakes_an_agent_that_a_plain_stop_ended(world):
    scope = world.agent("build")
    world.stop("build", "now")
    world.interrupted(scope, 1)
    world.turn(scope, 2, opened_by="task_notification", prompt="The task finished")
    assert world.row("build")["stop_attempt"] is None or world.row("build")["stop_attempt"]["how"] == "now"
    assert world.shown("build")[0] == "working"


def test_the_persons_prompt_while_a_paused_agent_rests_again_puts_it_back_to_work(world):
    scope = world.agent("build")
    _write_note(world, scope)
    world.card(scope)
    world.end(scope, 2)
    world.turn(scope, 3, opened_by="task_notification", prompt="The task finished")
    world.turn(scope, 4, prompt="Go on")
    assert world.shown("build")[:2] == ("working", "working")
    assert world.row("build")["stop_attempt"] is None


@pytest.mark.parametrize("harness", ["claude_code", "codex_tab", "codex_engine"])
def test_a_prompt_the_person_sends_before_the_notes_turn_runs_to_its_end(world, harness):
    """Code runs nothing from its queue after a turn that the key cut, so there too the prompt is the person's."""
    scope = world.agent("build", harness=harness)
    world.pause("build")
    world.interrupted(scope, 1)
    world.turn(scope, 2, prompt="One more thing")
    assert world.shown("build") == ("stopping", "stopping_wrap_up", "stop_now")
    assert world.claim("build") is None
    world.end(scope, 2)
    assert world.row("build")["stop_attempt"]["step"] == "note"


@pytest.mark.parametrize(("receipt", "cause"), [("dialog", "turn_dialog"), ("no_row", "turn_no_row")])
def test_the_poll_that_finds_the_key_late_names_what_kept_it(world, receipt, cause):
    world.agent("build")
    world.receipt(world.pause("build"), receipt)
    world.advance(25)
    world.pending()
    assert world.unfinished("build") == cause


def test_the_persons_own_prompt_after_the_pause_runs_to_its_end_before_the_note(world):
    scope = world.agent("build")
    world.send_key(world.pause("build"))
    world.turn(scope, 2, prompt="One more thing")
    assert world.shown("build") == ("stopping", "stopping_wrap_up", "stop_now")
    assert world.claim("build") is None
    world.end(scope, 2)
    assert (note := world.claim("build"))["step"] == "note" and note["turn_index"] == 2


@pytest.mark.parametrize("phase", ["dispatched", "note-ready", "note-claimed", "note-granted"])
@pytest.mark.parametrize("opener", ["peer_message", "task_notification"])
def test_a_turn_that_opens_by_itself_before_the_note_gets_a_key_too(world, opener, phase):
    scope = world.agent("build")
    key = world.pause("build")
    world.send_key(key)
    if phase != "dispatched":
        world.interrupted(scope, 1)
    if phase in {"note-claimed", "note-granted"}:
        note = world.claim("build")
    if phase == "note-granted":
        world.receipt(note, "authorized")
    world.turn(scope, 2, opened_by=opener, prompt="hi")
    if phase == "note-claimed":
        assert world.refused(note, "authorized") == 409
    if phase == "note-granted":
        world.receipt(note, "unconfirmed")
    assert world.shown("build") == ("stopping", "stopping_turn", "stop_now")
    again = world.claim("build")
    assert (again["step"], again["turn_index"], again["attempt_id"]) == ("interrupt", 2, key["attempt_id"])
    world.interrupted(scope, 2)
    assert world.claim("build")["step"] == "note"


def test_a_message_that_waited_in_codes_queue_gets_a_key_too(world):
    """Code starts it when the turn before it ends as the key arrives, and reports it as the user's."""
    scope = world.agent("engine", harness="codex_engine")
    world.pause("engine")
    world.end(scope, 1)
    world.turn(scope, 2, prompt="Then add its test")
    key = world.claim("engine")
    assert (key["step"], key["turn_index"]) == ("interrupt", 2)


def test_an_interrupt_of_an_earlier_turn_sends_a_key_to_the_queued_prompts_turn(world):
    scope = world.agent("build")
    world.turn(scope, 2, prompt="Queued behind the first")
    world.send_key(world.pause("build"))
    world.interrupted(scope, 1, historical=True)
    assert world.shown("build") == ("stopping", "stopping_turn", "stop_now")
    key = world.claim("build")
    assert (key["step"], key["turn_index"]) == ("interrupt", 2)


def test_an_earlier_turns_interrupt_from_before_the_click_sends_no_second_key(world):
    scope = world.agent("build")
    world.turn(scope, 2, prompt="Queued behind the first")
    world.send_key(world.pause("build"))
    world.advance(-3)
    world.interrupted(scope, 1, historical=True)
    world.advance(3)
    assert world.shown("build") == ("stopping", "stopping_turn", "stop_now")
    assert world.claim("build") is None and world.row("build")["stop_attempt"]["phase"] == "dispatched"


@pytest.mark.parametrize(("receipt", "cause"), [
    ("unconfirmed", "turn_running"), ("dialog", "turn_dialog"), ("no_row", "turn_no_row"),
])
def test_a_key_that_cannot_go_is_tried_again_and_the_row_says_what_keeps_it(world, receipt, cause):
    scope = world.agent("build")
    key = world.pause("build")
    world.receipt(key, receipt)
    assert world.claim("build") is None and world.shown("build") == ("stopping", "stopping_turn", "stop_now")
    world.advance(10)
    world.receipt(world.claim("build"), receipt)
    assert world.unfinished("build") is None
    world.advance(10)
    world.receipt(world.claim("build"), receipt)
    assert (world.unfinished("build"), world.shown("build")[2]) == (cause, "stop_now")
    world.interrupted(scope, 1)
    assert world.shown("build") == ("stopping", "stopping_wrap_up", "stop_now")
    assert world.claim("build")["step"] == "note"


def test_a_turn_that_outlives_its_key_reads_pause_not_finished_and_its_end_still_leads_to_the_note(world):
    scope = world.agent("build")
    world.advance(5)
    world.send_key(world.pause("build"))
    world.advance(19)
    assert world.pending() and world.unfinished("build") is None
    world.advance(1)
    assert world.pending() and world.unfinished("build") == "turn_running"
    assert world.shown("build")[2] == "stop_now"
    world.interrupted(scope, 1)
    assert world.claim("build")["step"] == "note"


def test_the_wait_for_the_turns_end_counts_from_the_key(world):
    world.agent("build")
    key = world.pause("build")
    world.advance(10)
    world.send_key(key)
    world.advance(19)
    assert world.pending() and world.unfinished("build") is None
    world.advance(1)
    assert world.pending() and world.unfinished("build") == "turn_running"


def test_an_ask_that_opens_after_the_key_went_is_no_unfinished_pause(world):
    scope = world.agent("build")
    world.send_key(world.pause("build"))
    world.ask(scope, "ask-1")
    world.advance(600)
    world.pending()
    assert world.shown("build")[:2] == ("needs_you", "stop_wrap_up_waits_ask")
    assert world.row("build")["stop_attempt"]["overdue"] is None


def test_a_turn_the_key_ended_with_a_question_open_waits_for_the_answer_before_the_note(world):
    scope = world.agent("build")
    world.send_key(world.pause("build"))
    world.ask(scope, "ask-1")
    world.interrupted(scope, 1)
    assert world.shown("build")[:2] == ("needs_you", "stop_wrap_up_waits_ask")
    assert world.claim("build") is None
    world.answer(scope, "ask-1")
    assert world.claim("build")["step"] == "note"


def test_an_ask_answered_after_a_late_failure_starts_the_wait_for_the_turns_end_again(world):
    scope = world.agent("build")
    key = world.pause("build")
    world.receipt(key, "authorized")
    world.advance(20)
    world.receipt(key, "no_row")
    assert world.unfinished("build") == "turn_no_row"
    world.ask(scope, "ask-1")
    world.answer(scope, "ask-1")
    append_event(db_uri=world.uri, event=events.ToolUsed(**scope, source="hook", at=world.at, data=events.ToolUsedData(
        tool_name="Write", tool_use_id="tool-ask-1", success=True,
    )))
    assert world.shown("build") == ("stopping", "stopping_turn", "stop_now")
    world.advance(19)
    assert world.pending() and world.unfinished("build") is None


def test_a_wait_the_agent_sets_inside_the_turn_the_key_stops_keeps_the_row_pausing(world):
    scope = world.agent("build")
    world.send_key(world.pause("build"))
    append_event(db_uri=world.uri, event=events.WaitingOutside(
        **scope, source="mcp", at=world.at, data=events.WaitingOutsideData(reason="CI on the PR"),
    ))
    assert world.shown("build") == ("stopping", "stopping_turn", "stop_now")
    world.interrupted(scope, 1)
    assert world.claim("build")["step"] == "note"


def test_a_prompt_counts_as_coworks_text_only_once_the_note_is_asked_for(world):
    def typed() -> bool:
        with Session(create_engine(world.uri)) as db:
            return text_typed(db=db, session_id="build")

    scope = world.agent("build")
    world.send_key(world.pause("build"))
    assert not typed()
    world.interrupted(scope, 1)
    assert world.claim("build")["step"] == "note" and typed()


def test_a_key_that_goes_after_a_late_failure_takes_the_failure_off_the_row(world):
    world.agent("build")
    key = world.pause("build")
    world.receipt(key, "authorized")
    world.advance(20)
    world.receipt(key, "no_row")
    assert world.unfinished("build") == "turn_no_row"
    world.advance(30)
    world.send_key(world.claim("build"))
    assert world.shown("build") == ("stopping", "stopping_turn", "stop_now")


def _end_with_background_task(world, scope, index: int) -> None:
    append_event(db_uri=world.uri, event=events.TurnEnded(
        **scope, source="hook", harness_session_id="conversation", at=world.at,
        data=events.TurnEndedData(turn_index=index, reason="stop", background_tasks=events.BackgroundTasks(count=1)),
    ))


def _write_note(world, scope) -> None:
    world.send_key(world.pause("build"))
    world.interrupted(scope, 1)
    note = world.claim("build")
    world.receipt(note, "authorized")
    world.receipt(note, "dispatched")
    world.turn(scope, 2, opened_by="wrap_up", prompt=WRAP_UP_TEXT)


def test_a_note_that_takes_over_two_minutes_reads_pause_not_finished_and_a_late_one_still_pauses(world):
    scope = world.agent("build")
    _write_note(world, scope)
    world.advance(119)
    assert world.pending() and world.unfinished("build") is None
    world.advance(1)
    assert world.pending() and (world.unfinished("build"), world.shown("build")[2]) == ("note_running", "stop_now")
    world.card(scope)
    world.end(scope, 2)
    assert world.shown("build") == ("stopped", "stopped_wrote_note", "resume")


def test_the_limit_counts_for_a_note_turn_that_only_the_agent_list_reports(world):
    """An agent whose hooks don't arrive reports its turns through Claude Code's agent list, which names no opener."""
    scope = world.agent("build")
    with Session(create_engine(world.uri)) as db:
        stored = db.get(FactorySessionRow, "build")
        stored.projection = {**stored.projection, "seen_hook": False}
        db.add(stored)
        db.commit()
    world.send_key(world.pause("build"))
    world.interrupted(scope, 1, source="agent_view", reason="unknown")
    note = world.claim("build")
    world.receipt(note, "authorized")
    # A receipt at the key's own time reads as the key's, sent again.
    world.advance(1)
    world.receipt(note, "dispatched")
    append_event(db_uri=world.uri, event=events.TurnStarted(
        **scope, source="agent_view", harness_session_id="conversation", at=world.at,
        data=events.TurnStartedData(turn_index=2, opened_by="user"),
    ))
    assert world.row("build")["stop_attempt"]["phase"] == "dispatched"
    world.advance(119)
    assert world.pending() and world.unfinished("build") is None
    world.advance(1)
    assert world.pending() and world.unfinished("build") == "note_running"
    world.interrupted(scope, 2, source="agent_view", reason="unknown")
    assert world.shown("build")[0] == "stopped"


def test_the_time_an_ask_waited_in_the_notes_turn_does_not_count(world):
    scope = world.agent("build")
    _write_note(world, scope)
    world.ask(scope, "ask-1")
    world.advance(600)
    assert world.pending() and world.shown("build")[0] == "needs_you"
    world.answer(scope, "ask-1")
    world.advance(60)
    assert world.pending() and world.unfinished("build") is None


@pytest.mark.parametrize("phase", ["authorized", "dispatched"])
@pytest.mark.parametrize("harness", [*TABS, *STREAMS])
def test_stop_takes_over_a_key_that_is_on_its_way(world, harness, phase):
    scope = world.agent("build", harness=harness)
    key = world.pause("build")
    world.receipt(key, "authorized")
    if phase == "dispatched":
        world.receipt(key, "dispatched")
    # A stream's cancel names its turn, so an older one still counts, and an accepted one is never sent again.
    accepted = harness in STREAMS and phase == "dispatched"
    world.advance(12 if accepted else 1)
    assert world.stop("build", "now") == []
    row = world.row("build")
    assert (row["state"], row["line_code"], row["stop_attempt"]["id"]) == ("working", "stopping_now", key["attempt_id"])
    assert row["stop_attempt"]["phase"] == ("awaiting_confirmation" if accepted else phase)
    if phase == "authorized":
        world.receipt(key, "dispatched")
    assert world.claim("build") is None
    if harness == "claude_code":
        # Its Esc is watched from now on, and the agent list's idle read ends it.
        watch, = world.client.post(STOP_READY_PATH, headers=HEADERS).json()["watches"]
        assert watch["attempt_id"] == key["attempt_id"]
        world.receipt({**key, "step": None}, "stopped")
    else:
        world.interrupted(scope, 1)
    assert world.shown("build") == ("stopped", "stopped", "resume")
    assert world.stops() == [("now", False)]


@pytest.mark.parametrize("harness", TABS)
@pytest.mark.parametrize("why", ["not-sent", "old", "overdue"])
def test_stop_sends_its_own_key_when_none_is_on_its_way(world, harness, why):
    world.agent("build", harness=harness)
    world.advance(5)
    key = world.pause("build")
    if why != "not-sent":
        world.send_key(key)
        world.advance(8 if why == "old" else 20)
        assert world.pending()
    command, = world.stop("build", "now")
    assert command["attempt_id"] != key["attempt_id"] and command["step"] is None
    assert world.refused(key, "authorized") == 409


def test_a_codex_stop_that_took_the_key_over_says_when_codex_has_not_confirmed_it(world):
    world.agent("build", harness="codex_tab")
    key = world.pause("build")
    world.send_key(key)
    # Desktop main reports it 10 seconds after every Codex key. It says nothing about a Pause.
    assert world.refused(key, "awaiting_confirmation") == 409
    assert world.shown("build") == ("stopping", "stopping_turn", "stop_now")
    world.advance(7)
    assert world.stop("build", "now") == []
    world.receipt(key, "awaiting_confirmation")
    assert world.row("build")["line_code"] == "stop_codex_unconfirmed"


def test_a_second_pause_changes_nothing(world):
    world.agent("build")
    key = world.pause("build")
    assert world.pause("build") is None
    assert world.row("build")["stop_attempt"]["id"] == key["attempt_id"]


def test_a_receipt_counts_only_for_the_step_it_names(world):
    scope = world.agent("build")
    key = world.pause("build")
    assert world.refused({**key, "step": None}, "authorized") == 409
    assert world.refused({**key, "step": "note"}, "authorized") == 409
    world.send_key(key)
    # A retried receipt after a lost answer changes nothing.
    world.receipt(key, "dispatched")
    world.interrupted(scope, 1)
    note = world.claim("build")
    assert world.refused(key, "authorized") == 409
    world.receipt({**note, "step": None}, "authorized")


def test_a_pause_records_one_intervention_and_the_turn_it_stopped_as_interrupted(world):
    scope = dict(user_id="owner", project_id="project", session_id="build", harness="claude_code")
    append_event(db_uri=world.uri, event=events.SessionLaunching(**scope, source="launcher", data=events.SessionLaunchingData(
        name="build", mode="manual", flow_agent="coordinator", launch_mode="own_login", started_by="user",
        launch=launch_pick(launched=events.HarnessPick(harness="claude_code", mode="manual", launch_mode="own_login")),
    )))
    world.turn(scope, 1)
    _write_note(world, scope)
    world.card(scope)
    world.end(scope, 2)
    with Session(create_engine(world.uri)) as db:
        kinds = [row.kind for row in db.exec(select(FactoryInterventionRecordRow)).all()]
        turns = db.exec(select(FactoryTurnRecordRow).order_by(FactoryTurnRecordRow.turn_index)).all()
    assert kinds == ["stop"]
    assert [(turn.turn_index, turn.opened_by, turn.interrupted) for turn in turns] == [(1, "user", True), (2, "wrap_up", False)]


def test_the_cancelled_turns_permission_goes_and_its_sign_off_stays(world):
    """Code opens the permission after the key took its grant, and the cancel ends the turn that waited on it."""
    scope = world.agent("engine", harness="codex_engine")
    broker = get_ask_broker(db_uri=world.uri)
    key = world.pause("engine")
    world.receipt(key, "authorized")
    for ask_id, kind, source in (("permission", "permission", "engine"), ("sign-off", "sign_off", "mcp")):
        broker.open(ask=Ask(
            ask_id=ask_id, kind=kind, harness="codex_engine", session_id="engine", summary="Start Build?",
            answerable_in=["inbox"], opened_at=world.at,
            grant=Grant(type="command", command="make test") if kind == "permission" else None,
            handoff=Handoff(kind="sign_off", flow_agent="build", report_written=True) if kind == "sign_off" else None,
        ), hold=None, source=source, tool_name="Bash" if kind == "permission" else None, user_id=scope["user_id"], project_id=scope["project_id"])
    world.receipt(key, "awaiting_confirmation")
    world.interrupted(scope, 1)
    with Session(create_engine(world.uri)) as db:
        states = {ask_id: db.get(AskRow, ask_id).state for ask_id in ("permission", "sign-off")}
    assert states == {"permission": "withdrawn", "sign-off": "open"}
    assert world.shown("engine") == ("stopping", "stopping_wrap_up", "stop_now")
