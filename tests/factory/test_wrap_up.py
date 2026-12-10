"""Stop's wrap-up on a Claude Code agent: Stopping until the running turn ends, one typing of the fixed text,
and Stopped when the turn it opened ends (cowork.factory.session_wrap_up)."""

from datetime import UTC, datetime

from sqlmodel import Session, create_engine, select

from cowork.factory import events
from cowork.factory.contract import STOP_ALL_NOW_PATH, STOP_NOW_PATH, STOP_READY_PATH, WRAP_UP_TEXT
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.models import FactoryEventRow, FactorySessionRow
from tests.factory.test_stop_commands import HEADERS, agent, desktop, observe  # noqa: F401  (fixture)


def _row(uri: str, session_id: str) -> dict:
    with Session(create_engine(uri)) as db:
        return db.get(FactorySessionRow, session_id).projection


def _stop(client, session_id: str, how: str = "wrap_up"):
    response = client.post(STOP_NOW_PATH, headers=HEADERS, json={"session_id": session_id, "how": how})
    assert response.status_code == 200, response.text
    return response.json()


def _ready(client):
    return client.post(STOP_READY_PATH, headers=HEADERS).json()


def _turn(uri: str, scope: dict, index: int, *, opened_by: str = "user", prompt: str = "work") -> None:
    append_event(db_uri=uri, event=events.TurnStarted(
        **scope, source="hook", harness_session_id="conversation",
        data=events.TurnStartedData(turn_index=index, prompt=prompt, opened_by=opened_by),
    ))


def _end(uri: str, scope: dict, index: int, *, background: int = 0, at: datetime | None = None) -> None:
    tasks = events.BackgroundTasks(count=background) if background else None
    append_event(db_uri=uri, event=events.TurnEnded(
        **scope, source="hook", harness_session_id="conversation", at=at,
        data=events.TurnEndedData(turn_index=index, reason="stop", background_tasks=tasks),
    ))


def _card(uri: str, scope: dict, version: int = 1) -> None:
    append_event(db_uri=uri, event=events.ResumeCardWritten(
        **scope, data=events.ResumeCardWrittenData(page_id="page-1", version=version),
    ))


def _stopped(uri: str) -> list[tuple[str, str, bool]]:
    return [(r.session_id, r.data["how"], r.data.get("wrote_note", False))
            for r in events_after(db_uri=uri, after=0) if r.kind == "stopped"]


def _type_once(client, uri: str, scope: dict, index: int) -> dict:
    """Desktop main's part: claim the ready wrap-up, take the grant, type, report the receipt."""
    command, = _ready(client)["commands"]
    assert (command["session_id"], command["how"], command["force"]) == (scope["session_id"], "wrap_up", False)
    assert observe(client, command, "authorized").status_code == 204
    assert observe(client, command, "dispatched").status_code == 204
    _turn(uri, scope, index, opened_by="wrap_up", prompt=WRAP_UP_TEXT)
    return command


def test_stop_holds_a_working_agent_until_its_turn_ends_then_types_once_and_stops_with_its_note(desktop, factory_home):
    uri = factory_home.db_uri
    scope = agent(uri, "build")
    reply = _stop(desktop, "build")
    assert reply["commands"] == [] and reply["pending"] is True
    row = _row(uri, "build")
    assert (row["state"], row["line_code"], row["action_code"]) == ("stopping", "stopping_wrap_up", "stop_now")
    assert _ready(desktop)["commands"] == []
    _end(uri, scope, 1)
    assert _row(uri, "build")["state"] == "stopping"
    _type_once(desktop, uri, scope, 2)
    assert _ready(desktop)["commands"] == []
    assert _row(uri, "build")["state"] == "stopping"
    _card(uri, scope)
    _end(uri, scope, 2)
    row = _row(uri, "build")
    assert (row["state"], row["line_code"], row["action_code"]) == ("stopped", "stopped_wrote_note", "resume")
    assert _stopped(uri) == [("build", "wrap_up", True)]


def test_a_wrap_up_turn_without_the_card_reads_stopped_no_note(desktop, factory_home):
    uri = factory_home.db_uri
    scope = agent(uri, "build")
    _stop(desktop, "build")
    _end(uri, scope, 1)
    _type_once(desktop, uri, scope, 2)
    _end(uri, scope, 2)
    assert _row(uri, "build")["line_code"] == "stopped_no_note"
    assert _stopped(uri) == [("build", "wrap_up", False)]


def test_stop_on_an_idle_agent_stops_it_with_nothing_typed(desktop, factory_home):
    uri = factory_home.db_uri
    agent(uri, "idle", state="idle")
    reply = _stop(desktop, "idle")
    assert reply["commands"] == []
    row = _row(uri, "idle")
    assert (row["state"], row["line_code"]) == ("stopped", "stopped")
    assert _stopped(uri) == [("idle", "wrap_up", False)]


def test_a_limit_during_the_wrap_up_waits_then_the_turn_end_types_the_text(desktop, factory_home):
    uri = factory_home.db_uri
    scope = agent(uri, "held")
    _stop(desktop, "held")
    append_event(db_uri=uri, event=events.LimitReached(**scope, source="hook", data=events.LimitReachedData()))
    row = _row(uri, "held")
    assert (row["state"], row["line_code"], row["stop_pending"]) == ("limit_reached", "stop_wrap_up_waits_limit", "wrap_up")
    assert _ready(desktop)["commands"] == []
    append_event(db_uri=uri, event=events.LimitResumed(**scope, source="hook", data=events.NoData()))
    row = _row(uri, "held")
    assert (row["state"], row["line_code"], row["stop_pending"]) == ("stopping", "stopping_wrap_up", None)
    _end(uri, scope, 1)
    _type_once(desktop, uri, scope, 2)
    _card(uri, scope)
    _end(uri, scope, 2)
    assert _row(uri, "held")["line_code"] == "stopped_wrote_note"


def test_a_permission_ask_during_the_wrap_up_moves_the_row_to_needs_you_and_the_answer_continues_it(desktop, factory_home):
    uri = factory_home.db_uri
    scope = agent(uri, "asker")
    _stop(desktop, "asker")
    append_event(db_uri=uri, event=events.AskOpened(**scope, source="hook", data=events.AskOpenedData(
        ask_id="ask-1", kind="permission", summary="Write probe.txt", tool_name="Write", tool_use_id="tool-1",
        answerable_in=["inbox", "tab"],
    )))
    row = _row(uri, "asker")
    assert (row["state"], row["line_code"], row["stop_pending"]) == ("needs_you", "stop_wrap_up_waits_ask", "wrap_up")
    with Session(create_engine(uri)) as db:
        opened = db.exec(select(FactoryEventRow.seq).where(FactoryEventRow.kind == "ask.opened")).one()
    append_event(db_uri=uri, event=events.AskAnswered(**scope, source="hook", data=events.AskAnsweredData(
        ask_id="ask-1", opened_seq=opened, decision="allow", answered_in="tab",
    )))
    row = _row(uri, "asker")
    assert (row["state"], row["line_code"]) == ("stopping", "stopping_wrap_up")
    _end(uri, scope, 1)
    _type_once(desktop, uri, scope, 2)
    _card(uri, scope)
    _end(uri, scope, 2)
    assert _row(uri, "asker")["line_code"] == "stopped_wrote_note"


def test_stop_on_an_agent_with_background_tasks_reads_wrap_up_not_finished_and_types_nothing(desktop, factory_home):
    uri = factory_home.db_uri
    scope = agent(uri, "bg")
    _end(uri, scope, 1, background=2)
    assert _row(uri, "bg")["state"] == "waiting_outside"
    _stop(desktop, "bg")
    row = _row(uri, "bg")
    assert (row["line_code"], row["line_args"]["cause"], row["action_code"]) == ("stop_wrap_up_unfinished", "background_tasks", "stop_now")
    assert _ready(desktop)["commands"] == []
    # Stop now from the row ends it at once, with nothing typed.
    reply = desktop.post(STOP_NOW_PATH, headers=HEADERS, json={"session_id": "bg", "interrupt_pending": True})
    assert reply.json()["commands"] == []
    assert _row(uri, "bg")["state"] == "stopped"


def test_a_wrap_up_turn_that_leaves_background_tasks_before_the_card_is_not_finished(desktop, factory_home):
    uri = factory_home.db_uri
    scope = agent(uri, "bg")
    _stop(desktop, "bg")
    _end(uri, scope, 1)
    _type_once(desktop, uri, scope, 2)
    _end(uri, scope, 2, background=2)
    row = _row(uri, "bg")
    assert (row["line_code"], row["line_args"]["cause"]) == ("stop_wrap_up_unfinished", "background_tasks")
    assert _stopped(uri) == []
    # The tasks' notice opens a turn, and its end finishes the wrap-up without typing the text again.
    _turn(uri, scope, 3, opened_by="task_notification")
    _card(uri, scope)
    _end(uri, scope, 3)
    assert _ready(desktop)["commands"] == []
    assert _row(uri, "bg")["line_code"] == "stopped_wrote_note"


def test_a_refused_typing_waits_for_the_next_turn_end_and_never_types_twice(desktop, factory_home):
    uri = factory_home.db_uri
    scope = agent(uri, "build")
    _stop(desktop, "build")
    _end(uri, scope, 1)
    command, = _ready(desktop)["commands"]
    assert observe(desktop, command, "unconfirmed").status_code == 204
    assert _row(uri, "build")["state"] == "stopping"
    assert _ready(desktop)["commands"] == []
    _turn(uri, scope, 2)
    _end(uri, scope, 2)
    again, = _ready(desktop)["commands"]
    assert again["attempt_id"] == command["attempt_id"]


def test_stop_now_during_a_wrap_up_replaces_it(desktop, factory_home):
    uri = factory_home.db_uri
    agent(uri, "build")
    _stop(desktop, "build")
    reply = desktop.post(STOP_NOW_PATH, headers=HEADERS, json={"session_id": "build", "interrupt_pending": True}).json()
    command, = reply["commands"]
    assert (command["how"], command["force"]) == ("now", False)
    assert _row(uri, "build")["stop_attempt"]["how"] == "now"


def test_a_second_stop_changes_nothing(desktop, factory_home):
    uri = factory_home.db_uri
    agent(uri, "build")
    _stop(desktop, "build")
    attempt = _row(uri, "build")["stop_attempt"]["id"]
    _stop(desktop, "build")
    assert _row(uri, "build")["stop_attempt"]["id"] == attempt
    assert [r.kind for r in events_after(db_uri=uri, after=0)].count("stop.requested") == 1


def test_stop_all_wraps_up_working_rows_stops_idle_ones_and_holds_a_limited_one(desktop, factory_home):
    uri = factory_home.db_uri
    agent(uri, "working")
    agent(uri, "idle", state="idle")
    limited = agent(uri, "limited")
    append_event(db_uri=uri, event=events.LimitReached(**limited, source="hook", data=events.LimitReachedData()))
    response = desktop.post(STOP_ALL_NOW_PATH, headers=HEADERS, json={"how": "wrap_up"})
    assert response.status_code == 200, response.text
    assert response.json()["commands"] == []
    assert _row(uri, "working")["state"] == "stopping"
    assert _row(uri, "idle")["state"] == "stopped"
    row = _row(uri, "limited")
    assert (row["state"], row["stop_pending"]) == ("limit_reached", "wrap_up")


def test_stop_all_with_no_body_stays_stop_now(desktop, factory_home):
    uri = factory_home.db_uri
    agent(uri, "working")
    command, = desktop.post(STOP_ALL_NOW_PATH, headers=HEADERS).json()["commands"]
    assert command["how"] == "now"


def test_a_wrap_up_takes_neither_force_nor_interrupt_pending(desktop, factory_home):
    agent(factory_home.db_uri, "build")
    for extra in ({"force": True}, {"interrupt_pending": True}):
        body = {"session_id": "build", "how": "wrap_up", **extra}
        assert desktop.post(STOP_NOW_PATH, headers=HEADERS, json=body).status_code == 422


def test_the_wrap_up_text_typed_by_the_user_alone_opens_a_user_turn(factory_home):
    from cowork.factory.claude_hook_adapter import _wrap_up_typed
    uri = factory_home.db_uri
    from cowork.factory.lineage import run_factory_migrations
    run_factory_migrations(db_uri=uri)
    agent(uri, "build")
    with Session(create_engine(uri)) as db:
        assert _wrap_up_typed(db=db, session_id="build") is False


def test_a_stopping_row_keeps_its_time_and_the_stop_time_is_the_stopped_event(desktop, factory_home):
    uri = factory_home.db_uri
    scope = agent(uri, "build")
    _stop(desktop, "build")
    _end(uri, scope, 1)
    _type_once(desktop, uri, scope, 2)
    before = datetime.now(UTC)
    _end(uri, scope, 2)
    stopped_at = datetime.fromisoformat(_row(uri, "build")["state_since"])
    assert stopped_at >= before.replace(microsecond=0)


def test_a_turn_end_stamped_before_the_stop_still_readies_the_text(desktop, factory_home):
    """The turn ended just before the click, and its event reached the sidecar just after it."""
    uri = factory_home.db_uri
    scope = agent(uri, "build")
    before = datetime.now(UTC)
    _stop(desktop, "build")
    _end(uri, scope, 1, at=before)
    command, = _ready(desktop)["commands"]
    assert command["how"] == "wrap_up"
