"""Session states seen by a desktop consumer through the real writer, broker, and snapshot."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime
from threading import Event

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy.exc import IntegrityError

from cowork.capability_tokens import SessionScope
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import events as ev
from cowork.factory import rule_proposals, snapshot
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Ask, Grant, Proposal
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.records import launch_pick, read_conversations
from cowork.factory.session_launches import active_launch
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item, start_work_item
from cowork.server import create_app
from tests._launch_handoff import TOKEN
from tests.factory._snapshot_budget import time_window


@pytest.fixture
def client(factory_home, monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    get_app_settings.cache_clear()
    run_factory_migrations(db_uri=factory_home.db_uri)
    desktop = TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 12345))
    desktop.headers["Authorization"] = f"Bearer {TOKEN}"
    try:
        yield desktop
    finally:
        desktop.close()


@pytest.fixture
def scope(client, factory_home, factory_work_item_project):
    uri = factory_home.db_uri
    item = create_work_item(
        db_uri=uri, owner_user_id="owner", project_id=factory_work_item_project,
        item=WorkItemCreate(title="Run the quick checks", work_kind="small_fix"),
    )
    start_work_item(
        db_uri=uri, owner_user_id="owner", work_item_id=item.id, session_id="agent",
        flow_step="start_work", launch_id="first", start_line="Run the quick checks",
    )
    identity = dict(user_id="owner", project_id=item.project_id, work_item_id=item.id,
                    session_id="agent", harness="claude_code")
    pick = ev.HarnessPick(harness="claude_code", mode="manual", launch_mode="own_login")
    append_event(db_uri=uri, event=ev.SessionLaunching(
        **identity, source="launcher", data=ev.SessionLaunchingData(
            name="Start work", flow_agent="start_work", mode="manual", launch_mode="own_login",
            started_by="user", launch=launch_pick(launched=pick),
        ),
    ))
    return identity


def _snapshot(*, client):
    response = client.get("/api/v1/factory/state")
    assert response.status_code == 200, response.text
    return response.json()


def _turn(*, scope, source="hook", source_event_id=None):
    return ev.TurnStarted(**scope, source=source, source_event_id=source_event_id,
                          data=ev.TurnStartedData(turn_index=0, opened_by="user", prompt="Run the quick checks"))


def _open_ask(*, broker, scope, ask_id, kind, summary, source="hook", **details):
    ask = Ask(ask_id=ask_id, kind=kind, summary=summary, session_id=scope["session_id"],
              harness=scope["harness"], work_item_id=scope["work_item_id"],
              answerable_in=["inbox"] if source in ("sidecar", "engine") else ["tab"], **details)
    result = broker.open(ask=ask, user_id=scope["user_id"], project_id=scope["project_id"], source=source)
    assert result is not None


# Times the write and the snapshot read; see without_gc_pauses.
@pytest.mark.usefixtures("without_gc_pauses")
def test_broker_openings_answers_and_withdrawals_reach_the_same_snapshot(client, scope, factory_home, record_property):
    uri = factory_home.db_uri
    broker = get_ask_broker(db_uri=uri)
    starting, = _snapshot(client=client)["sessions"]
    assert (starting["name"], starting["state"], starting["group"]) == ("Start work", "starting", "working")

    turn, state, hook = time_window(
        write=lambda: append_event(db_uri=uri, event=_turn(scope=scope)), read=lambda: _snapshot(client=client),
    )
    working, = state["sessions"]
    assert (state["as_of_seq"], working["state"], working["watch_level"]) == (turn.row.seq, "working", "full")
    assert working["line_code"] == "working" and working["last_signal_at"]
    for name, value in hook.properties(name="hook_to_snapshot").items():
        record_property(name, value)
    assert hook.seconds < 1, hook.describe()

    _, state, ask = time_window(
        write=lambda: _open_ask(broker=broker, scope=scope, ask_id="allow", kind="permission",
                                summary="Run the unit tests?", grant=Grant(type="command", command="make test")),
        read=lambda: _snapshot(client=client),
    )
    permission, = state["open_asks"]
    waiting, = state["sessions"]
    assert permission["opened_seq"] == state["as_of_seq"]
    assert (waiting["state"], waiting["group"], waiting["line_code"]) == ("needs_you", "needs_you", "needs_you")
    for name, value in ask.properties(name="permission_to_snapshot").items():
        record_property(name, value)
    assert ask.seconds < 1, ask.describe()

    _open_ask(broker=broker, scope=scope, ask_id="suite", kind="question", summary="Which suite?")
    broker.answered_in_tab(ask_id="allow")
    state = _snapshot(client=client)
    remaining, = state["open_asks"]
    assert remaining["ask_id"] == "suite"
    assert state["sessions"][0]["state"] == "needs_you"
    broker.withdraw(ask_id="suite", reason="Question withdrawn")
    state = _snapshot(client=client)
    assert state["open_asks"] == []
    assert state["sessions"][0]["state"] == "working"


def test_quota_recovery_keeps_an_open_permission_visible(client, scope, factory_home):
    uri = factory_home.db_uri
    broker = get_ask_broker(db_uri=uri)
    append_event(db_uri=uri, event=_turn(scope=scope))
    _open_ask(broker=broker, scope=scope, ask_id="allow", kind="permission", summary="Run?",
              grant=Grant(type="command", command="make test"))
    for event in (
        ev.LimitReached(**scope, source="hook", data=ev.LimitReachedData()),
        ev.LimitResumed(**scope, source="hook"),
    ):
        append_event(db_uri=uri, event=event)
        state = _snapshot(client=client)
        assert state["sessions"][0]["state"] == "needs_you"
        assert [ask["ask_id"] for ask in state["open_asks"]] == ["allow"]
    broker.answered_in_tab(ask_id="allow")
    assert _snapshot(client=client)["sessions"][0]["state"] == "working"


def test_first_agent_list_turn_and_clear_agree_with_conversation_records(client, scope, factory_home):
    uri = factory_home.db_uri
    turn = _turn(scope=scope, source="agent_view").model_copy(update={"harness_session_id": "first"})
    for count, event in enumerate((
        turn,
        ev.ConversationStarted(**scope, source="hook", harness_session_id="second",
                               data=ev.ConversationStartedData(opened_by="clear", previous_harness_session_id="first")),
    ), start=1):
        append_event(db_uri=uri, event=event)
        row, = _snapshot(client=client)["sessions"]
        conversations = read_conversations(db_uri=uri, session_id=scope["session_id"])
        assert row["conversation_count"] == len(conversations) == count
        assert row["harness_session_id"] == conversations[-1].harness_session_id


@pytest.mark.parametrize("name", ["", "   "])
def test_new_blank_name_does_not_enter_snapshot(client, scope, factory_home, name):
    before = _snapshot(client=client)
    event = ev.SessionLaunching(**{**scope, "session_id": "unnamed"}, source="launcher",
                                data=ev.SessionLaunchingData(name=name, mode="manual", flow_agent="build"))
    with pytest.raises(ValueError, match="agent name"):
        append_event(db_uri=factory_home.db_uri, event=event)
    assert _snapshot(client=client) == before


def test_proposals_rule_cards_and_a_reply_about_waiting_never_request_attention(client, scope, factory_home, monkeypatch):
    uri = factory_home.db_uri
    broker = get_ask_broker(db_uri=uri)
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, scope["user_id"])
    monkeypatch.setattr(rule_proposals, "memory_mode", lambda: "copilot")
    quote = "Run unit tests before handoff"
    turn = append_event(db_uri=uri, event=ev.TurnStarted(**scope, source="hook", data=ev.TurnStartedData(
        turn_index=0, opened_by="user", prompt=quote, spans=[ev.PromptSpan(start=0, end=len(quote), origin="typed")],
    )))
    _open_ask(
        broker=broker, scope=scope, ask_id="next", kind="next_agent", source="sidecar", summary="Start Build?",
        proposal=Proposal(flow_agent="build", start_line="Apply the fix", harness="claude_code",
                          work_item_id=scope["work_item_id"], working_folder="/worktrees/build"),
    )
    assert _snapshot(client=client)["sessions"][0]["state"] == "working"
    launch = active_launch(db_uri=uri, session_id=scope["session_id"])
    proposal = rule_proposals.propose(
        scope=SessionScope(db_uri=uri, user_id=launch.user_id, project_id=launch.project_id, work_item_id=launch.work_item_id,
                           harness=launch.harness, flow_agent=launch.data["flow_agent"], launch_mode=launch.data["launch_mode"],
                           launch_seq=launch.seq), session_id=scope["session_id"],
        args=rule_proposals.RuleProposalInput(slot="rules", scope="project", kind="always", text=quote, quote=quote),
    )
    assert proposal["state"] == "pending"
    append_event(db_uri=uri, event=ev.TurnEnded(**scope, source="hook", data=ev.TurnEndedData(turn_index=0, reason="stop")))
    state = _snapshot(client=client)
    assert {a["ask_id"] for a in state["open_asks"]} == {"next", proposal["ask_id"]}
    card, = [a for a in state["open_asks"] if a["kind"] == "rule_proposal"]
    assert card["rules"][0]["quote_turn_id"] == turn.row.event_id and not card["queue_blocked"]
    # The snapshot always sends the holder's id, null when nothing holds the ask.
    assert "queue_blocked_by" in card and card["queue_blocked_by"] is None
    assert state["sessions"][0]["state"] == "idle"
    append_event(db_uri=uri, event=ev.TurnStarted(**scope, source="hook", data=ev.TurnStartedData(turn_index=1, opened_by="user")))
    assert _snapshot(client=client)["sessions"][0]["state"] == "working"
    ended = append_event(db_uri=uri, event=ev.TurnEnded(
        **scope, source="hook", data=ev.TurnEndedData(turn_index=1, reason="stop", reply="I'm waiting for you to approve."),
    ))
    state = _snapshot(client=client)
    assert state["as_of_seq"] == ended.row.seq
    assert state["sessions"][0]["state"] == "idle"


def test_stop_failure_publishes_one_failed_event_for_the_work_item_and_updates_its_session(client, scope, factory_home):
    uri = factory_home.db_uri
    turn = append_event(db_uri=uri, event=_turn(scope=scope))
    failure = ev.Failed(**scope, source="hook", source_event_id="stop-failure", data=ev.FailedData(reason="server_error"))
    append_event(db_uri=uri, event=failure)
    append_event(db_uri=uri, event=failure)
    failed, = events_after(db_uri=uri, after=turn.row.seq)
    assert (failed.kind, failed.session_id, failed.work_item_id) == ("failed", scope["session_id"], scope["work_item_id"])
    assert failed.data["session_state_transition"] == "failed"
    state = _snapshot(client=client)
    agent, = state["sessions"]
    assert state["as_of_seq"] == failed.seq
    assert (agent["work_item_id"], agent["state"], agent["group"]) == (failed.work_item_id, "failed", "stopped")
    append_event(db_uri=uri, event=failure.model_copy(update={"source_event_id": "second-receipt"}))
    repeated, = events_after(db_uri=uri, after=failed.seq)
    assert repeated.data["session_state_transition"] is None


@pytest.mark.parametrize(("reason", "state", "transition"), [
    ("failed", "failed", "failed"),
    ("interrupted", "interrupted", "interrupted"),
    ("interrupt", "stopped", None),
    ("stop", "idle", None),
])
def test_engine_turn_records_the_decision_on_its_own_event(client, factory_home, reason, state, transition):
    uri = factory_home.db_uri
    identity = dict(user_id="owner", project_id="project", session_id="agent", harness="codex_engine")
    append_event(db_uri=uri, event=ev.SessionLaunching(
        **identity, source="launcher", data=ev.SessionLaunchingData(name="Build", flow_agent="build", mode="manual"),
    ))
    turn = append_event(db_uri=uri, event=_turn(scope=identity, source="engine"))
    append_event(db_uri=uri, event=ev.TurnEnded(
        **identity, source="engine", data=ev.TurnEndedData(turn_index=0, reason=reason),
    ))
    ended, = events_after(db_uri=uri, after=turn.row.seq)
    assert ended.data["session_state_transition"] == transition
    assert _snapshot(client=client)["sessions"][0]["state"] == state


@pytest.mark.parametrize(("launch_mode", "event_type", "data", "state", "transition"), [
    ("own_login", ev.Failed, ev.FailedData(reason="rate_limit"), "limit_reached", None),
    ("mindshub", ev.LimitReached, ev.LimitReachedData(), "failed", "failed"),
])
def test_rate_limit_decision_uses_the_launched_mode(client, factory_home, launch_mode, event_type, data, state, transition):
    uri = factory_home.db_uri
    identity = dict(user_id="owner", project_id="project", session_id="agent", harness="claude_code")
    append_event(db_uri=uri, event=ev.SessionLaunching(
        **identity, source="launcher", data=ev.SessionLaunchingData(
            name="Build", flow_agent="build", mode="manual", launch_mode=launch_mode,
        ),
    ))
    turn = append_event(db_uri=uri, event=_turn(scope=identity))
    append_event(db_uri=uri, event=event_type(**identity, source="hook", data=data))
    receipt, = events_after(db_uri=uri, after=turn.row.seq)
    assert receipt.data["session_state_transition"] == transition
    assert _snapshot(client=client)["sessions"][0]["state"] == state


def test_an_own_login_limit_shows_its_reset_time_until_it_resumes(client, scope, factory_home):
    uri = factory_home.db_uri
    append_event(db_uri=uri, event=_turn(scope=scope))
    append_event(db_uri=uri, event=ev.LimitReached(
        **scope, source="hook", data=ev.LimitReachedData(resets_at=datetime(2026, 12, 1, 15, tzinfo=UTC)),
    ))
    session, = _snapshot(client=client)["sessions"]
    assert (session["state"], session["line_args"]["until"]) == ("limit_reached", "2026-12-01T15:00:00Z")
    append_event(db_uri=uri, event=ev.LimitResumed(**scope, source="hook"))
    session, = _snapshot(client=client)["sessions"]
    assert (session["state"], session["line_args"]["until"]) == ("working", None)


def test_waiting_event_persists_the_producers_new_decision(client, scope, factory_home):
    uri = factory_home.db_uri
    before = _snapshot(client=client)["as_of_seq"]
    append_event(db_uri=uri, event=ev.WaitingUser(**scope, source="hook"))
    append_event(db_uri=uri, event=ev.WaitingUser(**scope, source="hook", data=ev.WaitingUserData(marked_new=True)))
    assert [row.data["marked_new"] for row in events_after(db_uri=uri, after=before)] == [False, True]
    with pytest.raises(ValidationError):
        ev.WaitingUserData.model_validate({"marked_new": "true"})


def test_unlaunched_code_task_and_signals_outside_the_launched_scope_do_not_change_sessions(client, scope, factory_home):
    uri = factory_home.db_uri
    before = _snapshot(client=client)
    code_task = {**scope, "session_id": "code-task", "work_item_id": None, "harness": "codex_engine"}
    for identity, source in [
        (code_task, "engine"),
        ({**scope, "user_id": "different-owner"}, "hook"),
        ({**scope, "project_id": "different-project"}, "hook"),
        ({**scope, "work_item_id": "wi_999"}, "hook"),
        ({**scope, "harness": "codex_engine"}, "engine"),
    ]:
        append_event(db_uri=uri, event=_turn(scope=identity, source=source))
        failed = ev.Failed(**identity, source=source, data=ev.FailedData(reason="server_error"))
        assert append_event(db_uri=uri, event=failed).row.data["session_state_transition"] is None
    after = _snapshot(client=client)
    assert after["as_of_seq"] == before["as_of_seq"] + 10
    assert after["sessions"] == before["sessions"]


def test_factory_engine_coordinator_without_a_work_item_is_visible_through_its_whole_turn(client, factory_home):
    uri = factory_home.db_uri
    scope = dict(user_id="owner", project_id="project", work_item_id=None, session_id="coordinator", harness="codex_engine")
    append_event(db_uri=uri, event=ev.SessionLaunching(
        **scope, source="launcher", data=ev.SessionLaunchingData(name="Coordinator", flow_agent="coordinator", mode="manual"),
    ))
    append_event(db_uri=uri, event=_turn(scope=scope, source="engine"))
    working, = _snapshot(client=client)["sessions"]
    assert (working["flow_agent"], working["work_item_id"], working["state"]) == ("coordinator", None, "working")
    broker = get_ask_broker(db_uri=uri)
    _open_ask(broker=broker, scope=scope, ask_id="question", kind="question",
              summary="Which project should I open?", source="engine")
    assert _snapshot(client=client)["sessions"][0]["state"] == "needs_you"
    broker.withdraw(ask_id="question", reason="User chose a project")
    assert _snapshot(client=client)["sessions"][0]["state"] == "working"
    ended = append_event(db_uri=uri, event=ev.TurnEnded(
        **scope, source="engine", data=ev.TurnEndedData(turn_index=0, reason="stop"),
    ))
    state = _snapshot(client=client)
    assert state["as_of_seq"] == ended.row.seq
    assert state["sessions"][0]["state"] == "idle"


def test_failed_projection_rolls_back_event_and_cursor_before_a_keyed_retry(client, scope, factory_home):
    uri = factory_home.db_uri
    turn = _turn(scope=scope, source_event_id="first-turn")
    before = _snapshot(client=client)
    with closing(factory_home.connect()) as conn:
        conn.execute("""CREATE TRIGGER reject_state BEFORE UPDATE ON factory_session_rows
                        BEGIN SELECT RAISE(ABORT, 'injected session projection failure'); END""")
        with pytest.raises(IntegrityError, match="injected session projection failure"):
            append_event(db_uri=uri, event=turn)
        assert _snapshot(client=client) == before
        assert events_after(db_uri=uri, after=before["as_of_seq"]) == []
        conn.execute("DROP TRIGGER reject_state")

    stored = append_event(db_uri=uri, event=turn)
    assert stored.stored and stored.row.seq == before["as_of_seq"] + 1
    committed = _snapshot(client=client)
    assert committed["as_of_seq"] == stored.row.seq
    assert committed["sessions"][0]["state"] == "working"
    duplicate = append_event(db_uri=uri, event=turn)
    assert not duplicate.stored and duplicate.row.seq == stored.row.seq
    assert _snapshot(client=client) == committed


def test_snapshot_keeps_the_state_at_its_cursor_while_a_new_event_commits(client, scope, factory_home, monkeypatch):
    before = _snapshot(client=client)
    cursor_read, writer_finished = Event(), Event()
    read_position = snapshot.read_stream_position

    def pause_after_cursor(*, session):
        position = read_position(session=session)
        cursor_read.set()
        assert writer_finished.wait(timeout=10)
        return position

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as reader:
        patch.setattr(snapshot, "read_stream_position", pause_after_cursor)
        pending = reader.submit(_snapshot, client=client)
        try:
            assert cursor_read.wait(timeout=10)
            updated = append_event(db_uri=factory_home.db_uri, event=_turn(scope=scope))
        finally:
            writer_finished.set()
        assert pending.result(timeout=10) == before
    latest = _snapshot(client=client)
    assert latest["as_of_seq"] == updated.row.seq
    assert latest["sessions"][0]["state"] == "working"
