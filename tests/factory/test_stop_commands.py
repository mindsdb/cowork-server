"""The desktop stop protocol through the authenticated API, event writer, and durable projection."""

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from cowork import app_secret
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import events, stop_commands
from cowork.factory.contract import STOP_ALL_NOW_PATH, STOP_NOW_PATH, STOP_OBSERVATION_PATH, STOP_READY_PATH
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import FactorySessionRow
from cowork.factory.session_rows import read_session_state
from cowork.factory.session_state import SessionProjection
from cowork.factory.stop_commands import lifecycle_stop_capability
from cowork.factory.write_path import read_transaction
from cowork.server import create_app
from tests._launch_handoff import GOOD, SECRET, TOKEN

HEADERS = {"Authorization": f"Bearer {TOKEN}", app_secret.HEADER: SECRET}


@pytest.fixture
def desktop(factory_home, monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "owner")
    monkeypatch.setattr(app_secret, "_handoff", app_secret.LaunchHandoff(**GOOD))
    get_app_settings.cache_clear()
    run_factory_migrations(db_uri=factory_home.db_uri)
    client = TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 3456))
    try:
        yield client
    finally:
        client.close()


def agent(uri, name, *, owner="owner", state="working", harness="claude_code", flow_agent="coordinator"):
    scope = dict(user_id=owner, project_id="project", session_id=name, harness=harness)
    append_event(db_uri=uri, event=events.SessionLaunching(
        **scope, source="launcher", data=events.SessionLaunchingData(
            name=name, mode="manual", flow_agent=flow_agent, launch_mode="own_login" if harness == "claude_code" else None,
        ),
    ))
    if state == "starting":
        return scope
    source = events.STREAM_SOURCES.get(harness, "hook")
    append_event(db_uri=uri, event=events.TurnStarted(
        **scope, source=source, harness_session_id="conversation",
        data=events.TurnStartedData(turn_index=1, prompt="work", opened_by="user",
                                    engine_turn_id="native-1" if harness == "codex_engine" else None),
    ))
    if state == "idle":
        append_event(db_uri=uri, event=events.TurnEnded(
            **scope, source=source, data=events.TurnEndedData(turn_index=1, reason="stop"),
        ))
    return scope


def observe(client, command, outcome, *, at=None, reason=None):
    reasons = {"reason": reason} if reason is not None else {}
    return client.post(STOP_OBSERVATION_PATH, headers=HEADERS, json={
        "session_id": command["session_id"], "attempt_id": command["attempt_id"],
        "outcome": outcome, "at": at or datetime.now(UTC).isoformat(), **reasons,
    })


def test_bulk_scopes_targets_and_claims_once(desktop, factory_home):
    uri = factory_home.db_uri
    agent(uri, "coordinator")
    agent(uri, "no-turn", state="idle", harness="codex_engine")
    agent(uri, "already-starting", state="starting")
    agent(uri, "another-owner", owner="different")
    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(lambda _: desktop.post(STOP_ALL_NOW_PATH, headers=HEADERS), range(2)))
    assert all(result.status_code == 200 for result in results), [r.text for r in results]
    commands = [command for result in results for command in result.json()["commands"]]
    assert len(commands) == 1
    command = commands[0]
    assert (command["session_id"], command["harness"], command["force"]) == ("coordinator", "claude_code", False)
    assert all(result.json()["pending"] for result in results)
    assert read_session_state(db_uri=uri, user_id="owner", project_id="project", session_id="no-turn") == "stopped"
    assert desktop.post(STOP_NOW_PATH, headers=HEADERS, json={"session_id": "another-owner"}).status_code == 404
    assert observe(desktop, command, "forced").status_code == 409
    assert observe(desktop, command, "dispatched").status_code == 409
    assert observe(desktop, command, "authorized").status_code == 204
    assert observe(desktop, command, "authorized").status_code == 409
    assert observe(desktop, command, "dispatched").status_code == 204
    escape_watch, = desktop.post(STOP_READY_PATH, headers=HEADERS).json()["watches"]
    assert observe(desktop, command, "dispatched").status_code == 409
    assert observe(desktop, command, "force_offered").status_code == 204
    force = desktop.post(STOP_NOW_PATH, headers=HEADERS, json={"session_id": "coordinator", "force": True})
    assert force.json()["commands"] == [{**command, "force": True}]
    assert observe(desktop, command, "force_authorized").status_code == 204
    assert observe(desktop, command, "forced").status_code == 204
    force_watch, = desktop.post(STOP_READY_PATH, headers=HEADERS).json()["watches"]
    assert force_watch["sent_at"] > escape_watch["sent_at"]
    assert observe(desktop, command, "stopped", at=escape_watch["sent_at"]).status_code == 409
    assert observe(desktop, command, "stopped").status_code == 204
    assert observe(desktop, command, "stopped").status_code == 409
    stopped = [(r.session_id, r.data["how"]) for r in events_after(db_uri=uri, after=0) if r.kind == "stopped"]
    assert stopped == [("no-turn", "now"), ("coordinator", "force")]
    # The window asked for each of these Stops, which Activity reads as the user's.
    requested = sorted((r.session_id, r.source) for r in events_after(db_uri=uri, after=0) if r.kind == "stop.requested")
    assert requested == [("coordinator", "window"), ("no-turn", "window")]


def test_stop_endpoints_require_desktop_process_credentials(desktop):
    for path in [STOP_NOW_PATH, STOP_ALL_NOW_PATH, STOP_READY_PATH, STOP_OBSERVATION_PATH]:
        assert desktop.post(path, json={}).status_code == 401, path
        assert desktop.post(path, headers={"Authorization": f"Bearer {TOKEN}"}, json={}).status_code == 403, path


def test_ready_poll_claims_only_after_limit_resumes(desktop, factory_home):
    uri = factory_home.db_uri
    scope = agent(uri, "held")
    append_event(db_uri=uri, event=events.LimitReached(
        **scope, source="hook", data=events.LimitReachedData(),
    ))
    for path, body in [(STOP_NOW_PATH, {"session_id": "held"}), (STOP_ALL_NOW_PATH, {}), (STOP_READY_PATH, {})]:
        result = desktop.post(path, headers=HEADERS, json=body)
        assert result.json() == {"commands": [], "pending": True, "watches": []}, result.text
    append_event(db_uri=uri, event=events.LimitResumed(**scope, source="hook", data=events.NoData()))
    response = desktop.post(STOP_READY_PATH, headers=HEADERS)
    command, = response.json()["commands"]
    assert command["session_id"] == "held"
    assert desktop.post(STOP_READY_PATH, headers=HEADERS).json() == {"commands": [], "pending": True, "watches": []}
    # A reading from before the turn sent no key, so the next poll claims it again.
    assert observe(desktop, command, "no_row").status_code == 204
    assert observe(desktop, command, "dispatched").status_code == 409
    again, = desktop.post(STOP_READY_PATH, headers=HEADERS).json()["commands"]
    assert again == command
    for outcome in ("authorized", "dispatched", "stopped"):
        assert observe(desktop, again, outcome).status_code == 204
    # The coordinator stopped, and desktop main ends its process next.
    assert read_session_state(db_uri=uri, user_id="owner", project_id="project", session_id="held") == "stopping"


def test_an_earlier_stops_late_receipt_confirms_it_while_a_second_one_waits_out_a_limit(desktop, factory_home):
    uri = factory_home.db_uri
    scope = agent(uri, "held")

    def prompt(turn_index):
        append_event(db_uri=uri, event=events.TurnStarted(
            **scope, source="hook", harness_session_id="conversation",
            data=events.TurnStartedData(turn_index=turn_index, prompt="more", opened_by="user"),
        ))

    first, = desktop.post(STOP_NOW_PATH, headers=HEADERS, json={"session_id": "held"}).json()["commands"]
    assert observe(desktop, first, "authorized").status_code == 204
    sent_at = datetime.now(UTC).isoformat()
    prompt(2)
    desktop.post(STOP_NOW_PATH, headers=HEADERS, json={"session_id": "held"})
    append_event(db_uri=uri, event=events.LimitReached(**scope, source="hook", data=events.LimitReachedData()))
    prompt(3)
    assert observe(desktop, first, "dispatched", at=sent_at).status_code == 204
    assert [(row.data["attempt_id"], row.data["turn_index"]) for row in events_after(db_uri=uri, after=0)
            if row.kind == "stopped"] == [(first["attempt_id"], 1)]


def test_the_users_own_turn_after_an_allowed_tool_and_a_limit_ends_the_waiting_stop(desktop, factory_home):
    uri = factory_home.db_uri
    scope = agent(uri, "held")
    turn = dict(**scope, source="hook", harness_session_id="conversation")
    append_event(db_uri=uri, event=events.AskOpened(
        **turn, data=events.AskOpenedData(
            kind="permission", ask_id="ask", tool_name="Bash", summary="Run a command", answerable_in=["tab"],
        ),
    ))
    assert desktop.post(STOP_NOW_PATH, headers=HEADERS, json={"session_id": "held"}).json()["commands"] == []
    append_event(db_uri=uri, event=events.AskAnswered(
        **turn, data=events.AskAnsweredData(ask_id="ask", decision="allow_once", answered_in="tab"),
    ))
    append_event(db_uri=uri, event=events.LimitReached(**scope, source="hook", data=events.LimitReachedData()))
    append_event(db_uri=uri, event=events.TurnStarted(
        **turn, data=events.TurnStartedData(turn_index=2, prompt="more", opened_by="user"),
    ))
    append_event(db_uri=uri, event=events.TurnEnded(**turn, data=events.TurnEndedData(turn_index=2, reason="stop")))
    assert read_session_state(db_uri=uri, user_id="owner", project_id="project", session_id="held") == "idle"


@pytest.mark.parametrize("opened_by", ["user", "peer_message"])
@pytest.mark.parametrize("path", [STOP_NOW_PATH, STOP_ALL_NOW_PATH])
def test_a_turn_after_a_limit_gets_the_waiting_key_at_once_only_when_another_session_started_it(
    desktop, factory_home, opened_by, path,
):
    uri = factory_home.db_uri
    scope = agent(uri, "held")
    append_event(db_uri=uri, event=events.LimitReached(**scope, source="hook", data=events.LimitReachedData()))
    stop = {"session_id": "held"}
    assert desktop.post(STOP_NOW_PATH, headers=HEADERS, json=stop).json()["commands"] == []
    append_event(db_uri=uri, event=events.TurnStarted(
        **scope, source="hook", harness_session_id="conversation",
        data=events.TurnStartedData(turn_index=2, prompt="more", opened_by=opened_by),
    ))
    ready = desktop.post(STOP_READY_PATH, headers=HEADERS).json()
    if opened_by == "user":
        # Claude Code's own continuation reads as the user's prompt too, so desktop main keeps asking. The next Stop
        # now is a stop of its own.
        assert ready == {"commands": [], "pending": True, "watches": []}
        ready = desktop.post(path, headers=HEADERS, json=stop if path == STOP_NOW_PATH else {}).json()
    command, = ready["commands"]
    assert (command["turn_index"], command["harness_session_id"]) == (2, "conversation")
    for outcome in ("authorized", "dispatched", "stopped"):
        assert observe(desktop, command, outcome).status_code == 204
    # The coordinator stopped, and desktop main ends its process next.
    assert read_session_state(db_uri=uri, user_id="owner", project_id="project", session_id="held") == "stopping"


def test_an_agent_whose_own_turn_followed_a_limit_can_be_stopped_during_it_and_after_it(desktop, factory_home):
    uri = factory_home.db_uri
    scope = agent(uri, "held")

    def row() -> SessionProjection:
        with read_transaction(db_uri=uri) as db:
            return SessionProjection.model_validate(db.get(FactorySessionRow, "held").projection)

    append_event(db_uri=uri, event=events.LimitReached(**scope, source="hook", data=events.LimitReachedData()))
    stop = {"session_id": "held"}
    assert desktop.post(STOP_NOW_PATH, headers=HEADERS, json=stop).json()["commands"] == []
    assert lifecycle_stop_capability(row()) is None
    turn = dict(**scope, source="hook", harness_session_id="conversation")
    append_event(db_uri=uri, event=events.TurnStarted(
        **turn, data=events.TurnStartedData(turn_index=2, prompt="more", opened_by="user"),
    ))
    assert lifecycle_stop_capability(row()) == "graceful"
    append_event(db_uri=uri, event=events.TurnEnded(**turn, data=events.TurnEndedData(turn_index=2, reason="stop")))
    assert desktop.post(STOP_READY_PATH, headers=HEADERS).json() == {"commands": [], "pending": False, "watches": []}
    assert desktop.post(STOP_NOW_PATH, headers=HEADERS, json=stop).json()["commands"] == []
    assert row().state == "stopped"


def test_lost_claim_expires_without_replaying_a_key(desktop, factory_home, monkeypatch):
    agent(factory_home.db_uri, "busy")
    command, = desktop.post(STOP_NOW_PATH, headers=HEADERS, json={"session_id": "busy"}).json()["commands"]
    monkeypatch.setattr(stop_commands, "_CLAIM_TIMEOUT", timedelta(0))
    assert desktop.post(STOP_READY_PATH, headers=HEADERS).json() == {"pending": False, "commands": [], "watches": []}
    assert observe(desktop, command, "dispatched").status_code == 409
    assert read_session_state(db_uri=factory_home.db_uri, user_id="owner", project_id="project", session_id="busy") == "working"


def test_accepted_engine_cancel_is_not_reissued_by_a_click_or_bulk_stop(desktop, factory_home):
    uri = factory_home.db_uri
    scope = agent(uri, "engine", harness="codex_engine")
    click = {"session_id": "engine"}
    command, = desktop.post(STOP_NOW_PATH, headers=HEADERS, json=click).json()["commands"]
    assert (command["turn_index"], command["harness_session_id"], command["engine_turn_id"]) == (1, "conversation", "native-1")
    assert observe(desktop, command, "authorized").status_code == 204
    assert observe(desktop, command, "dispatched").status_code == 204
    assert observe(desktop, command, "awaiting_confirmation").status_code == 204
    for path, body in [(STOP_NOW_PATH, click), (STOP_ALL_NOW_PATH, {}), (STOP_READY_PATH, {})]:
        assert desktop.post(path, headers=HEADERS, json=body).json()["commands"] == []
    append_event(db_uri=uri, event=events.TurnEnded(
        **scope, source="engine", data=events.TurnEndedData(turn_index=1, reason="interrupt"),
    ))
    assert read_session_state(db_uri=uri, user_id="owner", project_id="project", session_id="engine") == "stopped"
    receipts = events_after(db_uri=uri, after=0)
    turn_end, = [row for row in receipts if row.kind == "turn.ended"]
    assert turn_end.data["session_state_transition"] is None
    assert [row.kind for row in receipts].count("stopped") == 1


def test_reload_observes_the_issued_key_without_reclaiming_it(desktop, factory_home, monkeypatch):
    agent(factory_home.db_uri, "busy")
    command, = desktop.post(STOP_NOW_PATH, headers=HEADERS, json={"session_id": "busy"}).json()["commands"]
    assert observe(desktop, command, "authorized").status_code == 204
    assert observe(desktop, command, "dispatched").status_code == 204
    monkeypatch.setattr(stop_commands, "_CLAIM_TIMEOUT", timedelta(0))
    for outcome in ("no_row", "no_row", "force_offered"):
        assert observe(desktop, command, outcome).status_code == 204
        batch = desktop.post(STOP_READY_PATH, headers=HEADERS).json()
        assert batch["commands"] == []
        watch, = batch["watches"]
        assert watch["attempt_id"] == command["attempt_id"]
        assert watch["turn_index"] == 1 and watch["harness_session_id"] == "conversation"
        assert watch["force_offered"] is (outcome == "force_offered")
        assert desktop.post(STOP_ALL_NOW_PATH, headers=HEADERS).json()["commands"] == []
    assert observe(desktop, command, "stopped").status_code == 204
    assert desktop.post(STOP_READY_PATH, headers=HEADERS).json()["watches"] == []


@pytest.mark.parametrize(("user_stop", "state"), [(True, "stopped"), (False, "working")])
def test_an_interrupt_claude_code_reported_confirms_a_stop_its_agent_list_reads_busy(desktop, factory_home, user_stop, state):
    """Claude Code's agent list reads an interrupted session busy for as long as its background task runs. Its own
    Interrupt hook, for the key in the terminal, then confirms the stop. An Interrupt that names no key doesn't."""
    uri = factory_home.db_uri
    scope = agent(uri, "busy", flow_agent="build")
    command, = desktop.post(STOP_NOW_PATH, headers=HEADERS, json={"session_id": "busy"}).json()["commands"]
    for outcome in ("authorized", "dispatched"):
        assert observe(desktop, command, outcome).status_code == 204
    append_event(db_uri=uri, event=events.TurnEnded(**scope, source="hook", data=events.TurnEndedData(
        turn_index=1, reason="interrupt", user_stop=user_stop, by_user=True,
    )))

    def now():
        return read_session_state(db_uri=uri, user_id="owner", project_id="project", session_id="busy")

    # A message that Claude Code still queues opens its turn within this wait, so the hook alone confirms nothing.
    assert now() == "working"
    assert observe(desktop, command, "force_offered").status_code == 204
    assert now() == state
    stops = [(row.data["attempt_id"], row.data["how"], row.data["turn_index"]) for row in events_after(db_uri=uri, after=0)
             if row.kind == "stopped"]
    assert stops == ([(command["attempt_id"], "now", 1)] if user_stop else [])


@pytest.mark.parametrize(("written", "how"), [(True, "force"), (False, "now")])
def test_force_grant_survives_an_older_escape_watcher_until_the_write_receipt(desktop, factory_home, written, how):
    uri = factory_home.db_uri
    agent(uri, "race")
    command, = desktop.post(STOP_NOW_PATH, headers=HEADERS, json={"session_id": "race"}).json()["commands"]
    for action in ("authorized", "dispatched", "force_offered"):
        assert observe(desktop, command, action).status_code == 204
    assert desktop.post(STOP_NOW_PATH, headers=HEADERS, json={"session_id": "race", "force": True}).json()["commands"]
    assert observe(desktop, command, "force_authorized").status_code == 204
    sent = datetime.now(UTC)
    idle = sent + timedelta(milliseconds=50)
    for outcome, status in [("no_row", 409), ("dialog", 409), ("force_offered", 409), ("stopped", 204)]:
        receipt = desktop.post(STOP_OBSERVATION_PATH, headers=HEADERS, json={
            "session_id": "race", "attempt_id": command["attempt_id"],
            "watching": True, "outcome": outcome, "at": idle.isoformat(),
        })
        assert receipt.status_code == status, receipt.text
    assert all(event.kind != "stopped" for event in events_after(db_uri=uri, after=0))
    assert observe(desktop, command, "forced" if written else "unconfirmed", at=sent.isoformat()).status_code == 204
    stops = [event for event in events_after(db_uri=uri, after=0) if event.kind == "stopped"]
    assert [(event.data["how"], event.at) for event in stops] == [(how, idle)]
    assert not desktop.post(STOP_NOW_PATH, headers=HEADERS, json={"session_id": "race", "force": True}).json()["commands"]
