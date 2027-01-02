"""A Stop of a Claude Code coordinator ends its process: the row says it is still ending until desktop main reports
that it is done with the process, and only then reads Stopped with Resume (cowork.factory.stop_commands)."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from cowork.factory import event_stream, events, stop_commands
from cowork.factory.contract import STOP_ALL_NOW_PATH, HostedTabExit, HostedTabSpawned
from cowork.factory.coordinator_lifecycle import reconcile_stopped_coordinators
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.hosted_tabs import record_exit, record_spawned
from cowork.factory.models import FactoryHostedTab
from cowork.factory.session_rows import list_project_sessions
from cowork.factory.snapshot import read_factory_state
from cowork.factory.write_path import write_transaction
from tests.factory.test_stop_commands import HEADERS, agent, desktop, observe  # noqa: F401  (fixture)
from tests.factory.test_wrap_up import _card, _end, _ready, _row, _stop, _stopped, _turn, _type_once

ENDING = ("stopping", "stopping_now", None)
STOPPED = ("stopped", "stopped", "resume")


def running(uri: str, name: str, *, state: str = "idle", harness: str = "claude_code") -> dict:
    """A coordinator whose process runs in the desktop app."""
    scope = agent(uri, name, state=state, harness=harness)
    record_spawned(db_uri=uri, session_id=name, spawned=HostedTabSpawned(
        harness_session_id=str(uuid4()), pid=4242, cwd="/work", worktree=None, extra_dirs=[], resume_effort=None,
        permission_pick=None, cowork_tools="flags",
    ))
    return scope


def shown(uri: str, name: str) -> tuple[str, str | None, str | None]:
    """What the window reads of the agent."""
    row, = [row for row in read_factory_state(db_uri=uri).sessions if row.session_id == name]
    return row.state, row.line_code, row.action_code


@pytest.mark.parametrize("how", ["now", "wrap_up"])
def test_a_stopped_coordinator_reads_stopped_only_once_its_process_is_settled(desktop, factory_home, how):
    uri = factory_home.db_uri
    running(uri, "coord")
    reply = _stop(desktop, "coord", how)
    listed, = reply["stopped_coordinators"]
    assert (listed["session_id"], listed["launch_seq"]) == ("coord", _row(uri, "coord")["launch_seq"])
    assert (reply["commands"], reply["pending"], shown(uri, "coord")) == ([], True, ENDING)
    # The sidecar's own readers, such as a restore and a second Stop, already read a Stopped agent.
    assert _row(uri, "coord")["state"] == "stopped"
    # Every poll lists it until desktop main reports, so a lost answer loses nothing.
    assert _ready(desktop)["stopped_coordinators"] == [listed]
    assert shown(uri, "coord") == ENDING
    # The project's other agents read what the window reads.
    assert [row.state for row in list_project_sessions(db_uri=uri, user_id="owner", project_id="project")] == ["stopping"]

    assert observe(desktop, {**listed, "attempt_id": "another"}, "process_settled").status_code == 409
    assert observe(desktop, listed, "process_settled").status_code == 204
    assert shown(uri, "coord") == STOPPED
    after = _ready(desktop)
    assert ("stopped_coordinators" in after, after["pending"]) == (False, False)
    assert observe(desktop, listed, "process_settled").status_code == 409


def test_a_pause_writes_the_note_before_the_process_ends(desktop, factory_home):
    uri = factory_home.db_uri
    scope = running(uri, "coord", state="working")
    assert "stopped_coordinators" not in _stop(desktop, "coord")
    _end(uri, scope, 1)
    _type_once(desktop, uri, scope, 2)
    assert "stopped_coordinators" not in _ready(desktop)
    _card(uri, scope)
    _end(uri, scope, 2)
    listed, = _ready(desktop)["stopped_coordinators"]
    # It keeps reading Pausing until its process ended, so it never reads Working before Paused.
    assert (_stopped(uri), shown(uri, "coord")) == ([("coord", "wrap_up", True)], ("stopping", "stopping_wrap_up", "stop_now"))
    assert observe(desktop, listed, "process_settled").status_code == 204
    assert shown(uri, "coord") == ("stopped", "stopped_wrote_note", "resume")


def test_a_stop_in_a_turn_ends_the_process_after_the_turn(desktop, factory_home):
    uri = factory_home.db_uri
    running(uri, "coord", state="working")
    reply = _stop(desktop, "coord", "now")
    command, = reply["commands"]
    assert "stopped_coordinators" not in reply
    for outcome in ("authorized", "dispatched", "stopped"):
        assert observe(desktop, command, outcome).status_code == 204
    assert [listed["session_id"] for listed in _ready(desktop)["stopped_coordinators"]] == ["coord"]
    assert shown(uri, "coord") == ENDING


def test_stop_all_lists_each_coordinator_and_no_other_agent(desktop, factory_home):
    uri = factory_home.db_uri
    running(uri, "first")
    running(uri, "second")
    running(uri, "codex", harness="codex_tab")
    append_event(db_uri=uri, event=events.SessionLaunching(
        user_id="owner", project_id="project", session_id="build", harness="claude_code", source="launcher",
        data=events.SessionLaunchingData(name="build", mode="manual", flow_agent="build", launch_mode="own_login"),
    ))
    scope = dict(user_id="owner", project_id="project", session_id="build", harness="claude_code")
    record_spawned(db_uri=uri, session_id="build", spawned=HostedTabSpawned(
        harness_session_id=str(uuid4()), pid=4243, cwd="/work", worktree=None, extra_dirs=[], resume_effort=None,
        permission_pick=None, cowork_tools="flags",
    ))
    _turn(uri, scope, 1)
    _end(uri, scope, 1)
    reply = desktop.post(STOP_ALL_NOW_PATH, headers=HEADERS, json={"how": "wrap_up"}).json()
    assert [listed["session_id"] for listed in reply["stopped_coordinators"]] == ["first", "second"]
    assert [shown(uri, name) for name in ("first", "second")] == [ENDING, ENDING]
    assert [shown(uri, name) for name in ("codex", "build")] == [STOPPED] * 2


def closed(uri: str, name: str) -> None:
    """The tab's row as it reads once its terminal closed."""
    with write_transaction(db_uri=uri) as db:
        db.get(FactoryHostedTab, name).closed_at = datetime.now(UTC)


def quit_with_the_app(uri: str, name: str) -> None:
    record_exit(db_uri=uri, session_id=name, exited=HostedTabExit(quitting=True, exit_code=0, pid=4242))


@pytest.mark.parametrize("gone", [closed, quit_with_the_app])
def test_a_coordinator_whose_process_is_gone_reads_stopped_at_once(desktop, factory_home, gone):
    uri = factory_home.db_uri
    running(uri, "coord")
    gone(uri, "coord")
    assert "stopped_coordinators" not in _stop(desktop, "coord")
    assert shown(uri, "coord") == STOPPED


@pytest.mark.parametrize("relaunched", [False, True])
def test_a_stop_before_the_process_is_reported_hands_it_over(desktop, factory_home, relaunched):
    """A hook can beat desktop main's report of the process, also of a relaunch, whose tab row still names the launch
    before."""
    uri = factory_home.db_uri
    if relaunched:
        running(uri, "coord")
        quit_with_the_app(uri, "coord")
    agent(uri, "coord", state="idle")
    listed, = _stop(desktop, "coord")["stopped_coordinators"]
    assert (listed["launch_seq"], shown(uri, "coord")) == (_row(uri, "coord")["launch_seq"], ENDING)


def test_a_process_the_desktop_never_settles_reads_stopped_after_the_limit_with_no_poll(desktop, factory_home):
    uri = factory_home.db_uri
    running(uri, "coord")
    listed = _stop(desktop, "coord")["stopped_coordinators"]
    now = datetime.now(UTC)
    reconcile_stopped_coordinators(db_uri=uri, now=now + timedelta(seconds=50))
    assert (_ready(desktop)["stopped_coordinators"], shown(uri, "coord")) == (listed, ENDING)
    reconcile_stopped_coordinators(db_uri=uri, now=now + timedelta(seconds=61))
    assert shown(uri, "coord") == STOPPED
    after = _ready(desktop)
    assert ("stopped_coordinators" in after, after["pending"]) == (False, False)


def test_a_stop_confirmed_after_the_limit_still_hands_the_process_over(desktop, factory_home, monkeypatch):
    """Desktop main sends a receipt again until the sidecar takes it, with the time the turn ended."""
    uri = factory_home.db_uri
    running(uri, "coord", state="working")
    command, = _stop(desktop, "coord", "now")["commands"]
    for outcome in ("authorized", "dispatched"):
        assert observe(desktop, command, outcome).status_code == 204
    ended_at = datetime.now(UTC)
    late = ended_at + timedelta(seconds=90)

    class Late(datetime):
        @classmethod
        def now(cls, tz=None):
            return late.astimezone(tz)

    monkeypatch.setattr(event_stream, "datetime", Late)
    monkeypatch.setattr(stop_commands, "datetime", Late)
    assert observe(desktop, command, "stopped", at=ended_at.isoformat()).status_code == 204
    reconcile_stopped_coordinators(db_uri=uri, now=late + timedelta(seconds=5))
    listed, = _ready(desktop)["stopped_coordinators"]
    assert shown(uri, "coord") == ENDING
    assert observe(desktop, listed, "process_settled", at=ended_at.isoformat()).status_code == 204
    assert shown(uri, "coord") == STOPPED


@pytest.mark.parametrize("outlived", ["next_prompt", "preserve_current_turn"])
def test_a_stop_the_users_next_prompt_outlived_ends_no_process(desktop, factory_home, outlived):
    uri = factory_home.db_uri
    scope = running(uri, "coord", state="working")
    command, = _stop(desktop, "coord", "now")["commands"]
    assert observe(desktop, command, "authorized").status_code == 204
    pressed = datetime.now(UTC).isoformat()
    if outlived == "preserve_current_turn":
        # The receipt of the key comes after Claude Code's agent list and hook report the end and the next turn.
        append_event(db_uri=uri, event=events.TurnEnded(
            **scope, source="agent_view", harness_session_id="conversation",
            data=events.TurnEndedData(turn_index=1, reason="interrupt"),
        ))
        _turn(uri, scope, 2)
    assert observe(desktop, command, "dispatched", at=pressed).status_code == 204
    if outlived == "next_prompt":
        _turn(uri, scope, 2)
    stopped, = [row.data for row in events_after(db_uri=uri, after=0) if row.kind == "stopped"]
    assert (stopped[outlived], stopped["ends_process"]) == (True, False)
    assert shown(uri, "coord")[0] == "working"
    assert "stopped_coordinators" not in _ready(desktop)


@pytest.mark.parametrize("how", ["now", "wrap_up"])
def test_a_second_stop_while_the_process_ends_records_nothing(desktop, factory_home, how):
    uri = factory_home.db_uri
    running(uri, "coord")
    first = _stop(desktop, "coord")
    before = [row.seq for row in events_after(db_uri=uri, after=0)]
    assert _stop(desktop, "coord", how)["stopped_coordinators"] == first["stopped_coordinators"]
    assert [row.seq for row in events_after(db_uri=uri, after=0)] == before


def test_the_users_own_prompt_takes_the_coordinator_out_of_the_end(desktop, factory_home):
    uri = factory_home.db_uri
    scope = running(uri, "coord")
    listed, = _stop(desktop, "coord")["stopped_coordinators"]
    _turn(uri, scope, 2)
    assert shown(uri, "coord")[0] == "working"
    assert "stopped_coordinators" not in _ready(desktop)
    assert observe(desktop, listed, "process_settled").status_code == 409
    assert shown(uri, "coord")[0] == "working"
