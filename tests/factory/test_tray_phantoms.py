"""A send whose screen read idle ends a drained turn or an orphan that no hook of the writer's confirmed, and
every later read sees that phantom end."""

from datetime import UTC, datetime, timedelta

import pytest
from sqlmodel import col, select

from cowork.factory import claude_agent_view
from cowork.factory.claude_agent_view import AgentViewTracker, observe_agent_view
from cowork.factory.contract import AgentViewPoll, AgentViewRow, AgentViewSession, HostedTabExit
from cowork.factory.hosted_tabs import record_exit
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import FactoryEventRow
from cowork.factory.tray_turns import UNSTORED_SEQ, LaunchTurns, launch_of
from cowork.factory.write_path import read_transaction
from tests.factory.test_tray_joins import (
    MARGIN,
    OTHER,
    _delivery,
    _projection,
    _prompt,
    _queues,
    _send,
    _take_back,
    _typed_send,
    _working_send,
)
from tests.factory.tray_setup import (
    MAIN,
    WRITER,
    add_note,
    hook,
    hook_capability,
    ready_writer,
    send,
    set_state,
    write,
    written,
)

#: When the writer's first turn started: the phantom end takes the send's own
#: time, so every hook here sits in the minutes before it.
BEFORE = timedelta(minutes=5)


@pytest.fixture
def writer(*, factory_home, library_api, handoff_held):
    """The writer's page and its first turn's end, minutes ago: the writer is idle."""
    run_factory_migrations(db_uri=factory_home.db_uri)
    page_id = write(db_uri=factory_home.db_uri).page_id
    seq = ready_writer(db_uri=factory_home.db_uri)
    capability = hook_capability(db_uri=factory_home.db_uri, seq=seq)
    first = datetime.now(UTC) - BEFORE
    hook(capability=capability, kind="SessionStart", source="startup", received_at=first)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Write the clock report.", prompt_id="p-0",
         received_at=first + timedelta(seconds=1))
    hook(capability=capability, kind="Stop", last_assistant_message="Saved it.", received_at=first + timedelta(seconds=2))
    set_state(db_uri=factory_home.db_uri, state="idle")
    return page_id, capability


def _phantoms(*, factory_home) -> list[dict]:
    """Each phantom end's turn, reason, phantom flag and hidden failure."""
    with read_transaction(db_uri=factory_home.db_uri) as session:
        rows = session.exec(select(FactoryEventRow).where(
            FactoryEventRow.kind == "turn.ended", FactoryEventRow.source == "sidecar",
        ).order_by(col(FactoryEventRow.seq))).all()
    keys = ("turn_index", "reason", "phantom", "hidden")
    return [{key: row.data[key] for key in keys if key in row.data} for row in rows]


def _drained(*, factory_home, library_api, page_id: str, capability, start: datetime, end: str = "Stop") -> dict:
    """A send queued under the writer's turn ``p-1``, which the turn's end
    at 20 s drained into a drained turn that no hook reported since."""
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    fields = {"last_assistant_message": "Summarized."} if end == "Stop" else {"error": end}
    hook(capability=capability, kind="Stop" if end == "Stop" else "StopFailure", prompt_id="p-1",
         received_at=start + timedelta(seconds=20), **fields)
    set_state(db_uri=factory_home.db_uri, state="working")
    return answer


def _poll(*, factory_home, capability, at: datetime, status: str) -> None:
    """Desktop main's poll of the agent list, which lists the writer's tab with ``status``."""
    observe_agent_view(db_uri=factory_home.db_uri, now=datetime.now(UTC), poll=AgentViewPoll(polled_at=at, sessions=[
        AgentViewSession(session_id=WRITER, launch_seq=capability.scope.launch_seq, pid=4242,
                         spawned_at=at - BEFORE, row=AgentViewRow(status=status)),
    ]))


def _next_send(*, library_api, page_id: str, screen_turn: str | None) -> dict:
    answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)],
                  screen_turn=screen_turn)
    assert answer.status_code == 200, answer.text
    return answer.json()


def test_an_idle_screen_ends_the_drained_turn_no_hook_confirmed(*, factory_home, library_api, writer):
    page_id, capability = writer
    start = datetime.now(UTC) - timedelta(seconds=60)
    queued = _drained(factory_home=factory_home, library_api=library_api, page_id=page_id, capability=capability,
                      start=start)
    assert _projection(factory_home=factory_home).state == "working"

    answer = _next_send(library_api=library_api, page_id=page_id, screen_turn="idle")
    assert (answer["delivered"], answer["writer_state"]) == ("to_type", "idle")
    assert _phantoms(factory_home=factory_home) == [{"turn_index": 3, "reason": "unknown", "phantom": True}]
    assert _projection(factory_home=factory_home).state == "idle"
    # The queued prompt still drained at the turn end, and the drained turn's send stays read.
    assert _queues(factory_home=factory_home, library_api=library_api, page_id=page_id)[_prompt(answer=queued)] == (
        True, start + timedelta(seconds=20),
    )
    assert _send(factory_home=factory_home, send_id=queued["send_id"]).read_at == start + timedelta(seconds=20)
    # The phantom end ended the drained turn, so a late Stop's reply answers nothing.
    hook(capability=capability, kind="Stop", last_assistant_message="Late.", prompt_id="p-drained")
    assert _send(factory_home=factory_home, send_id=queued["send_id"]).reply is None


def test_after_a_phantom_end_the_next_prompt_reads_its_send_at_once(*, factory_home, library_api, writer):
    """The phantom end leaves no turn running, so the next send's prompt is
    not queued: it reads the send at its hook, and a take-back report after
    it finds nothing to take back."""
    page_id, capability = writer
    start = datetime.now(UTC) - timedelta(seconds=60)
    _drained(factory_home=factory_home, library_api=library_api, page_id=page_id, capability=capability, start=start)
    answer = _next_send(library_api=library_api, page_id=page_id, screen_turn="idle")
    assert answer["writer_state"] == "idle"
    report = library_api.post(_delivery(send_id=answer["send_id"]), json=written(), headers=MAIN)
    assert report.json()["state"] == "typed"
    prompted = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-2",
         received_at=prompted)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reading_turn_index, stored.read_at) == ("read", 4, prompted)
    taken = _take_back(library_api=library_api, send_id=answer["send_id"], at=prompted + timedelta(seconds=2))
    assert (taken.status_code, taken.json()["state"]) == (200, "read")


@pytest.mark.parametrize("screen_turn", [None, "working"])
def test_a_screen_that_reads_working_or_cant_tell_ends_nothing(
    *, factory_home, library_api, writer, screen_turn,
):
    page_id, capability = writer
    start = datetime.now(UTC) - timedelta(seconds=60)
    _drained(factory_home=factory_home, library_api=library_api, page_id=page_id, capability=capability, start=start)
    answer = _next_send(library_api=library_api, page_id=page_id, screen_turn=screen_turn)
    assert answer["writer_state"] == "working"
    assert _phantoms(factory_home=factory_home) == []


def test_an_idle_screen_within_the_margin_of_the_drain_ends_nothing(*, factory_home, library_api, writer):
    """Claude Code drains its queue about 25 ms after its Stop hooks return,
    so a screen read just after the drain may predate the drained turn."""
    page_id, capability = writer
    start = datetime.now(UTC) - timedelta(seconds=20) + MARGIN / 2
    _drained(factory_home=factory_home, library_api=library_api, page_id=page_id, capability=capability, start=start)
    assert _next_send(library_api=library_api, page_id=page_id, screen_turn="idle")["writer_state"] == "working"
    assert _phantoms(factory_home=factory_home) == []


@pytest.mark.parametrize("confirming", ["tool_step", "queued_prompt"])
def test_a_drained_turn_its_own_hook_confirmed_stays_running(*, factory_home, library_api, writer, confirming):
    """Its tool steps, and a prompt queued under it, carry its new prompt id."""
    page_id, capability = writer
    start = datetime.now(UTC) - timedelta(seconds=60)
    _drained(factory_home=factory_home, library_api=library_api, page_id=page_id, capability=capability, start=start)
    if confirming == "tool_step":
        hook(capability=capability, kind="PostToolUse", prompt_id="p-drained", tool_name="Read",
             tool_input={"file_path": "a.md"}, tool_use_id="t-1", tool_response="x",
             received_at=start + timedelta(seconds=25))
    else:
        hook(capability=capability, kind="UserPromptSubmit", prompt="And the lint.", prompt_id="p-drained",
             received_at=start + timedelta(seconds=25))
    set_state(db_uri=factory_home.db_uri, state="working")
    assert _next_send(library_api=library_api, page_id=page_id, screen_turn="idle")["writer_state"] == "working"
    assert _phantoms(factory_home=factory_home) == []


def test_a_turn_a_prompt_hook_opened_never_ends_as_a_phantom(*, factory_home, library_api, writer):
    page_id, capability = writer
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1",
         received_at=datetime.now(UTC) - timedelta(seconds=60))
    set_state(db_uri=factory_home.db_uri, state="working")
    assert _next_send(library_api=library_api, page_id=page_id, screen_turn="idle")["writer_state"] == "working"
    assert _phantoms(factory_home=factory_home) == []


def test_an_idle_screen_ends_an_orphan_and_reads_its_send_at_the_phantom(*, factory_home, library_api, writer):
    """The orphan's prompt came while the Stop hooks of the turn that carried
    its id ran, and no hook came since."""
    page_id, capability = writer
    start = datetime.now(UTC) - timedelta(seconds=60)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Summarize each section.", prompt_id="p-1",
         received_at=start)
    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    orphan = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=orphan), prompt_id="p-1",
         received_at=start + timedelta(seconds=6))
    assert _send(factory_home=factory_home, send_id=orphan["send_id"]).state == "next_step"
    set_state(db_uri=factory_home.db_uri, state="working")

    answer = _next_send(library_api=library_api, page_id=page_id, screen_turn="idle")
    assert answer["writer_state"] == "idle"
    phantom, = _phantoms(factory_home=factory_home)
    assert phantom["turn_index"] == 3
    with read_transaction(db_uri=factory_home.db_uri) as session:
        ended = session.exec(select(FactoryEventRow.at).where(FactoryEventRow.source == "sidecar",
                                                              FactoryEventRow.kind == "turn.ended")).one()
    stored = _send(factory_home=factory_home, send_id=orphan["send_id"])
    assert (stored.read_at, stored.reading_turn_index) == (ended, 3)
    assert stored.state in ("read", "answered")


@pytest.mark.parametrize(("error", "state"), [("rate_limit", "limit_reached"), ("server_error", "failed")])
def test_a_phantom_shows_the_failure_that_drained_its_queue(*, factory_home, library_api, writer, error, state):
    """The StopFailure drained the queued prompt, so the sidecar kept it
    historical while the drained turn ran. That turn never ran."""
    page_id, capability = writer
    start = datetime.now(UTC) - timedelta(seconds=60)
    _drained(factory_home=factory_home, library_api=library_api, page_id=page_id, capability=capability, start=start,
             end=error)
    assert _projection(factory_home=factory_home).state == "working"
    _next_send(library_api=library_api, page_id=page_id, screen_turn="idle")
    hidden = "limit.reached" if error == "rate_limit" else "failed"
    assert _phantoms(factory_home=factory_home) == [
        {"turn_index": 3, "reason": "unknown", "phantom": True, "hidden": hidden},
    ]
    assert _projection(factory_home=factory_home).state == state


def test_a_screen_read_of_another_tab_ends_nothing(*, factory_home, library_api, writer):
    """The read names the session whose tab desktop main's mirror read, and
    only the writer's own counts."""
    page_id, capability = writer
    start = datetime.now(UTC) - timedelta(seconds=60)
    _drained(factory_home=factory_home, library_api=library_api, page_id=page_id, capability=capability, start=start)
    answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)],
                  screen_turn="idle", screen_session=OTHER)
    assert (answer.status_code, answer.json()["writer_state"]) == (200, "working")
    assert _phantoms(factory_home=factory_home) == []


def _phantom_at(*, factory_home) -> datetime:
    with read_transaction(db_uri=factory_home.db_uri) as session:
        return session.exec(select(FactoryEventRow.at).where(
            FactoryEventRow.source == "sidecar", FactoryEventRow.kind == "turn.ended",
        )).one()


def _writer_turns(*, factory_home):
    with read_transaction(db_uri=factory_home.db_uri) as session:
        launch = launch_of(session=session, session_id=WRITER, seq=UNSTORED_SEQ)
        return LaunchTurns(session=session, launch=launch)


def test_a_prompt_received_before_the_phantom_but_stored_after_it_runs_on(*, factory_home, library_api, writer):
    """The send's transaction held the writer while the prompt's hook waited
    for it, so the hook is stamped before the phantom's time and stored
    after it. The phantom ended only the turns it saw, and the prompt ran at
    once at the idle writer the screen showed: its send is read at its own
    hook, and its turn runs."""
    page_id, capability = writer
    start = datetime.now(UTC) - timedelta(seconds=60)
    _drained(factory_home=factory_home, library_api=library_api, page_id=page_id, capability=capability, start=start)
    answer = _next_send(library_api=library_api, page_id=page_id, screen_turn="idle")
    assert library_api.post(_delivery(send_id=answer["send_id"]), json=written(), headers=MAIN).json()["state"] == (
        "typed"
    )
    received = _phantom_at(factory_home=factory_home) - timedelta(milliseconds=20)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-2",
         received_at=received)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.read_at, stored.reading_turn_index) == ("read", received, 4)
    turns = _writer_turns(factory_home=factory_home)
    assert turns.is_open(turn_index=4)
    assert turns.place(turn_index=4).queued is False
    # The drained turn the phantom saw still ended at it.
    assert not turns.is_open(turn_index=3)


def test_the_agent_lists_idle_end_ends_the_phantom_with_no_screen(*, factory_home, library_api, writer, monkeypatch):
    """Two idle rows with no hook since end the writer's turn, and the tray's
    drained turn no hook confirmed with it, so the next prompt is not queued
    under a turn that never ran."""
    page_id, capability = writer
    start = datetime.now(UTC) - timedelta(seconds=60)
    queued = _drained(factory_home=factory_home, library_api=library_api, page_id=page_id, capability=capability,
                      start=start)
    # This sidecar process started before the writer's hooks came.
    monkeypatch.setitem(claude_agent_view._trackers, factory_home.db_uri,
                        AgentViewTracker(started_at=start - timedelta(hours=1)))
    for seconds in (30, 35):
        _poll(factory_home=factory_home, capability=capability, at=start + timedelta(seconds=seconds), status="idle")
    assert _phantoms(factory_home=factory_home) == [{"turn_index": 3, "reason": "unknown", "phantom": True}]
    assert _send(factory_home=factory_home, send_id=queued["send_id"]).read_at == start + timedelta(seconds=20)
    answer = _next_send(library_api=library_api, page_id=page_id, screen_turn=None)
    assert answer["writer_state"] == "idle"
    library_api.post(_delivery(send_id=answer["send_id"]), json=written(), headers=MAIN)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-2")
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "read"


def test_the_agent_lists_idle_end_of_an_unheard_writer_ends_the_phantom(
    *, factory_home, library_api, writer, monkeypatch,
):
    """This sidecar process started after the writer's last hook, so the
    agent list's idle row ends the writer's turn on its own, and the tray's
    drained turn no hook confirmed with it."""
    page_id, capability = writer
    start = datetime.now(UTC) - timedelta(seconds=60)
    queued = _drained(factory_home=factory_home, library_api=library_api, page_id=page_id, capability=capability,
                      start=start)
    monkeypatch.setitem(claude_agent_view._trackers, factory_home.db_uri,
                        AgentViewTracker(started_at=start + timedelta(seconds=25)))
    for seconds in (30, 35):
        _poll(factory_home=factory_home, capability=capability, at=start + timedelta(seconds=seconds), status="idle")
    assert _phantoms(factory_home=factory_home) == [{"turn_index": 3, "reason": "unknown", "phantom": True}]
    assert _send(factory_home=factory_home, send_id=queued["send_id"]).read_at == start + timedelta(seconds=20)
    answer = _next_send(library_api=library_api, page_id=page_id, screen_turn=None)
    library_api.post(_delivery(send_id=answer["send_id"]), json=written(), headers=MAIN)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-2")
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "read"


def test_a_failure_the_phantom_shows_ends_at_a_clean_exit(*, factory_home, library_api, writer):
    """The hidden failure is the StopFailure hook's, so a clean exit after it
    ends the row, as it does after a failure the hook showed itself."""
    page_id, capability = writer
    start = datetime.now(UTC) - timedelta(seconds=60)
    _drained(factory_home=factory_home, library_api=library_api, page_id=page_id, capability=capability, start=start,
             end="server_error")
    _next_send(library_api=library_api, page_id=page_id, screen_turn="idle")
    shown = _projection(factory_home=factory_home)
    assert (shown.state, shown.failed_in_hook) == ("failed", True)
    hook(capability=capability, kind="SessionEnd", reason="prompt_input_exit", prompt_id="p-x")
    record_exit(db_uri=factory_home.db_uri, session_id=WRITER, expected_seq=capability.scope.launch_seq,
                exited=HostedTabExit(quitting=False, pid=None, exit_code=0))
    assert _projection(factory_home=factory_home).state == "done"
