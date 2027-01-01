"""Hook receipts and turn records when a process exits or an existing session gains the adapter."""

from datetime import UTC, datetime
from uuid import uuid4

import pytest
from sqlmodel import select

from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.factory import events
from cowork.factory.claude_hook_adapter import store_hook
from cowork.factory.contract import GoCheckRequest, HostedTabExit, HostedTabSpawned
from cowork.factory.coordinator_notes import with_coordinator_notes
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.hook_inputs import HOOK_INPUT
from cowork.factory.hooks import ReceivedHook
from cowork.factory.hosted_tabs import record_exit, record_spawned
from cowork.factory.launches import use_go
from cowork.factory.models import (
    AskRow, FactoryClaudeHookState, FactoryConversationRecordRow, FactoryHostedExit, FactoryHostedTab, FactorySessionRow, MeasurementClock,
    MeasurementToolObservation,
)
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_launch_go import ASK, OWNER, START_LINE, recorded_go, store  # noqa: F401


@pytest.fixture
def process(store):
    recorded_go(store)
    session_id = str(uuid4())
    go = use_go(db_uri=store.db_uri, request=GoCheckRequest(
        session_id=session_id, ask_id=ASK, telemetry="cowork", harness_version=None,
    ))
    return CapabilityRecord(purpose="hooks", session_id=session_id, scope=SessionScope(
        db_uri=store.db_uri, user_id=OWNER, project_id=store.project_id, work_item_id=store.work_item_id,
        harness="claude_code", flow_agent="start_work", launch_mode="own_login", launch_seq=go.launch_seq,
    ))


def send(capability, kind, *, conversation="first", **fields):
    at = datetime.now(UTC)
    store_hook(ReceivedHook(
        capability=capability, received_at=at,
        payload=HOOK_INPUT.validate_python({"session_id": conversation, "hook_event_name": kind, **fields}),
    ))
    return at


@pytest.mark.parametrize("quitting", [True, False])
def test_a_quiet_exit_accepts_late_tool_history_without_reopening_the_run(process, quitting):
    scope = process.scope
    send(process, "SessionStart", source="startup")
    send(process, "UserPromptSubmit", prompt=START_LINE, prompt_id="start")
    send(process, "PostToolUse", tool_name="Read", tool_use_id="on-time", tool_input={}, tool_response="done")
    recorded = events_after(db_uri=scope.db_uri, after=scope.launch_seq)
    assert recorded[-2].kind == "turn.started" and recorded[-2].data["opened_by"] == "start_line"
    assert recorded[-1].kind == "tool.used" and "after_process_exit" not in recorded[-1].data
    send(process, "Stop", last_assistant_message="finished")
    record_exit(db_uri=scope.db_uri, session_id=process.session_id, expected_seq=scope.launch_seq,
                exited=HostedTabExit(quitting=quitting, pid=42, exit_code=0))
    with read_transaction(db_uri=scope.db_uri) as db:
        before = db.get(FactorySessionRow, process.session_id).projection
        assert before["state"] == ("idle" if quitting else "done")
    cursor = events_after(db_uri=scope.db_uri, after=0)[-1].seq
    send(process, "UserPromptSubmit", prompt="a delayed opener")
    send(process, "Stop", last_assistant_message="a delayed stop")
    send(process, "SessionEnd", reason="prompt_input_exit")
    tool = dict(tool_name="Read", tool_use_id="late", tool_input={}, tool_response="original tool result", prompt_id="start")
    send(process, "PostToolUse", **tool)
    last = send(process, "PostToolUse", **tool)
    new = events_after(db_uri=scope.db_uri, after=cursor)
    assert [(e.kind, e.data["output"], e.data["after_process_exit"]) for e in new] == [
        ("tool.used", "original tool result", True),
    ]
    with read_transaction(db_uri=scope.db_uri) as db:
        state = db.get(FactoryClaudeHookState, process.session_id)
        assert (state.turn_index, state.last_received_at, state.pending_end_reason) == (1, last, None)
        assert db.get(FactorySessionRow, process.session_id).projection == before
        conversation = db.exec(select(FactoryConversationRecordRow).where(
            FactoryConversationRecordRow.session_id == process.session_id,
        )).one()
        assert conversation.turns == 1
        clocks = db.exec(select(MeasurementClock).where(MeasurementClock.session_id == process.session_id)).all()
        assert len(clocks) == 1 and clocks[0].ended_at is not None
        tools = db.exec(select(MeasurementToolObservation).where(MeasurementToolObservation.session_id == process.session_id)).all()
        assert {(t.tool_use_id, t.turn_index) for t in tools} == {("on-time", 1), ("late", 1)}


@pytest.mark.parametrize("hook_first", [False, True])
@pytest.mark.parametrize("exit_code", [0, 7])
def test_process_result_after_stop_failure_in_either_order(process, hook_first, exit_code):
    uri, session_id = process.scope.db_uri, process.session_id
    send(process, "SessionStart", source="startup")
    send(process, "UserPromptSubmit", prompt="work")
    send(process, "StopFailure", error="api_error")
    if hook_first:
        send(process, "SessionEnd", reason="prompt_input_exit")
    record_exit(db_uri=uri, session_id=session_id, expected_seq=process.scope.launch_seq,
                exited=HostedTabExit(quitting=False, pid=42, exit_code=exit_code))
    if not hook_first:
        send(process, "SessionEnd", reason="prompt_input_exit")
    rows = events_after(db_uri=uri, after=process.scope.launch_seq)
    assert sum(row.kind == "session.ended" for row in rows) == 1
    assert [(row.data["reason"], row.data["session_state_transition"]) for row in rows if row.kind == "failed"] == (
        [("api_error", "failed"), ("process_exit", None)] if exit_code else [("api_error", "failed")]
    )
    with read_transaction(db_uri=uri) as db:
        projection = db.get(FactorySessionRow, session_id).projection
        assert projection["state"] == ("failed" if exit_code else "done")


def test_late_stop_and_tool_keep_their_prompt_when_a_second_turn_is_running(process):
    uri, session_id = process.scope.db_uri, process.session_id
    send(process, "SessionStart", source="startup")
    send(process, "UserPromptSubmit", prompt="first", prompt_id="p1")
    send(process, "UserPromptSubmit", prompt="second", prompt_id="p2")
    with read_transaction(db_uri=uri) as db:
        before = db.get(FactorySessionRow, session_id).projection
        observed = db.get(MeasurementClock, (session_id, 2)).observed_at
    send(process, "Stop", prompt_id="p1", last_assistant_message="first reply")
    send(process, "PostToolUse", tool_name="Read", tool_input={}, tool_use_id="late", prompt_id="p1")
    send(process, "Stop", prompt_id="unknown")
    rows = events_after(db_uri=uri, after=process.scope.launch_seq)
    assert [(r.prompt_id, r.data["turn_index"]) for r in rows if r.kind == "turn.ended"] == [("p1", 1)]
    assert rows[-1].kind == "tool.used" and rows[-1].data["after_turn_end"]
    with read_transaction(db_uri=uri) as db:
        assert db.get(FactorySessionRow, session_id).projection == before
        assert db.get(MeasurementClock, (session_id, 1)).ended_at is not None
        current = db.get(MeasurementClock, (session_id, 2))
        assert current.ended_at is None and current.observed_at == observed
        assert db.get(MeasurementToolObservation, (session_id, 1, "late")) is not None
    record_exit(db_uri=uri, session_id=session_id, expected_seq=process.scope.launch_seq,
                exited=HostedTabExit(quitting=True, pid=42, exit_code=0))
    assert events_after(db_uri=uri, after=rows[-1].seq)[0].kind == "interrupted"


def _clock_ended(*, uri: str, session_id: str, turn_index: int) -> bool:
    with read_transaction(db_uri=uri) as db:
        return db.get(MeasurementClock, (session_id, turn_index)).ended_at is not None


def test_a_stop_closes_the_clocks_of_the_turns_a_tool_step_folded_into_it(process):
    """Claude Code gives a queued prompt the running turn's prompt id, and the
    main agent's next tool step folds it into the running turn."""
    uri, session_id = process.scope.db_uri, process.session_id
    send(process, "SessionStart", source="startup")
    send(process, "UserPromptSubmit", prompt="first", prompt_id="p1")
    send(process, "UserPromptSubmit", prompt="second", prompt_id="p1")
    send(process, "PostToolUse", tool_name="Read", tool_input={}, tool_use_id="fold", prompt_id="p1")
    send(process, "Stop", prompt_id="p1", last_assistant_message="both")
    assert [_clock_ended(uri=uri, session_id=session_id, turn_index=index) for index in (1, 2)] == [True, True]


def test_a_stop_failure_closes_the_failed_turns_clock_and_its_drained_turn_runs_on(process):
    """Claude Code runs the queued prompt as a drained turn when the running
    turn fails. The drained turn's tool steps and end carry a prompt id no
    prompt carried."""
    uri, session_id = process.scope.db_uri, process.session_id
    send(process, "SessionStart", source="startup")
    send(process, "UserPromptSubmit", prompt="first", prompt_id="p1")
    send(process, "UserPromptSubmit", prompt="second", prompt_id="p1")
    send(process, "StopFailure", error="server_error", prompt_id="p1")
    assert [_clock_ended(uri=uri, session_id=session_id, turn_index=index) for index in (1, 2)] == [True, False]
    send(process, "PostToolUse", tool_name="Read", tool_input={}, tool_use_id="drained", prompt_id="p-drained")
    rows = events_after(db_uri=uri, after=process.scope.launch_seq)
    assert rows[-1].kind == "tool.used" and "after_turn_end" not in rows[-1].data
    with read_transaction(db_uri=uri) as db:
        assert db.get(MeasurementToolObservation, (session_id, 2, "drained")) is not None
    send(process, "Stop", prompt_id="p-drained", last_assistant_message="second")
    assert _clock_ended(uri=uri, session_id=session_id, turn_index=2) is True
    with read_transaction(db_uri=uri) as db:
        assert db.get(FactorySessionRow, session_id).projection["state"] == "idle"


def _agent_list(process, event_type, data, *, prompt_id: str | None = None) -> None:
    """A turn event the agent list recorded for the writer's session."""
    scope = process.scope
    append_event(db_uri=scope.db_uri, event=event_type(
        user_id=scope.user_id, project_id=scope.project_id, work_item_id=scope.work_item_id,
        session_id=process.session_id, harness="claude_code", harness_session_id="first", source="agent_view",
        prompt_id=prompt_id, data=data,
    ))


@pytest.mark.parametrize("seen", ["end", "start"])
def test_the_agent_lists_turn_events_leave_the_writers_tool_steps_in_its_turn(process, seen):
    """Only the writer's own hooks and Cowork's Stop place its turns for the
    adapter. The agent list's turn end doesn't end the turn its hooks run,
    and its turn start doesn't take the tool steps of the prompt id it
    carries, so the step counts as the running turn's and the writer works
    on. The measurement clocks read the agent list's turn events as their
    own source (``measurement_timing``), which this test doesn't cover."""
    uri, session_id = process.scope.db_uri, process.session_id
    send(process, "SessionStart", source="startup")
    send(process, "UserPromptSubmit", prompt="work", prompt_id="p1")
    if seen == "end":
        _agent_list(process, events.TurnEnded, events.TurnEndedData(turn_index=1, reason="stop"))
    else:
        _agent_list(process, events.TurnStarted, events.TurnStartedData(turn_index=2, opened_by="user"), prompt_id="p1")
    send(process, "PostToolUse", tool_name="Read", tool_input={}, tool_use_id="step", prompt_id="p1")
    rows = events_after(db_uri=uri, after=process.scope.launch_seq)
    assert rows[-1].kind == "tool.used" and "after_turn_end" not in rows[-1].data
    with read_transaction(db_uri=uri) as db:
        assert db.get(FactorySessionRow, session_id).projection["state"] == "working"


def test_a_tool_step_after_its_own_stop_stays_late_when_the_agent_list_opens_a_turn(process):
    """The agent list's turn start raises the index the next prompt takes,
    but the writer's current turn is still the one its own hooks opened. A
    tool step of that turn after its Stop is late, as it is with no list."""
    uri = process.scope.db_uri
    send(process, "SessionStart", source="startup")
    send(process, "UserPromptSubmit", prompt="work", prompt_id="p1")
    send(process, "Stop", prompt_id="p1")
    _agent_list(process, events.TurnStarted, events.TurnStartedData(turn_index=2, opened_by="user"))
    send(process, "PostToolUse", tool_name="Read", tool_input={}, tool_use_id="late", prompt_id="p1")
    rows = events_after(db_uri=uri, after=process.scope.launch_seq)
    assert rows[-1].kind == "tool.used" and rows[-1].data["after_turn_end"]


@pytest.mark.parametrize("turns", [1, 2])
def test_unkeyed_tool_after_a_stop_counts_only_with_one_possible_turn(process, turns):
    uri, session_id = process.scope.db_uri, process.session_id
    send(process, "SessionStart", source="startup")
    for index in range(turns):
        send(process, "UserPromptSubmit", prompt="work", prompt_id=f"p{index}")
        send(process, "Stop", prompt_id=f"p{index}")
    with read_transaction(db_uri=uri) as db:
        before = db.get(FactorySessionRow, session_id).projection
    send(process, "PostToolUse", tool_name="Read", tool_input={}, tool_use_id="unkeyed")
    row = events_after(db_uri=uri, after=process.scope.launch_seq)[-1]
    assert row.kind == "tool.used" and row.data["after_turn_end"]
    with read_transaction(db_uri=uri) as db:
        assert db.get(FactorySessionRow, session_id).projection == before
        tools = db.exec(select(MeasurementToolObservation).where(MeasurementToolObservation.session_id == session_id)).all()
        assert [(t.tool_use_id, t.turn_index) for t in tools] == ([("unkeyed", 1)] if turns == 1 else [])


@pytest.mark.parametrize("agent_list", [False, True])
def test_resuming_the_same_conversation_does_not_make_its_previous_prompt_current(process, agent_list):
    """The agent list's own turn start for the same turn opens no prompt."""
    uri, session_id = process.scope.db_uri, process.session_id
    send(process, "SessionStart", source="startup")
    send(process, "UserPromptSubmit", prompt="work", prompt_id="old")
    send(process, "SessionEnd", reason="clear")
    send(process, "SessionStart", conversation="other", source="clear")
    send(process, "SessionEnd", conversation="other", reason="resume")
    send(process, "SessionStart", source="resume")
    if agent_list:
        scope = process.scope
        append_event(db_uri=uri, event=events.TurnStarted(
            user_id=scope.user_id, project_id=scope.project_id, work_item_id=scope.work_item_id,
            session_id=session_id, harness="claude_code", source="agent_view",
            data=events.TurnStartedData(turn_index=1, opened_by="user"),
        ))
    with read_transaction(db_uri=uri) as db:
        before = db.get(FactorySessionRow, session_id).projection
    send(process, "Stop", prompt_id="old")
    send(process, "PostToolUse", tool_name="Read", tool_input={}, tool_use_id="late", prompt_id="old")
    with read_transaction(db_uri=uri) as db:
        assert db.get(FactorySessionRow, session_id).projection == before
        assert db.get(MeasurementClock, (session_id, 1)).ended_at is not None
        assert db.get(MeasurementToolObservation, (session_id, 1, "late")) is not None


@pytest.mark.parametrize("hook_first", [False, True])
@pytest.mark.parametrize("source", ["startup", "fork", "resume"])
def test_legacy_restore_accepts_the_first_real_start_for_the_new_pid(process, hook_first, source):
    """``fork`` is a sub-session that quit before its first hook: its relaunch copies the parent's conversation again."""
    resume = source == "resume"
    uri, session_id = process.scope.db_uri, process.session_id
    original = str(uuid4())
    replacement = original if resume else str(uuid4())
    tab = HostedTabSpawned(harness_session_id=original, pid=42, cwd="/repo", worktree=None, extra_dirs=[],
                           resume_effort=None, permission_pick=None, cowork_tools="flags")
    record_spawned(db_uri=uri, session_id=session_id, spawned=tab)
    send(process, "SessionStart", conversation=original, source="startup")
    if resume:
        send(process, "UserPromptSubmit", conversation=original, prompt="prior work")
    record_exit(db_uri=uri, session_id=session_id, exited=HostedTabExit(quitting=True, pid=42, exit_code=0))
    cursor = events_after(db_uri=uri, after=0)[-1].seq
    startup = dict(conversation=replacement, source=source, permission_mode="plan",
                   model="model", cwd="/restored", session_title="private title")
    if hook_first:
        received = send(process, "SessionStart", **startup)
        with read_transaction(db_uri=uri) as db:
            staged = db.get(FactoryHostedExit, session_id).pending_restore_start
            assert staged["harness_session_id"] == replacement and "private title" not in str(staged)
        assert events_after(db_uri=uri, after=cursor) == []
    restored = tab.model_copy(update={"harness_session_id": replacement, "pid": 43})
    record_spawned(db_uri=uri, session_id=session_id, spawned=restored)
    if not hook_first:
        send(process, "Stop", conversation=original)
        send(process, "UserPromptSubmit", conversation=original, prompt="still queued")
        assert events_after(db_uri=uri, after=cursor) == []
        received = send(process, "SessionStart", **startup)
    with read_transaction(db_uri=uri) as db:
        restored_row = db.get(FactorySessionRow, session_id).projection
        # A resumed conversation whose quit cut a step comes back at its prompt, offering Continue.
        assert (restored_row["state"], restored_row["line_code"]) == ("idle", "interrupted_step" if resume else "idle")
    send(process, "UserPromptSubmit", conversation=replacement, prompt="new work", prompt_id="new")
    send(process, "Stop", conversation=replacement, prompt_id="new")
    rows = events_after(db_uri=uri, after=cursor)
    assert [r.kind for r in rows] == ["session.started", "turn.started", "turn.ended"]
    assert all(r.harness_session_id == replacement for r in rows)
    assert rows[0].at == received
    assert rows[0].data == {"model": "model", "cwd": "/restored", "permission_mode": "plan", "legacy_restore": True}
    assert rows[-1].data["turn_index"] == (2 if resume else 1)
    with read_transaction(db_uri=uri) as db:
        assert db.get(FactoryHostedTab, session_id).harness_session_id == replacement
        projection = db.get(FactorySessionRow, session_id).projection
        assert (projection["harness_session_id"], projection["state"], projection["conversation_count"]) == (replacement, "idle", 1)


def test_mismatched_staged_start_cannot_revive_a_quit_process(process):
    uri, session_id = process.scope.db_uri, process.session_id
    old, replacement = str(uuid4()), str(uuid4())
    tab = HostedTabSpawned(harness_session_id=old, pid=42, cwd="/repo", worktree=None, extra_dirs=[],
                           resume_effort=None, permission_pick=None, cowork_tools="flags")
    record_spawned(db_uri=uri, session_id=session_id, spawned=tab)
    send(process, "SessionStart", conversation=old, source="startup")
    record_exit(db_uri=uri, session_id=session_id, exited=HostedTabExit(quitting=True, pid=42, exit_code=0))
    cursor = events_after(db_uri=uri, after=0)[-1].seq
    send(process, "SessionStart", conversation=old, source="startup", model="m" * 16000,
         cwd="Authorization: Bearer hidden", prompt_id="token=hidden")
    with read_transaction(db_uri=uri) as db:
        staged = db.get(FactoryHostedExit, session_id).pending_restore_start
        assert len(staged["data"]["model"]) == 8192 and "hidden" not in str(staged)
    record_spawned(db_uri=uri, session_id=session_id, spawned=tab)
    record_spawned(db_uri=uri, session_id=session_id, spawned=tab.model_copy(update={"pid": 43, "harness_session_id": replacement}))
    assert events_after(db_uri=uri, after=cursor) == []
    send(process, "SessionStart", conversation=replacement, source="startup")
    assert [r.harness_session_id for r in events_after(db_uri=uri, after=cursor)] == [replacement]


@pytest.mark.parametrize("last_turn", [0, 4])
def test_adopting_existing_turns_keeps_their_conversation_and_start_line_attribution(process, last_turn):
    scope = process.scope
    envelope = dict(session_id=process.session_id, harness_session_id="first", harness="claude_code",
                    source="hook", user_id=scope.user_id, project_id=scope.project_id, work_item_id=scope.work_item_id)
    append_event(db_uri=scope.db_uri, event=events.SessionStarted(**envelope, data=events.SessionStartedData(cwd="/repo")))
    append_event(db_uri=scope.db_uri, event=events.TurnStarted(
        **envelope, data=events.TurnStartedData(turn_index=0, opened_by="start_line"),
    ))
    append_event(db_uri=scope.db_uri, event=events.TurnEnded(
        **envelope, data=events.TurnEndedData(turn_index=last_turn, reason="stop"),
    ))
    cursor = events_after(db_uri=scope.db_uri, after=0)[-1].seq
    send(process, "SessionEnd", reason="other")
    send(process, "SessionStart", source="compact")
    with read_transaction(db_uri=scope.db_uri) as db:
        assert db.get(FactoryClaudeHookState, process.session_id).pending_end_reason is None
    send(process, "SessionEnd", reason="clear")
    send(process, "SessionStart", source="clear", conversation="second")
    send(process, "UserPromptSubmit", prompt=START_LINE, conversation="second")
    rows = events_after(db_uri=scope.db_uri, after=cursor)
    assert [row.kind for row in rows] == ["conversation.ended", "conversation.started", "turn.started"]
    assert rows[0].data["reason"] == "clear"
    assert rows[1].data["previous_harness_session_id"] == "first"
    assert (rows[2].data["turn_index"], rows[2].data["opened_by"]) == (last_turn + 1, "user")


@pytest.mark.parametrize("prior_turns", [1, 2])
def test_late_hooks_from_a_cleared_conversation_leave_the_current_turn_open(process, prior_turns):
    first, second = str(uuid4()), str(uuid4())
    uri, session_id = process.scope.db_uri, process.session_id
    record_spawned(db_uri=uri, session_id=session_id, expected_seq=process.scope.launch_seq, spawned=HostedTabSpawned(
        harness_session_id=first, pid=42, cwd="/repo", worktree=None, extra_dirs=[], resume_effort=None, permission_pick=None,
        cowork_tools="flags",
    ))
    send(process, "SessionStart", conversation=first, source="startup")
    for index in range(prior_turns):
        send(process, "UserPromptSubmit", conversation=first, prompt="work", prompt_id=f"old-{index}")
        send(process, "Stop", conversation=first)
    send(process, "SessionEnd", conversation=first, reason="clear")
    cursor = events_after(db_uri=uri, after=0)[-1].seq
    for kind, fields in (("SessionEnd", {"reason": "other"}), ("Stop", {}), ("UserPromptSubmit", {"prompt": "delayed"})):
        send(process, kind, conversation=first, **fields)
    assert events_after(db_uri=uri, after=cursor) == []
    send(process, "SessionStart", conversation=second, source="clear", permission_mode="plan")
    send(process, "UserPromptSubmit", conversation=second, prompt="active")
    send(process, "SessionEnd", conversation=second, reason="prompt_input_exit")
    current_turn = prior_turns + 1
    with read_transaction(db_uri=uri) as db:
        before = db.get(FactorySessionRow, session_id).projection
        clock_before = db.get(MeasurementClock, (session_id, current_turn)).observed_at
    cursor = events_after(db_uri=uri, after=0)[-1].seq
    for kind, fields in (
        ("Stop", {}), ("UserPromptSubmit", {"prompt": "delayed"}), ("SessionStart", {"source": "startup"}),
        ("SessionStart", {"source": "compact"}), ("SessionEnd", {"reason": "other"}),
        ("PermissionRequest", {"tool_name": "Read", "tool_input": {}}),
    ):
        send(process, kind, conversation=first, permission_mode="default", **fields)
    tool = dict(tool_name="Read", tool_input={}, conversation=first, permission_mode="default")
    send(process, "PostToolUse", **tool, tool_use_id="with-prompt", prompt_id="old-0")
    last = send(process, "PostToolUseFailure", **tool, tool_use_id="without-prompt", error="failed")
    rows = events_after(db_uri=uri, after=cursor)
    assert [(row.kind, row.harness_session_id, row.data["after_conversation_end"]) for row in rows] == [
        ("tool.used", first, True), ("tool.used", first, True),
    ]
    with read_transaction(db_uri=uri) as db:
        state = db.get(FactoryClaudeHookState, session_id)
        assert (state.harness_session_id, state.turn_index, state.pending_end_reason, state.last_received_at) == (
            second, current_turn, "prompt_input_exit", last,
        )
        assert db.get(FactoryHostedTab, session_id).permission_mode == "plan"
        assert db.get(FactorySessionRow, session_id).projection == before
        clock = db.get(MeasurementClock, (session_id, current_turn))
        assert clock.ended_at is None and clock.observed_at == clock_before
        tools = db.exec(select(MeasurementToolObservation).where(MeasurementToolObservation.session_id == session_id)).all()
        assert {(t.tool_use_id, t.turn_index) for t in tools} == (
            {("with-prompt", 1), ("without-prompt", 1)} if prior_turns == 1 else {("with-prompt", 1)}
        )

    # An explicit resume can legitimately return to the original conversation.
    cursor = rows[-1].seq
    send(process, "SessionStart", conversation=first, source="resume")
    assert [(row.kind, row.harness_session_id) for row in events_after(db_uri=uri, after=cursor)] == [
        ("conversation.ended", second), ("conversation.started", first),
    ]

    send(process, "SessionEnd", conversation=first, reason="clear")
    record_exit(db_uri=uri, session_id=session_id, expected_seq=process.scope.launch_seq,
                exited=HostedTabExit(quitting=False, exit_code=0, pid=42))
    endings = [row for row in events_after(db_uri=uri, after=cursor) if row.kind == "session.ended"]
    assert [(row.source, row.data["reason"]) for row in endings] == [("launcher", "process_exit")]


def _agent_list_turn(capability, *, turn_index: int, kind: str = "turn.started") -> None:
    """The agent list's busy row opened, or its idle rows closed, a turn of its own."""
    scope = capability.scope
    envelope = dict(
        user_id=scope.user_id, project_id=scope.project_id, session_id=capability.session_id,
        work_item_id=scope.work_item_id, harness="claude_code", source="agent_view", at=datetime.now(UTC),
    )
    event = events.TurnStarted(**envelope, data=events.TurnStartedData(turn_index=turn_index, opened_by="user")) if (
        kind == "turn.started"
    ) else events.TurnEnded(**envelope, data=events.TurnEndedData(turn_index=turn_index, reason="unknown"))
    append_event(db_uri=scope.db_uri, event=event)


def test_the_start_line_opens_the_first_hook_turn_after_an_agent_list_turn(process):
    """The agent list saw the tab busy before the first hook came. Its turn holds no prompt."""
    send(process, "SessionStart", source="startup")
    _agent_list_turn(process, turn_index=1)
    send(process, "UserPromptSubmit", prompt=START_LINE, prompt_id="start")
    opener = events_after(db_uri=process.scope.db_uri, after=process.scope.launch_seq)[-1]
    assert (opener.kind, opener.source, opener.data["turn_index"], opener.data["opened_by"]) == (
        "turn.started", "hook", 2, "start_line",
    )



def test_the_start_line_without_cowork_skills_opens_the_first_hook_turn(process, store):
    """An agent started without Cowork's skills gets the go's line without them."""
    without = "Start the work item without Cowork's skills."
    with write_transaction(db_uri=store.db_uri) as db:
        db.get(AskRow, ASK).go_start_line_without_plugin = without
    send(process, "SessionStart", source="startup")
    send(process, "UserPromptSubmit", prompt=without, prompt_id="start")
    opener = events_after(db_uri=process.scope.db_uri, after=process.scope.launch_seq)[-1]
    assert (opener.kind, opener.data["opened_by"]) == ("turn.started", "start_line")

#: Plan's first start line on a work item the coordinator prepared. Its notes are an agent's words.
WITH_NOTES = with_coordinator_notes(
    start_line="Plan on work item 3f2a1c (feature). Read it with work_item_get.", notes="Keep the old API.",
    harness="claude_code",
)


@pytest.mark.parametrize(("line", "spans"), [
    ("Plan on work item 3f2a1c (feature). Read it with work_item_get.",
     [{"start": 0, "end": 63, "origin": "start_line"}]),
    ("Plan on work item 3f2a1c (feature). Read it with work_item_get.\nKeep the old API.",
     [{"start": 0, "end": 63, "origin": "start_line"}, {"start": 64, "end": 81, "origin": "typed"}]),
    ("Plan on work item 3f2a1c (feature). Read it with work_item_get.\n  ",
     [{"start": 0, "end": 63, "origin": "start_line"}]),
    (WITH_NOTES, [{"start": 0, "end": len(WITH_NOTES), "origin": "start_line"}]),
])
def test_the_start_lines_note_is_the_persons_typed_text(process, store, line, spans):
    """The sidecar's words take the start line's first line, and a note the person added follows on its own line. The
    coordinator's notes are never the person's."""
    with write_transaction(db_uri=store.db_uri) as db:
        db.get(AskRow, ASK).go_start_line = line
    send(process, "SessionStart", source="startup")
    send(process, "UserPromptSubmit", prompt=line, prompt_id="start")
    opener = events_after(db_uri=process.scope.db_uri, after=process.scope.launch_seq)[-1]
    assert (opener.data["opened_by"], opener.data["spans"]) == ("start_line", spans)


def test_a_later_turn_with_the_start_lines_text_is_the_persons(process):
    """Only the session's first hook turn can be the start line."""
    send(process, "SessionStart", source="startup")
    send(process, "UserPromptSubmit", prompt=START_LINE, prompt_id="start")
    send(process, "Stop", prompt_id="start", last_assistant_message="finished")
    send(process, "UserPromptSubmit", prompt=START_LINE, prompt_id="again")
    opener = events_after(db_uri=process.scope.db_uri, after=process.scope.launch_seq)[-1]
    assert (opener.kind, opener.data["opened_by"], opener.data["spans"]) == ("turn.started", "user", [])


def _quit(capability) -> list[str]:
    record_exit(db_uri=capability.scope.db_uri, session_id=capability.session_id, expected_seq=capability.scope.launch_seq,
                exited=HostedTabExit(quitting=True, pid=42, exit_code=0))
    return [row.kind for row in events_after(db_uri=capability.scope.db_uri, after=capability.scope.launch_seq)
            if row.source == "launcher"]


def test_a_quit_interrupts_a_turn_the_agent_list_opened_after_the_hooks_ended_theirs(process):
    """The agent list opens a turn only while no hook speaks for the writer,
    so its open turn is work the quit interrupts."""
    send(process, "SessionStart", source="startup")
    send(process, "UserPromptSubmit", prompt=START_LINE, prompt_id="start")
    send(process, "Stop", prompt_id="start", last_assistant_message="finished")
    _agent_list_turn(process, turn_index=2)
    assert "interrupted" in _quit(process)


def test_a_quit_after_the_agent_list_ended_the_hooks_turn_interrupts_nothing(process):
    """The list's idle rows ended the turn whose Stop never came, as after an
    Esc, so the writer was idle at the quit."""
    send(process, "SessionStart", source="startup")
    send(process, "UserPromptSubmit", prompt=START_LINE, prompt_id="start")
    _agent_list_turn(process, turn_index=1, kind="turn.ended")
    assert "interrupted" not in _quit(process)


def test_a_quit_while_a_drained_turn_runs_after_a_stop_failure_leaves_the_session_restorable(process):
    """The StopFailure drained the queued prompt, so it is stored historical, and the drained turn runs on."""
    send(process, "SessionStart", source="startup")
    send(process, "UserPromptSubmit", prompt=START_LINE, prompt_id="start")
    send(process, "UserPromptSubmit", prompt="And the lint.", prompt_id="start")
    send(process, "StopFailure", prompt_id="start", error="server_error")
    failed = [row for row in events_after(db_uri=process.scope.db_uri, after=process.scope.launch_seq)
              if row.kind == "failed"]
    assert [row.data.get("historical") for row in failed] == [True]
    assert "interrupted" in _quit(process)
