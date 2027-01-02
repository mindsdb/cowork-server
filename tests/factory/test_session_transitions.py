"""Reduce the same stored event shapes that stream append and upgrade replay read."""

from datetime import UTC, datetime, timedelta
from typing import get_args

import pytest
from pydantic import TypeAdapter

from cowork.factory import contract
from cowork.factory.ask_records import AskKind
from cowork.factory.events import FactoryEvent
from cowork.factory.models import FactoryEventRow
from cowork.factory.session_state import (
    _GROUPS, _LAUNCH_FAILURE_REASONS, SessionProjection, SessionState, reduce_session,
)
from cowork.factory.session_stops import confirmation


START = datetime(2026, 12, 1, tzinfo=UTC)


class Agent:
    def __init__(self, harness="claude_code", mode="own_login"):
        self.harness = harness
        self.seq = 0
        self.row = None
        self.apply("session.launching", "launcher", name="Build", flow_agent="build", mode="manual", launch_mode=mode)

    def apply(self, event_kind, source=None, *, harness_id=None, at=None, **data):
        self.seq += 1
        now = START + timedelta(seconds=self.seq)
        event = FactoryEventRow(
            seq=self.seq, event_id=str(self.seq), at=at or now, received_at=now, schema_version=1,
            user_id="user", project_id="project", session_id="session", work_item_id="work",
            harness=self.harness, harness_session_id=harness_id, kind=event_kind,
            source=source or ("engine" if self.harness == "codex_engine" else "hook"), data=data,
        )
        self.row = reduce_session(self.row, event)
        return self.row

    def working(self, **kwargs):
        return self.apply("session.started", **kwargs)


# The event type and its data both have a kind field.
def ask(agent, ask_kind="permission", source="hook", ask_id="a", **data):
    return agent.apply("ask.opened", source, kind=ask_kind, ask_id=ask_id, **data)


@pytest.mark.parametrize("harness", ["claude_code", "codex_engine", "codex_tab", "anton"])
def test_only_the_launch_source_can_introduce_a_session(harness):
    agent = Agent(harness)
    agent.row = None
    assert agent.apply("session.started") is None
    assert agent.apply("session.launching", "window", name="Build", flow_agent="build", mode="manual") is None
    assert agent.apply("session.launching", "launcher", name="Build", flow_agent="[truncated]", mode="manual") is None
    row = agent.apply("session.launching", "launcher", name="Coordinator", flow_agent="coordinator", mode="manual")
    assert (row.state, row.group, row.line_code) == ("starting", "working", "starting")


@pytest.mark.parametrize(("event", "state", "line"), [
    ({"reason": "stop"}, "idle", "idle"),
    ({"reason": "stop", "background_tasks": {"count": 2}}, "waiting_outside", "background_tasks"),
    ({"reason": "stop", "session_crons": {"count": 1, "recurring": True}}, "waiting_outside", "recurring_crons"),
    ({"reason": "stop", "session_crons": {"count": 1, "recurring": False}}, "idle", "idle"),
    ({"reason": "stop", "background_tasks": {"count": "[truncated]"}, "session_crons": "[truncated]"}, "idle", "idle"),
])
def test_stop_uses_signal_fields_only(event, state, line):
    agent = Agent()
    assert agent.working().state == "working"
    row = agent.apply("turn.ended", turn_index=1, reply="I'm waiting for you. Hit a usage limit!", **event)
    assert (row.state, row.group, row.line_code) == (state, "idle", line)
    if line == "background_tasks":
        assert row.line_args.background_tasks == 2
    if state == "waiting_outside":
        assert agent.apply("turn.ended", turn_index=1, reason="stop").state == state
    assert agent.apply("turn.started", turn_index=2, opened_by="task_notification").state == "working"
    assert agent.apply("session.ended", reason="prompt_input_exit").group == "ended"
    assert agent.apply("turn.started", turn_index=3, opened_by="user").state == "done"
    assert agent.apply("session.launching", "launcher", name="new", mode="manual", flow_agent="build").state == "starting"


BLOCKING_KINDS = {"permission", "question", "plan_review", "sign_off", "skill_stop", "reaches_people", "repository_add"}
NONBLOCKING_KINDS = {
    "next_agent", "rule_proposal", "work_item_change", "memory_change", "session_close",
    "coordinator_replace", "coordinator_restart", "writer_reopen", "kept_ask",
}


def test_every_ask_kind_and_session_state_has_a_classification():
    assert not BLOCKING_KINDS.intersection(NONBLOCKING_KINDS)
    assert BLOCKING_KINDS | NONBLOCKING_KINDS == set(get_args(AskKind))
    assert set(_GROUPS) == set(get_args(SessionState))


@pytest.mark.parametrize("ask_kind", sorted(BLOCKING_KINDS))
def test_blocking_asks_wait_until_answered(ask_kind):
    agent = Agent()
    agent.working()
    if ask_kind == "skill_stop":
        row = ask(agent, ask_kind, "sidecar", skill_step_id="design", answerable_in=["inbox"])
    else:
        row = ask(agent, ask_kind, "mcp")
    assert (row.state, row.group) == ("needs_you", "needs_you")
    assert agent.apply("turn.ended", reason="stop", turn_index=0).state == "needs_you"
    assert agent.apply("turn.started", opened_by="user", turn_index=1).state == "needs_you"
    assert agent.apply("ask.answered", "window", ask_id="a").state == "working"


def test_the_sub_issues_card_leaves_build_working_and_stop_now_ready():
    """Cowork opens the card when the split is approved, before Build calls the tool that waits on it."""
    agent = Agent()
    working = agent.working()
    assert ask(agent, "reaches_people", "sidecar", ask_id="card") is working
    assert ask(agent, ask_id="permission").state == "needs_you"
    assert agent.apply("ask.answered", ask_id="permission", decision="allow_once").state == "working"
    row = agent.apply("stop.requested", "window", attempt_id="one", how="now")
    assert (row.state, row.stop_attempt.phase) == ("working", "ready")
    row = agent.apply("ask.answered", "window", ask_id="card", decision="create_sub_issues")
    assert (row.state, row.stop_attempt.phase) == ("working", "ready")


def test_the_sub_issues_card_holds_build_while_a_part_waits_on_it():
    agent = Agent()
    working = agent.working()
    assert ask(agent, "reaches_people", "sidecar", ask_id="card") is working
    opened = agent.seq
    tool = "mcp__cowork__linear_issue_create"
    assert agent.apply("ask.returned", "sidecar", ask_id="card", opened_seq=opened, tool_name=tool).state == "needs_you"
    # The other part's call waits on the same card, and its one answer lets both go.
    assert agent.apply("ask.returned", "sidecar", ask_id="card", opened_seq=opened, tool_name=tool).state == "needs_you"
    row = agent.apply("ask.answered", "window", ask_id="card", opened_seq=opened, decision="create_sub_issues")
    assert (row.state, row.blocking_asks) == ("working", {})


@pytest.mark.parametrize("source", ["mcp", "hook"])
def test_a_card_for_other_people_that_a_call_or_a_hook_opened_holds_its_agent(source):
    agent = Agent()
    agent.working()
    assert ask(agent, "reaches_people", source).state == "needs_you"
    assert agent.apply("stop.requested", "window", attempt_id="one", how="now").stop_attempt.phase == "pending_ask"


@pytest.mark.parametrize(("ended", "state", "line"), [
    ({}, "idle", "idle"),
    ({"background_tasks": {"count": 2}}, "waiting_outside", "background_tasks"),
])
def test_an_answer_after_the_turn_ended_under_its_ask_leaves_the_agent_between_turns(ended, state, line):
    agent = Agent()
    agent.working()
    ask(agent, "sign_off", "mcp")
    assert agent.apply("turn.ended", reason="stop", turn_index=0, **ended).state == "needs_you"
    row = agent.apply("ask.answered", "window", ask_id="a")
    assert (row.state, row.line_code, row.idle_under_ask) == (state, line, False)


def test_an_answer_to_an_ask_opened_between_turns_leaves_the_agent_idle():
    agent = Agent()
    agent.working()
    assert agent.apply("turn.ended", reason="stop", turn_index=0).state == "idle"
    assert ask(agent, "question", "mcp").state == "needs_you"
    assert agent.apply("ask.answered", "window", ask_id="a").state == "idle"


@pytest.mark.parametrize(("ask_kind", "extra"), [
    *((kind, {}) for kind in sorted(NONBLOCKING_KINDS)),
    ("question", {"page_id": "page", "item_key": "item"}), ("plan_review", {"proposal": {"flow_agent": "build"}}),
])
def test_asks_the_agent_does_not_wait_for_leave_state_and_timestamp_unchanged(ask_kind, extra):
    agent = Agent()
    row = agent.working()
    assert ask(agent, ask_kind, **extra) is row
    assert agent.apply("ask.withdrawn", "sidecar", ask_id="a") is row
    assert ask(agent, "question", "sidecar") is row  # Library question with its page fields outside preview.
    assert ask(agent, "question", "sidecar", page_id=None).state == "needs_you"


@pytest.mark.parametrize("close", ["ask.answered", "ask.withdrawn", "ask.expired"])
def test_opening_sequence_keeps_distinct_waits_even_if_stored_ids_collide(close):
    agent = Agent()
    agent.working()
    ask(agent, ask_id="same-preview")
    a = agent.seq
    ask(agent, ask_id="same-preview")
    b = agent.seq
    assert agent.apply(close, "sidecar", ask_id="same-preview").state == "needs_you"
    assert agent.apply(close, "sidecar", ask_id="other", opened_seq=a).state == "needs_you"
    assert agent.apply(close, "sidecar", ask_id="same-preview", opened_seq=b).state == "needs_you"
    assert agent.apply(close, "sidecar", ask_id="same-preview", opened_seq=a).state == "working"


@pytest.mark.parametrize(("prompt", "mode", "state"), [
    ("workspace_trust", "own_login", "waiting_on_trust"),
    ("server_managed_settings", "own_login", "waiting_on_approval"),
    ("server_managed_settings", "mindshub", "waiting_on_trust"),
    # Claude Code's first-run setup shows on either sign-in, since it belongs to the config folder.
    ("first_run_setup", "mindshub", "waiting_on_setup"),
    ("first_run_setup", "own_login", "waiting_on_setup"),
])
def test_only_the_documented_prompt_sets_its_wait_after_the_adapter_timer(prompt, mode, state):
    agent = Agent(mode=mode)
    # A quiet start alone can sit for any time: the agent-list observer owns the timer.
    for _ in range(9):
        assert agent.apply("waiting.user", "sidecar").state == "starting"
    row = agent.apply("session.trust_pending", "agent_view", prompt=prompt)
    assert row.state_since == START + timedelta(seconds=11)
    assert (row.state, row.group, row.line_code, row.action_code, row.watch_level) == (
        state, "needs_you", state, "open_terminal", "agent_list",
    )
    assert agent.working().state == "working"
    assert agent.apply("session.trust_pending", "agent_view").state == "working"


@pytest.mark.parametrize(("prompt", "line"), [
    ("workspace_trust", "trust_not_accepted"), ("server_managed_settings", "managed_settings_rejected"),
    # The first-run setup ends in the folder-trust prompt, so an exit there reads as that prompt's.
    ("first_run_setup", "trust_not_accepted"),
])
def test_rejecting_a_prompt_has_a_typed_failure_and_exit_code(prompt, line):
    agent = Agent()
    agent.apply("session.trust_pending", "agent_view", prompt=prompt)
    row = agent.apply("failed", "launcher", reason="exit", exit_code=1)
    assert (row.state, row.group, row.line_code, row.action_code, row.line_args.exit_code) == (
        "failed", "stopped", line, "open_terminal", 1,
    )


def test_agent_list_backstop_follows_busy_waiting_idle_until_a_hook_recovers():
    agent = Agent()
    agent.working()
    assert agent.row.watch_level == "full"
    row = agent.apply("adapter.degraded", "sidecar", reason="sidecar_restarted")
    assert (row.watch_level, row.watch_codes) == ("agent_list", ["asks_in_terminal", "chat_unavailable"])
    assert ask(agent, source="agent_view").state == "needs_you"
    assert agent.apply("turn.started", "agent_view", opened_by="user", turn_index=1).state == "working"
    assert agent.apply("turn.ended", "agent_view", reason="unknown", turn_index=1).state == "idle"
    row = agent.apply("tool.used", tool_name="read", success=True)
    assert (row.state, row.watch_level, row.watch_codes) == ("working", "full", [])
    assert agent.apply("turn.started", "agent_view", opened_by="user", turn_index=2) is row
    assert agent.apply("turn.ended", "agent_view", reason="unknown", turn_index=2).state == "idle"


@pytest.mark.parametrize("trust_prompt", [False, True])
def test_a_listed_process_with_no_hook_is_past_its_start_prompts(trust_prompt):
    agent = Agent()
    if trust_prompt:
        assert agent.apply("session.trust_pending", "agent_view").state == "waiting_on_trust"
    row = agent.apply("adapter.degraded", "agent_view", reason="no_hooks", watch_level="agent_list")
    assert (row.state, row.line_code, row.action_code, row.watch_level, row.watch_cause) == (
        "idle", "idle", None, "agent_list", "no_hooks",
    )
    assert row.watch_codes == ["asks_in_terminal", "chat_unavailable"]
    assert agent.apply("turn.started", "agent_view", opened_by="user", turn_index=1).state == "working"
    # A later report of the same degradation leaves a working row as it is.
    assert agent.apply("adapter.degraded", "agent_view", reason="no_hooks", watch_level="agent_list").state == "working"


def test_no_hooks_without_a_watch_level_reads_as_the_agent_list_and_replaces_the_restart_cause():
    agent = Agent()
    agent.working()
    row = agent.apply("adapter.degraded", "sidecar", reason="sidecar_restarted")
    assert (row.watch_level, row.watch_cause) == ("agent_list", "sidecar_restarted")
    row = agent.apply("adapter.degraded", "agent_view", reason="no_hooks")
    assert (row.state, row.watch_level, row.watch_cause) == ("working", "agent_list", "no_hooks")


@pytest.mark.parametrize(("reason", "level"), [
    ("no_hooks", "agent_list"), ("all_hooks_off", "agent_list"), ("agent_view_disabled", "none"),
])
def test_a_restart_keeps_the_cause_a_row_already_reads_less_than_every_hook_for(reason, level):
    """Only a row that read every hook takes the restart as its cause: the
    restart ends no earlier cause, such as hooks that never reach the sidecar."""
    agent = Agent()
    agent.working()
    agent.apply("adapter.degraded", "agent_view", reason=reason)
    row = agent.apply("adapter.degraded", "sidecar", reason="sidecar_restarted")
    assert (row.state, row.watch_level, row.watch_cause) == ("working", level, reason)


def test_busy_only_releases_the_agent_lists_own_wait():
    agent = Agent()
    agent.working()
    ask(agent, source="mcp", ask_id="real")
    agent.apply("adapter.degraded", "sidecar", reason="sidecar_restarted")
    ask(agent, source="agent_view", ask_id="observed")
    row = agent.apply("turn.started", "agent_view", opened_by="user", turn_index=1)
    assert row.state == "needs_you"
    assert [wait.ask_id for wait in row.blocking_asks.values()] == ["real"]
    assert agent.apply("ask.withdrawn", "sidecar", ask_id="real").state == "working"


@pytest.mark.parametrize("signal", ["ask.answered", "ask.withdrawn"])
def test_first_hook_recovers_watch_even_if_the_agent_list_already_observed_the_answer(signal):
    agent = Agent()
    agent.working()
    agent.apply("adapter.degraded", "sidecar", reason="sidecar_restarted")
    ask(agent, source="agent_view")
    opened = agent.seq
    prior = agent.apply("turn.started", "agent_view", opened_by="user", turn_index=1)
    assert (prior.state, prior.watch_level, prior.blocking_asks) == ("working", "agent_list", {})

    row = agent.apply(signal, "hook", ask_id="a", opened_seq=opened)
    assert (row.state, row.watch_level, row.watch_cause) == ("working", "full", None)
    assert row.last_signal_at > prior.last_signal_at


def test_degradation_without_observation_preserves_state_and_context():
    agent = Agent()
    row = agent.working()
    assert agent.apply("adapter.degraded", "sidecar", reason="unrelated") is row
    row = agent.apply("adapter.degraded", "sidecar", reason="agent_view_disabled")
    assert (row.state, row.watch_level, row.watch_codes[-1]) == ("working", "none", "cost_unavailable")
    row = agent.apply("adapter.degraded", "agent_view", reason="from_producer", watch_level="agent_list")
    assert row.watch_level == "agent_list"
    assert agent.apply("compacted").watch_level == "full"


@pytest.mark.parametrize("state", ["working", "idle"])
def test_closing_the_view_and_describing_a_wait_do_not_change_the_agent(state):
    agent = Agent()
    agent.working()
    if state == "idle":
        agent.apply("turn.ended", reason="stop", turn_index=0)
    row = agent.row
    assert agent.apply("tab.closed", "window") is row
    assert agent.apply("terminal.text", "window", text="Permission required. I'm waiting on you.") is row
    assert agent.apply("security.denied", "sidecar", reason="waiting for approval") is row


@pytest.mark.parametrize("trigger", ["limit.reached", "failed"])
def test_own_login_and_mindshub_rate_limits_have_distinct_states(trigger):
    agent = Agent()
    agent.working()
    assert agent.apply(trigger, reason="rate_limit").state == "limit_reached"
    assert agent.apply("turn.started", opened_by="task_notification", turn_index=0).state == "limit_reached"
    assert agent.apply("limit.resumed").state == "working"
    agent.apply(trigger, reason="rate_limit")
    assert agent.apply("turn.started", opened_by="user", turn_index=1).state == "working"
    paid = Agent(mode="mindshub")
    paid.working()
    assert paid.apply(trigger, reason="rate_limit").state == "failed"


RESET = datetime(2026, 12, 1, 15, tzinfo=UTC)


def codex_tab_agent():
    agent = Agent("codex_tab", mode=None)
    agent.working()
    return agent


def test_codex_working_launch_accepts_the_first_id_once_and_never_downgrades_hooks_to_telemetry():
    agent = Agent("codex_tab", mode=None)
    waiting = agent.apply("session.trust_pending", "sidecar")
    assert (waiting.state, waiting.group, waiting.action_code) == ("waiting_on_trust", "needs_you", "open_terminal")
    telemetry = agent.apply("session.started", "otel", harness_id="thread")
    assert (telemetry.state, telemetry.watch_level, telemetry.watch_cause) == ("working", "telemetry", "no_hooks")
    assert telemetry.watch_codes == ["asks_in_terminal", "chat_unavailable", "cost_unavailable"]
    assert telemetry.watch_action_code == "open_terminal"
    watched = agent.working(harness_id="thread")
    assert (watched.watch_level, watched.watch_codes, watched.harness_session_id, watched.conversation_count) == (
        "full", [], "thread", 1,
    )
    assert agent.apply("session.started", "otel", harness_id="thread") is watched
    assert agent.apply("session.started", "otel", harness_id="other") is watched
    next_conversation = agent.apply("conversation.started", harness_id="second", opened_by="startup")
    assert (next_conversation.harness_session_id, next_conversation.conversation_count) == ("second", 2)


def test_setup_stays_at_the_trust_prompt_until_start_again():
    agent = Agent("codex_tab", mode=None)
    agent.apply("session.launching", "launcher", name="Build", flow_agent="build", mode="manual", trust_step=True)
    pending = agent.apply("session.trust_pending", "sidecar")
    assert pending.watch_level == "none" and "cost_unavailable" in pending.watch_codes
    assert agent.apply("session.started", "otel", harness_id="setup") is pending
    assert agent.working(harness_id="setup") is pending
    assert agent.apply("session.ended", "launcher", reason="process_exit").state == "stopped"
    agent.apply("session.launching", "launcher", name="Build", flow_agent="build", mode="manual", relaunch="start_again")
    first = agent.working(harness_id="working")
    assert (first.state, first.conversation_count, first.harness_session_id) == ("working", 1, "working")


@pytest.mark.parametrize(("kind", "fields", "state"), [
    ("model_request.observed", {"phase": "completed"}, "working"),
    ("tool.used", {}, "working"),
    ("turn.started", {"turn_index": 2, "opened_by": "user"}, "working"),
    ("turn.ended", {"turn_index": 1, "reason": "stop"}, "idle"),
    ("turn.ended", {"turn_index": 1, "reason": "interrupt"}, "idle"),
])
def test_codex_retry_notice_lasts_until_the_next_observed_result_or_turn(kind, fields, state):
    agent = codex_tab_agent()
    agent.apply("turn.started", turn_index=1, opened_by="user")
    row = agent.apply("model_request.observed", phase="failed", harness_id="thread")
    assert (row.state, row.line_code) == ("working", "model_request_failed")
    row = agent.apply("model_request.observed", phase="started", harness_id="thread", at=START + timedelta(hours=1))
    assert row.line_code == "model_request_failed"
    row = agent.apply("model_request.observed", phase="completed", harness_id="thread", thread_id="child")
    assert row.line_code == "model_request_failed"
    row = agent.apply(kind, **fields)
    assert (row.state, row.line_code) == (state, state)


#: A Codex conversation's own thread, and a subagent's thread inside it.
THREAD, CHILD = "thread", "child"


def codex_turn():
    """A Codex tab with hooks, inside its first turn on ``THREAD``."""
    agent = Agent("codex_tab", mode=None)
    agent.working(harness_id=THREAD)
    agent.apply("turn.started", harness_id=THREAD, turn_index=1, opened_by="user")
    return agent


@pytest.mark.parametrize(("kind", "fields"), [
    ("model_request.observed", {"phase": "failed", "kind": "sampling", "thread_id": CHILD}),
    ("model_request.observed", {"phase": "started", "kind": "sampling", "thread_id": THREAD}),
    ("model_request.observed", {"phase": "completed", "kind": "sampling", "thread_id": THREAD}),
    ("tool.requested", {"tool_name": "request_user_input", "tool_use_id": "call"}),
    ("compacted", {"trigger": "auto"}),
    ("subagent.started", {"agent_id": CHILD}),
])
def test_codex_retry_notice_needs_a_failed_request_on_the_conversations_own_thread(kind, fields):
    """Only a failed request of the conversation's own thread says Codex may retry. A subagent's failure, a
    request that starts or completes, a question the agent asks, a compaction, and a subagent's start leave the
    Working row's line as it was."""
    agent = codex_turn()
    row = agent.apply(kind, harness_id=THREAD, **fields)
    assert (row.state, row.line_code) == ("working", "working")
    row = agent.apply("model_request.observed", harness_id=THREAD, phase="failed", kind="sampling", thread_id=THREAD)
    assert (row.state, row.line_code) == ("working", "model_request_failed")


@pytest.mark.parametrize(("kind", "fields"), [
    ("model_request.observed", {"phase": "failed", "kind": "sampling", "thread_id": THREAD}),
    ("model_request.observed", {"phase": "completed", "kind": "sampling", "thread_id": CHILD}),
    ("tool.requested", {"tool_name": "request_user_input", "tool_use_id": "call"}),
    ("compacted", {"trigger": "auto"}),
    ("subagent.started", {"agent_id": CHILD}),
])
def test_codex_retry_notice_stays_through_what_shows_no_result(kind, fields):
    """Another failure, a subagent's completed request, a question the agent asks, a compaction, and a subagent's
    start show no result of the failed request, so the notice stays (a completed request, PostToolUse, Stop or
    prompt clears it, as ``test_codex_retry_notice_lasts_until_the_next_observed_result_or_turn`` checks)."""
    agent = codex_turn()
    agent.apply("model_request.observed", harness_id=THREAD, phase="failed", kind="sampling", thread_id=THREAD)
    row = agent.apply(kind, harness_id=THREAD, **fields)
    assert (row.state, row.line_code) == ("working", "model_request_failed")


@pytest.mark.parametrize(("fields", "state", "line"), [
    ({"phase": "started", "kind": "sampling", "thread_id": THREAD}, "working", "working"),
    ({"phase": "failed", "kind": "sampling", "thread_id": THREAD}, "working", "model_request_failed"),
    ({"phase": "started", "kind": "foreground_compaction", "thread_id": THREAD}, "idle", "idle"),
    ({"phase": "completed", "kind": "foreground_compaction", "thread_id": THREAD}, "idle", "idle"),
    ({"phase": "failed", "kind": "foreground_compaction", "thread_id": THREAD}, "idle", "idle"),
    ({"phase": "started", "kind": "sampling", "thread_id": CHILD}, "idle", "idle"),
])
def test_only_a_sampling_request_on_the_conversations_thread_wakes_an_idle_codex_tab(fields, state, line):
    """Codex sends no Stop after a request outside a turn, so only a sampling request of the conversation's own
    thread, which a turn makes, moves an Idle row to Working."""
    agent = codex_turn()
    idle = agent.apply("turn.ended", harness_id=THREAD, turn_index=1, reason="stop")
    row = agent.apply("model_request.observed", harness_id=THREAD, **fields)
    assert (row.state, row.line_code) == (state, line)
    if state == "idle":
        assert row.state_since == idle.state_since


def test_a_compact_in_an_idle_codex_tab_leaves_it_idle():
    """The events Codex 0.173.0's hooks for a ``/compact`` after a finished turn map to, in the order it sent
    them (ENG-4503's a06 and a07 recordings): PreCompact, a foreground compaction request on the conversation's
    own thread, and nothing more until SessionEnd. No Stop follows, so the row stays Idle throughout."""
    agent = codex_turn()
    for fields in ({"phase": "started"}, {"phase": "completed"}):
        agent.apply("model_request.observed", harness_id=THREAD, kind="sampling", thread_id=THREAD, **fields)
    idle = agent.apply("turn.ended", harness_id=THREAD, turn_index=1, reason="stop")
    assert idle.state == "idle"
    for kind, fields in [
        ("compacted", {"trigger": "manual"}),
        ("model_request.observed", {"phase": "started", "kind": "foreground_compaction", "thread_id": THREAD}),
        ("model_request.observed", {"phase": "completed", "kind": "foreground_compaction", "thread_id": THREAD}),
    ]:
        row = agent.apply(kind, harness_id=THREAD, **fields)
        assert (row.state, row.line_code, row.state_since, row.conversation_count) == ("idle", "idle", idle.state_since, 1)


def plan_question(agent, ask_id="question"):
    """Store what a Codex tab's PreToolUse on ``request_user_input``, a Plan mode question, stores: the call, then
    its card, which only the tab answers and which names no conversation. Return the card's opening seq."""
    agent.apply("tool.requested", harness_id=THREAD, tool_name="request_user_input", tool_use_id="call")
    ask(agent, "question", ask_id=ask_id, summary="request_user_input", tool_name="request_user_input",
        tool_use_id="call", answerable_in=["tab"])
    return agent.seq


def test_a_codex_tabs_plan_question_needs_the_user_until_its_post_tool_use_answers_it():
    """The recorded Plan session's order (``codex_0_173_plan_and_tools``): the question's PreToolUse, the
    PostModelRequest of the request that asked it, then its PostToolUse, whose close follows the call's tool.used."""
    agent = codex_turn()
    opened = plan_question(agent)
    assert (agent.row.state, agent.row.group, agent.row.line_code) == ("needs_you", "needs_you", "needs_you")
    row = agent.apply("model_request.observed", harness_id=THREAD, phase="completed", kind="sampling", thread_id=THREAD)
    assert row.state == "needs_you"
    row = agent.apply("tool.used", harness_id=THREAD, tool_name="request_user_input", tool_use_id="call")
    assert row.state == "needs_you"
    row = agent.apply("ask.answered", ask_id="question", opened_seq=opened, answered_in="tab", answer_chars=17)
    assert (row.state, row.line_code) == ("working", "working")
    assert agent.apply("turn.ended", harness_id=THREAD, turn_index=1, reason="stop").state == "idle"


@pytest.mark.parametrize("ask_kind", ["question", "permission"])
def test_an_esc_at_a_codex_tabs_card_leaves_the_tab_idle_once_the_card_closes(ask_kind):
    """An Esc at a Plan question or at Codex's own permission prompt sends Interrupt. The adapter writes its
    turn.ended before the close, so the row waits on the card until the close and is then Idle."""
    agent = codex_turn()
    if ask_kind == "question":
        opened = plan_question(agent, ask_id="card")
    else:
        ask(agent, "permission", ask_id="card", answerable_in=["tab"])
        opened = agent.seq
    row = agent.apply("turn.ended", harness_id=THREAD, turn_index=1, reason="interrupt")
    assert (row.state, row.idle_under_ask) == ("needs_you", True)
    row = agent.apply("ask.answered", ask_id="card", opened_seq=opened, answered_in="tab")
    assert (row.state, row.line_code, row.idle_under_ask) == ("idle", "idle", False)


def relaunched_codex_tab(relaunch):
    """A Codex tab whose finished turn left it Idle on ``THREAD``, relaunched: a restore after Cowork quit runs
    ``codex resume <id>``, and Start again starts Codex with the go's start line."""
    agent = codex_turn()
    agent.apply("turn.ended", harness_id=THREAD, turn_index=1, reason="stop")
    row = agent.apply("session.launching", "launcher", name="Build", flow_agent="build", mode="manual", relaunch=relaunch)
    assert (row.state, row.watch_level, row.awaiting_relaunch_start) == ("starting", "none", relaunch != "start_again")
    return agent


@pytest.mark.parametrize(("relaunch", "state", "watch"), [
    # Must hold: the resumed conversation's telemetry start says the tab sits at its prompt.
    ("restore", "idle", ("none", None)),
    # Must stay free: a fresh start's telemetry with no hook still directs the user to trust the hooks.
    ("start_again", "working", ("telemetry", "no_hooks")),
])
def test_a_restored_codex_tab_reads_idle_at_its_telemetry_start_with_no_hooks_direction(relaunch, state, watch):
    """The D6 live checks q3-b and q3-c (Codex 0.173.0): ``codex resume <id>`` sends ``codex.conversation_starts``
    about 1.4 seconds after it starts, and runs no hook, SessionStart included, until the user's first prompt.
    Desktop main resumes only while Codex trusts Cowork's hooks, so the restored row takes the conversation and
    reads Idle with no ``no_hooks`` cause, and the first hook, the SessionStart at that prompt, moves it to
    ``full``."""
    agent = relaunched_codex_tab(relaunch)
    row = agent.apply("session.started", "otel", harness_id=THREAD)
    assert (row.state, (row.watch_level, row.watch_cause), row.harness_session_id, row.conversation_count) == (
        state, watch, THREAD, 1,
    )
    hooked = agent.working(harness_id=THREAD)
    assert (hooked.state, hooked.watch_level, hooked.watch_cause, hooked.conversation_count) == (state, "full", None, 1)


@pytest.mark.parametrize("open_at_quit", ["turn", "question"])
def test_a_restored_codex_tab_whose_quit_cut_its_step_reads_idle_and_its_idle_screen_takes_a_send(open_at_quit):
    """``codex resume`` sends only its telemetry start before the user's first prompt, so that start brings a cut
    step back Idle with Continue offered, as a Claude Code SessionStart does. The tab's idle screen then answers
    the send, and the user's own turn ends the offer."""
    from cowork.factory.tray import writer_answer

    agent = codex_turn()
    if open_at_quit == "question":
        assert plan_question(agent, ask_id="card") and agent.row.state == "needs_you"
    assert agent.apply("interrupted", "launcher", harness_id=THREAD).state == "interrupted"
    relaunch = agent.apply("session.launching", "launcher", name="Build", flow_agent="build", mode="manual",
                           relaunch="restore")
    assert (relaunch.state, relaunch.interrupted_step_at is not None) == ("starting", True)
    row = agent.apply("session.started", "otel", harness_id=THREAD)
    assert (row.state, row.line_code, row.action_code, row.blocking_asks, row.awaits_continue) == (
        "idle", "interrupted_step", "resume", {}, True,
    )
    assert writer_answer(projection=row, terminal_running=True, screen="idle", now=datetime.now(UTC)) == "idle"
    row = agent.apply("turn.started", harness_id=THREAD, turn_index=2, opened_by="user")
    assert (row.state, row.interrupted_step_at, row.awaits_continue) == ("working", None, False)


def test_a_compact_before_a_restored_codex_tabs_first_prompt_opens_no_work():
    """A restored tab reads Starting until its first hook, and a ``/compact`` typed there before any prompt sends
    PreCompact and its compaction requests on the conversation's own thread, and no Stop after them, as the a06
    and a07 recordings show after a turn. None of them opens work; the turn's first sampling request does."""
    agent = relaunched_codex_tab("restore")
    for kind, fields in [
        ("compacted", {"trigger": "manual"}),
        ("model_request.observed", {"phase": "started", "kind": "foreground_compaction", "thread_id": THREAD}),
        ("model_request.observed", {"phase": "completed", "kind": "foreground_compaction", "thread_id": THREAD}),
    ]:
        row = agent.apply(kind, harness_id=THREAD, **fields)
        assert (row.state, row.watch_level) == ("starting", "full")
    row = agent.apply("model_request.observed", harness_id=THREAD, phase="started", kind="sampling", thread_id=THREAD)
    assert row.state == "working"


#: The launcher's ``adapter.degraded`` that the spawn of a trust step in place of a resume stores.
TRUST_STEP_IN_PLACE = {"reason": "trust_step"}


@pytest.mark.parametrize("waited", [False, True])
def test_a_trust_step_in_place_of_a_restores_resume_ignores_hooks_and_its_exit_leaves_the_agent_stopped(waited):
    """Desktop main runs Codex's trust step in place of a restore's ``codex resume`` while Codex doesn't trust
    Cowork's hooks, and only its spawn says so. The row takes ``trust_step`` from the launcher's event, so a hook or
    telemetry changes nothing, its exit leaves the agent Stopped with Resume, and the Start again that resumes it
    reads Idle at the conversation's telemetry start, as a restore does."""
    agent = relaunched_codex_tab("restore")
    row = agent.apply("adapter.degraded", "launcher", **TRUST_STEP_IN_PLACE)
    assert (row.state, row.trust_step, row.watch_level) == ("starting", True, "none")
    if waited:
        row = agent.apply("session.trust_pending", "sidecar")
        assert (row.state, row.action_code) == ("waiting_on_trust", "open_terminal")
    for kind, source, fields in [
        ("session.started", "otel", {}), ("session.started", "hook", {"cwd": "/work"}),
        ("model_request.observed", "hook", {"phase": "started", "kind": "sampling", "thread_id": THREAD}),
        ("turn.started", "hook", {"turn_index": 2, "opened_by": "user"}),
    ]:
        assert agent.apply(kind, source, harness_id=THREAD, **fields) is row
    stopped = agent.apply("session.ended", "launcher", reason="process_exit")
    assert (stopped.state, stopped.group, stopped.line_code, stopped.action_code) == (
        "stopped", "stopped", "stopped", "resume",
    )
    start = agent.apply("session.launching", "launcher", name="Build", flow_agent="build", mode="manual",
                        relaunch="resume")
    assert (start.state, start.trust_step, start.restoring, start.awaiting_relaunch_start) == (
        "starting", False, True, True,
    )
    row = agent.apply("session.started", "otel", harness_id=THREAD)
    assert (row.state, row.watch_level, row.harness_session_id, row.conversation_count) == ("idle", "none", THREAD, 1)


@pytest.mark.parametrize(("degraded", "state"), [
    # Must stay free: a restore with no trust step, and the launcher's other reason, still end Done.
    (None, "done"),
    ({"reason": "sideload_flags"}, "done"),
    # Must hold.
    (TRUST_STEP_IN_PLACE, "stopped"),
])
def test_only_the_launchers_trust_step_event_makes_a_restores_exit_a_stop(degraded, state):
    agent = relaunched_codex_tab("restore")
    if degraded is not None:
        agent.apply("adapter.degraded", "launcher", **degraded)
    assert agent.apply("session.ended", "launcher", reason="process_exit").state == state


def test_a_trust_step_in_place_of_a_stopped_agents_resume_waits_on_trust():
    """A Resume of a Stopped agent is the user's go, so the row leaves Stopped. When desktop main runs the trust
    step in its place, the row waits on trust, as any trust step does. The Start again after it brings the agent
    back as a restore does, since no agent ran in the trust step."""
    agent = codex_turn()
    assert agent.apply("turn.ended", harness_id=THREAD, turn_index=1, reason="stop").state == "idle"
    agent.apply("stop.requested", "window", attempt_id="one", how="now")
    assert agent.apply("stopped", "window", attempt_id="one", how="now").state == "stopped"
    resumed = agent.apply("session.launching", "launcher", name="Build", flow_agent="build", mode="manual",
                          relaunch="resume")
    assert (resumed.state, resumed.action_code) == ("starting", None)
    row = agent.apply("adapter.degraded", "launcher", **TRUST_STEP_IN_PLACE)
    assert (row.state, row.trust_step) == ("starting", True)
    assert agent.apply("session.trust_pending", "sidecar").state == "waiting_on_trust"
    start = agent.apply("session.launching", "launcher", name="Build", flow_agent="build", mode="manual",
                        relaunch="resume")
    assert (start.state, start.restoring) == ("starting", True)
    assert agent.apply("session.started", "otel", harness_id=THREAD).state == "idle"


@pytest.mark.parametrize(("fields", "state"), [
    ({"phase": "completed", "kind": "sampling", "thread_id": THREAD}, "working"),
    ({"phase": "failed", "kind": "sampling", "thread_id": THREAD}, "limit_reached"),
    ({"phase": "started", "kind": "sampling", "thread_id": THREAD}, "limit_reached"),
    ({"phase": "completed", "kind": "foreground_compaction", "thread_id": THREAD}, "limit_reached"),
    ({"phase": "completed", "kind": "sampling", "thread_id": CHILD}, "limit_reached"),
])
def test_a_completed_sampling_request_ends_a_codex_tabs_usage_limit(fields, state):
    """A completed sampling request of the conversation's own thread shows the limit has passed, as
    ``limit.resumed`` does. A failed or started request, a compaction, and a subagent's completed request show no
    such thing."""
    agent = codex_turn()
    agent.apply("limit.reached", harness_id=THREAD, resets_at=RESET.isoformat())
    row = agent.apply("model_request.observed", harness_id=THREAD, **fields)
    if state == "working":
        assert (row.state, row.line_code, row.line_args.until) == ("working", "working", None)
    else:
        assert (row.state, row.line_code, row.line_args.until) == ("limit_reached", "limit_reached", RESET)


def test_codex_limit_can_gain_its_reset_and_an_out_of_credit_failure_stays_failed():
    agent = codex_tab_agent()
    assert agent.apply("limit.reached").line_args.until is None
    assert agent.apply("limit.reached", resets_at=RESET.isoformat()).line_args.until == RESET
    assert agent.apply("failed", reason="spend_cap").state == "failed"
    assert agent.apply("model_request.observed", phase="completed", kind="sampling").state == "failed"


@pytest.mark.parametrize(("start", "state", "watch"), [
    ("telemetry", "working", ("telemetry", "no_hooks")),
    ("hooks", "working", ("none", "sidecar_restarted")),
    ("trust_pending", "waiting_on_trust", ("none", "sidecar_restarted")),
    ("launch", "starting", ("none", "sidecar_restarted")),
])
def test_a_sidecar_restart_keeps_a_codex_tabs_state_and_only_a_telemetry_tab_its_watch(start, state, watch):
    """A telemetry-level tab keeps its level, its cause and its /hooks direction, since Codex sends a
    conversation's telemetry start only once and its hooks still don't reach Cowork. A tab with hooks reads
    ``none`` until its next hook, and a tab that reaches ``none`` before its first event stays where it was."""
    agent = Agent("codex_tab", mode=None)
    if start == "telemetry":
        agent.apply("session.started", "otel", harness_id=THREAD)
    elif start == "hooks":
        agent.working(harness_id=THREAD)
    elif start == "trust_pending":
        agent.apply("session.trust_pending", "sidecar")
    row = agent.apply("adapter.degraded", "sidecar", reason="sidecar_restarted", watch_level="none",
                      gap=[START.isoformat(), (START + timedelta(minutes=1)).isoformat()])
    assert (row.state, (row.watch_level, row.watch_cause)) == (state, watch)
    if start == "telemetry":
        assert (row.watch_action_code, row.watch_codes) == (
            "open_terminal", ["asks_in_terminal", "chat_unavailable", "cost_unavailable"],
        )
    if start == "trust_pending":
        assert (row.group, row.line_code, row.action_code) == ("needs_you", "waiting_on_trust", "open_terminal")
    row = agent.working(harness_id=THREAD)
    assert (row.state, row.watch_level, row.watch_cause) == ("working", "full", None)


@pytest.mark.parametrize("watch", ["none", "telemetry", "full"])
def test_codex_explicit_end_owns_the_line_through_hook_and_process_exit(watch):
    agent = Agent("codex_tab", mode=None)
    if watch == "none":
        agent.apply("session.trust_pending", "sidecar")
    else:
        agent.apply("session.started", "otel" if watch == "telemetry" else "hook", harness_id="thread")
    assert agent.row.watch_level == watch
    row = agent.apply("session.ended", "launcher", reason="end_agent")
    assert (row.state, row.group, row.line_code) == ("done", "ended", "ended_by_user")
    assert agent.apply("session.ended", reason="exit") is row
    assert agent.apply("failed", "launcher", reason="process_exit", exit_code=1) is row


def test_codex_error_exit_after_an_early_hook_end_or_before_the_first_event():
    agent = Agent("codex_tab", mode=None)
    agent.apply("session.trust_pending", "sidecar")
    row = agent.apply("failed", "launcher", reason="process_exit", exit_code=1)
    assert (row.line_code, row.line_args.exit_code, row.action_code) == ("failed_exit", 1, "open_terminal")
    agent = codex_tab_agent()
    assert agent.apply("session.ended", reason="exit").state == "done"
    row = agent.apply("failed", "launcher", reason="process_exit", exit_code=2)
    assert (row.state, row.line_code, row.line_args.exit_code) == ("failed", "failed_exit", 2)


@pytest.mark.parametrize("resets_at", [RESET, None])
def test_a_codex_tab_usage_limit_waits_until_the_reset_it_reports(resets_at):
    agent = codex_tab_agent()
    reported = {"resets_at": resets_at.isoformat()} if resets_at else {}
    row = agent.apply("limit.reached", "hook", **reported)
    assert (row.state, row.line_code, row.line_args.until, row.action_code) == ("limit_reached", "limit_reached", resets_at, None)
    assert agent.apply("turn.ended", turn_index=0, reason="stop").line_args.until == resets_at
    row = agent.apply("limit.resumed", "hook")
    assert (row.state, row.line_code, row.line_args.until) == ("working", "working", None)


def test_a_codex_tab_limit_holds_a_stop_until_it_resumes():
    agent = codex_tab_agent()
    agent.apply("limit.reached", "hook", resets_at=RESET.isoformat())
    row = agent.apply("stop.requested", "window", attempt_id="one", how="now")
    assert (row.state, row.line_code, row.stop_attempt.phase) == ("limit_reached", "stop_pending_limit", "pending_limit")
    row = agent.apply("limit.resumed", "hook")
    assert (row.state, row.stop_attempt.phase, row.line_args.until) == ("working", "ready", None)


@pytest.mark.parametrize(("fields", "phase"), [
    ({"phase": "completed", "kind": "sampling", "thread_id": "thread"}, "ready"),
    # Must stay free: none of these shows the limit has passed, so the key stays held.
    ({"phase": "failed", "kind": "sampling", "thread_id": "thread"}, "pending_limit"),
    ({"phase": "started", "kind": "sampling", "thread_id": "thread"}, "pending_limit"),
    ({"phase": "completed", "kind": "foreground_compaction", "thread_id": "thread"}, "pending_limit"),
    ({"phase": "completed", "kind": "sampling", "thread_id": "child"}, "pending_limit"),
])
def test_a_completed_sampling_request_releases_the_stop_a_codex_tabs_limit_held(fields, phase):
    """The request that ends the limit (``session_state._codex_model_request``) releases the stop key the limit
    held, as ``limit.resumed`` does."""
    agent = Agent("codex_tab", mode=None)
    agent.working(harness_id="thread")
    agent.apply("turn.started", harness_id="thread", turn_index=1, opened_by="user")
    agent.apply("limit.reached", harness_id="thread", resets_at=RESET.isoformat())
    row = agent.apply("stop.requested", "window", attempt_id="one", how="now")
    assert (row.line_code, row.stop_attempt.phase) == ("stop_pending_limit", "pending_limit")
    row = agent.apply("model_request.observed", harness_id="thread", **fields)
    assert (row.state, row.stop_attempt.phase) == ("working" if phase == "ready" else "limit_reached", phase)


@pytest.mark.parametrize("resets_at", [RESET, None])
def test_a_claude_own_login_limit_carries_its_reset_and_a_mindshub_one_still_fails(resets_at):
    reported = {"resets_at": resets_at.isoformat()} if resets_at else {}
    agent = Agent()
    agent.working()
    row = agent.apply("limit.reached", **reported)
    assert (row.state, row.line_code, row.line_args.until) == ("limit_reached", "limit_reached", resets_at)
    row = agent.apply("turn.started", turn_index=1, opened_by="user")
    assert (row.state, row.line_args.until) == ("working", None)
    paid = Agent(mode="mindshub")
    paid.working()
    row = paid.apply("limit.reached", **reported)
    assert (row.state, row.line_code, row.line_args.until) == ("failed", "failed", None)


def test_ordinary_failure_at_launch_and_at_runtime():
    agent = Agent()
    assert agent.apply("failed", "launcher", reason="exit", exit_code=1).line_args.exit_code == 1
    assert agent.apply("session.ended", reason="process_exit").state == "failed"
    assert agent.apply("interrupted", "launcher", exit_code=1).state == "failed"
    agent.apply("session.launching", "launcher", name="Build", mode="manual", flow_agent="build")
    agent.working()
    row = agent.apply("failed", "launcher", reason="exit", exit_code=137)
    assert (row.state, row.line_args.exit_code, row.action_code) == ("failed", 137, "resume")
    assert agent.apply("turn.started", opened_by="user", turn_index=1).state == "working"
    assert agent.apply("failed", reason="api_error").line_code == "failed"
    assert agent.apply("session.ended", "launcher", reason="end_agent").state == "done"


@pytest.mark.parametrize("stopped_by", ["failed", "interrupted"])
def test_only_the_launchers_end_agent_counts_as_the_users_end(stopped_by):
    """A hook that copies End agent's reason leaves a Failed or Interrupted row as it was."""
    agent = Agent()
    agent.working()
    if stopped_by == "failed":
        row = agent.apply("failed", "launcher", reason="process_exit", exit_code=1)
    else:
        row = agent.apply("interrupted", "launcher", exit_code=143)
    assert row.state == stopped_by
    assert agent.apply("session.ended", "hook", reason="end_agent") is row
    assert agent.apply("session.ended", "launcher", reason="end_agent").state == "done"


def test_exit_hook_after_stop_failure_ends_the_agent():
    agent = Agent()
    agent.working()
    assert agent.apply("failed", reason="api_error").state == "failed"
    ended = agent.apply("session.ended", reason="prompt_input_exit")
    assert (ended.state, ended.group, ended.action_code) == ("done", "ended", None)


@pytest.mark.parametrize("signal", ["limit.reached", "failed"])
def test_own_login_quota_and_resume_preserve_each_blocking_ask(signal):
    agent = Agent()
    agent.working()
    ask(agent, ask_id="first")
    ask(agent, ask_id="second")
    assert agent.apply(signal, reason="rate_limit").state == "needs_you"
    assert agent.apply("limit.resumed").state == "needs_you"
    assert agent.apply("turn.started", turn_index=1, opened_by="user").state == "needs_you"
    assert agent.apply("ask.answered", "window", ask_id="first").state == "needs_you"
    assert agent.apply("ask.withdrawn", "sidecar", ask_id="second").state == "working"


@pytest.mark.parametrize("resume", ["hook", "user"])
def test_resuming_an_existing_quota_row_with_a_hold_restores_needs_you(resume):
    agent = Agent()
    agent.working()
    waiting = ask(agent)
    # A projection written before the quota guard can have both facts.
    agent.row = waiting.model_copy(update={"state": "limit_reached", "line_code": "limit_reached"})
    if resume == "hook":
        row = agent.apply("limit.resumed")
    else:
        row = agent.apply("turn.started", turn_index=1, opened_by="user")
    assert (row.state, row.line_code, row.blocking_asks) == ("needs_you", "needs_you", waiting.blocking_asks)


def test_launch_failure_codes_follow_the_launcher_contract():
    reasons = getattr(contract, "LaunchFailedReason", None)
    if reasons is None:
        pytest.skip("The launcher contract has not landed on this branch")
    assert set(get_args(reasons)) == _LAUNCH_FAILURE_REASONS


@pytest.mark.parametrize("reason", sorted(_LAUNCH_FAILURE_REASONS))
def test_launcher_setup_failure_has_no_fabricated_exit_code(reason):
    row = Agent().apply("session.ended", "launcher", reason=reason)
    assert (row.state, row.line_code, row.line_args.exit_code) == ("failed", "failed", None)


def test_host_shutdown_stays_interrupted_until_a_real_restore_or_followup():
    agent = Agent()
    agent.working(harness_id="h1")
    ask(agent)
    row = agent.apply("interrupted", "launcher", exit_code=137)
    assert (row.state, row.line_code, row.action_code, row.blocking_asks) == ("interrupted", "interrupted", "resume", {})
    assert agent.apply("session.ended", reason="prompt_input_exit") is row
    assert agent.apply("session.launching", "launcher", name="Build", mode="manual", flow_agent="build").state == "starting"
    assert agent.working(harness_id="h1").state == "idle"


@pytest.mark.parametrize(("new_id", "had_turn", "count"), [("h1", True, 1), ("h2", False, 1), ("h2", True, 2)])
def test_session_relaunch_reuses_a_conversation_or_opens_one_and_ignores_old_lifecycle(new_id, had_turn, count):
    agent = Agent()
    agent.working(harness_id="h1")
    if had_turn:
        agent.apply("turn.started", harness_id="h1", turn_index=6, opened_by="user")
    ended = agent.apply("session.ended", "hook", harness_id="h1", reason="exit")
    assert ended.state == "done"
    start = agent.apply("session.launching", "launcher", name="Later name", mode="manual", flow_agent="build")
    assert (start.name, start.state) == ("Build", "starting")
    assert agent.apply("session.ended", "hook", harness_id="h1", at=ended.last_signal_at, reason="exit") is start
    row = agent.working(harness_id=new_id)
    assert (row.harness_session_id, row.state, row.conversation_count) == (new_id, "working", count)
    if new_id != "h1":
        assert agent.apply("failed", harness_id="h1", reason="failure") is row
    assert agent.apply("turn.ended", turn_index=0, harness_id=new_id, reason="stop").state == "idle"


@pytest.mark.parametrize("intent", ["restore", "resume", "reopen"])
@pytest.mark.parametrize("before", ["idle", "crashed_mid_turn", "exited", "ended"])
def test_a_relaunch_on_the_recorded_conversation_keeps_an_interrupted_step_only_after_restore(intent, before):
    """A relaunch passes ``--resume`` and no start line, so its first
    session.started leaves the terminal at its prompt. A restored turn cut
    short by a crash reads Idle and offers Continue until the user's next turn."""
    agent = Agent()
    agent.working(harness_id="h1")
    agent.apply("turn.started", harness_id="h1", turn_index=1, opened_by="user")
    if before == "idle":
        assert agent.apply("turn.ended", harness_id="h1", turn_index=1, reason="stop").state == "idle"
    elif before == "exited":
        assert agent.apply("session.ended", "launcher", harness_id="h1", reason="process_exit").state == "done"
    elif before == "ended":
        assert agent.apply("session.ended", "launcher", reason="end_agent").state == "done"
    else:
        assert agent.row.state == "working"
    # A relaunch names the agent as its launch does: the row's name, or a
    # fresh one when another open agent took it while this one was closed.
    start = agent.apply("session.launching", "launcher", name="Build b", mode="manual", flow_agent="build",
                        relaunch=intent)
    assert (start.name, start.state, start.restoring) == ("Build b", "starting", True)
    row = agent.working(harness_id="h1")
    cut = intent == "restore" and before == "crashed_mid_turn"
    expected = ("idle", "interrupted_step", "resume") if cut else ("idle", "idle", None)
    assert (row.state, row.line_code, row.action_code, row.awaits_continue) == (*expected, cut)
    assert (row.restoring, row.conversation_count) == (False, 1)
    continued = agent.apply("turn.started", harness_id="h1", turn_index=2, opened_by="user")
    assert (continued.state, continued.interrupted_step_at) == ("working", None)


def limit_then_relaunch(*, intent: str, at: datetime | None = None, **reported) -> Agent:
    """An own-login agent at its usage limit when Cowork closed, then its relaunch."""
    agent = Agent()
    agent.working(harness_id="h1")
    agent.apply("turn.started", harness_id="h1", turn_index=1, opened_by="user")
    assert agent.apply("limit.reached", harness_id="h1", **reported).state == "limit_reached"
    start = agent.apply("session.launching", "launcher", at=at, name="Build", mode="manual", flow_agent="build",
                        launch_mode="own_login", relaunch=intent)
    assert (start.state, start.restoring) == ("starting", True)
    return agent


@pytest.mark.parametrize("intent", ["restore", "resume"])
@pytest.mark.parametrize("resets_at", [RESET, None])
def test_a_relaunch_keeps_a_usage_limit_that_has_not_reset(intent, resets_at):
    """The relaunched process waits on the same limit, so its first start shows
    the limit and its reset again, and the user's own prompt still sets it to work."""
    agent = limit_then_relaunch(intent=intent, **({"resets_at": resets_at.isoformat()} if resets_at else {}))
    row = agent.working(harness_id="h1")
    assert (row.state, row.line_code, row.line_args.until, row.restoring, row.restoring_limit) == (
        "limit_reached", "limit_reached", resets_at, False, None,
    )
    assert agent.apply("turn.started", harness_id="h1", turn_index=2, opened_by="user").state == "working"


def test_a_relaunch_after_the_limit_reset_starts_idle():
    later = RESET + timedelta(minutes=1)
    agent = limit_then_relaunch(intent="restore", at=later, resets_at=RESET.isoformat())
    row = agent.working(harness_id="h1", at=later + timedelta(seconds=1))
    assert (row.state, row.line_code, row.line_args.until) == ("idle", "idle", None)


def test_a_launch_that_is_no_relaunch_still_reads_working_at_its_start():
    """A launch with a start line, such as a test's or an older desktop's, keeps today's Working."""
    agent = Agent()
    agent.working(harness_id="h1")
    agent.apply("turn.ended", harness_id="h1", turn_index=1, reason="stop")
    start = agent.apply("session.launching", "launcher", name="Build", mode="manual", flow_agent="build")
    assert start.restoring is False
    assert agent.working(harness_id="h1").state == "working"


def test_a_launch_whose_relaunch_names_no_intent_leaves_the_row_as_it_was():
    """The projection reads ``relaunch`` through ``SessionLaunchingData`` with
    the launch's other fields, so a value no intent names is a launch it
    cannot read, as a truncated role is."""
    agent = Agent()
    agent.working(harness_id="h1")
    before = agent.apply("turn.ended", harness_id="h1", turn_index=1, reason="stop")
    after = agent.apply("session.launching", "launcher", name="Build", mode="manual", flow_agent="build",
                        relaunch="revive")
    assert after == before


@pytest.mark.parametrize(("relaunch", "state", "restoring", "started"), [
    # A Resume that types nothing takes the agent out of Stopped, and it waits at its prompt.
    ({"relaunch": "resume"}, "starting", True, "idle"),
    # A Resume whose prompt follows keeps the agent Stopped until that prompt's turn.
    ({"relaunch": "resume", "prompt_follows": True}, "stopped", False, "stopped"),
    # A later launch that isn't a Resume keeps a Stopped agent Stopped.
    ({"relaunch": "reopen"}, "stopped", False, "stopped"),
], ids=["resume", "resume-then-prompt", "reopen"])
def test_only_a_resume_that_types_nothing_takes_a_relaunched_agent_out_of_stopped(relaunch, state, restoring, started):
    agent = Agent()
    agent.working()
    agent.apply("turn.ended", turn_index=1, reason="stop", background_tasks={"count": 2})
    agent.apply("stop.requested", "window", attempt_id="one", how="now")
    assert agent.apply("stopped", "window", attempt_id="one", how="now").state == "stopped"
    start = agent.apply("session.launching", "launcher", name="Build", flow_agent="build", mode="manual",
                        launch_mode="own_login", **relaunch)
    assert (start.state, start.restoring) == (state, restoring)
    assert agent.apply("session.started").state == started
    assert agent.apply("turn.started", turn_index=2, opened_by="user").state == "working"


def _stopped_then_resumed(**launch) -> Agent:
    agent = Agent()
    agent.working()
    agent.apply("turn.ended", turn_index=1, reason="stop")
    agent.apply("stop.requested", "window", attempt_id="one", how="now")
    assert agent.apply("stopped", "window", attempt_id="one", how="now").state == "stopped"
    agent.apply("session.launching", "launcher", name="Build", flow_agent="build", mode="manual",
                launch_mode="own_login", relaunch="resume", **launch)
    return agent


@pytest.mark.parametrize("launch", [{}, {"prompt_follows": True}], ids=["no-prompt", "prompt-follows"])
@pytest.mark.parametrize(("ended", "data"), [
    ("failed", {"reason": "process_exit", "exit_code": 1}), ("session.ended", {"reason": "model_refused"}),
])
def test_a_resume_whose_process_ends_before_its_first_hook_failed_to_start(launch, ended, data):
    """The Terminal shows why the process didn't start, so the row offers it, whichever Resume launched it."""
    row = _stopped_then_resumed(**launch).apply(ended, "launcher", **data)
    assert (row.state, row.action_code) == ("failed", "open_terminal")


def test_a_confirmed_resume_whose_process_fails_after_its_first_hook_offers_resume():
    agent = _stopped_then_resumed(prompt_follows=True)
    agent.apply("session.started")
    row = agent.apply("failed", "launcher", reason="process_exit", exit_code=1)
    assert (row.state, row.action_code) == ("failed", "resume")


@pytest.mark.parametrize("sign_of_life", [
    ("turn.started", "agent_view", {"turn_index": 2, "opened_by": "user"}),
    ("adapter.degraded", "agent_view", {"reason": "no_hooks", "watch_level": "agent_list"}),
], ids=["turn", "agent-list"])
def test_a_confirmed_resume_that_ran_with_no_hook_offers_resume_when_its_process_fails(sign_of_life):
    agent = _stopped_then_resumed(prompt_follows=True)
    kind, source, data = sign_of_life
    agent.apply(kind, source, **data)
    row = agent.apply("failed", "launcher", reason="process_exit", exit_code=1)
    assert (row.state, row.action_code) == ("failed", "resume")


START_PROMPTS = [
    ("workspace_trust", "waiting_on_trust"), ("first_run_setup", "waiting_on_setup"),
    ("server_managed_settings", "waiting_on_approval"),
]


@pytest.mark.parametrize(("prompt", "state"), START_PROMPTS)
def test_a_confirmed_resume_shows_its_start_prompt_and_goes_back_to_its_stop_once_answered(prompt, state):
    agent = _stopped_then_resumed(prompt_follows=True)
    stop = agent.row
    row = agent.apply("session.trust_pending", "agent_view", prompt=prompt)
    assert (row.state, row.group, row.action_code) == (state, "needs_you", "open_terminal")
    row = agent.apply("session.started")
    assert (row.state, row.line_code, row.action_code, row.state_since, row.held_stop) == (
        "stopped", stop.line_code, "resume", stop.state_since, None,
    )
    assert agent.apply("turn.started", turn_index=2, opened_by="user").state == "working"


@pytest.mark.parametrize(("prompt", "state"), START_PROMPTS)
def test_a_confirmed_resume_whose_start_prompt_was_declined_says_so(prompt, state):
    agent = _stopped_then_resumed(prompt_follows=True)
    agent.apply("session.trust_pending", "agent_view", prompt=prompt)
    row = agent.apply("failed", "launcher", reason="process_exit", exit_code=1)
    line = "managed_settings_rejected" if state == "waiting_on_approval" else "trust_not_accepted"
    assert (row.state, row.line_code, row.action_code, row.held_stop) == ("failed", line, "open_terminal", None)


def test_a_confirmed_resume_past_its_start_prompt_with_no_hooks_goes_back_to_its_stop():
    agent = _stopped_then_resumed(prompt_follows=True)
    stop = agent.row
    agent.apply("session.trust_pending", "agent_view", prompt="workspace_trust")
    row = agent.apply("adapter.degraded", "agent_view", reason="no_hooks", watch_level="agent_list")
    assert (row.state, row.action_code, row.state_since) == ("stopped", "resume", stop.state_since)


def test_a_restore_after_a_crash_at_a_resumes_start_prompt_keeps_the_agent_stopped():
    agent = _stopped_then_resumed(prompt_follows=True)
    stop = agent.row
    agent.apply("session.trust_pending", "agent_view", prompt="workspace_trust")
    agent.apply("session.launching", "launcher", name="Build", flow_agent="build", mode="manual",
                launch_mode="own_login", relaunch="restore")
    row = agent.apply("session.started")
    assert (row.state, row.line_code, row.action_code, row.state_since) == (
        "stopped", stop.line_code, "resume", stop.state_since,
    )


def test_a_start_prompt_event_leaves_a_stopped_agent_no_resume_started():
    agent = _stopped_then_resumed(prompt_follows=True)
    agent.apply("session.started")
    assert agent.apply("session.trust_pending", "agent_view", prompt="workspace_trust").state == "stopped"


def test_a_confirmed_resume_of_an_interrupted_agent_keeps_offering_continue_until_its_prompt():
    """An Interrupted row that no restore relaunched names no cut step. Its confirmed Resume takes the time it was
    interrupted, so the row still offers Continue after the new process's first start."""
    agent = Agent()
    agent.working()
    cut = agent.apply("interrupted", "launcher")
    assert (cut.state, cut.interrupted_step_at) == ("interrupted", None)
    agent.apply("session.launching", "launcher", name="Build", flow_agent="build", mode="manual",
                launch_mode="own_login", relaunch="resume", prompt_follows=True)
    # The Resume button is drawn from this row, and it holds the open Resume box while the process starts.
    assert (agent.row.state, agent.row.line_code, agent.row.action_code) == ("starting", "interrupted_step", "resume")
    row = agent.apply("session.started")
    assert (row.state, row.line_code, row.action_code, row.interrupted_step_at) == (
        "idle", "interrupted_step", "resume", cut.state_since,
    )
    assert row.awaits_continue
    assert agent.apply("turn.started", turn_index=2, opened_by="user").interrupted_step_at is None


@pytest.mark.parametrize(("terminal", "state"), [
    ("interrupt", "stopped"), ("interrupted", "interrupted"), ("failed", "failed"),
])
def test_engine_terminal_reason_matches_standalone_outcomes_and_late_cancel_keeps_host_loss(terminal, state):
    agent = Agent("codex_engine", mode=None)
    agent.working()
    agent.apply("turn.started", turn_index=2, opened_by="user")
    assert ask(agent, source="engine").state == "needs_you"
    row = agent.apply("turn.ended", turn_index=2, reason=terminal)
    assert (row.state, row.blocking_asks) == (state, {})
    assert agent.apply("turn.ended", turn_index=2, reason="interrupt").state == state
    assert agent.apply("turn.started", turn_index=3, opened_by="user").state == "working"
    assert agent.apply("turn.ended", turn_index=2, reason="interrupt").state == "working"


@pytest.mark.parametrize("cause", ["managed_hooks_only", "all_hooks_off"])
def test_managed_watch_keeps_telemetry_cost_and_its_action_beside_resume(cause):
    agent = Agent()
    agent.working()
    row = agent.apply("adapter.degraded", "sidecar", reason=cause)
    assert row.watch_cause == cause
    assert row.watch_codes == ["asks_in_terminal", "chat_unavailable"]
    assert (row.action_code, row.watch_action_code) == (None, "open_terminal")
    row = agent.apply("interrupted", "launcher")
    assert (row.action_code, row.watch_action_code) == ("resume", "open_terminal")


def test_limit_resume_notification_restores_hook_observation_without_resuming():
    agent = Agent()
    agent.working()
    agent.apply("limit.reached")
    gap = agent.apply("adapter.degraded", "sidecar", reason="sidecar_restarted")
    assert (gap.state, gap.watch_level) == ("limit_reached", "agent_list")
    row = agent.apply("limit.resume_needed", notification_type="quota_auto_resume_stale")
    assert (row.state, row.watch_level, row.watch_cause, row.watch_action_code) == ("limit_reached", "full", None, None)
    assert row.last_signal_at > gap.last_signal_at


@pytest.mark.parametrize("reason", ["clear", "resume", "fork"])
def test_new_conversation_resets_turn_index_without_changing_state(reason):
    agent = Agent()
    agent.working(harness_id="h1")
    agent.apply("turn.started", harness_id="h1", turn_index=9, opened_by="user")
    row = agent.apply("turn.ended", harness_id="h1", turn_index=9, reason="stop")
    assert agent.apply("conversation.ended", harness_id="h1", reason=reason).state == row.state
    row = agent.apply("conversation.started", harness_id="h2", opened_by=reason, previous_harness_session_id="h1")
    assert (row.state, row.conversation_count, row.harness_session_id, row.turn_index) == ("idle", 2, "h2", None)
    assert agent.apply("turn.started", harness_id="h1", turn_index=10, opened_by="user") is row
    assert agent.apply("turn.started", harness_id="h2", turn_index=0, opened_by="user").state == "working"
    assert agent.apply("turn.ended", harness_id="h2", turn_index=0, reason="stop").state == "idle"


@pytest.mark.parametrize("initial_id", [None, "h1"])
def test_first_agent_list_turn_opens_one_conversation_before_hooks_resume(initial_id):
    agent = Agent()
    observed = agent.apply("turn.started", "agent_view", turn_index=0, opened_by="user", harness_id=initial_id)
    assert (observed.conversation_count, observed.harness_session_id) == (1, initial_id)
    session = agent.working(harness_id="h1")
    assert (session.conversation_count, session.harness_session_id, session.watch_level) == (1, "h1", "full")
    cleared = agent.apply("conversation.started", harness_id="h2", opened_by="clear", previous_harness_session_id="h1")
    assert (cleared.conversation_count, cleared.harness_session_id) == (2, "h2")


def test_engine_activity_advances_last_signal_during_the_same_turn():
    agent = Agent("codex_engine", mode=None)
    turn = agent.apply("turn.started", turn_index=0, opened_by="user")
    first = agent.apply("tool.used", tool_name="read", success=True)
    second = agent.apply("tool.used", tool_name="read", success=True)
    assert turn.last_signal_at < first.last_signal_at < second.last_signal_at
    assert second.state == "working" and second.state_since == turn.state_since


@pytest.mark.parametrize(("reason", "line"), [("deleted", "task_deleted"), ("archived", "archived")])
def test_only_factory_engine_events_drive_its_task_row(reason, line):
    agent = Agent("codex_engine", mode=None)
    row = agent.working()
    assert agent.apply("turn.ended", "hook", reason="interrupt", turn_index=0) is row
    assert ask(agent, source="engine").state == "needs_you"
    assert agent.apply("ask.answered", "window", ask_id="a").state == "working"
    assert agent.apply("turn.ended", reason="stop", turn_index=0).state == "idle"
    assert agent.apply("turn.started", turn_index=1, opened_by="user").state == "working"
    assert agent.apply("turn.ended", reason="interrupt", turn_index=1).state == "stopped"
    assert agent.apply("turn.started", turn_index=2, opened_by="user").state == "working"
    assert agent.apply("interrupted").state == "interrupted"
    assert agent.apply("turn.started", turn_index=3, opened_by="user").state == "working"
    assert agent.apply("failed", reason="wallet").state == "failed"
    row = agent.apply("session.ended", reason=reason)
    assert (row.state, row.group, row.line_code) == ("done", "ended", line)


def test_an_ended_engine_task_can_be_archived_then_deleted_without_reviving_the_agent():
    agent = Agent("codex_engine", mode=None)
    agent.working(harness_id="h1")
    ended = agent.apply("session.ended", "launcher", reason="end_agent")
    assert agent.apply("session.ended", "hook", reason="archived") is ended
    archived = agent.apply("session.ended", "engine", reason="archived")
    assert (archived.state, archived.line_code, archived.state_since) == ("done", "archived", ended.state_since)
    assert agent.apply("turn.started", opened_by="user", turn_index=3) is archived
    assert agent.apply("session.ended", reason="end_agent") is archived
    deleted = agent.apply("session.ended", reason="task_deleted")
    assert (deleted.line_code, deleted.conversation_count, deleted.harness_session_id) == ("task_deleted", 1, "h1")
    assert agent.apply("session.ended", reason="archived", at=archived.last_signal_at) is deleted
    assert agent.apply("failed", reason="late") is deleted


def test_explicit_outside_waits_wake_or_expire_without_starting_a_turn():
    agent = Agent()
    agent.working()
    until = START + timedelta(seconds=10)
    row = agent.apply("waiting.outside", "mcp", reason="CI", until=until.isoformat())
    assert (row.state, row.line_args.until, row.line_args.reason) == ("waiting_outside", until, "CI")
    assert agent.apply("waiting.cleared", "sidecar", by="deadline") is row
    assert agent.apply("waiting.cleared", "mcp", by="user").state == "working"
    agent.apply("waiting.outside", "mcp", reason="CI", until=until.isoformat())
    agent.seq = 9
    assert agent.apply("waiting.cleared", "sidecar", by="deadline").line_code == "wait_ended"
    assert agent.row.state == "idle"


def test_stops_update_the_background_count_and_keep_an_explicit_wait_reason():
    agent = Agent()
    agent.working()

    def stop(count, crons=0):
        return agent.apply("turn.ended", reason="stop", turn_index=1, background_tasks={"count": count},
                           session_crons={"count": crons, "recurring": bool(crons)})

    first = stop(2)
    second = stop(1)
    assert first.background_tasks == 2
    assert (second.state_since, second.background_tasks, second.line_args.background_tasks) == (first.state_since, 1, 1)
    cron = stop(0, crons=1)
    assert (cron.line_code, cron.line_args.recurring_crons, cron.background_tasks) == ("recurring_crons", 1, 0)
    assert stop(0).state == "waiting_outside"
    agent.apply("waiting.cleared", by="task")
    until = START + timedelta(hours=1)
    agent.apply("waiting.outside", "mcp", reason="CI", until=until.isoformat())
    explicit = stop(3)
    assert (explicit.line_code, explicit.line_args.reason, explicit.line_args.until) == ("waiting_outside", "CI", until)
    assert explicit.background_tasks == 3
    assert agent.apply("waiting.cleared", by="user").background_tasks == 3


def test_task_wake_recovers_watch_after_a_sidecar_restart():
    agent = Agent()
    agent.working()
    agent.apply("turn.ended", turn_index=1, reason="stop", background_tasks={"count": 2})
    gap = agent.apply("adapter.degraded", "sidecar", reason="sidecar_restarted")
    assert (gap.state, gap.watch_level) == ("waiting_outside", "agent_list")
    awake = agent.apply("waiting.cleared", "hook", by="task")
    assert (awake.state, awake.watch_level, awake.watch_codes) == ("working", "full", [])


def test_public_state_replays_the_picks_and_keeps_internal_fields_private():
    agent = Agent()
    agent.working()
    row = agent.apply("model.changed", "window", to_model="Model B")
    row = agent.apply("effort.changed", "window", to_effort="high")
    assert (row.pick.model, row.pick.effort) == ("Model B", "high")
    assert agent.apply("effort.changed", "window", to_effort="[truncated]") is row
    assert SessionProjection.model_validate(row.model_dump(mode="json")) == row


@pytest.mark.parametrize(("kind", "source", "data"), [
    ("session.trust_pending", "agent_view", {}), ("session.trust_pending", "agent_view", {"prompt": "server_managed_settings"}),
    ("session.trust_pending", "agent_view", {"prompt": "first_run_setup"}),
    ("waiting.outside", "mcp", {"reason": "CI", "until": "2026-12-01T00:01:00Z"}),
    ("waiting.cleared", "sidecar", {"by": "deadline"}),
    ("adapter.degraded", "sidecar", {"reason": "agent_view_unavailable", "watch_level": "none"}),
    ("turn.ended", "engine", {"turn_index": 1, "reason": "interrupted"}),
    ("turn.ended", "engine", {"turn_index": 1, "reason": "failed"}),
])
def test_normalized_signals_round_trip_through_the_discriminated_event_union(kind, source, data):
    adapter = TypeAdapter(FactoryEvent)
    event = adapter.validate_python({
        "kind": kind, "source": source, "user_id": "u", "project_id": "p", "session_id": "s",
        "harness": "codex_engine" if source == "engine" else "claude_code", "data": data,
    })
    assert adapter.validate_json(event.model_dump_json()) == event


def test_the_row_keeps_the_pending_wakeups_of_the_latest_stop():
    agent = Agent()
    agent.working()
    row = agent.apply("turn.ended", reason="stop", turn_index=1, background_tasks={"count": 2},
                      session_crons={"count": 3, "recurring": True})
    assert (row.background_tasks, row.recurring_crons, row.pending_wakeups) == (2, 3, 3)
    agent.apply("turn.started", turn_index=2, opened_by="user")
    # One one-shot wakeup: still pending, though not recurring.
    row = agent.apply("turn.ended", reason="stop", turn_index=2, session_crons={"count": 1, "recurring": False})
    assert (row.state, row.recurring_crons, row.pending_wakeups) == ("idle", 0, 1)
    agent.apply("turn.started", turn_index=3, opened_by="user")
    row = agent.apply("turn.ended", reason="stop", turn_index=3)
    assert (row.background_tasks, row.recurring_crons, row.pending_wakeups) == (0, 0, 0)
    agent.apply("turn.started", turn_index=4, opened_by="user")
    row = agent.apply("turn.ended", reason="stop", turn_index=4, session_crons={"count": "[truncated]", "recurring": False})
    assert row.pending_wakeups == 0


@pytest.mark.parametrize(("harness", "first", "changed"), [
    ("codex_engine", "read_only", "full_access"),
    ("claude_code", "default", "acceptEdits"),
])
def test_the_row_follows_the_harness_permission_mode(harness, first, changed):
    agent = Agent(harness)
    assert agent.row.permission_mode is None
    assert agent.working(cwd="/w", permission_mode=first).permission_mode == first
    row = agent.apply("permission_mode.changed", from_permission_mode=first, to_permission_mode=changed)
    assert row.permission_mode == changed
    # Only the harness reports its mode; a value that isn't a mode name changes nothing.
    assert agent.apply("permission_mode.changed", "window", to_permission_mode="plan").permission_mode == changed
    for value in ("[truncated]", "", "x" * 41, 7, None):
        assert agent.apply("permission_mode.changed", to_permission_mode=value).permission_mode == changed
    agent.apply("session.ended", "launcher", reason="end_agent")
    assert agent.apply("permission_mode.changed", to_permission_mode=first).permission_mode == changed


@pytest.mark.parametrize(("state", "phase"), [
    ("starting", None), ("waiting_on_trust", None), ("waiting_on_setup", None), ("waiting_on_approval", None),
    ("working", "ready"), ("stopping", "ready"), ("needs_you", "pending_ask"),
    ("limit_reached", "pending_limit"), ("idle", "ready"), ("waiting_outside", "ready"),
    ("stopped", None), ("interrupted", None), ("failed", None), ("done", None),
])
def test_stop_now_respects_every_agent_state(state, phase):
    agent = Agent()
    agent.row = agent.row.model_copy(update={"state": state})
    row = agent.apply("stop.requested", "window", attempt_id="one", how="now")
    assert (row.stop_attempt.phase if row.stop_attempt else None) == phase
    assert row.state == state
    assert row.stop_pending == ("now" if state in {"needs_you", "limit_reached"} else None)
    if phase == "ready" and state in {"idle", "waiting_outside"}:
        assert agent.apply("stopped", "window", attempt_id="one", how="now").state == "stopped"


# A delivered Claude Code answer ends the wait before its ask settles, and the stop reads it the same way.
@pytest.mark.parametrize(("closing", "source"), [("ask.answered", "hook"), ("ask.sent", "window")])
@pytest.mark.parametrize("decision", ["allow_once", "allow_rule", "deny"])
def test_ask_stop_fires_at_the_end_of_an_allowed_tool_or_the_deny(decision, closing, source):
    agent = Agent()
    agent.working()
    ask(agent)
    row = agent.apply("stop.requested", "window", attempt_id="one", how="now")
    assert (row.line_code, row.action_code, bool(row.blocking_asks)) == ("stop_pending_ask", "stop_now", True)
    assert agent.apply("stop.requested", "window", attempt_id="two", how="now") is row
    row = agent.apply(closing, source, ask_id="a", decision=decision)
    if decision == "deny":
        assert (row.state, row.stop_attempt.phase) == ("working", "ready")
    else:
        assert (row.state, row.stop_attempt.phase) == ("working", "pending_tool")
        row = agent.apply("tool.used", "hook", tool_name="Bash", success=False)
        assert (row.stop_attempt.phase, row.stop_pending) == ("ready", None)


def test_an_allow_claude_code_never_applied_waits_again_with_no_allowed_tool():
    """The agent list still shows the Terminal's prompt after the sent allow (cowork.factory.claude_agent_view)."""
    agent = Agent()
    agent.working()
    ask(agent, tool_name="Bash")
    opened = agent.seq
    agent.apply("stop.requested", "window", attempt_id="one", how="now")
    row = agent.apply("ask.sent", "window", ask_id="a", opened_seq=opened, decision="allow_once")
    assert (row.state, row.stop_attempt.phase, row.stop_attempt.allowed_tool) == ("working", "pending_tool", True)
    row = agent.apply("ask.returned", "agent_view", ask_id="a", opened_seq=opened, tool_name="Bash")
    assert (row.state, list(row.blocking_asks), row.blocking_asks[opened].tool_name) == ("needs_you", [opened], "Bash")
    assert (row.stop_attempt.phase, row.stop_attempt.allowed_tool, row.stop_attempt.tool_name) == ("pending_ask", False, None)
    assert agent.apply("ask.returned", "agent_view", ask_id="a", opened_seq=opened) is row
    # The Terminal's answer then releases the stop at once, as for any ask answered there.
    row = agent.apply("ask.answered", "agent_view", ask_id="a", opened_seq=opened, decision=None)
    assert (row.state, row.stop_attempt.phase) == ("working", "ready")


def test_a_delivered_stop_forgets_an_allow_claude_code_never_applied():
    agent = Agent()
    agent.working()
    agent.apply("stop.requested", "window", attempt_id="one", how="now")
    agent.apply("stop.updated", "window", attempt_id="one", outcome="claimed")
    agent.apply("stop.updated", "window", attempt_id="one", outcome="authorized")
    assert agent.apply("stop.updated", "window", attempt_id="one", outcome="dispatched").stop_attempt.phase == "dispatched"
    ask(agent, tool_name="Bash")
    opened = agent.seq
    assert agent.apply("ask.sent", "window", ask_id="a", opened_seq=opened, decision="allow_once").stop_attempt.allowed_tool
    row = agent.apply("ask.returned", "agent_view", ask_id="a", opened_seq=opened, tool_name="Bash")
    assert (row.state, row.stop_attempt.phase, row.stop_attempt.allowed_tool) == ("needs_you", "dispatched", False)


def test_limit_defers_and_stale_feedback_cannot_claim_or_force_the_next_turn():
    agent = Agent()
    agent.working()
    agent.apply("turn.started", "hook", turn_index=2, opened_by="user")
    agent.apply("limit.reached", "hook")
    row = agent.apply("stop.requested", "window", attempt_id="one", how="now")
    assert (row.line_code, row.stop_attempt.phase) == ("stop_pending_limit", "pending_limit")
    assert agent.apply("stop.updated", "window", attempt_id="one", outcome="claimed") is row
    row = agent.apply("limit.resumed", "hook")
    assert row.stop_attempt.phase == "ready"
    assert agent.apply("stop.updated", "window", attempt_id="wrong", outcome="claimed") is row
    assert agent.apply("stop.updated", "window", attempt_id="one", outcome="claimed").stop_attempt.phase == "claimed"
    # Claude Code's own continuation prompt follows its notice. The key goes to that turn, by a claim of its own.
    row = agent.apply("turn.started", "hook", turn_index=3, opened_by="user")
    assert (row.stop_attempt.phase, row.stop_attempt.turn_index) == ("ready", 3)
    for outcome in ("authorized", "dispatched", "unconfirmed"):
        assert agent.apply("stop.updated", "window", attempt_id="one", outcome=outcome) is row
    assert agent.apply("stop.updated", "window", attempt_id="one", outcome="claimed").stop_attempt.phase == "claimed"
    assert agent.apply("turn.started", "hook", turn_index=4, opened_by="user").stop_attempt is None
    assert agent.apply("stop.updated", "window", attempt_id="one", outcome="dispatched").stop_attempt is None


@pytest.mark.parametrize(("outcome", "line"), [
    ("no_row", "stop_no_row"), ("dialog", "stop_dialog"), ("unconfirmed", "stop_unconfirmed"),
])
def test_failed_preflight_leaves_working_and_hides_force_stop(outcome, line):
    agent = Agent()
    agent.working()
    agent.apply("stop.requested", "window", attempt_id="one", how="now")
    agent.apply("stop.updated", "window", attempt_id="one", outcome="claimed")
    row = agent.apply("stop.updated", "window", attempt_id="one", outcome=outcome)
    assert (row.state, row.line_code, row.action_code, row.stop_attempt) == ("working", line, None, None)


def test_force_stop_must_be_offered_by_a_dispatched_claude_stop():
    for harness in ("claude_code", "codex_engine"):
        agent = Agent(harness=harness)
        agent.working()
        agent.apply("stop.requested", "window", attempt_id="one", how="now")
        for outcome in ("claimed", "authorized", "dispatched"):
            row = agent.apply("stop.updated", "window", attempt_id="one", outcome=outcome)
        assert agent.apply("stop.updated", "window", attempt_id="one", outcome="forced") is row
        offered = agent.apply("stop.updated", "window", attempt_id="one", outcome="force_offered")
        if harness == "codex_engine":
            assert offered is row
        else:
            assert (offered.state, offered.action_code) == ("working", "force_stop")
            agent.apply("stop.updated", "window", attempt_id="one", outcome="force_claimed")
            agent.apply("stop.updated", "window", attempt_id="one", outcome="force_authorized")
            assert agent.apply("stop.updated", "window", attempt_id="one", outcome="forced").stop_attempt.phase == "forced"


@pytest.mark.parametrize(("next_turn", "cut"), [
    ({"next_prompt": True, "next_task_notification": True}, True),
    ({"next_prompt": True, "next_peer_message": True}, True),
    ({"next_prompt": True}, False),
])
def test_a_stop_confirmed_by_the_next_turn_counts_as_a_cut_unless_the_user_opened_it(next_turn, cut):
    """The next turn is on record before the stop it confirms, so the row never reads Stopped."""
    agent = Agent()
    agent.working()
    agent.apply("stop.requested", "window", attempt_id="one", how="now")
    for outcome in ("claimed", "authorized", "dispatched"):
        agent.apply("stop.updated", "window", attempt_id="one", outcome=outcome)
    row = agent.apply("stopped", "window", attempt_id="one", how="now", **next_turn)
    assert (row.state, row.cut_at is not None) == ("working", cut)


def test_stopped_survives_a_restore_and_accepts_the_users_own_prompt():
    agent = Agent()
    agent.working()
    agent.apply("turn.ended", turn_index=1, reason="stop", background_tasks={"count": 2})
    agent.apply("stop.requested", "window", attempt_id="one", how="now")
    row = agent.apply("stopped", "window", attempt_id="one", how="now")
    assert (row.state, row.background_tasks, row.stop_attempt) == ("stopped", 0, None)
    agent.apply("session.launching", "launcher", name="Restored", flow_agent="build", mode="manual", launch_mode="own_login")
    assert agent.apply("session.started").state == "stopped"
    assert agent.apply("turn.started", turn_index=2, opened_by="mail").state == "stopped"
    assert agent.apply("turn.started", turn_index=3, opened_by="user").state == "working"


def test_owned_stop_of_a_codex_tab_uses_its_interrupt_and_explains_a_missing_hook():
    # A hosted Codex row is supplied by its adapter once those launches exist.
    agent = Agent()
    agent.working()
    agent.row = agent.row.model_copy(update={"harness": "codex_tab"})
    agent.harness = "codex_tab"
    agent.apply("stop.requested", "window", attempt_id="one", how="now")
    agent.apply("stop.updated", "window", attempt_id="one", outcome="claimed")
    agent.apply("stop.updated", "window", attempt_id="one", outcome="authorized")
    agent.apply("stop.updated", "window", attempt_id="one", outcome="dispatched")
    assert agent.apply("stop.updated", "window", attempt_id="one", outcome="force_offered").action_code is None
    row = agent.apply("stop.updated", "window", attempt_id="one", outcome="awaiting_confirmation")
    assert (row.state, row.line_code, row.stop_attempt.phase) == ("working", "stop_codex_unconfirmed", "awaiting_confirmation")



def test_a_delayed_prompt_is_distinct_from_one_entered_after_the_stop_confirmation():
    agent = Agent()
    agent.working()
    agent.apply("turn.started", turn_index=1, opened_by="user")
    agent.apply("stop.requested", "window", attempt_id="one", how="now")
    agent.apply("stop.updated", "window", attempt_id="one", outcome="claimed")
    agent.apply("stop.updated", "window", attempt_id="one", outcome="authorized")
    sent = agent.apply("stop.updated", "window", attempt_id="one", outcome="dispatched").stop_attempt.sent_at
    stopped = agent.apply("stopped", "window", attempt_id="one", how="now", turn_index=1)
    assert agent.apply("turn.started", at=sent, turn_index=2, opened_by="user").line_code == "stopped_then_sent"
    agent.row = stopped
    assert agent.apply("turn.started", turn_index=2, opened_by="user").line_code == "working"


def _stopped_at_a_limit():
    """An agent at its usage limit whose Stop now waits for the limit to pass."""
    agent = Agent()
    agent.apply("turn.started", turn_index=1, opened_by="user")
    agent.apply("limit.reached")
    row = agent.apply("stop.requested", "window", attempt_id="a", how="now")
    assert (row.state, row.stop_attempt.phase) == ("limit_reached", "pending_limit")
    return agent


def _prompted_after_a_limit():
    """That agent in the turn of a prompt its hook reports as the user's: their own, or Claude Code's continuation."""
    agent = _stopped_at_a_limit()
    row = agent.apply("turn.started", turn_index=2, opened_by="user")
    # The row offers its stops again, as any working agent's does.
    assert (row.state, row.line_code, row.action_code, row.stop_pending) == ("working", "working", None, None)
    # Nothing hands out the old stop's key for the user's own turn.
    assert agent.apply("stop.updated", "window", attempt_id="a", outcome="claimed") is row
    assert agent.apply("tool.used", tool_name="Bash", success=True).line_code == "working"
    return agent


@pytest.mark.parametrize(("how", "state", "phase"), [("now", "working", "ready"), ("wrap_up", "stopping", "awaiting_turn_end")])
def test_a_new_stop_after_the_users_own_prompt_replaces_one_that_waited_on_a_usage_limit(how, state, phase):
    agent = _prompted_after_a_limit()
    row = agent.apply("stop.requested", "window", attempt_id="b", how=how)
    assert (row.state, row.stop_attempt.id, row.stop_attempt.how, row.stop_attempt.phase, row.stop_attempt.turn_index) == (
        state, "b", how, phase, 2)


@pytest.mark.parametrize(("event", "data", "state"), [
    ("turn.ended", {"turn_index": 2, "reason": "stop"}, "idle"),
    ("turn.ended", {"turn_index": 2, "reason": "stop", "background_tasks": {"count": 1}}, "waiting_outside"),
    ("turn.started", {"turn_index": 3, "opened_by": "user"}, "working"),
    ("ask.opened", {"kind": "permission", "ask_id": "q"}, "needs_you"),
], ids=["ended", "left work outside", "next prompt", "ask"])
def test_the_users_own_turn_takes_back_a_stop_now_that_waited_on_a_usage_limit(event, data, state):
    agent = _prompted_after_a_limit()
    row = agent.apply(event, **data)
    assert (row.state, row.stop_attempt, row.stop_pending) == (state, None, None)
    assert agent.apply("limit.resumed").stop_attempt is None


def test_an_allowed_tool_before_the_limit_leaves_the_users_own_turn_to_end_as_any_other():
    """The stop is taken back there, so nothing confirms it: a ``stopped`` event would match no attempt."""
    agent = Agent()
    agent.apply("turn.started", turn_index=1, opened_by="user")
    ask(agent, tool_name="Bash")
    agent.apply("stop.requested", "window", attempt_id="a", how="now")
    agent.apply("ask.answered", ask_id="a", decision="allow_once")
    agent.apply("limit.reached")
    current = agent.apply("turn.started", turn_index=2, opened_by="user")
    assert (current.stop_attempt.allowed_tool, current.stop_attempt.phase) == (True, "pending_limit")
    reduced = agent.apply("turn.ended", turn_index=2, reason="stop")
    assert (reduced.state, reduced.stop_attempt) == ("idle", None)
    ended = FactoryEventRow(
        seq=agent.seq, event_id="end", at=reduced.last_signal_at, received_at=reduced.last_signal_at, schema_version=1,
        user_id="user", project_id="project", session_id="session", work_item_id="work", harness="claude_code",
        kind="turn.ended", source="hook", data={"turn_index": 2, "reason": "stop"},
    )
    assert confirmation(current=current, reduced=reduced, event=ended, attempt=current.stop_attempt) is None


def test_a_usage_limit_that_still_holds_keeps_the_stop_now_that_waits_on_it():
    agent = _prompted_after_a_limit()
    row = agent.apply("limit.reached")
    assert (row.state, row.line_code, row.stop_attempt.phase, row.stop_pending) == (
        "limit_reached", "stop_pending_limit", "pending_limit", "now")
    row = agent.apply("limit.resumed")
    assert (row.line_code, row.stop_attempt.phase, row.stop_attempt.turn_index) == ("stopping_now", "ready", 2)


@pytest.mark.parametrize("order", ["prompt first", "notice first", "notice and a claim first"])
def test_claude_codes_own_continuation_after_a_usage_limit_gets_the_waiting_key(order):
    if order == "prompt first":
        agent = _prompted_after_a_limit()
        row = agent.apply("limit.resumed")
    else:
        agent = _stopped_at_a_limit()
        assert agent.apply("limit.resumed").stop_attempt.phase == "ready"
        if order != "notice first":
            agent.apply("stop.updated", "window", attempt_id="a", outcome="claimed")
        row = agent.apply("turn.started", turn_index=2, opened_by="user")
    assert (row.state, row.line_code, row.stop_attempt.phase, row.stop_attempt.turn_index) == (
        "working", "stopping_now", "ready", 2)
    goes_on = agent.row
    for outcome in ("claimed", "authorized", "dispatched"):
        agent.apply("stop.updated", "window", attempt_id="a", outcome=outcome)
    row = agent.apply("stopped", "window", attempt_id="a", how="now", turn_index=2)
    assert (row.state, row.stop_attempt) == ("stopped", None)
    # The user's own prompt after the continuation still takes the stop back.
    agent.row = goes_on
    assert agent.apply("turn.started", turn_index=3, opened_by="user").stop_attempt is None


def test_another_sessions_message_before_the_continuation_keeps_the_key_for_both_turns():
    agent = _stopped_at_a_limit()
    agent.apply("limit.resumed")
    for turn_index, opened_by in ((2, "peer_message"), (3, "user")):
        row = agent.apply("turn.started", turn_index=turn_index, opened_by=opened_by)
        assert (row.stop_attempt.phase, row.stop_attempt.turn_index) == ("ready", turn_index)


@pytest.mark.parametrize("released", ["limit.resumed", "peer_message", "continuation"])
@pytest.mark.parametrize("outcome", ["unconfirmed", "no_row", "dialog"])
def test_a_key_released_by_the_end_of_a_limit_survives_a_receipt_from_an_older_reading(released, outcome):
    """Desktop main's reading of the agent list can be from before the turn, so the next poll claims the key again."""
    agent = _stopped_at_a_limit()
    if released == "peer_message":
        agent.apply("turn.started", turn_index=2, opened_by="peer_message")
    else:
        agent.apply("limit.resumed")
        if released == "continuation":
            agent.apply("turn.started", turn_index=2, opened_by="user")
    for _ in range(2):
        assert agent.apply("stop.updated", "window", attempt_id="a", outcome="claimed").stop_attempt.phase == "claimed"
        row = agent.apply("stop.updated", "window", attempt_id="a", outcome=outcome)
        assert (row.state, row.line_code, row.stop_attempt.phase) == ("working", "stopping_now", "ready")
    # A key that desktop main still can't send a minute after its release is given up, as any other Stop now is.
    agent.apply("stop.updated", "window", attempt_id="a", outcome="claimed")
    late = agent.row.stop_attempt.released_at + timedelta(minutes=1)
    row = agent.apply("stop.updated", "window", attempt_id="a", outcome=outcome, at=late)
    assert (row.state, row.stop_attempt) == ("working", None)


def _granted(agent):
    for outcome in ("claimed", "authorized"):
        row = agent.apply("stop.updated", "window", attempt_id="a", outcome=outcome)
    assert row.stop_attempt.phase == "authorized"


@pytest.mark.parametrize("outcome", ["unconfirmed", "no_row", "dialog"])
def test_a_limit_that_shows_again_under_the_grant_keeps_the_key_waiting_when_none_went(outcome):
    agent = _stopped_at_a_limit()
    agent.apply("turn.started", turn_index=2, opened_by="peer_message")
    _granted(agent)
    agent.apply("limit.reached")
    row = agent.apply("stop.updated", "window", attempt_id="a", outcome=outcome)
    assert (row.state, row.line_code, row.stop_attempt.phase) == ("limit_reached", "stop_pending_limit", "pending_limit")
    row = agent.apply("limit.resumed")
    assert (row.state, row.stop_attempt.phase, row.stop_attempt.turn_index) == ("working", "ready", 2)


def test_a_key_granted_before_claude_codes_continuation_goes_to_that_turn_when_none_went():
    agent = _stopped_at_a_limit()
    agent.apply("limit.resumed")
    _granted(agent)
    row = agent.apply("turn.started", turn_index=2, opened_by="user")
    assert (row.stop_attempt, list(row.past_stops)) == (None, ["a"])
    row = agent.apply("stop.updated", "window", attempt_id="a", outcome="unconfirmed")
    assert (row.line_code, row.stop_attempt.phase, row.stop_attempt.turn_index, row.past_stops) == ("stopping_now", "ready", 2, {})
    # The user's next prompt takes the stop back, as after any key that never went.
    assert agent.apply("turn.started", turn_index=3, opened_by="user").stop_attempt is None


@pytest.mark.parametrize("since", ["the user's prompt", "a new Stop now", "the turn's end", "a minute"])
def test_a_key_granted_before_the_continuation_is_given_up_when_something_came_since(since):
    agent = _stopped_at_a_limit()
    agent.apply("limit.resumed")
    _granted(agent)
    agent.apply("turn.started", turn_index=2, opened_by="user")
    late = {}
    if since == "the user's prompt":
        agent.apply("turn.started", turn_index=3, opened_by="user")
    elif since == "a new Stop now":
        agent.apply("stop.requested", "window", attempt_id="b", how="now")
    elif since == "the turn's end":
        agent.apply("turn.ended", turn_index=2, reason="stop")
    else:
        late = {"at": agent.row.past_stops["a"].released_at + timedelta(minutes=1)}
    row = agent.apply("stop.updated", "window", attempt_id="a", outcome="unconfirmed", **late)
    assert row.stop_by_id("a") is None


def test_a_limit_that_shows_again_after_the_notice_leaves_no_continuation_to_wait_for():
    agent = _stopped_at_a_limit()
    agent.apply("limit.resumed")
    assert agent.apply("limit.reached").stop_attempt.phase == "pending_limit"
    assert agent.apply("turn.started", turn_index=2, opened_by="peer_message").stop_attempt.phase == "ready"
    assert agent.apply("turn.started", turn_index=3, opened_by="user").stop_attempt is None


def test_another_sessions_message_at_a_limit_leaves_the_stop_now_waiting_on_an_open_ask():
    agent = Agent()
    agent.working()
    ask(agent, tool_name="Bash")
    agent.row = agent.row.model_copy(update={"state": "limit_reached", "line_code": "limit_reached"})
    agent.apply("stop.requested", "window", attempt_id="a", how="now")
    row = agent.apply("turn.started", turn_index=2, opened_by="peer_message")
    assert (row.state, row.line_code, row.stop_attempt.phase) == ("needs_you", "stop_pending_ask", "pending_ask")
    assert agent.apply("ask.answered", ask_id="a", decision="deny").stop_attempt.phase == "ready"


def test_a_codex_tabs_prompt_takes_back_a_stop_now_that_waits_on_its_usage_limit():
    """Codex sends no prompt of its own after a limit, so the prompt is the user's."""
    agent = Agent("codex_tab", mode=None)
    agent.working(harness_id="thread")
    agent.apply("turn.started", harness_id="thread", turn_index=1, opened_by="user")
    agent.apply("limit.reached", harness_id="thread")
    agent.apply("stop.requested", "window", attempt_id="a", how="now")
    row = agent.apply("turn.started", harness_id="thread", turn_index=2, opened_by="user")
    assert (row.state, row.line_code, row.stop_attempt, row.stop_pending) == ("working", "working", None, None)


@pytest.mark.parametrize("opened_by", [None, "task_notification"])
def test_a_stop_now_at_a_usage_limit_waits_for_the_limit_when_nothing_ended_it(opened_by):
    agent = _stopped_at_a_limit()
    if opened_by is not None:
        row = agent.apply("turn.started", turn_index=2, opened_by=opened_by)
        assert (row.state, row.line_code, row.stop_attempt.phase) == ("limit_reached", "stop_pending_limit", "pending_limit")
    row = agent.apply("limit.resumed")
    assert (row.state, row.stop_attempt.phase) == ("working", "ready")
    assert row.stop_attempt.turn_index == (1 if opened_by is None else 2)


def test_tool_stop_waits_for_the_allowed_tool_after_its_approval():
    agent = Agent()
    agent.apply("turn.started", turn_index=1, opened_by="user")
    ask(agent, tool_name="Bash", tool_use_id="allowed")
    agent.apply("stop.requested", "window", attempt_id="a", how="now")
    allowed_at = agent.apply("ask.answered", ask_id="a", decision="allow_once").stop_attempt.phase_at
    for identity, at in [("other", None), ("allowed", allowed_at - timedelta(milliseconds=200))]:
        row = agent.apply("tool.used", tool_name="Bash", tool_use_id=identity, success=True, at=at)
        assert row.stop_attempt.phase == "pending_tool"
    assert agent.apply("tool.used", tool_name="Bash", tool_use_id="allowed", success=False).stop_attempt.phase == "ready"


def test_a_codex_engines_cowork_tool_fires_the_stop_its_prefixed_ask_held():
    # A draft PR ask's grant names the tool as a Claude Code tab does, and the engine's tool.used names it bare.
    agent = Agent("codex_engine", mode=None)
    agent.working()
    ask(agent, ask_kind="reaches_people", source="mcp", tool_name="mcp__cowork__pr_create_draft")
    agent.apply("stop.requested", "window", attempt_id="one", how="now")
    row = agent.apply("ask.answered", "window", ask_id="a", decision="allow_once")
    assert (row.state, row.stop_attempt.phase) == ("working", "pending_tool")
    assert agent.apply("tool.used", "engine", tool_name="ask_user", success=True).stop_attempt.phase == "pending_tool"
    row = agent.apply("tool.used", "engine", tool_name="pr_create_draft", tool_use_id="item-1", success=True)
    assert row.stop_attempt.phase == "ready"


def _linear_card_under_a_stop(tool):
    agent = Agent("codex_engine", mode=None)
    agent.working()
    ask(agent, ask_kind="reaches_people", source="mcp", tool_name=f"mcp__cowork__{tool}")
    agent.apply("stop.requested", "window", attempt_id="one", how="now")
    return agent


@pytest.mark.parametrize(("tool", "decision"), [
    ("linear_issue_create", "create_ticket"), ("linear_issue_create", "create_sub_issues"),
    ("linear_issue_update", "update_issue"),
])
def test_an_approved_linear_write_finishes_before_the_stop(tool, decision):
    agent = _linear_card_under_a_stop(tool)
    row = agent.apply("ask.answered", "window", ask_id="a", decision=decision)
    assert (row.state, row.stop_attempt.phase) == ("working", "pending_tool")
    row = agent.apply("tool.used", "engine", tool_name=tool, tool_use_id="item-1", success=True)
    assert row.stop_attempt.phase == "ready"


def test_not_now_on_a_linear_card_leaves_no_write_for_the_stop_to_wait_for():
    agent = _linear_card_under_a_stop("linear_issue_create")
    row = agent.apply("ask.answered", "window", ask_id="a", decision="not_now")
    assert (row.state, row.stop_attempt.phase) == ("working", "ready")


def test_conversation_replacement_invalidates_force_and_a_late_original_opener_keeps_its_turn_stopped():
    agent = Agent()
    opened = agent.apply("turn.started", "agent_view", turn_index=1, opened_by="user", harness_id="first")
    agent.apply("stop.requested", "window", attempt_id="a", how="now")
    for outcome in ("claimed", "authorized", "dispatched", "force_offered"):
        before = agent.apply("stop.updated", "window", attempt_id="a", outcome=outcome)
    new = agent.apply("conversation.started", harness_id="second", opened_by="clear", previous_harness_session_id="first")
    assert (new.stop_attempt, new.past_stops, new.action_code) == (None, {}, None)
    assert agent.apply("stop.updated", "window", attempt_id="a", outcome="force_claimed") is new
    agent.row = before
    agent.apply("stopped", "window", attempt_id="a", how="now", turn_index=1)
    assert agent.apply("turn.started", at=opened.state_since, turn_index=1, opened_by="user", harness_id="first").state == "stopped"


def test_engine_native_turn_id_belongs_to_the_current_index():
    agent = Agent("codex_engine")
    assert agent.apply("turn.started", turn_index=1, opened_by="user", engine_turn_id="native-1").engine_turn_id == "native-1"
    assert agent.apply("turn.started", turn_index=1, opened_by="user").engine_turn_id == "native-1"
    assert agent.apply("turn.started", turn_index=2, opened_by="user").engine_turn_id is None
    assert agent.apply("turn.started", turn_index=1, opened_by="user", engine_turn_id="native-1").engine_turn_id is None


@pytest.mark.parametrize("flow_agent", ["coordinator", "build"])
@pytest.mark.parametrize("open_at_quit", ["turn", "question"])
def test_a_restored_cut_step_reads_idle_after_each_restore_until_the_users_turn(flow_agent, open_at_quit):
    """Each quit that cuts a step, the first restore's included, brings the agent back Idle with Continue offered,
    and only the user's own turn ends that offer."""
    agent = Agent()
    agent.apply("session.launching", "launcher", name="Agent", flow_agent=flow_agent, mode="manual")
    agent.working(harness_id="h1")
    agent.apply("turn.started", harness_id="h1", turn_index=1, opened_by="user")
    if open_at_quit == "question":
        assert ask(agent, "question", harness_id="h1").state == "needs_you"
    for restore in range(2):
        quit_row = agent.apply("interrupted", "launcher", harness_id="h1")
        assert (quit_row.state, quit_row.interrupted_on_restore) == ("interrupted", True)
        relaunch = agent.apply("session.launching", "launcher", name="Agent", flow_agent=flow_agent, mode="manual",
                               relaunch="restore")
        assert (relaunch.state, relaunch.interrupted_step_at is not None) == ("starting", True)
        row = agent.working(harness_id="h1")
        assert (row.state, row.line_code, row.action_code, row.blocking_asks) == ("idle", "interrupted_step", "resume", {})
        assert row.awaits_continue, restore
    if flow_agent == "build":
        # Any turn at the prompt moves the conversation past the cut step, so the offer ends with it.
        continued = agent.apply("turn.started", harness_id="h1", turn_index=2, opened_by="task_notification")
    else:
        continued = agent.apply("turn.started", harness_id="h1", turn_index=2, opened_by="user")
    assert (continued.state, continued.interrupted_step_at) == ("working", None)
    row = agent.apply("turn.ended", harness_id="h1", turn_index=2, reason="stop")
    assert (row.state, row.line_code, row.action_code, row.awaits_continue) == ("idle", "idle", None, False)


@pytest.mark.parametrize("ending", [
    ("failed", "hook", {"reason": "overloaded"}), ("interrupted", "launcher", {"exit_code": 137}),
    ("stopped", "window", {"attempt_id": "one", "how": "now", "turn_index": 1}),
])
@pytest.mark.parametrize("opened_by", ["peer_message", "task_notification"])
def test_another_sessions_message_puts_an_agent_that_stopped_back_to_work(ending, opened_by):
    agent = Agent()
    agent.apply("turn.started", turn_index=1, opened_by="user")
    kind, source, data = ending
    if kind == "stopped":
        _stop_dispatched(agent)
    before = agent.apply(kind, source, **data).state
    assert before in {"failed", "interrupted", "stopped"}
    row = agent.apply("turn.started", turn_index=2, opened_by=opened_by)
    assert (row.state, row.line_code) == ("working", "working")


def _stop_dispatched(agent):
    agent.apply("stop.requested", "window", attempt_id="one", how="now")
    for outcome in ("claimed", "authorized", "dispatched"):
        row = agent.apply("stop.updated", "window", attempt_id="one", outcome=outcome)
    return row


def test_another_sessions_message_ends_a_usage_limit_until_the_limit_shows_again():
    agent = Agent()
    agent.apply("turn.started", turn_index=1, opened_by="user")
    agent.apply("limit.reached", resets_at=(START + timedelta(hours=1)).isoformat())
    assert agent.apply("turn.started", turn_index=2, opened_by="task_notification").state == "limit_reached"
    row = agent.apply("turn.started", turn_index=3, opened_by="peer_message")
    assert (row.state, row.line_code, row.line_args.until) == ("working", "working", None)
    assert agent.apply("tool.used", tool_name="Bash", success=True).state == "working"
    assert agent.apply("turn.ended", turn_index=3, reason="stop").state == "idle"
    # A limit that still holds refuses the message's turn.
    assert agent.apply("turn.started", turn_index=4, opened_by="peer_message").state == "working"
    row = agent.apply("limit.reached")
    assert (row.state, row.line_code) == ("limit_reached", "limit_reached")


def test_another_sessions_message_releases_a_stop_now_that_waits_on_a_usage_limit():
    agent = _stopped_at_a_limit()
    row = agent.apply("turn.started", turn_index=2, opened_by="peer_message")
    assert (row.state, row.line_code, row.stop_attempt.phase, row.stop_attempt.turn_index, row.stop_pending) == (
        "working", "stopping_now", "ready", 2, None)
    # The limit still holds, so the key waits again.
    row = agent.apply("limit.reached")
    assert (row.state, row.line_code, row.stop_attempt.phase) == ("limit_reached", "stop_pending_limit", "pending_limit")
    assert agent.apply("turn.started", turn_index=3, opened_by="peer_message").stop_attempt.phase == "ready"
    for outcome in ("claimed", "authorized", "dispatched"):
        row = agent.apply("stop.updated", "window", attempt_id="a", outcome=outcome)
    assert (row.stop_attempt.phase, row.stop_attempt.turn_index) == ("dispatched", 3)
    row = agent.apply("stopped", "window", attempt_id="a", how="now", turn_index=3)
    assert (row.state, row.stop_attempt) == ("stopped", None)


def test_a_stop_now_during_the_turn_another_sessions_message_started_after_a_limit_is_ready_at_once():
    agent = Agent()
    agent.apply("turn.started", turn_index=1, opened_by="user")
    agent.apply("limit.reached")
    agent.apply("turn.started", turn_index=2, opened_by="peer_message")
    row = agent.apply("stop.requested", "window", attempt_id="a", how="now")
    assert (row.line_code, row.stop_attempt.phase, row.stop_attempt.turn_index) == ("stopping_now", "ready", 2)


def test_another_sessions_message_after_a_stop_never_reads_as_the_users_next_message():
    agent = Agent()
    agent.apply("turn.started", turn_index=1, opened_by="user")
    attempt = _stop_dispatched(agent).stop_attempt
    started = FactoryEventRow(
        seq=99, event_id="99", at=START + timedelta(seconds=99), received_at=START, schema_version=1, user_id="user",
        project_id="project", session_id="session", harness="claude_code", kind="turn.started", source="hook",
        data={"turn_index": 2, "opened_by": "peer_message"},
    )
    confirmed = confirmation(current=agent.row, reduced=reduce_session(agent.row, started), event=started, attempt=attempt)
    assert (confirmed.data.next_prompt, confirmed.data.next_peer_message, confirmed.data.turn_index) == (True, True, 1)
    # A message that joined the turn the stop is for shows no end of that turn.
    joined = started.model_copy(update={"data": {"turn_index": 1, "opened_by": "peer_message"}})
    assert confirmation(current=agent.row, reduced=agent.row, event=joined, attempt=attempt) is None
    agent.apply("turn.started", turn_index=2, opened_by="peer_message")
    row = agent.apply("stopped", "window", **confirmed.data.model_dump())
    assert (row.state, row.line_code) == ("working", "stopped_then_peer_message")


def test_a_background_tasks_turn_after_a_stop_confirms_the_stop_and_names_no_message():
    agent = Agent()
    agent.apply("turn.started", turn_index=1, opened_by="user")
    attempt = _stop_dispatched(agent).stop_attempt
    started = FactoryEventRow(
        seq=99, event_id="99", at=START + timedelta(seconds=99), received_at=START, schema_version=1, user_id="user",
        project_id="project", session_id="session", harness="claude_code", kind="turn.started", source="hook",
        data={"turn_index": 2, "opened_by": "task_notification"},
    )
    confirmed = confirmation(current=agent.row, reduced=reduce_session(agent.row, started), event=started, attempt=attempt)
    assert (confirmed.kind, confirmed.data.turn_index, confirmed.data.next_prompt) == ("stopped", 1, True)
    assert (confirmed.data.next_task_notification, confirmed.data.next_peer_message) == (True, False)
    agent.apply("turn.started", turn_index=2, opened_by="task_notification")
    row = agent.apply("stopped", "window", **confirmed.data.model_dump())
    assert (row.state, row.line_code, row.stop_attempt) == ("working", "working", None)
    assert agent.apply("turn.ended", turn_index=2, reason="stop").state == "idle"


def test_another_sessions_message_entered_before_the_stop_confirmation_is_not_the_users():
    agent = Agent()
    agent.apply("turn.started", turn_index=1, opened_by="user")
    sent = _stop_dispatched(agent).stop_attempt.sent_at
    agent.apply("stopped", "window", attempt_id="one", how="now", turn_index=1)
    row = agent.apply("turn.started", at=sent, turn_index=2, opened_by="peer_message")
    assert (row.state, row.line_code) == ("working", "working")


@pytest.mark.parametrize("opened_by", ["peer_message", "task_notification"])
def test_another_sessions_message_ends_the_offer_to_continue_and_the_records_deleted_mark(opened_by):
    agent = Agent()
    agent.working()
    agent.apply("turn.started", turn_index=1, opened_by="user")
    agent.row = agent.row.model_copy(update={"interrupted_step_at": START, "records_deleted": True, "state": "stopped"})
    row = agent.apply("turn.started", turn_index=2, opened_by=opened_by)
    assert (row.state, row.interrupted_step_at, row.records_deleted) == ("working", None, False)


def test_a_message_that_joins_a_running_turn_leaves_its_state_its_stop_and_who_woke_it():
    agent = Agent()
    agent.working()
    agent.apply("turn.started", turn_index=1, opened_by="user")
    agent.row = agent.row.model_copy(update={"woken_by": "Review"})
    ask(agent, "question")
    waiting = agent.apply("turn.started", turn_index=1, opened_by="peer_message")
    assert (waiting.state, waiting.woken_by) == ("needs_you", "Review")
    agent.apply("ask.answered", ask_id="a")
    stopping = _stop_dispatched(agent)
    row = agent.apply("turn.started", turn_index=1, opened_by="peer_message")
    assert (row.state, row.line_code, row.stop_attempt, row.woken_by) == (
        stopping.state, stopping.line_code, stopping.stop_attempt, "Review")


@pytest.mark.parametrize(("background", "state"), [({}, "idle"), ({"background_tasks": {"count": 1}}, "waiting_outside")])
def test_a_message_that_carries_an_ended_turns_index_puts_an_idle_agent_to_work(background, state):
    agent = Agent()
    agent.working()
    agent.apply("turn.started", turn_index=1, opened_by="user")
    assert agent.apply("turn.ended", turn_index=1, reason="stop", **background).state == state
    assert agent.apply("turn.started", turn_index=1, opened_by="peer_message").state == "working"
    assert agent.apply("turn.ended", turn_index=1, reason="stop").state == "idle"
