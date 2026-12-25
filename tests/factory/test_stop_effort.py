"""The effort a resumed hosted agent passes stays only while the agent runs at it.

Claude Code reports the level in force on each Stop hook as
``effort: {"level": ...}``. One main-thread Stop at another level clears the
tab's ``resume_effort``. A turn that runs at a level of its own, an
``ultrathink`` turn or a skill that names an effort, keeps it.
"""

from datetime import UTC, datetime
from uuid import uuid4

import pytest

from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.coding.redaction import MAX_SANITIZED_STRING_CHARS
from cowork.factory.claude_hook_adapter import store_hook
from cowork.factory.contract import GoCheckRequest, HostedTabExit, HostedTabSpawned, RelaunchAnswer, RelaunchRequest
from cowork.factory.event_stream import events_after
from cowork.factory.hook_inputs import HOOK_INPUT
from cowork.factory.hooks import ReceivedHook
from cowork.factory.hosted_tabs import record_exit, record_spawned
from cowork.factory.launches import use_go
from cowork.factory.models import FactoryHostedTab
from cowork.factory.records_delete import delete_all_records
from cowork.factory.relaunch import relaunch
from cowork.factory.resume_effort import stop_effort_level
from cowork.factory.write_path import read_transaction
from tests.factory.test_launch_go import ASK, OWNER, recorded_go, store  # noqa: F401


def _capability(*, store, session_id: str, launch_seq: int) -> CapabilityRecord:
    return CapabilityRecord(purpose="hooks", session_id=session_id, scope=SessionScope(
        db_uri=store.db_uri, user_id=OWNER, project_id=store.project_id, work_item_id=store.work_item_id,
        harness="claude_code", flow_agent="start_work", launch_mode="own_login", launch_seq=launch_seq,
    ))


def _spawned(*, conversation: str, resume_effort: str | None) -> HostedTabSpawned:
    return HostedTabSpawned(harness_session_id=conversation, pid=42, cwd="/repo", worktree=None, extra_dirs=[],
                            resume_effort=resume_effort, permission_pick=None, cowork_tools="flags")


def _launched(*, store, resume_effort: str | None) -> tuple[CapabilityRecord, str]:
    """A launched agent whose process registered with ``resume_effort`` and opened its conversation."""
    recorded_go(store)
    session_id, conversation = str(uuid4()), str(uuid4())
    go = use_go(db_uri=store.db_uri, request=GoCheckRequest(
        session_id=session_id, ask_id=ASK, telemetry="cowork", harness_version=None,
    ))
    record_spawned(db_uri=store.db_uri, session_id=session_id, expected_seq=go.launch_seq,
                   spawned=_spawned(conversation=conversation, resume_effort=resume_effort))
    capability = _capability(store=store, session_id=session_id, launch_seq=go.launch_seq)
    send(capability=capability, kind="SessionStart", conversation=conversation, source="startup")
    return capability, conversation


def _restored(*, store, capability: CapabilityRecord, conversation: str) -> tuple[RelaunchAnswer, CapabilityRecord]:
    """Cowork quits, and its next start restores the agent: the new process
    registers with the ``resume_effort`` the answer passed, as desktop main's
    resume does, and opens the same conversation."""
    session_id = capability.session_id
    record_exit(db_uri=store.db_uri, session_id=session_id, expected_seq=capability.scope.launch_seq,
                exited=HostedTabExit(quitting=True, pid=42, exit_code=0))
    answer = relaunch(
        db_uri=store.db_uri, owner=OWNER, session_id=session_id, expected_seq=capability.scope.launch_seq,
        request=RelaunchRequest(intent="restore", harness_version=None, telemetry="cowork"),
    )
    record_spawned(db_uri=store.db_uri, session_id=session_id, expected_seq=answer.launch_seq,
                   spawned=_spawned(conversation=conversation, resume_effort=answer.resume_effort))
    restored = _capability(store=store, session_id=session_id, launch_seq=answer.launch_seq)
    send(capability=restored, kind="SessionStart", conversation=conversation, source="resume")
    return answer, restored


def send(*, capability: CapabilityRecord, kind: str, conversation: str, **fields) -> None:
    store_hook(ReceivedHook(
        capability=capability, received_at=datetime.now(UTC),
        payload=HOOK_INPUT.validate_python({"session_id": conversation, "hook_event_name": kind, **fields}),
    ))


def turn(*, capability: CapabilityRecord, conversation: str, effort: object | None = None, prompt: str = "go on") -> None:
    """One turn: the user's prompt, then the Stop that reports ``effort`` as Claude Code sends it."""
    send(capability=capability, kind="UserPromptSubmit", conversation=conversation, prompt=prompt)
    reported = {} if effort is None else {"effort": effort}
    send(capability=capability, kind="Stop", conversation=conversation, **reported)


def resume_effort(*, capability: CapabilityRecord) -> str | None:
    with read_transaction(db_uri=capability.scope.db_uri) as db:
        return db.get(FactoryHostedTab, capability.session_id).resume_effort


def recorded_levels(*, capability: CapabilityRecord) -> list[str | None]:
    return [
        row.data.get("effort") for row in events_after(db_uri=capability.scope.db_uri, after=capability.scope.launch_seq)
        if row.kind == "turn.ended" and row.session_id == capability.session_id
    ]


def test_one_stop_at_another_level_clears_the_resume_effort(store):
    """The user's ``/effort low`` and one turn at it: the restore passes no ``--effort``."""
    capability, conversation = _launched(store=store, resume_effort="high")
    turn(capability=capability, conversation=conversation, effort={"level": "high"})
    assert resume_effort(capability=capability) == "high"
    turn(capability=capability, conversation=conversation, effort={"level": "low"})
    assert resume_effort(capability=capability) is None
    # Once cleared it stays cleared, whatever the agent reports next.
    turn(capability=capability, conversation=conversation, effort={"level": "high"})
    assert resume_effort(capability=capability) is None
    assert recorded_levels(capability=capability) == ["high", "low", "high"]


@pytest.mark.parametrize("prompt", [
    "ultrathink: why does the retry loop stall?",
    "Check the parser again. ULTRATHINK",
    "please (ultrathink) before you answer",
    # A command may be a skill that names its own effort.
    "/deep-review the parser",
    "  /deep-review the parser",
    # The store cuts a prompt here, so the keyword may sit past the cut.
    pytest.param("x" * MAX_SANITIZED_STRING_CHARS + " ultrathink", id="past-the-cut"),
])
def test_a_turn_at_a_level_of_its_own_keeps_the_resume_effort(store, prompt):
    capability, conversation = _launched(store=store, resume_effort="high")
    turn(capability=capability, conversation=conversation, effort={"level": "xhigh"}, prompt=prompt)
    assert resume_effort(capability=capability) == "high"
    # The next turn runs at the session's level again, which is still the resume effort.
    turn(capability=capability, conversation=conversation, effort={"level": "high"})
    assert resume_effort(capability=capability) == "high"
    assert recorded_levels(capability=capability) == ["xhigh", "high"]


@pytest.mark.parametrize("prompt", [
    "go on",
    "no ultrathinking needed here",
    "the log is at /tmp/sync.log",
    pytest.param("x" * (MAX_SANITIZED_STRING_CHARS - 1), id="under-the-cut"),
])
def test_a_turn_at_no_level_of_its_own_clears_the_resume_effort(store, prompt):
    capability, conversation = _launched(store=store, resume_effort="high")
    turn(capability=capability, conversation=conversation, effort={"level": "low"}, prompt=prompt)
    assert resume_effort(capability=capability) is None


def test_a_turn_that_ran_a_skill_keeps_the_resume_effort(store):
    """A skill the model runs may name its own effort for the rest of the turn."""
    capability, conversation = _launched(store=store, resume_effort="high")
    send(capability=capability, kind="UserPromptSubmit", conversation=conversation, prompt="review the parser")
    send(capability=capability, kind="PostToolUse", conversation=conversation, tool_name="Skill",
         tool_input={"skill": "deep-review"}, tool_use_id="toolu_1", tool_response="Launching skill: deep-review")
    send(capability=capability, kind="Stop", conversation=conversation, effort={"level": "max"})
    assert resume_effort(capability=capability) == "high"
    # Another tool in a turn sets no level, so its Stop at another level clears.
    send(capability=capability, kind="UserPromptSubmit", conversation=conversation, prompt="run the tests")
    send(capability=capability, kind="PostToolUse", conversation=conversation, tool_name="Bash",
         tool_input={"command": "pytest"}, tool_use_id="toolu_2", tool_response="ok")
    send(capability=capability, kind="Stop", conversation=conversation, effort={"level": "low"})
    assert resume_effort(capability=capability) is None


@pytest.mark.parametrize(("prompt", "skill", "kept"), [
    ("ultrathink: why does the retry loop stall?", False, "high"), ("review the parser", True, "high"),
    ("go on", False, None),
])
def test_another_sessions_message_in_a_turn_hides_none_of_what_set_its_level(store, prompt, skill, kept):
    capability, conversation = _launched(store=store, resume_effort="high")
    send(capability=capability, kind="UserPromptSubmit", conversation=conversation, prompt=prompt, prompt_id="p1")
    if skill:
        _skill_used(capability=capability, conversation=conversation)
    send(capability=capability, kind="UserPromptSubmit", conversation=conversation, prompt_id="p1",
         prompt='<cross-session-message from="uds:/tmp/cc-socks/5426.sock">\nhi\n</cross-session-message>')
    send(capability=capability, kind="Stop", conversation=conversation, prompt_id="p1", effort={"level": "max"})
    assert resume_effort(capability=capability) == kept


def _skill_used(*, capability: CapabilityRecord, conversation: str) -> None:
    send(capability=capability, kind="PostToolUse", conversation=conversation, tool_name="Skill",
         tool_input={"skill": "deep-review"}, tool_use_id="toolu_1", tool_response="Launching skill: deep-review")


@pytest.mark.parametrize(("prompt", "after_delete", "level", "kept"), [
    ("go on", (), "low", None),
    ("ultrathink: why does the retry loop stall?", (), "xhigh", "high"),
    ("go on", ("skill",), "max", "high"),
    ("go on", ("skill", "delete"), "max", "high"),
], ids=["at_the_sessions_level", "ultrathink", "skill_since", "skill_between_two_deletes"])
def test_the_stop_of_a_turn_whose_start_delete_all_removed_reads_its_level_from_the_row(
    store, prompt, after_delete, level, kept,
):
    """Delete all mid-turn removes the turn's start, which says whether the
    turn runs at a level of its own. The delete keeps that answer on the
    agent's row, so the turn's Stop at the user's ``/effort`` level still
    clears the resume effort, and a turn at a level of its own, or one that
    ran a skill, still keeps it."""
    capability, conversation = _launched(store=store, resume_effort="high")
    send(capability=capability, kind="UserPromptSubmit", conversation=conversation, prompt=prompt)
    delete_all_records(db_uri=store.db_uri, user_id=OWNER)
    for step in after_delete:
        if step == "skill":
            _skill_used(capability=capability, conversation=conversation)
        else:
            delete_all_records(db_uri=store.db_uri, user_id=OWNER)
    send(capability=capability, kind="Stop", conversation=conversation, effort={"level": level})
    assert resume_effort(capability=capability) == kept


def test_an_effort_change_followed_by_one_turn_survives_the_restore(store):
    """The restored process runs at the level the user picked, so its Stops can't undo the change."""
    capability, conversation = _launched(store=store, resume_effort="high")
    turn(capability=capability, conversation=conversation, effort={"level": "low"})
    answer, restored = _restored(store=store, capability=capability, conversation=conversation)
    assert answer.resume_effort is None
    turn(capability=restored, conversation=conversation, effort={"level": "low"})
    assert resume_effort(capability=restored) is None


def test_the_restored_process_keeps_the_resume_effort_it_runs_at_until_the_user_changes_it(store):
    capability, conversation = _launched(store=store, resume_effort="high")
    turn(capability=capability, conversation=conversation, effort={"level": "high"})
    answer, restored = _restored(store=store, capability=capability, conversation=conversation)
    assert answer.resume_effort == "high"
    # The resume passed --effort high, so the restored process reports high.
    turn(capability=restored, conversation=conversation, effort={"level": "high"})
    assert resume_effort(capability=restored) == "high"
    turn(capability=restored, conversation=conversation, effort={"level": "medium"})
    assert resume_effort(capability=restored) is None


def test_an_ultracode_agent_keeps_its_level_and_ultracode_until_the_user_changes_the_effort(store):
    """``--effort ultracode`` runs the session at xhigh with Ultracode on, and
    each Stop reports xhigh, a prompt that names ``ultracode`` included. The
    restore passes xhigh and Ultracode again. ``/effort high`` turns Ultracode
    off, and its first Stop clears both from the next restore."""
    capability, conversation = _launched(store=store, resume_effort="xhigh")
    turn(capability=capability, conversation=conversation, effort={"level": "xhigh"})
    turn(capability=capability, conversation=conversation, effort={"level": "xhigh"},
         prompt="ultracode: split the parser rewrite across agents")
    answer, restored = _restored(store=store, capability=capability, conversation=conversation)
    assert (answer.resume_effort, answer.ultracode) == ("xhigh", True)
    turn(capability=restored, conversation=conversation, effort={"level": "xhigh"})
    assert resume_effort(capability=restored) == "xhigh"

    turn(capability=restored, conversation=conversation, effort={"level": "high"})
    assert resume_effort(capability=restored) is None
    again, _ = _restored(store=store, capability=restored, conversation=conversation)
    # Desktop main passes Ultracode only beside a resume effort.
    assert again.resume_effort is None


def test_a_stop_with_no_effort_field_changes_nothing(store):
    capability, conversation = _launched(store=store, resume_effort="high")
    turn(capability=capability, conversation=conversation)
    turn(capability=capability, conversation=conversation)
    assert resume_effort(capability=capability) == "high"
    rows = [row for row in events_after(db_uri=store.db_uri, after=capability.scope.launch_seq) if row.kind == "turn.ended"]
    # A Stop without a level stores the same turn.ended data as before the field existed.
    assert [("effort" in row.data) for row in rows] == [False, False]


@pytest.mark.parametrize("effort", ["low", {"lvl": "low"}, {"level": 3}, {"level": "LOW"}, None])
def test_a_stop_whose_effort_reads_otherwise_still_ends_its_turn_and_counts_as_no_level(store, effort):
    capability, conversation = _launched(store=store, resume_effort="high")
    send(capability=capability, kind="UserPromptSubmit", conversation=conversation, prompt="go on")
    send(capability=capability, kind="Stop", conversation=conversation, effort=effort)
    assert recorded_levels(capability=capability) == [None]
    assert resume_effort(capability=capability) == "high"


def test_a_tab_without_a_resume_effort_records_the_level_and_changes_nothing(store):
    capability, conversation = _launched(store=store, resume_effort=None)
    turn(capability=capability, conversation=conversation, effort={"level": "low"})
    turn(capability=capability, conversation=conversation, effort={"level": "low"})
    assert resume_effort(capability=capability) is None
    assert recorded_levels(capability=capability) == ["low", "low"]


@pytest.mark.parametrize("payload", [
    {"hook_event_name": "Stop", "agent_id": "teammate-1", "agent_type": "general-purpose"},
    {"hook_event_name": "SubagentStop", "agent_id": "sub-1", "agent_type": "general-purpose"},
    {"hook_event_name": "Stop", "effort": {"level": "Max!"}},
    {"hook_event_name": "Stop", "effort": {"level": ""}},
])
def test_only_a_main_thread_stop_with_an_effort_name_reports_a_level(payload):
    hook = HOOK_INPUT.validate_python({"session_id": "c", "effort": {"level": "low"}, **payload})
    assert stop_effort_level(payload=hook) is None


def test_a_main_thread_stop_reports_its_level_and_ignores_extra_fields():
    hook = HOOK_INPUT.validate_python({
        "session_id": "c", "hook_event_name": "Stop", "effort": {"level": "max", "source": "ultrathink"},
    })
    assert stop_effort_level(payload=hook) == "max"
