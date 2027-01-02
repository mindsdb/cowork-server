"""The documented Claude hook fields that become durable Factory events."""

import json
from datetime import UTC, datetime

import pytest

from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.coding.redaction import REDACTED
from cowork.factory.claude_hook_mapping import map_observation
from cowork.factory.event_stream import bounded_data
from cowork.factory.hook_inputs import HOOK_INPUT
from cowork.factory.hooks import ReceivedHook
from cowork.factory.inbox_view import report_in_view
from tests.factory.test_shell_commands import NESTED_CREDENTIALS


def observation(kind, *, login="own_login", **fields):
    scope = SessionScope(
        db_uri="sqlite://", user_id="owner", project_id="project", work_item_id="item",
        harness="claude_code", flow_agent="build", launch_mode=login, launch_seq=11,
    )
    return ReceivedHook(
        capability=CapabilityRecord(purpose="hooks", session_id="cowork-session", scope=scope),
        payload=HOOK_INPUT.validate_python({
            "session_id": "claude-conversation", "prompt_id": "prompt", "hook_event_name": kind, **fields,
        }),
        received_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


def test_prompt_is_scoped_to_the_launch_and_keeps_no_claim_about_which_characters_were_typed():
    hook = observation("UserPromptSubmit", prompt="The tool says done.")
    event = map_observation(hook, turn_index=3, opened_by="start_line").event
    assert (event.kind, event.data.turn_index, event.data.opened_by) == ("turn.started", 3, "start_line")
    assert (event.data.prompt, event.data.spans) == ("The tool says done.", [])
    assert (event.session_id, event.harness_session_id, event.prompt_id) == ("cowork-session", "claude-conversation", "prompt")
    assert (event.user_id, event.project_id, event.work_item_id, event.harness) == ("owner", "project", "item", "claude_code")
    assert (event.at, event.source, event.source_event_id) == (hook.received_at, "hook", None)


def test_stop_carries_the_reply_and_only_the_documented_background_and_cron_summaries():
    """The one command it keeps names the task that still runs, for the row of a Start that waits behind it."""
    hook = observation(
        "Stop", last_assistant_message="Reading finished.",
        background_tasks=[{"type": "shell", "command": "pnpm dev", "cwd": "/private"}, {"type": "subagent", "description": "private"}],
        session_crons=[{"recurring": False, "prompt": "a private prompt"}, {"recurring": True}],
    )
    event = map_observation(hook, turn_index=7).event
    assert event.kind == "turn.ended"
    assert event.data.model_dump() == {
        "turn_index": 7, "reason": "stop", "reply": "Reading finished.",
        "background_tasks": {"count": 2, "types": ["shell", "subagent"], "name": "pnpm dev"},
        "session_crons": {"count": 2, "recurring": True},
    }


@pytest.mark.parametrize(("reason", "source", "via", "user_stop", "by_user"), [
    ("stop", "user", "terminal", True, True), ("permission_denied", "user", "terminal", False, True),
    ("stop", "client", "terminal", False, False), ("stop", None, "terminal", False, False),
    ("stop", "user", "client", False, True), ("other", "system", None, False, False),
    ("stop", "session", None, False, False),
])
def test_an_interrupt_ends_the_turn_it_names(reason, source, via, user_stop, by_user):
    """Claude Code fires Interrupt, and no Stop, when an aborted turn ends.
    Only the user's own key in the terminal on a running turn, not on a
    dialog, is a user stop, as desktop main's claimStopKey reads it. Every
    abort Claude Code pins on the user is the user's, a client's stop
    included, and one it pins on the system or the session is not."""
    hook = observation("Interrupt", reason=reason, source=source, via=via)
    event = map_observation(hook, turn_index=4).event
    assert (event.kind, event.prompt_id, event.at, event.source) == ("turn.ended", "prompt", hook.received_at, "hook")
    expected = {"turn_index": 4, "reason": "interrupt", "by_user": by_user} | ({"user_stop": True} if user_stop else {})
    assert event.data.model_dump(exclude_none=True) == expected


def test_an_interrupt_keeps_its_relay_start_and_never_one_after_its_receipt():
    """The tray measures a refired prompt's window from the Interrupt's own relay start."""
    hook = observation("Interrupt", reason="stop", source="user", via="terminal", started_at="2025-12-31T23:59:59+00:00")
    assert map_observation(hook, turn_index=4).event.data.hook_started_at == datetime(2025, 12, 31, 23, 59, 59, tzinfo=UTC)
    late = observation("Interrupt", reason="stop", source="user", via="terminal", started_at="2026-01-01T00:00:01+00:00")
    assert map_observation(late, turn_index=4).event.data.hook_started_at == late.received_at


@pytest.mark.parametrize(("kind", "fields", "event_kind", "data"), [
    ("SubagentStart", {"agent_id": "a", "agent_type": "Explore"}, "subagent.started", {"agent_id": "a", "agent_type": "Explore"}),
    ("PreCompact", {"trigger": "manual", "custom_instructions": "private"}, "compacted", {"trigger": "manual"}),
    ("Notification", {"notification_type": "idle_prompt", "message": "private"}, "waiting.user", {"marked_new": True}),
    ("Notification", {"notification_type": "quota_auto_resume_fired", "message": "private"}, "limit.resumed", {}),
    ("Notification", {"notification_type": "quota_auto_resume_stale", "message": ""}, "limit.resume_needed", {"notification_type": "quota_auto_resume_stale"}),
    ("Notification", {"notification_type": "quota_auto_resume_disabled", "message": ""}, "limit.resume_needed", {"notification_type": "quota_auto_resume_disabled"}),
])
def test_observation_kinds(kind, fields, event_kind, data):
    event = map_observation(observation(kind, **fields), turn_index=1).event
    assert (event.kind, event.data.model_dump()) == (event_kind, data)


def test_an_idle_prompt_marks_nothing_new_while_the_agents_page_is_in_view():
    """The person already sees the agent wait, so the Inbox entry stays as it was."""
    hook = observation("Notification", notification_type="idle_prompt", message="private")
    report_in_view(session_ids=["cowork-session"])
    try:
        assert map_observation(hook, turn_index=1).event.data.marked_new is False
    finally:
        report_in_view(session_ids=[])


@pytest.mark.parametrize(("source", "mapped"), [
    ("command", True), ("picker", True), ("auto", False), ("resume", False), ("sdk", False), ("future", False),
])
def test_only_interactive_model_switches_count_as_user_interventions(source, mapped):
    observed = map_observation(observation("PostModelSwitch", source=source, from_model="a", to_model="b"), turn_index=1)
    if mapped:
        assert observed.event.kind == "model.changed"
        assert observed.event.data.model_dump() == {"by": "tab", "from_model": "a", "to_model": "b"}
    else:
        assert observed is None


@pytest.mark.parametrize(("error", "login", "kind"), [
    ("rate_limit", "own_login", "limit.reached"), ("rate_limit", "mindshub", "failed"),
    ("api_error", "own_login", "failed"), ("api_error", "mindshub", "failed"),
])
def test_stop_failure_uses_the_launch_mode(error, login, kind):
    event = map_observation(observation("StopFailure", error=error, login=login, error_details="private"), turn_index=1).event
    assert event.kind == kind
    if kind == "failed":
        assert event.data.reason == error
    assert "private" not in event.model_dump_json()


@pytest.mark.parametrize(("name", "fields"), [
    ("SubagentStop", {"agent_id": "a", "agent_type": "Explore", "last_assistant_message": "done"}),
    ("PostCompact", {"trigger": "auto", "compact_summary": "done"}),
    ("PermissionRequest", {"tool_name": "Read", "tool_input": {}}),
    ("Elicitation", {"mcp_server_name": "tool", "message": "question"}),
    ("Notification", {"notification_type": "permission_prompt", "message": "question"}),
])
def test_unmapped_observations_have_no_event(name, fields):
    assert map_observation(observation(name, **fields), turn_index=1) is None


def test_ordinary_tool_keeps_its_input_and_uses_the_shared_utf8_bound_and_redaction():
    hook = observation(
        "PostToolUse", tool_use_id="r1", tool_name="Read", tool_input={"path": "guide.md"},
        tool_response="Authorization: Bearer sk-test-123\n" + "🙂" * 3000,
    )
    event = map_observation(hook, turn_index=1).event
    assert (event.kind, event.source_event_id, event.data.tool_use_id) == ("tool.used", "r1", "r1")
    assert event.data.input == {"path": "guide.md"}
    assert event.data.success
    output = bounded_data(event=event)["output"]
    assert output.startswith("Authorization: Bearer [redacted]\n🙂")
    assert "sk-test-123" not in output and output.endswith("🙂")
    assert 8192 - 3 <= len(output.encode()) <= 8192
    assert "from_agent" not in event.data.model_dump()
    assert "agent_type" not in event.data.model_dump()


def test_a_subagents_or_teammates_tool_is_marked_as_an_agents():
    """A teammate's or a subagent's tool step folds no queued prompt into the writer's turn, and keeps the agent's
    type, which Claude Code 2.1.355 draws in that agent's permission dialog's header."""
    hook = observation(
        "PostToolUse", tool_use_id="t1", tool_name="Bash", tool_input={"command": "touch k9-busy.txt"},
        tool_response="", agent_id="aworker2-abf942eec50562f7", agent_type="worker2",
    )
    data = map_observation(hook, turn_index=1).event.data.model_dump()
    assert (data["from_agent"], data["agent_type"]) == (True, "worker2")


@pytest.mark.parametrize(("tool_input", "response", "background"), [
    ({"command": "make test", "run_in_background": True}, {"stdout": ""}, True),
    # The task id can sit past the 8 KiB the stored output keeps.
    ({"command": "make test"}, {"stdout": "x" * 9000, "backgroundTaskId": "bash_1"}, True),
    ({"command": "make test"}, {"stdout": "ok", "backgroundTaskId": ""}, False),
    ({"command": "make test", "run_in_background": "true"}, "ok", False),
])
def test_a_background_command_is_marked_from_its_whole_response(tool_input, response, background):
    hook = observation("PostToolUse", tool_use_id="b1", tool_name="Bash", tool_input=tool_input, tool_response=response)
    event = map_observation(hook, turn_index=1).event
    assert event.data.background is background
    assert ("background" in bounded_data(event=event)) is background


@pytest.mark.parametrize(("response", "interrupted"), [
    # The mark can sit past the 8 KiB the stored output keeps.
    ({"stdout": "x" * 9000, "interrupted": True}, True),
    ({"stdout": "ok", "interrupted": False}, False),
    ({"stdout": "ok", "interrupted": "true"}, False),
    ("interrupted", False),
])
def test_an_interrupted_command_is_marked_from_its_whole_response(response, interrupted):
    hook = observation("PostToolUse", tool_use_id="i1", tool_name="Bash", tool_input={"command": "make test"},
                       tool_response=response)
    event = map_observation(hook, turn_index=1).event
    assert event.data.interrupted is interrupted
    assert ("interrupted" in bounded_data(event=event)) is interrupted


@pytest.mark.parametrize(("command", "response", "nonzero_exit"), [
    # Claude Code reports exit 1 of these as a success, and says so only in returnCodeInterpretation.
    ("test -f missing", {"stdout": "", "stderr": "", "interrupted": False,
                         "returnCodeInterpretation": "Condition is false"}, True),
    ("[ -d missing ]", {"stdout": "", "stderr": "", "interrupted": False,
                        "returnCodeInterpretation": "Condition is false"}, True),
    # The field can sit past the 8 KiB the stored output keeps.
    ("git diff --quiet", {"stdout": "x" * 9000, "returnCodeInterpretation": "Files differ"}, True),
    ("test -f uv.lock", {"stdout": "", "stderr": "", "interrupted": False}, False),
    ("test -f uv.lock", {"stdout": "", "returnCodeInterpretation": ""}, False),
    ("make test", "ok", False),
])
def test_an_exit_claude_code_reads_as_no_error_is_marked_from_its_whole_response(command, response, nonzero_exit):
    hook = observation("PostToolUse", tool_use_id="e1", tool_name="Bash", tool_input={"command": command},
                       tool_response=response)
    event = map_observation(hook, turn_index=1).event
    assert (event.data.success, event.data.nonzero_exit) == (True, nonzero_exit)
    assert ("nonzero_exit" in bounded_data(event=event)) is nonzero_exit


@pytest.mark.parametrize("kind", ["PostToolUse", "PostToolUseFailure"])
def test_a_tool_keeps_the_folder_its_hook_input_names(kind):
    result = {"tool_response": {"stdout": "ok"}} if kind == "PostToolUse" else {"error": "exit 1"}
    hook = observation(kind, tool_use_id="c1", tool_name="Bash", tool_input={"command": "npm test"},
                       cwd="/repo/packages/a", **result)
    event = map_observation(hook, turn_index=1).event
    assert event.data.cwd == bounded_data(event=event)["cwd"] == "/repo/packages/a"
    no_folder = map_observation(observation(kind, tool_use_id="c2", tool_name="Bash",
                                            tool_input={"command": "npm test"}, **result), turn_index=1).event
    assert no_folder.data.cwd is None and "cwd" not in bounded_data(event=no_folder)


def test_a_command_shlex_cant_split_keeps_its_text_unless_the_redactor_finds_a_credential():
    heredoc = "uv run python - <<'EOF'\n# Check the parser's output\nimport app\nEOF"
    kept = map_observation(observation("PostToolUse", tool_name="Bash", tool_use_id="h1", tool_input={
        "command": heredoc}, tool_response={"stdout": "ok"}), turn_index=1).event
    assert kept.data.input == {"command": heredoc} and json.loads(kept.data.output) == {"stdout": "ok"}
    hidden = map_observation(observation("PostToolUse", tool_name="Bash", tool_use_id="h2", tool_input={
        "command": "PASSWORD=example-fixture-value echo it's done"}, tool_response={"stdout": "ok"}), turn_index=1).event
    assert (hidden.data.input, hidden.data.output) == ({"command": "[redacted]"}, "[redacted]")


@pytest.mark.parametrize(("command", "hidden"), [
    *((command, True) for command in NESTED_CREDENTIALS.values()),
    ("curl https://api.example", False),
], ids=[*NESTED_CREDENTIALS.keys(), "plain_curl"])
def test_a_credential_in_a_nested_script_is_omitted_however_its_program_is_quoted(command, hidden):
    event = map_observation(observation("PostToolUse", tool_name="Bash", tool_use_id="n1", tool_input={
        "command": command}, tool_response={"stdout": "ok"}), turn_index=1).event
    assert event.data.input == {"command": REDACTED if hidden else command}
    assert "hunter2" not in event.model_dump_json()


@pytest.mark.parametrize("kind", ["PostToolUse", "PostToolUseFailure"])
def test_private_command_and_its_echo_are_omitted_from_tool_history(kind):
    marker = "example-fixture-value"
    result = {"tool_response": marker} if kind == "PostToolUse" else {"error": marker}
    hook = observation(kind, tool_name="Bash", tool_use_id="private-command",
                       tool_input={"command": f"redis-cli -a {marker} PING"}, **result)
    event = map_observation(hook, turn_index=1).event
    assert event.data.input == {"command": "[redacted]"}
    assert event.data.output == "[redacted]"
    assert marker not in event.model_dump_json()


def test_structured_and_failed_ordinary_tools_keep_their_result():
    fields = {"tool_use_id": "r", "tool_name": "Read", "tool_input": {"path": "file"}}
    success = map_observation(observation("PostToolUse", **fields, tool_response={"text": "Grüße"}), turn_index=1).event
    assert json.loads(success.data.output) == {"text": "Grüße"}
    failure = map_observation(observation("PostToolUseFailure", **fields, error="missing file"), turn_index=1).event
    assert (failure.data.success, failure.data.output, failure.source_event_id) == (False, "missing file", "r")


def test_native_question_stores_each_answer_length_even_if_answers_reappear_in_option_or_annotation_text():
    answers = {"First?": "Green🟢", "Second?": "teal, indigo"}
    hook = observation(
        "PostToolUse", tool_name="AskUserQuestion", tool_use_id="ask",
        tool_input={"answers": answers, "questions": [{"options": [{"label": answers["First?"]}]}]},
        tool_response={"answers": answers, "annotations": {"free_text": answers["Second?"]}},
    )
    event = map_observation(hook, turn_index=1).event
    counts = {"answer_chars": [6, 12]}
    assert event.data.input == counts and json.loads(event.data.output) == counts
    assert all(answer not in event.model_dump_json() for answer in answers.values())


@pytest.mark.parametrize("encoding", ["direct", "content", "blocks", "structured", "json"])
def test_cowork_question_counts_the_answer_in_an_mcp_result(encoding):
    answer = "A🟢é"
    result = {"answer": answer, "answered_in": "inbox"}
    block = {"type": "text", "text": json.dumps(result)}
    forms = {
        "direct": result, "content": {"content": [block]}, "blocks": [block],
        "structured": {"structuredContent": result, "content": [block]}, "json": json.dumps(result),
    }
    hook = observation(
        "PostToolUse", tool_name="mcp__cowork__ask_user", tool_use_id="q", tool_input={"options": [answer]},
        tool_response=forms[encoding],
    )
    event = map_observation(hook, turn_index=1).event
    assert event.data.input == {"answer_chars": []}
    assert json.loads(event.data.output) == {"answer_chars": [3]}
    assert answer not in event.model_dump_json()


@pytest.mark.parametrize("tool", ["AskUserQuestion", "mcp__cowork__ask_user"])
@pytest.mark.parametrize("success", [True, False])
def test_free_form_response_or_failure_cannot_echo_an_answer(tool, success):
    answer = "SENSITIVE-ANSWER"
    fields = {"tool_name": tool, "tool_use_id": "q", "tool_input": {"answer": answer}}
    echo = f"Diagnostic includes {answer} and another private string"
    hook = (observation("PostToolUse", **fields, tool_response=echo) if success
            else observation("PostToolUseFailure", **fields, error=echo))
    event = map_observation(hook, turn_index=2).event
    assert event.data.success == success
    assert json.loads(event.data.output) == event.data.input == {"answer_chars": [len(answer)]}
    assert "private string" not in event.model_dump_json() and answer not in event.model_dump_json()


def test_a_structured_response_the_mapping_cuts_carries_its_cut_for_the_append():
    """150 file names keep 100 in JSON well under 8 KiB, so the append's own bounds see no cut."""
    names = [f"file-{index}.txt" for index in range(150)]
    hook = observation("PostToolUse", tool_use_id="g", tool_name="Glob", tool_input={"pattern": "*.txt"},
                       tool_response={"filenames": names})

    mapped = map_observation(hook, turn_index=1)

    assert json.loads(mapped.event.data.output) == {"filenames": names[:100]}
    assert mapped.cut_fields == {"output"}
    assert len(mapped.event.data.output.encode()) < 8192


@pytest.mark.parametrize("response", [
    {"filenames": ["a.txt", "b.txt"]},
    # Redaction alone is no cut.
    {"token": "sk-live", "text": "Authorization: Bearer sk-test-123"},
    # The append cuts a text response itself.
    "plain text " * 2_000,
], ids=["small", "redacted", "text"])
def test_a_response_the_mapping_keeps_whole_carries_no_cut(response):
    hook = observation("PostToolUse", tool_use_id="g", tool_name="Read", tool_input={"path": "file"},
                       tool_response=response)

    assert map_observation(hook, turn_index=1).cut_fields == frozenset()
