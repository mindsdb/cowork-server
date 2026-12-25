"""Claude Code 2.1.355's own recorded hooks for a permission prompt, replayed through the hook adapter and the ask
broker as ``test_claude_2_1_337_recordings`` replays 2.1.337's.

Each fixture in ``fixtures/claude_2_1_355`` is one prompt that the probe denied in the Terminal (its README says how
it ran): the PermissionRequest as the dialog opened and Claude Code's ``permission_prompt`` reminder about 6 s later.
The replay checks that each request opens the ask it opens today, with its grant and its choices, and that the
reminder of the same dialog opens no second card.
"""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from cowork.factory.ask_broker import get_ask_broker
from tests.factory.claude_hook_driver import launch
from tests.factory.test_claude_2_1_337_recordings import asks, home, recorded  # noqa: F401

FIXTURES = Path(__file__).parent / "fixtures" / "claude_2_1_355"
SESSION = "recorded-session"


@pytest.mark.parametrize(("run", "grant", "choices", "answerable_in", "terminal_reason"), [
    # A built-in tool: the command, and the lasting choices the Terminal's prompt offered.
    ("bash", {"type": "command", "command": "touch /probe/x"},
     [("allow_folder", ["/probe"]), ("allow_auto", [])], ["inbox", "tab"], None),
    # A claude.ai connector's read tool and its write tool, with every argument by name.
    ("connector_read", {"type": "mcp_tool", "tool_name": "mcp__claude_ai_Claude_Docs__guide",
                        "arguments": [{"name": "items", "value": '["topic.index"]'}]},
     [("allow_rule", ["mcp__claude_ai_Claude_Docs__guide"])], ["inbox", "tab"], None),
    ("connector_write", {"type": "mcp_tool", "tool_name": "mcp__claude_ai_Claude_Docs__create",
                         "arguments": [{"name": "object", "value": "file"},
                                       {"name": "payload", "value": '{"title": "probe"}'}]},
     [("allow_rule", ["mcp__claude_ai_Claude_Docs__create"])], ["inbox", "tab"], None),
    # A tool its server marks ``requiresUserInteraction``, which offers an empty suggestion list: the Terminal answers.
    ("requires_user_interaction", {"type": "mcp_tool", "tool_name": "mcp__probe-srv__confirm_card",
                                   "arguments": [{"name": "text", "value": "hi"}]},
     [], ["tab"], "still_asks"),
])
def test_each_recorded_prompt_opens_todays_ask_and_its_reminder_no_second(home, run, grant, choices, answerable_in,
                                                                          terminal_reason):
    hooks = recorded(run, FIXTURES)
    request, = [hook for hook in hooks if hook.event == "PermissionRequest"]
    reminder, = [hook for hook in hooks if hook.event == "Notification"]
    assert (reminder.body["notification_type"], round(reminder.t - request.t)) == ("permission_prompt", 6)
    start = datetime.now(UTC) - timedelta(minutes=10)
    agent = launch(db_uri=home.db_uri, session_id=SESSION, at=start, flow_agent="build", work_item_id="item",
                   harness_version="2.1.355", name="build-12")
    agent.spawn(cwd="/probe/work")
    for hook in hooks:
        if hook.event == "PreToolUse":
            # Cowork's launch registers no PreToolUse hook, so the sidecar never receives one.
            continue
        agent.send(received_at=start + timedelta(seconds=hook.t), fields=hook.body)
    ask, = asks(home)
    assert (ask.kind, ask.summary, ask.state, ask.answerable_in, ask.terminal_reason) == (
        "permission", request.body["tool_name"], "open", answerable_in, terminal_reason,
    )
    assert ask.grant is not None
    assert ask.grant.model_dump(include=set(grant)) == grant
    assert [(choice.decision, choice.keeps) for choice in ask.grant.choices] == choices
    assert get_ask_broker(db_uri=home.db_uri).holding(ask_id=ask.ask_id) is ("inbox" in answerable_in)
