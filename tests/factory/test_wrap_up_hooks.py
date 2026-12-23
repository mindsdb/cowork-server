"""Stops on the production hook socket. A prompt of Stop's fixed text opens a turn with ``opened_by`` "wrap_up" only
while desktop main holds or used the grant to type it, and a Stop now that waits on a usage limit gets its key when
Claude Code goes on after the limit by itself."""

import sys
from uuid import uuid4

import pytest

from cowork.factory import events
from cowork.factory.contract import WRAP_UP_TEXT
from cowork.factory.event_stream import append_event
from cowork.factory.stop_commands import StopRequest, request_stops
from cowork.factory.tray_message import prompt_digest
from tests.factory.test_claude_hook_integration import launch, payload, post, register, rows
from tests.factory.test_factory_hooks_transport import sidecar  # noqa: F401  (fixture)

pytestmark = pytest.mark.skipif(sys.platform not in {"darwin", "linux"}, reason="Unix desktop socket")

#: The prompt Claude Code 2.1.355 sends itself when a usage limit resets.
CONTINUATION = ("Your claude.ai usage limit has reset. Continue the task you were working on when the limit was reached; "
                "do not repeat work that is already complete.")


def _stop_event(home, session_id, data) -> None:
    kind = events.StopRequested if isinstance(data, events.StopRequestedData) else events.StopUpdated
    scope = dict(user_id="owner", project_id="project", work_item_id="item", session_id=session_id, harness="claude_code")
    append_event(db_uri=home.db_uri, event=kind(**scope, source="sidecar", data=data))


def _openers(home, session_id) -> list[str]:
    return [data["opened_by"] for kind, _, data in rows(home=home, session_id=session_id) if kind == "turn.started"]


async def test_the_typed_wrap_up_text_opens_a_wrap_up_turn(sidecar, factory_home):
    session_id = str(uuid4())
    launch(home=factory_home, session_id=session_id, mode="own_login")
    async with sidecar() as server:
        await register(server=server, session_id=session_id)
        await post(server=server, hook=payload("SessionStart", source="startup"))
        await post(server=server, hook=payload("UserPromptSubmit", prompt="Run sleep 30"))
        _stop_event(factory_home, session_id, events.StopRequestedData(attempt_id="wrap", how="wrap_up"))
        await post(server=server, hook=payload("Stop", last_assistant_message="done"))
        for outcome in ("claimed", "authorized", "dispatched"):
            _stop_event(factory_home, session_id, events.StopUpdatedData(attempt_id="wrap", outcome=outcome))
        await post(server=server, hook=payload("UserPromptSubmit", prompt=WRAP_UP_TEXT))
        assert _openers(factory_home, session_id) == ["user", "wrap_up"]


async def test_the_same_text_typed_with_no_wrap_up_opens_a_user_turn(sidecar, factory_home):
    session_id = str(uuid4())
    launch(home=factory_home, session_id=session_id, mode="own_login")
    async with sidecar() as server:
        await register(server=server, session_id=session_id)
        await post(server=server, hook=payload("SessionStart", source="startup"))
        await post(server=server, hook=payload("UserPromptSubmit", prompt=WRAP_UP_TEXT))
        assert _openers(factory_home, session_id) == ["user"]


async def test_a_wrap_up_command_says_a_tab_dialog_came_since_the_prompt_and_lists_the_recent_prompts(sidecar, factory_home):
    """Desktop main reads both, as for a tray send, so the digit that answered a permission dialog in the tab, or the
    prompt the user sent, isn't taken for a draft in the box, which would stop the typing."""
    session_id = str(uuid4())
    launch(home=factory_home, session_id=session_id, mode="own_login")
    command = {"command": "python3 wait.py"}
    async with sidecar() as server:
        await register(server=server, session_id=session_id)
        await post(server=server, hook=payload("SessionStart", source="startup"))
        await post(server=server, hook=payload("UserPromptSubmit", prompt="Run the wait", prompt_id="p-1"))
        await post(server=server, hook=payload("PermissionRequest", prompt_id="p-1", tool_name="Bash", tool_input=command))
        await post(server=server, hook=payload("PostToolUse", prompt_id="p-1", tool_name="Bash", tool_use_id="tool-wait",
                                               tool_input=command, tool_response="42"))
        _stop_event(factory_home, session_id, events.StopRequestedData(attempt_id="wrap", how="wrap_up"))
        await post(server=server, hook=payload("Stop", prompt_id="p-1", last_assistant_message="done"))
    command, = request_stops(db_uri=factory_home.db_uri, owner="owner", ready_only=True).commands
    assert (command.how, command.asked_since_prompt) == ("wrap_up", True)
    assert [prompt.digest for prompt in command.recent_prompts] == [prompt_digest(text="Run the wait")]


@pytest.mark.parametrize("order", ["prompt first", "notice first"])
async def test_a_stop_now_at_a_usage_limit_gets_its_key_when_claude_code_goes_on_by_itself(sidecar, factory_home, order):
    session_id = str(uuid4())
    launch(home=factory_home, session_id=session_id, mode="own_login")
    prompt = payload("UserPromptSubmit", prompt=CONTINUATION, prompt_id="p-2")
    notice = payload("Notification", notification_type="quota_auto_resume_fired", message="Usage limit reset")
    async with sidecar() as server:
        await register(server=server, session_id=session_id)
        await post(server=server, hook=payload("SessionStart", source="startup"))
        await post(server=server, hook=payload("UserPromptSubmit", prompt="Run the wait", prompt_id="p-1"))
        await post(server=server, hook=payload("StopFailure", error="rate_limit", prompt_id="p-1"))
        stop = StopRequest(session_id=session_id)
        assert request_stops(db_uri=factory_home.db_uri, owner="owner", request=stop).commands == []
        for hook in (prompt, notice) if order == "prompt first" else (notice, prompt):
            await post(server=server, hook=hook)
    assert _openers(factory_home, session_id) == ["user", "user"]
    command, = request_stops(db_uri=factory_home.db_uri, owner="owner", ready_only=True).commands
    assert (command.how, command.turn_index) == ("now", 2)
