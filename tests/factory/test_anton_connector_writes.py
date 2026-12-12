"""A direct connector write from Factory needs approval for that invocation."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from anton.core.interaction.elicit import ApprovalRequest, AskAnswer
from anton.core.tools.tool_defs import ToolDef

from cowork.harnesses.anton_harness.factory_tools import confirm_connector_writes


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["github__issue_write", "linear__team__save_issue"])
async def test_only_an_explicit_approval_sends_a_write(name):
    handler = AsyncMock(return_value="receipt")
    original = ToolDef(name=name, description="Update an issue", input_schema={}, handler=handler)
    tool, = confirm_connector_writes(tools=[original])
    elicitor = SimpleNamespace(
        supported_kinds=("choice",), begin=AsyncMock(), ask=AsyncMock(), end=AsyncMock(),
    )
    session = SimpleNamespace(elicitor=elicitor, emitter=object(), emit=AsyncMock(), answer_wait_s=0)
    payload = {"id": "TEST-1", "body": "private draft"}
    for answer in (AskAnswer("cancelled"), AskAnswer("timeout"), AskAnswer("answered", text="yes"),
                   AskAnswer("answered", ("cancel",))):
        elicitor.ask.return_value = answer
        outcome = await tool.handler(session, payload)
        assert not outcome.ok
        handler.assert_not_awaited()
    elicitor.ask.return_value = AskAnswer("answered", ("approve",))
    assert await tool.handler(session, payload) == "receipt"
    handler.assert_awaited_once_with(session, payload)
    assert elicitor.begin.await_count == 5
    cards = [call.args for call in elicitor.begin.await_args_list]
    assert len({question_id for question_id, _ in cards}) == 5
    for question_id, card in cards:
        assert question_id.startswith("write:") and isinstance(card, ApprovalRequest)
        assert "TEST-1" in card.prompt and "private draft" not in card.prompt
        assert name.split("__")[-1] in card.summary and "private draft" not in card.summary

    # An ordinary chat can still use the original definition from discovery.
    assert original.handler is handler
    assert await original.handler(session, payload) == "receipt"
    assert elicitor.begin.await_count == 5


@pytest.mark.asyncio
async def test_unknown_write_without_a_window_is_denied_and_reads_pass_through():
    handler = AsyncMock()
    tools = [ToolDef(name=name, description="", input_schema={}, handler=handler) for name in (
        "github__future_tool", "github__list_issues", "linear__team__get_issue", "web_fetch",
    )]
    wrapped = confirm_connector_writes(tools=tools)
    outcome = await wrapped[0].handler(SimpleNamespace(elicitor=None), {})
    assert not outcome.ok
    handler.assert_not_awaited()
    assert all(left is right for left, right in zip(tools[1:], wrapped[1:]))
