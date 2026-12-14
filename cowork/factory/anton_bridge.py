"""Cowork's Factory tools, built into an Anton agent's harness.

An Anton agent runs inside this process and holds no ``mcp`` token, so it
reaches Cowork's tools as built-in Anton tools instead of over MCP. Each tool
in ``cowork.factory.mcp_tools.TOOLS`` that the agent's scope allows becomes an
Anton ``ToolDef`` with the tool's own name, description and input schema, and
its handler answers through ``Tool.answer``, the same validation, handler and
refusals as the MCP call. A tool added to the registry reaches Anton on the
agent's next turn, since the harness builds the list each turn.

The caller is always the chat the harness runs: its conversation id is the
agent's session id. The turn's tools act under the launch the turn's observer
read at its start (``anton_events.turn_launch``), the same launch its records
name, and each call checks that the launch is still active and the same one, as
an MCP call's token pins its launch (``caller_for``), so a launch that ended or
was replaced since the turn began answers ``unknown_session``. Nothing in a
call's arguments names the caller, and each input model refuses a field it
doesn't declare. A chat with no Factory launch,
as every chat started in Cowork's composer is, gets no tool.

A call that fails with anything but a refusal answers the fixed
``internal_error`` and logs its traceback, as an MCP call answers a fixed HTTP
500, so the agent never reads the exception's own text.
"""

import logging
from collections.abc import Awaitable, Callable
from functools import partial
from typing import Any

from anton.core.tools.registry import ToolOutcome
from anton.core.tools.tool_defs import ToolDef

from cowork.capability_tokens import SessionScope
from cowork.common.logger import log_context
from cowork.factory import mcp_tools
from cowork.factory.anton_events import read_anton_launch
from cowork.factory.mcp_tools import Tool, caller_for
from cowork.factory.write_path import read_transaction

logger = logging.getLogger(__name__)

#: Tools an Anton agent never gets, whatever the registry offers it: it asks
#: the user with Anton's own ``ask_user``, and ``permission_request`` answers a
#: Codex tab's hook alone. ``permission_request`` lives in
#: ``cowork.factory.mcp_bridge``, not in ``mcp_tools.TOOLS``, so naming it here
#: guards a registry that gains it.
LEFT_OUT = frozenset({"ask_user", "permission_request"})

#: What the agent reads when a tool fails with anything but a refusal.
INTERNAL_ERROR = "internal_error"

#: The prompt line that sends an Anton Factory agent's reports to the Library.
#: Anton's own artifact rules send a new report, dashboard or app to its
#: artifact tools, so the line leaves a file the user asks for to those rules.
LIBRARY_REPORT_LINE = (
    "You are a Factory agent: save each report or set of findings as a Library page with `library_write`, "
    "not as an artifact. When the user asks for a file, such as a PDF, a CSV, an HTML report, a dashboard, "
    "a chart or an app, make it with your artifact tools as your artifact rules say."
)


def agent_scope(*, db_uri: str, session_id: str) -> SessionScope | None:
    """The scope of the Anton agent whose chat is ``session_id``, from its active
    launch and session record; None for any other chat."""
    with read_transaction(db_uri=db_uri) as db:
        launch = read_anton_launch(db=db, db_uri=db_uri, session_id=session_id)
    return None if launch is None else launch.tool_scope


def _handler(*, tool: Tool, scope: SessionScope, session_id: str) -> Callable[[Any, dict], Awaitable[ToolOutcome]]:
    async def handle(_session: Any, tc_input: dict) -> ToolOutcome:
        try:
            answer = await tool.answer(
                caller=partial(caller_for, session_id=session_id, scope=scope), arguments=tc_input,
            )
        except Exception:
            # A cancel is no Exception, so a Stop still ends the call.
            logger.exception("Factory tool %s failed for an Anton agent", tool.name, extra={
                "event": "operation_failed", "operation": "anton_tool_call", "tool": tool.name,
                **log_context(conversation_id=session_id),
            })
            return ToolOutcome(content=INTERNAL_ERROR, ok=False)
        return ToolOutcome(content=answer.text, ok=not answer.is_error)

    return handle


def agent_tools(*, scope: SessionScope | None, session_id: str) -> list[ToolDef]:
    """The Anton tools of the agent ``scope`` describes, whose chat is ``session_id``;
    none for a chat with no Factory launch."""
    if scope is None:
        return []
    # Read at call time, so a tool the registry gains reaches the next turn.
    return [
        ToolDef(name=tool.name, description=tool.description, input_schema=tool.input_model.model_json_schema(),
                handler=_handler(tool=tool, scope=scope, session_id=session_id))
        for tool in mcp_tools.TOOLS.values()
        if tool.name not in LEFT_OUT and tool.allows(scope)
    ]


def agent_prompt(*, scope: SessionScope | None) -> str:
    """The prompt line for an Anton agent on a work item or a Cowork project's
    coordinator, on a line of its own; empty for any other chat."""
    if scope is None or not (scope.work_item_id or scope.flow_agent == "coordinator"):
        return ""
    return "\n" + LIBRARY_REPORT_LINE + "\n"
