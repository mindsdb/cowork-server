"""Cowork's Factory tools, built into an Anton agent's harness.

An Anton agent runs inside this process and holds no ``mcp`` token, so it
reaches Cowork's tools as built-in Anton tools instead of over MCP. Each tool
in ``cowork.factory.mcp_tools.TOOLS`` that the agent's scope allows becomes an
Anton ``ToolDef`` with the tool's own name, description and input schema, and
its handler answers through ``Tool.answer``, the same validation, handler and
refusals as the MCP call. A tool added to the registry reaches Anton on the
agent's next turn, since the harness builds the list each turn.

The caller is always the chat the harness runs: its conversation id is the
agent's session id, and every call reads the chat's active launch again
(``read_anton_launch``) and checks it as an MCP call's token is checked
(``caller_for``). Nothing in a call's arguments names the caller, and each
input model refuses a field it doesn't declare. A chat with no Factory launch,
as every chat started in Cowork's composer is, gets no tool.
"""

from functools import partial
from typing import Any

from anton.core.tools.registry import ToolOutcome
from anton.core.tools.tool_defs import ToolDef

from cowork.capability_tokens import SessionScope
from cowork.factory import mcp_tools
from cowork.factory.anton_events import read_anton_launch
from cowork.factory.mcp_tools import Caller, Tool, ToolRefusal, caller_for
from cowork.factory.write_path import read_transaction

#: Registry tools an Anton agent never gets: it asks the user with Anton's own
#: ``ask_user``, and ``permission_request`` answers a Codex tab's hook alone.
LEFT_OUT = frozenset({"ask_user", "permission_request"})

#: The prompt line that sends an Anton Factory agent's reports to the Library.
#: Anton's own prompt tells it to start every output with ``create_artifact``,
#: so the line keeps that tool for files.
LIBRARY_REPORT_LINE = (
    "You are a Factory agent: write each report or set of findings as a Library page with `library_write`, "
    "never as an artifact. Keep `create_artifact` for files such as a CSV, a dashboard or an app."
)


def agent_scope(*, db_uri: str, session_id: str) -> SessionScope | None:
    """The scope of the Anton agent whose chat is ``session_id``, from its active
    launch and session record; None for any other chat."""
    with read_transaction(db_uri=db_uri) as db:
        launch = read_anton_launch(db=db, session_id=session_id)
    if launch is None:
        return None
    return SessionScope(
        db_uri=db_uri, user_id=launch.scope.user_id, project_id=launch.scope.project_id,
        work_item_id=launch.scope.work_item_id, harness="anton", flow_agent=launch.flow_agent,
        launch_mode=launch.launch_mode, launch_seq=launch.launch_seq,
    )


def _caller(*, db_uri: str, session_id: str) -> Caller:
    """The chat's agent as the caller, read again at each call, so a launch that
    ended or was replaced since the turn began answers ``unknown_session``."""
    scope = agent_scope(db_uri=db_uri, session_id=session_id)
    if scope is None:
        raise ToolRefusal("unknown_session")
    return caller_for(session_id=session_id, scope=scope)


def _handler(tool: Tool, *, db_uri: str, session_id: str):
    async def handle(_session: Any, tc_input: dict) -> ToolOutcome:
        answer = await tool.answer(caller=partial(_caller, db_uri=db_uri, session_id=session_id), arguments=tc_input)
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
                handler=_handler(tool, db_uri=scope.db_uri, session_id=session_id))
        for tool in mcp_tools.TOOLS.values()
        if tool.name not in LEFT_OUT and tool.allows(scope)
    ]


def agent_prompt(scope: SessionScope | None) -> str:
    """The prompt line for an Anton agent on a work item or a Cowork project's
    coordinator; empty for any other chat."""
    if scope is None or not (scope.work_item_id or scope.flow_agent == "coordinator"):
        return ""
    return "\n" + LIBRARY_REPORT_LINE
