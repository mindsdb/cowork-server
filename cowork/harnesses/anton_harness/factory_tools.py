"""Confirm direct GitHub and Linear writes from Anton work-item chats."""

from dataclasses import replace

from anton.core.mcp.access import allowed_for_mode
from anton.core.mcp.names import parse_namespaced_tool_name
from anton.core.tools.registry import ToolOutcome
from anton.core.tools.tool_defs import ToolDef
from anton.core.utils.scratchpad import ask_approval_card


def _confirmed_tool(*, tool: ToolDef, action: str, connection: str) -> ToolDef:
    async def confirm(session, tc_input):
        # Only identifiers belong on the card. A tool's body can contain private text.
        identifiers = []
        for field in ("owner", "repo", "repository", "id", "issueId", "issue_number", "pullNumber", "path"):
            value = (tc_input or {}).get(field)
            if isinstance(value, (str, int)) and value != "":
                identifiers.append(f"{field}={str(value)[:120]}")
        target = ", ".join(identifiers)
        summary = f"{action} on {connection}" + (f" ({target})" if target else "")
        refusal = await ask_approval_card(
            session, f"Allow {summary}?",
            approve_detail="Send this write once", cancel_detail="Skip this write",
            summary=summary, log_label="Factory connector write",
        )
        if refusal is not None:
            return ToolOutcome(content="The write was not approved.", ok=False, reason="write_not_approved")
        return await tool.handler(session, tc_input)

    return replace(tool, handler=confirm)


def confirm_connector_writes(*, tools: list[ToolDef]) -> list[ToolDef]:
    confirmed = []
    for tool in tools:
        parts = parse_namespaced_tool_name(name=tool.name)
        if parts and parts.engine in {"github", "linear"} and not allowed_for_mode(parts.engine, parts.tool_name, "read"):
            tool = _confirmed_tool(tool=tool, action=parts.tool_name, connection=parts.connection_name or parts.engine)
        confirmed.append(tool)
    return confirmed
