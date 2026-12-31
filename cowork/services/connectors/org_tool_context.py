"""The MCP tools a member's connections would send in org mode, read with the member's own credential.

An org turn runs in a pod, so there is no local vault to read: auth lists the
connections, gives each built-in app's token and holds the custom servers'
switched-on definitions. A token lives in memory for the one request.
"""
from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable

from fastapi import HTTPException, Request

from cowork.common.settings.app_settings import OAuthSettings, TurnQueueSettings
from cowork.services.connectors.app_held import MCP_METHOD
from cowork.services.connectors.custom_mcp import CUSTOM_MCP_ENGINE, is_connection_id
from cowork.services.connectors.oauth import auth_proxy

_log = logging.getLogger("cowork.connectors.org_tool_context")

#: anton's ``describe_mcp_tool_context_async``.
Describe = Callable[[object, list[dict]], Awaitable[list[dict]]]
Hidden = frozenset[tuple[str, str]]


class _TokenUnavailable(Exception):
    """auth gave no token for this connection."""


class _MemberVault:
    """The reads anton's MCP discovery makes of a vault, over tokens already fetched.

    A connection with no token raises: anton then reports it alone as
    unavailable, and leaves it out when it decides the other tools' names.
    """

    def __init__(self, tokens: dict[tuple[str, str], dict | None]) -> None:
        self._tokens = tokens

    def load(self, engine: str, name: str) -> dict:
        """The connection's fields, its token included. Raises ``_TokenUnavailable``."""
        fields = self._tokens[(engine, name)]
        if fields is None:
            raise _TokenUnavailable
        return fields

    def read_record(self, engine: str, name: str) -> dict:
        """The connection's record as anton reads it. Raises ``_TokenUnavailable``."""
        return {"engine": engine, "name": name, "fields": self.load(engine, name)}


async def member_tool_context(request: Request, hidden: Hidden, describe: Describe) -> list[dict]:
    """The rows of the member's built-in MCP apps, then of their custom servers, without the ``hidden`` ones.

    Raises ``HTTPException`` when auth cannot list the built-in connections.
    """
    built_in, custom = await asyncio.gather(
        _built_in_rows(request, hidden, describe), _custom_rows(request, hidden),
    )
    return built_in + custom


async def _built_in_rows(request: Request, hidden: Hidden, describe: Describe) -> list[dict]:
    """List each connected built-in MCP app live; one that needs a reconnect is not in the turn, so not here."""
    catalogue = await auth_proxy.proxy_catalogue(request, OAuthSettings())
    connections = [
        {"engine": c["engine"], "name": c["name"]}
        for item in catalogue.get("items", [])
        for c in item.get("connections", [])
        if c.get("method") == MCP_METHOD
        and c.get("status") != "needs_reconnect"
        and (c["engine"], c["name"]) not in hidden
    ]
    if not connections:
        return []
    tokens = await asyncio.gather(*(_token(c["engine"], c["name"], request) for c in connections))
    vault = _MemberVault({(c["engine"], c["name"]): token for c, token in zip(connections, tokens, strict=True)})
    return await describe(vault, connections)


async def _token(engine: str, name: str, request: Request) -> dict | None:
    """auth's token answer for one connection, or None, with a warning, when it gives none."""
    try:
        token = await auth_proxy.proxy_token(engine, request, OAuthSettings(), name=name)
    except HTTPException as exc:
        _log.warning("tool context: no token for a %s connection: auth answered %s", engine, exc.status_code)
        return None
    if not token.get("access_token"):
        _log.warning("tool context: auth's answer for a %s connection has no token", engine)
        return None
    return token


async def _custom_rows(request: Request, hidden: Hidden) -> list[dict]:
    """The member's custom servers with their switched-on tools, from one auth call and no call to a server.

    Empty, with a warning, when the listing fails or cannot be read, so the
    built-in rows stand whatever happens here.
    """
    if not TurnQueueSettings().custom_mcp_enabled:
        return []
    try:
        answer = await auth_proxy.proxy_custom_mcp(
            "GET", "/connections", request, OAuthSettings(), params={"definitions": "true"},
        )
    except HTTPException as exc:
        _log.warning("tool context: custom MCP servers left out: auth answered %s", exc.status_code)
        return []
    try:
        return [
            _custom_row(item) for item in answer["items"]
            if is_connection_id(item["name"]) and (CUSTOM_MCP_ENGINE, item["name"]) not in hidden
        ]
    except (ImportError, KeyError, TypeError, ValueError, RecursionError) as exc:
        # An auth without `definitions`, an anton without the builder, or a definition that does not parse.
        _log.warning("tool context: custom MCP servers left out: unreadable listing (%s)", type(exc).__name__)
        return []


def _custom_row(item: dict) -> dict:
    """One server's tools exactly as a cloud turn registers them, with their estimated sizes.

    Built by anton's own turn code. The gateway address, key and versions are
    placeholders: they only reach the call handlers, which never run here.
    """
    # Imported here: the package loads the pod's session code, and an older anton has no builder.
    from anton.cloud_turn.contract import (
        CUSTOM_MCP_PROTOCOL_VERSION,
        CustomMcpBlockV1,
        CustomMcpConnectionV1,
        CustomMcpToolV1,
    )
    from anton.cloud_turn.custom_mcp import build_custom_mcp_tools
    from anton.core.mcp.tool_context import estimate_tool_tokens
    from anton.core.tools.registry import ToolRegistry

    definitions = [json.loads(text) for text in item["definitions"]]
    for definition in definitions:
        # Refused here, where the caller handles it: text that is not UTF-8 would fail the whole answer later.
        "".join((definition["name"], definition["description"])).encode()
    connection = CustomMcpConnectionV1(
        connection_id=item["id"], name=item["name"], label=None, credential_version=1,
        tools=tuple(CustomMcpToolV1(d["name"], d["description"], d["input_schema"]) for d in definitions),
    )
    registry = ToolRegistry()
    for tool in build_custom_mcp_tools(
        CustomMcpBlockV1(CUSTOM_MCP_PROTOCOL_VERSION, (connection,)),
        gateway_base_url="", turn_key="", correlation_id="",
    ):
        registry.register_tool(tool)
    tools = [
        {"name": d["name"], "description": d["description"], "est_tokens": estimate_tool_tokens(d)}
        for d in registry.dump()
    ]
    return {
        "engine": CUSTOM_MCP_ENGINE, "name": item["name"], "tools": tools,
        "est_tokens": sum(tool["est_tokens"] for tool in tools), "error": None,
    }
