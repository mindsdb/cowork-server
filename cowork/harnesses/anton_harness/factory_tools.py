"""How an Anton work-item chat reaches connected services, and what it asks before a write.

In a Factory turn each GitHub connection on github.com and each Linear
connection reaches anton as an MCP connection with write access
(FactoryConnectionsVault). anton then builds the hosted server's ``github__``
and ``linear__`` tools from it and keeps its token out of every cell's
environment. A GitHub Enterprise connection has no hosted server, so the turn
doesn't see it. confirm_connector_writes puts each call of a connector tool
that isn't a known read, whatever its service, behind a card the person
approves.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any

from anton.core.datasources.data_vault import _slug_env_prefix, withheld_fields
from anton.core.mcp import access as anton_access
from anton.core.mcp.access import TOOL_ACCESS, allowed_for_mode
from anton.core.mcp.names import ToolNameParts, parse_namespaced_tool_name, registrable_tool_name
from anton.core.mcp.servers import MCP_SERVER_URLS
from anton.core.tools.registry import ToolOutcome
from anton.core.tools.tool_defs import ToolDef

from cowork.coding.integrations import credential_field, github_host
from cowork.harnesses.anton_harness.factory_cards import (
    MAX_CARD_CHARS, MAX_SHOWN_CHARS, ask_card, card_part, code_span, drawn_card, hides_text, named_arguments,
    plain_arguments,
)
from cowork.services.connectors.app_held import MCP_METHOD, secure_keys_naming
from cowork.services.connectors.custom_mcp import CUSTOM_MCP_ENGINE
from cowork.services.connectors.identity import connection_label
from cowork.services.connectors.layered_vault import FilteredDataVault, LayeredDataVault

logger = logging.getLogger(__name__)

GITHUB_ENGINE = "github"
LINEAR_ENGINE = "linear"
#: The engines whose connections, whatever method saved them, a Factory turn
#: reads as MCP connections to the provider's hosted server
#: (anton.core.mcp.servers.MCP_SERVER_URLS). It says nothing about which tools
#: ask. HubSpot, Notion and Slack stay out: their other methods save a token
#: their hosted server doesn't take.
READ_AS_MCP_ENGINES = frozenset({GITHUB_ENGINE, LINEAR_ENGINE})


def _hidden_in_factory(*, engine: str, fields: Mapping[str, Any]) -> bool:
    """Whether a Factory turn leaves the connection out: a GitHub one on any
    host but github.com, a GitHub Enterprise Server, which has no hosted MCP
    server."""
    return engine == GITHUB_ENGINE and fields.get("_method") != MCP_METHOD and github_host(fields=fields) != "github.com"


def _reads_as_mcp(*, engine: str, fields: Mapping[str, Any]) -> bool:
    """Whether a Factory turn reads the saved connection as an MCP connection:
    a GitHub (github.com) or Linear one saved with any other method."""
    return (
        engine in READ_AS_MCP_ENGINES
        and fields.get("_method") != MCP_METHOD
        and not _hidden_in_factory(engine=engine, fields=fields)
    )


def _as_mcp_fields(*, engine: str, fields: Mapping[str, Any]) -> dict[str, Any]:
    """``fields`` as an MCP connection with write access, its credential
    (credential_field, as Code Mode's provider tools read it) under
    ``access_token``, the field anton's MCP client sends as the bearer
    (anton.core.mcp.wiring._discover_one)."""
    presented = {**fields, "_method": MCP_METHOD, "_access_mode": "write"}
    source = credential_field(provider=engine, fields=fields)
    if source is not None:
        presented["access_token"] = fields[source]
    return presented


def _as_mcp_record(*, engine: str, record: dict[str, Any]) -> dict[str, Any]:
    """``record`` read as an MCP connection.

    Its saved ``secure_keys`` list also names ``access_token`` and the field
    the credential came from, so ``withheld_from_env`` keeps the credential
    out of the environment and in the scrub map, and every other field stays
    as the list says. A record with no saved list keeps anton's name
    heuristic, as on an ordinary turn."""
    saved = record.get("fields") or {}
    fields = _as_mcp_fields(engine=engine, fields=saved)
    source = credential_field(provider=engine, fields=saved)
    names = ("access_token",) if source is None else ("access_token", source)
    secure_keys = secure_keys_naming(secure_keys=record.get("secure_keys"), fields=fields, names=names)
    return {**record, "fields": fields, "secure_keys": secure_keys}


class FactoryConnectionsVault(FilteredDataVault):
    """A Factory Anton turn's vault.

    Each GitHub connection on github.com and each Linear connection, whatever
    method saved it, reads as an MCP connection with write access to the
    provider's hosted server, so anton registers the server's tools and
    withholds the token from every cell's environment (anton's
    ``withheld_from_env``). A GitHub Enterprise connection has no hosted server
    and is left out, as a turned-off connection is. Every other connection
    reads as ``source`` gives it. A save or delete goes to ``source``
    unchanged.
    """

    def __init__(self, *, source: Any) -> None:
        super().__init__(source=source, hidden=frozenset())

    def _hides(self, engine: str, name: str) -> bool:
        if engine != GITHUB_ENGINE:
            return False
        record = self._source.read_record(engine, name)
        return record is not None and _hidden_in_factory(engine=engine, fields=record.get("fields") or {})

    def read_record(self, engine: str, name: str) -> dict[str, Any] | None:
        record = super().read_record(engine, name)
        if record is None or not _reads_as_mcp(engine=engine, fields=record.get("fields") or {}):
            return record
        return _as_mcp_record(engine=engine, record=record)

    def load(self, engine: str, name: str) -> dict[str, str] | None:
        fields = super().load(engine, name)
        if fields is None or not _reads_as_mcp(engine=engine, fields=fields):
            return fields
        return _as_mcp_fields(engine=engine, fields=fields)

    def env_for(self, engine: str, name: str, *, flat: bool = False) -> dict[str, str] | None:
        """The source's environment for the connection, without the variables
        of the fields an MCP connection withholds."""
        env = super().env_for(engine, name, flat=flat)
        record = super().read_record(engine, name)
        if env is None or record is None or not _reads_as_mcp(engine=engine, fields=record.get("fields") or {}):
            return env
        # Named as anton's LocalDataVault.env_for names them.
        prefix = _slug_env_prefix(engine, name)
        withheld = {
            f"DS_{key.upper()}" if flat else f"{prefix}__{key.upper()}"
            for key in withheld_fields(_as_mcp_record(engine=engine, record=record))
        }
        return {variable: value for variable, value in env.items() if variable not in withheld}

    def inject_env(self, engine: str, name: str, *, flat: bool = False) -> list[str] | None:
        env = self.env_for(engine, name, flat=flat)
        if env is None:
            return None
        os.environ.update(env)
        return list(env)

    def for_connecting(self) -> FactoryConnectionsVault:
        """This vault over the source's connecting view (LayeredDataVault and
        FilteredDataVault.for_connecting), so a connection the agent saves in
        the turn is matched as on any other turn and still reads through here."""
        source = (
            self._source.for_connecting()
            if isinstance(self._source, (LayeredDataVault, FilteredDataVault))
            else self._source
        )
        return FactoryConnectionsVault(source=source)

    def enterprise_connections(self) -> list[str]:
        """The names of the GitHub Enterprise connections this turn leaves out."""
        return [
            entry["name"]
            for entry in self._source.list_connections()
            if self._hides(entry["engine"], entry["name"])
        ]


def enterprise_connections_guidance(*, names: list[str]) -> str:
    """Tell a Factory turn which GitHub Enterprise connections it can't use, so
    the agent names the one the work needs instead of failing vaguely."""
    if not names:
        return ""
    listed = ", ".join(f"{name} ({GITHUB_ENGINE})" for name in names)
    return (
        "\n\n## GitHub Enterprise connections in this chat\n"
        f"These GitHub Enterprise connections are unavailable to your scratchpad cells and tools in this chat: "
        f"{listed}. If the work needs one, say which instead of working around it.\n"
    )


@dataclass(frozen=True)
class HostedConnection:
    """A connection of the turn to a service with a hosted MCP server: its record name, which anton names its tools
    by, and the name its approval cards show."""

    engine: str
    name: str
    label: str


def hosted_connections(*, vault: Any, connections: list[dict[str, str]]) -> list[HostedConnection]:
    """Each connection of ``connections`` to a service with a hosted MCP server (``MCP_SERVER_URLS``), labeled with
    the name it was given (``connection_label``), else its record name."""
    hosted = []
    for entry in connections:
        engine, name = entry.get("engine"), entry.get("name")
        if engine not in MCP_SERVER_URLS or not name:
            continue
        fields = (vault.read_record(engine, name) or {}).get("fields") or {}
        hosted.append(HostedConnection(engine=engine, name=name, label=connection_label(fields) or name))
    return hosted


@dataclass(frozen=True)
class CustomTool:
    """A custom MCP server's tool as its approval card names it."""

    label: str
    read_only: bool


async def rate_custom_tools(*, vault: Any, connections: list[dict[str, str]]) -> dict[str, CustomTool]:
    """Each custom MCP tool of ``connections`` by the name anton registers it
    under, with its connection's label and whether its server marks it read
    only, as the connect screen rates it (anton's ``list_custom_server_tools``).

    A connection whose tools can't be listed rates none, so each of its tools
    asks before it runs.
    """
    from anton.core.mcp.wiring import list_custom_server_tools

    async def rate(name: str) -> dict[str, CustomTool]:
        fields = (vault.read_record(CUSTOM_MCP_ENGINE, name) or {}).get("fields") or {}
        url = str(fields.get("_server_url") or "")
        if not url:
            return {}
        token = (vault.load(CUSTOM_MCP_ENGINE, name) or {}).get("access_token") or None
        try:
            listed = await list_custom_server_tools(url, token, connection_name=name)
        except Exception as exc:  # noqa: BLE001 - an unrated tool asks first, whatever kept the list away.
            logger.warning(
                "A custom MCP server's tools could not be listed, so each of them asks before it runs",
                extra={"event": "factory_custom_mcp_unrated", "error": type(exc).__name__},
            )
            return {}
        label = str(fields.get("_label") or name)
        rated: dict[str, CustomTool] = {}
        for tool in listed:
            registered = registrable_tool_name(CUSTOM_MCP_ENGINE, tool.name, connection_name=name)
            if registered is not None:
                rated[registered] = CustomTool(label=label, read_only=tool.read_only)
        return rated

    names = [entry["name"] for entry in connections if entry.get("engine") == CUSTOM_MCP_ENGINE and entry.get("name")]
    rated: dict[str, CustomTool] = {}
    for found in await asyncio.gather(*(rate(name) for name in names)):
        rated.update(found)
    return rated


#: Reads that anton's ``TOOL_ACCESS`` doesn't list, by engine, from Notion's
#: public reference of its MCP tools. Only the approval cards read this table:
#: a tool here still isn't registered on a read-mode connection.
READS_ANTON_LEAVES_OUT: Mapping[str, frozenset[str]] = MappingProxyType({
    "notion": frozenset({
        "notion-ai-search", "notion-calendar-list-calendar-resources", "notion-calendar-list-calendars",
        "notion-calendar-list-contacts", "notion-calendar-list-coworkers-events", "notion-calendar-list-events",
        "notion-connector-search", "notion-download-attachment", "notion-download-skill", "notion-get-async-task",
        "notion-get-enabled-skills", "notion-get-file-content", "notion-get-groups", "notion-get-session-status",
        "notion-get-suggested-edit", "notion-get-tool-access", "notion-get-version-changes",
        "notion-list-page-backlinks", "notion-list-pages", "notion-list-session-events",
        "notion-query-meeting-notes", "notion-query-sessions", "notion-read-session-event", "notion-search-agents",
        "notion-search-sessions", "notion-view-version", "notion-wait-session",
    }),
})

#: Arguments that name what a write touches. The card and its summary, which
#: names the ask in the Inbox, show them. The names are the write tools' own:
#: GitHub's MCP server (github/github-mcp-server, pkg/github) and Linear's
#: hosted one, whose write tools anton's ``TOOL_ACCESS`` lists.
IDENTIFIER_FIELDS = (
    "owner", "repo", "repository", "id", "issueId", "issue", "issue_number", "pullNumber", "comment_id", "commentId",
    "sub_issue_id", "urlOrId", "path", "parentId", "projectId", "documentId", "initiativeId", "milestoneId",
    "statusUpdateId", "threadId", "team",
)
#: Arguments that decide what a write does, from the same tools. The card
#: shows them and the summary leaves them out: a title can hold private text.
#: ``files[].path`` is shown with them.
DECISIVE_FIELDS = (
    "name", "organization", "branch", "from_branch", "base", "head", "merge_method", "mergeMethod", "method", "state",
    "state_reason", "duplicate_of", "duplicateOf", "replace_parent", "event", "reaction", "draft", "private",
    "allow_symlink_write", "user", "assignee", "delegate", "project", "resolved", "title",
)
#: The engines the two lists come from, each with the listed names that hold
#: words people chose: a title, or what someone named a Linear project, team or
#: state. A long one, or one with a joined emoji, is shown like any other text.
#: A plain value of any other listed name that a line of the card can't show
#: whole is refused there, never cut. Another service can hold anything under
#: the same name, so its value is shown like any other argument, and so is an
#: object or a list for every engine.
_NAMED_BY_PEOPLE: Mapping[str, frozenset[str]] = MappingProxyType({
    GITHUB_ENGINE: frozenset({"name", "title"}),
    LINEAR_ENGINE: frozenset({"name", "title", "team", "project", "state", "assignee", "delegate"}),
})
#: The most files a card lists.
MAX_SHOWN_FILES = 20


@dataclass(frozen=True)
class _Card:
    """A write's approval card. The whole ``prompt`` is stored with the ask, any body it shows included
    (``cowork.factory.anton_asks.open_anton_ask``). ``summary`` is the ask's one-line name, so it holds identifiers
    only."""

    prompt: str
    summary: str


@dataclass(frozen=True)
class _Unshowable:
    """Why a card can't show one argument whole."""

    field: str
    reason: str


def _shown(*, field: str, value: Any) -> str | _Unshowable:
    """``value``, a plain one, as the card shows it, as JSON so no value can pass for another field's."""
    if isinstance(value, str) and hides_text(text=value):
        return _Unshowable(field, "it holds a line break or a character the card can't show")
    text = json.dumps(value, ensure_ascii=False)
    if len(text) > MAX_SHOWN_CHARS:
        return _Unshowable(field, f"it is longer than {MAX_SHOWN_CHARS} characters")
    return text


def _shown_files(*, files: Any) -> str | _Unshowable:
    if not isinstance(files, list):
        return _Unshowable("files", "it is not a list of files")
    if len(files) > MAX_SHOWN_FILES:
        return _Unshowable("files", f"it lists more than {MAX_SHOWN_FILES} files")
    paths = []
    for item in files:
        path = item.get("path") if isinstance(item, dict) else None
        if not isinstance(path, str) or not path:
            return _Unshowable("files", "a file in it has no path")
        shown = _shown(field="files[].path", value=path)
        if isinstance(shown, _Unshowable):
            return shown
        paths.append(shown)
    return f"[{', '.join(paths)}]"


def _card(*, engine: str, action: str, connection: str, arguments: Any) -> _Card | _Unshowable:
    """The card for one write, or why it can't show the write."""
    if not isinstance(arguments, dict):
        return _Unshowable("arguments", "they are not a set of named values")
    identifiers: list[str] = []
    known: list[str] = []
    others = dict(arguments)
    for field in (*IDENTIFIER_FIELDS, *DECISIVE_FIELDS):
        value = others.get(field)
        if field not in others or isinstance(value, (dict, list)):
            continue
        shown = _shown(field=field, value=value)
        if isinstance(shown, _Unshowable):
            if engine in _NAMED_BY_PEOPLE and field not in _NAMED_BY_PEOPLE[engine]:
                return shown
            continue
        del others[field]
        known.append(f"{field}={shown}")
        if field in IDENTIFIER_FIELDS and value is not None and value != "":
            identifiers.append(known[-1])
    file_values = []
    if engine == GITHUB_ENGINE and others.get("files") is not None:
        files = others.pop("files")
        shown = _shown_files(files=files)
        if isinstance(shown, _Unshowable):
            return shown
        known.append(f"files={shown}")
        file_values = [
            argument for index, item in enumerate(files) for argument in named_arguments(
                steps=("files", f"[{index}]"), value={key: value for key, value in item.items() if key != "path"},
            )
        ]
    named = f"{action} on {connection}"
    parts = [
        card_part(argument=argument)
        for argument in plain_arguments(arguments=[*named_arguments(steps=(), value=others), *file_values])
    ]
    prompt = (
        drawn_card(
            head=f"Allow {code_span(text=action)} on {code_span(text=connection)}?", known=known, parts=parts,
        ) if parts
        else f"Allow {named}" + (f" ({', '.join(known)})" if known else "") + "?"
    )
    if len(prompt) > MAX_CARD_CHARS:
        return _Unshowable("arguments", "they hold more than one card can show or name")
    return _Card(prompt=prompt, summary=named + (f" ({', '.join(identifiers)})" if identifiers else ""))


def _confirmed_tool(*, tool: ToolDef, engine: str, action: str, connection: str) -> ToolDef:
    async def confirm(session, tc_input):
        card = _card(engine=engine, action=action, connection=connection, arguments=tc_input or {})
        if isinstance(card, _Unshowable):
            return ToolOutcome(
                content=(
                    f"The write was not sent: its approval card can't show `{card.field}` whole, because "
                    f"{card.reason}. Call it again with values the card can show, or split it into smaller writes."
                ),
                ok=False,
                reason="write_not_shown",
            )
        decision = await ask_card(
            session=session, prompt=card.prompt, summary=card.summary,
            approve_detail="Send this write once", cancel_detail="Skip this write",
            log_label="Factory connector write",
        )
        if decision != "confirmed":
            return ToolOutcome(content="The write was not approved.", ok=False, reason="write_not_approved")
        return await tool.handler(session, tc_input)

    return replace(tool, handler=confirm)


def _shown_label(*, label: str, fallback: str) -> str:
    """A connection's label as a card names it, or ``fallback``, the tool's own part of its name, when the card can't
    show the label whole. Whoever names a connection picks its label, another member for a shared one. So the card
    quotes it as ``_shown`` quotes a value, and no label can pass for one of the write's values."""
    shown = _shown(field="connection", value=label)
    return fallback if isinstance(shown, _Unshowable) else shown


def _hosted_connection_name(*, tool: str, parts: ToolNameParts, hosted: Sequence[HostedConnection]) -> str:
    """What the card of a hosted server's tool calls its connection: the engine when the turn holds one for it, and
    the connection's ``HostedConnection.label`` when it holds more (``_shown_label``). anton names such a tool by
    the connection's record name, or by a hash of it when the name holds a character a tool name can't, such as a
    space, or makes the tool name too long (``registrable_tool_name``), so the tool's own connection part can be a
    hash the person never saw."""
    if parts.connection_name is None:
        return parts.engine
    for connection in hosted:
        if (connection.engine == parts.engine
                and registrable_tool_name(parts.engine, parts.tool_name, connection_name=connection.name) == tool):
            return _shown_label(label=connection.label, fallback=parts.connection_name)
    return parts.connection_name


def _is_known_read(*, engine: str, tool: str) -> bool:
    """Whether anton's table rates the tool a read, or lacks it and anton's ``CARD_READS`` or ``READS_ANTON_LEAVES_OUT``
    lists it. False for an engine or a tool none of them knows."""
    # An older anton has no list of reads for cards alone, and then a tool only that list names asks.
    lists = (getattr(anton_access, "CARD_READS", {}), READS_ANTON_LEAVES_OUT)
    return allowed_for_mode(engine, tool, "read") or (
        tool not in TOOL_ACCESS.get(engine, {}) and any(tool in reads.get(engine, frozenset()) for reads in lists)
    )


def confirm_connector_writes(
    *, tools: list[ToolDef], custom_tools: Mapping[str, CustomTool], hosted: Sequence[HostedConnection],
) -> list[ToolDef]:
    """``tools`` with each connector tool that isn't a known read behind an
    approval card, whatever its engine. A custom MCP server's tool is a read
    when ``custom_tools`` (rate_custom_tools) says its server marks it read
    only. Any other engine's is one when ``_is_known_read`` says so, and its
    card names its connection from ``hosted`` (hosted_connections). A tool
    that isn't a connector's is returned as it came."""
    confirmed = []
    for tool in tools:
        parts = parse_namespaced_tool_name(name=tool.name)
        if parts is None:
            confirmed.append(tool)
            continue
        if parts.engine == CUSTOM_MCP_ENGINE:
            rated = custom_tools.get(tool.name)
            is_read = rated is not None and rated.read_only
            own = parts.connection_name or parts.engine
            connection = own if rated is None else _shown_label(label=rated.label, fallback=own)
        else:
            is_read = _is_known_read(engine=parts.engine, tool=parts.tool_name)
            connection = _hosted_connection_name(tool=tool.name, parts=parts, hosted=hosted)
        confirmed.append(tool if is_read else _confirmed_tool(
            tool=tool, engine=parts.engine, action=parts.tool_name, connection=connection,
        ))
    return confirmed
