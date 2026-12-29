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
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, NamedTuple

from anton.core.datasources.data_vault import _slug_env_prefix, withheld_fields
from anton.core.mcp.access import TOOL_ACCESS, allowed_for_mode
from anton.core.mcp.names import ToolNameParts, parse_namespaced_tool_name, registrable_tool_name
from anton.core.mcp.servers import MCP_SERVER_URLS
from anton.core.tools.registry import ToolOutcome
from anton.core.tools.tool_defs import ToolDef

from cowork.coding.integrations import credential_field, github_host
from cowork.harnesses.anton_harness.factory_cards import (
    MAX_CARD_CHARS, MAX_TEXT_CHARS, as_json, ask_card, code_span, fence, hides_text,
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
        "notion-connector-search", "notion-download-skill", "notion-get-enabled-skills", "notion-get-groups",
        "notion-get-tool-access", "notion-list-page-backlinks", "notion-list-pages", "notion-query-meeting-notes",
        "notion-query-sessions", "notion-search-agents", "notion-search-sessions",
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
#: The engines whose tools give the two lists' names a plain value and
#: ``files`` a list of paths. Another service can hold an object under the
#: same name, as Notion's ``title`` does, so its nested values are shown part
#: by part.
_PLAIN_FIELD_ENGINES = frozenset({GITHUB_ENGINE, LINEAR_ENGINE, CUSTOM_MCP_ENGINE})
#: The longest identifier or decisive value a card shows. A longer one is
#: refused, never cut. Any other value longer than this gets a fence of its own.
MAX_SHOWN_CHARS = 200
#: The most files a card lists.
MAX_SHOWN_FILES = 20
#: An argument name a path holds as written. Any other is quoted.
_PLAIN_NAME = re.compile(r"[A-Za-z0-9_-]+")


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


class _Argument(NamedTuple):
    """One value of a write and its path in the arguments, such as ``pages[0].content``."""

    path: str
    value: Any


@dataclass(frozen=True)
class _Part:
    """One argument as the card can show it, a ``path=json`` line or a text in its own fence, or only name it."""

    shown: str
    named: str
    is_line: bool

    @property
    def shown_cost(self) -> int:
        """The most characters showing it adds to the card. A line goes in the fence it shares with the other values,
        which can split each of its tildes with one more character. A text's own fence is already in ``shown``."""
        if not self.is_line:
            return len(self.shown) + 2
        return len(fence(text=self.shown)) - len(fence(text="")) + self.shown.count("~") + 1

    @property
    def named_cost(self) -> int:
        return len(self.named) + 2


def _shown(*, field: str, value: Any) -> str | _Unshowable:
    """``value`` as the card shows it, as JSON so no value can pass for another field's."""
    if value is None or isinstance(value, (bool, int, float)):
        text = json.dumps(value)
    elif isinstance(value, str):
        if hides_text(text=value):
            return _Unshowable(field, "it holds a line break or a character the card can't show")
        text = json.dumps(value, ensure_ascii=False)
    else:
        return _Unshowable(field, "it is not text or a number")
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


def _named_parts(*, path: str, value: dict[Any, Any]) -> list[_Argument]:
    """``value``'s own values by path. A name that isn't plain is quoted, so no name can pass for a value."""
    parts = []
    for key, part in value.items():
        name = str(key)
        if _PLAIN_NAME.fullmatch(name):
            parts.append(_Argument(f"{path}.{name}" if path else name, part))
        else:
            parts.append(_Argument(f"{path}[{as_json(value=name)}]", part))
    return parts


def _values(*, arguments: list[_Argument]) -> Iterator[_Argument]:
    """Every value in ``arguments``, in their order and down to the plain ones. An empty object or list is a value of
    its own, and so is a short list of plain values."""
    waiting = list(reversed(arguments))
    while waiting:
        path, value = waiting.pop()
        if isinstance(value, dict) and value:
            waiting.extend(reversed(_named_parts(path=path, value=value)))
        elif isinstance(value, list) and value and (
            any(isinstance(part, (dict, list)) for part in value) or len(as_json(value=value)) > MAX_SHOWN_CHARS
        ):
            waiting.extend(reversed([_Argument(f"{path}[{index}]", part) for index, part in enumerate(value)]))
        else:
            yield _Argument(path, value)


def _part(*, argument: _Argument) -> _Part:
    path, value = argument
    text = value if isinstance(value, str) else as_json(value=value)
    named = f"{code_span(text=path)} ({len(text):,} characters)"
    if len(text) <= MAX_SHOWN_CHARS and "\n" not in text and "\r" not in text:
        line = as_json(value=value)
        if len(line) <= MAX_SHOWN_CHARS:
            return _Part(shown=f"{path}={line}", named=named, is_line=True)
    caption = f"{code_span(text=path)}:"
    if len(text) > MAX_TEXT_CHARS:
        caption = f"The first {MAX_TEXT_CHARS:,} of {len(text):,} characters of {caption}"
    return _Part(shown=f"{caption}\n\n{fence(text=text[:MAX_TEXT_CHARS])}", named=named, is_line=False)


def _long_prompt(*, action: str, connection: str, known: list[str], parts: list[_Part]) -> str:
    """The card of a write that holds more than identifier and decisive values: ``known`` whole, then each of
    ``parts`` that fits, then the names of the rest. It is longer than a card can be only when the names don't fit."""
    question = f"Allow {code_span(text=action)} on {code_span(text=connection)}?"

    def drawn(*, lines: list[str], texts: list[str], left_out: list[str]) -> str:
        sections = [question, *([fence(text="\n".join(lines))] if lines else []), *texts]
        if left_out:
            sections.append(f"Not shown: {', '.join(left_out)}.")
        return "\n\n".join(sections)

    known_lines = [_Part(shown=value, named="", is_line=True) for value in known]
    room = (
        MAX_CARD_CHARS - len(drawn(lines=["", ""], texts=[], left_out=[""]))
        - sum(line.shown_cost for line in known_lines)
    )
    # Each part is shown while every later one still fits at its shorter form.
    later = sum(min(part.shown_cost, part.named_cost) for part in parts)
    shown: list[_Part] = []
    left_out: list[str] = []
    for part in parts:
        later -= min(part.shown_cost, part.named_cost)
        if part.shown_cost + later <= room:
            shown.append(part)
            room -= part.shown_cost
        else:
            left_out.append(part.named)
            room -= part.named_cost
    return drawn(
        lines=[*known, *(part.shown for part in shown if part.is_line)],
        texts=[part.shown for part in shown if not part.is_line], left_out=left_out,
    )


def _card(*, engine: str, action: str, connection: str, arguments: Any) -> _Card | _Unshowable:
    """The card for one write, or why it can't show the write."""
    if not isinstance(arguments, dict):
        return _Unshowable("arguments", "they are not a set of named values")
    nests = engine not in _PLAIN_FIELD_ENGINES
    identifiers: list[str] = []
    known: list[str] = []
    others = dict(arguments)
    for field in (*IDENTIFIER_FIELDS, *DECISIVE_FIELDS):
        if field not in others or (nests and isinstance(others[field], (dict, list))):
            continue
        value = others.pop(field)
        shown = _shown(field=field, value=value)
        if isinstance(shown, _Unshowable):
            return shown
        known.append(f"{field}={shown}")
        if field in IDENTIFIER_FIELDS and value is not None and value != "":
            identifiers.append(known[-1])
    if others.get("files") is not None and not nests:
        files = others.pop("files")
        shown = _shown_files(files=files)
        if isinstance(shown, _Unshowable):
            return shown
        known.append(f"files={shown}")
        rest = [
            part for index, item in enumerate(files)
            for part in _named_parts(path=f"files[{index}]", value={k: v for k, v in item.items() if k != "path"})
        ]
    else:
        rest = []
    named = f"{action} on {connection}"
    parts = [
        _part(argument=argument)
        for argument in _values(arguments=[*_named_parts(path="", value=others), *rest])
    ]
    prompt = (
        _long_prompt(action=action, connection=connection, known=known, parts=parts) if parts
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
    """Whether anton's table rates the tool a read, or lacks it and ``READS_ANTON_LEAVES_OUT`` lists it. False for an
    engine or a tool neither knows."""
    return allowed_for_mode(engine, tool, "read") or (
        tool not in TOOL_ACCESS.get(engine, {}) and tool in READS_ANTON_LEAVES_OUT.get(engine, frozenset())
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
