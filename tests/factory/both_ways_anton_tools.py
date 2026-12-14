"""Cowork's Factory tools from five chats, both ways (test_anton_tools_both_ways.py).

A run launches, in one Cowork project, a Claude Code agent on a work item and a Claude Code coordinator, then an
Anton agent on a work item and an Anton coordinator (each Claude Code agent's twin), a chat from Cowork's composer
(no launch) and an Anton agent whose launch ends before it calls. It seeds two pages written by another session: one
in the chats' project and one in a second project. Each chat then makes the same calls in order: a new findings page,
an update to that page, an update to the seeded page of the other writer, a page of the protected kind ``readme``, a
new page whose input adds ``session_id``, a read of its own page, a read of the seeded page in its project, a read of
the seeded page in the other project, and last an update to the Claude Code agent's page. The run records each chat's
tool list, its Factory prompt line, the session the store names as its new page's writer, and each call's answer as
the text the agent reads and whether it is an error. A Claude Code agent's tool list is the ``tools/list`` result its
MCP connection gets, and each of its answers the ``tools/call`` result. Last, the Claude Code agent reads its own
page again, so a run shows whether a later chat's call changed it.

The Claude Code agent calls over MCP (``Tool.respond``), and an Anton chat calls the tools its harness lists for it
(``cowork.factory.anton_bridge``). A commit with no bridge gives an Anton chat no tool, so the run records an empty
tool list and each of its calls as None.

Page ids are written as ``<page:N>`` in the order they first appear, session ids as the chat's name and times as
``<time>``, so a run reads the same at every commit.

The module imports only what 09303061e had and reads the bridge through importlib. test_anton_tools_both_ways.py
runs it at the head. The same module ran once in an export of 09303061e, the factory-m0 commit this branch starts
from, to capture fixtures/anton_tools_both_ways_09303061e.json.
"""

import asyncio
import importlib
import json
import re
from collections.abc import Callable
from types import ModuleType

from pydantic import BaseModel
from sqlmodel import select

from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.factory.events import SessionLaunchingData
from cowork.factory.library import write_page
from cowork.factory.mcp_tools import TOOLS
from cowork.factory.models import LibraryPageRow
from cowork.factory.session_end import end_session
from cowork.factory.session_launches import active_launch
from cowork.factory.write_path import read_transaction
from tests.factory.test_anton_events import USER, launch_anton

#: The chats a run launches, in the order they call.
CHATS = ("claude_code", "claude_code_coordinator", "anton_agent", "anton_coordinator", "composer", "anton_ended")
#: Each Anton chat's Claude Code twin: the same agent over MCP.
TWINS = {"anton_agent": "claude_code", "anton_coordinator": "claude_code_coordinator"}
#: The calls each chat makes, in order.
CALLS = (
    "write_new", "write_own_update", "write_other_writer", "write_protected", "write_extra_session_id", "read_own",
    "read_other_writer", "read_other_project", "write_claude_code_page",
)

_PAGE_ID = re.compile(r"pg_[0-9a-f]{32}")
_TIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})?")


class Answer(BaseModel):
    """One call's answer as the agent reads it."""

    text: str
    is_error: bool


class ChatRun(BaseModel):
    chat: str
    #: The tools the chat lists, by name.
    tools: list[str]
    #: The Claude Code agent's ``tools/list`` result; None for the other chats.
    definitions: list[dict] | None
    #: The Factory line the chat's prompt adds; "" for none.
    prompt_line: str
    #: The session the store names as the writer of the chat's new page; None when it wrote none.
    writer: str | None
    #: Each call's answer, by call; None when the chat lists no such tool.
    calls: dict[str, Answer | None]


class MatrixRun(BaseModel):
    commit: str
    chats: list[ChatRun]
    #: The Claude Code agent's own page as it reads it after every chat called.
    claude_code_page_after: Answer


def bridge() -> ModuleType | None:
    """The Anton bridge, or None at a commit that has none."""
    try:
        return importlib.import_module("cowork.factory.anton_bridge")
    except ModuleNotFoundError:
        return None


class _Names:
    """Writes each page id as ``<page:N>`` in the order it first appears, and each session id as its chat."""

    def __init__(self, sessions: dict[str, str]):
        self.pages: dict[str, str] = {}
        self.sessions = sessions

    def __call__(self, text: str) -> str:
        def page(match: re.Match) -> str:
            return self.pages.setdefault(match.group(0), f"<page:{len(self.pages) + 1}>")

        text = _PAGE_ID.sub(page, text)
        for session_id, chat in self.sessions.items():
            text = text.replace(session_id, f"<session:{chat}>")
        return _TIME.sub("<time>", text)


def _mcp_scope(*, db_uri: str, session_id: str) -> SessionScope:
    row = active_launch(db_uri=db_uri, session_id=session_id)
    launch = SessionLaunchingData.model_validate(row.data)
    return SessionScope(
        db_uri=db_uri, user_id=row.user_id, project_id=row.project_id, work_item_id=row.work_item_id,
        harness=row.harness, flow_agent=launch.flow_agent, launch_mode=launch.launch_mode, launch_seq=row.seq,
    )


def _caller_mcp(*, db_uri: str, session_id: str) -> tuple[list[str], list[dict], Callable[[str, dict], Answer]]:
    capability = CapabilityRecord("mcp", session_id, _mcp_scope(db_uri=db_uri, session_id=session_id))
    # As tools/list answers a bridge that confirms question receipts, as cowork-mcp does.
    listed = [tool for tool in TOOLS.values() if tool.allows(capability.scope)]

    def call(name: str, arguments: dict) -> Answer:
        result = asyncio.run(TOOLS[name].respond(capability=capability, arguments=arguments))
        content, = result["content"]
        return Answer(text=content["text"], is_error=result["isError"])

    return [tool.name for tool in listed], [tool.definition() for tool in listed], call


def _caller_anton(*, db_uri: str, session_id: str) -> tuple[list[str], str, Callable[[str, dict], Answer | None]]:
    module = bridge()
    if module is None:
        return [], "", lambda name, arguments: None
    scope = module.agent_scope(db_uri=db_uri, session_id=session_id)
    tools = {tool.name: tool for tool in module.agent_tools(scope=scope, session_id=session_id)}

    def call(name: str, arguments: dict) -> Answer | None:
        if name not in tools:
            return None
        outcome = asyncio.run(tools[name].handler(None, arguments))
        return Answer(text=outcome.content, is_error=not outcome.ok)

    return sorted(tools), module.agent_prompt(scope), call


def _calls(call: Callable[[str, dict], Answer | None], *, chat: str, other_page: str, outside_page: str,
           claude_code_page: str | None, names: _Names) -> tuple[dict[str, Answer | None], str | None]:
    def normalized(answer: Answer | None) -> Answer | None:
        return None if answer is None else Answer(text=names(answer.text), is_error=answer.is_error)

    title = f"Findings from {chat}"
    answers: dict[str, Answer | None] = {}
    raw_new = call("library_write", {"kind": "findings", "title": title, "markdown": f"# {title}\n\nOne."})
    answers["write_new"] = normalized(raw_new)
    own = json.loads(raw_new.text)["page_id"] if raw_new is not None and not raw_new.is_error else "pg_" + "0" * 32
    answers["write_own_update"] = normalized(call("library_write", {
        "kind": "findings", "title": title, "markdown": f"# {title}\n\nTwo.", "page_id": own, "base_version": 1,
    }))
    answers["write_other_writer"] = normalized(call("library_write", {
        "kind": "findings", "title": "Seeded", "markdown": "# Seeded\n\nOverwritten.", "page_id": other_page,
        "base_version": 1,
    }))
    answers["write_protected"] = normalized(call("library_write", {"kind": "readme", "title": "Notes", "markdown": "# N"}))
    answers["write_extra_session_id"] = normalized(call("library_write", {
        "kind": "findings", "title": f"{title} again", "markdown": "# Again", "session_id": "someone-else",
    }))
    answers["read_own"] = normalized(call("library_read", {"address": own}))
    answers["read_other_writer"] = normalized(call("library_read", {"address": other_page}))
    answers["read_other_project"] = normalized(call("library_read", {"address": outside_page}))
    # Last, so the Claude Code agent's own update here changes none of its earlier answers.
    answers["write_claude_code_page"] = normalized(call("library_write", {
        "kind": "findings", "title": "Findings from claude_code", "markdown": f"# Overwritten by {chat}",
        "page_id": claude_code_page or own, "base_version": 2,
    }))
    return answers, (own if raw_new is not None and not raw_new.is_error else None)


def _writer(*, db_uri: str, page_id: str | None, names: _Names) -> str | None:
    if page_id is None:
        return None
    with read_transaction(db_uri=db_uri) as db:
        return names(db.exec(select(LibraryPageRow.writer_session_id).where(LibraryPageRow.page_id == page_id)).one())


def run_matrix(*, store, project: str, other_project: str, commit: str) -> MatrixRun:
    """Launch the five chats in ``project``, make every call from each, and record the answers."""
    db_uri = store.db_uri
    seeded = {
        where: write_page(
            db_uri=db_uri, owner_user_id=USER, project_id=where, session_id="seed-writer", flow_agent="start_work",
            harness="claude_code", work_item_id=None, kind="findings", title="Seeded",
            markdown="# Seeded\n\nThe other writer's page.",
        ).page_id
        for where in (project, other_project)
    }
    sessions = {
        "claude_code": launch_anton(store=store, project=project, harness="claude_code"),
        "claude_code_coordinator": launch_anton(store=store, project=project, harness="claude_code", coordinator=True),
        "anton_agent": launch_anton(store=store, project=project),
        "anton_coordinator": launch_anton(store=store, project=project, coordinator=True),
        "composer": "c0ffee00-0000-4000-8000-000000000000",
        "anton_ended": launch_anton(store=store, project=project),
    }
    names = _Names({session_id: chat for chat, session_id in sessions.items()} | {"seed-writer": "seed-writer"})
    names(seeded[project])
    names(seeded[other_project])
    runs = []
    claude_code_page = None
    for chat in CHATS:
        session_id = sessions[chat]
        definitions = None
        if chat.startswith("claude_code"):
            tools, definitions, call = _caller_mcp(db_uri=db_uri, session_id=session_id)
            prompt_line = ""
        else:
            # The ended agent's tools are the ones its turn listed before the launch ended.
            tools, prompt_line, call = _caller_anton(db_uri=db_uri, session_id=session_id)
            if chat == "anton_ended":
                end_session(db_uri=db_uri, session_id=session_id)
                tools, _, _ = _caller_anton(db_uri=db_uri, session_id=session_id)
        answers, page = _calls(call, chat=chat, other_page=seeded[project], outside_page=seeded[other_project],
                               claude_code_page=claude_code_page, names=names)
        if chat == "claude_code":
            claude_code_page = page
        runs.append(ChatRun(chat=chat, tools=sorted(tools), definitions=definitions, prompt_line=prompt_line,
                            writer=_writer(db_uri=db_uri, page_id=page, names=names), calls=answers))
    _, _, read_as_claude_code = _caller_mcp(db_uri=db_uri, session_id=sessions["claude_code"])
    after = read_as_claude_code("library_read", {"address": claude_code_page})
    return MatrixRun(commit=commit, chats=runs,
                     claude_code_page_after=Answer(text=names(after.text), is_error=after.is_error))
