"""Cowork's Factory tools from ten chats, both ways (test_anton_tools_both_ways.py).

A run seeds one Cowork project with pages no chat wrote: another session's findings page and resume card, the same
writer's page in a second project, a ``source`` page the user added, a page for each update agent to update, and a
work item no chat joined. Each work item comes with its description, a ``note`` page.

It then launches four Claude Code agents: one on a work item, a coordinator, an update agent started to update one
seeded page, and one whose launch ends before it calls. Their Anton twins are an Anton agent on a work item, an Anton
coordinator, an Anton update agent and an Anton agent whose launch ends. A second Anton agent works on another work
item, and a chat from Cowork's composer has no launch.

Every chat makes the same calls in order (``CALLS``):
- writes of a new page, of an update to it and of another writer's page;
- an update of the page the update agents may update;
- a new page of each protected kind and a new page whose input adds ``session_id``;
- its resume card, then a findings write over that card;
- a page it moves to the Trash, then a write and a read of it;
- reads of its own page by id, by ``library:`` address with a line anchor, with a heading anchor, with an anchor
  ``library_read`` refuses, and with an address that isn't text;
- reads of another writer's page, of the other project's page, of the update agents' page, of the source page, of
  its own work item's description and of the description of the work item no chat joined;
- last, a read of another agent's resume card and an overwrite of another agent's findings page. A Claude Code agent
  tries the seeded writer's; an Anton chat tries the first Anton agent's, so a second Anton agent tries the first one's.

The run records each chat's tool list and definitions, its Factory prompt line, the session the store names as its
new page version's author, and each call's answer as the text the agent reads and whether it is an error. A Claude Code
agent's list is the ``tools/list`` result its MCP connection gets, and each answer keeps the whole ``tools/call``
result too. An ended Anton agent also records the list and line its next turn gets. Last, the run records every page
in the store with its head text, every ``security.denied`` event, and the tools and prompt of a real composer turn
(``AntonHarness._build_chat_session``).

The Claude Code agents call over MCP (``Tool.respond``), and an Anton chat calls the tools its harness lists for it
(``cowork.factory.anton_bridge``). A commit with no bridge gives an Anton chat no tool, so the run records an empty
tool list and each of its calls as None.

Each page is written by what it is, such as ``<findings:claude_code>`` or ``<seeded>``; any other page is written as
``<page:N>`` in the order it first appears. Session ids are written as the chat's name and times as ``<time>``, so a
run reads the same at every commit.

The module imports only what the base had and reads the bridge through importlib. test_anton_tools_both_ways.py
runs it at the head (``run_in_home``) and reads the base from a fixture that the same module captured in an export of
the base commit: run there as a test file, with ANTON_TOOLS_BOTH_WAYS_CAPTURE naming the fixture's path and
ANTON_TOOLS_BOTH_WAYS_COMMIT the full commit, ``test_capture_matrix`` runs the same matrix and writes the fixture.
"""

import asyncio
import importlib
import json
import os
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from uuid import UUID, uuid4

import pytest
from pydantic import BaseModel, SecretStr
from sqlmodel import select

import cowork
from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.common.settings.user_settings import Provider, UserSettings
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.db.session import get_open_session
from cowork.factory import events
from cowork.factory.event_stream import append_event
from cowork.factory.events import SessionLaunchingData
from cowork.factory.library import move_to_trash, write_page, write_resume_card
from cowork.factory.library_contracts import SourcePageCreate, SourceText
from cowork.factory.library_intake import create_source_page
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.mcp_tools import TOOLS
from cowork.factory.models import (
    FactoryEventRow,
    FactoryWorkItemRow,
    LibraryPageRow,
    PageBlobRow,
    PageVersionRow,
)
from cowork.factory.records import launch_pick
from cowork.factory.session_end import end_session
from cowork.factory.session_launches import active_launch
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item, start_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.harnesses.anton_harness import harness
from cowork.services.conversations import ConversationService
from tests.factory.conftest import FactoryHome

USER = "user"
MODEL = "claude-sonnet-4-6"
#: The chats a run launches, in the order they call.
CHATS = (
    "claude_code", "claude_code_coordinator", "claude_code_updater", "claude_code_ended",
    "anton_agent", "anton_coordinator", "anton_updater", "anton_second", "composer", "anton_ended",
)
#: Each Anton chat's Claude Code twin: the same agent over MCP.
TWINS = {
    "anton_agent": "claude_code", "anton_coordinator": "claude_code_coordinator",
    "anton_updater": "claude_code_updater", "anton_second": "claude_code", "anton_ended": "claude_code_ended",
}
#: The kinds no agent may write as a new page.
PROTECTED_KINDS = ("readme", "context", "state", "log", "resume", "prompt", "source")
#: The calls each chat makes, in order.
CALLS = (
    "write_new", "write_own_update", "write_other_writer", "write_granted",
    *(f"write_protected_{kind}" for kind in PROTECTED_KINDS),
    "write_extra_session_id", "write_resume_card", "write_over_resume_card", "write_to_trash", "write_trashed_own",
    "read_trashed_own", "read_own", "read_own_line", "read_own_heading", "read_bad_anchor", "read_wrong_type",
    "read_other_writer", "read_other_project", "read_granted", "read_source", "read_own_note", "read_unjoined_note",
    "read_peer_resume", "write_peer_page",
)
#: A page id that names no page, for a call whose page the chat couldn't make.
NO_PAGE = "pg_" + "0" * 32

_PAGE_ID = re.compile(r"pg_[0-9a-f]{32}")
_TIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})?")
_FINDINGS = {"kind": "findings", "title": "Findings"}
#: The test run's home folder, which the composer turn's prompt names and which changes every run.
_HOME = re.compile(r"/\S*?cowork-chan-test-[^/\s`'\"]+")
#: The capture's settings: the fixture's path, and the commit the run is at.
CAPTURE_PATH_VAR = "ANTON_TOOLS_BOTH_WAYS_CAPTURE"
CAPTURE_COMMIT_VAR = "ANTON_TOOLS_BOTH_WAYS_COMMIT"


class Answer(BaseModel):
    """One call's answer as the agent reads it."""

    text: str
    is_error: bool
    #: The whole ``tools/call`` result as JSON, for a Claude Code agent's MCP connection; None for an Anton chat.
    result: str | None = None


class Turn(BaseModel):
    """What an Anton chat's next turn lists after its launch ended."""

    tools: list[str]
    prompt_line: str


class ChatRun(BaseModel):
    chat: str
    #: The tools the chat lists, by name.
    tools: list[str]
    #: Each listed tool's name, description and ``inputSchema``, in the chat's order.
    definitions: list[dict]
    #: The ``tools/list`` result a Claude Code agent's MCP connection gets, as JSON; None for the other chats.
    listing: str | None
    #: The Factory line the chat's prompt adds; "" for none.
    prompt_line: str
    #: The session that saved the chat's report version. Shared findings record its author on the version.
    writer: str | None
    #: Each call's answer, by call; None when the chat lists no such tool.
    calls: dict[str, Answer | None]
    #: An ended Anton agent's next turn; None for every other chat.
    turn_after_end: Turn | None = None


class PageState(BaseModel):
    """A page in the store after every chat called."""

    page: str
    kind: str
    title: str
    writer: str | None
    head_version: int
    trashed: bool
    markdown: str


class Denial(BaseModel):
    """One ``security.denied`` event."""

    session: str | None
    route: str
    reason: str


class ComposerTurn(BaseModel):
    """A real turn of the composer chat, as the harness builds it."""

    tools: list[str]
    prefix: str
    runtime_context: str
    suffix: str


class MatrixRun(BaseModel):
    commit: str
    chats: list[ChatRun]
    #: The Claude Code agent's own page as it reads it after every chat called.
    claude_code_page_after: Answer
    pages: list[PageState]
    denials: list[Denial]
    composer_turn: ComposerTurn


def bridge() -> ModuleType | None:
    """The Anton bridge, or None at a commit that has none."""
    try:
        return importlib.import_module("cowork.factory.anton_bridge")
    except ModuleNotFoundError:
        return None


class _Names:
    """Writes each page id by what it is, or as ``<page:N>`` in the order it first appears, each session id as its
    chat, and each time as ``<time>``."""

    def __init__(self, sessions: dict[str, str]):
        self.pages: dict[str, str] = {}
        self.numbered = 0
        self.sessions = sessions

    def name(self, page_id: str, what: str) -> None:
        self.pages[page_id] = f"<{what}>"

    def __call__(self, text: str) -> str:
        def page(match: re.Match) -> str:
            if match.group(0) not in self.pages:
                self.numbered += 1
                self.pages[match.group(0)] = f"<page:{self.numbered}>"
            return self.pages[match.group(0)]

        text = _PAGE_ID.sub(page, text)
        for session_id, chat in self.sessions.items():
            text = text.replace(session_id, f"<session:{chat}>")
        return _TIME.sub("<time>", text)


def _work_item(*, db_uri: str, project: str, title: str) -> str:
    return create_work_item(db_uri=db_uri, owner_user_id=USER, project_id=project,
                            item=WorkItemCreate(title=title, work_kind="small_fix")).id


def _launch(*, db_uri: str, project: str, harness_name: str, coordinator: bool = False,
            update_page_id: str | None = None) -> tuple[str, str | None]:
    """The launch Factory writes for an agent, whose session id is a new conversation's id, and its work item."""
    session_id = str(uuid4())
    item_id = None
    if not coordinator:
        item_id = _work_item(db_uri=db_uri, project=project, title="My work")
        start_work_item(db_uri=db_uri, owner_user_id=USER, work_item_id=item_id, session_id=session_id,
                        flow_step="start_work", launch_id="start-" + session_id, start_line="Go")
    pick = events.HarnessPick(harness=harness_name, model=MODEL, mode="manual")
    append_event(db_uri=db_uri, event=events.SessionLaunching(
        user_id=USER, project_id=project, session_id=session_id, harness_session_id=session_id,
        work_item_id=item_id, harness=harness_name, source="launcher",
        data=events.SessionLaunchingData(
            name="Agent", flow_agent="coordinator" if coordinator else "start_work", model=MODEL, mode="manual",
            launch=launch_pick(launched=pick), started_by="library_update" if update_page_id else "user",
            update_page_id=update_page_id,
        ),
    ))
    return session_id, item_id


def _mcp_scope(*, db_uri: str, session_id: str) -> SessionScope:
    row = active_launch(db_uri=db_uri, session_id=session_id)
    launch = SessionLaunchingData.model_validate(row.data)
    return SessionScope(
        db_uri=db_uri, user_id=row.user_id, project_id=row.project_id, work_item_id=row.work_item_id,
        harness=row.harness, flow_agent=launch.flow_agent, launch_mode=launch.launch_mode, launch_seq=row.seq,
    )


def _caller_mcp(*, db_uri: str, session_id: str) -> tuple[list[dict], str, Callable[[str, dict], Answer]]:
    capability = CapabilityRecord("mcp", session_id, _mcp_scope(db_uri=db_uri, session_id=session_id))
    # As cowork.factory.mcp answers tools/list for a bridge that confirms question receipts, as cowork-mcp does.
    definitions = [tool.definition() for tool in TOOLS.values() if tool.allows(capability.scope)]

    def call(name: str, arguments: dict) -> Answer:
        result = asyncio.run(TOOLS[name].respond(capability=capability, arguments=arguments))
        content, = result["content"]
        return Answer(text=content["text"], is_error=result["isError"], result=json.dumps(result))

    return definitions, json.dumps({"tools": definitions}), call


def _caller_anton(*, db_uri: str, session_id: str) -> tuple[list[dict], str, Callable[[str, dict], Answer | None]]:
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

    definitions = [{"name": tool.name, "description": tool.description, "inputSchema": tool.input_schema}
                   for tool in tools.values()]
    return definitions, module.agent_prompt(scope=scope), call


class _Targets(BaseModel):
    """The pages a chat's calls name that it didn't write itself."""

    seeded: str
    outside: str
    granted: str
    source: str
    own_note: str
    unjoined_note: str
    peer_resume: str
    peer_page: str


def _page_id(answer: Answer | None) -> str | None:
    return json.loads(answer.text)["page_id"] if answer is not None and not answer.is_error else None


def _trash(*, db_uri: str, page_id: str) -> None:
    with write_transaction(db_uri=db_uri) as session:
        assert move_to_trash(session=session, page=session.get(LibraryPageRow, page_id), at=datetime.now(UTC))


def _calls(call: Callable[[str, dict], Answer | None], *, db_uri: str, chat: str, targets: _Targets,
           names: _Names) -> tuple[dict[str, Answer | None], dict[str, str]]:
    """Each call's answer, and the pages the chat made by what they are."""
    answers: dict[str, Answer | None] = {}
    made: dict[str, str] = {}

    def ask(name: str, tool: str, arguments: dict) -> Answer | None:
        answers[name] = call(tool, arguments)
        return answers[name]

    def new(what: str, answer: Answer | None) -> str:
        page_id = _page_id(answer)
        if page_id is None:
            return NO_PAGE
        names.name(page_id, f"{what}:{chat}")
        made[what] = page_id
        return page_id

    written = ask("write_new", "library_write", {**_FINDINGS, "markdown": "# Findings\n\nOne."})
    own = new("findings", written)
    version = json.loads(written.text)["version"] if own != NO_PAGE else 1
    ask("write_own_update", "library_write",
        {**_FINDINGS, "markdown": "# Findings\n\nTwo.", "page_id": own, "base_version": version})
    ask("write_other_writer", "library_write",
        {**_FINDINGS, "markdown": "# Seeded\n\nOverwritten.", "page_id": targets.seeded, "base_version": 1})
    ask("write_granted", "library_write",
        {"kind": "findings", "title": "Granted", "markdown": "# Granted\n\nUpdated.", "page_id": targets.granted,
         "base_version": 1})
    for kind in PROTECTED_KINDS:
        ask(f"write_protected_{kind}", "library_write", {"kind": kind, "title": "Notes", "markdown": "# Notes"})
    ask("write_extra_session_id", "library_write",
        {"kind": "findings", "title": "Findings again", "markdown": "# Again", "session_id": "someone-else"})
    resume = new("resume", ask("write_resume_card", "resume_card_write", {"markdown": "# Where I stand\n\nOne."}))
    ask("write_over_resume_card", "library_write",
        {**_FINDINGS, "markdown": "# Over the card", "page_id": resume, "base_version": 1})
    # A second findings title resolves to the same shared page. Trash an independent page in that case.
    trash_kind = "plan" if version > 1 else "findings"
    trashed = new("trashed", ask("write_to_trash", "library_write",
                                 {"kind": trash_kind, "title": "Trashed", "markdown": "# Trashed"}))
    if trashed != NO_PAGE:
        _trash(db_uri=db_uri, page_id=trashed)
    ask("write_trashed_own", "library_write",
        {"kind": trash_kind, "title": "Trashed", "markdown": "# Again", "page_id": trashed, "base_version": 1})
    ask("read_trashed_own", "library_read", {"address": trashed})
    ask("read_own", "library_read", {"address": own})
    ask("read_own_line", "library_read", {"address": f"library:{own}#L3"})
    ask("read_own_heading", "library_read", {"address": f"{own}#doc-findings"})
    ask("read_bad_anchor", "library_read", {"address": f"{own}#nowhere"})
    ask("read_wrong_type", "library_read", {"address": 42})
    ask("read_other_writer", "library_read", {"address": targets.seeded})
    ask("read_other_project", "library_read", {"address": targets.outside})
    ask("read_granted", "library_read", {"address": targets.granted})
    ask("read_source", "library_read", {"address": targets.source})
    ask("read_own_note", "library_read", {"address": targets.own_note})
    ask("read_unjoined_note", "library_read", {"address": targets.unjoined_note})
    ask("read_peer_resume", "library_read", {"address": targets.peer_resume})
    ask("write_peer_page", "library_write",
        {**_FINDINGS, "markdown": f"# Overwritten by {chat}", "page_id": targets.peer_page, "base_version": 2})
    # Written once the chat named the pages it made, so an answer names each page by what it is.
    return {name: None if answer is None else answer.model_copy(update={
        "text": names(answer.text), "result": None if answer.result is None else names(answer.result),
    }) for name, answer in answers.items()}, made


def _writer(*, db_uri: str, page_id: str | None, names: _Names) -> str | None:
    if page_id is None:
        return None
    with read_transaction(db_uri=db_uri) as db:
        head = db.exec(select(PageVersionRow).where(PageVersionRow.page_id == page_id)
                       .order_by(PageVersionRow.version.desc()).limit(1)).one()
        assert head.actor["kind"] == "session"
        return names(head.actor["id"])


def _pages(*, db_uri: str, names: _Names) -> list[PageState]:
    with read_transaction(db_uri=db_uri) as db:
        rows = db.exec(
            select(LibraryPageRow, PageBlobRow.body)
            .join(PageVersionRow, (PageVersionRow.page_id == LibraryPageRow.page_id)
                  & (PageVersionRow.version == LibraryPageRow.head_version))
            .join(PageBlobRow, PageBlobRow.sha256 == PageVersionRow.sha256)
            .where(LibraryPageRow.owner_user_id == USER)
        ).all()
    pages = [PageState(
        page=names(page.page_id), kind=page.kind, title=page.title,
        writer=None if page.writer_session_id is None else names(page.writer_session_id),
        head_version=page.head_version, trashed=page.trashed_at is not None, markdown=names(body.decode("utf-8")),
    ) for page, body in rows]
    return sorted(pages, key=lambda page: page.page)


def _denials(*, db_uri: str, names: _Names) -> list[Denial]:
    with read_transaction(db_uri=db_uri) as db:
        rows = db.exec(select(FactoryEventRow).where(FactoryEventRow.kind == "security.denied")
                       .order_by(FactoryEventRow.seq)).all()
    return [Denial(session=None if row.session_id is None else names(row.session_id), route=row.data["route"],
                   reason=row.data["reason"]) for row in rows]


def composer_chat(monkeypatch) -> str:
    """A chat from Cowork's composer, with the settings a turn reads, as test_docs_turns builds one."""
    settings = UserSettings(
        _env_file=None, planning_provider=Provider.MINDS_CLOUD, coding_provider=Provider.MINDS_CLOUD,
        router_provider=Provider.MINDS_CLOUD, episodic_memory=False, minds_api_key=SecretStr("mdb-key"),
        minds_url="https://api.mindshub.ai",
    )
    monkeypatch.setattr("cowork.common.settings.user_settings.get_user_settings", lambda: settings)
    monkeypatch.setattr(harness, "build_chat_session", lambda config: config)
    monkeypatch.setattr("anton.core.datasources.data_vault.LocalDataVault", None)
    monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "false")
    with get_open_session() as db:
        return str(ConversationService(ScopedSession(db, LOCAL_SCOPE)).create_conversation(topic="composer").id)


async def _composer_turn(*, conversation_id: str) -> ComposerTurn:
    with get_open_session() as db:
        conversation = ConversationService(ScopedSession(db, LOCAL_SCOPE)).get_conversation(UUID(conversation_id))
        config = (await harness.AntonHarness()._build_chat_session(conversation, interactive=True)).session
    context = config.system_prompt_context
    return ComposerTurn(tools=sorted(tool.name for tool in config.tools), prefix=_HOME.sub("<home>", context.prefix),
                        runtime_context=_HOME.sub("<home>", context.runtime_context),
                        suffix=_HOME.sub("<home>", context.suffix))


def run_matrix(*, store, project: str, other_project: str, composer: str, commit: str) -> MatrixRun:
    """Seed the pages, launch the chats in ``project``, make every call from each, and record what happened.
    ``composer`` is a chat from Cowork's composer (``composer_chat``)."""
    db_uri = store.db_uri

    def seed(where: str, title: str, writer: str = "seed-writer") -> str:
        return write_page(
            db_uri=db_uri, owner_user_id=USER, project_id=where, session_id=writer, flow_agent="start_work",
            harness="claude_code", work_item_id=None, kind="findings", title=title,
            markdown=f"# {title}\n\nThe other writer's page.",
        ).page_id

    seeded, outside = seed(project, "Seeded"), seed(other_project, "Seeded")
    # Each update agent's page, alike but for its id and its writer's, so the two agents read the same answers.
    updaters = ("claude_code_updater", "anton_updater")
    granted = {chat: seed(project, "For the update agent", writer=f"seed-for-{chat}") for chat in updaters}
    seeded_resume = write_resume_card(
        db_uri=db_uri, owner_user_id=USER, project_id=project, session_id="seed-writer", flow_agent="start_work",
        harness="claude_code", work_item_id=None, markdown="# Where the other writer stands",
    ).page_id
    source = create_source_page(db_uri=db_uri, owner_user_id=USER, page=SourcePageCreate(
        project_id=project, title="Source", source=SourceText(type="text", markdown="# Source\n\nThe user's material."),
    )).page_id
    unjoined = _work_item(db_uri=db_uri, project=project, title="Nobody's work")

    launches = {
        "claude_code": _launch(db_uri=db_uri, project=project, harness_name="claude_code"),
        "claude_code_coordinator": _launch(db_uri=db_uri, project=project, harness_name="claude_code",
                                           coordinator=True),
        "claude_code_updater": _launch(db_uri=db_uri, project=project, harness_name="claude_code",
                                       update_page_id=granted["claude_code_updater"]),
        "claude_code_ended": _launch(db_uri=db_uri, project=project, harness_name="claude_code"),
        "anton_agent": _launch(db_uri=db_uri, project=project, harness_name="anton"),
        "anton_coordinator": _launch(db_uri=db_uri, project=project, harness_name="anton", coordinator=True),
        "anton_updater": _launch(db_uri=db_uri, project=project, harness_name="anton",
                                 update_page_id=granted["anton_updater"]),
        "anton_second": _launch(db_uri=db_uri, project=project, harness_name="anton"),
        "composer": (composer, None),
        "anton_ended": _launch(db_uri=db_uri, project=project, harness_name="anton"),
    }
    sessions = {session_id: chat for chat, (session_id, _) in launches.items()}
    seeders = {"seed-writer": "seed-writer"} | {f"seed-for-{chat}": f"seed:{chat}" for chat in updaters}
    names = _Names(sessions | seeders)
    with read_transaction(db_uri=db_uri) as db:
        notes = dict(db.exec(select(FactoryWorkItemRow.id, FactoryWorkItemRow.notes_page_id)).all())
        shared = dict(db.exec(select(LibraryPageRow.work_item_id, LibraryPageRow.page_id).where(
            LibraryPageRow.kind == "findings", LibraryPageRow.writer_session_id.is_(None),
        )).all())
    if unjoined in shared:
        names.name(shared[unjoined], "findings:unjoined")
    for what, page_id in {"seeded": seeded, "outside": outside, "seeded_resume": seeded_resume, "source": source,
                          "note:unjoined": notes[unjoined]}.items():
        names.name(page_id, what)
    for chat, page_id in granted.items():
        names.name(page_id, f"granted:{chat}")
    for chat, (_, item_id) in launches.items():
        if item_id is not None:
            names.name(notes[item_id], f"note:{chat}")
            if item_id in shared:
                names.name(shared[item_id], f"findings:{chat}")

    made: dict[str, dict[str, str]] = {}
    runs = []
    for chat in CHATS:
        session_id, item_id = launches[chat]
        first = "claude_code" if chat.startswith("claude_code") else "anton_agent"
        peer = made.get(first, {}) if chat != first else {}
        if chat == "anton_agent":
            peer = made["claude_code"]
        elif chat == "claude_code":
            peer = {"findings": seeded, "resume": seeded_resume}
        targets = _Targets(
            seeded=seeded, outside=outside, granted=granted.get(chat, granted["claude_code_updater"]), source=source,
            own_note=notes[item_id] if item_id is not None else notes[unjoined], unjoined_note=notes[unjoined],
            peer_resume=peer.get("resume", NO_PAGE), peer_page=peer.get("findings", NO_PAGE),
        )
        listing = None
        turn_after_end = None
        if chat.startswith("claude_code"):
            definitions, listing, call = _caller_mcp(db_uri=db_uri, session_id=session_id)
            prompt_line = ""
        else:
            definitions, prompt_line, call = _caller_anton(db_uri=db_uri, session_id=session_id)
        if chat.endswith("_ended"):
            # The calls come from the list the agent's turn held before its launch ended.
            end_session(db_uri=db_uri, session_id=session_id)
            if chat == "anton_ended":
                tools_after, line_after, _ = _caller_anton(db_uri=db_uri, session_id=session_id)
                turn_after_end = Turn(tools=sorted(tool["name"] for tool in tools_after), prompt_line=line_after)
        answers, made[chat] = _calls(call, db_uri=db_uri, chat=chat, targets=targets, names=names)
        runs.append(ChatRun(
            chat=chat, tools=sorted(definition["name"] for definition in definitions),
            definitions=json.loads(names(json.dumps(definitions))), listing=None if listing is None else names(listing),
            prompt_line=prompt_line, writer=_writer(db_uri=db_uri, page_id=made[chat].get("findings"), names=names),
            calls=answers, turn_after_end=turn_after_end,
        ))
    _, _, read_as_claude_code = _caller_mcp(db_uri=db_uri, session_id=launches["claude_code"][0])
    after = read_as_claude_code("library_read", {"address": made["claude_code"].get("findings", NO_PAGE)})
    return MatrixRun(
        commit=commit, chats=runs,
        claude_code_page_after=Answer(text=names(after.text), is_error=after.is_error, result=names(after.result)),
        pages=_pages(db_uri=db_uri, names=names), denials=_denials(db_uri=db_uri, names=names),
        composer_turn=asyncio.run(_composer_turn(conversation_id=composer)),
    )


def run_in_home(*, home: FactoryHome, project: str, add_project: Callable[..., str], monkeypatch: pytest.MonkeyPatch,
                commit: str) -> MatrixRun:
    """``run_matrix`` in a test's Cowork home, as tests/factory/conftest.py's fixtures give it: in ``project``, with
    a second project and a chat from Cowork's composer. The head's tests and the base's capture both run this."""
    run_factory_migrations(db_uri=home.db_uri)
    return run_matrix(store=home, project=project, other_project=add_project(name="beta"),
                      composer=composer_chat(monkeypatch), commit=commit)


@pytest.mark.skipif(CAPTURE_PATH_VAR not in os.environ or CAPTURE_COMMIT_VAR not in os.environ,
                    reason=f"captures the fixture only with {CAPTURE_PATH_VAR} and {CAPTURE_COMMIT_VAR} set")
def test_capture_matrix(factory_home, factory_work_item_project, add_factory_project, monkeypatch):
    # Run from the export, so the capture records the base's own code and not the head's installed package.
    assert Path(cowork.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[2]), cowork.__file__
    run = run_in_home(home=factory_home, project=factory_work_item_project, add_project=add_factory_project,
                      monkeypatch=monkeypatch, commit=os.environ[CAPTURE_COMMIT_VAR])
    Path(os.environ[CAPTURE_PATH_VAR]).write_text(run.model_dump_json(indent=2) + "\n", encoding="utf-8")
