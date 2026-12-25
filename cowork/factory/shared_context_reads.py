"""What an agent reads of its project while Shared context is on (``cowork.factory.shared_context``).

``project_context`` returns the project's Context and State pages and lists its README and source pages.
``session_findings`` returns the note (the resume card) and the latest findings page of each other agent.
``page_named_by_path`` finds the page that a path names, for ``library_read``.
``nearest_pages`` names the listed pages nearest to a path that opened nothing.

Each one reads the setting at the call and takes the project from the caller's own session record. While the setting is
off, the tools answer with nothing in them, a path names no page and no page is near one.
"""

import json
import re
import unicodedata
from collections.abc import Callable, Sequence
from datetime import datetime
from difflib import SequenceMatcher
from typing import NamedTuple
from urllib.parse import unquote
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field
from sqlalchemy import ColumnElement, and_, func, or_
from sqlmodel import Session, col, select

from cowork.capability_tokens import SessionScope
from cowork.common.reference_data import PEER_SESSION_MESSAGE, UNTRUSTED_REFERENCE
from cowork.factory.dialect import in_byte_order
from cowork.factory.findings_document import contributed_lines, shared_findings
from cowork.factory.library import (
    LibraryError, get_agent_page, get_page, is_current_coordinator, outside_edit_in_own_folder, project_page_ids,
)
from cowork.factory.library_contracts import (
    PAGE_ID_PATTERN, PROJECT_PAGE_ADDRESS_PREFIX, NameFolding, PageActor, PageDetail,
)
from cowork.factory.library_links import linked_path, names_markdown_file
from cowork.factory.library_listing import listed
from cowork.factory.models import (
    FactoryEventRow, FactoryProjectLibraryFolder, FactoryWorkItemMember, LibraryPageRow, PageBlobRow, PageVersionRow,
)
from cowork.factory.session_launches import latest_page_ids_in_transaction
from cowork.factory.session_resume import shown_resume_cards
from cowork.factory.session_rows import read_project_sessions_in_transaction
from cowork.factory.session_state import SessionProjection, SessionState
from cowork.factory.shared_context import SHARED_PAGE_KINDS, shared_context_is_on
from cowork.factory.tray import TRAY_ASCII_TOKENS_PER_CHAR, TRAY_READ_PART_TOKENS, estimated_tokens
from cowork.factory.work_item_contracts import FlowAgent
from cowork.factory.write_path import read_transaction

#: The most other agents one ``session_findings`` call returns.
SESSION_FINDINGS_LIMIT = 10
#: The most pages ``project_context`` lists.
PROJECT_PAGES_LIMIT = 50
#: The longest address read as a path. A path on macOS holds at most 1,024 bytes, and a link spells a byte in up to
#: three characters, so a longer address names no file. It also bounds the work of folding one.
PATH_ADDRESS_MAX_CHARS = 8_192
#: The most pages a path that opens nothing names beside ``not_found``.
NEAREST_PAGES_LIMIT = 5
#: How alike two spellings must be to count as near, as ``difflib`` scores them from 0 to 1.
NEAREST_SPELLING_CUTOFF = 0.8
#: The shortest name a path or a title is near by holding it, so a letter or two is near no page.
NEAREST_HELD_NAME_MIN_CHARS = 3
#: What one answer may hold, as ``estimated_tokens`` counts the text the tool sends: two ``tray_read`` parts. It stays
#: below Claude Code's 25,000-token limit on an MCP tool's output. A text that doesn't fit is cut.
OVERVIEW_TOKENS = 2 * TRAY_READ_PART_TOKENS
#: What the page list may take of it, so a long list leaves room for Context and State.
PAGE_LIST_TOKENS = TRAY_READ_PART_TOKENS

#: Another agent's words that also hold an outside edit of the page's file.
_PEER_WORDS_WITH_OUTSIDE_EDIT = {
    "trust": PEER_SESSION_MESSAGE["trust"],
    "instruction": f"{PEER_SESSION_MESSAGE['instruction']} {UNTRUSTED_REFERENCE['instruction']}",
}


class _Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Marked(_Answer):
    """Text an agent reads with its marker first, so it reads whose words they are before the words. A text the user
    wrote carries neither key."""

    trust: str | None = Field(default=None, exclude_if=lambda value: value is None)
    instruction: str | None = Field(default=None, exclude_if=lambda value: value is None)


class SharedPage(_Marked):
    page_id: str
    version: int
    #: When this version was saved, so a reader can tell an old text from the agent's state now.
    saved_at: AwareDatetime
    title: str
    markdown: str
    #: Whether the answer holds only the start of the text.
    truncated: bool = False


class ListedPage(_Answer):
    title: str
    path: str
    page_id: str


class PageList(_Marked):
    """The project's README and source pages. The titles and paths come from files, so the list is reference data."""

    pages: list[ListedPage]
    #: How many more the project has.
    more: int


class NearestPages(_Marked):
    """What ``library_read`` names beside ``not_found`` for a path that opened nothing: the listed pages nearest to
    it, the nearest first. The titles and paths come from files, so the list is reference data."""

    nearest: list[ListedPage]


class ProjectContext(_Answer):
    """``project_context``'s answer."""

    #: Whether Shared context is on. Nothing else is filled while it is off.
    shared_context: bool
    library: PageList | None = None
    #: None for a project that has no such page yet.
    context: SharedPage | None = None
    state: SharedPage | None = None


class AgentFindings(_Answer):
    """One other agent, with what it left behind."""

    name: str
    flow_agent: FlowAgent
    state: SessionState
    last_activity_at: AwareDatetime
    note: SharedPage | None
    findings: SharedPage | None


class SessionFindings(_Answer):
    """``session_findings``'s answer."""

    #: Whether Shared context is on. Nothing else is filled while it is off.
    shared_context: bool
    agents: list[AgentFindings] = []
    #: How many more agents left a note or findings.
    more: int = 0


class UnknownAgent(Exception):
    """No other agent of the project has the name."""


class PathRead(NamedTuple):
    """The page a path names, and what followed the path's ``#``."""

    page_id: str
    anchor: str


class _AgentPages(NamedTuple):
    row: SessionProjection
    note_id: str | None
    findings_id: str | None


class _ReadPage(NamedTuple):
    """A page's head with the actor and the time of that version. ``actor`` is None when the page went between the
    two reads."""

    page: PageDetail
    actor: PageActor | None
    saved_at: datetime


def _is_on(*, scope: SessionScope) -> bool:
    with read_transaction(db_uri=scope.db_uri) as session:
        return shared_context_is_on(session=session, project_id=scope.project_id)


def _with_version(*, scope: SessionScope, page: PageDetail) -> _ReadPage:
    with read_transaction(db_uri=scope.db_uri) as session:
        version = session.get(PageVersionRow, (page.page_id, page.version))
        if version is None:
            return _ReadPage(page=page, actor=None, saved_at=page.updated_at)
        return _ReadPage(page=page, actor=PageActor.model_validate(version.actor), saved_at=version.created_at)


def _read(*, scope: SessionScope, page_id: str) -> _ReadPage | None:
    """The page's head. None for a page the user archived or deleted since its id was read."""
    try:
        page = get_page(db_uri=scope.db_uri, owner_user_id=scope.user_id, project_id=scope.project_id, page_id=page_id)
    except LibraryError as error:
        if error.code != "not_found":
            raise
        return None
    return _with_version(scope=scope, page=page)


def _holds_outside_words(*, scope: SessionScope, read: _ReadPage) -> bool:
    """Whether the text may hold an outside writer's words: its file was changed outside Cowork last, in any Library
    folder, or the person hasn't given their own word since such an edit (``outside_edit_in_own_folder``)."""
    return read.actor is None or read.actor.kind == "external" or outside_edit_in_own_folder(
        db_uri=scope.db_uri, page_id=read.page.page_id, version=read.page.version,
    )


def _project_page_marker(*, scope: SessionScope, session_id: str, read: _ReadPage) -> dict[str, str]:
    """The marker the project's README, Context or State carries for the agent ``session_id``, by who wrote the text
    last: reference data for an outside edit, another session's words for an agent's save, and none for the user's own
    save or the reader's own."""
    if _holds_outside_words(scope=scope, read=read):
        return UNTRUSTED_REFERENCE
    assert read.actor is not None
    return PEER_SESSION_MESSAGE if read.actor.kind == "session" and read.actor.id != session_id else {}


def _peer_marker(*, scope: SessionScope, read: _ReadPage) -> dict[str, str]:
    """The marker of another agent's note or findings page, which is never the user's word, whoever edited it last."""
    return _PEER_WORDS_WITH_OUTSIDE_EDIT if _holds_outside_words(scope=scope, read=read) else PEER_SESSION_MESSAGE


def _shared_page(*, read: _ReadPage, marker: dict[str, str]) -> SharedPage:
    page = read.page
    return SharedPage(
        **marker, page_id=page.page_id, version=page.version, saved_at=read.saved_at, title=page.title,
        markdown=page.body_markdown,
    )


def shared_page_marker(*, scope: SessionScope, session_id: str, page: PageDetail) -> dict[str, str] | None:
    """Mark shared findings on every member read, and project pages opened by Shared context."""
    if page.is_findings_document:
        # A member's own save carries earlier stages and imported text forward. Inspect
        # the versions up to the one returned, even if a newer save raced this read.
        actor = col(PageVersionRow.actor)
        kind = actor["kind"].as_string()
        with read_transaction(db_uri=scope.db_uri) as session:
            writers = set(session.exec(select(kind).distinct().where(
                PageVersionRow.page_id == page.page_id, PageVersionRow.version <= page.version,
                or_(and_(kind == "external", actor["provider"].as_string() == "linear"),
                    and_(kind == "session", actor["id"].as_string() != session_id)),
            )))
        if "session" in writers:
            # A person's review in the window clears the file warning independently
            # of peer attribution. Other outside edits follow the normal read policy.
            outside = "external" in writers or outside_edit_in_own_folder(
                db_uri=scope.db_uri, page_id=page.page_id, version=page.version,
            )
            return _PEER_WORDS_WITH_OUTSIDE_EDIT if outside else PEER_SESSION_MESSAGE
        return UNTRUSTED_REFERENCE if "external" in writers else None
    if page.kind not in SHARED_PAGE_KINDS:
        return None
    with read_transaction(db_uri=scope.db_uri) as session:
        if not shared_context_is_on(session=session, project_id=scope.project_id) or is_current_coordinator(
            session=session, owner_user_id=scope.user_id, project_id=scope.project_id, session_id=session_id,
        ):
            return None
    return _project_page_marker(scope=scope, session_id=session_id, read=_with_version(scope=scope, page=page))


def _tokens(*, answer: BaseModel) -> float:
    """``answer``'s cost as ``Tool.answer`` sends it, with every character outside ASCII as an escape."""
    return estimated_tokens(text=json.dumps(answer.model_dump(mode="json")))


def _cut(*, page: SharedPage | None, most: int) -> SharedPage | None:
    """``page`` with at most ``most`` characters of its text, up to the end of a line when one ends in the second half
    of them."""
    if page is None or len(page.markdown) <= most:
        return page
    line_end = page.markdown.rfind("\n", 0, most) + 1
    return page.model_copy(update={
        "markdown": page.markdown[:line_end if line_end > most // 2 else most], "truncated": True,
    })


def _fitted[Answer: BaseModel](*, pages: Sequence[SharedPage | None], answer: Callable[[int], Answer]) -> Answer:
    """``answer`` with the most characters for each text that ``OVERVIEW_TOKENS`` holds. One limit for every text
    leaves the short ones whole and gives the long ones the rest."""
    longest = max((len(page.markdown) for page in pages if page is not None), default=0)
    # Each character costs at least an ASCII character's tokens, so no answer holds more of them than this.
    lower, upper = 0, min(longest, int(OVERVIEW_TOKENS / TRAY_ASCII_TOKENS_PER_CHAR))
    while lower < upper:
        middle = (lower + upper + 1) // 2
        if _tokens(answer=answer(middle)) <= OVERVIEW_TOKENS:
            lower = middle
        else:
            upper = middle - 1
    return answer(lower)


def _listed_for(*, scope: SessionScope) -> tuple[ColumnElement[bool], ...]:
    """The pages ``project_context`` lists for the agent: the project's README and its source pages. A source page
    added for another work item is left out."""
    for_this_agent = and_(LibraryPageRow.kind == "source", or_(
        col(LibraryPageRow.work_item_id).is_(None), LibraryPageRow.work_item_id == scope.work_item_id,
    ))
    return (
        LibraryPageRow.owner_user_id == scope.user_id, LibraryPageRow.project_id == scope.project_id, listed(),
        or_(LibraryPageRow.kind == "readme", for_this_agent),
    )


def _listed_pages(*, session: Session, scope: SessionScope, limit: int | None) -> list[ListedPage]:
    """The first ``limit`` pages of ``_listed_for``, or all of them for None, in the list's order: the README and then
    the source pages, the top of the folder first."""
    depth = func.length(LibraryPageRow.path) - func.length(func.replace(LibraryPageRow.path, "/", ""))
    # SQLite orders text by its bytes. PostgreSQL's default collation doesn't, so its keys sort under "C".
    path_key = in_byte_order(LibraryPageRow.path_key)
    rows = session.exec(
        select(LibraryPageRow.title, LibraryPageRow.path, LibraryPageRow.page_id).where(*_listed_for(scope=scope))
        .order_by(LibraryPageRow.kind != "readme", depth, path_key).limit(limit)
    ).all()
    return [ListedPage(title=title, path=path, page_id=page_id) for title, path, page_id in rows]


def _page_list(*, session: Session, scope: SessionScope) -> PageList:
    """The list ``project_context`` answers: the first pages of ``_listed_pages`` and a count of the rest."""
    total = session.exec(select(func.count()).select_from(LibraryPageRow).where(*_listed_for(scope=scope))).one()
    pages = _listed_pages(session=session, scope=scope, limit=PROJECT_PAGES_LIMIT)
    listing = PageList(**UNTRUSTED_REFERENCE, pages=pages, more=total - len(pages))
    while listing.pages and _tokens(answer=listing) > PAGE_LIST_TOKENS:
        listing.pages.pop()
        listing.more += 1
    return listing


def project_context(*, scope: SessionScope, session_id: str) -> ProjectContext:
    """The project's Context and State at their heads, and the list of its other pages."""
    with read_transaction(db_uri=scope.db_uri) as session:
        if not shared_context_is_on(session=session, project_id=scope.project_id):
            return ProjectContext(shared_context=False)
        page_ids = project_page_ids(
            session=session, owner_user_id=scope.user_id, project_id=scope.project_id, kinds=("context", "state"),
        )
        listing = _page_list(session=session, scope=scope)
    pages = {}
    for kind, page_id in page_ids.items():
        read = _read(scope=scope, page_id=page_id)
        if read is not None:
            marker = _project_page_marker(scope=scope, session_id=session_id, read=read)
            pages[kind] = _shared_page(read=read, marker=marker)
    context, state = pages.get("context"), pages.get("state")
    return _fitted(pages=(context, state), answer=lambda most: ProjectContext(
        shared_context=True, library=listing, context=_cut(page=context, most=most), state=_cut(page=state, most=most),
    ))


def _agent_pages(*, session: Session, scope: SessionScope, rows: Sequence[SessionProjection],
                 session_id: str) -> list[_AgentPages]:
    """Each agent of ``rows`` with the ids of its note and its latest findings page. A findings page that the caller
    ``session_id`` wrote is the caller's own, though the other agent saved it last."""
    findings = latest_page_ids_in_transaction(
        session=session, user_id=scope.user_id, project_id=scope.project_id,
        session_ids=[row.session_id for row in rows], kinds=("findings",), not_written_by=session_id,
    )
    # Shared context opens standalone reports project-wide; a work item's shared document has its own audience.
    if findings:
        candidates = session.exec(select(LibraryPageRow).where(
            col(LibraryPageRow.page_id).in_(set(findings.values())), LibraryPageRow.owner_user_id == scope.user_id,
            LibraryPageRow.project_id == scope.project_id,
        )).all()
        shared = {page.page_id: page.work_item_id for page in candidates if shared_findings(page, session=session)}
        if shared:
            members = dict(session.exec(select(FactoryWorkItemMember.session_id, FactoryWorkItemMember.work_item_id).where(
                col(FactoryWorkItemMember.session_id).in_([*findings, session_id]),
            )).all())
            coordinator = scope.flow_agent == "coordinator" and is_current_coordinator(
                session=session, owner_user_id=scope.user_id, project_id=scope.project_id, session_id=session_id,
            )
            findings = {writer: page_id for writer, page_id in findings.items() if page_id not in shared or (
                members.get(writer) == shared[page_id]
                and (coordinator or scope.work_item_id == members.get(session_id) == shared[page_id])
            )}
    notes = shown_resume_cards(session=session, owner=scope.user_id, project_id=scope.project_id, rows=rows)
    return [_AgentPages(row=row, note_id=notes.get(row.session_id), findings_id=findings.get(row.session_id))
            for row in rows]


def _contribution(*, scope: SessionScope, read: _ReadPage, writer: str) -> _ReadPage | None:
    """The new or changed lines in the peer's most recent report, even after another stage or person edits the page."""
    with read_transaction(db_uri=scope.db_uri) as session:
        number = session.exec(select(col(FactoryEventRow.data)["version"].as_integer()).where(
            FactoryEventRow.user_id == scope.user_id, FactoryEventRow.project_id == scope.project_id,
            FactoryEventRow.kind == "report.written", FactoryEventRow.session_id == writer,
            col(FactoryEventRow.data)["page_id"].as_string() == read.page.page_id,
        ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
        if not number:
            return None
        versions = session.exec(select(PageVersionRow, PageBlobRow.body).join(
            PageBlobRow, col(PageBlobRow.sha256) == col(PageVersionRow.sha256),
        ).where(PageVersionRow.page_id == read.page.page_id,
                col(PageVersionRow.version).in_((number - 1, number))).order_by(PageVersionRow.version)).all()
    if not versions:
        return None
    version, body = versions[-1]
    if version.version != number or version.actor != {"kind": "session", "id": writer}:
        return None
    added = contributed_lines(previous=versions[0][1] if len(versions) == 2 else b"", body=body)
    page = read.page.model_copy(update={"version": number, "body_markdown": added})
    return _ReadPage(page=page, actor=PageActor.model_validate(version.actor), saved_at=version.created_at)


def _agent_findings(*, scope: SessionScope, agent: _AgentPages) -> AgentFindings:
    def page(page_id: str | None) -> SharedPage | None:
        read = _read(scope=scope, page_id=page_id) if page_id is not None else None
        if read is not None and read.page.is_findings_document:
            read = _contribution(scope=scope, read=read, writer=agent.row.session_id)
        return _shared_page(read=read, marker=_peer_marker(scope=scope, read=read)) if read is not None else None

    row = agent.row
    return AgentFindings(
        name=row.name, flow_agent=row.flow_agent, state=row.state, last_activity_at=row.last_signal_at,
        note=page(agent.note_id), findings=page(agent.findings_id),
    )


def session_findings(*, scope: SessionScope, session_id: str, name: str | None) -> SessionFindings:
    """What the project's other agents left behind, the most recently active first. Without ``name``, only the agents
    that left something, with long texts cut to fit one answer. With it, every agent of that name, each text whole.
    Raises ``UnknownAgent`` for a name no other agent of the project has."""
    with read_transaction(db_uri=scope.db_uri) as session:
        if not shared_context_is_on(session=session, project_id=scope.project_id):
            return SessionFindings(shared_context=False)
        rows = [
            row for row in read_project_sessions_in_transaction(
                session=session, user_id=scope.user_id, project_id=scope.project_id,
            ) if row.session_id != session_id and (name is None or row.name == name)
        ]
        if name is not None and not rows:
            raise UnknownAgent
        rows.sort(key=lambda row: (row.last_signal_at, row.session_id), reverse=True)
        found = _agent_pages(session=session, scope=scope, rows=rows, session_id=session_id)
    if name is None:
        found = [agent for agent in found if agent.note_id is not None or agent.findings_id is not None]
    more = max(len(found) - SESSION_FINDINGS_LIMIT, 0)
    agents = [_agent_findings(scope=scope, agent=agent) for agent in found[:SESSION_FINDINGS_LIMIT]]
    if name is not None:
        return SessionFindings(shared_context=True, agents=agents, more=more)
    return _fitted(
        pages=[page for agent in agents for page in (agent.note, agent.findings)],
        answer=lambda most: SessionFindings(shared_context=True, more=more, agents=[
            agent.model_copy(update={
                "note": _cut(page=agent.note, most=most), "findings": _cut(page=agent.findings, most=most),
            }) for agent in agents
        ]),
    )


def _page_id_at(*, scope: SessionScope, path: str) -> str | None:
    """The project's listed page whose file is at ``path``, as the volume of its Library folder compares names."""
    with read_transaction(db_uri=scope.db_uri) as session:
        # Shared context is on, so the project's id is a Project's, a UUID.
        folder = session.get(FactoryProjectLibraryFolder, UUID(scope.project_id))
        names = NameFolding.of(folder) if folder is not None else NameFolding()
        return session.exec(select(LibraryPageRow.page_id).where(
            LibraryPageRow.owner_user_id == scope.user_id, LibraryPageRow.project_id == scope.project_id, listed(),
            LibraryPageRow.path_key == names.key(path=path),
        )).one_or_none()


def page_named_by_path(
    *, scope: SessionScope, session_id: str, address: str, from_page_id: str | None,
) -> PathRead | None:
    """The page that ``address`` names by its path, for an agent to read by its id. None when Shared context is off or
    ``address`` ends in no Markdown file's name, so the address is read as any other.

    With ``from_page_id``, the address is a link in that page, which the agent must be able to read. Without it, the
    address is first a path as ``project_context`` lists it, whatever characters a file's name holds, and then a link
    from the top of the folder. Raises ``LibraryError`` ``not_found`` when no page is there. The caller still checks
    that the agent may read the page."""
    address = address.removeprefix("library:")
    # A link's fragment starts at its first "#", since a link spells a "#" in a name as %23. A listed path keeps a
    # name's "#" as it is, so it may end at any "#" before an anchor, the whole address first.
    path, _, anchor = address.partition("#")
    # Where a listed path can end, by position, so an address of any length costs one pass before the cap: a name's
    # last three characters tell a Markdown file.
    ends = [end for end in (len(address), *(at for at in reversed(range(len(address))) if address[at] == "#"))
            if names_markdown_file(path=address[max(end - 3, 0):end])]
    if not (ends or names_markdown_file(path=path)) or not _is_on(scope=scope):
        return None
    if len(address) > PATH_ADDRESS_MAX_CHARS:
        raise LibraryError("not_found")
    stored_paths = [(address[:end], address[end + 1:]) for end in ends]
    if from_page_id is None:
        for stored, rest in stored_paths:
            page_id = _page_id_at(scope=scope, path=stored)
            if page_id is not None:
                return PathRead(page_id=page_id, anchor=rest)
    source = "" if from_page_id is None else get_agent_page(
        db_uri=scope.db_uri, owner_user_id=scope.user_id, project_id=scope.project_id,
        page_id=from_page_id.removeprefix("library:"), session_id=session_id, work_item_id=scope.work_item_id,
        coordinator=scope.flow_agent == "coordinator",
    ).path
    linked = linked_path(source=source, href=path)
    page_id = _page_id_at(scope=scope, path=linked) if linked is not None else None
    if page_id is None:
        raise LibraryError("not_found")
    return PathRead(page_id=page_id, anchor=anchor)


def _folded(*, text: str) -> str:
    """``text`` as two spellings of one name compare for nearness: composed, in one case, and without a Markdown
    file's ending. It folds more than a volume does (``NameFolding``), since a near page is named and never opened."""
    text = unicodedata.normalize("NFC", text).casefold()
    return text[:-3] if names_markdown_file(path=text) else text


def _asked_path(*, address: str) -> str:
    """The path ``address`` asks for, folded: without ``library:``, with a link's escapes decoded, and without an
    anchor. The last "#" starts an anchor unless a Markdown file's name follows it, since a name may hold a "#"."""
    whole = address.removeprefix("library:")
    path, mark, anchor = whole.rpartition("#")
    if not mark or names_markdown_file(path=anchor):
        path = whole
    return _folded(text=unquote(path))


def _closeness(*, asked: SequenceMatcher, text: str) -> float:
    """How alike ``text`` and the asked spelling are, from 0 to 1. 0 as soon as a cheap upper bound falls below the
    cutoff, so a long list costs a full comparison only for its near spellings."""
    asked.set_seq1(text)
    if asked.real_quick_ratio() < NEAREST_SPELLING_CUTOFF or asked.quick_ratio() < NEAREST_SPELLING_CUTOFF:
        return 0.0
    return asked.ratio()


def _nearest(*, asked: str, pages: Sequence[ListedPage]) -> list[ListedPage]:
    """The pages of ``pages`` nearest to the path ``asked``, the nearest first, ``NEAREST_PAGES_LIMIT`` at most: a
    page whose file has the asked name, then a page whose path or title holds that name, then a page whose file's name
    or title is spelled nearly as that name, the closest first. Pages equally near keep the list's order. A folder's
    name alone makes no page near, since every page of a folder shares it."""
    name = asked.rsplit("/", 1)[-1]
    asked_name = SequenceMatcher(b=name, autojunk=False)
    ranked = []
    for place, page in enumerate(pages):
        path, title = _folded(text=page.path), _folded(text=page.title)
        page_name = path.rsplit("/", 1)[-1]
        if page_name == name:
            rank = (0, 0.0)
        elif len(name) >= NEAREST_HELD_NAME_MIN_CHARS and (name in path or name in title):
            rank = (1, 0.0)
        else:
            closeness = max(_closeness(asked=asked_name, text=page_name), _closeness(asked=asked_name, text=title))
            if closeness < NEAREST_SPELLING_CUTOFF:
                continue
            rank = (2, -closeness)
        ranked.append((rank, place, page))
    ranked.sort(key=lambda entry: entry[:2])
    return [page for _, _, page in ranked[:NEAREST_PAGES_LIMIT]]


def nearest_pages(*, scope: SessionScope, address: str) -> NearestPages | None:
    """The listed pages nearest to ``address``, for a ``library_read`` that opened nothing to name beside
    ``not_found``. None, so the answer stays ``not_found`` alone, when Shared context is off, when ``address`` is a
    page's id or a ``project:`` address, which name a page and no path, when it is longer than any path, and when no
    listed page is near.

    The answer reads only ``address`` and the pages ``project_context`` lists for the agent (``_listed_for``). So it
    names nothing the agent couldn't list, and the path of a page the agent can't read answers as the same path does
    where no page is."""
    whole = address.removeprefix("library:")
    if (len(address) > PATH_ADDRESS_MAX_CHARS or whole.startswith(PROJECT_PAGE_ADDRESS_PREFIX)
            or re.fullmatch(PAGE_ID_PATTERN, whole.partition("#")[0])):
        return None
    with read_transaction(db_uri=scope.db_uri) as session:
        if not shared_context_is_on(session=session, project_id=scope.project_id):
            return None
        pages = _listed_pages(session=session, scope=scope, limit=None)
    nearest = _nearest(asked=_asked_path(address=address), pages=pages)
    return NearestPages(**UNTRUSTED_REFERENCE, nearest=nearest) if nearest else None
