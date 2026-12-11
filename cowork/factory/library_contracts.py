"""The persistent Library records and their desktop read projections."""

import re
import unicodedata
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from typing import Annotated, Literal, Self, get_args
from uuid import UUID, uuid4

from pydantic import AwareDatetime, BaseModel, BeforeValidator, ConfigDict, Field, StringConstraints, model_validator

from cowork.factory.contract import LIBRARY_MAX_BODY_BYTES
from cowork.factory.models import PageFileOrigin
from cowork.factory.source_text import strip_hidden_characters
from cowork.factory.work_item_contracts import FlowAgent

PageKind = Literal[
    "findings", "plan", "design", "answer", "how_to", "learned", "explainer", "architecture",
    "security", "bill_of_materials", "resume", "context", "state", "log", "source", "readme", "note",
]
PAGE_KINDS = get_args(PageKind)
#: cowork mirrors this as ``ANALYSIS_KINDS`` in
#: src/renderer/cowork/factory/library/pages.ts.
ANALYSIS_KINDS = frozenset({
    "findings", "plan", "design", "how_to", "learned", "explainer", "architecture", "security", "bill_of_materials",
})
#: A page's id: ``pg_`` and 32 lowercase hex digits, as ``cowork.factory.library._new_page`` makes it.
#: cowork mirrors this as ``LIBRARY_PAGE_ID_PATTERN`` in src/shared/factory-contract.ts.
PAGE_ID_PATTERN = r"^pg_[0-9a-f]{32}$"
#: A page id that a request or an event carries, checked against ``PAGE_ID_PATTERN``.
PageId = Annotated[str, StringConstraints(pattern=PAGE_ID_PATTERN)]
#: The kinds the user may move to the Trash: every kind an agent writes as a
#: report or an answer, and the user's own source pages. A work item's note,
#: the project's README, Context, State and Log pages, and a resume card stay.
#: cowork mirrors this as ``DELETABLE_KINDS`` in
#: src/renderer/cowork/factory/library/pages.ts.
DELETABLE_KINDS = ANALYSIS_KINDS | {"answer", "source"}
#: How long a page stays in the Trash before the purge removes it for good.
TRASH_RETENTION = timedelta(days=30)


#: The most characters of a title ``initial_path`` keeps in a file name.
_SLUG_MAX_CHARS = 80


def initial_path(*, title: str, kind: str, day: date, page_id: str) -> str:
    """The head's path, relative to the project folder and fixed when the page is created."""
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:_SLUG_MAX_CHARS].rstrip("-") or "page"
    return f"{kind}/{day}-{slug}-{page_id}.md"


#: Exactly the paths ``initial_path`` makes: a kind's folder, then the day in
#: ASCII digits, a slug of lowercase letters and digits joined by single
#: hyphens, and the page id. ``\d`` would also match any other script's digits.
_CREATED_PATH = re.compile(
    rf"(?:{'|'.join(map(re.escape, PAGE_KINDS))})/[0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}}-"
    r"(?P<slug>[a-z0-9]+(?:-[a-z0-9]+)*)-(?P<page_id>pg_[0-9a-f]{32})\.md"
)


def created_page_id(*, path: str) -> str | None:
    """The page id in a path ``initial_path`` makes, or None for any other
    path. A file at such a path in a project's own Library folder is one
    Cowork created; a person's own file names no page id."""
    match = _CREATED_PATH.fullmatch(path)
    if match is None or len(match["slug"]) > _SLUG_MAX_CHARS:
        return None
    return match["page_id"]


def path_key(*, path: str) -> str:
    """The key two spellings of one file's path share: each part case-folded
    and in one Unicode normalization. macOS's APFS compares names case- and
    normalization-insensitively, so ``Findings/x.md`` and ``findings/x.md``,
    or a name in NFC and the same name in NFD, open the same file there.
    Each part is decomposed before it is folded and composed after, since
    folding a composed character can leave it decomposed."""
    return "/".join(
        unicodedata.normalize("NFC", unicodedata.normalize("NFD", part).casefold()) for part in path.split("/")
    )


def description_markdown(*, title: str, urls: Iterable[str]) -> str:
    links = "\n".join(urls)
    return f"{title}\n\n{links}" if links else title


class LibraryPreferences(BaseModel):
    """The Library's saved selectors, shared with the desktop list."""

    model_config = ConfigDict(extra="forbid", strict=True)

    unread_only: bool = False
    kind_tab: Literal["all", "findings", "plans", "answers", "projectNotes", "sources"] = "all"
    work_item_id: Annotated[str, Field(min_length=1)] | None = None


class PageReminder(BaseModel):
    until: AwareDatetime


def reminder_timestamp(*, at: datetime) -> str:
    """Store UTC with fixed precision, so SQLite can order the indexed JSON times."""
    return at.astimezone(UTC).isoformat(timespec="microseconds")


class LibraryPage(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    page_id: str
    project_id: str
    kind: PageKind
    title: str
    path: str
    #: Whether Cowork wrote the page's file (``cowork``) or a listing found it
    #: in the project's own Library folder (``folder``). The desktop shows a
    #: page's path on its row only for ``folder``.
    file_origin: PageFileOrigin
    writer_session_id: str | None
    writer_flow_agent: FlowAgent | None
    work_item_id: str | None
    head_version: int
    open_asks: int
    asked: str | None
    read_at: AwareDatetime | None
    remind_later: PageReminder | None = None
    docs_artifact_id: str | None
    created_at: AwareDatetime
    updated_at: AwareDatetime
    trashed_at: AwareDatetime | None = None
    #: When the purge removes a page in the Trash; None while it is listed.
    purge_at: AwareDatetime | None = None

    @model_validator(mode="after")
    def _purge_after_the_retention(self) -> Self:
        self.purge_at = None if self.trashed_at is None else self.trashed_at + TRASH_RETENTION
        return self


#: Who saved a version: an agent's session, the user in Cowork, or an edit
#: made to the page's file outside Cowork. ``report.written`` names the kind
#: of the version a save raced as ``concurrent_actor``, which cowork's
#: Library reads under these values.
PageActorKind = Literal["session", "user", "external"]


class PageActor(BaseModel):
    kind: PageActorKind
    id: str | None
    #: Display name of the suspected session at the time an outside edit was found.
    name: str | None = Field(default=None, exclude_if=lambda value: value is None)


class PageVersion(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    page_id: str
    version: int
    sha256: str
    base_version: int | None
    actor: PageActor
    summary: str | None
    restored_from: int | None
    created_at: AwareDatetime
    #: The launch name of the session that saved the version, which the version
    #: list and the one-version route fill (``_version_actor_name`` in
    #: ``library.py``). None for a user's or an outside edit's version, and left
    #: out of the answer then.
    actor_name: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The flow agent of that session's launch, such as ``start_work``, filled
    #: beside ``actor_name`` (``_version_actor_flow_agent``), so the window
    #: names the version by its agent's label, as it names a page's writer.
    #: None, and left out, where ``actor_name`` is.
    actor_flow_agent: FlowAgent | None = Field(default=None, exclude_if=lambda value: value is None)


#: The most code points in the one-line summary a session gives a version.
PAGE_SUMMARY_MAX_CHARS = 200


def one_line_summary(*, text: str | None) -> str | None:
    """A version's summary as one line: hidden characters are dropped, every
    run of whitespace, line breaks included, becomes one space, and a blank
    summary is none."""
    if text is None:
        return None
    return " ".join(strip_hidden_characters(text=text).split()) or None


def _folded_summary(value: object) -> object:
    return one_line_summary(text=value) if isinstance(value, str) else value


#: A version's summary, as a save from the editor and ``library_write`` take
#: it. It is folded to one line before the length check, so the limit counts
#: the line the Versions panel shows.
PageSummary = Annotated[Annotated[str, Field(max_length=PAGE_SUMMARY_MAX_CHARS)] | None, BeforeValidator(_folded_summary)]


class PageBlob(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    sha256: str
    body: Annotated[bytes, Field(max_length=LIBRARY_MAX_BODY_BYTES)]


#: An anchor's limits, in code points. cowork's anchor resolver
#: (src/renderer/cowork/factory/library/anchorResolver.ts) mirrors them under
#: the same names: a selection over ANCHOR_QUOTE_MAX keeps its first and last
#: ANCHOR_QUOTE_PART, and ANCHOR_CONTEXT_MAX of the text on each side.
ANCHOR_QUOTE_MAX = 500
ANCHOR_QUOTE_PART = 250
ANCHOR_CONTEXT_MAX = 32


class Anchor(BaseModel):
    page_id: str
    version: int = Field(ge=1)
    block_line: int = Field(ge=1)
    quote: str = Field(max_length=ANCHOR_QUOTE_MAX)
    end_quote: str | None = Field(default=None, max_length=ANCHOR_QUOTE_PART)
    prefix: str = Field(max_length=ANCHOR_CONTEXT_MAX)
    suffix: str = Field(max_length=ANCHOR_CONTEXT_MAX)
    block_id: None = None


class PageListItem(LibraryPage):
    writer_name: str | None
    answered_at: AwareDatetime | None = None
    work_item_title: str | None
    project_name: str | None
    body_markdown: str | None = None
    #: The list and detail distinguish an absent file from a refused link.
    file_missing: bool = False
    file_link: bool = False


class LibraryAttachment(BaseModel):
    """The attachment and directory verified when the source page was created."""

    name: str
    device: str
    inode: str
    directory_device: str
    directory_inode: str
    sha256: str


#: What the page's file held when the page was read. The body always comes
#: from the head version in the database. A link at the file or a directory
#: on its path returns ``link``. Other non-regular or absent files return
#: ``missing``. An unreadable file, invalid UTF-8, or a file larger than
#: ``LIBRARY_MAX_BODY_BYTES`` keeps its last saved version too.
PageFileState = Literal["ok", "missing", "link", "unreadable", "not_text", "too_large"]


class PageDetail(PageListItem):
    attachment: LibraryAttachment | None = None
    version: int
    body_markdown: str
    file_state: PageFileState = "ok"


class PageVersionDetail(PageVersion):
    """One stored version of a page, as the version route returns it."""

    body_markdown: str


class SourceText(BaseModel):
    """A Markdown or text file's text, kept as the page's body byte for byte."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["text"]
    markdown: str


class SourceThread(BaseModel):
    """Pasted text, which the page keeps quoted as source text."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["thread"]
    text: str = Field(min_length=1)


class SourceProjectFile(BaseModel):
    """A file the window uploaded to the Cowork project's root, named by its base name."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["project_file"]
    name: str = Field(min_length=1)


class SourcePageCreate(BaseModel):
    """What the window sends to add source material to a Cowork project's Library."""

    model_config = ConfigDict(extra="forbid")

    project_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    work_item_id: str | None = None
    request_id: UUID = Field(default_factory=uuid4)
    source: Annotated[SourceText | SourceThread, Field(discriminator="type")]


class PageWriteResult(BaseModel):
    page_id: str
    version: int
    concurrent_with: int | None
