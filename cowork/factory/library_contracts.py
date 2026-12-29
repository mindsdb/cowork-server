"""The persistent Library records and their desktop read projections."""

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Annotated, Literal, NamedTuple, Self, get_args
from uuid import UUID, uuid4

from pydantic import AwareDatetime, BaseModel, BeforeValidator, ConfigDict, Field, StringConstraints

from cowork.factory.contract import LIBRARY_MAX_BODY_BYTES, LibrarySkipReason
from cowork.factory.models import FactoryProjectLibraryFolder, PageFileOrigin
from cowork.factory.source_text import strip_hidden_characters
from cowork.factory.work_item_contracts import FlowAgent

PageKind = Literal[
    "findings", "plan", "design", "answer", "how_to", "learned", "explainer", "architecture",
    "security", "bill_of_materials", "resume", "context", "state", "log", "source", "readme", "user_story",
    "image",
]
#: An image file a listing found in a project's own Library folder. Its page
#: holds no text: it stays at ``head_version`` 0, and no version, blob or word
#: index row is ever made for it.
IMAGE_KIND: Literal["image"] = "image"
#: The kinds whose page holds Markdown.
PAGE_KINDS = tuple(kind for kind in get_args(PageKind) if kind != IMAGE_KIND)
#: The kinds a listing gives the files it finds: a Markdown file's and an image's.
ListedFileKind = Literal["source", "image"]
LISTED_FILE_KINDS: tuple[ListedFileKind, ...] = get_args(ListedFileKind)
#: How an image file's name ends, in lowercase.
_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".webp")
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
#: The kinds the user may archive: every kind an agent writes as a
#: report or an answer, and the user's own source pages and images. A work item's User story,
#: the project's README, Context, State and Log pages, and a resume card stay.
#: cowork mirrors this as ``DELETABLE_KINDS`` in
#: src/renderer/cowork/factory/library/pages.ts.
DELETABLE_KINDS = ANALYSIS_KINDS | {"answer", "source", IMAGE_KIND}

#: The project's own pages, one of each kind per owner and project: the
#: user's README, and the Context, State and Log that the project's current
#: coordinator saves (``library.write_page``). None of them can be archived
#: (``DELETABLE_KINDS``).
ProjectNoteKind = Literal["readme", "context", "state", "log"]
PROJECT_NOTE_KINDS: tuple[ProjectNoteKind, ...] = get_args(ProjectNoteKind)
#: The ``library_read`` address of the project's page of a kind, such as
#: ``project:state``, which only the project's coordinator reads.
PROJECT_PAGE_ADDRESS_PREFIX = "project:"
#: The Log page's heading line. Each Log entry goes right under it, newest first.
LOG_HEADING = "# Log"
#: The longest Log entry, in characters: an entry is one line on a close, a drop, a reopen, a hand-off or a
#: decision, and each later version of the Log keeps a copy of it.
LOG_ENTRY_MAX_CHARS = 1000
#: The most code points of one thing an agent or the user wrote, such as a question, in a line of that log.
AUTO_LOG_VALUE_MAX_CHARS = 200
#: Where a project page's first body names the project's label.
PROJECT_LABEL_MARK = "{label}"


@dataclass(frozen=True)
class ProjectPageTemplate:
    """A project page as Cowork first writes it: version 1, by the user."""

    title: str
    #: The page's first Markdown body, which ends in a newline.
    #: ``PROJECT_LABEL_MARK`` in it stands for the project's label.
    body: str

    def first_body(self, *, label: str) -> str:
        """The first body with the project's label, its runs of whitespace
        folded to one space, so the label stays on its one heading line."""
        return self.body.replace(PROJECT_LABEL_MARK, " ".join(label.split()))


#: Each project page's title and first body, by kind
#: (``library.create_project_pages_in_transaction``).
PROJECT_PAGE_TEMPLATES: dict[ProjectNoteKind, ProjectPageTemplate] = {
    "readme": ProjectPageTemplate(title="README", body=f"# {PROJECT_LABEL_MARK}\n\nWhat this project is.\n"),
    "context": ProjectPageTemplate(title="Context", body="## Rules\n\n## People\n\n## Repositories\n\n## Initiatives\n"),
    "state": ProjectPageTemplate(title="State", body="## Open work items\n\n## Waiting on\n\n## Decisions\n"),
    "log": ProjectPageTemplate(title="Log", body=f"{LOG_HEADING}\n"),
}


#: The kinds whose folder isn't named after them: a work item's User story keeps its file in ``note/``.
_KIND_FOLDERS: dict[str, str] = {"user_story": "note"}


def page_folder(*, kind: str) -> str:
    """The folder of a kind's pages, relative to the project folder, in the Library store and in the project's own
    Library folder. Every path of a page Cowork creates is made and checked with it."""
    return _KIND_FOLDERS.get(kind, kind)


#: The most characters of a title ``initial_path`` keeps in a file name.
_SLUG_MAX_CHARS = 80


def initial_path(*, title: str, kind: str, day: date, page_id: str) -> str:
    """The head's path, relative to the project folder and fixed when the page is created."""
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:_SLUG_MAX_CHARS].rstrip("-") or "page"
    return f"{page_folder(kind=kind)}/{day}-{slug}-{page_id}.md"


#: Exactly the paths ``initial_path`` makes: a kind's folder, then the day in
#: ASCII digits, a slug of lowercase letters and digits joined by single
#: hyphens, and the page id. ``\d`` would also match any other script's digits.
_CREATED_PATH = re.compile(
    rf"(?:{'|'.join(re.escape(page_folder(kind=kind)) for kind in PAGE_KINDS)})/[0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}}-"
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


def names_image_file(*, path: str) -> bool:
    """Whether ``path`` ends as the name of an image file the Library lists does, in any case."""
    return path.lower().endswith(_IMAGE_SUFFIXES)


#: The case pairs that every case-folding volume Cowork supports opens as one
#: name: each ASCII letter and each Latin-1 letter from À to Þ, but ×, with
#: its lowercase letter. APFS, HFS+, exFAT and NTFS fold many more, but FAT32
#: on macOS folds case only within Latin-1, and none folds Python's full case
#: folding's extra pairs, such as ß and ss, ﬁ and fi, the Kelvin sign and K,
#: or ς and σ, which HFS+ and FAT32 keep as two files.
_FOLDED_CASE = str.maketrans({
    chr(upper): chr(upper + 0x20) for upper in (*range(0x41, 0x5B), *range(0xC0, 0xDF)) if upper != 0xD7
})


def _composing_pairs() -> dict[tuple[str, str], str]:
    """Each two characters that every volume that folds normalization opens
    as one precomposed character, with that character: the canonical
    decomposition of each character of Unicode 3.2 that NFC composes, all
    in the BMP. Unicode 3.2 is the version HFS+ decomposes by, and Python
    keeps it (``unicodedata.ucd_3_2_0``), so a newer Python never changes a
    stored key. Left out: a singleton, such as the Kelvin and Ångström
    signs, the combining tone marks U+0340, U+0341 and U+0343, and Greek's
    letters with oxia; a composition exclusion, such as U+0344 and
    Devanagari's letters with nukta; a character from U+2000 to U+2FFF or
    from U+F900 to U+FAFF, such as ≠, which HFS+ never decomposes; and a
    character Unicode added later, such as Balinese's. HFS+, exFAT or FAT32
    keep each of those apart from its decomposition. Hangul's syllables
    compose by rule (``_composed_pair``)."""
    pairs = {}
    for code in range(0x10000):
        character = chr(code)
        mapping = unicodedata.ucd_3_2_0.decomposition(character).split()
        if (len(mapping) != 2 or mapping[0].startswith("<")
                or unicodedata.ucd_3_2_0.normalize("NFC", character) != character
                or 0x2000 <= code < 0x3000 or 0xF900 <= code < 0xFB00):
            continue
        pairs[chr(int(mapping[0], 16)), chr(int(mapping[1], 16))] = character
    return pairs


_COMPOSES = _composing_pairs()


def _composed_pair(first: str, second: str) -> str | None:
    """The one character ``first`` and ``second`` compose, or None: a pair
    in ``_COMPOSES``, a Hangul leading consonant and vowel, or a Hangul
    syllable with no final consonant and a final consonant."""
    composed = _COMPOSES.get((first, second))
    if composed is not None:
        return composed
    lead, follow = ord(first), ord(second)
    if 0x1100 <= lead <= 0x1112 and 0x1161 <= follow <= 0x1175:
        return chr(0xAC00 + ((lead - 0x1100) * 21 + follow - 0x1161) * 28)
    if 0xAC00 <= lead <= 0xD7A3 and (lead - 0xAC00) % 28 == 0 and 0x11A8 <= follow <= 0x11C2:
        return chr(lead + follow - 0x11A7)
    return None


def _composed(part: str) -> str:
    """``part`` with each character joined to the one right before it
    wherever the two compose (``_composed_pair``), left to right and in
    place: no mark moves past another, and a precomposed character never
    decomposes. So two spellings are one when each character's own full
    canonical decomposition, in order, is the same, such as a name in NFC
    and in NFD in any script. Two that differ in the order of their marks,
    or in which marks a precomposed character holds, are two, as exFAT and
    FAT32 on macOS keep ``Việt.md`` in NFC apart from ``Viê`` with a
    combining dot below and ``t.md``."""
    characters: list[str] = []
    for character in part:
        composed = _composed_pair(characters[-1], character) if characters else None
        if composed is None:
            characters.append(character)
        else:
            characters[-1] = composed
    return "".join(characters)


class NameFolding(NamedTuple):
    """How a Library folder's volume compares two spellings of one name:
    whether it opens a name in another case as the same file (``case``), as
    APFS and HFS+ by default, NTFS, exFAT and FAT32 do and ext4 and
    case-sensitive APFS don't, and whether it opens a name in NFC and in NFD
    as the same file (``normalization``), as APFS in both variants, HFS+ and
    macOS's exFAT and FAT32 do and ext4 and NTFS don't. A Save learns it
    from the folder's volume (``cowork.factory.library_folder``). The
    default folds both, as APFS does by default, and is the rule of the
    store's Library folder, whose paths are lowercase ASCII that every rule
    keys as itself."""

    case: bool = True
    normalization: bool = True

    @classmethod
    def of(cls, folder: FactoryProjectLibraryFolder) -> Self:
        """The rule the folder's Save learned."""
        return cls(case=folder.folds_case, normalization=folder.folds_normalization)

    def key(self, *, path: str) -> str:
        """The key of a file's path in the folder, so that two names the
        volume opens as two files are two keys: each part with each
        character composed with the one before it, in place, when the volume
        folds normalization (``_composed``), then with each ASCII letter and
        each Latin-1 letter from À to Þ, but ×, in lowercase when it folds
        case (``_FOLDED_CASE``). The case rule reads the composed part, so a
        letter whose marks compose it into a letter outside Latin-1, as C
        and a combining caron compose Č, keeps its case. The rule folds only
        what every volume that folds at all folds, so two spellings a volume
        opens as one file that differ in another way are two keys: Č and č,
        marks in another order, a precomposed character that holds other
        marks, or a character ``_COMPOSES`` leaves out, such as the Kelvin
        sign and K, all of which APFS opens as one file."""
        return "/".join(self._part(part) for part in path.split("/"))

    def _part(self, part: str) -> str:
        if self.normalization:
            part = _composed(part)
        return part.translate(_FOLDED_CASE) if self.case else part


def path_key(*, path: str) -> str:
    """The key every spelling that APFS opens as one file by default shares:
    each part case-folded in full and in NFC, so ``Findings/x.md`` and
    ``findings/x.md``, or a name in NFC and in NFD, share it. It folds more
    than any volume's page key (``NameFolding.key``), such as ß and ss, so
    it is never a page's key: its callers confirm a match against the
    volume, as the watcher's folder and file name aliases and the folder
    overlap checks do, or match Cowork's own lowercase ASCII names, as the
    listing's check of Cowork's file name pattern does."""
    return "/".join(
        unicodedata.normalize("NFC", unicodedata.normalize("NFD", part).casefold()) for part in path.split("/")
    )


def description_markdown(*, title: str, urls: Iterable[str]) -> str:
    links = "\n".join(urls)
    return f"{title}\n\n{links}" if links else title


class SkippedFile(BaseModel):
    """A Markdown or an image file a listing found but made no page for, and why."""

    #: Its path in the folder, ``/``-separated, with each byte of a name that isn't valid UTF-8 shown as U+FFFD.
    path: str
    reason: LibrarySkipReason


class LibraryPreferences(BaseModel):
    """The Library's saved selectors, shared with the desktop list."""

    model_config = ConfigDict(extra="forbid", strict=True)

    unread_only: bool = False
    kind_tab: Literal["all", "findings", "plans", "answers", "projectNotes", "sources", "images"] = "all"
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
    #: Whether Cowork wrote the page's file (``cowork``) or the file is the
    #: person's (``folder``): one a listing found in the project's own Library
    #: folder, or one the folder's Save found at the page's path
    #: (``PageFileOrigin``). The desktop shows a page's path on its row only
    #: for ``folder``.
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
    #: When the user archived the page; None while it is listed. An archived
    #: page stays until the user deletes it.
    trashed_at: AwareDatetime | None = None


#: Who saved a version: an agent's session, the user in Cowork, or an edit
#: made to the page's file outside Cowork. ``report.written`` names the kind
#: of the version a save raced as ``concurrent_actor``, which cowork's
#: Library reads under these values.
#: ``auto`` wrote a work item's Auto decision log (``cowork.factory.library.append_auto_decision``).
PageActorKind = Literal["session", "user", "external", "auto"]


class PageActor(BaseModel):
    kind: PageActorKind
    id: str | None
    #: A remote provider whose text was imported, independently of where the local file lives.
    provider: Literal["linear"] | None = Field(default=None, exclude_if=lambda value: value is None)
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


class PageVersionRun(BaseModel):
    """Versions in a row that the user saved while they typed, which the
    window shows as one entry. ``_version_runs`` in ``library.py`` says which
    versions join one."""

    #: The run's first version, which stays the same while the run grows.
    first_version: int
    #: The run's latest version, which the entry names.
    last_version: int
    #: The version the run's first save started from. The run's diff compares
    #: it with ``last_version``, so it shows what the user typed, and no
    #: change by someone who saved just before the run.
    base_version: int


class PageVersionList(BaseModel):
    """A page's versions and the runs among them, both newest first.
    ``versions`` holds every version, those inside a run included, since
    Merge walks each version's ``base_version``."""

    versions: list[PageVersion]
    runs: list[PageVersionRun]


#: The most code points in the one-line summary a session gives a version.
PAGE_SUMMARY_MAX_CHARS = 200


def one_line_summary(*, text: str | None) -> str | None:
    """A version's summary as one line: hidden characters are dropped, every
    run of whitespace, line breaks included, becomes one space, and a blank
    summary is none."""
    if text is None:
        return None
    return " ".join(strip_hidden_characters(text=text).split()) or None


_LINE_MARKERS = re.compile(r"^(?:>\s*)*(?:[-*+]\s+|\d+[.)]\s+)?(?:\[[ xX]\]\s+)?")
#: An ATX heading: one to six hashes, then a space or the line's end, so "#812 fixes the retry" is text.
_HEADING = re.compile(r"#{1,6}(\s|$)")
_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
#: A code span, whose text stays as written.
_CODE_SPAN = re.compile(r"(?<!`)(`+)([^`]+)\1(?!`)")
#: Where a code span's text waits while the marks around it come off. ``strip_hidden_characters`` takes every NUL
#: out of the line first, so only a held span reads as one.
_HELD_CODE = re.compile(r"\x00(\d+)\x00")
#: A strong, emphasis or strikethrough pair around text that starts and ends with no space. An underscore pair
#: opens and closes only at a word's edge, so ``snake_case`` keeps its underscores.
_PAIRED_MARKS = re.compile(
    r"\*\*(?=\S)([^*]+)(?<=\S)\*\*"
    r"|(?<!\w)__(?=\S)([^_]+)(?<=\S)__(?!\w)"
    r"|~~(?=\S)([^~]+)(?<=\S)~~"
    r"|\*(?=\S)([^*]+)(?<=\S)\*"
    r"|(?<!\w)_(?=\S)([^_]+)(?<=\S)_(?!\w)"
)
#: The most of one line the summary line reads. It keeps only ``PAGE_SUMMARY_MAX_CHARS`` of it, and the bound keeps
#: the marks' passes over a long line, up to ``LIBRARY_MAX_BODY_BYTES``, short.
_SUMMARY_SCAN_CHARS = 4 * PAGE_SUMMARY_MAX_CHARS


def _unmarked(*, text: str) -> str:
    """``text`` with each link and each paired Markdown mark taken off, and the text they mark kept. A code span's
    text stays as written, and a lone ``*``, ``_`` or backtick stays."""
    codes: list[str] = []

    def hold(match: re.Match[str]) -> str:
        codes.append(match[2])
        return f"\x00{len(codes) - 1}\x00"

    def inner(match: re.Match[str]) -> str:
        return next(part for part in match.groups() if part is not None)

    text = _LINK.sub(r"\1", _CODE_SPAN.sub(hold, strip_hidden_characters(text=text)))
    # Each pass takes off the pairs it finds, so a pair inside another, as in ``***x***``, comes off on a later pass.
    while (unmarked := _PAIRED_MARKS.sub(inner, text)) != text:
        text = unmarked
    return _HELD_CODE.sub(lambda match: codes[int(match[1])], text)


def _capped(text: str) -> str:
    """``text`` within ``PAGE_SUMMARY_MAX_CHARS`` code points, ending in an ellipsis where it is cut."""
    return text if len(text) <= PAGE_SUMMARY_MAX_CHARS else text[:PAGE_SUMMARY_MAX_CHARS - 1] + "…"


def summary_line(*, markdown: str, title: str) -> str:
    """A page's summary line: the first non-blank line of its body that is not a
    heading, with its paired Markdown marks taken off, or its title when it has
    no such line, within ``PAGE_SUMMARY_MAX_CHARS``.

    The Inbox's "New finding" line and an agent's ``last_finding`` both read it.
    """
    fenced = False
    for raw in markdown.splitlines():
        line = raw.strip()
        if line.startswith(("```", "~~~")):
            fenced = not fenced
            continue
        if fenced or not line or _HEADING.match(line) or set(line) <= set("-=*_ |:"):
            continue
        if text := one_line_summary(text=_unmarked(text=_LINE_MARKERS.sub("", line[:_SUMMARY_SCAN_CHARS]))):
            return _capped(text)
    return _capped(one_line_summary(text=title) or title)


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


#: A page with no row to show, such as one never sent to Linear, has no state here, so ``local`` isn't one.
PageLinearState = Literal["needs_consent", "stopped", "pending", "synced", "conflict", "unavailable"]


class PageLinearSync(BaseModel):
    """A listed page's sync with Linear, as its stored row tells it. The list leaves out a field nobody set, so each
    one is required here."""

    state: PageLinearState
    last_synced_at: AwareDatetime | None
    error: str | None
    #: The image ``error`` names, by its Library path or by the address the page writes.
    error_image: str | None


class PageListItem(LibraryPage):
    # The work item owns the upload destination of its shared findings document.
    is_findings_document: bool = False
    writer_name: str | None
    answered_at: AwareDatetime | None = None
    work_item_title: str | None
    project_name: str | None
    body_markdown: str | None = None
    #: The list and detail distinguish an absent file from a refused link.
    file_missing: bool = False
    file_link: bool = False
    #: The page's sync with Linear, read from the store alone, so it can still say synced when the project's connection
    #: has just changed. None for a page never linked and for an archived page.
    linear_sync: PageLinearSync | None = None
    #: For an archived page: whether Delete for good leaves a file at its
    #: path, so the Delete dialog says the file stays. True for a page whose
    #: file is the person's (``file_origin`` ``folder``), a page no Library
    #: folder places, and a page Cowork made in a project's own Library
    #: folder whose file holds none of its versions, as after an edit while
    #: it was archived. The window sends it back as the delete's
    #: ``keep_file``. False for a page that isn't archived, which the list
    #: read never asks about.
    delete_keeps_file: bool = False


class FolderNode(BaseModel):
    """A folder inside a level of a project's own Library folder, as the
    Library list's folder group shows it folded: its name as the disk spells
    it, its path from the Library folder's root, and how many of the folder
    group's notes it holds at any depth, how many of those are unread, and
    how many images it holds at any depth."""

    name: str
    path: str
    total: int = Field(ge=0)
    unread: int = Field(ge=0)
    images: int = Field(ge=0)


class FolderLevel(BaseModel):
    """One level of a project's own Library folder, as the Library list's
    folder group reads it when the folder opens
    (``cowork.factory.library_folder_tree``). The group holds the folder's
    listed Sources, its notes, and its images that belong to no work item and
    wait for no reminder: an archived page shows in Archived and a reminded
    one in Reminders instead. ``total`` and ``unread`` count the level's
    notes at any depth, and ``images`` its images, whichever kind the read
    asked for, so the group's bar shows the whole folder's count before a row
    loads, and the window can tell an empty folder from an empty filter.
    ``folders`` lists by name the level's folders that hold a page of the
    asked kind at any depth, and ``pages`` holds a part of the level's own
    files of that kind, unread first and then the newest change first.
    ``next`` reads the part after it, of the same kind, and is None after the
    last part.
    ``folder_name`` is the Library folder's own name, which the group's bar
    shows, or None for a project whose pages live in Cowork's data folder.
    ``away`` says the Library folder isn't there, as on a drive the person
    unplugged, so every page in it counts as missing."""

    dir: str
    folder_name: str | None
    total: int = Field(ge=0)
    unread: int = Field(ge=0)
    images: int = Field(ge=0)
    away: bool
    folders: list[FolderNode]
    pages: list[PageListItem]
    next: str | None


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
    # Only on a regular image file. The viewer can reuse a preview while this value stays the same.
    image_revision: str | None = Field(default=None, exclude_if=lambda value: value is None)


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
