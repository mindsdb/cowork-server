"""The user's standards, and Claude Code's memory folder.

A standard is a document of the user's own rules for one kind of work, kept
global in Cowork's home (``StandardsStore``) and versioned by the memory
slots' writer under ``STANDARDS_KEY`` (``memory_versions.save_standard``). Every save from Cowork records a
version, and the watcher records an edit made outside Cowork as one, which
opens a Keep or Revert card. A file that appears before the first save is such
an edit of an empty standard. An agent gets the newest version within
``STANDARD_MAX_BYTES`` of each standard its flow agent takes, after its
memory, whether memory is on or off. The Project's team sources can supply
the same standards, and instruction files, which follow the user's own
(``team_guidance``). An agent gets a team's standard only for a kind of which
the user's own holds no text.

Claude Code writes any Markdown file anywhere under its memory folder with no
permission ask. So the memory folder may not reach Cowork's private storage,
a folder or repository a Project registers, Factory's worktrees, another
agent's or tool's config folder, Claude Code's own config folder anywhere
but strictly inside its ``projects`` folder, or any Project's own Library
folder in any store of this build (``other_stores``), whose Markdown files
every start lists as source pages (``memory_folder_refusal``). Every
comparison follows links and matches by file identity
(``codex_config.within``), and the Library folder's by the Library folder's
own rule (``library_folder.overlaps_a_folder``). A launch and Settings take
the stored folder only while it still passes every rule
(``effective_memory_folder``).
"""

import json
import logging
import os
import posixpath
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple, get_args
from uuid import UUID

from sqlalchemy import func
from sqlmodel import Session, col, select

from cowork.coding.engines.codex_config import contains_private_storage, inside_private_storage, within
from cowork.coding.skill_library import TEAM_INSTRUCTIONS_MAX_BYTES
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory.contract import EXTRA_FOLDER_MAX_CHARS, STANDARD_MAX_BYTES
from cowork.factory.library_folder import overlaps_a_folder
from cowork.factory.memory_slot_files import SlotNotRegular, SlotTooLarge
from cowork.factory.models import FactoryProjectLibraryFolder, MemoryFolderRow, MemorySlotVersion, PageBlobRow
from cowork.factory.other_stores import ProjectFolder, other_stores_library_folders
from cowork.factory.project_extra_folders import (
    CLAUDE_CONFIG_NAME,
    CLAUDE_CONFIG_VARIABLE,
    folders_overlap,
    other_user_config_folders,
    overlap_folders,
)
from cowork.factory.standards_contract import MemoryFolderRefusal, MemoryFolders, Standard, StandardSource
from cowork.factory.team_guidance import NO_TEAM_GUIDANCE, MissingReason, MissingTeamFile, TeamFile, TeamGuidance
from cowork.factory.watched_files import STANDARDS_KEY, is_link
from cowork.factory.work_item_contracts import FlowAgent
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.harnesses.memory.registry import STANDARD_REGISTRY, StandardSlot
from cowork.harnesses.memory.store import StandardsStore
from cowork.services.projects import ProjectService

logger = logging.getLogger(__name__)

#: The flow agents that get each standard.
STANDARD_AGENTS: dict[StandardSlot, frozenset[FlowAgent]] = {
    StandardSlot.CODING: frozenset({"build", "review", "debug", "pr_review", "sub_session"}),
    StandardSlot.WRITING: frozenset(get_args(FlowAgent)),
    StandardSlot.REVIEW: frozenset({"review", "pr_review"}),
}
STANDARDS_HEADING = "# Your standards"
STANDARDS_PRECEDENCE = "Where one of your rules above conflicts with a standard, follow the rule."
#: The same rule for an Anton agent, whose memory follows its standards in the system prompt.
STANDARDS_BEFORE_MEMORY_PRECEDENCE = (
    "Where one of the rules in your memory below conflicts with a standard, follow the rule."
)
TEAM_STANDARDS_HEADING = "# Your team's standards"
TEAM_INSTRUCTIONS_HEADING = "# Your team's instructions"
#: The line under the first team heading, which puts the user's own rules and standards first.
TEAM_PRECEDENCE = (
    "These files come from the team sources this project switches on. Where one conflicts with a rule or a standard "
    "above, follow the rule or the standard above. A team standard comes before a team instruction file."
)
#: The same line for an Anton agent, whose memory follows its standards in the system prompt.
TEAM_BEFORE_MEMORY_PRECEDENCE = (
    "These files come from the team sources this project switches on. Where one conflicts with a standard above or a "
    "rule in your memory below, follow the standard or the rule. A team standard comes before a team instruction file."
)
#: What a ``Missing:`` line says of a team file the agent can't get.
_MISSING_BECAUSE: dict[MissingReason, str] = {
    "too_large": f"is over {STANDARD_MAX_BYTES:,} bytes",
    "over_total": f"would take the team's instruction files over {TEAM_INSTRUCTIONS_MAX_BYTES:,} bytes together",
    "not_utf8": "isn't UTF-8 text",
    "link": "is a link, and agents load only the file it points to",
    "not_applied": "isn't in the source at the revision your Projects use",
    "unreadable": "couldn't be read",
}
#: The line breaks JSON leaves as they are, which a model may still read as new lines.
_UNESCAPED_BREAKS = str.maketrans({"\x85": "\\u0085", "\u2028": "\\u2028", "\u2029": "\\u2029"})

#: The ``source_name`` a standard's version stores for text the user typed or cleared in Cowork. No import sends it,
#: since ``StandardWrite.source_name`` takes at least one character. NULL is an edit made outside Cowork, and any
#: other value is the imported file's name.
EDITED_SOURCE_NAME = ""

#: This machine's path functions. A test swaps in ``ntpath`` to check Windows paths on any machine.
_paths = os.path


class StandardTooLarge(ValueError):
    """A save over ``STANDARD_MAX_BYTES``, refused whole: no version, and the file unchanged."""

    def __init__(self, *, size: int) -> None:
        super().__init__("too_large")
        self.size = size
        self.limit = STANDARD_MAX_BYTES


class MemoryFolderRefused(ValueError):
    """A memory folder Cowork refuses to store, for the reason ``code`` names."""

    def __init__(self, *, code: MemoryFolderRefusal) -> None:
        super().__init__(code)
        self.code: MemoryFolderRefusal = code


class _OnDisk(NamedTuple):
    """What the file in Cowork's standards folder holds that agents don't load (``Standard``'s flags)."""

    over_cap: bool
    unreadable: bool


def _loaded(*, session: Session, kind: StandardSlot) -> tuple[MemorySlotVersion, bytes] | None:
    """The newest published version within ``STANDARD_MAX_BYTES``, and its bytes."""
    return session.exec(
        select(MemorySlotVersion, PageBlobRow.body)
        .join(PageBlobRow, col(PageBlobRow.sha256) == col(MemorySlotVersion.sha256))
        .where(
            MemorySlotVersion.project_key == STANDARDS_KEY, MemorySlotVersion.slot == kind.value,
            col(MemorySlotVersion.publish_from).is_(None), func.length(PageBlobRow.body) <= STANDARD_MAX_BYTES,
        )
        .order_by(col(MemorySlotVersion.version).desc()).limit(1)
    ).first()


def standards_folder_unusable(*, folder: Path) -> bool:
    """Whether Cowork's standards folder is a link or something other than a folder, so no save may write in it. A
    missing folder is usable: the first save makes it. A check that fails raises."""
    try:
        info = os.lstat(folder)
    except FileNotFoundError:
        return False
    return is_link(info=info) or not stat.S_ISDIR(info.st_mode)


def _on_disk(*, kind: StandardSlot) -> _OnDisk:
    """What the file holds beyond what agents load. A missing file holds nothing; a read that fails raises."""
    store = StandardsStore()
    try:
        store.read_version_bytes(slot=kind, limit=STANDARD_MAX_BYTES)
    except SlotTooLarge:
        return _OnDisk(over_cap=True, unreadable=False)
    except SlotNotRegular:
        # A linked folder reads as a link too, but a save refuses that folder rather than replacing the file.
        return _OnDisk(over_cap=False, unreadable=not standards_folder_unusable(folder=store.root))
    return _OnDisk(over_cap=False, unreadable=False)


def standard_source(*, source_name: str | None) -> StandardSource:
    """Where a version came from, by the ``source_name`` its row stores."""
    if source_name is None:
        return "outside"
    return "edited" if source_name == EDITED_SOURCE_NAME else "imported"


def standard_answer(
    *, kind: StandardSlot, version: MemorySlotVersion | None, body: bytes, over_cap_on_disk: bool,
    unreadable_on_disk: bool,
) -> Standard:
    """The standard that ``version``, whose bytes are ``body``, holds; an empty one with no version."""
    if version is None:
        return Standard(
            kind=kind, text="", bytes=0, source=None, source_name=None, version=None, updated_at=None,
            over_cap_on_disk=over_cap_on_disk, unreadable_on_disk=unreadable_on_disk,
        )
    source = standard_source(source_name=version.source_name)
    return Standard(
        kind=kind, text=body.decode("utf-8"), bytes=len(body), source=source,
        source_name=version.source_name if source == "imported" else None, version=version.version,
        updated_at=version.created_at, over_cap_on_disk=over_cap_on_disk, unreadable_on_disk=unreadable_on_disk,
    )


def read_standard(*, session: Session, kind: StandardSlot) -> Standard:
    loaded = _loaded(session=session, kind=kind)
    version, body = loaded if loaded is not None else (None, b"")
    on_disk = _on_disk(kind=kind)
    return standard_answer(kind=kind, version=version, body=body, over_cap_on_disk=on_disk.over_cap,
                           unreadable_on_disk=on_disk.unreadable)


def list_standards(*, session: Session) -> list[Standard]:
    return [read_standard(session=session, kind=kind) for kind in StandardSlot]


def launch_standards(*, session: Session) -> dict[StandardSlot, str]:
    """Each standard that holds text, as an agent gets it, in ``StandardSlot`` order."""
    texts = {}
    for kind in StandardSlot:
        loaded = _loaded(session=session, kind=kind)
        text = loaded[1].decode("utf-8") if loaded else ""
        if text.strip():
            texts[kind] = text
    return texts


def quoted_path(path: str) -> str:
    """``path`` JSON-quoted, with every line break escaped, so a path can't add a line of its own."""
    return json.dumps(path, ensure_ascii=False).translate(_UNESCAPED_BREAKS)


def with_standards(
    *, memory_md: str, standards: Mapping[StandardSlot, str], flow_agent: FlowAgent,
    precedence: str = STANDARDS_PRECEDENCE, team: TeamGuidance = NO_TEAM_GUIDANCE,
    team_precedence: str = TEAM_PRECEDENCE,
) -> str:
    """``memory_md``, then the standards ``flow_agent`` takes, under their own heading and ``precedence``, the line
    that puts the user's rules first, and then what ``team`` adds (``_team_blocks``). ``memory_md`` unchanged when
    the agent takes no standard that holds text and ``team`` adds nothing."""
    sections = [
        f"## {STANDARD_REGISTRY[kind].description}\n{text}"
        for kind, text in standards.items() if flow_agent in STANDARD_AGENTS[kind]
    ]
    blocks = ["\n\n".join((STANDARDS_HEADING, precedence, *sections))] if sections else []
    blocks += _team_blocks(team=team, standards=standards, flow_agent=flow_agent, precedence=team_precedence)
    if not blocks:
        return memory_md
    return "\n\n".join(filter(None, (memory_md, *blocks)))


def with_team_instructions(*, instructions: str, team: TeamGuidance) -> str:
    """``instructions``, then ``team``'s instruction files as an agent gets them. For a Code task forked from an
    agent, which takes no team standard."""
    files = TeamGuidance(
        instructions=team.instructions, missing=tuple(file for file in team.missing if file.standard is None),
    )
    # The files reach every flow agent, so which one is named here changes nothing.
    return with_standards(memory_md=instructions, standards={}, flow_agent="build", team=files)


def _team_blocks(
    *, team: TeamGuidance, standards: Mapping[StandardSlot, str], flow_agent: FlowAgent, precedence: str,
) -> list[str]:
    """The team's standards and then its instruction files, each under its own heading, with ``precedence`` under
    the first. A team standard counts only for a kind that ``flow_agent`` takes and ``standards`` lacks, and an
    instruction file reaches every flow agent. A line under the heading names each file the agent would have got
    and can't."""
    wanted = [kind for kind in StandardSlot if flow_agent in STANDARD_AGENTS[kind] and kind not in standards]
    parts = (
        (
            TEAM_STANDARDS_HEADING,
            # A second source's copy of a standard that the agent gets anyway isn't missing.
            [file for file in team.missing if file.standard in wanted and file.standard not in team.standards],
            [_team_section(title=STANDARD_REGISTRY[kind].description, file=team.standards[kind])
             for kind in wanted if kind in team.standards],
        ),
        (
            TEAM_INSTRUCTIONS_HEADING,
            [file for file in team.missing if file.standard is None],
            [_team_section(title=posixpath.basename(file.path), file=file) for file in team.instructions],
        ),
    )
    blocks: list[str] = []
    for heading, missing, sections in parts:
        if missing or sections:
            lines = "\n".join(_missing_line(file=file) for file in missing)
            blocks.append("\n\n".join(filter(None, (heading, "" if blocks else precedence, lines, *sections))))
    return blocks


def _team_section(*, title: str, file: TeamFile) -> str:
    return (
        f"## {title} from {_one_line(file.source_name)} at {file.revision[:12]}: {quoted_path(file.path)}\n{file.text}"
    )


def _missing_line(*, file: MissingTeamFile) -> str:
    return (
        f"Missing: {quoted_path(file.path)} from {_one_line(file.source_name)} {_MISSING_BECAUSE[file.reason]}. "
        "Tell the user before you change anything."
    )


def _one_line(name: str) -> str:
    """A source's name, which the user typed, without a line break that would add a line of its own."""
    return " ".join(name.split())


def _anchor(*, path: str) -> str:
    """Where ``path`` starts when it is absolute: its root, and on Windows its drive too, since ``\\memory`` names a
    folder on whichever drive is current. The empty string for a path that isn't absolute."""
    drive, root, _ = _paths.splitroot(path)
    return drive + root if root and (drive or _paths is posixpath) else ""


def normalized_memory_folder(*, path: str) -> str:
    """``path`` normalized, as an absolute folder on this machine. Raises ``MemoryFolderRefused`` with
    ``invalid_argument`` for a path that holds NUL, runs past ``EXTRA_FOLDER_MAX_CHARS``, isn't absolute, starts
    with two separators (a Windows network share, which POSIX lets each system read its own way), is shorter than 3
    characters without its trailing separators (a root or a bare drive such as ``C:``), or names something that
    exists and isn't a folder. Claude Code ignores such a folder, or can't keep memory in it."""
    if ("\0" in path or len(path) > EXTRA_FOLDER_MAX_CHARS or not _anchor(path=path)
            or path[:2].replace("\\", "/") == "//"):
        raise MemoryFolderRefused(code="invalid_argument")
    folder = _paths.normpath(path)
    # This check never refuses: a path always starts with its own anchor. CodeQL counts a prefix check on a normalized
    # path as the guard for a path the user sent, and this one clears ``folder`` for every later use. The user may pick
    # any absolute folder, and ``memory_folder_refusal`` keeps it off Cowork's data, repositories and agents' config
    # folders. Cowork never reads or writes inside the folder, so code that ever does must check that use itself.
    if not folder.startswith(_anchor(path=folder)):
        raise MemoryFolderRefused(code="invalid_argument")
    if len(folder.rstrip(_paths.sep + (_paths.altsep or ""))) < 3:
        raise MemoryFolderRefused(code="invalid_argument")
    if _paths.lexists(folder) and not _paths.isdir(folder):
        raise MemoryFolderRefused(code="invalid_argument")
    return folder


def _claude_config_folder() -> Path:
    """Claude Code's config folder, present or not: ``CLAUDE_CONFIG_DIR``, else ``~/.claude``, as the sidecar's own
    environment sets it. A tab runs with the login shell's environment, which can set it otherwise."""
    value = os.environ.get(CLAUDE_CONFIG_VARIABLE)
    return (Path(value).expanduser() if value else Path.home() / CLAUDE_CONFIG_NAME).resolve()


def _in_claude_config(*, path: Path) -> bool:
    """Whether ``path`` is or holds Claude Code's config folder or its ``projects`` folder, or sits inside the config
    folder anywhere but strictly inside ``projects``. Claude Code keeps each repository's own auto memory in a folder
    inside ``projects``, so ``projects`` itself would reach every repository's memory."""
    config = _claude_config_folder()
    projects = config / "projects"
    if within(path=config, roots=(path,)) or within(path=projects, roots=(path,)):
        return True
    return within(path=path, roots=(config,)) and not within(path=path, roots=(projects,))


def _other_config_folders(*, path: Path) -> list[Path]:
    """The other agents' and tools' config folders ``path`` may not overlap. For a path strictly inside Claude Code's
    ``projects`` folder, a folder that holds Claude Code's config folder, as ``~/.config`` holds ``~/.config/claude``,
    doesn't count, since Claude Code keeps each repository's own auto memory there."""
    folders = other_user_config_folders()
    config = _claude_config_folder()
    projects = config / "projects"
    if path == projects or not within(path=path, roots=(projects,)):
        return folders
    return [folder for folder in folders if not within(path=config, roots=(folder,))]


def memory_folder_refusal(
    *, folder: str, overlaps: Sequence[Path], library_folders: Sequence[Path],
) -> MemoryFolderRefusal | None:
    """Why Cowork refuses ``folder``, a path ``normalized_memory_folder`` answered, as Claude Code's memory folder;
    None when it doesn't. ``overlaps`` are the folders ``project_extra_folders.overlap_folders`` read, and
    ``library_folders`` every Project's own Library folder as saved, in any store of this build
    (``desktop_library_folders``).

    ``memory_folder_private``: the folder is inside Cowork's private storage or holds it.
    ``memory_folder_overlaps_code``: the folder is, holds or sits inside one of ``overlaps``: a Project's folder, a
    folder or repository a Project lists, or Factory's worktrees, default or chosen. It is, holds or sits inside
    another agent's or tool's config folder (``project_extra_folders.other_user_config_folders``). Or it is or holds
    Claude Code's config folder or that folder's ``projects`` folder, or sits inside the config folder anywhere but
    strictly inside ``projects``. ``memory_folder_overlaps_library``: the folder is, holds or sits inside one of
    ``library_folders``, compared as a Library folder's Save compares its own overlaps
    (``library_folder.overlaps_a_folder``), so every spelling the folder's volume opens as that folder counts, and
    on a volume that tells case apart ``Notes`` is not ``notes``. Every start lists each new Markdown file there as a
    source page every agent in the project reads. ``invalid_argument``: a link loop keeps the folder's links, or a
    link of a folder it is checked against, from resolving. A folder that doesn't exist yet counts by name.

    It reads the disk, so a caller runs it outside any transaction."""
    try:
        path = Path(folder).resolve()
        if inside_private_storage(path=path) or contains_private_storage(path=path):
            return "memory_folder_private"
        roots = [root.resolve() for root in overlaps]
        if (folders_overlap(path=path, folders=roots) or _in_claude_config(path=path)
                or folders_overlap(path=path, folders=_other_config_folders(path=path))):
            return "memory_folder_overlaps_code"
        if overlaps_a_folder(folder=path, folders=library_folders):
            return "memory_folder_overlaps_library"
    except (OSError, RuntimeError):
        # Python 3.12's Path.resolve raises RuntimeError on a link loop.
        return "invalid_argument"
    return None


class _StoredFolders(NamedTuple):
    """The owner's memory folders as stored, and the folders no memory folder may overlap before their links resolve
    (``project_extra_folders.overlap_folders``), which only a stored folder's check needs."""

    default: str | None
    project: str | None
    overlaps: list[Path]

    @property
    def folder(self) -> str | None:
        """The folder a launch in the project takes when it passes every rule: the project's own, else the default."""
        return self.project or self.default


class _Effective(NamedTuple):
    """The folder a launch takes, and why Cowork refuses the stored one when it does."""

    folder: str | None
    refusal: MemoryFolderRefusal | None


def _folder(*, session: Session, owner: str, project_key: str) -> str | None:
    row = session.get(MemoryFolderRow, (owner, project_key))
    return row.path if row else None


def desktop_library_folders(*, db_uri: str, others: Sequence[ProjectFolder] | None = None) -> list[Path]:
    """Every Project's own Library folder saved in any store of this build, as its Save kept it: this store's, then
    the other stores' (``other_stores.other_stores_library_folders``), which it reads outside this store's read
    transaction. ``others`` are the other stores' folders when the caller has read them already, as the go and the
    relaunch do, so that one read also serves their extra folders' check. A store that can't be read is left out with
    a warning (``other_stores``). The memory folder's ``PUT`` and every launch's check compare a memory folder with
    these, and the go and the relaunch answer them to desktop main (``GoCheckAnswer.library_folders``)."""
    with read_transaction(db_uri=db_uri) as session:
        folders = [Path(folder) for folder in session.exec(select(FactoryProjectLibraryFolder.folder))]
    if others is None:
        others = other_stores_library_folders(db_uri=db_uri)
    return folders + [each.folder for each in others]


def _stored_folders(*, db_uri: str, owner: str, project_id: UUID | str | None) -> _StoredFolders:
    with read_transaction(db_uri=db_uri) as session:
        default = _folder(session=session, owner=owner, project_key="")
        project = _folder(session=session, owner=owner, project_key=str(project_id)) if project_id else None
        overlaps = overlap_folders(session=session) if project or default else []
    return _StoredFolders(default=default, project=project, overlaps=overlaps)


def _effective(*, stored: _StoredFolders, library_folders: Sequence[Path]) -> _Effective:
    """The project's own folder, else the default, once it passes every rule a ``PUT`` runs. A stored folder can
    fail one later, as when a Project registers a repository inside it, a Library folder's Save in another window
    lands between a ``PUT``'s check and its write, or the folder turns into a file."""
    folder = stored.folder
    if folder is None:
        return _Effective(folder=None, refusal=None)
    try:
        normalized_memory_folder(path=folder)
    except MemoryFolderRefused as refused:
        return _Effective(folder=None, refusal=refused.code)
    refusal = memory_folder_refusal(folder=folder, overlaps=stored.overlaps, library_folders=library_folders)
    return _Effective(folder=None if refusal is not None else folder, refusal=refusal)


def memory_folders(*, db_uri: str, owner: str, project_id: UUID | str | None) -> MemoryFolders:
    """The owner's memory folders, as Settings shows them. ``effective`` is the folder a launch in the project takes
    (``effective_memory_folder``). Reads in a read transaction and checks outside it, and reads every store's Library
    folders only while a folder is stored."""
    stored = _stored_folders(db_uri=db_uri, owner=owner, project_id=project_id)
    library_folders = desktop_library_folders(db_uri=db_uri) if stored.folder is not None else []
    effective = _effective(stored=stored, library_folders=library_folders)
    return MemoryFolders(default=stored.default, project=stored.project, effective=effective.folder)


def effective_memory_folder(
    *, db_uri: str, owner: str, project_id: str, library_folders: Sequence[Path],
) -> str | None:
    """The memory folder a launch in ``project_id`` takes: ``memory_folders``' ``effective``, the project's own,
    else the owner's default. None when that folder now fails ``normalized_memory_folder`` or
    ``memory_folder_refusal``, as it does once a Project registers a repository inside it, so Claude Code keeps its
    own memory folder, and a warning names the refusal. ``library_folders`` are ``desktop_library_folders``, which
    the go and the relaunch read once and also answer to desktop main, so the check and the answer use one list. The
    check reads the disk, so a launch runs this before it takes the writer lock."""
    effective = _effective(
        stored=_stored_folders(db_uri=db_uri, owner=owner, project_id=project_id), library_folders=library_folders,
    )
    if effective.refusal is not None:
        logger.warning("Ignoring a Claude Code memory folder Cowork now refuses", extra={"reason": effective.refusal})
    return effective.folder


def _project_key(*, session: Session, project_id: UUID | None) -> str:
    """Raises ``ProjectNotFoundError`` for a project id that names no Cowork project."""
    if project_id is None:
        return ""
    ProjectService(ScopedSession(session, LOCAL_SCOPE)).get_project(project_id)
    return str(project_id)


def set_memory_folder(*, db_uri: str, owner: str, project_id: UUID | None, path: str) -> MemoryFolders:
    """Store ``path`` as the owner's default, or as the project's own folder. Raises ``MemoryFolderRefused`` for a
    folder Cowork refuses, and ``ProjectNotFoundError``; stores nothing then. The check reads the disk, so it runs
    between a read transaction and a short write, as ``project_extra_folders.save_extra_folders`` runs its own."""
    folder = normalized_memory_folder(path=path)
    with read_transaction(db_uri=db_uri) as session:
        _project_key(session=session, project_id=project_id)
        overlaps = overlap_folders(session=session)
    library_folders = desktop_library_folders(db_uri=db_uri)
    refusal = memory_folder_refusal(folder=folder, overlaps=overlaps, library_folders=library_folders)
    if refusal is not None:
        raise MemoryFolderRefused(code=refusal)
    with write_transaction(db_uri=db_uri) as session:
        project_key = _project_key(session=session, project_id=project_id)
        session.merge(MemoryFolderRow(owner_user_id=owner, project_key=project_key, path=folder))
    return memory_folders(db_uri=db_uri, owner=owner, project_id=project_id)


def clear_memory_folder(*, db_uri: str, owner: str, project_id: UUID | None) -> MemoryFolders:
    """Clear the default, or the project's own folder, so the project uses the default. Raises
    ``ProjectNotFoundError``."""
    with write_transaction(db_uri=db_uri) as session:
        row = session.get(MemoryFolderRow, (owner, _project_key(session=session, project_id=project_id)))
        if row is not None:
            session.delete(row)
    return memory_folders(db_uri=db_uri, owner=owner, project_id=project_id)
