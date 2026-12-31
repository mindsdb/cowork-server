from __future__ import annotations

import errno
import hashlib
import io
import json
import logging
import os
import shutil
import stat
import tempfile
import threading
import zipfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from functools import cached_property, lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, NamedTuple
from uuid import uuid4

from pydantic import BaseModel, ValidationError

from anton.core.tools.skill_format import (
    SKILL_FILE,
    dump_skill,
    normalize_name,
    parse_skill_dir,
    parse_skill_text,
    validate_name,
)

from cowork import shared_skills
from cowork.coding.guidance_items import is_factory_guidance
from cowork.common.paths import (
    O_NOFOLLOW,
    O_NONBLOCK,
    PinnedDir,
    atomic_write_file,
    dir_atomic_write,
    dir_open,
    dir_rename,
    dir_replace,
    dir_rmtree,
    dir_scandir,
    dir_unlink,
    is_staged_copy,
    opened_subdir_nofollow,
    pinned_dir,
    read_bounded,
    safe_join,
)
from cowork.common.private_project import first_entry_not_the_users, new_file_mode
from cowork.common.settings import get_app_settings
from cowork.creators import changer_for, turn_changer_for
from cowork.db.personal_resources import PersonalResource
from cowork.db.scoped import TenantScope, scope_for_identity, scoped_storage_root
from cowork.factory.starter_skills import FACTORY_PLUGIN_SKILL_PREFIX, FACTORY_SKILL_SLUGS
from cowork.managed import (
    ManagedFolder,
    SharedSkill,
    SharedSkills,
    managed_folder,
    reads_shared_registry,
    readonly_skill_dirs,
)
from cowork.models.skill import (
    META_CREATED_AT,
    META_CREATED_BY,
    META_DISPLAY_NAME,
    META_ENABLED,
    META_MANAGED_BY,
    META_PROJECTS,
    META_UPDATED_AT,
    Skill,
    is_factory_skill,
)
from cowork.services.skill_archive import SkillArchive, SkillTooLargeError
from cowork.services.skill_links import (
    links_apply_to,
    reconcile_skill_links,
    remove_skill_links,
    sync_turn_skill_links,
)
# Re-exported beside the other sharing texts and errors, for the routes and the
# operator command.
from cowork.shared_skills import SKILL_SHARING_BUSY, SharedSkillsBusyError  # noqa: F401
from cowork.schemas.turn_skills import TurnSkillEntry, TurnSkills
from cowork.schemas.skills import FactorySkillFields
from cowork.services.skill_sharing import (
    BUILTIN_RULE,
    SkillAccessRule,
    SkillViewer,
    access_rule_for,
    fail_closed_viewer,
    sharing_applies,
)

if TYPE_CHECKING:
    from cowork.db.scoped import ScopedSession
    from cowork.models.skill_access import SkillAccess

logger = logging.getLogger(__name__)

#: _is_the_users_skill's verdict on each desktop skill folder, by its path,
#: device and file number, for the life of the process.
_SKILL_FOLDER_VERDICTS: dict[tuple[str, int, int], bool] = {}

_LOCAL_SAVES = threading.RLock()


@contextmanager
def one_local_save(scope: TenantScope) -> Iterator[None]:
    """One change at a time to the skill store that a desktop's requests share. Skills and Factory's Kinds of work each
    read a skill, change part of it and write it back, so two at once would lose one of the changes. An org's or a
    person's partition has locks of its own (``SharedResourceAccess``). Take it before any database write lock."""
    if scope.partitioned_for(PersonalResource.SKILLS):
        yield
        return
    with _LOCAL_SAVES:
        yield


class SkillNotFoundError(ValueError):
    """A skill is unavailable; remains compatible with ValueError callers."""


class SkillAlreadyExistsError(ValueError):
    """A create or rename conflicts with an existing skill identity."""


class SkillDocumentInvalid(ValueError):
    """The serialized skill would exceed the reader's limits or have invalid frontmatter."""


class SkillImmutableError(PermissionError):
    """A change to a skill its reader can't change was refused: a built-in, a
    managed or shared skill, or a shared skill's rename. Not a filesystem
    permission failure."""


class SkillSharingError(Exception):
    """A share of one of the owner's skills was refused, with a reason they
    can act on. Neither a ValueError nor a PermissionError, so no route
    handler for those remaps it."""


class SkillSharingUnavailableError(SkillSharingError):
    """Sharing one skill at a time is unavailable for the owner's scope
    (SkillService.sharing_available)."""


# Every change to a skill its reader can't change: one someone else shares
# with them, one of the operator's managed skills, and where skills are shared
# across the deployment, one somebody else created (cowork.creators).
SHARED_SKILL_REFUSAL = "This skill is shared with you and can't be changed here."
# A shared skill's list entry names it by slug, its only identity, so a rename
# would quietly stop sharing it. The person stops sharing it first.
SHARED_SKILL_RENAME_REFUSAL = "Stop sharing this skill before you rename it."
# Where sharing one skill at a time is unavailable: skills left shared, hosted
# org tenancy, the desktop, and a scope with no person. The sentence holds in
# each of those: it names what is unavailable and nothing about who already
# reads the skills.
SKILL_SHARING_UNAVAILABLE = "Sharing one skill at a time isn't available here."


# Per-file cap (matches the skill-draft cap): filters mispackaged data blobs and
# stops one bad skill from bloating the payload. The aggregate request size is
# bounded downstream by the producer's _fit_request against the real stdin cap.
_TURN_SKILL_FILE_MAX = 200_000

# The largest SKILL.md an upload may hold, since anton's parse_skill_dir reads
# it whole. 2 MiB is about 500,000 tokens, more than any model's context. A
# SKILL.md over _TURN_SKILL_FILE_MAX and within this bound still uploads, and
# a turn leaves it out (_skill_wire_files).
SKILL_MD_MAX_BYTES = 2 * 1024 * 1024
SKILL_MD_TOO_LARGE = (
    f"This skill's SKILL.md is larger than the {SKILL_MD_MAX_BYTES // (1024 * 1024)} MB limit."
)
SKILL_ARCHIVE_TOO_MANY_FILES = "This skill archive holds too many files."

# Packaged skills shipped with cowork. A release to staging that changes the
# set bumps BUILTIN_SKILLS_VERSION above staging's number. Between bumps, as on
# factory-m0, a change to a builtin needs no bump: each store keeps a record of
# what its last seeding brought it (SeededBuiltins), and a store at this
# version whose record differs from the packaged builtins seeds again
# (builtin_seeding_due). Seeding never touches a skill the user edited or
# deleted, and never runs in a store whose version is higher than this one.
# Desktop seeding (unkeyed store, DB sentinel) lives in migrations.py and shares
# this version; org seeding (per-org store, file marker) is a SkillService method.
# 25 and the Code store's 2 are the last bumps on factory-m0: a store seeded
# before records existed crosses them once and writes its first record, so a
# builtin added later reaches it by the record, not by the version it came in.
BUILTIN_SKILLS_DIR = Path(__file__).parent.parent / "skills_builtin"
BUILTIN_SKILLS_VERSION = 25
# Versioned identity manifest. Authorization must not depend on the packaged
# directory being readable: an incomplete image must not make an existing
# shared-volume copy mutable.
BUILTIN_SKILL_SLUGS = frozenset(
    {
        "documents",
        "docx",
        "gmail",
        "google-sheets",
        "google-slides",
        "pdf",
        "presentations",
        "scheduled-artifact-refresh",
        "skill-creator",
    }
) | FACTORY_SKILL_SLUGS
#: Org-mode version marker, a file in the org's own store. See
#: ``SkillService.ensure_builtin_skills`` for why this is not a Setting row.
#: It holds only the number: an older build reads it with ``isdigit``.
BUILTIN_SKILLS_MARKER = ".builtins_seeded"
#: Org-mode record of the last seeding (``SeededBuiltins`` as JSON), a file
#: beside the marker.
BUILTIN_SKILLS_RECORD = ".builtins_seeded.json"

#: Every version of each packaged builtin we have shipped, as fingerprints, and
#: the BUILTIN_SKILLS_VERSION each one first shipped in. For a Factory
#: built-in it also lists each version's ``shipped_skill_fingerprint`` under
#: ``SHIPPED_SKILLS_KEY``. Regenerated from git history by
#: ``scripts/builtin_skills_shipped.py``; a test fails when a packaged skill's
#: current content is missing from it.
BUILTIN_SKILLS_SHIPPED = BUILTIN_SKILLS_DIR / "shipped.json"
#: The manifest's list of a Factory built-in's ``shipped_skill_fingerprint``s.
SHIPPED_SKILLS_KEY = "shipped_skills"

#: Written into a skill's folder at run time (anton's usage counters), so it is
#: left out of a fingerprint and carried over when a builtin is updated.
BUILTIN_RUNTIME_SIDECAR = "stats.json"


def fingerprint_skill_files(files: dict[str, bytes]) -> str:
    """One fingerprint for a skill's files, keyed by POSIX path in the skill folder."""
    digest = hashlib.sha256()
    for rel in sorted(files):
        if rel == BUILTIN_RUNTIME_SIDECAR:
            continue
        digest.update(rel.encode("utf-8") + b"\0" + hashlib.sha256(files[rel]).hexdigest().encode() + b"\n")
    return digest.hexdigest()


def builtin_fingerprint(skill_dir: Path) -> str | None:
    """The fingerprint of a skill folder on disk, or None if it holds a link or
    anything but regular files and folders (never treated as a shipped copy)."""
    files: dict[str, bytes] = {}
    for dirpath, dirnames, filenames in os.walk(skill_dir, followlinks=False):
        base = Path(dirpath)
        for name in dirnames:
            if (base / name).is_symlink():
                return None
        for name in filenames:
            path = base / name
            if path.is_symlink() or not path.is_file():
                return None
            files[path.relative_to(skill_dir).as_posix()] = path.read_bytes()
    return fingerprint_skill_files(files)


def _is_skill_write_temp(name: str) -> bool:
    """A temp file a skill write leaves beside SKILL.md if it is interrupted:
    a builtin's update stages its copy through ``dir_atomic_write``
    (``is_staged_copy``), and the other writes beside it."""
    return is_staged_copy(name, of=SKILL_FILE) or (
        name.startswith(f".{SKILL_FILE}.") and name.endswith((".tmp", ".restore"))
    )


#: The metadata keys the store's own writes stamp into a skill (``create_skill``, ``update_skill``, ``_write``):
#: what a switch, a Projects pick or a save writes, which changes nothing the skill tells an agent.
STORE_BOOKKEEPING_KEYS = frozenset({META_UPDATED_AT, META_CREATED_AT, META_ENABLED, META_PROJECTS, META_DISPLAY_NAME})


def _read_skill_document(*, slug: str, document: bytes) -> Skill | None:
    """The skill of ``slug`` that a ``SKILL.md`` ``document`` holds, as the store reads it, or None when it isn't
    UTF-8 or holds no skill."""
    try:
        text = document.decode("utf-8")
    except UnicodeError:
        return None
    return _skill_from_dir(Path(slug), text=text.replace("\r\n", "\n").replace("\r", "\n"))


def shipped_skill_fingerprint(*, slug: str, document: bytes) -> str | None:
    """One fingerprint for the skill a Factory built-in ``slug``'s ``SKILL.md`` ``document`` holds, as the store
    reads it, with the store's own bookkeeping (``STORE_BOOKKEEPING_KEYS``) left out. A copy that a switch or a
    Projects pick rewrote, which no longer holds the bytes it was seeded with, keeps the fingerprint of the version
    it was seeded from. None when the document isn't UTF-8 or holds no skill."""
    skill = _read_skill_document(slug=slug, document=document)
    if skill is None:
        return None
    fields = dict(skill)
    fields["metadata"] = {key: value for key, value in skill.metadata.items() if key not in STORE_BOOKKEEPING_KEYS}
    canonical = json.dumps(fields, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _seeded_copy_document(*, folder: PinnedDir) -> bytes | None:
    """The ``SKILL.md`` of the skill folder open at ``folder`` when it holds nothing a person added: no link, and
    beside ``SKILL.md`` only regular files that are the usage sidecar or a dot-file, such as a write temp or the
    ``.DS_Store`` Finder leaves on a visit. None when it holds anything else or no ``SKILL.md``. Raises
    ``OSError`` when the folder or the file can't be read."""
    found = False
    with dir_scandir(folder) as entries:
        for entry in entries:
            if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                return None
            if entry.name not in (SKILL_FILE, BUILTIN_RUNTIME_SIDECAR) and not entry.name.startswith("."):
                return None
            found = found or entry.name == SKILL_FILE
    if not found:
        return None
    fd = dir_open(folder, SKILL_FILE, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
    with os.fdopen(fd, "rb") as document:
        return document.read() if stat.S_ISREG(os.fstat(fd).st_mode) else None


@lru_cache(maxsize=1)
def _builtin_skills_shipped() -> dict:
    try:
        return json.loads(BUILTIN_SKILLS_SHIPPED.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning("Could not read %s; packaged builtins will not be updated", BUILTIN_SKILLS_SHIPPED)
        return {}


def shipped_builtin_fingerprints(slug: str) -> frozenset[str]:
    return frozenset(_builtin_skills_shipped().get(slug, {}).get("shipped", ()))


def shipped_skill_fingerprints(*, slug: str) -> frozenset[str]:
    """The ``shipped_skill_fingerprint`` of every version of the Factory built-in ``slug`` that the manifest lists."""
    return frozenset(_builtin_skills_shipped().get(slug, {}).get(SHIPPED_SKILLS_KEY, ()))


def _with_copy_bookkeeping(*, slug: str, current: bytes, packaged: bytes) -> bytes | None:
    """The packaged ``SKILL.md`` of the Factory built-in ``slug`` with the store's bookkeeping that ``current``, a
    copy the store rewrote from a shipped version, carries, so its switch, Projects pick, name and dates survive the
    update. None when ``current`` is no such copy."""
    fingerprint = shipped_skill_fingerprint(slug=slug, document=current)
    if fingerprint is None or fingerprint not in shipped_skill_fingerprints(slug=slug):
        return None
    copy = _read_skill_document(slug=slug, document=current)
    package = _read_skill_document(slug=slug, document=packaged)
    if copy is None or package is None:
        return None
    bookkeeping = {key: value for key, value in copy.metadata.items() if key in STORE_BOOKKEEPING_KEYS}
    return dump_skill(package.model_copy(update={"metadata": {**package.metadata, **bookkeeping}})).encode("utf-8")


def builtin_introduced_in(slug: str) -> int:
    """The BUILTIN_SKILLS_VERSION a packaged builtin first shipped in. A slug the
    manifest doesn't know counts as new, so it is still seeded."""
    return int(_builtin_skills_shipped().get(slug, {}).get("introduced", 1 << 30))


class SeededBuiltins(BaseModel):
    """What one seeding brought a store: the store's version number then, and
    each packaged builtin the store includes, by slug, with the fingerprint of
    its packaged folder (``builtin_fingerprint``).

    A store keeps it beside its integer version marker, which keeps its format
    because an older build reads only the marker.
    """

    version: int
    builtins: dict[str, str]

    @classmethod
    def parse(cls, raw: str | None) -> SeededBuiltins | None:
        """The record stored as ``raw``, or None when there is none or it is not
        a record (a torn write, say). None seeds as a store without a record."""
        if raw is None:
            return None
        try:
            return cls.model_validate_json(raw)
        except ValidationError:
            return None


@lru_cache(maxsize=4)
def _packaged_builtin_fingerprints(builtin_dir: Path) -> dict[str, str]:
    """Each packaged builtin in ``builtin_dir`` by slug, with its fingerprint
    (empty for a folder holding a link). The package doesn't change while the
    server runs, and every skills read and turn asks, so it is read once.
    Callers must not change the dict."""
    if not builtin_dir.is_dir():
        return {}
    return {
        src.name: builtin_fingerprint(src) or ""
        for src in sorted(builtin_dir.iterdir())
        if src.is_dir() and (src / SKILL_FILE).exists()
    }


def builtin_seeding_due(*, stored: int, seeded: SeededBuiltins | None, packaged: SeededBuiltins) -> bool:
    """Whether a store whose marker holds ``stored`` and whose record is
    ``seeded`` needs seeding with ``packaged``.

    A lower number seeds. A higher number never does: a newer build seeded the
    store, and this older one leaves it alone. At the same number, a store seeds
    when its record differs from ``packaged``, so each change to a builtin under
    one number reaches a store seeded before it. A store without a record, or
    with one of another number, seeds once too, by the introduced-in rule
    (``SkillService._copy_builtin_skills``).
    """
    if stored != packaged.version:
        return stored < packaged.version
    return seeded != packaged


def _seeded_before(slug: str, *, seeded_version: int, recorded: dict[str, str] | None) -> bool:
    """Whether a seeding of the store before this one brought it the builtin
    ``slug``: by ``recorded``, the builtins of its record of ``seeded_version``,
    or without such a record, by the version the builtin was introduced in."""
    if recorded is not None:
        return slug in recorded
    return bool(seeded_version) and builtin_introduced_in(slug) <= seeded_version

# Skills in this set belong to the coding product, not the general Cowork
# assistant. They remain packaged beside the other builtins for now, but are
# seeded into a separate store and are never exposed by ``SkillService``.
CODE_ONLY_BUILTIN_SKILL_NAMES = frozenset({
    "thermo-nuclear-code-quality-review",
})
CODE_BUILTIN_SKILLS_VERSION = 2
CODE_BUILTIN_SKILLS_MARKER = ".builtins_seeded"
CODE_BUILTIN_SKILLS_RECORD = ".builtins_seeded.json"


# The org's Brand guidelines skill: generated from the org's branding in
# auth by cowork.services.org_branding. In MindsHub mode it is shared with
# everyone and always on; on a local server it is an ordinary skill
# recalled on demand. In every mode it is told from a person's own skill of
# that name only by its META_MANAGED_BY. Nobody edits, renames, deletes or
# shares the generated one as a skill; an org admin changes it through the
# org's appearance (its ``guidelines``). Each person may still turn it off
# for themselves. In MindsHub mode a new skill may not take the name, but a
# member's skill that already had it stays theirs.
BRAND_GUIDELINES_SLUG = "brand-guidelines"
BRAND_GUIDELINES_MANAGER = "org-branding"
BRAND_GUIDELINES_NAME_RESERVED = (
    f"The name {BRAND_GUIDELINES_SLUG!r} is kept for your organization's Brand guidelines "
    "skill. Choose another name."
)
BRAND_GUIDELINES_REFUSAL = (
    "The Brand guidelines skill is generated from your organization's branding and can't "
    "be changed, renamed, shared or deleted here. An organization admin edits it in "
    "Settings > Branding (Brand guidelines for Anton). You can still turn it off for yourself."
)


def is_builtin_skill(slug: str) -> bool:
    """Whether ``slug`` is reserved by the packaged, immutable skill set."""
    return slug in BUILTIN_SKILL_SLUGS


# The organization catalog names a shipped starter as Claude Code names it in the Factory's plugin.
FACTORY_CATALOG_PREFIX = FACTORY_PLUGIN_SKILL_PREFIX


class FactorySkillUnavailable(OSError):
    """The package or a store entry could not be classified on this read."""


@lru_cache(maxsize=len(FACTORY_SKILL_SLUGS))
def _packaged_factory_skill(path: Path) -> tuple[bytes, Skill]:
    """Cache good package reads. An unavailable file must be retried."""
    try:
        content = (path / SKILL_FILE).read_bytes()
        text = content.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
        skill = _skill_from_dir(path, text=text)
    except (OSError, UnicodeError) as exc:
        raise FactorySkillUnavailable(path.name) from exc
    if skill is None:
        raise FactorySkillUnavailable(path.name)
    return content, skill


def builtin_skill_refusal(slug: str) -> str:
    """Why every change to ``slug`` is refused, in terms a user can act on.

    Identity is the directory slug, so a skill somebody wrote before the
    packaged set claimed that name is frozen by the same rule as the packaged
    copy, and "this is a built-in" reads as a lie to whoever wrote it. Naming
    the reservation instead tells them the way out is a different name.
    """
    return (
        f"Skill name {slug!r} is reserved by a packaged built-in skill and is "
        "immutable for every role. Copy its contents into a new skill under a "
        "different name."
    )


def _wire_len(text: str) -> int:
    """Bytes `text` occupies on the wire. The controller uses ensure_ascii JSON,
    so counting chars would under-count non-ASCII ~6x against the byte cap."""
    return len(json.dumps(text))


def _turn_file_text(path: Path, root: Path) -> str | None:
    """Read a regular file only when it fits the turn's JSON wire limit."""
    try:
        if path.is_symlink():
            return None
        relative = path.relative_to(root)
        with opened_subdir_nofollow(root, *relative.parts[:-1]) as parent:
            fd = dir_open(parent, path.name, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size > _TURN_SKILL_FILE_MAX:
                return None
            # A concurrent writer may grow the opened file after fstat.
            data = b"".join(read_bounded(fd, _TURN_SKILL_FILE_MAX + 1))
        finally:
            os.close(fd)
        if len(data) > _TURN_SKILL_FILE_MAX:
            return None
        # Preserve Path.read_text's universal newline handling.
        text = data.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
        return text if _wire_len(text) <= _TURN_SKILL_FILE_MAX else None
    except (OSError, UnicodeDecodeError):
        return None


def _skill_wire_files(skill_dir: Path, root: Path, *, skill_md: str | None = None) -> dict[str, str] | None:
    """One skill directory as ``{posix relpath: text}`` for the wire, or None
    to drop it (no parseable/fitting SKILL.md).

    Text files only; ``stats.json`` (private sidecar), hidden files, and
    symlinks are excluded. Containment is checked against ``root``, not
    ``skill_dir`` — resolving against a symlinked skill_dir would resolve to
    its foreign target and find everything "inside" it.
    """
    files: dict[str, str] = {}
    root_resolved = root.resolve()
    for child in sorted(skill_dir.rglob("*")):
        if not child.is_file() or child.is_symlink():
            continue
        try:
            # rglob not following dir symlinks is just a stdlib default; ensure
            # no child resolves into another org's store.
            child.resolve().relative_to(root_resolved)
        except (OSError, ValueError):
            logger.warning(
                "turn skills: skipping out-of-tree path %r in %r",
                str(child),
                skill_dir.name,
            )
            continue
        rel = child.relative_to(skill_dir).as_posix()
        if rel == "stats.json" or any(p.startswith(".") for p in rel.split("/")):
            continue
        text = skill_md if rel == SKILL_FILE and skill_md is not None else _turn_file_text(child, root)
        if text is None:
            if rel == SKILL_FILE:
                logger.warning(
                    "turn skills: dropping %r (SKILL.md unreadable or over %d wire bytes)",
                    skill_dir.name,
                    _TURN_SKILL_FILE_MAX,
                )
                return None
            logger.warning(
                "turn skills: skipping %r in %r (unreadable or over %d wire bytes)",
                rel,
                skill_dir.name,
                _TURN_SKILL_FILE_MAX,
            )
            continue
        files[rel] = text
    if SKILL_FILE not in files:
        return None
    return files


@dataclass(frozen=True)
class TurnSkill:
    """One skill a turn may use: its slug and its directory in the store."""

    slug: str
    path: Path
    skill_md: str | None = None


def _used_in(skill: Skill, *, project_name: str | None) -> bool:
    """The selection rule every turn applies to a skill: enabled, and its
    ``metadata.projects`` empty or naming this project."""
    if not skill.enabled or is_factory_skill(skill.metadata):
        return False
    return reaches_project(skill, project_name=project_name)


def reaches_project(skill: Skill, *, project_name: str | None) -> bool:
    """Whether a skill's ``metadata.projects`` is empty or names the project
    ``project_name``; with no project, only an empty list reaches it."""
    if not skill.projects or project_name is None:
        return not skill.projects
    if project_name in skill.projects:
        return True
    # A person's built-in "My workspace" answers to `general` (ENG-4943), as
    # ProjectService.get_or_provision_by_name_or_none resolves it, whichever
    # project they picked as their default (ENG-5823).
    from cowork.services.projects import GENERAL_PROJECT, is_own_general

    return is_own_general(project_name) and GENERAL_PROJECT in skill.projects


def select_turn_skills(
    *, service: SkillService, project_name: str | None
) -> list[TurnSkill]:
    """The skills of ``service``'s store that a turn in ``project_name`` uses
    (_selected_turn_skills)."""
    return [selected.turn_skill for selected in _selected_turn_skills(service, project_name)]


class SelectedSkill(NamedTuple):
    """A skill a turn uses, and its parsed SKILL.md."""

    turn_skill: TurnSkill
    skill: Skill


class AlwaysOnSplit(NamedTuple):
    """A turn's selected skills, split by whether the pod puts them in every
    turn's prompt (_split_always_on)."""

    always_on: list[TurnSkill]
    on_demand: list[TurnSkill]


def _selected_turn_skills(
    service: SkillService, project_name: str | None, *, for_wire: bool = False
) -> list[SelectedSkill]:
    """The skills of ``service``'s store that a turn in ``project_name`` uses,
    each with its parsed SKILL.md.

    Selection mirrors skill_links: enabled skills whose ``metadata.projects`` is
    empty or names this project, less the ones the scope's person turned off
    for themselves (SkillService.off_for_me), packaged built-ins included.

    Slug and files both come from the DIRECTORY, not frontmatter ``name``: the
    two can drift on a hand-edited store, and resolving by frontmatter could
    ship another (e.g. disabled) skill's files. Every drop is logged.
    """
    root = service.root
    if not root.exists():
        return []
    off_for_me = service.off_for_me()
    selected: list[SelectedSkill] = []
    for skill_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        slug = skill_dir.name
        if not service.allows_skill(slug) or slug in off_for_me:
            continue
        if skill_dir.is_symlink():
            # is_dir() follows the link, so a symlinked dir could point into
            # another org's store — reject it.
            logger.warning("turn skills: dropping %r (symlinked skill directory)", slug)
            continue
        if not service._is_the_users_skill(skill_dir, recheck=True) or not (skill_dir / SKILL_FILE).exists():
            continue
        try:
            validate_name(slug)
        except ValueError:
            logger.warning(
                "turn skills: dropping %r (directory name is not a valid slug)", slug
            )
            continue
        skill_md = None
        if for_wire:
            skill_md = _turn_file_text(skill_dir / SKILL_FILE, root)
            if skill_md is None:
                logger.warning("turn skills: dropping %r (SKILL.md unreadable or over wire limit)", slug)
                continue
        skill = _skill_from_dir(skill_dir, text=skill_md)
        if skill is None:
            logger.warning("turn skills: dropping %r (unparseable SKILL.md)", slug)
            continue
        if not _used_in(skill, project_name=project_name):
            continue
        if not service.visible_to_viewer(skill):
            continue
        selected.append(SelectedSkill(TurnSkill(slug=slug, path=skill_dir, skill_md=skill_md), skill))
    return selected


def _always_on_rank(service: SkillService, skill: Skill) -> int | None:
    """0 for an always-on skill shared with everyone, 1 for an always-on one
    shared with one of the viewer's teams, None for a skill that is only on
    demand, a skill shared with the viewer personally among them. Packaged
    built-ins are never always on: they read as shared with everyone only
    because they predate sharing."""
    viewer = service.viewer
    rule = service.access_rule(skill)
    if viewer is not None:
        rule = viewer.effective(rule)
    if not rule.always_on:
        return None
    if rule.org_allowed:
        return 0
    if viewer is not None and viewer.in_team_of(rule):
        return 1
    return None


def _split_always_on(service: SkillService, selected: list[SelectedSkill]) -> AlwaysOnSplit:
    """A turn's selected skills by always on, in MindsHub mode: always on
    are the ones shared with everyone or with one of the viewer's teams and
    marked ``always_on`` in their skill_access row, everyone's first, then
    the team's, each by slug; the rest keep their order. Outside MindsHub
    mode nothing is always on."""
    if not service.org_sharing:
        return AlwaysOnSplit(always_on=[], on_demand=[chosen.turn_skill for chosen in selected])
    ranked: list[tuple[int, str, TurnSkill]] = []
    on_demand: list[TurnSkill] = []
    for chosen in selected:
        rank = _always_on_rank(service, chosen.skill)
        if rank is None:
            on_demand.append(chosen.turn_skill)
        else:
            ranked.append((rank, chosen.turn_skill.slug, chosen.turn_skill))
    always_on = [turn_skill for _rank, _slug, turn_skill in sorted(ranked, key=lambda r: r[:2])]
    return AlwaysOnSplit(always_on=always_on, on_demand=on_demand)


def shared_turn_skills(
    *, service: SkillService, project_name: str | None
) -> list[TurnSkill]:
    """The skills others share with ``service``'s owner that a turn in
    ``project_name`` uses, by slug.

    SkillService.shared_with_owner's skills, with the selection rule the
    owner's own get (select_turn_skills), applied to each skill's own
    metadata: its creator's disable or project scope reaches everyone, and
    the owner's own off (SkillService.off_for_me) them alone. Each path is
    the skill's folder in its creator's own store, read live.
    """
    selected: list[TurnSkill] = []
    off_for_me = service.off_for_me()
    for slug, skill_dir in sorted(service.shared_with_owner().items()):
        if slug in off_for_me:
            continue
        skill = _skill_from_dir(skill_dir)
        if skill is not None and _used_in(skill, project_name=project_name):
            selected.append(TurnSkill(slug=slug, path=skill_dir))
    return selected


def agent_skill_names() -> frozenset[str]:
    """The skills every person's agent already has from a read-only root
    beside the managed folder: the harness's own (HOST_SKILLS_DIR and the
    doc skill's root, DOC_SKILLS_ROOT) and anton's packaged ones (anton's
    SkillStore.builtin_root).

    anton reads the harness's root ahead of the shared skills and its
    packaged ones after them, so a shared skill by one of these names would
    reach nobody or replace anton's for everyone. Neither is shared
    (SkillService._sharing, cowork.ops.skills.share_skill).
    """
    from anton.core.memory.skills import SkillStore

    from cowork.docs.prompt import DOC_SKILLS_ROOT
    from cowork.harnesses.anton_harness.harness import HOST_SKILLS_DIR

    return frozenset(
        name
        for root in (HOST_SKILLS_DIR, DOC_SKILLS_ROOT, SkillStore().builtin_root)
        for name in readonly_skill_dirs(root).reserved
    )


def reads_shared_skills(scope: TenantScope | None) -> bool:
    """Whether ``scope`` reads the skills other people share with it, from the
    shared-skill list (cowork.shared_skills): a person's scope that keeps
    skills personal (cowork.managed.reads_shared_registry)."""
    return reads_shared_registry(scope, resource=PersonalResource.SKILLS)


def managed_turn_skill_dirs(folder: ManagedFolder) -> dict[str, Path]:
    """Operator-provided copies keep their Factory identity when installed as managed skills."""
    ordinary = {}
    for slug, directory in folder.skill_dirs().items():
        document = (directory / SKILL_FILE).resolve()
        if not is_factory_guidance(document.parent, document.name):
            ordinary[slug] = directory
    return ordinary


def _turn_skill_service(
    scope: TenantScope | None, *, viewer: SkillViewer | None, session: ScopedSession | None
) -> SkillService:
    """The store as a turn of ``viewer`` selects from it: in MindsHub mode
    a missing viewer is the fail-closed one, and an admin's role grants no
    other member's private skills (SkillViewer.for_turns)."""
    if sharing_applies(scope):
        viewer = (viewer or fail_closed_viewer(scope)).for_turns()
    return SkillService(scope, viewer=viewer, session=session)


def has_always_on_rows(*, session: ScopedSession) -> bool:
    """Whether any of the org's skill_access rows is always on: the database
    half of has_always_on_skills, which reads no SKILL.md and lists no store.
    No turn has an always-on skill when it is False. Never outside MindsHub
    mode.

    It reads the rows as they stand, without the backfill that gives each
    skill from before sharing its row (backfill_legacy_access). That backfill
    lists the store on the file store, and every row it writes is shared with
    everyone and never always on, so it can't change this answer;
    has_always_on_skills runs it once this read finds an always-on row."""
    if not sharing_applies(session.scope):
        return False
    from cowork.services.skill_access import access_rows

    return any(row.always_on for row in access_rows(session).values())


def has_always_on_skills(
    scope: TenantScope | None,
    *,
    project_name: str | None,
    viewer: SkillViewer | None,
    session: ScopedSession,
) -> bool:
    """Whether a turn in ``project_name`` puts an always-on skill in its
    prompt: the skills build_turn_skills would flag ``always_on``. The
    routing gate's own answer would not follow one, so such a turn goes to
    the agent (cowork.handlers.responses). Never outside MindsHub mode.

    Reads the org's skill_access rows first, which the turn's selection
    reads anyway, and parses no SKILL.md when none of them is always on.
    """
    svc = _turn_skill_service(scope, viewer=viewer, session=session)
    # No rows outside MindsHub mode (SkillService._access_rows).
    if not any(row.always_on for row in svc._access_rows().values()):
        return False
    return bool(_split_always_on(svc, _selected_turn_skills(svc, project_name, for_wire=True)).always_on)


def build_turn_skills(
    scope: TenantScope | None,
    project_path: str | None = None,
    *,
    project_name: str | None = None,
    viewer: SkillViewer | None = None,
    session: ScopedSession | None = None,
) -> TurnSkills:
    """Skills for a remote turn, by slug: each one's files
    (TurnSkillEntry.files), and ``always_on`` on each skill the turn applies
    on every task.

    Org-keyed through the passed `scope` (the producer binds no ambient scope).
    Selection is select_turn_skills's, by ``project_name``, else this project's
    folder name. In MindsHub mode only the skills ``viewer`` sees go in (a
    missing viewer is the fail-closed one), and the always-on ones
    (_split_always_on) come first, in their order, since the pod renders
    them in the order it reads them. Who each skill is shared with is read
    from ``session``'s skill_access rows (SkillService).

    With Cowork's own skills, which remote_turn_skills adds, this is every
    skill the pod's agent can recall in the turn: the pod's
    anton recalls only what a block names (its cloud turn contract's
    ``skills``), so a skill the caller doesn't see is never there to recall.
    Every cloud turn sends it
    (cowork.handlers.responses.remote_turn_skills).
    """
    svc = _turn_skill_service(scope, viewer=viewer, session=session)
    # A fresh org's store starts empty and there is no org-creation hook, so the
    # builtins are seeded on first read: here, behind ``GET /skills``, and in
    # `_stage_remote_workspace_files`. No-op after the first run, and in local
    # mode.
    svc.ensure_builtin_skills()

    if project_name is None:
        project_name = Path(project_path).name if project_path else None

    # One selection, split by always-on: each SKILL.md is parsed once.
    split = _split_always_on(svc, _selected_turn_skills(svc, project_name, for_wire=True))
    always_on_slugs = {skill.slug for skill in split.always_on}
    out: TurnSkills = {}
    for skill in [*split.always_on, *split.on_demand]:
        files = _skill_wire_files(skill.path, svc.root, skill_md=skill.skill_md)
        if files is None:
            logger.warning(
                "turn skills: dropping %r (no SKILL.md within size bounds)", skill.slug
            )
            continue
        out[skill.slug] = TurnSkillEntry(files=files, always_on=skill.slug in always_on_slugs)
    return out


def link_turn_skills(
    *,
    scope: TenantScope | None,
    project_name: str,
    skills_dir: Path,
    shared_skills_dir: Path | None = None,
    off_for_me: frozenset[str] = frozenset(),
) -> tuple[Path, ...]:
    """Link the skills one in-process turn uses into ``skills_dir``, from the
    asker's own store, and the ones others share with the asker into
    ``shared_skills_dir``. Returns the folders the links point at, own skills
    first, which the turn's code sandbox grants read-only
    (cowork.code_sandbox.build_cell_sandbox).

    For a turn whose project receives no fanned-out links
    (skill_links.links_apply_to). The packaged builtins are seeded into the
    store first, read-only wherever it is partitioned, as a remote turn's
    staging seeds them (ensure_builtin_skills), so a person's first turn
    already has them. Selection is linked_turn_skills's.

    ``shared_skills_dir`` is for a scope that reads shared skills
    (reads_shared_skills): it takes one link per shared_turn_skills skill,
    each into its creator's own store. The caller hands it to anton as a
    read-only skill root after the managed one. anton writes a skill's usage
    counters only under its own skills root (SkillStore.increment_recommended
    finds the skill there alone), so a recall never writes the creator's
    store, and it takes a name from the first read-only root that has one
    (SkillStore._readonly_roots), so a shared skill never hides a host or
    managed skill of the same name.

    ``off_for_me`` is the slugs the asker turned off for themselves
    (cowork.services.skill_user_settings.off_for_me), read by the caller in
    its own unit of work: none of them is linked.
    """
    service = SkillService(scope, off_for_me=off_for_me)
    service.ensure_builtin_skills()
    own = {
        skill.slug: skill.path
        for skill in linked_turn_skills(service=service, project_name=project_name)
    }
    sync_turn_skill_links(skills_dir=skills_dir, wanted=own)
    shared: dict[str, Path] = {}
    if shared_skills_dir is not None:
        shared = {
            skill.slug: skill.path
            for skill in shared_turn_skills(service=service, project_name=project_name)
        }
        sync_turn_skill_links(skills_dir=shared_skills_dir, wanted=shared)
    return (*own.values(), *shared.values())


def artifact_skill_dirs(
    *,
    scope: TenantScope | None,
    project_name: str,
    off_for_me: frozenset[str] = frozenset(),
) -> tuple[Path, ...]:
    """The folders of the asker's own skills that an artifact build follows
    without a recall: part of anton's ``skills_artifact_roots``, beside the
    host's and the managed folder's.

    linked_turn_skills's selection, kept to the skills the turn may change
    (cowork.creators.turn_changer_for): the asker's whole store where skills
    are personal and on the desktop, only the ones they created where every
    person reads one store, and none there for a turn with no person, such
    as a channel's or a shared schedule's, which is no operator. A skill
    another person shares is never among them: it lives in its creator's
    store. anton follows a skill marked ``applies_to: artifacts`` only when
    its folder, links resolved, sits under one of these roots
    (SkillStore.list_for_artifacts), so another person's text never steers
    the asker's build unasked. On the desktop, a folder that holds an entry
    another account owns is never among them (SkillService._is_the_users_skill):
    a desktop turn reads these folders in place of a copy where an adopted
    project's skills/ links to them (copy_project_skills).
    """
    service = SkillService(scope, off_for_me=off_for_me)
    changer = turn_changer_for(scope, resource=PersonalResource.SKILLS)
    own: list[Path] = []
    for turn_skill in linked_turn_skills(service=service, project_name=project_name):
        skill = _skill_from_dir(turn_skill.path)
        if (
            skill is not None
            and (changer is None or changer.may_change(skill.created_by))
            and service._is_the_users_skill(turn_skill.path)
        ):
            own.append(turn_skill.path)
    return tuple(own)


def linked_turn_skills(
    *, service: SkillService, project_name: str | None
) -> list[TurnSkill]:
    """The store's skills link_turn_skills links into a turn's skills folder.

    select_turn_skills's selection, without a slug the managed folder
    reserves, readable or not (SkillService.managed_skill_slugs): anton ranks
    the turn's skills folder above every read-only root, so a linked
    same-named skill would hide the operator's, and the same reserved set
    keeps it out of every fan-out (reconcile_skill_links, reconcile_project).
    """
    reserved = service.managed_skill_slugs()
    return [
        skill
        for skill in select_turn_skills(service=service, project_name=project_name)
        if skill.slug not in reserved
    ]


def _newest_first(skills: list[Skill]) -> list[Skill]:
    return sorted(skills, key=_creation_order, reverse=True)


def _creation_order(skill: Skill) -> tuple[bool, datetime | None]:
    return (skill.created_at is None, skill.created_at)


def _skill_from_dir(
    skill_dir: Path,
    *,
    canonicalize_name: bool = True,
    text: str | None = None,
) -> Skill | None:
    """Read a ``SKILL.md`` folder into a ``Skill``.

    Persisted skill identity is its directory slug. Frontmatter can drift after
    a hand edit or partial filesystem mutation, but reads must not let that
    content select another authorization or builtin identity.
    """
    agent = parse_skill_dir(skill_dir) if text is None else parse_skill_text(text, skill_dir.name)
    if agent is None:
        return None
    skill = Skill.model_construct(**dict(agent))
    if canonicalize_name:
        skill.name = skill_dir.name

    return skill


def _refuse_oversized_skill_md(*, path: Path) -> None:
    """Refuse a SKILL.md past SKILL_MD_MAX_BYTES before parse_skill_dir reads
    it whole. A missing one is left to the parse, which reports it."""
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        return
    if size > SKILL_MD_MAX_BYTES:
        raise SkillTooLargeError(SKILL_MD_TOO_LARGE)


def _zip_directory_size(*, source: BinaryIO) -> int:
    """The size in bytes of a zip's central directory, from its end record.

    ZipFile builds a ZipInfo for every central directory entry as it opens an
    archive, before its caller can check anything, so this reads the end
    record first with zipfile._EndRecData, the reader ZipFile itself uses
    (ZIP64 included). Raises BadZipFile where ZipFile would, an OSError from
    that reader included.
    """
    try:
        end_record = zipfile._EndRecData(source)
    except OSError:
        end_record = None
    if end_record is None:
        raise zipfile.BadZipFile("File is not a zip file")
    return end_record[zipfile._ECD_SIZE]


class SkillOrigin(StrEnum):
    """Where a skill its reader sees comes from."""

    MANAGED = "managed"  # the operator's managed folder: nobody created it
    OWN = "own"  # the reader's own store
    SHARED = "shared"  # someone else's own store, shared with the reader
    PACKAGED = "packaged"  # read-only Factory catalog entry from the application package


@dataclass(frozen=True)
class VisibleSkill:
    """One skill as its reader lists or reads it."""

    skill: Skill
    origin: SkillOrigin
    # In the shared-skill list: every SHARED skill, and an OWN one its
    # reader shares.
    shared: bool = False
    packaged: bool = False  # classification of the store snapshot used to read this entry
    setting_slug: str | None = None  # the original setting of an unshadowed, seeded package

    @property
    def catalog_id(self) -> str:
        if self.origin is SkillOrigin.PACKAGED:
            return FACTORY_CATALOG_PREFIX + self.skill.name
        return self.skill.name


class _Sharing(NamedTuple):
    # The store's own skills its owner shares, by slug.
    by_owner: frozenset[str]
    # Each skill someone else shares that the owner sees, by slug: its folder
    # in its creator's own store.
    with_owner: dict[str, Path]


_NOTHING_SHARED = _Sharing(by_owner=frozenset(), with_owner={})


def _shared_skill_dir(entry: SharedSkill, *, strict: bool = False) -> Path | None:
    """The folder of the skill ``entry`` shares, in its creator's own store,
    or None when that store holds no complete skill by that name. ``strict``
    re-raises a read error other than a missing path (has_complete_skill),
    so a transient failure never reads as "gone"."""
    creator = SkillService(scope_for_identity(org_id=entry.partition_id, user_id=entry.user_id))
    if not creator.allows_skill(entry.skill) or not creator.has_complete_skill(entry.skill, strict=strict):
        return None
    return creator._skill_dir(entry.skill)


@dataclass(frozen=True)
class ProjectReferenceRewrite:
    """One exact, reversible skill edit caused by a project rename."""

    slug: str
    previous_content: bytes
    updated_skill: Skill


@dataclass(frozen=True)
class SkillStoreFolders:
    """Where a skills store keeps its files: the store's own folder for a scope, the
    folder beside it that keeps each adapted skill's starting text, and the packaged
    built-ins. Built from the scope and the store's name alone, never from who reads the
    store: a SkillService's viewer only filters what it shows, so no path rests on it."""

    root: Path
    starting_texts: Path
    packaged: Path

    @classmethod
    def for_scope(cls, scope: TenantScope | None, *, store: str = "skills") -> SkillStoreFolders:
        base = Path(get_app_settings().skill.root_dir)
        if store != "skills":
            base = base.parent / store
        root = scoped_storage_root(base, scope, store=store)
        return cls(
            root=root,
            starting_texts=scoped_storage_root(root.parent / "skill-bases", scope, store="skill-bases"),
            packaged=BUILTIN_SKILLS_DIR,
        )


class SkillService:
    """File-backed skill store using the agentskills.io ``SKILL.md`` format.

    Org mode keys the store per org (``<shared_root>/<org_id>/skills``), and a
    personal scope that keeps skills per person keys it per partition the same
    way; local mode uses the shared root unchanged. Wherever the store is
    partitioned, the packaged builtins are seeded into it lazily and stay
    immutable.

    On a deployment that trusts identity headers, every skill created here
    records its creator in ``metadata.created_by`` (META_CREATED_BY): the
    person's sub, never a value the request or upload carries, and nobody for
    the operator view. An edit, rename or project-rename rewrite keeps it.
    Where skills are personal, a person shares or hides each of their own
    skills (share, stop_sharing, or a create with ``shared``), and reads the
    skills others share with them (shared_with_owner), live from each
    creator's own store and read-only; the creator still changes theirs,
    except its name while it is shared. Where skills are shared, a person
    changes only a skill they created, and the operator view any
    (may_change). All of it is the general store's alone: the Code store
    records no creator and is never in the shared-skill list. With skills
    left shared it is one store with no creator rule, which only a caller on
    the server's own host reaches: its routes are LoopbackDesktopOnly.
    """

    store_name = "skills"
    seed_builtins_in_local_mode = False
    immutable_builtins_in_local_mode = False

    def __init__(
        self,
        scope: TenantScope | None = None,
        *,
        viewer: SkillViewer | None = None,
        session: ScopedSession | None = None,
        off_for_me: frozenset[str] | None = None,
    ) -> None:
        settings = get_app_settings()
        self._scope = scope
        # MindsHub mode only (cowork.services.skill_sharing): who reads the
        # store, so the listing, reads and turns keep to what they see. None
        # reads the whole store, as the project-rename cascade and seeding do.
        self.viewer = viewer
        # MindsHub mode only: the session whose org's skill_access rows say
        # who each skill is shared with (cowork.services.skill_access), read
        # once per instance, after the org's skills from before sharing got
        # theirs (backfill_legacy_access). Without one no row or creator is
        # known, and every skill but a built-in reads as access_rule_for has
        # a skill with neither: nobody's.
        self._session = session
        self._rows: dict[str, SkillAccess] | None = None
        # The creator each skill's attribution row records, read in one query
        # the first time a skill with no skill_access row needs it
        # (access_rule), so a listing doesn't read one row per such skill.
        self._creators: dict[str, str | None] | None = None
        self._backfilled = False
        # The slugs the scope's person turned off for themselves
        # (cowork.services.skill_user_settings): given, as an in-process
        # turn reads them in its own unit of work, else read once from
        # ``session``. Without either, none.
        self._off_for_me = off_for_me
        self.root = SkillStoreFolders.for_scope(scope, store=self.store_name).root
        # Symlink distribution resolves the unkeyed root and scans all project
        # dirs, so it runs only where skills and projects stay unpartitioned
        # (links_apply_to). Keyed on deployment mode too, not just scope — an
        # unscoped service (migration, seeding) must not fan symlinks out of
        # the unkeyed root in org mode either.
        self._link_projects = (
            self.store_name == "skills"
            and settings.tenancy_mode != "org"
            and links_apply_to(scope)
        )
        # Who creates and changes this store's skills, where creators are
        # recorded (cowork.creators).
        self._changer = (
            changer_for(scope, resource=PersonalResource.SKILLS)
            if self.store_name == "skills"
            else None
        )

    @property
    def org_sharing(self) -> bool:
        """Whether this store's skills carry per-skill sharing: the general
        store in MindsHub mode (cowork.services.skill_sharing)."""
        return self.store_name == "skills" and sharing_applies(self._scope)

    def visible_to_viewer(self, skill: Skill, *, packaged: bool | None = None) -> bool:
        """Whether this instance's viewer sees ``skill``, one of the store's
        own. Always outside MindsHub mode, without a viewer, and for a
        packaged built-in."""
        if not self.org_sharing or self.viewer is None:
            return True
        return self.viewer.sees(self.access_rule(skill, packaged=packaged))

    def is_packaged_skill(self, skill: Skill, *, strict: bool = False) -> bool:
        """A new Factory name may already belong to a private skill.

        Only the shipped file and its parsed response can take the built-in
        audience. Ignore Anton's private usage counters, as the turn payload
        does. Extra resources, links, or an unreadable package keep the
        original audience. Mutations still use the immutable slug manifest.
        ``strict`` raises a read error of the package or the store instead,
        for a caller that changes the skill on the answer.
        """
        if skill.name not in self.packaged_builtin_slugs:
            return False
        if skill.name not in FACTORY_SKILL_SLUGS:
            return True
        if self.has_stored_factory_identity(skill.name):
            return False
        try:
            content, shipped = _packaged_factory_skill(BUILTIN_SKILLS_DIR / skill.name)
            return skill == shipped and self._matches_factory_files(skill.name, content)
        except OSError:
            if strict:
                raise
            return False
        except ValueError:
            return False

    def is_shipped_copy(self, *, slug: str) -> bool:
        """Whether the store's copy of a packaged skill still says what Cowork shipped, so a Factory
        agent runs the packaged built-in in its place. Sharing uses ``is_packaged_skill``.

        The copy's folder holds nothing a person added (``_seeded_copy_document``), and its ``SKILL.md`` is a
        shipped version's exact bytes, or a shipped version's skill, the current package's included, once the
        store's own bookkeeping (``STORE_BOOKKEEPING_KEYS``) is left out (``shipped_skill_fingerprint``), since a
        switch or a Projects pick rewrites the whole file. False for a copy that is missing or a link. Raises
        ``OSError`` when the copy or the package can't be read."""
        if slug not in self.packaged_builtin_slugs:
            return False
        try:
            with opened_subdir_nofollow(self.root, self._skill_entry(slug).name) as folder:
                document = _seeded_copy_document(folder=folder)
        except (FileNotFoundError, NotADirectoryError):
            return False
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                return False
            raise
        if document is None:
            return False
        if fingerprint_skill_files({SKILL_FILE: document}) in shipped_builtin_fingerprints(slug):
            return True
        fingerprint = shipped_skill_fingerprint(slug=slug, document=document)
        if fingerprint is None:
            return False
        content, _ = _packaged_factory_skill(BUILTIN_SKILLS_DIR / slug)
        return fingerprint in shipped_skill_fingerprints(slug=slug) or fingerprint == shipped_skill_fingerprint(
            slug=slug, document=content,
        )

    def has_stored_factory_identity(self, slug: str) -> bool:
        """A pre-existing org resource keeps its sharing rule even at a newly reserved slug."""
        return (
            slug in FACTORY_SKILL_SLUGS and self._session is not None and self.org_sharing
            and (slug in self._access_rows() or slug in self._creator_ids())
        )

    def _matches_factory_files(self, slug: str, expected: bytes) -> bool:
        """The returned Markdown and the only distributable file are the shipped bytes."""
        try:
            with opened_subdir_nofollow(self.root, slug) as folder:
                with dir_scandir(folder) as entries:
                    for entry in entries:
                        if (
                            entry.name not in (SKILL_FILE, BUILTIN_RUNTIME_SIDECAR)
                            or not entry.is_file(follow_symlinks=False)
                        ):
                            return False
                fd = dir_open(folder, SKILL_FILE, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
                with os.fdopen(fd, "rb") as document:
                    return stat.S_ISREG(os.fstat(fd).st_mode) and document.read(len(expected) + 1) == expected
        except (FileNotFoundError, NotADirectoryError, ValueError):
            return False
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                return False
            raise

    def _legacy_access_slugs(self) -> Iterator[str]:
        # Before sharing, everyone could read each skill in the org store.
        # A user folder whose name is newly reserved still gets that existing
        # audience on the first backfill. New folders after it get no such row.
        for slug in self.store_slugs():
            if not is_builtin_skill(slug):
                yield slug
            elif slug in FACTORY_SKILL_SLUGS:
                if slug in self._creator_ids():
                    yield slug
                    continue
                expected, _ = _packaged_factory_skill(BUILTIN_SKILLS_DIR / slug)
                try:
                    matches = self._matches_factory_files(slug, expected)
                except OSError as exc:
                    raise FactorySkillUnavailable(slug) from exc
                if not matches:
                    yield slug

    def _access_rows(self) -> dict[str, SkillAccess]:
        if self._session is None or not self.org_sharing:
            return {}
        if self._rows is None:
            from cowork.services.skill_access import access_rows, backfill_legacy_access

            if not self._backfilled:
                try:
                    backfill_legacy_access(self._session, self._legacy_access_slugs)
                except FactorySkillUnavailable as exc:
                    # backfill_legacy_access reads the complete slug list before writing any
                    # rows or its marker. Existing rows remain usable until the next request.
                    logger.warning("Deferring skill access backfill for %s", exc)
                else:
                    self._backfilled = True
            self._rows = access_rows(self._session)
        return self._rows

    def access_rule(self, skill: Skill, *, packaged: bool | None = None) -> SkillAccessRule:
        """Who ``skill``, one of the store's own, is shared with in MindsHub
        mode, and who owns it: its skill_access row's rule, or with no row the
        creator its SharedResourceAttribution records alone (access_rule_for).
        A packaged built-in is shared with everyone and never always on. The
        org's default team is left as stored; SkillViewer.effective reads it
        as everyone."""
        if is_builtin_skill(skill.name) and skill.name not in FACTORY_SKILL_SLUGS:
            return BUILTIN_RULE
        row = self._access_rows().get(skill.name)
        if row is not None:
            return access_rule_for(row)
        creators = self._creator_ids() if self._session is not None and self.org_sharing else {}
        if skill.name not in creators and (packaged if packaged is not None else self.is_packaged_skill(skill)):
            return BUILTIN_RULE
        return access_rule_for(None, creators.get(skill.name))

    def _creator_ids(self) -> dict[str, str | None]:
        """Every skill's recorded creator in the org, by slug, read once per
        instance (SharedResourceAccess.snapshots)."""
        if self._creators is None:
            from cowork.services.shared_resources import SKILL, SharedResourceAccess

            snapshots = SharedResourceAccess(self._session).snapshots(SKILL)
            self._creators = {slug: snapshot.created_by_id for slug, snapshot in snapshots.items()}
        return self._creators

    def forget_access(self) -> None:
        """Drop the rows and creators read so far: the next read asks the
        database again, after a change to them or under a lock another change
        waited on."""
        self._rows = None
        self._creators = None

    def off_for_me(self) -> frozenset[str]:
        """The slugs this scope's person turned off for themselves, read in
        one query per instance (cowork.services.skill_user_settings.off_for_me).
        A turn leaves them out whatever else selects them."""
        if self._off_for_me is None:
            from cowork.services.skill_user_settings import off_for_me

            self._off_for_me = off_for_me(self._session)
        return self._off_for_me

    def forget_off_for_me(self) -> None:
        """Drop the settings read so far, after a change to them."""
        self._off_for_me = None

    @property
    def builtin_skills_dir(self) -> Path:
        return BUILTIN_SKILLS_DIR

    @property
    def builtin_skills_version(self) -> int:
        return BUILTIN_SKILLS_VERSION

    @property
    def builtin_skills_marker(self) -> str:
        return BUILTIN_SKILLS_MARKER

    @property
    def builtin_skills_record(self) -> str:
        return BUILTIN_SKILLS_RECORD

    def packaged_builtins_record(self) -> SeededBuiltins:
        """The record a seeding of this store with the packaged builtins writes."""
        fingerprints = _packaged_builtin_fingerprints(self.builtin_skills_dir)
        return SeededBuiltins(
            version=self.builtin_skills_version,
            builtins={slug: fp for slug, fp in fingerprints.items() if self.includes_packaged_builtin(slug)},
        )

    def allows_skill(self, slug: str) -> bool:
        """Whether this store owns ``slug`` at its product boundary."""
        return slug not in CODE_ONLY_BUILTIN_SKILL_NAMES

    def includes_packaged_builtin(self, slug: str) -> bool:
        return self.allows_skill(slug)

    @property
    def packaged_builtin_slugs(self) -> frozenset[str]:
        """Identities this store ships as immutable packaged skills.

        Immutability is per store. The general store owns
        ``BUILTIN_SKILL_SLUGS`` and the Code store owns
        ``CODE_ONLY_BUILTIN_SKILL_NAMES``, so a store must not consult the
        other's manifest and conclude its own packaged skill is editable.
        """
        return BUILTIN_SKILL_SLUGS

    def builtin_skill_names(self) -> set[str]:
        root = self.builtin_skills_dir
        if not root.is_dir():
            return set()
        return {
            path.name
            for path in root.iterdir()
            if path.is_dir()
            and (path / SKILL_FILE).exists()
            and self.includes_packaged_builtin(path.name)
        }

    # ── helpers ──────────────────────────────────────────────────────────────
    def _skill_entry(self, slug: str) -> Path:
        """Return the validated lexical entry without following a slug symlink."""
        validate_name(slug)
        safe_slug = os.path.basename(slug)
        if (
            safe_slug != slug
            or safe_slug in {"", ".", ".."}
            or "\\" in safe_slug
            or "\0" in safe_slug
        ):
            raise ValueError(f"Invalid skill name: {slug!r}")
        root = os.path.abspath(self.root)
        entry = os.path.abspath(os.path.join(root, safe_slug))
        root_prefix = root if root.endswith(os.sep) else f"{root}{os.sep}"
        if not entry.startswith(root_prefix):
            raise ValueError(f"Invalid skill name: {slug!r}")
        return Path(entry)

    def _skill_dir(self, slug: str) -> Path:
        entry = self._skill_entry(slug)
        root = os.path.realpath(self.root)
        skill_dir = os.path.realpath(entry)
        root_prefix = root if root.endswith(os.sep) else f"{root}{os.sep}"
        if not skill_dir.startswith(root_prefix):
            raise ValueError(f"Invalid skill name: {slug!r}")
        return Path(skill_dir)

    def _is_immutable_builtin(self, slug: str) -> bool:
        protected = self.immutable_builtins_in_local_mode or (
            self._scope is not None
            and self._scope.partitioned_for(PersonalResource.SKILLS)
        )
        return bool(protected and slug in self.packaged_builtin_slugs)

    def _managed_for_store(self) -> ManagedFolder | None:
        """The operator's managed folder where this store sits beside it: the
        general catalogue, never the Code store. None without a managed folder
        (cowork.managed)."""
        if self.store_name != "skills":
            return None
        return managed_folder()

    def managed_skill_dirs(self) -> dict[str, Path]:
        """The operator's readable managed skills beside this store, by slug
        (ManagedFolder.skill_dirs): what the listing shows."""
        managed = self._managed_for_store()
        return {} if managed is None else managed.skill_dirs()

    def managed_skill_slugs(self) -> frozenset[str]:
        """Every slug the managed folder beside this store reserves, readable
        or not (ManagedFolder.skill_slugs): an unreadable managed skill keeps
        its name, so a create under it is refused rather than clobbering the
        operator's skill, and a same-named skill of the owner's is never
        linked over it."""
        managed = self._managed_for_store()
        return frozenset() if managed is None else managed.skill_slugs()

    def is_managed_skill(self, slug: str) -> bool:
        return slug in self.managed_skill_slugs()

    def is_brand_guidelines(self, slug: str) -> bool:
        """Whether ``slug`` is the org's generated Brand guidelines skill:
        BRAND_GUIDELINES_SLUG while the store's folder by that name is the
        generated one (META_MANAGED_BY), in every mode. A person's own skill
        of that name is theirs to change."""
        if slug != BRAND_GUIDELINES_SLUG or self.store_name != "skills":
            return False
        try:
            skill_dir = self._skill_entry(slug)
        except ValueError:
            return False
        skill = _skill_from_dir(skill_dir) if (skill_dir / SKILL_FILE).is_file() else None
        return skill is not None and skill.metadata.get(META_MANAGED_BY) == BRAND_GUIDELINES_MANAGER

    @cached_property
    def _sharing(self) -> _Sharing:
        """What this store's owner shares and is shared, read live from the
        shared-skill list (cowork.shared_skills); nothing for a scope that
        reads no shared skills (reads_shared_skills) or another store.
        Read once per instance, which is one request or turn (_registry);
        after this instance changes the list, built again from the list the
        change left (_forget_sharing).

        A skill someone else shares is skipped when its creator's store no
        longer holds it, and hidden by a same-named skill earlier in the
        owner's order: a built-in, one the agent already has (agent_skill_names),
        a managed skill, then an entry of the owner's own store. A new Factory
        starter leaves the name of an existing share available. For a name
        two people share, the first entry wins. A
        malformed list shares nothing and logs a warning naming the file
        (read_shared_skills).
        """
        if self.store_name != "skills" or not reads_shared_skills(self._scope):
            return _NOTHING_SHARED
        registry = self._registry.root
        partition = self._scope.org_id
        managed = managed_folder()
        taken = {
            *(self.packaged_builtin_slugs - FACTORY_SKILL_SLUGS),
            *agent_skill_names(),
            *(() if managed is None else managed.skill_slugs()),
        }
        own_entries = self._own_entry_names()
        with_owner: dict[str, Path] = {}
        for entry in registry:
            if entry.partition_id == partition or entry.skill in taken or entry.skill in with_owner:
                continue
            if entry.skill in own_entries:
                if entry.skill not in FACTORY_SKILL_SLUGS:
                    continue
                try:
                    own = self.get_skill(entry.skill)
                except ValueError:
                    continue
                if not self.is_packaged_skill(own):
                    continue
            skill_dir = _shared_skill_dir(entry)
            if skill_dir is not None:
                with_owner[entry.skill] = skill_dir
        return _Sharing(
            by_owner=frozenset(entry.skill for entry in registry if entry.partition_id == partition),
            with_owner=with_owner,
        )

    def _own_entry_names(self) -> set[str]:
        return {entry.name for entry in self.root.iterdir()} if self.root.is_dir() else set()

    @cached_property
    def _registry(self) -> SharedSkills:
        """The shared-skill list as this instance last saw it: read once
        (read_shared_skills), or the list this instance's last change left."""
        return shared_skills.read_shared_skills()

    def _forget_sharing(self, *, left: SharedSkills | None = None) -> None:
        """Drop the cached _sharing after a change to the list, so this
        instance's next read sees the change. ``left`` is the list the change
        left, read under the list's lock, so it holds every other writer's
        change too, and the next read takes it rather than the file; without
        it, the next read reads the file again."""
        self.__dict__.pop("_sharing", None)
        if left is None:
            self.__dict__.pop("_registry", None)
        else:
            self.__dict__["_registry"] = left

    def shared_with_owner(self) -> dict[str, Path]:
        """Each skill someone else shares with this store's owner that they
        see, by slug: its folder in its creator's own store (_sharing)."""
        return self._sharing.with_owner

    def shared_by_owner(self) -> frozenset[str]:
        """The slugs of this store's own skills that its owner shares."""
        return self._sharing.by_owner

    def refuse_unchangeable(self, *slugs: str, creating: bool = False) -> None:
        """Refuse a change that would write, rename into or remove any of
        ``slugs`` when the owner can't change that name: a slug the managed
        folder holds, in every mode and scope, or one someone else shares with
        the owner (shared_with_owner). Both answer SHARED_SKILL_REFUSAL. Needs
        no read of the owner's own store, which may not hold the name.

        ``creating`` is for a create, upload or rename into ``slugs``, where
        the caller is making a new skill of their own rather than changing a
        skill someone shares: a name someone else shares then answers
        SkillAlreadyExistsError, which names the way out, a different name. A
        managed name keeps SHARED_SKILL_REFUSAL even on a create, since nobody
        may hold the operator's reserved name.
        """
        if any(slug.startswith(FACTORY_CATALOG_PREFIX) for slug in slugs):
            raise SkillImmutableError("Packaged Factory skills are read-only.")
        if any(self.is_managed_skill(slug) for slug in slugs):
            raise SkillImmutableError(SHARED_SKILL_REFUSAL)
        if any(self.is_brand_guidelines(slug) for slug in slugs):
            raise SkillImmutableError(BRAND_GUIDELINES_REFUSAL)
        if (
            creating
            and self.org_sharing
            and BRAND_GUIDELINES_SLUG in slugs
            and not self._skill_entry(BRAND_GUIDELINES_SLUG).exists()
        ):
            raise SkillImmutableError(BRAND_GUIDELINES_NAME_RESERVED)
        shared = self.shared_with_owner()
        taken = [slug for slug in slugs if slug in shared]
        if taken:
            if creating:
                raise SkillAlreadyExistsError(
                    f"Someone else shares a skill named '{taken[0]}'. Choose another name."
                )
            raise SkillImmutableError(SHARED_SKILL_REFUSAL)

    def may_change(self, skill: Skill) -> bool:
        """Whether the owner may change ``skill``, one of the store's own:
        always, except in the deployment's base store every person reads
        (skills left shared on a deployment that trusts identity headers),
        where a person may change only a skill they created and the operator
        view any (cowork.creators.Changer.may_change)."""
        return self._changer is None or self._changer.may_change(skill.created_by)

    def _refuse_unless_changeable(self, skill: Skill | None) -> None:
        """Refuse a change the owner may not make to one of the store's own
        skills (may_change); ``None``, a folder with no parseable SKILL.md,
        records no creator."""
        creator = None if skill is None else skill.created_by
        if self._changer is not None and not self._changer.may_change(creator):
            raise SkillImmutableError(SHARED_SKILL_REFUSAL)

    def _stamp_creator(self, metadata: dict[str, str]) -> None:
        """Record in ``metadata`` who creates the skill, where creators are
        recorded: the changer's (cowork.creators.Changer.creator), never a
        value the caller passed.

        In MindsHub mode, nothing, and any creator an uploaded SKILL.md
        claims is dropped: the skill's owner is its skill_access row's
        (the route writes it beside the skill) and its creator its
        SharedResourceAttribution's, so a third copy in the file could only
        disagree with them."""
        if self.org_sharing:
            metadata.pop(META_CREATED_BY, None)
            return
        if self._changer is None:
            return
        metadata.pop(META_CREATED_BY, None)
        if self._changer.creator is not None:
            metadata[META_CREATED_BY] = self._changer.creator

    # ── sharing one skill ────────────────────────────────────────────────────
    @property
    def sharing_available(self) -> bool:
        """Whether this store's owner may share their own skills one at a
        time: a person's scope, with their sub, that keeps skills personal.
        A personal scope already means local tenancy that trusts identity
        headers. Never for hosted org tenancy, the desktop, the operator
        view, skills left shared or another store."""
        scope = self._scope
        return (
            self.store_name == "skills"
            and scope is not None
            and scope.personal
            and scope.user_id is not None
            and scope.partitioned_for(PersonalResource.SKILLS)
        )

    def refuse_unless_sharing_available(self) -> None:
        """Answers SKILL_SHARING_UNAVAILABLE where sharing_available is false."""
        if not self.sharing_available:
            raise SkillSharingUnavailableError(SKILL_SHARING_UNAVAILABLE)

    def _refuse_shared_name(self, slug: str) -> None:
        """Refuse to share ``slug`` when everyone already has a skill by that
        name ahead of a shared one: a packaged built-in, one the agent
        already has (agent_skill_names), or a managed skill. A share of
        any of them would reach nobody, or replace anton's own for
        everyone."""
        if is_builtin_skill(slug):
            raise SkillSharingError(
                f"{slug} is a built-in skill that everyone already has, so it can't be shared."
            )
        if slug in agent_skill_names():
            raise SkillSharingError(
                f"Everyone's agent already has a skill named {slug}, so sharing yours would "
                "reach nobody. Rename your skill before you share it."
            )
        if self.is_managed_skill(slug):
            raise SkillSharingError(
                f"A built-in skill is already named {slug}, so sharing yours would reach "
                "nobody. Rename your skill before you share it."
            )

    def _refuse_links(self, slug: str) -> None:
        """Refuse to share a skill that holds a link: everyone would read
        whatever it points at. Walks the folder without following one."""
        skill_dir = self._skill_entry(slug)
        for directory, subdirectories, files in os.walk(skill_dir):
            for name in [*subdirectories, *files]:
                entry = Path(directory) / name
                if entry.is_symlink():
                    raise SkillSharingError(
                        f"This skill holds a link, {entry.relative_to(skill_dir).as_posix()}. "
                        "Remove it before you share the skill."
                    )

    def share(self, slug: str) -> bool:
        """Share the owner's own skill ``slug`` with everyone, read-only.

        Refused, in this order: where sharing is unavailable
        (SkillSharingUnavailableError), for a name everyone already has
        (_refuse_shared_name), for a skill the store doesn't hold
        (SkillNotFoundError), for one it can't read in full, for one holding
        a link, and for a name someone else already shares a live skill
        under (_add_own_entry). Returns whether it added an entry: False when
        the skill is already shared, with nothing written.
        """
        self.refuse_unless_sharing_available()
        self._refuse_shared_name(slug)
        self.get_skill(slug)
        if not self.has_complete_skill(slug):
            raise SkillSharingError(f"Skill {slug} can't be read in full, so it can't be shared.")
        self._refuse_links(slug)
        return self._add_own_entry(slug)

    def stop_sharing(self, slug: str) -> bool:
        """Remove every entry of the owner's for ``slug`` from the list, and
        return whether there was one. Needs no skill folder: an entry left
        by a skill that is gone is removed too."""
        self.refuse_unless_sharing_available()
        partition = self._scope.org_id
        removed = False

        def without_own_entry(current: SharedSkills) -> SharedSkills:
            nonlocal removed
            kept = tuple(
                entry
                for entry in current.root
                if not (entry.partition_id == partition and entry.skill == slug)
            )
            removed = len(kept) != len(current.root)
            return SharedSkills(kept)

        try:
            left = shared_skills.change_shared_skills(change=without_own_entry)
        except BaseException:
            self._forget_sharing()
            raise
        self._forget_sharing(left=left)
        return removed

    def _add_own_entry(self, slug: str) -> bool:
        """Add the owner's entry for ``slug`` under the list's lock, and
        return whether it was added: False when the owner already shares it.
        Refused when someone else already shares a live skill by that name,
        since everyone reads the first; an entry whose skill is gone doesn't
        count."""
        scope = self._scope
        added = False

        def with_own_entry(current: SharedSkills) -> SharedSkills:
            nonlocal added
            # Scan every entry for the slug before deciding: a dead own entry
            # listed ahead of someone else's live share must not short-circuit
            # the live-share check, or a duplicate would slip through.
            own_exists = False
            for entry in current.root:
                if entry.skill != slug:
                    continue
                if entry.partition_id == scope.org_id:
                    own_exists = True
                    continue
                try:
                    live = _shared_skill_dir(entry, strict=True) is not None
                except OSError as error:
                    raise SharedSkillsBusyError(SKILL_SHARING_BUSY) from error
                if live:
                    raise SkillSharingError(
                        f"Someone else already shares a skill named {slug}. Rename your "
                        "skill before you share it."
                    )
            if own_exists:
                return current
            added = True
            own = SharedSkill(user_id=scope.user_id, partition_id=scope.org_id, skill=slug)
            return SharedSkills((*current.root, own))

        try:
            left = shared_skills.change_shared_skills(change=with_own_entry)
        except BaseException:
            self._forget_sharing()
            raise
        self._forget_sharing(left=left)
        return added

    def _refuse_unless_shareable_on_create(self, slug: str) -> None:
        """The checks a skill created shared passes before any file is
        written: sharing is available, and its name is one a share reaches
        (_refuse_shared_name)."""
        self.refuse_unless_sharing_available()
        self._refuse_shared_name(slug)

    def _clear_leftover_entry(self, slug: str) -> None:
        """Before a new skill of the owner's is written at ``slug``, which the
        store doesn't hold, remove the owner's entry the list still has for
        a skill of theirs by that name that is gone, so the new skill is
        never shared unless they chose it.

        Reads under the list's lock (stop_sharing), not the forgiving cached
        _sharing: a list the filesystem can't read answers busy here, rather
        than letting a leftover entry survive and silently share the new
        skill once the read recovers. stop_sharing writes nothing when no
        entry matches, unless the list is malformed, which it replaces.
        Skipped when the list file doesn't exist, so a create where nobody
        ever shared anything never creates the shared folder."""
        if self.sharing_available and shared_skills.shared_skills_file().exists():
            self.stop_sharing(slug)

    def _share_new_skill(self, slug: str) -> None:
        """Share the skill a create just wrote at ``slug``. When adding the
        entry fails, for any reason, the new folder is removed first: no
        skill created shared is ever left behind unshared."""
        try:
            self._add_own_entry(slug)
        except Exception:
            self._rmtree_direct_child(self.root, slug, ignore_errors=True)
            raise

    def as_own(self, skill: Skill, *, packaged: bool | None = None) -> VisibleSkill:
        """``skill``, one of the store's own, as its owner sees it."""
        return VisibleSkill(
            skill=skill, origin=SkillOrigin.OWN, shared=skill.name in self.shared_by_owner(),
            packaged=self.is_packaged_skill(skill) if packaged is None else packaged,
        )

    def _refuse_if_reserved(self, slug: str, *, creating: bool = False) -> None:
        """Refuse a change that would write, rename into or remove ``slug``.

        A slug the owner can't change, managed or shared with them, is refused
        with SHARED_SKILL_REFUSAL (refuse_unchangeable); on a create, upload or
        rename into ``slug`` (``creating``), a name someone else shares answers
        SkillAlreadyExistsError instead. A packaged builtin slug is refused
        wherever builtins are immutable (_is_immutable_builtin).
        """
        self.refuse_unchangeable(slug, creating=creating)
        if self._is_immutable_builtin(slug):
            raise SkillImmutableError(builtin_skill_refusal(slug))

    def _ensure_root(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _replace_direct_child(directory: Path, source: str, destination: str) -> None:
        """Swap a temp file onto its final name without re-resolving by path.

        The durable write is the last step of every skill mutation, so the
        destination must not be re-opened by name here: a link planted between
        the write and the swap would otherwise receive the bytes.
        """
        with pinned_dir(directory, nofollow_base=True) as pinned:
            dir_replace(pinned, source, destination)

    @staticmethod
    def _rmtree_direct_child(
        root: Path,
        name: str,
        *,
        ignore_errors: bool = False,
    ) -> None:
        try:
            with pinned_dir(root, nofollow_base=True) as directory:
                dir_rmtree(directory, name)
        except OSError:
            if not ignore_errors:
                raise

    @staticmethod
    def _unlink_direct_child(
        root: Path,
        name: str,
        *,
        ignore_errors: bool = False,
    ) -> None:
        """Unlink a direct child of ``root`` against a pinned descriptor."""
        try:
            with pinned_dir(root, nofollow_base=True) as directory:
                dir_unlink(directory, name)
        except OSError:
            if not ignore_errors:
                raise

    @staticmethod
    def _rename_direct_child(
        source_root: Path,
        source_name: str,
        destination_root: Path,
        destination_name: str,
    ) -> None:
        """Move a direct child between trusted roots, pinning both by descriptor.

        A path-based rename re-walks every component, so a link planted at
        either end after the containment check redirects the move onto whatever
        it points at. Pinning the roots leaves the kernel resolving only the
        final name against the inode already opened, and a link squatting the
        destination name is replaced rather than followed.
        """
        if source_root == destination_root:
            with pinned_dir(source_root, nofollow_base=True) as root:
                dir_rename(root, source_name, root, destination_name)
            return
        with pinned_dir(source_root, nofollow_base=True) as source, pinned_dir(
            destination_root,
            create=True,
            nofollow_base=True,
        ) as destination:
            dir_rename(source, source_name, destination, destination_name)

    @staticmethod
    def _slug_from_label(label: str) -> str:
        """Normalize a user-supplied label into a slug, rejecting empties.

        A label made only of symbols/whitespace normalizes to "" — surface a
        clear validation error instead of letting it resolve to the root dir.
        """
        slug = normalize_name(label)
        if not slug:
            raise ValueError(
                f"Skill name {label!r} must contain at least one letter or digit."
            )
        return slug

    @staticmethod
    def _build_metadata(
        slug: str,
        name: str | None,
        created_at: datetime,
    ) -> dict[str, str]:
        metadata: dict[str, str] = {}
        if name and name != slug:
            metadata[META_DISPLAY_NAME] = name
        metadata[META_CREATED_AT] = created_at.isoformat()
        return metadata

    @staticmethod
    def _apply_metadata_flags(
        metadata: dict[str, str],
        enabled: bool | None,
        projects: list[str] | None,
    ) -> None:
        """Write enabled/projects into ``metadata`` (kept clean: omit defaults)."""
        if enabled is not None:
            if enabled:
                metadata.pop(META_ENABLED, None)  # default-on
            else:
                metadata[META_ENABLED] = "false"
        if projects is not None:
            joined = ",".join(p.strip() for p in projects if p.strip())
            if joined:
                metadata[META_PROJECTS] = joined
            else:
                metadata.pop(META_PROJECTS, None)

    # ── reads ────────────────────────────────────────────────────────────────
    def store_slugs(self) -> list[str]:
        """Every skill folder of the store, by name, whether or not its
        SKILL.md parses: each direct child directory whose name allows_skill
        and validate_name accept and that holds a SKILL.md. What the one-time
        backfill gives a row (cowork.services.skill_access.backfill_legacy_access),
        so a skill whose file can't be read at that moment keeps its row
        shared with everyone for when the file is fixed; list_skills leaves
        such a folder out."""
        if not self.root.exists():
            return []
        slugs: list[str] = []
        for entry in self.root.iterdir():
            if not (
                self.allows_skill(entry.name)
                and entry.is_dir()
                and (entry / SKILL_FILE).exists()
            ):
                continue
            try:
                validate_name(entry.name)
            except ValueError:
                continue
            slugs.append(entry.name)
        return sorted(slugs)

    def list_skills(self) -> list[Skill]:
        """The store's own skills, newest first; on the desktop only the folders that are the user's (_is_the_users_skill)."""
        if not self.root.exists():
            return []
        skills: list[Skill] = []
        for entry in self.root.iterdir():
            if (
                self.allows_skill(entry.name)
                and entry.is_dir()
                and (entry / SKILL_FILE).exists()
                and self._is_the_users_skill(entry)
            ):
                skill = _skill_from_dir(entry, canonicalize_name=True)
                if skill is not None:
                    skills.append(skill)
        return _newest_first(skills)

    def skills_left_out(self) -> list[str]:
        """The slugs of the store's skill folders that list_skills leaves out as not the user's own (_is_the_users_skill)."""
        if not self.root.exists():
            return []
        return sorted(
            entry.name
            for entry in self.root.iterdir()
            if entry.is_dir() and (entry / SKILL_FILE).exists() and not self._is_the_users_skill(entry)
        )

    def _is_the_users_skill(self, skill_dir: Path, *, recheck: bool = False) -> bool:
        """Whether the store's skill folder ``skill_dir`` counts as the user's own.

        On the desktop (protect_desktop_project_dirs) the store is a folder in
        the Cowork home from before the upgrade, which an older build left
        open to other accounts where the umask allowed it. A skill folder
        another account put there, or one that holds an entry another account
        owns, would be listed as the user's, linked into every project and
        read by every turn, its scripts included. So it counts only while
        every entry in it is the user's (first_entry_not_the_users), and one
        that isn't is left out with a warning. Check again when selecting
        a skill to use in place. An edit inside a nested directory can add
        a link without changing the identity of the top folder. Elsewhere
        every folder counts.
        """
        if not get_app_settings().protect_desktop_project_dirs:
            return True
        try:
            seen = os.lstat(skill_dir)
        except FileNotFoundError:
            return False
        key = (str(skill_dir), seen.st_dev, seen.st_ino)
        verdict = _SKILL_FOLDER_VERDICTS.get(key)
        if verdict is None or recheck:
            found = first_entry_not_the_users(skill_dir, reject_links=True)
            if found is not None and verdict is not False:
                logger.warning(
                    "Left a skill out because its folder contains an unchecked link or an entry that could "
                    "not be verified as yours. Check the folder and restart Cowork",
                    extra={"event": "skill_left_out", "reason": found.refusal().reason},
                )
            verdict = found is None
            _SKILL_FOLDER_VERDICTS[key] = verdict
        return verdict

    def _managed_skills(self) -> dict[str, Skill]:
        managed: dict[str, Skill] = {}
        for slug, skill_dir in self.managed_skill_dirs().items():
            skill = _skill_from_dir(skill_dir, canonicalize_name=True)
            if skill is not None and self.allows_skill(slug):
                managed[slug] = skill
        return managed

    def list_visible_skills(self) -> list[VisibleSkill]:
        """The skills this store's owner sees, newest first: the managed
        skills, the store's own except one whose slug a managed skill holds,
        and the ones others share with the owner (shared_with_owner).

        For the skills listing only. list_skills and get_skill stay store-only,
        so the project-rename cascade and the link reconciliation, which write
        what they read back into the store, never reach a managed or shared
        skill.
        """
        managed = self._managed_skills()
        sharing = self._sharing
        visible = [
            VisibleSkill(skill=skill, origin=SkillOrigin.MANAGED) for skill in managed.values()
        ]
        # In an org the package always has its own public identity. Its presence or
        # address must never reveal that another member owns a private name collision.
        packaged_names = set(FACTORY_SKILL_SLUGS) if self.org_sharing else set()
        unshadowed_packages = set()
        for skill in self.list_skills():
            reserved = skill.name in FACTORY_SKILL_SLUGS
            shadowed = skill.name in managed or skill.name in sharing.with_owner
            packaged = self.is_packaged_skill(skill)
            if reserved and (shadowed or not packaged):
                packaged_names.add(skill.name)
            if reserved and packaged and not shadowed:
                unshadowed_packages.add(skill.name)
            if shadowed or (packaged and skill.name in packaged_names):
                continue
            if self.visible_to_viewer(skill, packaged=packaged):
                visible.append(self.as_own(skill, packaged=packaged))
        for skill_dir in sharing.with_owner.values():
            skill = _skill_from_dir(skill_dir)
            if skill is not None:
                visible.append(VisibleSkill(skill=skill, origin=SkillOrigin.SHARED, shared=True))
        if self.store_name == "skills":
            for slug in sorted(packaged_names):
                try:
                    visible.append(self._factory_catalog_entry(slug, seeded=slug in unshadowed_packages))
                except FactorySkillUnavailable:
                    logger.warning("Cannot read packaged Factory skill %s", slug)
        return sorted(visible, key=lambda seen: _creation_order(seen.skill), reverse=True)

    def _factory_catalog_entry(self, slug: str, *, seeded: bool | None = None) -> VisibleSkill:
        if slug not in FACTORY_SKILL_SLUGS or self.store_name != "skills":
            raise SkillNotFoundError(f"Unknown Factory skill: {slug!r}")
        _, skill = _packaged_factory_skill(BUILTIN_SKILLS_DIR / slug)
        if seeded is None:
            # Existing bare URLs and per-person overrides still select a genuine
            # store package. A collision keeps every bare override on the old skill.
            seeded = False
            if slug not in self.managed_skill_slugs() and slug not in self.shared_with_owner():
                try:
                    own = self.get_skill(slug)
                except (OSError, ValueError):
                    pass
                else:
                    seeded = self.is_packaged_skill(own)
        return VisibleSkill(
            skill=skill, origin=SkillOrigin.PACKAGED, packaged=True, setting_slug=slug if seeded else None,
        )

    def get_visible_skill(self, slug: str) -> VisibleSkill:
        """The skill ``slug`` names for its owner: the managed one when the
        managed folder holds it, one someone else shares with them, else the
        store's own (get_skill)."""
        if slug.startswith(FACTORY_CATALOG_PREFIX):
            return self._factory_catalog_entry(slug.removeprefix(FACTORY_CATALOG_PREFIX))
        managed = self._managed_skills().get(slug)
        if managed is not None:
            return VisibleSkill(skill=managed, origin=SkillOrigin.MANAGED)
        shared_dir = self.shared_with_owner().get(slug)
        shared = None if shared_dir is None else _skill_from_dir(shared_dir)
        if shared is not None:
            return VisibleSkill(skill=shared, origin=SkillOrigin.SHARED, shared=True)
        skill = self.get_skill(slug)
        packaged = self.is_packaged_skill(skill)
        if not self.visible_to_viewer(skill, packaged=packaged):
            raise SkillNotFoundError(f"Skill {slug!r} not found.")
        if self.org_sharing and packaged and slug in FACTORY_SKILL_SLUGS:
            return self._factory_catalog_entry(slug, seeded=True)
        return self.as_own(skill, packaged=packaged)

    def get_seen_skill(self, slug: str) -> Skill:
        """get_skill, kept to what this instance's viewer sees: a skill they
        don't see answers SkillNotFoundError, as one that doesn't exist does,
        so its name gives nothing away."""
        skill = self.get_skill(slug)
        if not self.visible_to_viewer(skill):
            raise SkillNotFoundError(f"Skill {slug!r} not found.")
        return skill

    def get_skill(self, slug: str) -> Skill:
        if not self.allows_skill(slug):
            raise SkillNotFoundError(f"Skill {slug!r} not found.")
        skill_dir = self._skill_dir(slug)
        skill = (
            _skill_from_dir(skill_dir, canonicalize_name=True)
            if (skill_dir / SKILL_FILE).exists() and self._is_the_users_skill(skill_dir)
            else None
        )
        if skill is None:
            raise SkillNotFoundError(f"Skill {slug!r} not found.")
        return skill

    def has_complete_skill(self, slug: str, *, strict: bool = False) -> bool:
        """Whether ``slug`` has a regular, parseable canonical skill file.

        A pending create may outlive the process that reserved it.  The directory
        alone is not evidence that the filesystem mutation survived: ``_write``
        creates it before replacing ``SKILL.md``.  Recovery must therefore reject
        empty directories, temporary files, symlinks, malformed frontmatter, and
        a file whose declared identity does not match its directory.

        ``strict`` separates "the skill is gone" from "the filesystem couldn't
        answer": a read error other than a missing path then raises instead of
        reading as absent, so the locked duplicate-share check never counts a
        live skill it merely failed to read as gone.
        """
        skill_dir = self._skill_entry(slug)
        skill_file = skill_dir / SKILL_FILE
        try:
            if skill_dir.is_symlink() or not skill_dir.is_dir():
                return False
            if skill_file.is_symlink() or not skill_file.is_file():
                return False
            parsed = _skill_from_dir(skill_dir, canonicalize_name=False)
        except (UnicodeError, ValueError):
            return False
        except FileNotFoundError:
            return False
        except OSError:
            if strict:
                raise
            return False
        return parsed is not None and parsed.name == slug

    def discard_incomplete_skill(self, slug: str) -> bool:
        """Atomically move aside and remove an invalid stale-create directory.

        Moving to a unique staging path first means a later create can claim the
        canonical slug without a delayed cleanup deleting its new directory.
        Symlinks and non-directory entries are moved as entries and then unlinked;
        they are never followed by ``rmtree``.
        """
        if self.has_complete_skill(slug):
            return False
        source = self._skill_entry(slug)
        staging_root = self.root / ".incomplete-staging"
        staging_root.mkdir(parents=True, exist_ok=True)
        staged = staging_root / f"{source.name}-{uuid4()}"
        try:
            self._rename_direct_child(
                self.root,
                source.name,
                staging_root,
                staged.name,
            )
        except FileNotFoundError:
            return False
        if staged.is_symlink() or not staged.is_dir():
            self._unlink_direct_child(
                staging_root,
                staged.name,
                ignore_errors=True,
            )
        else:
            self._rmtree_direct_child(staging_root, staged.name)
        return True

    # ── writes ───────────────────────────────────────────────────────────────
    def create_skill(
        self,
        label: str,
        instructions: str,
        name: str | None = None,
        description: str | None = None,
        enabled: bool | None = None,
        projects: list[str] | None = None,
        *,
        shared: bool = False,
        factory_fields: FactorySkillFields | None = None,
    ) -> Skill:
        """Create a skill, shared with everyone, read-only, when ``shared``.

        A shared create runs every share check that needs no file
        (_refuse_unless_shareable_on_create) before writing anything, and
        removes the new folder when adding its entry then fails
        (_share_new_skill). A create that isn't shared first removes an
        entry the owner's list still has for a gone skill by that name.
        """
        label = self._slug_from_label(label)
        self._refuse_if_reserved(label, creating=True)
        if not self.allows_skill(label):
            raise ValueError(f"Skill name {label!r} is reserved for MindsHub Code.")
        if self._skill_dir(label).exists():
            raise SkillAlreadyExistsError(f"A skill named '{label}' already exists.")
        if shared:
            self._refuse_unless_shareable_on_create(label)
        else:
            self._clear_leftover_entry(label)

        metadata = self._build_metadata(label, name, datetime.now(UTC))
        self._apply_metadata_flags(metadata, enabled, projects)
        if factory_fields is not None:
            factory_fields.apply_to(metadata)
        self._stamp_creator(metadata)
        skill = Skill(
            name=label,
            instructions=instructions or "",
            # description is required and non-empty by spec; fall back to the
            # display name / slug so we never write an empty value.
            description=(description or "").strip() or name or label,
            metadata=metadata,
        )
        try:
            self._write(skill, create=True)
        except FileExistsError:
            raise SkillAlreadyExistsError(f"A skill named '{label}' already exists.")
        if shared:
            self._share_new_skill(label)
        return self.get_skill(label)

    def update_skill(
        self,
        skill_id: str,
        label: str | None = None,
        name: str | None = None,
        description: str | None = None,
        instructions: str | None = None,
        enabled: bool | None = None,
        projects: list[str] | None = None,
        *,
        factory_fields: FactorySkillFields | None = None,
    ) -> Skill:
        self._refuse_if_reserved(skill_id)
        skill = self.get_skill(skill_id)
        # ``skill_id`` may be a same-root alias, so the reservation is
        # re-checked against the directory this edit would rewrite.
        self._refuse_if_reserved(skill.name)
        self._refuse_unless_changeable(skill)
        original_state = (
            skill.name,
            skill.display_name,
            skill.description,
            skill.instructions,
            skill.enabled,
            skill.projects,
        )
        metadata = dict(skill.metadata)
        self._apply_metadata_flags(metadata, enabled, projects)
        factory_changed = factory_fields is not None and factory_fields.apply_to(metadata)

        new_slug = skill.name
        if label is not None:
            new_slug = self._slug_from_label(label)
            self._refuse_if_reserved(new_slug, creating=new_slug != skill.name)
            if new_slug != skill.name and skill.name in self.shared_by_owner():
                raise SkillImmutableError(SHARED_SKILL_RENAME_REFUSAL)

        if name is not None:
            if name and name != new_slug:
                metadata[META_DISPLAY_NAME] = name
            else:
                metadata.pop(META_DISPLAY_NAME, None)
        if description is not None:
            skill.description = description.strip() or skill.display_name or new_slug
        if instructions is not None:
            skill.instructions = instructions

        renaming = new_slug != skill.name
        if renaming and self._skill_dir(new_slug).exists():
            raise SkillAlreadyExistsError(f"A skill named '{new_slug}' already exists.")
        if renaming:
            self._clear_leftover_entry(new_slug)

        candidate = skill.model_copy(deep=True)
        candidate.name = new_slug
        candidate.metadata = metadata
        if (
            candidate.name,
            candidate.display_name,
            candidate.description,
            candidate.instructions,
            candidate.enabled,
            candidate.projects,
        ) == original_state and not factory_changed:
            return skill

        # Write the updated content into the current dir first, then rename the
        # whole dir last. A failed _write leaves the old dir intact; the
        # destructive swap only runs once content is safely persisted.
        old_slug = skill.name
        original_skill_file = (self._skill_dir(old_slug) / SKILL_FILE).read_bytes()
        skill.metadata = metadata
        if renaming:
            # Frontmatter and directory identity must change together. Write
            # the new slug into the old directory first, then atomically rename
            # that directory; parsing the result must never return the old id.
            skill.name = new_slug
        self._write(
            skill,
            directory_slug=old_slug,
            reconcile=not renaming,
        )
        if renaming:
            try:
                self._rename_dir(old_slug, new_slug)
            except Exception:
                try:
                    self._restore_skill_file(old_slug, original_skill_file)
                except Exception:
                    logger.exception(
                        "Could not restore %r after its directory rename failed",
                        old_slug,
                    )
                raise
            if self._link_projects:
                remove_skill_links(old_slug)
                reconcile_skill_links(skill)

        return self.get_skill(skill.name)

    def import_skill(
        self,
        data: bytes,
        filename: str | None = None,
        *,
        before_persist: Callable[[str], None] | None = None,
        validate_skill: Callable[[Skill], None] | None = None,
        shared: bool = False,
    ) -> Skill:
        """import_skill_file for a file already held in memory as ``data``."""
        return self.import_skill_file(
            source=io.BytesIO(data),
            filename=filename,
            before_persist=before_persist,
            validate_skill=validate_skill,
            shared=shared,
        )

    def import_skill_file(
        self,
        *,
        source: BinaryIO,
        filename: str | None,
        before_persist: Callable[[str], None] | None = None,
        validate_skill: Callable[[Skill], None] | None = None,
        shared: bool = False,
    ) -> Skill:
        """Import a skill from an uploaded file, shared with everyone,
        read-only, when ``shared`` (as create_skill shares one).

        ``source`` is never read whole into memory. A zip is read in place,
        so ``source`` must be seekable; a text file is read from its current
        position, and only up to one byte past SKILL_MD_MAX_BYTES.

        Supported formats (by extension):
          - ``.md`` / ``.skill``: a text ``SKILL.md``.
          - ``.zip``: the contents of a skill folder, extracted as-is.

        Validation = "does its ``SKILL.md`` parse via skill_format". Raises
        ``SkillTooLargeError`` for a SKILL.md or a zip directory past its
        bound, ``ValueError`` for an unparseable/unsafe file,
        ``FileExistsError`` on slug collision.
        ``validate_skill`` can enforce a caller's edit constraints on the parsed
        skill before any files are persisted; other callers remain lenient.
        """
        if Path(filename or "").suffix.lower() == ".zip":
            return self._import_zip(
                source=source,
                before_persist=before_persist,
                validate_skill=validate_skill,
                shared=shared,
            )
        # One byte past the bound tells an oversized file apart, so a text
        # upload of any size costs at most that much memory here.
        data = source.read(SKILL_MD_MAX_BYTES + 1)
        if len(data) > SKILL_MD_MAX_BYTES:
            raise SkillTooLargeError(SKILL_MD_TOO_LARGE)
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError("File must be UTF-8 encoded text.")
        # parse_skill_dir needs a dir holding a file literally named SKILL.md.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp) / "skill"
            tmp_dir.mkdir(parents=True)
            (tmp_dir / SKILL_FILE).write_bytes(data)
            return self._persist_imported(
                tmp_dir,
                copy_tree=False,
                before_persist=before_persist,
                validate_skill=validate_skill,
                shared=shared,
            )

    def _import_zip(
        self,
        *,
        source: BinaryIO,
        before_persist: Callable[[str], None] | None = None,
        validate_skill: Callable[[Skill], None] | None = None,
        shared: bool = False,
    ) -> Skill:
        with tempfile.TemporaryDirectory() as tmp:
            extract_dir = Path(tmp) / "skill"
            extract_dir.mkdir(parents=True)
            self._safe_extract_zip(source=source, dest=extract_dir)
            return self._persist_imported(
                extract_dir,
                copy_tree=True,
                before_persist=before_persist,
                validate_skill=validate_skill,
                shared=shared,
            )

    def _persist_imported(
        self,
        src_dir: Path,
        *,
        copy_tree: bool,
        before_persist: Callable[[str], None] | None = None,
        validate_skill: Callable[[Skill], None] | None = None,
        shared: bool = False,
    ) -> Skill:
        """Validate a parsed skill folder and persist it into the canon.

        ``copy_tree`` copies the whole ``src_dir`` (zip: keep sibling files);
        otherwise only ``SKILL.md`` is written by ``_write``. ``shared`` runs
        the share checks that need no file before ``before_persist``, so a
        refused share reserves nothing, and shares the skill once written.
        """
        self._normalize_skill_dir(src_dir)
        # Checked here, after the unwrap, rather than on a zip's entry names:
        # the SKILL.md parsed below may come from a wrapping folder, or be a
        # lone .md file under another name that _normalize_skill_dir renamed.
        _refuse_oversized_skill_md(path=src_dir / SKILL_FILE)
        skill = _skill_from_dir(src_dir, canonicalize_name=False)
        if skill is None:
            raise ValueError("Could not find a parseable SKILL.md in the upload.")
        if not skill.name:
            raise ValueError("Skill name is missing or invalid.")
        self._refuse_if_reserved(skill.name, creating=True)
        if not self.allows_skill(skill.name):
            raise ValueError(
                f"Skill name {skill.name!r} is reserved for MindsHub Code."
            )
        if shared:
            self._refuse_unless_shareable_on_create(skill.name)
        if before_persist is not None:
            before_persist(skill.name)
        if self._skill_dir(skill.name).exists():
            raise FileExistsError(f"A skill named '{skill.name}' already exists.")
        if not shared:
            self._clear_leftover_entry(skill.name)

        metadata = dict(skill.metadata)
        metadata.setdefault(META_CREATED_AT, datetime.now(UTC).isoformat())
        metadata.pop(META_PROJECTS, None)
        self._stamp_creator(metadata)
        skill.metadata = metadata
        if not skill.description.strip():
            skill.description = skill.display_name or skill.name
        if validate_skill is not None:
            validate_skill(skill)

        if copy_tree:
            self._ensure_root()
            dest = self._skill_dir(skill.name)
            shutil.copytree(src_dir, dest)
            try:
                # _write (re)writes SKILL.md canonically, stamps updated_at,
                # reconciles links; sibling files are already in place.
                self._write(skill)
            except Exception:
                self._rmtree_direct_child(
                    self.root,
                    dest.name,
                    ignore_errors=True,
                )
                raise
        else:
            self._write(skill, create=True)
        if shared:
            self._share_new_skill(skill.name)
        return self.get_skill(skill.name)

    @staticmethod
    def _normalize_skill_dir(src_dir: Path) -> None:
        """Unwrap a single-element upload so ``SKILL.md`` sits at ``src_dir`` root.

        - A lone wrapping folder (zip packed with its folder) → hoist its
          contents up one level (repeats for nested wrapping).
        - A lone ``*.md`` file → rename it to ``SKILL.md``.
        """

        entries = list(src_dir.iterdir())
        if len(entries) != 1:
            return
        only = entries[0]
        if only.is_dir():
            for item in list(only.iterdir()):
                shutil.move(str(item), str(src_dir / item.name))
            SkillService._rmtree_direct_child(src_dir, only.name)
            return SkillService._normalize_skill_dir(src_dir)
        if only.suffix.lower() == ".md" and only.name != SKILL_FILE:
            only.rename(src_dir / SKILL_FILE)

    # A small archive can expand to many times its size — bound the expansion.
    _ZIP_MAX_UNCOMPRESSED = 200 * 1024 * 1024  # 200 MB
    # The largest central directory an archive may hold, about 40,000 files
    # with ordinary names. It bounds the ZipInfo objects ZipFile builds as it
    # opens the archive, one per entry.
    _ZIP_MAX_DIRECTORY_BYTES = 4 * 1024 * 1024

    @staticmethod
    def _safe_extract_zip(*, source: BinaryIO, dest: Path) -> None:
        """Extract the zip ``source`` into ``dest``, rejecting a central
        directory past its bound, archives that would expand past the size
        bound, symlinks, and escaping paths.

        ``source`` is read in place, never whole into memory, and each entry
        is extracted in chunks up to its declared size.
        """
        dest_resolved = dest.resolve()
        try:
            if _zip_directory_size(source=source) > SkillService._ZIP_MAX_DIRECTORY_BYTES:
                raise SkillTooLargeError(SKILL_ARCHIVE_TOO_MANY_FILES)
            with SkillArchive(source) as zf:
                infos = zf.infolist()
                if sum(i.file_size for i in infos) > SkillService._ZIP_MAX_UNCOMPRESSED:
                    raise ValueError("Archive would expand beyond the allowed size.")
                for info in infos:
                    # Upper 16 bits of external_attr are Unix mode bits (0 on Windows zips).
                    unix_mode = info.external_attr >> 16
                    if unix_mode and stat.S_ISLNK(unix_mode):
                        raise ValueError(
                            f"Archive contains a symlink: {info.filename!r}"
                        )
                    target = (dest / info.filename).resolve()
                    if target != dest_resolved and dest_resolved not in target.parents:
                        raise ValueError(f"Unsafe path in archive: {info.filename!r}")
                zf.extractall(dest)
        except zipfile.BadZipFile:
            raise ValueError("Uploaded file is not a valid zip archive.")

    def delete_skill(self, slug: str) -> bool:
        self._refuse_if_reserved(slug)
        skill_dir = self._skill_dir(slug)
        if not skill_dir.exists():
            return False
        # A same-root alias resolves to another slug's directory, so the
        # reservation is re-checked against the directory actually removed.
        self._refuse_if_reserved(skill_dir.name)
        self._refuse_unless_changeable(_skill_from_dir(skill_dir))
        self._rmtree_direct_child(self.root, skill_dir.name)
        if self._link_projects:
            remove_skill_links(slug)
        if self.sharing_available and shared_skills.shared_skills_file().exists():
            # The folder goes first. An entry left behind shares nothing:
            # readers skip an entry whose skill is gone, and the owner's next
            # create, upload or rename into the name removes it. Cleanup is
            # best-effort and always attempted where sharing is available, so
            # a list the filesystem can't read logs a possible leftover entry.
            try:
                self.stop_sharing(skill_dir.name)
            except Exception:
                logger.warning(
                    "couldn't confirm deleted skill %s is no longer listed as shared in %s",
                    skill_dir.name,
                    shared_skills.shared_skills_file(),
                    exc_info=True,
                )
        return True

    def stage_delete(self, slug: str) -> Path | None:
        """Atomically hide a skill while its deletion audit is committed."""
        self._refuse_if_reserved(slug)
        skill_dir = self._skill_dir(slug)
        if not skill_dir.exists():
            return None
        # A same-root alias resolves to another slug's directory, so the
        # reservation is re-checked against the directory actually staged.
        self._refuse_if_reserved(skill_dir.name)
        self._refuse_unless_changeable(_skill_from_dir(skill_dir))
        trash = self._delete_staging_root()
        trash.mkdir(parents=True, exist_ok=True)
        staged = trash / f"{skill_dir.name}-{uuid4()}"
        self._rename_direct_child(self.root, skill_dir.name, trash, staged.name)
        return staged

    def restore_staged_delete(self, slug: str, staged: Path) -> None:
        self._rename_direct_child(
            self._delete_staging_root(),
            self._staged_delete_name(staged),
            self.root,
            self._skill_entry(slug).name,
        )

    def finalize_staged_delete(self, staged: Path) -> None:
        self._rmtree_direct_child(
            self._delete_staging_root(),
            self._staged_delete_name(staged),
            ignore_errors=True,
        )

    def _delete_staging_root(self) -> Path:
        return Path(os.path.abspath(self.root / ".delete-staging"))

    def _staged_delete_name(self, staged: Path) -> str:
        """The direct-child name of a staged deletion, refusing a foreign path."""
        absolute = Path(os.path.abspath(staged))
        if absolute.parent != self._delete_staging_root():
            raise ValueError("Invalid staged skill deletion path")
        return absolute.name

    def stage_org_access(self, slug: str, rule: SkillAccessRule) -> bool:
        """Stage ``rule`` as who ``slug``, one of the store's own, is shared
        with, in MindsHub mode, in this instance's session; the caller
        commits it. Who may is the caller's to check
        (cowork.services.skill_sharing.SkillViewer). False, staging nothing,
        when the skill already has a row that reads this way."""
        from cowork.services.skill_access import access_row, stage_access

        if not self.org_sharing or self._session is None:
            raise SkillSharingUnavailableError(SKILL_SHARING_UNAVAILABLE)
        self.refuse_unchangeable(slug)
        skill = self.get_seen_skill(slug)
        if is_builtin_skill(skill.name) and not self.has_stored_factory_identity(skill.name):
            raise SkillImmutableError(builtin_skill_refusal(skill.name))
        row = access_row(self._session, skill.name)
        if row is not None and SkillAccessRule.from_row(row) == rule.normalized():
            return False
        stage_access(self._session, skill.name, rule)
        self.forget_access()
        return True

    def project_reference_slugs(self, project_name: str) -> list[str]:
        """Canonical skill identities whose metadata names ``project_name``."""
        return sorted(
            skill.name for skill in self.list_skills() if project_name in skill.projects
        )

    def prepare_project_reference_rewrites(
        self,
        old_name: str,
        new_name: str,
        *,
        slugs: list[str] | None = None,
    ) -> list[ProjectReferenceRewrite]:
        """Build exact-byte rollback records without changing the skill store."""
        candidates = (
            slugs if slugs is not None else self.project_reference_slugs(old_name)
        )
        rewrites: list[ProjectReferenceRewrite] = []
        for slug in sorted(set(candidates)):
            skill = self.get_skill(slug)
            if old_name not in skill.projects:
                continue
            metadata = dict(skill.metadata)
            self._apply_metadata_flags(
                metadata,
                enabled=None,
                projects=[
                    new_name if project == old_name else project
                    for project in skill.projects
                ],
            )
            updated_skill = skill.model_copy(deep=True)
            updated_skill.metadata = metadata
            rewrites.append(
                ProjectReferenceRewrite(
                    slug=slug,
                    previous_content=(self._skill_dir(slug) / SKILL_FILE).read_bytes(),
                    updated_skill=updated_skill,
                )
            )
        return rewrites

    def apply_project_reference_rewrites(
        self,
        rewrites: list[ProjectReferenceRewrite],
    ) -> None:
        """Apply a prepared set, restoring every attempted file on failure."""
        attempted: list[ProjectReferenceRewrite] = []
        try:
            for rewrite in rewrites:
                attempted.append(rewrite)
                # Project links are derived desktop state. Reconcile them only
                # after every canonical skill file and the project row commit.
                self._write(rewrite.updated_skill, reconcile=False)
        except Exception:
            self.restore_project_reference_rewrites(attempted)
            raise

    def restore_project_reference_rewrites(
        self,
        rewrites: list[ProjectReferenceRewrite],
    ) -> None:
        """Restore prepared skill files byte-for-byte in reverse write order."""
        for rewrite in reversed(rewrites):
            self._restore_skill_file(rewrite.slug, rewrite.previous_content)

    def finalize_project_reference_rewrites(
        self,
        rewrites: list[ProjectReferenceRewrite],
    ) -> None:
        """Refresh desktop-only derived links after the canonical commit."""
        if not self._link_projects:
            return
        for rewrite in rewrites:
            reconcile_skill_links(self.get_skill(rewrite.slug))

    def replace_project_reference(self, old_name: str, new_name: str) -> int:
        """Repair project-name links after an authorized project rename.

        This is a consistency cascade, not a user-facing skill edit: it must
        update skills regardless of their creator and may repair an immutable
        packaged copy.  Shared-resource ownership/audit therefore stays on the
        project rename that caused it.
        """
        rewrites = self.prepare_project_reference_rewrites(old_name, new_name)
        self.apply_project_reference_rewrites(rewrites)
        self.finalize_project_reference_rewrites(rewrites)
        return len(rewrites)

    # ── low-level fs ─────────────────────────────────────────────────────────
    def _write(
        self,
        skill: Skill,
        *,
        create: bool = False,
        directory_slug: str | None = None,
        reconcile: bool = True,
    ) -> None:
        self._ensure_root()
        skill.metadata[META_UPDATED_AT] = datetime.now(UTC).isoformat()
        document = dump_skill(skill)
        if parse_skill_text(document, skill.name) is None:
            raise SkillDocumentInvalid("Skill frontmatter is invalid or too long. Shorten the description or metadata.")
        skill_dir = self._skill_dir(directory_slug or skill.name)
        skill_dir.mkdir(parents=True, exist_ok=not create)
        target = skill_dir / SKILL_FILE
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{SKILL_FILE}.",
            suffix=".tmp",
            dir=skill_dir,
            text=True,
        )
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(document)
            self._replace_direct_child(skill_dir, tmp.name, target.name)
        except Exception:
            self._unlink_direct_child(skill_dir, tmp.name, ignore_errors=True)
            if create:
                self._rmtree_direct_child(
                    self.root,
                    skill_dir.name,
                    ignore_errors=True,
                )
            raise
        # Project per-project links to match the skill's metadata (desktop only).
        if self._link_projects and reconcile:
            reconcile_skill_links(skill)

    def _rename_dir(self, old_slug: str, new_slug: str) -> None:
        self._ensure_root()
        self._rename_direct_child(
            self.root,
            self._skill_entry(old_slug).name,
            self.root,
            self._skill_entry(new_slug).name,
        )

    def _restore_skill_file(self, slug: str, content: bytes) -> None:
        """Atomically restore the exact canonical bytes after a failed rename."""
        skill_dir = self._skill_dir(slug)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{SKILL_FILE}.",
            suffix=".restore",
            dir=skill_dir,
        )
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(content)
            self._replace_direct_child(skill_dir, tmp.name, SKILL_FILE)
        except Exception:
            self._unlink_direct_child(skill_dir, tmp.name, ignore_errors=True)
            raise

    # ── builtin seeding ──────────────────────────────────────────────────────
    def _refresh_builtin_skill(self, *, src: Path) -> bool:
        """Replace a store's copy of a packaged builtin with the packaged one,
        only when that copy is exactly a version we shipped.

        Every builtin is one SKILL.md, so the update is one atomic file
        replace: the new text is written to a temp file beside SKILL.md and
        renamed over it, and the skill is never missing or half written. The
        folder is opened without following links and the rename replaces the
        name itself, so a link anywhere in the copy is never written through.
        The copy's folder follows the rule ``is_shipped_copy`` reads, so a
        ``.DS_Store`` or a write temp beside SKILL.md stays and the update
        still lands. A copy of a Factory built-in that the store rewrote with
        its own bookkeeping, as a switch or a Projects pick does, is updated
        too when it is otherwise a shipped version, and the update keeps that
        bookkeeping (``_with_copy_bookkeeping``). A copy someone edited, one
        holding anything else, and one holding a link are all left alone.
        """
        slug = src.name
        shipped = shipped_builtin_fingerprints(slug)
        packaged = [p for p in src.rglob("*") if not p.is_dir()]
        if not shipped or [p.name for p in packaged] != [SKILL_FILE] or packaged[0].is_symlink():
            return False
        entry = self._skill_entry(slug)
        if entry.is_symlink() or not entry.is_dir():
            return False
        new_body = packaged[0].read_bytes()
        with opened_subdir_nofollow(self.root, entry.name) as skill_dir:
            current = _seeded_copy_document(folder=skill_dir)
            if current is None:
                return False
            if fingerprint_skill_files({SKILL_FILE: current}) in shipped:
                updated = new_body
            else:
                updated = _with_copy_bookkeeping(slug=slug, current=current, packaged=new_body)
            if updated is None or current == updated:
                return False
            dir_atomic_write(
                skill_dir, SKILL_FILE, content=updated,
                mode=stat.S_IMODE(packaged[0].stat().st_mode),
            )
        return True

    def _copy_builtin_skill(self, src: Path) -> bool:
        """Copy one packaged builtin without replacing an existing skill."""
        dest = self._skill_dir(src.name)
        if dest.exists():
            return False
        # Copied file by file, each destination re-checked for containment
        # with safe_join. copy2, not copyfile: a packaged executable helper
        # must keep its +x bit.
        for child in sorted(p for p in src.rglob("*") if p.is_file()):
            target = safe_join(dest, *child.relative_to(src).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(child, target)
        return True

    def _copy_builtin_skills(self, seeded_version: int = 0, *, seeded: SeededBuiltins | None = None) -> int:
        """Bring this store's packaged builtins up to the packaged versions.

        ``seeded_version`` is the version this store was last seeded at (0 for
        never), and ``seeded`` the store's record of that seeding, if any. A
        builtin the store lacks is copied only if it is new since then, so a
        builtin someone deleted stays deleted: with a record of
        ``seeded_version``, new means its slug is not in the record; without
        one, it means the builtin was introduced after ``seeded_version``. A
        builtin the store has is replaced only when it is exactly a version we
        shipped, so a skill someone edited stays as they left it.

        Returns how many were copied or updated.
        """
        builtin_dir = self.builtin_skills_dir
        if not builtin_dir.exists():
            return 0
        recorded = seeded.builtins if seeded is not None and seeded.version == seeded_version else None
        self._ensure_root()
        copied = 0
        for src in sorted(builtin_dir.iterdir()):
            if not src.is_dir() or not (src / SKILL_FILE).exists():
                continue
            if not self.includes_packaged_builtin(src.name):
                continue
            slug = src.name
            try:
                if os.path.lexists(self._skill_entry(slug)):
                    if not self._refresh_builtin_skill(src=src):
                        continue  # current already, or edited: leave it
                elif _seeded_before(slug, seeded_version=seeded_version, recorded=recorded):
                    continue  # it was seeded before and has been deleted since
                elif not self._copy_builtin_skill(src):
                    continue
            except ValueError:
                # The slug resolves outside the store, or safe_join rejected a
                # destination. Turn pods don't mount the skill store, so only
                # this server writes here; the checks stay so a planted link is
                # refused rather than followed. Skip this builtin: propagating
                # would fail every skills read and every turn for the org.
                logger.warning(
                    "Skipping builtin %r: it does not resolve inside %s",
                    src.name,
                    self.root,
                    exc_info=True,
                )
                continue
            except OSError as exc:
                # A locked or unreadable file (Windows antivirus, say) costs
                # this one builtin, never the boot or the request. Its old copy
                # is still a shipped version, so the next change retries.
                logger.warning("Could not update builtin %r: %s", slug, type(exc).__name__)
                continue
            copied += 1
        return copied

    def ensure_builtin_skills(self) -> bool:
        """Seed this product-specific skill store with its packaged builtins.

        Cowork seeds lazily wherever the store is partitioned (org mode, and a
        personal scope that keeps skills per person); desktop Cowork, and a
        shared store, still seed once at boot via
        ``migrations.seed_builtin_skills``. Code uses a separate store and
        seeds lazily in both local and org mode so its engineering catalogue never
        depends on, or leaks into, the general Cowork catalogue.

        The version marker is a FILE in the org's store rather than a Setting row,
        so marker and skills share fate:
        - a DB row would outlive a lost volume and leave the org permanently empty,
          because seeding would believe it had already run
        - a deliberate deletion of every skill is still respected, since the marker
          survives it and blocks a re-seed

        The record of the last seeding (``SeededBuiltins``) is a second file
        beside the marker. Seeding runs when ``builtin_seeding_due`` says so.

        Returns True if seeding ran. Fail-soft: a filesystem problem leaves the org
        unseeded and retries on the next read rather than failing the request.
        """
        if (
            not self.seed_builtins_in_local_mode
            and (
                self._scope is None
                or not self._scope.partitioned_for(PersonalResource.SKILLS)
            )
        ):
            return False
        try:
            marker = self.root / self.builtin_skills_marker
            record = self.root / self.builtin_skills_record
            current = 0
            if marker.is_file():
                raw = marker.read_text(encoding="utf-8").strip()
                current = int(raw) if raw.isdigit() else 0
            seeded = SeededBuiltins.parse(record.read_text(encoding="utf-8") if record.is_file() else None)
            packaged = self.packaged_builtins_record()
            if not builtin_seeding_due(stored=current, seeded=seeded, packaged=packaged):
                return False
            if not self.builtin_skills_dir.exists():
                # Nothing to seed from — a packaging fault, not a seeded org. Writing
                # the marker here would record "done" against an empty store, and the
                # org would stay empty forever once the image is fixed.
                logger.warning(
                    "Builtin skills are missing from this build (%s); not marking %s seeded",
                    self.builtin_skills_dir,
                    self.root,
                )
                return False
            copied = self._copy_builtin_skills(current, seeded=seeded)
            # New files renamed over the names, so a link there is never
            # written through, with the mode a plain write gave them off the
            # desktop (new_file_mode).
            atomic_write_file(marker, content=f"{packaged.version}\n".encode("utf-8"), create_mode=new_file_mode())
            atomic_write_file(record, content=packaged.model_dump_json().encode("utf-8"), create_mode=new_file_mode())
        except OSError:
            logger.warning(
                "Could not seed builtin skills for org %s",
                getattr(self._scope, "org_id", None),
                exc_info=True,
            )
            return False
        logger.info("Seeded %d builtin skill(s) into %s", copied, self.root)
        return True


class CodeSkillService(SkillService):
    """Code-only skill store, isolated from the general Cowork catalogue."""

    store_name = "code-skills"
    seed_builtins_in_local_mode = True
    immutable_builtins_in_local_mode = True

    @property
    def builtin_skills_version(self) -> int:
        return CODE_BUILTIN_SKILLS_VERSION

    @property
    def builtin_skills_marker(self) -> str:
        return CODE_BUILTIN_SKILLS_MARKER

    @property
    def builtin_skills_record(self) -> str:
        return CODE_BUILTIN_SKILLS_RECORD

    def allows_skill(self, slug: str) -> bool:
        return True

    def includes_packaged_builtin(self, slug: str) -> bool:
        return slug in CODE_ONLY_BUILTIN_SKILL_NAMES

    @property
    def packaged_builtin_slugs(self) -> frozenset[str]:
        return CODE_ONLY_BUILTIN_SKILL_NAMES

    def ensure_builtin_skills(self) -> bool:
        """Seed Code builtins and repair directories left empty by an interrupted copy.

        A current marker still represents a deliberate deletion when the whole
        skill directory is absent. Only an existing, empty directory is known to
        be an incomplete install, so repairing it does not resurrect deleted or
        user-edited skills.
        """
        repaired = 0
        try:
            for slug in sorted(CODE_ONLY_BUILTIN_SKILL_NAMES):
                src = self.builtin_skills_dir / slug
                dest = self._skill_dir(slug)
                if (
                    src.is_dir()
                    and (src / SKILL_FILE).is_file()
                    and dest.is_dir()
                    and not dest.is_symlink()
                    and next(dest.iterdir(), None) is None
                ):
                    dest.rmdir()
                    repaired += int(self._copy_builtin_skill(src))
        except (OSError, ValueError):
            logger.warning("Could not repair incomplete Code builtin skills in %s",
                           self.root, exc_info=True)
        return super().ensure_builtin_skills() or repaired > 0
