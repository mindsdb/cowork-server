"""The person's own version of a Factory built-in skill, under the built-in's name.

Adapt writes the store's folder for a Factory name with the package's
frontmatter and the person's body, in one of two forms (AdaptedForm), and
records in the skill's flat metadata which shipped text it started from
(ADAPTED_FROM, ``built-in@<fingerprint>`` of the packaged folder) and its form
(ADAPTED_FORM). A body-only adaptation keeps the package's metadata, except that a
thin version leaves the stage steps out and inherits them (_adapted_metadata). Each
Factory declaration can be edited independently. adaptation_of compares that record with the package
shipped now, skill by skill, so a release that changes one built-in flags only
the versions made from it.

The shipped text an adapted skill started from (its starting text) is kept
beside the skills store, one folder per name holding one file named by
fingerprint, never inside the skill's folder, where a file would change the
skill's fingerprint and travel with it. The update view diffs it against the
package shipped now. Adapt and Keep mine write the new starting text before
the skill and drop the older ones only after the skill is written, so a failed
write leaves the update view the text it had.

Reset puts the packaged folder back exactly, so SkillService.is_packaged_skill
holds again, and then drops the starting text.

A team's skill from a Git skill source in Code's Skills Library adapts the same
way (adapt_team_skill), from the text agents run: the source's clone at the
revision Apply recorded, read through SkillLibraryService.document. The copy
keeps the team SKILL.md's frontmatter, less the stage steps in a thin version, and
records ``team:<source id>@<revision>`` as ADAPTED_FROM. A full copy also takes
every other file of the skill folder that the Factory bundle's own copy takes, binary ones and the executable bit
included, under a skill's limits (_team_files). Each refusal of a team skill's
copy names its code (AdaptRefusal), which the routes answer in
ERROR_CODE_HEADER. The thin form is only for a team skill that claims a Factory name, since only
Factory's bundle puts the team's SKILL.md beside the winner as
``replaced/team.md``. A full copy reads "Update available" once the source's
applied revision moves past the recorded one, and Keep mine and the update view
read the team's skill at the revision applied now. A Code task loads the copy in
place of the team skill it adapted, and Code mode's Skills Library lists it in
the team skill's place, both through adapted_team_copy.
"""

from __future__ import annotations

import contextlib
import difflib
import errno
import hashlib
import os
import re
import stat
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, NamedTuple

from anton.core.tools.skill_format import SKILL_FILE, parse_skill_text, validate_name

from cowork.coding.guidance_items import discover_guidance_items
from cowork.coding.skill_layers import (
    ADAPTED_FORM,
    ADAPTED_FROM,
    CASCADED_KEYS,
    REPLACED_TEAM,
    SOURCE_PREFIX,
    FolderFile,
    SkillFolderTooLarge,
    _clone_head,
    changes_settings_only,
    skill_folder_files,
)
from cowork.coding.workspace import WorkspaceError
from cowork.common.paths import (
    O_NOFOLLOW,
    O_NONBLOCK,
    PinnedDir,
    dir_atomic_write,
    dir_exists,
    dir_open,
    dir_rmtree,
    dir_scandir,
    dir_unlink,
    is_child_name,
    opened_subdir_nofollow,
    pinned_dir,
)
from cowork.db.scoped import LOCAL_SCOPE, tenant_scope_required
from cowork.factory.contract import PLUGIN_SKILL_FILES_MAX
from cowork.factory.lineage import CheckoutUnreadable
from cowork.factory.stage_steps import KIND_STEP_KEYS, STEPS_KEY
from cowork.factory.starter_skills import FACTORY_BUILTIN_ORIGIN, FACTORY_SKILL_SLUGS
from cowork.factory.watched_files import named_folder, valid_parts
from cowork.models.skill import (
    META_CREATED_AT,
    META_CREATED_BY,
    META_ENABLED,
    META_PROJECTS,
    META_UPDATED_AT,
    Skill,
)
# The two closed sets live beside the response that names them.
from cowork.schemas.skills import (
    FACTORY_METADATA_FIELDS, AdaptationState, AdaptedForm, BuiltinUpdate, FactorySkillFields, SkillAdaptationView,
)
from cowork.services.skill_links import reconcile_skill_links
from cowork.services.skills import (
    BUILTIN_RUNTIME_SIDECAR,
    CodeSkillService,
    FactorySkillUnavailable,
    SkillNotFoundError,
    SkillService,
    SkillStoreFolders,
    _is_skill_write_temp,
    _packaged_factory_skill,
    builtin_fingerprint,
    fingerprint_skill_files,
    reaches_project,
    shipped_builtin_fingerprints,
)

if TYPE_CHECKING:
    from cowork.coding.skill_library import SkillLibraryService

#: ``ADAPTED_FROM`` names a team's skill as this prefix, its Git skill source's id, ``@`` and the revision the source
#: had applied when the person adapted it or last kept theirs: ``team:<source id>@<revision>``.
TEAM_SOURCE_PREFIX = "team:"
_FINGERPRINT = re.compile(r"[0-9a-f]{64}")

#: Metadata a person's own settings and the store's writes put into any skill's
#: SKILL.md: on or off, the projects it's linked into, and the write stamps. A
#: built-in that differs from the package only in these is still the built-in.
_SETTINGS_KEYS = frozenset({META_ENABLED, META_PROJECTS, META_UPDATED_AT, META_CREATED_AT, META_CREATED_BY})

#: The first line of a thin version's body. It names the shipped text as
#: ``replaced/built-in.md``, which Factory's skill-layer loader is to put beside
#: the person's version when it loads that version in place of the built-in.
#: The loader is a separate change that is not in this code, so nothing here
#: loads the person's version. mindsdb/cowork mirrors the line as
#: ADAPT_THIN_HEADER in src/renderer/cowork/lib/skillAdaptContract.ts, and its
#: test src/shared/factory-contract.test.ts checks that the two match.
THIN_HEADER = "Follow `replaced/built-in.md`, with these changes:"
#: The first line of a thin version of a team's skill. It names the team's SKILL.md as ``replaced/team.md``
#: (skill_layers.REPLACED_TEAM), which Factory's bundle puts beside the person's version when that version wins over
#: the team's skill in a Project that switches the team's skill on (SkillRuntimeResolver._bundle_winner).
TEAM_THIN_HEADER = f"Follow `{REPLACED_TEAM}`, with these changes:"

ADAPT_UNAVAILABLE = "Adapting a built-in skill isn't available here."
NOT_ADAPTED = "This skill doesn't replace a built-in."
THIN_HEADER_MISSING = f"A version that gets the built-in's updates starts with the line: {THIN_HEADER}"
THIN_CHANGES_MISSING = "A version that gets the built-in's updates lists at least one change under its first line."
TEAM_THIN_HEADER_MISSING = f"A version that gets the team's updates starts with the line: {TEAM_THIN_HEADER}"
TEAM_THIN_CHANGES_MISSING = "A version that gets the team's updates lists at least one change under its first line."


class AdaptRefusal(StrEnum):
    """Why the adapt routes refused a change to a person's copy of a team's skill: the code each answer carries in
    ERROR_CODE_HEADER, so the desktop says it in the person's language. Mirrored in cowork's
    src/renderer/cowork/lib/skillAdaptContract.ts."""

    #: A thin version of a team's skill that doesn't claim a Factory skill's name (422). The answer's detail is the
    #: code too.
    FORM_UNAVAILABLE = "adapt_form_unavailable"
    #: The team library item's skill has another name than the one the request adapts it under (422).
    TEAM_SKILL_MISMATCH = "team_skill_mismatch"
    #: The team's skill has a name no skill in Skills may take, such as one with ``_`` or capitals (422).
    TEAM_NAME_UNUSABLE = "team_name_unusable"
    #: No team skill in the Skills Library has that item id, or the source no longer holds the skill (404 on Adapt,
    #: 409 on Keep mine and the update view of a copy whose team skill went).
    TEAM_SKILL_NOT_FOUND = "team_skill_not_found"
    #: The team's skill can't be read as agents run it: its source's clone is gone (409), or the clone is changing
    #: under an Apply, or the catalog or the skill can't be read (503).
    TEAM_SKILL_UNAVAILABLE = "team_skill_unavailable"
    #: The team's SKILL.md isn't text Cowork can read, or has no frontmatter (422).
    TEAM_SKILL_INVALID = "team_skill_invalid"
    #: The team's skill folder is past the 8 MB limit per skill or the file cap a full copy takes (422).
    TEAM_SKILL_TOO_LARGE = "team_skill_too_large"
    #: Skills already holds a skill under the name: the person's own, or one someone shares with them (409).
    SKILL_NAME_TAKEN = "skill_name_taken"


#: The refusal of a thin version of a team's skill that doesn't claim a Factory skill's name: the routes answer it
#: as a 422 with this code as the detail and in ERROR_CODE_HEADER.
ADAPT_FORM_UNAVAILABLE = AdaptRefusal.FORM_UNAVAILABLE
TEAM_SKILL_NOT_FOUND = "That team skill isn't in the Skills Library."
TEAM_SOURCE_MOVING = "The team's skill source is changing. Try again in a moment."
TEAM_SOURCES_UNREADABLE = "The team's skill sources can't be read."
TEAM_SKILL_UNREADABLE = "Cowork couldn't read the team's skill from its source's copy. Try again in a moment."
TEAM_SKILL_TOO_LARGE = (
    "The team's skill is too large to copy: a skill holds at most 8 MB, and a full copy takes at most "
    f"{PLUGIN_SKILL_FILES_MAX} files beside its SKILL.md."
)


def already_replaces(slug: str) -> str:
    return f"Your {slug} already replaces the built-in. Reset it to adapt it again."


def already_named(slug: str) -> str:
    return f"A skill named '{slug}' already exists. Rename or delete it to adapt the team's."


def team_name_mismatch(*, slug: str, name: str) -> str:
    return f"That team skill is named '{name}', not '{slug}'."


def team_name_unusable(name: str) -> str:
    return (
        f"A skill in Skills can't be named '{name}': a name holds lowercase letters, digits and single hyphens. "
        "Rename the team's skill to adapt it."
    )


def team_file_unusable(path: str) -> str:
    return (
        f"The team's skill holds the file '{path}', whose name Cowork can't copy. Rename the file in the team's "
        "source to copy the skill."
    )


def team_skill_gone(slug: str) -> str:
    return f"The team's skill source no longer holds '{slug}'."


def builtin_edit_refusal(slug: str) -> str:
    """The PUT route's refusal of a change to the Factory built-in ``slug`` as shipped."""
    return f"'{slug}' is a Factory built-in skill. Adapt it in Skills, or save yours under another name."


class AdaptationRead(NamedTuple):
    """One read of a store skill against the package shipped now (read_adaptation):
    whether it is the built-in as shipped (is_builtin_as_shipped), and its adaptation,
    None for a skill that isn't one."""

    as_shipped: bool
    adaptation: SkillAdaptationView | None


class AdaptationConflict(Exception):
    """A change the skill's current state refuses, with the reason the person can act on, and for a copy of a team's
    skill the code its answer carries."""

    def __init__(self, message: str, *, code: AdaptRefusal | None = None) -> None:
        super().__init__(message)
        self.code = code


class ThinHeaderMissing(Exception):
    """A thin version's body that thin_body_refusal refuses, with its reason: no
    THIN_HEADER first line, or no change under it."""


class AdaptFormUnavailable(Exception):
    """A thin version asked of a team's skill that doesn't claim a Factory skill's name (ADAPT_FORM_UNAVAILABLE)."""


class TeamSkillMismatch(Exception):
    """A team library item whose skill name isn't the name the request adapts it under
    (AdaptRefusal.TEAM_SKILL_MISMATCH), or is a name no skill in the store may take, by anton's ``validate_name``
    (AdaptRefusal.TEAM_NAME_UNUSABLE)."""

    def __init__(self, message: str, *, code: AdaptRefusal) -> None:
        super().__init__(message)
        self.code = code


class TeamSkillNotFound(SkillNotFoundError):
    """No team skill in the Skills Library has the item id a request names (AdaptRefusal.TEAM_SKILL_NOT_FOUND)."""


class TeamSkillInvalid(ValueError):
    """The team's SKILL.md isn't text Cowork can read, or has no frontmatter, or a full copy meets a file in the
    team's folder whose name the store's no-follow write refuses (AdaptRefusal.TEAM_SKILL_INVALID)."""


class TeamSkillTooLarge(ValueError):
    """The team's skill folder is past a limit a full copy keeps (AdaptRefusal.TEAM_SKILL_TOO_LARGE)."""


class TeamSkillUnavailable(OSError):
    """A team's skill can't be read as agents run it now: the source catalog can't be read, the source's clone
    isn't at the revision Apply recorded, as during an Apply, or a read of the skill's folder failed. A later try can
    succeed (AdaptRefusal.TEAM_SKILL_UNAVAILABLE)."""


class _Package(NamedTuple):
    """The text an adapted skill starts from: a Factory built-in as shipped, or a team's skill at its source's
    applied revision. Its SKILL.md bytes, parsed skill and ADAPTED_FROM source."""

    content: bytes
    skill: Skill
    source: str


class _TeamSkill(NamedTuple):
    """A team's skill read from its source's clone at the applied revision (_read_team_skill)."""

    package: _Package
    #: Every other file of the skill folder a full copy takes (skill_layers.skill_folder_files), read only for one.
    files: list[FolderFile]


#: The prefix of the item id Code mode gives a person's copy of a team's skill, in a task's skills
#: (SkillRuntimeResolver.resolve) and in its Skills Library (SkillLibraryService.catalog and document), since the
#: copy lives in Cowork's Skills, not in Code's own store that ``personal:`` names.
ADAPTED_TEAM_ITEM_PREFIX = "adapted:"


class AdaptedTeamCopy(NamedTuple):
    """The person's copy of a team's skill that a Code task loads in the team skill's place (adapted_team_copy)."""

    skill: Skill
    folder: Path

    @property
    def item_id(self) -> str:
        return f"{ADAPTED_TEAM_ITEM_PREFIX}{self.skill.name}"


class _Entry(NamedTuple):
    """One entry of an opened folder, by name, with whether it is a directory (links not followed)."""

    name: str
    is_dir: bool


class _KeptText(NamedTuple):
    """A starting text _keep_starting_text wrote: its file name, and whether that write created it."""

    name: str
    created: bool


def _require_factory_name(slug: str) -> None:
    if slug not in FACTORY_SKILL_SLUGS:
        raise SkillNotFoundError(f"{slug!r} isn't a Factory built-in skill.")


def _folder_name(slug: str) -> str:
    """``slug`` as one folder name, the way every path here joins it. A skill's slug never
    holds a separator, so ``basename`` leaves a real one as it is, and a name it would
    change names no skill here."""
    name = os.path.basename(slug)
    if name != slug or name in {"", ".", ".."}:
        raise SkillNotFoundError(f"{slug!r} isn't a skill name.")
    return name


def _package(*, folders: SkillStoreFolders, slug: str) -> _Package:
    """The packaged folder for ``slug``, read through the package reader the store's own
    checks use. Raises FactorySkillUnavailable when it can't be read."""
    folder = folders.packaged / _folder_name(slug)
    content, skill = _packaged_factory_skill(folder)
    fingerprint = builtin_fingerprint(folder)
    if fingerprint is None:
        raise FactorySkillUnavailable(slug)
    return _Package(content=content, skill=skill, source=SOURCE_PREFIX + fingerprint)


def _without_settings(skill: Skill) -> Skill:
    copy = skill.model_copy(deep=True)
    copy.metadata = {key: value for key, value in skill.metadata.items() if key not in _SETTINGS_KEYS}
    return copy


def _extra_entries(folder: PinnedDir) -> list[_Entry]:
    """Each entry of an opened skill folder other than a regular SKILL.md and anton's usage
    sidecar."""
    with dir_scandir(folder) as entries:
        return [
            _Entry(name=entry.name, is_dir=entry.is_dir(follow_symlinks=False))
            for entry in entries
            if not (entry.name in (SKILL_FILE, BUILTIN_RUNTIME_SIDECAR) and entry.is_file(follow_symlinks=False))
        ]


def _remove_entries(folder: PinnedDir, entries: list[_Entry]) -> None:
    for entry in entries:
        if entry.is_dir:
            dir_rmtree(folder, entry.name)
        else:
            dir_unlink(folder, entry.name)


def _stored_skill_file(folders: SkillStoreFolders, slug: str) -> bytes | None:
    """The store's SKILL.md bytes for ``slug`` when its folder holds nothing but a regular
    SKILL.md and anton's usage sidecar, as the packaged folder does, else None. Opened
    without following links, as SkillService._matches_factory_files opens it: a link and a
    missing folder or file read as None, and any other read error raises."""
    try:
        with opened_subdir_nofollow(folders.root, _folder_name(slug)) as folder:
            if _extra_entries(folder):
                return None
            fd = dir_open(folder, SKILL_FILE, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
            with os.fdopen(fd, "rb") as document:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    return None
                return document.read()
    except (FileNotFoundError, NotADirectoryError):
        return None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            return None
        raise


def is_builtin_as_shipped(service: SkillService, skill: Skill, *, folders: SkillStoreFolders) -> bool:
    """Whether the store's ``skill`` is the Factory built-in as shipped, apart from the
    person's own settings (_SETTINGS_KEYS): the packaged copy itself; that copy turned off
    or linked into projects, which rewrites its SKILL.md but changes none of its text; or a
    SKILL.md that is byte for byte a version an earlier release shipped
    (shipped_builtin_fingerprints), as a seeding refresh that failed leaves it
    (SkillService._refresh_builtin_skill). A read error of the package or the store raises
    FactorySkillUnavailable, never a guess."""
    if skill.name not in FACTORY_SKILL_SLUGS:
        return False
    try:
        if service.is_packaged_skill(skill, strict=True):
            return True
        stored = _stored_skill_file(folders, skill.name)
    except FactorySkillUnavailable:
        raise
    except OSError as exc:
        raise FactorySkillUnavailable(skill.name) from exc
    if stored is None:
        return False
    if fingerprint_skill_files({SKILL_FILE: stored}) in shipped_builtin_fingerprints(skill.name):
        return True
    _, shipped = _packaged_factory_skill(folders.packaged / _folder_name(skill.name))
    return _without_settings(skill) == _without_settings(shipped)


def is_team_adaptation(metadata: Mapping[str, str]) -> bool:
    """Whether a skill's metadata records a team's skill as the text it started from."""
    return str(metadata.get(ADAPTED_FROM) or "").startswith(TEAM_SOURCE_PREFIX)


def _team_source_id(adapted_from: str) -> str:
    return adapted_from.removeprefix(TEAM_SOURCE_PREFIX).partition("@")[0]


def _library(library: SkillLibraryService | None) -> SkillLibraryService:
    """``library``, or Code's Skills Library in the desktop Code store, which holds the team's Git skill sources
    (launches.desktop_skill_library). Built only when a team copy needs it, since building it makes the store's
    folders."""
    if library is not None:
        return library
    # Imported here: the launch module pulls in Factory's whole launch path.
    from cowork.factory.launches import desktop_skill_library

    return desktop_skill_library()


def _team_adaptation(skill: Skill, *, library: SkillLibraryService | None) -> SkillAdaptationView:
    """A team copy's adaptation: its recorded ``team:`` source against the one its source has applied now. A source
    gone from the Skills Library has no newer revision to take, so the copy reads as up to date. A catalog that
    can't be read raises TeamSkillUnavailable."""
    adapted_from = str(skill.metadata[ADAPTED_FROM])
    recorded_form = skill.metadata.get(ADAPTED_FORM)
    form = AdaptedForm(recorded_form) if recorded_form in tuple(AdaptedForm) else AdaptedForm.COPY
    try:
        source = _library(library).store.get(_team_source_id(adapted_from))
    except KeyError:
        current = adapted_from
    except (OSError, ValueError) as exc:
        raise TeamSkillUnavailable(TEAM_SOURCES_UNREADABLE) from exc
    else:
        current = f"{TEAM_SOURCE_PREFIX}{source.id}@{source.applied_revision}"
    if adapted_from == current:
        state = AdaptationState.UP_TO_DATE
    elif form == AdaptedForm.THIN:
        state = AdaptationState.SOURCE_CHANGED
    else:
        state = AdaptationState.UPDATE_AVAILABLE
    return SkillAdaptationView(form=form, adapted_from=adapted_from, current=current, state=state)


def read_adaptation(
    service: SkillService, skill: Skill, *, folders: SkillStoreFolders, library: SkillLibraryService | None = None,
) -> AdaptationRead:
    """``skill`` against the package shipped now, in one read: is_builtin_as_shipped once,
    and the package's fingerprint at most once. A copy of a team's skill reads against
    its source's applied revision instead (_team_adaptation), through ``library``.

    The adaptation is None for any skill that isn't one: a name outside the Factory set, a
    skill that doesn't carry its own name as ``cowork.builtin``, and the built-in as
    shipped. A copy with no form, an unknown form or no ``adapted_from`` was edited before
    Adapt existed: it reads as a copy whose built-in may have changed since. A read error of
    the package or the store raises, so a caller never takes "couldn't read" for "not
    adapted"."""
    if is_team_adaptation(skill.metadata):
        return AdaptationRead(as_shipped=False, adaptation=_team_adaptation(skill, library=library))
    if is_builtin_as_shipped(service, skill, folders=folders):
        return AdaptationRead(as_shipped=True, adaptation=None)
    if skill.name not in FACTORY_SKILL_SLUGS or skill.metadata.get(FACTORY_BUILTIN_ORIGIN) != skill.name:
        return AdaptationRead(as_shipped=False, adaptation=None)
    current = _package(folders=folders, slug=skill.name).source
    adapted_from = skill.metadata.get(ADAPTED_FROM)
    form = skill.metadata.get(ADAPTED_FORM)
    if not adapted_from or form not in tuple(AdaptedForm):
        adaptation = SkillAdaptationView(
            form=AdaptedForm.COPY, adapted_from=None, current=current, state=AdaptationState.UPDATE_AVAILABLE,
        )
        return AdaptationRead(as_shipped=False, adaptation=adaptation)
    if adapted_from == current:
        state = AdaptationState.UP_TO_DATE
    elif form == AdaptedForm.THIN:
        state = AdaptationState.SOURCE_CHANGED
    else:
        state = AdaptationState.UPDATE_AVAILABLE
    adaptation = SkillAdaptationView(form=AdaptedForm(form), adapted_from=adapted_from, current=current, state=state)
    return AdaptationRead(as_shipped=False, adaptation=adaptation)


def adaptation_of(
    service: SkillService, skill: Skill, *, folders: SkillStoreFolders, library: SkillLibraryService | None = None,
) -> SkillAdaptationView | None:
    """``skill``'s adaptation, or None for any skill that isn't one (read_adaptation)."""
    return read_adaptation(service, skill, folders=folders, library=library).adaptation


def _adapted(
    *, service: SkillService, folders: SkillStoreFolders, slug: str, library: SkillLibraryService | None = None,
) -> tuple[Skill, SkillAdaptationView]:
    """The store's skill under ``slug`` and its adaptation; AdaptationConflict when it isn't
    one, a folder that is another name's through a link included. A name outside the Factory
    set that holds no team copy answers SkillNotFoundError, as before team copies existed."""
    try:
        skill = service.get_skill(slug)
    except SkillNotFoundError as exc:
        _require_factory_name(slug)
        raise AdaptationConflict(NOT_ADAPTED) from exc
    adaptation = None if skill.name != slug else adaptation_of(service, skill, folders=folders, library=library)
    if adaptation is None:
        _require_factory_name(slug)
        raise AdaptationConflict(NOT_ADAPTED)
    return skill, adaptation


def thin_body_refusal(body: str, *, team: bool = False, changes_keys: bool = False) -> str | None:
    """Why a thin version's ``body`` is refused, or None when it is fine. Its first line,
    after a byte order mark and leading whitespace, must be THIN_HEADER, or TEAM_THIN_HEADER
    for a version of a team's skill (``team``), trailing whitespace and a carriage return
    aside (THIN_HEADER_MISSING), and a line that isn't blank must follow it
    (THIN_CHANGES_MISSING), unless the version changes one of Factory's keys
    (``changes_keys``, skill_layers.changes_settings_only)."""
    header = TEAM_THIN_HEADER if team else THIN_HEADER
    first, _, changes = body.lstrip("\ufeff").lstrip().partition("\n")
    if first.rstrip() != header:
        return TEAM_THIN_HEADER_MISSING if team else THIN_HEADER_MISSING
    if not changes.strip() and not changes_keys:
        return TEAM_THIN_CHANGES_MISSING if team else THIN_CHANGES_MISSING
    return None


def _left_by_a_crashed_create(folders: SkillStoreFolders, slug: str) -> bool:
    """Whether the store's folder for ``slug`` holds only what SkillService._write leaves
    when a create stops before its rename: no SKILL.md, and at most that write's temp file.
    A link, and a folder holding anything else, are someone's and read as False."""
    try:
        with opened_subdir_nofollow(folders.root, _folder_name(slug)) as folder, dir_scandir(folder) as entries:
            return all(_is_skill_write_temp(entry.name) and entry.is_file(follow_symlinks=False) for entry in entries)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            return False
        raise


def changes_factory_keys(*, folders: SkillStoreFolders, slug: str, metadata: Mapping[str, str]) -> bool:
    """Whether a version of the built-in ``slug`` gives one of its CASCADED_KEYS another value than the shipped skill.
    Adapt copies the shipped keys into a version with text of its own, and a copied key changes nothing. Raises
    FactorySkillUnavailable."""
    shipped = _package(folders=folders, slug=slug).skill.metadata
    return any(key in metadata and metadata[key] != shipped.get(key) for key in CASCADED_KEYS)


def _changes_keys(factory_fields: FactorySkillFields | None) -> bool:
    return factory_fields is not None and any(
        getattr(factory_fields, field) is not None for field in FACTORY_METADATA_FIELDS
    )


def _adapted_metadata(
    *, skill: Skill, settings: Mapping[str, str], source: str, form: AdaptedForm, body: str,
    factory_fields: FactorySkillFields | None,
) -> dict[str, str]:
    """The metadata of a new version of ``skill``: the skill's own, the person's ``settings``, the two adaptation keys
    and the declarations the person sent. A thin version follows the text it adapts, so it holds stage steps only when
    the person sent them. Otherwise it inherits them, and a stop that text gains later reaches it. One that changes
    only Factory's keys holds just the keys the person sent. A full copy keeps the steps it copied."""
    metadata = {**skill.metadata, **settings, ADAPTED_FROM: source, ADAPTED_FORM: form.value}
    if form == AdaptedForm.THIN:
        settings_only = changes_settings_only(metadata=metadata, body=body)
        inherits = CASCADED_KEYS if settings_only else (STEPS_KEY, *KIND_STEP_KEYS.values())
        for key in inherits:
            metadata.pop(key, None)
    if factory_fields is not None:
        factory_fields.apply_to(metadata)
    return metadata


def adapt(*, service: SkillService, folders: SkillStoreFolders, slug: str, form: AdaptedForm, body: str,
          factory_fields: FactorySkillFields | None = None) -> Skill:
    """Write the person's version of the Factory built-in ``slug``: the package's
    frontmatter with ``body`` and the new version's metadata (_adapted_metadata), into the
    store's folder for the name, creating it when absent. A folder a crashed create left (_left_by_a_crashed_create)
    goes first, as the store discards one (SkillService.discard_incomplete_skill), so it
    adapts as if absent. The person's own on or off and project links carry over. Refused
    when that folder already holds a skill that isn't the built-in as shipped
    (is_builtin_as_shipped). Keeps the shipped text as the starting text
    (_write_with_starting_text)."""
    _require_factory_name(slug)
    service._refuse_if_reserved(slug)
    if form == AdaptedForm.THIN:
        refusal = thin_body_refusal(body, changes_keys=_changes_keys(factory_fields))
        if refusal is not None:
            raise ThinHeaderMissing(refusal)
    exists = os.path.lexists(service._skill_entry(slug))
    if exists and _left_by_a_crashed_create(folders, slug):
        service.discard_incomplete_skill(slug)
        exists = False
    settings: dict[str, str] = {}
    if exists:
        try:
            current = service.get_skill(slug)
        except SkillNotFoundError as exc:
            raise AdaptationConflict(already_replaces(slug)) from exc
        service._refuse_unless_changeable(current)
        # A folder that is another name's, through a link, isn't this name's package.
        if current.name != slug or not is_builtin_as_shipped(service, current, folders=folders):
            raise AdaptationConflict(already_replaces(slug))
        settings = {key: current.metadata[key] for key in (META_ENABLED, META_PROJECTS) if key in current.metadata}
    package = _package(folders=folders, slug=slug)
    skill = package.skill.model_copy(deep=True)
    skill.name = slug
    skill.instructions = body
    skill.metadata = _adapted_metadata(
        skill=skill, settings=settings, source=package.source, form=form, body=body,
        factory_fields=factory_fields,
    )
    service._stamp_creator(skill.metadata)
    try:
        _write_with_starting_text(
            service=service, folders=folders, slug=slug, skill=skill, package=package, create=not exists,
        )
    except FileExistsError as exc:
        raise AdaptationConflict(already_replaces(slug)) from exc
    return service.get_skill(slug)


def _require_applied(*, cache: Path, applied_revision: str) -> None:
    """Refuse a read of a source's clone whose HEAD isn't ``applied_revision`` (skill_layers._clone_head), as Apply
    leaves it between moving the clone and recording the revision."""
    try:
        head = _clone_head(cache=cache)
    except CheckoutUnreadable as exc:
        raise TeamSkillUnavailable(TEAM_SOURCE_MOVING) from exc
    if head != applied_revision:
        raise TeamSkillUnavailable(TEAM_SOURCE_MOVING)


def is_adaptable_team_path(path: str) -> bool:
    """Whether Adapt takes the team skill at ``path`` in its source's clone. Its file is ``SKILL.md`` in any case, as
    discovery finds it (discover_guidance_items). It sits in a skill folder below the repository's top level, since a
    skill at the top level has no folder to name the copy. The no-follow walk of the skill's folder (named_folder)
    takes every folder name on the path, so a name with a backslash on macOS or Linux fails. The Skills Library
    lists a Git URL source's skill that fails as not actionable (SkillLibraryItem.actionable)."""
    relative = PurePosixPath(path)
    return (
        bool(path) and relative.name.casefold() == SKILL_FILE.casefold() and bool(relative.parent.name)
        and valid_parts(parts=relative.parts)
    )


def _team_item_path(item_id: str) -> PurePosixPath:
    """The skill file path a team library item id ``<source id>:<path>`` names. TeamSkillNotFound for an id whose
    path Adapt doesn't take (is_adaptable_team_path), such as a ``personal:`` id or an instructions file."""
    _, _, path = item_id.partition(":")
    if not is_adaptable_team_path(path):
        raise TeamSkillNotFound(TEAM_SKILL_NOT_FOUND)
    return PurePosixPath(path)


def _team_files(*, cache: Path, item_path: PurePosixPath, document_size: int) -> list[FolderFile]:
    """The other files of the skill folder at ``item_path``'s parent in a source's clone that a full copy takes:
    every file the Factory bundle's own copy of a team's skill takes (skill_layers.skill_folder_files), binary ones
    included, each with its executable bit, opened through no link below the clone. The store's own sidecar
    (BUILTIN_RUNTIME_SIDECAR) stays out, as the bundle leaves it out of the person's skills. Raises
    TeamSkillTooLarge past a skill's limits, TeamSkillNotFound when the folder is gone or a link,
    TeamSkillUnavailable for any other failed read, and TeamSkillInvalid, naming the file, for a file whose path the
    store's no-follow write refuses (valid_parts), such as one with a backslash on macOS or Linux, so a copy never
    leaves out a file silently."""
    try:
        with named_folder(base=cache, parts=item_path.parent.parts) as folder:
            files = skill_folder_files(folder, document=False, size=document_size)
    except SkillFolderTooLarge as exc:
        raise TeamSkillTooLarge(TEAM_SKILL_TOO_LARGE) from exc
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
            raise TeamSkillNotFound(TEAM_SKILL_NOT_FOUND) from exc
        raise TeamSkillUnavailable(TEAM_SKILL_UNREADABLE) from exc
    for file in files:
        if not valid_parts(parts=PurePosixPath(file.relative).parts):
            raise TeamSkillInvalid(team_file_unusable(file.relative))
    return [file for file in files if file.relative != BUILTIN_RUNTIME_SIDECAR]


def _read_team_skill(*, library: SkillLibraryService, item_id: str, with_files: bool) -> _TeamSkill:
    """The team library item ``item_id``'s skill as agents run it: read through SkillLibraryService.document from
    its source's clone, between two checks that the clone is at the source's applied revision. ``with_files`` reads
    the folder's other files too (_team_files). Raises TeamSkillNotFound for an item that isn't a team skill in the
    library, AdaptationConflict with TEAM_SKILL_UNAVAILABLE when its clone is gone, TeamSkillUnavailable while the
    clone isn't at the applied revision or the catalog can't be read, and TeamSkillInvalid for a SKILL.md that
    isn't text the library shows or has no frontmatter, or, with ``with_files``, a file a full copy can't take."""
    source_id = item_id.partition(":")[0]
    item_path = _team_item_path(item_id)
    # The Code store is read only for a ``personal:`` item, which the check above refuses.
    code_skills = CodeSkillService()
    try:
        source, cache = library.cache_for(source_id)
    except KeyError as exc:
        raise TeamSkillNotFound(TEAM_SKILL_NOT_FOUND) from exc
    except WorkspaceError as exc:
        raise AdaptationConflict(str(exc), code=AdaptRefusal.TEAM_SKILL_UNAVAILABLE) from exc
    except (OSError, ValueError) as exc:
        raise TeamSkillUnavailable(TEAM_SOURCES_UNREADABLE) from exc
    _require_applied(cache=cache, applied_revision=source.applied_revision)
    try:
        document = library.document(code_skills, item_id, item_path.name)
    except KeyError as exc:
        raise TeamSkillNotFound(TEAM_SKILL_NOT_FOUND) from exc
    except WorkspaceError as exc:
        raise TeamSkillInvalid(str(exc)) from exc
    except (OSError, ValueError) as exc:
        raise TeamSkillUnavailable(TEAM_SOURCES_UNREADABLE) from exc
    if document.item.origin != "team" or document.item.kind != "skill":
        raise TeamSkillNotFound(TEAM_SKILL_NOT_FOUND)
    content = document.content.encode("utf-8")
    files = _team_files(cache=cache, item_path=item_path, document_size=len(content)) if with_files else []
    _require_applied(cache=cache, applied_revision=source.applied_revision)
    if document.item.version != source.applied_revision:
        raise TeamSkillUnavailable(TEAM_SOURCE_MOVING)
    parsed = parse_skill_text(document.content.replace("\r\n", "\n").replace("\r", "\n"), document.item.name)
    if parsed is None:
        raise TeamSkillInvalid("The team's SKILL.md has no frontmatter Cowork can read.")
    skill = Skill.model_construct(**dict(parsed))
    skill.name = document.item.name
    package = _Package(
        content=content, skill=skill, source=f"{TEAM_SOURCE_PREFIX}{source.id}@{source.applied_revision}",
    )
    return _TeamSkill(package=package, files=files)


def _team_skill_now(*, library: SkillLibraryService, adaptation: SkillAdaptationView, slug: str) -> _Package:
    """The team's skill ``slug`` that a team copy adapted, at its source's applied revision now: the first skill of
    that name in the source, by path, as the Skills Library lists them."""
    source_id = _team_source_id(adaptation.adapted_from or "")
    try:
        _, cache = library.cache_for(source_id)
    except KeyError as exc:
        raise AdaptationConflict(team_skill_gone(slug), code=AdaptRefusal.TEAM_SKILL_NOT_FOUND) from exc
    except WorkspaceError as exc:
        raise AdaptationConflict(str(exc), code=AdaptRefusal.TEAM_SKILL_UNAVAILABLE) from exc
    except (OSError, ValueError) as exc:
        raise TeamSkillUnavailable(TEAM_SOURCES_UNREADABLE) from exc
    spec = next(
        (spec for spec in discover_guidance_items(cache) if spec.kind == "skill" and spec.name == slug), None,
    )
    if spec is None:
        raise AdaptationConflict(team_skill_gone(slug), code=AdaptRefusal.TEAM_SKILL_NOT_FOUND)
    try:
        return _read_team_skill(library=library, item_id=f"{source_id}:{spec.path}", with_files=False).package
    except SkillNotFoundError as exc:
        raise AdaptationConflict(team_skill_gone(slug), code=AdaptRefusal.TEAM_SKILL_NOT_FOUND) from exc


#: The permission bits of a full copy's file with an executable bit, which keeps it runnable by its owner. Every
#: other file of the copy is private (0o600), as the store's own writes are.
_EXECUTABLE_COPY_MODE = 0o700


def _write_team_files(*, folders: SkillStoreFolders, slug: str, files: list[FolderFile]) -> None:
    """Write a full copy's other files, which a thin version has none of, into the store's folder for ``slug``, each
    without following a link, a file with an executable bit with _EXECUTABLE_COPY_MODE. Every entry the folder held
    before, but its SKILL.md and anton's usage sidecar, goes first, as _restore_package clears it, so a copy over a
    Factory built-in keeps none of the built-in's other files and the folder holds exactly the copy."""
    with opened_subdir_nofollow(folders.root, _folder_name(slug)) as folder:
        _remove_entries(folder, _extra_entries(folder))
    for file in files:
        parts = PurePosixPath(file.relative).parts
        if not parts or not all(is_child_name(part) for part in parts):
            # _team_files refuses such a path before anything is written, so this never skips a file silently, and
            # nothing outside the folder is written. The caller takes the copy back.
            raise ValueError(f"A full copy can't write the file {file.relative!r}")
        *parents, name = parts
        with opened_subdir_nofollow(folders.root, _folder_name(slug), *parents, create=True) as folder:
            dir_atomic_write(
                folder, name, content=file.content, mode=_EXECUTABLE_COPY_MODE if file.executable else None,
            )


def adapt_team_skill(
    *, service: SkillService, folders: SkillStoreFolders, slug: str, form: AdaptedForm, body: str,
    team_item_id: str, factory_fields: FactorySkillFields | None = None, library: SkillLibraryService | None = None,
) -> Skill:
    """Write the person's version of the team library item ``team_item_id`` under its name ``slug``: the team
    SKILL.md's frontmatter, less the person's own settings (_SETTINGS_KEYS), with ``body`` and the new version's
    metadata (_adapted_metadata), and for a full copy every other file of the skill folder (_team_files). The skill is
    read from its source's clone at the applied revision (_read_team_skill).

    The thin form is only for a team skill that claims the Factory name it carries (``cowork.builtin``), since only
    Factory's bundle fills ``replaced/team.md``: AdaptFormUnavailable otherwise. A Factory name's folder must hold
    the built-in as shipped or nothing, as adapt's does, and its on or off and project links carry over. Any other
    name's folder must hold nothing. A full copy whose other files fail to write is taken back, so the folder holds
    what it held before."""
    item_path = _team_item_path(team_item_id)
    if item_path.parent.name != slug:
        raise TeamSkillMismatch(
            team_name_mismatch(slug=slug, name=item_path.parent.name), code=AdaptRefusal.TEAM_SKILL_MISMATCH,
        )
    try:
        validate_name(slug)
    except ValueError as exc:
        # A team folder can carry a name the store's own folders refuse, such as one with ``_`` or capitals.
        raise TeamSkillMismatch(team_name_unusable(slug), code=AdaptRefusal.TEAM_NAME_UNUSABLE) from exc
    factory_name = slug in FACTORY_SKILL_SLUGS
    service._refuse_if_reserved(slug, creating=not factory_name)
    if not service.allows_skill(slug):
        raise AdaptationConflict(already_named(slug), code=AdaptRefusal.SKILL_NAME_TAKEN)
    team = _read_team_skill(library=_library(library), item_id=team_item_id, with_files=form == AdaptedForm.COPY)
    if form == AdaptedForm.THIN:
        if not factory_name or team.package.skill.metadata.get(FACTORY_BUILTIN_ORIGIN) != slug:
            raise AdaptFormUnavailable(ADAPT_FORM_UNAVAILABLE)
        refusal = thin_body_refusal(body, team=True, changes_keys=_changes_keys(factory_fields))
        if refusal is not None:
            raise ThinHeaderMissing(refusal)
    exists = os.path.lexists(service._skill_entry(slug))
    if exists and _left_by_a_crashed_create(folders, slug):
        service.discard_incomplete_skill(slug)
        exists = False
    settings: dict[str, str] = {}
    replaced: _Package | None = None
    if exists:
        if not factory_name:
            raise AdaptationConflict(already_named(slug), code=AdaptRefusal.SKILL_NAME_TAKEN)
        try:
            current = service.get_skill(slug)
        except SkillNotFoundError as exc:
            raise AdaptationConflict(already_replaces(slug), code=AdaptRefusal.SKILL_NAME_TAKEN) from exc
        service._refuse_unless_changeable(current)
        if current.name != slug or not is_builtin_as_shipped(service, current, folders=folders):
            raise AdaptationConflict(already_replaces(slug), code=AdaptRefusal.SKILL_NAME_TAKEN)
        settings = {key: current.metadata[key] for key in (META_ENABLED, META_PROJECTS) if key in current.metadata}
        replaced = _package(folders=folders, slug=slug)
    skill = _without_settings(team.package.skill)
    skill.name = slug
    skill.instructions = body
    skill.metadata = _adapted_metadata(
        skill=skill, settings=settings, source=team.package.source, form=form, body=body,
        factory_fields=factory_fields,
    )
    service._stamp_creator(skill.metadata)
    try:
        _write_with_starting_text(
            service=service, folders=folders, slug=slug, skill=skill, package=team.package, create=not exists,
        )
    except FileExistsError as exc:
        raise AdaptationConflict(
            already_named(slug) if not factory_name else already_replaces(slug), code=AdaptRefusal.SKILL_NAME_TAKEN,
        ) from exc
    try:
        _write_team_files(folders=folders, slug=slug, files=team.files)
    except Exception:
        with contextlib.suppress(OSError):
            if replaced is None:
                with pinned_dir(folders.root, nofollow_base=True) as root:
                    dir_rmtree(root, _folder_name(slug))
            else:
                _restore_package(folders=folders, slug=slug, package=replaced)
            _forget_starting_text(folders=folders, slug=slug)
        raise
    return service.get_skill(slug)


def team_copy_store() -> SkillService | None:
    """The Cowork Skills library a Code task reads team copies from (adapted_team_copy): the desktop user's own,
    where the server holds one user's store, as Factory's own layer reads it (launches.new_project_skill_layers).
    None where no single user's store exists, as in org mode."""
    return None if tenant_scope_required() else SkillService(LOCAL_SCOPE)


def team_copy(*, store: SkillService, name: str) -> AdaptedTeamCopy | None:
    """The store's skill ``name`` when it is a person's copy of a team's skill (is_team_adaptation) in a folder of
    its own, or None. A linked folder stays out, as Factory's own layer leaves it out. A read error of the folder
    raises, so a failed read never reads as no copy."""
    try:
        entry = store._skill_entry(name)
    except ValueError:
        return None
    if entry.is_symlink():
        return None
    try:
        skill = store.get_skill(name)
    except SkillNotFoundError:
        return None
    if skill.name != name or not is_team_adaptation(skill.metadata):
        return None
    return AdaptedTeamCopy(skill=skill, folder=entry)


def adapted_team_copy(
    *, store: SkillService | None, source_id: str, name: str, project_name: str | None,
) -> AdaptedTeamCopy | None:
    """The person's copy of the team skill ``name`` from the source ``source_id`` (ADAPTED_FROM
    ``team:<source_id>@…``) that a Code task loads in that team skill's place, or None. ``store`` is
    team_copy_store's, None where there is no single user's store. Only a copy (team_copy) that is on, reaches the
    project (reaches_project) and claims no Factory name joins. SkillRuntimeResolver.resolve loads it, and
    SkillLibraryService.catalog lists it as the item in effect, both through this one rule."""
    copy = None if store is None else team_copy(store=store, name=name)
    if (
        copy is None
        or not str(copy.skill.metadata.get(ADAPTED_FROM)).startswith(f"{TEAM_SOURCE_PREFIX}{source_id}@")
        or copy.skill.metadata.get(FACTORY_BUILTIN_ORIGIN) in FACTORY_SKILL_SLUGS
        or not copy.skill.enabled
        or not reaches_project(copy.skill, project_name=project_name)
    ):
        return None
    return copy


def keep_mine(
    *, service: SkillService, folders: SkillStoreFolders, slug: str, library: SkillLibraryService | None = None,
) -> Skill:
    """Record that the person's version of ``slug`` answers the built-in shipped now, or for a
    team copy the team's skill at its source's applied revision now: ``adapted_from`` moves
    to it, and a copy edited before Adapt gets its form. The body is written back as it reads."""
    service._refuse_if_reserved(slug)
    skill, adaptation = _adapted(service=service, folders=folders, slug=slug, library=library)
    service._refuse_unless_changeable(skill)
    if is_team_adaptation(skill.metadata):
        package = _team_skill_now(library=_library(library), adaptation=adaptation, slug=slug)
    else:
        package = _package(folders=folders, slug=slug)
    skill.metadata = {**skill.metadata, ADAPTED_FROM: package.source, ADAPTED_FORM: adaptation.form.value}
    _write_with_starting_text(service=service, folders=folders, slug=slug, skill=skill, package=package)
    return service.get_skill(slug)


def reset(*, service: SkillService, folders: SkillStoreFolders, slug: str) -> Skill:
    """Put the packaged built-in back in the store's folder for ``slug`` in place of the
    skill there, which may be one the person wrote before the name was a built-in, and then
    drop the starting text, so a failed restore leaves it for the update view. Refused when
    the folder is absent or already the built-in as shipped (is_builtin_as_shipped)."""
    _require_factory_name(slug)
    service._refuse_if_reserved(slug)
    if not os.path.lexists(service._skill_entry(slug)):
        raise AdaptationConflict(NOT_ADAPTED)
    try:
        current: Skill | None = service.get_skill(slug)
    except SkillNotFoundError:
        current = None  # a folder with no SKILL.md the store can parse: Reset replaces it all the same
    service._refuse_unless_changeable(current)
    if current is not None and current.name == slug and is_builtin_as_shipped(service, current, folders=folders):
        raise AdaptationConflict(NOT_ADAPTED)
    package = _package(folders=folders, slug=slug)
    _restore_package(folders=folders, slug=slug, package=package)
    _forget_starting_text(folders=folders, slug=slug)
    restored = service.get_skill(slug)
    if service._link_projects:
        # A skill the person wrote under the name may have been linked into projects;
        # the built-in never is.
        reconcile_skill_links(restored)
    return restored


def _diff_lines(text: str) -> list[str]:
    """``text``'s lines for a unified diff, split at newlines alone and each ending with
    one, so no line runs into the diff's next line: the last line of a text with no final
    newline included."""
    if not text:
        return []
    return [line + "\n" for line in text.removesuffix("\n").split("\n")]


def builtin_update(
    *, service: SkillService, folders: SkillStoreFolders, slug: str, library: SkillLibraryService | None = None,
) -> BuiltinUpdate:
    """The built-in's change since the person's version of ``slug`` started from it, or for a
    team copy the team's skill's change since then, at its source's applied revision now."""
    skill, adaptation = _adapted(service=service, folders=folders, slug=slug, library=library)
    if is_team_adaptation(skill.metadata):
        package = _team_skill_now(library=_library(library), adaptation=adaptation, slug=slug)
    else:
        package = _package(folders=folders, slug=slug)
    current = package.content.decode("utf-8")
    start = (
        None if adaptation.adapted_from is None
        else _starting_text(folders=folders, slug=slug, source=adaptation.adapted_from)
    )
    if start is None:
        return BuiltinUpdate(diff=None, current=current)
    diff = difflib.unified_diff(_diff_lines(start), _diff_lines(current), fromfile="a/SKILL.md", tofile="b/SKILL.md")
    return BuiltinUpdate(diff="".join(diff), current=current)


def _restore_package(*, folders: SkillStoreFolders, slug: str, package: _Package) -> None:
    """The packaged folder's contents in the store's folder, exactly: every entry but a
    regular SKILL.md and anton's usage sidecar goes, then SKILL.md is replaced in one atomic
    write, as the seeding update writes it (SkillService._refresh_builtin_skill)."""
    mode = stat.S_IMODE((folders.packaged / _folder_name(slug) / SKILL_FILE).stat().st_mode)
    with opened_subdir_nofollow(folders.root, _folder_name(slug)) as folder:
        _remove_entries(folder, _extra_entries(folder))
        dir_atomic_write(folder, SKILL_FILE, content=package.content, mode=mode)


def _write_with_starting_text(
    *, service: SkillService, folders: SkillStoreFolders, slug: str, skill: Skill, package: _Package,
    create: bool = False,
) -> None:
    """Keep the shipped SKILL.md as ``slug``'s starting text, write ``skill``, and only then
    drop every older starting text. When the skill write fails, the new text goes again if
    this call created it, so the texts stay as they were."""
    kept = _keep_starting_text(folders=folders, slug=slug, package=package)
    try:
        service._write(skill, create=create, directory_slug=slug)
    except Exception:
        if kept.created:
            # A text left behind is harmless: the next write that keeps one drops it.
            with contextlib.suppress(OSError):
                _drop_starting_text(folders=folders, slug=slug, name=kept.name)
        raise
    _prune_starting_texts(folders=folders, slug=slug, keep=kept.name)


def _keep_starting_text(*, folders: SkillStoreFolders, slug: str, package: _Package) -> _KeptText:
    """Write the starting SKILL.md as a starting text of ``slug``, under its source's name
    (_starting_text_name)."""
    root = folders.starting_texts
    name = _starting_text_name(package.source)
    if name is None:
        raise ValueError(f"No starting text is kept for {package.source!r}")
    root.mkdir(parents=True, exist_ok=True)
    with opened_subdir_nofollow(root, _folder_name(slug), create=True) as folder:
        created = not dir_exists(folder, name)
        dir_atomic_write(folder, name, content=package.content)
    return _KeptText(name=name, created=created)


def _drop_starting_text(*, folders: SkillStoreFolders, slug: str, name: str) -> None:
    with opened_subdir_nofollow(folders.starting_texts, _folder_name(slug)) as folder:
        dir_unlink(folder, name)


def _prune_starting_texts(*, folders: SkillStoreFolders, slug: str, keep: str) -> None:
    """Drop every starting text of ``slug`` but ``keep``."""
    with opened_subdir_nofollow(folders.starting_texts, _folder_name(slug)) as folder:
        with dir_scandir(folder) as entries:
            older = [
                _Entry(name=entry.name, is_dir=entry.is_dir(follow_symlinks=False))
                for entry in entries
                if entry.name != keep
            ]
        _remove_entries(folder, older)


def _starting_text_name(source: str) -> str | None:
    """The file name a starting text of ``source`` is kept under: a built-in's fingerprint, or
    the SHA-256 of a team source's ``team:<source id>@<revision>``, which holds characters no
    file name may. None for a source that names no file this module writes."""
    if source.startswith(TEAM_SOURCE_PREFIX):
        return hashlib.sha256(source.encode("utf-8")).hexdigest() + ".md"
    fingerprint = source.removeprefix(SOURCE_PREFIX)
    return fingerprint + ".md" if _FINGERPRINT.fullmatch(fingerprint) else None


def _starting_text(*, folders: SkillStoreFolders, slug: str, source: str) -> str | None:
    """The starting text kept for ``source``, or None when none is kept for it. Only a
    missing file or folder reads as none; any other read error raises."""
    name = _starting_text_name(source)
    if name is None:
        return None  # names no file this module writes, such as a path out of the folder
    try:
        with opened_subdir_nofollow(folders.starting_texts, _folder_name(slug)) as folder:
            fd = dir_open(folder, name, os.O_RDONLY | O_NOFOLLOW)
            with os.fdopen(fd, "rb") as handle:
                content = handle.read()
    except (FileNotFoundError, NotADirectoryError):
        return None
    return content.decode("utf-8")


def _forget_starting_text(*, folders: SkillStoreFolders, slug: str) -> None:
    """Drop ``slug``'s starting text. Nothing kept is nothing to drop; any other error raises."""
    try:
        with pinned_dir(folders.starting_texts, nofollow_base=True) as root:
            dir_rmtree(root, _folder_name(slug))
    except FileNotFoundError:
        return
