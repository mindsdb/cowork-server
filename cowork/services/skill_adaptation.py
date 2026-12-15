"""The person's own version of a Factory built-in skill, under the built-in's name.

Adapt writes the store's folder for a Factory name with the package's
frontmatter and the person's body, in one of two forms (AdaptedForm), and
records in the skill's flat metadata which shipped text it started from
(ADAPTED_FROM, ``built-in@<fingerprint>`` of the packaged folder) and its form
(ADAPTED_FORM). A body-only adaptation keeps the package's metadata. Its two Factory
dependency declarations can be edited independently. adaptation_of compares that record with the package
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
"""

from __future__ import annotations

import contextlib
import difflib
import errno
import os
import re
import stat
from pathlib import Path
from typing import NamedTuple

from anton.core.tools.skill_format import SKILL_FILE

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
    opened_subdir_nofollow,
    pinned_dir,
)
from cowork.factory.starter_skills import FACTORY_BUILTIN_ORIGIN, FACTORY_SKILL_SLUGS
from cowork.models.skill import (
    META_CREATED_AT,
    META_CREATED_BY,
    META_ENABLED,
    META_PROJECTS,
    META_UPDATED_AT,
    Skill,
)
# The two closed sets live beside the response that names them.
from cowork.schemas.skills import AdaptationState, AdaptedForm, BuiltinUpdate, FactorySkillFields, SkillAdaptationView
from cowork.services.skill_links import reconcile_skill_links
from cowork.services.skills import (
    BUILTIN_RUNTIME_SIDECAR,
    FactorySkillUnavailable,
    SkillNotFoundError,
    SkillService,
    SkillStoreFolders,
    _is_skill_write_temp,
    _packaged_factory_skill,
    builtin_fingerprint,
    fingerprint_skill_files,
    shipped_builtin_fingerprints,
)

#: Flat metadata keys an adapted skill's SKILL.md carries.
ADAPTED_FROM = "cowork.adapted_from"
ADAPTED_FORM = "cowork.adapted_form"
#: ``ADAPTED_FROM`` names the shipped text as this prefix and its fingerprint.
SOURCE_PREFIX = "built-in@"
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

ADAPT_UNAVAILABLE = "Adapting a built-in skill isn't available here."
NOT_ADAPTED = "This skill doesn't replace a built-in."
THIN_HEADER_MISSING = f"A version that gets the built-in's updates starts with the line: {THIN_HEADER}"
THIN_CHANGES_MISSING = "A version that gets the built-in's updates lists at least one change under its first line."


def already_replaces(slug: str) -> str:
    return f"Your {slug} already replaces the built-in. Reset it to adapt it again."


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
    """A change the skill's current state refuses, with the reason the person can act on."""


class ThinHeaderMissing(Exception):
    """A thin version's body that thin_body_refusal refuses, with its reason: no
    THIN_HEADER first line, or no change under it."""


class _Package(NamedTuple):
    """A Factory built-in as shipped: its SKILL.md bytes, parsed skill and ``built-in@`` source."""

    content: bytes
    skill: Skill
    source: str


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


def read_adaptation(service: SkillService, skill: Skill, *, folders: SkillStoreFolders) -> AdaptationRead:
    """``skill`` against the package shipped now, in one read: is_builtin_as_shipped once,
    and the package's fingerprint at most once.

    The adaptation is None for any skill that isn't one: a name outside the Factory set, a
    skill that doesn't carry its own name as ``cowork.builtin``, and the built-in as
    shipped. A copy with no form, an unknown form or no ``adapted_from`` was edited before
    Adapt existed: it reads as a copy whose built-in may have changed since. A read error of
    the package or the store raises, so a caller never takes "couldn't read" for "not
    adapted"."""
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


def adaptation_of(service: SkillService, skill: Skill, *, folders: SkillStoreFolders) -> SkillAdaptationView | None:
    """``skill``'s adaptation, or None for any skill that isn't one (read_adaptation)."""
    return read_adaptation(service, skill, folders=folders).adaptation


def _adapted(*, service: SkillService, folders: SkillStoreFolders, slug: str) -> tuple[Skill, SkillAdaptationView]:
    """The store's skill under ``slug`` and its adaptation; AdaptationConflict when it isn't
    one, a folder that is another name's through a link included."""
    try:
        skill = service.get_skill(slug)
    except SkillNotFoundError as exc:
        raise AdaptationConflict(NOT_ADAPTED) from exc
    adaptation = None if skill.name != slug else adaptation_of(service, skill, folders=folders)
    if adaptation is None:
        raise AdaptationConflict(NOT_ADAPTED)
    return skill, adaptation


def thin_body_refusal(body: str) -> str | None:
    """Why a thin version's ``body`` is refused, or None when it is fine. Its first line,
    after a byte order mark and leading whitespace, must be THIN_HEADER, trailing
    whitespace and a carriage return aside (THIN_HEADER_MISSING), and a line that isn't
    blank must follow it (THIN_CHANGES_MISSING)."""
    first, _, changes = body.lstrip("\ufeff").lstrip().partition("\n")
    if first.rstrip() != THIN_HEADER:
        return THIN_HEADER_MISSING
    if not changes.strip():
        return THIN_CHANGES_MISSING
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


def adapt(*, service: SkillService, folders: SkillStoreFolders, slug: str, form: AdaptedForm, body: str,
          factory_fields: FactorySkillFields | None = None) -> Skill:
    """Write the person's version of the Factory built-in ``slug``: the package's
    frontmatter with ``body`` and the two adaptation keys, into the store's folder for the
    name, creating it when absent. A folder a crashed create left (_left_by_a_crashed_create)
    goes first, as the store discards one (SkillService.discard_incomplete_skill), so it
    adapts as if absent. The person's own on or off and project links carry over. Refused
    when that folder already holds a skill that isn't the built-in as shipped
    (is_builtin_as_shipped). Keeps the shipped text as the starting text
    (_write_with_starting_text)."""
    _require_factory_name(slug)
    service._refuse_if_reserved(slug)
    if form == AdaptedForm.THIN:
        refusal = thin_body_refusal(body)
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
    skill.metadata = {**skill.metadata, **settings, ADAPTED_FROM: package.source, ADAPTED_FORM: form.value}
    if factory_fields is not None:
        factory_fields.apply_to(skill.metadata)
    service._stamp_creator(skill.metadata)
    try:
        _write_with_starting_text(
            service=service, folders=folders, slug=slug, skill=skill, package=package, create=not exists,
        )
    except FileExistsError as exc:
        raise AdaptationConflict(already_replaces(slug)) from exc
    return service.get_skill(slug)


def keep_mine(*, service: SkillService, folders: SkillStoreFolders, slug: str) -> Skill:
    """Record that the person's version of ``slug`` answers the built-in shipped now:
    ``adapted_from`` moves to the current fingerprint, and a copy edited before Adapt gets
    its form. The body is written back as it reads."""
    _require_factory_name(slug)
    service._refuse_if_reserved(slug)
    skill, adaptation = _adapted(service=service, folders=folders, slug=slug)
    service._refuse_unless_changeable(skill)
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


def builtin_update(*, service: SkillService, folders: SkillStoreFolders, slug: str) -> BuiltinUpdate:
    """The built-in's change since the person's version of ``slug`` started from it."""
    _require_factory_name(slug)
    _skill, adaptation = _adapted(service=service, folders=folders, slug=slug)
    current = _package(folders=folders, slug=slug).content.decode("utf-8")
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
    """Write the shipped SKILL.md as a starting text of ``slug``, named by its fingerprint."""
    root = folders.starting_texts
    name = package.source.removeprefix(SOURCE_PREFIX) + ".md"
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


def _starting_text(*, folders: SkillStoreFolders, slug: str, source: str) -> str | None:
    """The starting text kept for ``source``, or None when none is kept for it. Only a
    missing file or folder reads as none; any other read error raises."""
    fingerprint = source.removeprefix(SOURCE_PREFIX)
    if not _FINGERPRINT.fullmatch(fingerprint):
        return None  # names no file this module writes, such as a path out of the folder
    try:
        with opened_subdir_nofollow(folders.starting_texts, _folder_name(slug)) as folder:
            fd = dir_open(folder, fingerprint + ".md", os.O_RDONLY | O_NOFOLLOW)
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
