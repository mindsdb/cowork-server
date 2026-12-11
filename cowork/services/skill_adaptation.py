"""The person's own version of a Factory built-in skill, under the built-in's name.

Adapt writes the store's folder for a Factory name with the package's
frontmatter and the person's body, in one of two forms (AdaptedForm), and
records in the skill's flat metadata which shipped text it started from
(ADAPTED_FROM, ``built-in@<fingerprint>`` of the packaged folder) and its form
(ADAPTED_FORM). The package's own metadata, ``cowork.builtin`` included, stays
as the package has it. adaptation_of compares that record with the package
shipped now, skill by skill, so a release that changes one built-in flags only
the versions made from it.

The shipped text an adapted skill started from (its starting text) is kept
beside the skills store, one folder per name holding one file named by
fingerprint, never inside the skill's folder, where a file would change the
skill's fingerprint and travel with it. The update view diffs it against the
package shipped now.

Reset puts the packaged folder back exactly, so SkillService.is_packaged_skill
holds again, and drops the starting text.
"""

from __future__ import annotations

import difflib
import os
import re
import stat
from pathlib import Path
from typing import NamedTuple

from pydantic import BaseModel

from anton.core.tools.skill_format import SKILL_FILE

from cowork.common.paths import (
    O_NOFOLLOW,
    PinnedDir,
    dir_atomic_write,
    dir_open,
    dir_rmtree,
    dir_scandir,
    dir_unlink,
    opened_subdir_nofollow,
    pinned_dir,
)
from cowork.db.scoped import scoped_storage_root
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
from cowork.schemas.skills import AdaptationState, AdaptedForm
from cowork.services.skill_links import reconcile_skill_links
from cowork.services.skills import (
    BUILTIN_RUNTIME_SIDECAR,
    FactorySkillUnavailable,
    SkillNotFoundError,
    SkillService,
    _packaged_factory_skill,
    builtin_fingerprint,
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

#: The first line of a thin version's body. Factory's launch puts the shipped
#: text beside the person's version as ``replaced/built-in.md``. mindsdb/cowork
#: mirrors it as ADAPT_THIN_HEADER in src/renderer/cowork/lib/skillAdaptContract.ts,
#: and each side's test pins the same line.
THIN_HEADER = "Follow `replaced/built-in.md`, with these changes:"

ADAPT_UNAVAILABLE = "Adapting a built-in skill isn't available here."
NOT_ADAPTED = "This skill doesn't replace a built-in."
THIN_HEADER_MISSING = f"A version that gets the built-in's updates starts with the line: {THIN_HEADER}"


def already_replaces(slug: str) -> str:
    return f"Your {slug} already replaces the built-in. Reset it to adapt it again."


class Adaptation(BaseModel):
    """One adapted skill's record against the package shipped now. ``adapted_from`` and
    ``current`` are ``built-in@<fingerprint>``; ``adapted_from`` is None for a copy edited
    before Adapt recorded one."""

    slug: str
    form: AdaptedForm
    adapted_from: str | None
    current: str
    state: AdaptationState


class BuiltinUpdate(BaseModel):
    """What changed in the built-in since the person's version started from it: a unified
    diff of SKILL.md from the kept starting text to the package shipped now, or None when no
    starting text is kept for ``adapted_from``, and the shipped SKILL.md text."""

    diff: str | None
    current: str


class AdaptationConflict(Exception):
    """A change the skill's current state refuses, with the reason the person can act on."""


class ThinHeaderMissing(Exception):
    """A thin version whose body doesn't start with THIN_HEADER."""


class _Package(NamedTuple):
    """A Factory built-in as shipped: its SKILL.md bytes, parsed skill and ``built-in@`` source."""

    content: bytes
    skill: Skill
    source: str


# Each Factory built-in's name, keyed by itself. A lookup hands back the set's own string, so
# every path here is built from a name the package ships, never from a caller's text.
_FACTORY_NAMES = {slug: slug for slug in FACTORY_SKILL_SLUGS}


def _require_factory_name(slug: str) -> str:
    """``slug`` as the Factory set's own string; SkillNotFoundError for any other name."""
    name = _FACTORY_NAMES.get(slug)
    if name is None:
        raise SkillNotFoundError(f"{slug!r} isn't a Factory built-in skill.")
    return name


def _package(*, service: SkillService, slug: str) -> _Package:
    """The packaged folder for ``slug``, read through the package reader the store's own
    checks use. Raises FactorySkillUnavailable when it can't be read."""
    folder = service.builtin_skills_dir / slug
    content, skill = _packaged_factory_skill(folder)
    fingerprint = builtin_fingerprint(folder)
    if fingerprint is None:
        raise FactorySkillUnavailable(slug)
    return _Package(content=content, skill=skill, source=SOURCE_PREFIX + fingerprint)


def _without_settings(skill: Skill) -> Skill:
    copy = skill.model_copy(deep=True)
    copy.metadata = {key: value for key, value in skill.metadata.items() if key not in _SETTINGS_KEYS}
    return copy


def _holds_only_skill_files(service: SkillService, slug: str) -> bool:
    """Whether the store's folder for ``slug`` holds nothing but a regular SKILL.md and
    anton's usage sidecar, as the packaged folder does."""
    with opened_subdir_nofollow(service.root, slug) as folder:
        return not _extra_entries(folder)


def _extra_entries(folder: PinnedDir) -> list[tuple[str, bool]]:
    """Each entry of an opened skill folder other than a regular SKILL.md and anton's usage
    sidecar, by name, with whether it is a directory."""
    with dir_scandir(folder) as entries:
        return [
            (entry.name, entry.is_dir(follow_symlinks=False))
            for entry in entries
            if not (entry.name in (SKILL_FILE, BUILTIN_RUNTIME_SIDECAR) and entry.is_file(follow_symlinks=False))
        ]


def is_builtin_as_shipped(service: SkillService, skill: Skill) -> bool:
    """Whether the store's ``skill`` is the Factory built-in as shipped now, apart from the
    person's own settings (_SETTINGS_KEYS): the packaged copy itself, or that copy turned
    off or linked into projects, which rewrites its SKILL.md but changes none of its text.
    A read error of the package or the store raises."""
    slug = _FACTORY_NAMES.get(skill.name)
    if slug is None:
        return False
    if service.is_packaged_skill(skill, strict=True):
        return True
    shipped = _package(service=service, slug=slug).skill
    return _without_settings(skill) == _without_settings(shipped) and _holds_only_skill_files(service, slug)


def adaptation_of(service: SkillService, skill: Skill) -> Adaptation | None:
    """``skill``'s adaptation, or None for any skill that isn't one: a name outside the
    Factory set, a skill that doesn't carry its own name as ``cowork.builtin``, and the
    built-in as shipped, the packaged copy or that copy with only the person's own settings
    changed (is_builtin_as_shipped). A read error of the package or the store raises, so a
    caller never takes "couldn't read" for "not adapted".

    A copy with no form, an unknown form or no ``adapted_from`` was edited before Adapt
    existed: it reads as a copy whose built-in may have changed since."""
    slug = _FACTORY_NAMES.get(skill.name)
    if (
        slug is None
        or skill.metadata.get(FACTORY_BUILTIN_ORIGIN) != slug
        or is_builtin_as_shipped(service, skill)
    ):
        return None
    current = _package(service=service, slug=slug).source
    adapted_from = skill.metadata.get(ADAPTED_FROM)
    form = skill.metadata.get(ADAPTED_FORM)
    if not adapted_from or form not in tuple(AdaptedForm):
        return Adaptation(
            slug=slug, form=AdaptedForm.COPY, adapted_from=None, current=current,
            state=AdaptationState.UPDATE_AVAILABLE,
        )
    if adapted_from == current:
        state = AdaptationState.UP_TO_DATE
    elif form == AdaptedForm.THIN:
        state = AdaptationState.SOURCE_CHANGED
    else:
        state = AdaptationState.UPDATE_AVAILABLE
    return Adaptation(slug=slug, form=AdaptedForm(form), adapted_from=adapted_from, current=current, state=state)


def _adapted(*, service: SkillService, slug: str) -> tuple[Skill, Adaptation]:
    """The store's skill under ``slug`` and its adaptation; AdaptationConflict when it isn't
    one, a folder that is another name's through a link included."""
    try:
        skill = service.get_skill(slug)
    except SkillNotFoundError as exc:
        raise AdaptationConflict(NOT_ADAPTED) from exc
    adaptation = None if skill.name != slug else adaptation_of(service, skill)
    if adaptation is None:
        raise AdaptationConflict(NOT_ADAPTED)
    return skill, adaptation


def starts_with_thin_header(body: str) -> bool:
    """Whether ``body``'s first line, after leading whitespace, is THIN_HEADER exactly."""
    return body.lstrip().partition("\n")[0].removesuffix("\r") == THIN_HEADER


def adapt(*, service: SkillService, slug: str, form: AdaptedForm, body: str) -> Skill:
    """Write the person's version of the Factory built-in ``slug``: the package's
    frontmatter with ``body`` and the two adaptation keys, into the store's folder for the
    name, creating it when absent. The person's own on or off and project links carry over.
    Refused when that folder already holds a skill that isn't the built-in as shipped
    (is_builtin_as_shipped). Keeps the shipped text as the starting text first, so a
    failure there leaves the skill as it was."""
    slug = _require_factory_name(slug)
    service._refuse_if_reserved(slug)
    if form == AdaptedForm.THIN and not starts_with_thin_header(body):
        raise ThinHeaderMissing(THIN_HEADER_MISSING)
    exists = os.path.lexists(service._skill_entry(slug))
    settings: dict[str, str] = {}
    if exists:
        try:
            current = service.get_skill(slug)
        except SkillNotFoundError as exc:
            raise AdaptationConflict(already_replaces(slug)) from exc
        service._refuse_unless_changeable(current)
        # A folder that is another name's, through a link, isn't this name's package.
        if current.name != slug or not is_builtin_as_shipped(service, current):
            raise AdaptationConflict(already_replaces(slug))
        settings = {key: current.metadata[key] for key in (META_ENABLED, META_PROJECTS) if key in current.metadata}
    package = _package(service=service, slug=slug)
    skill = package.skill.model_copy(deep=True)
    skill.name = slug
    skill.instructions = body
    skill.metadata = {**skill.metadata, **settings, ADAPTED_FROM: package.source, ADAPTED_FORM: form.value}
    service._stamp_creator(skill.metadata)
    _keep_starting_text(service=service, slug=slug, package=package)
    try:
        service._write(skill, create=not exists, directory_slug=slug)
    except FileExistsError as exc:
        raise AdaptationConflict(already_replaces(slug)) from exc
    return service.get_skill(slug)


def keep_mine(*, service: SkillService, slug: str) -> Skill:
    """Record that the person's version of ``slug`` answers the built-in shipped now:
    ``adapted_from`` moves to the current fingerprint, and a copy edited before Adapt gets
    its form. The body is written back as it reads."""
    slug = _require_factory_name(slug)
    service._refuse_if_reserved(slug)
    skill, adaptation = _adapted(service=service, slug=slug)
    service._refuse_unless_changeable(skill)
    package = _package(service=service, slug=slug)
    skill.metadata = {**skill.metadata, ADAPTED_FROM: package.source, ADAPTED_FORM: adaptation.form.value}
    _keep_starting_text(service=service, slug=slug, package=package)
    service._write(skill, directory_slug=slug)
    return service.get_skill(slug)


def reset(*, service: SkillService, slug: str) -> Skill:
    """Put the packaged built-in back in the store's folder for ``slug`` in place of the
    skill there, which may be one the person wrote before the name was a built-in, and drop
    the starting text. Refused when the folder is absent or already the built-in as shipped
    (is_builtin_as_shipped)."""
    slug = _require_factory_name(slug)
    service._refuse_if_reserved(slug)
    if not os.path.lexists(service._skill_entry(slug)):
        raise AdaptationConflict(NOT_ADAPTED)
    try:
        current: Skill | None = service.get_skill(slug)
    except SkillNotFoundError:
        current = None  # a folder with no SKILL.md the store can parse: Reset replaces it all the same
    service._refuse_unless_changeable(current)
    if current is not None and current.name == slug and is_builtin_as_shipped(service, current):
        raise AdaptationConflict(NOT_ADAPTED)
    package = _package(service=service, slug=slug)
    _forget_starting_text(service=service, slug=slug)
    _restore_package(service=service, slug=slug, package=package)
    restored = service.get_skill(slug)
    if service._link_projects:
        # A skill the person wrote under the name may have been linked into projects;
        # the built-in never is.
        reconcile_skill_links(restored)
    return restored


def builtin_update(*, service: SkillService, slug: str) -> BuiltinUpdate:
    """The built-in's change since the person's version of ``slug`` started from it."""
    slug = _require_factory_name(slug)
    _skill, adaptation = _adapted(service=service, slug=slug)
    current = _package(service=service, slug=slug).content.decode("utf-8")
    start = (
        None if adaptation.adapted_from is None
        else _starting_text(service=service, slug=slug, source=adaptation.adapted_from)
    )
    if start is None:
        return BuiltinUpdate(diff=None, current=current)
    diff = difflib.unified_diff(
        start.splitlines(keepends=True), current.splitlines(keepends=True), fromfile="a/SKILL.md", tofile="b/SKILL.md",
    )
    return BuiltinUpdate(diff="".join(diff), current=current)


def _restore_package(*, service: SkillService, slug: str, package: _Package) -> None:
    """The packaged folder's contents in the store's folder, exactly: every entry but a
    regular SKILL.md and anton's usage sidecar goes, then SKILL.md is replaced in one atomic
    write, as the seeding update writes it (SkillService._refresh_builtin_skill)."""
    mode = stat.S_IMODE((service.builtin_skills_dir / slug / SKILL_FILE).stat().st_mode)
    with opened_subdir_nofollow(service.root, slug) as folder:
        for name, is_dir in _extra_entries(folder):
            if is_dir:
                dir_rmtree(folder, name)
            else:
                dir_unlink(folder, name)
        dir_atomic_write(folder, SKILL_FILE, content=package.content, mode=mode)


def _starting_texts_root(service: SkillService) -> Path:
    """The folder beside the skills store that keeps each adapted skill's starting text,
    scoped as the store is: beside the store's own root, so the two never disagree."""
    return scoped_storage_root(service.root.parent / "skill-bases", service._scope, store="skill-bases")


def _keep_starting_text(*, service: SkillService, slug: str, package: _Package) -> None:
    """Keep the shipped SKILL.md as ``slug``'s starting text, named by its fingerprint, and
    drop any older one."""
    root = _starting_texts_root(service)
    name = package.source.removeprefix(SOURCE_PREFIX) + ".md"
    root.mkdir(parents=True, exist_ok=True)
    with opened_subdir_nofollow(root, slug, create=True) as folder:
        dir_atomic_write(folder, name, content=package.content)
        with dir_scandir(folder) as entries:
            older = [(entry.name, entry.is_dir(follow_symlinks=False)) for entry in entries if entry.name != name]
        for other, is_dir in older:
            if is_dir:
                dir_rmtree(folder, other)
            else:
                dir_unlink(folder, other)


def _starting_text(*, service: SkillService, slug: str, source: str) -> str | None:
    """The starting text kept for ``source``, or None when none is kept for it. Only a
    missing file or folder reads as none; any other read error raises."""
    fingerprint = source.removeprefix(SOURCE_PREFIX)
    if not _FINGERPRINT.fullmatch(fingerprint):
        return None  # names no file this module writes, such as a path out of the folder
    try:
        with opened_subdir_nofollow(_starting_texts_root(service), slug) as folder:
            fd = dir_open(folder, fingerprint + ".md", os.O_RDONLY | O_NOFOLLOW)
            with os.fdopen(fd, "rb") as handle:
                content = handle.read()
    except (FileNotFoundError, NotADirectoryError):
        return None
    return content.decode("utf-8")


def _forget_starting_text(*, service: SkillService, slug: str) -> None:
    """Drop ``slug``'s starting text. Nothing kept is nothing to drop; any other error raises."""
    try:
        with pinned_dir(_starting_texts_root(service), nofollow_base=True) as root:
            dir_rmtree(root, slug)
    except FileNotFoundError:
        return
