from __future__ import annotations

import errno
import hashlib
import logging
import os
import shutil
import stat
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Literal, NamedTuple

from anton.core.tools.skill_format import SKILL_FILE, normalize_name

from cowork.coding.contracts import CodingSession, ResolvedSkill
from cowork.coding.guidance_items import discover_guidance_items, factory_document, is_factory_guidance, read_guidance_text
from cowork.coding.project_models import CodeProject
from cowork.coding.skill_layers import (
    BUNDLE_FILE,
    EXHAUSTED_ERRNOS,
    REPLACED_BUILT_IN,
    REPLACED_FOLDER,
    REPLACED_TEAM,
    REPLACED_TEAM_FOLDER,
    BundledSkill,
    LayerCandidate,
    SkillBundle,
    SkillFrontmatterError,
    SkillLayer,
    SkillLayers,
    bundled_skill_markdown,
    layer_candidates,
    plugin_files,
    read_bundle,
    shipped_candidate,
)
from cowork.coding.skill_library import SkillLibraryService
from cowork.coding.skill_models import SKILL_LIBRARY_FOLDER, SNAPSHOTS_FOLDER, SkillResolution
from cowork.coding.workspace import WorkspaceError
from cowork.common.paths import retry_while_file_is_held
from cowork.factory.contract import GUIDANCE_MAX_BYTES
from cowork.models.skill import is_factory_skill
from cowork.services.skills import BUILTIN_RUNTIME_SIDECAR, BUILTIN_SKILLS_DIR, CodeSkillService

logger = logging.getLogger(__name__)

#: The 8 MB limit per skill: one skill's copy in a snapshot holds at most this many bytes. A Factory winner and the
#: team's skill it replaced count toward their own limits.
_MAX_SKILL_BYTES = 8 * 1024 * 1024
#: The most bytes one bundled Factory skill's folder holds: the winner and the team's skill it replaced, each within
#: the 8 MB limit per skill, with room for the bundle's own ``SKILL.md`` and ``replaced/built-in.md``, which neither
#: copy counts.
_MAX_BUNDLED_FOLDER_BYTES = 3 * _MAX_SKILL_BYTES
_MAX_INSTRUCTION_BYTES = 120_000
#: A failed copy with one of these is the server's own trouble, out of room, files or memory, though copying a file
#: can report it under the file's own name (``shutil``'s fast copies do), so it never blames the skill.
_SERVERS_OWN_ERRNOS = EXHAUSTED_ERRNOS | {errno.ENOSPC, errno.EDQUOT}

#: The origin a Code task records for each layer's winner (``ResolvedSkill.origin``), which no desktop screen shows
#: today. That field has no managed origin, so the operator's managed skills, which are the organization's as a
#: team's are, file under the team's, with no source and no pinned version (``_summary``).
_RESOLVED_ORIGINS: dict[SkillLayer, Literal["team", "personal", "built_in"]] = {
    "managed": "team", "yours": "personal", "team": "team", "built_in": "built_in",
}


class SnapshotTooLarge(ValueError):
    """A skill past the 8 MB limit per skill (``_MAX_SKILL_BYTES``)."""


def remove_skill_snapshot(*, coding_root: Path, session_id: str) -> None:
    """Remove a session's skill snapshot from the Code store at ``coding_root``, as
    ``SkillRuntimeResolver.cleanup`` does, without making the store's folders. A snapshot already gone is no
    failure. Any failure ``_remove_folder`` can't clear raises once ``retry_while_file_is_held``'s tries are spent,
    so a records delete reports it."""
    retry_while_file_is_held(operation=partial(
        _remove_folder, path=coding_root / SKILL_LIBRARY_FOLDER / SNAPSHOTS_FOLDER / session_id, strict=True,
    ))


def _remove_folder(*, path: Path, strict: bool) -> None:
    """Remove the folder at ``path``, of which an entry already gone is no failure. An unlink or rmdir that a
    read-only bit refused, as Windows refuses one for a snapshot a Code task or an earlier build copied, runs again
    once the owner may write. A ``strict`` removal raises any other failure; otherwise it leaves what it can't
    remove, as ``ignore_errors`` does."""

    def again_writable(function: Callable[[str], object], entry: str, error: BaseException) -> None:
        if isinstance(error, FileNotFoundError):
            return
        if function in (os.unlink, os.rmdir) and isinstance(error, PermissionError):
            try:
                os.chmod(entry, stat.S_IMODE(os.lstat(entry).st_mode) | stat.S_IWRITE)
                function(entry)
                return
            except OSError as retried:
                error = retried
        if strict:
            raise error

    shutil.rmtree(path, onexc=again_writable)


class _Copied(NamedTuple):
    """What ``_copy_folder`` took of a skill's folder."""

    #: The bytes copied, from the count it started at, which the 8 MB limit per skill bounds.
    size: int
    #: The paths, from the folder, that the copy left out other than hidden ones: links, junctions, anything but a
    #: regular file, and subfolders that hold a Factory ``SKILL.md``.
    left_out: list[str]


def _raise(error: OSError) -> None:
    """``Path.walk``'s ``on_error`` that raises the error rather than passing over the folder."""
    raise error


def _copy_folder(
    *, source: Path, destination: Path, name: str, factory: bool, size: int = 0, document: bool = True,
) -> _Copied:
    """Copy the skill folder ``source`` into ``destination``, which it makes, counting its bytes from ``size``
    against the 8 MB limit per skill. A link, a junction (Windows' folder link, which Python 3.12 walks into), anything
    but a regular file and a subfolder that holds a Factory ``SKILL.md``, which Codex discovers even inside a
    selected skill, stay out. A ``factory`` copy, for a Factory bundle, also leaves out every path with a hidden
    segment, as chat does, which takes in ``.git``, a linked worktree's ``.git`` file and the store's write temps.
    Without ``document``, the folder's own ``SKILL.md`` stays out too, counted in ``size`` by the caller. Each copy
    is writable by its owner, so a read-only file of the skill's stops neither the bundle's rewrite of it nor its
    removal on Windows. Raises ``SnapshotTooLarge`` past the limit, ``size`` included. A ``factory`` copy raises the
    ``OSError`` of a subfolder it can't list, as of a file it can't read, rather than leaving the subfolder out."""
    if size > _MAX_SKILL_BYTES:
        raise SnapshotTooLarge(f"Skill {name!r} is too large to include in a coding task")
    destination.mkdir(parents=True)
    root = source.resolve()
    left_out: list[str] = []
    for directory, subdirs, files in source.walk(on_error=_raise if factory else None):
        kept = []
        for entry in subdirs:
            folder = directory / entry
            if factory and entry.startswith("."):
                continue
            if folder.is_junction() or is_factory_guidance(folder, SKILL_FILE):
                left_out.append(folder.relative_to(source).as_posix())
                continue
            kept.append(entry)
        subdirs[:] = kept
        for entry in files:
            child = directory / entry
            if (factory and entry.startswith(".")) or (not document and directory == source and entry == SKILL_FILE):
                continue
            if child.is_symlink() or not child.is_file() or not child.resolve().is_relative_to(root):
                left_out.append(child.relative_to(source).as_posix())
                continue
            size += child.stat().st_size
            if size > _MAX_SKILL_BYTES:
                raise SnapshotTooLarge(f"Skill {name!r} is too large to include in a coding task")
            output = destination / child.relative_to(source)
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(child, output)
            output.chmod(stat.S_IMODE(output.stat().st_mode) | stat.S_IWUSR)
    return _Copied(size=size, left_out=sorted(left_out))


def _clear(*, path: Path) -> None:
    """Remove what a winner's copy holds at ``path``, where the bundle puts a file or folder of its own."""
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def _failed_read_of(*, error: OSError, candidates: Sequence[LayerCandidate]) -> LayerCandidate | None:
    """The skill above the built-in in ``candidates`` whose own folder ``error`` failed to read, which is that
    skill's to fix. None for every other failure, which stays the server's: a write into Cowork's own snapshot, one
    that names no path, and the server's own trouble (``_SERVERS_OWN_ERRNOS``)."""
    if error.errno in _SERVERS_OWN_ERRNOS or not isinstance(error.filename, str):
        return None
    failed = Path(error.filename)
    return next((
        candidate for candidate in candidates
        if candidate.layer != "built_in" and failed.is_relative_to(candidate.folder)
    ), None)


def _snapshot_name(preferred_name: str, identity: str, used_names: set[str]) -> str:
    base = normalize_name(preferred_name) or f"skill-{hashlib.sha256(identity.encode()).hexdigest()[:8]}"
    slug = base
    suffix = 2
    while slug.casefold() in used_names:
        slug = f"{base}-{suffix}"
        suffix += 1
    used_names.add(slug.casefold())
    return slug


def _summary(*, items: list[ResolvedSkill]) -> str | None:
    if not items:
        return None
    skill_count = sum(item.kind == "skill" for item in items)
    # A team source's item names its source and is pinned to its revision; a managed winner files under the team's
    # origin with neither (``_RESOLVED_ORIGINS``).
    team_count = sum(item.origin == "team" and item.source_id is not None for item in items)
    result = f"{skill_count} skill{'s' if skill_count != 1 else ''}"
    if team_count:
        result += f" · {team_count} team item{'s' if team_count != 1 else ''} version-pinned"
    return result


def _marked_snapshot(directory: Path) -> bool:
    try:
        return factory_document(directory / "SKILL.md")
    except FileNotFoundError:
        return False
    except (OSError, UnicodeError):
        return True


class SkillRuntimeResolver:
    """Resolve project and organisation skills into an immutable agent bundle."""

    def __init__(self, library: SkillLibraryService) -> None:
        self.library = library
        self.snapshots = library.root / SNAPSHOTS_FOLDER
        self.snapshots.mkdir(parents=True, exist_ok=True)

    def resolve(
        self,
        session_id: str,
        project: CodeProject | None,
        code_skills: CodeSkillService | None = None,
        *,
        factory_skill_names: tuple[str, ...] = (),
        factory_layers: SkillLayers = SkillLayers(),
    ) -> SkillResolution:
        """Write the session's snapshot and answer what it holds. Each of ``factory_skill_names`` resolves through
        ``factory_layers`` (``cowork.coding.skill_layers``), and the snapshot then also holds the bundle's list."""
        target = self.snapshots / session_id
        staging = self.snapshots / f".{session_id}.next"
        _remove_folder(path=staging, strict=False)
        _remove_folder(path=target, strict=False)
        staging.mkdir(parents=True)

        items: list[ResolvedSkill] = []
        instruction_sections: list[str] = []
        instruction_bytes = 0
        used_names: set[str] = set()
        try:
            bundled: list[BundledSkill] = []
            for slug in factory_skill_names:
                skill, item = self._bundle_factory_skill(
                    slug=slug, staging=staging, used_names=used_names, layers=factory_layers,
                )
                bundled.append(skill)
                items.append(item)
            if factory_skill_names:
                (staging / BUNDLE_FILE).write_text(SkillBundle(skills=bundled).model_dump_json(), encoding="utf-8")

            if project:
                for binding in project.skill_sources:
                    try:
                        source, cache = self.library.cache_for(binding.source_id)
                    except (KeyError, WorkspaceError) as error:
                        if not factory_skill_names:
                            raise
                        # A Factory task's layers leave out a source whose record or clone is gone
                        # (``launches.team_layer_sources``), so its names fall to the next layer, and its other
                        # items stay out of the task with it.
                        logger.warning(
                            "A team skill source switched on for the Project is unavailable, so it stays out",
                            extra={"event": "factory_team_source_unavailable", "source_id": binding.source_id,
                                   "error_class": type(error).__name__},
                        )
                        continue
                    selected = set(binding.enabled_paths)
                    for spec in discover_guidance_items(cache):
                        if spec.path not in selected:
                            continue
                        source_file = cache / spec.path
                        content = ""
                        item_id = f"{source.id}:{spec.path}"
                        if spec.kind == "skill":
                            # A team's skill can have the same name as a Factory skill.
                            # Only its declared built-in origin makes it a Factory copy.
                            if factory_skill_names or is_factory_guidance(cache, spec.path):
                                continue
                            snapshot = self._copy_skill(
                                source=source_file.parent, target_root=staging, preferred_name=spec.name,
                                identity=item_id, used_names=used_names,
                            )
                            digest = self._content_hash(path=snapshot)
                        else:
                            content = read_guidance_text(cache, spec.path, limit=GUIDANCE_MAX_BYTES)
                            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
                        items.append(
                            ResolvedSkill(
                                id=item_id,
                                kind=spec.kind,
                                name=spec.name,
                                description=spec.description,
                                origin="team",
                                source_id=source.id,
                                source_name=source.name,
                                source_path=spec.path,
                                version=source.applied_revision,
                                content_hash=digest,
                            )
                        )
                        if content:
                            section = (
                                f"## {spec.kind.title()}: {spec.name}\n"
                                f"Source: {source.name}@{source.applied_revision[:12]} · {spec.path}\n{content}"
                            )
                            section_bytes = len(section.encode("utf-8"))
                            if instruction_bytes + section_bytes > _MAX_INSTRUCTION_BYTES:
                                raise ValueError("The selected shared instructions are too large for one coding task")
                            instruction_sections.append(section)
                            instruction_bytes += section_bytes

            if code_skills:
                code_skills.ensure_builtin_skills()
                project_keys = {project.id, project.name} if project else set()
                builtin_names = code_skills.builtin_skill_names()
                for skill in code_skills.list_skills():
                    if not skill.enabled or is_factory_skill(skill.metadata):
                        continue
                    if skill.projects and not project_keys.intersection(skill.projects):
                        continue
                    key = skill.name.casefold()
                    if key in used_names:
                        continue
                    source_dir = code_skills.root / skill.name
                    item_id = f"personal:{skill.name}"
                    origin = "built_in" if skill.name in builtin_names else "personal"
                    snapshot = self._copy_skill(
                        source=source_dir, target_root=staging, preferred_name=skill.name, identity=item_id,
                        used_names=used_names,
                    )
                    items.append(
                        ResolvedSkill(
                            id=item_id,
                            kind="skill",
                            name=skill.display_name,
                            description=skill.description,
                            origin=origin,
                            source_name="MindsHub" if origin == "built_in" else "Yours",
                            source_path=skill.name,
                            version=skill.updated_at.isoformat() if skill.updated_at else None,
                            content_hash=self._content_hash(path=snapshot),
                        )
                    )

            staging.rename(target)
        except Exception:
            _remove_folder(path=staging, strict=False)
            _remove_folder(path=target, strict=False)
            raise

        instructions = ""
        if instruction_sections:
            instructions = "\n\n".join([
                "# MindsHub shared engineering guidance",
                "These project-selected items are pinned to the task's creation-time revisions.",
                *instruction_sections,
            ])
        roots = [str(target)] if any(item.kind == "skill" for item in items) else []
        return SkillResolution(
            items=items, roots=roots, developer_instructions=instructions, summary=_summary(items=items),
        )

    def session_view(self, session: CodingSession) -> CodingSession:
        """Filter marked copies recorded in a task before Factory skill isolation."""
        if not session.skill_roots or not session.resolved_skills:
            return session
        names: set[str] = set()
        visible = []
        for item in session.resolved_skills:
            if item.kind == "skill":
                preferred = item.name if item.origin == "team" or item.factory_snapshot else item.source_path
                slug = _snapshot_name(preferred, item.id, names)
                if not item.factory_snapshot and _marked_snapshot(self.snapshots / session.id / slug):
                    continue
            visible.append(item)
        if len(visible) == len(session.resolved_skills):
            return session
        previous = _summary(items=session.resolved_skills)
        summary = session.guidance_summary or ""
        if previous and summary.endswith(previous):
            playbook = summary.removesuffix(previous).removesuffix(" · ")
            summary = " · ".join(part for part in (playbook, _summary(items=visible)) if part)
        return session.model_copy(update={"resolved_skills": visible, "guidance_summary": summary or None})

    def clone(self, source_session_id: str, target_session_id: str) -> list[str]:
        source = self.snapshots / source_session_id
        target = self.snapshots / target_session_id
        if not source.is_dir():
            return []
        shutil.copytree(source, target)
        return [str(target)]

    def cleanup(self, session_id: str) -> None:
        _remove_folder(path=self.snapshots / session_id, strict=False)

    def factory_bundle(self, session_id: str) -> SkillBundle:
        """The bundle's list in the session's snapshot. Raises ``FileNotFoundError`` when it holds none
        (``read_bundle``)."""
        return read_bundle(snapshot=self.snapshots / session_id)

    def _bundle_factory_skill(
        self, *, slug: str, staging: Path, used_names: set[str], layers: SkillLayers,
    ) -> tuple[BundledSkill, ResolvedSkill]:
        """Copy the winner of ``slug``'s layers into ``staging``, with the team skill and the built-in it replaced
        beside it, and write the copy's ``SKILL.md`` (``bundled_skill_markdown``). The winner's own folder is only
        read. Raises ``SkillUnavailable`` for a skill above the built-in that holds ``slug`` but can't be read
        (``layer_candidates``), for a winner above the built-in that is past the 8 MB limit per skill or can't be
        adapted, for the team's skill a winner replaced that is past its own 8 MB, and for a skill above the built-in
        whose own folder fails a read while it is copied. Any other failure, such as a write into the snapshot or a
        full disk, raises as it comes, since it is Cowork's own."""
        built_in = shipped_candidate(name=slug, folder=BUILTIN_SKILLS_DIR / slug)
        # Each layer's reader refuses its own skill that can't be read, so an error it raises, such as the server
        # running out of files, stays the server's error, as the shipped package's does.
        winner, *below = layer_candidates(name=slug, layers=layers, built_in=built_in)
        try:
            return self._bundle_winner(
                slug=slug, staging=staging, used_names=used_names, winner=winner, below=below,
                shipped=built_in.document,
            )
        except (SnapshotTooLarge, SkillFrontmatterError, UnicodeError) as error:
            if winner.layer == "built_in":
                raise
            raise winner.unavailable(name=slug) from error
        except OSError as error:
            failed = _failed_read_of(error=error, candidates=[winner, *below])
            if failed is None:
                raise
            raise failed.unavailable(name=slug) from error

    def _bundle_winner(
        self, *, slug: str, staging: Path, used_names: set[str], winner: LayerCandidate,
        below: Sequence[LayerCandidate], shipped: bytes,
    ) -> tuple[BundledSkill, ResolvedSkill]:
        identity = f"factory:{slug}"
        snapshot = staging / _snapshot_name(slug, identity, used_names)
        copied = _copy_folder(source=winner.folder, destination=snapshot, name=slug, factory=True)
        # The bundle writes the copy's SKILL.md itself below, so a linked one the copy left out is no file it misses.
        left_out = [path for path in copied.left_out if path != SKILL_FILE]
        if winner.layer == "yours":
            # Anton's usage counters, which the store writes beside the skill, are no file of the skill's.
            (snapshot / BUILTIN_RUNTIME_SIDECAR).unlink(missing_ok=True)
        if winner.layer != "built_in":
            # The bundle's files and folders win at their paths over anything of the winner's there.
            if not (snapshot / REPLACED_FOLDER).is_dir():
                _clear(path=snapshot / REPLACED_FOLDER)
                (snapshot / REPLACED_FOLDER).mkdir()
            replaced = {REPLACED_BUILT_IN: shipped}
            team = next((layer for layer in below if layer.layer == "team"), None)
            if team is not None:
                # The team's skill travels whole, so the paths its SKILL.md names reach the agent too. It is a skill of
                # its own, so its SKILL.md and its other files count toward its own 8 MB, and a refusal names it.
                replaced[REPLACED_TEAM] = team.document
                _clear(path=snapshot / REPLACED_TEAM_FOLDER)
                try:
                    team_copy = _copy_folder(
                        source=team.folder, destination=snapshot / REPLACED_TEAM_FOLDER, name=slug, factory=True,
                        size=len(team.document), document=False,
                    )
                except SnapshotTooLarge as error:
                    raise team.unavailable(name=slug) from error
                left_out = [*left_out, *(f"{REPLACED_TEAM_FOLDER}/{path}" for path in team_copy.left_out)]
            for relative, content in replaced.items():
                _clear(path=snapshot / relative)
                (snapshot / relative).write_bytes(content)
        document = snapshot / SKILL_FILE
        # From the text the layer's reader parsed, which a linked ``SKILL.md`` reaches though the copy leaves it out.
        adapted = bundled_skill_markdown(name=slug, winner=winner, below=below).encode("utf-8")
        if not document.is_file() or document.read_bytes() != adapted:
            document.write_bytes(adapted)
        digest = self._content_hash(path=snapshot, limit=_MAX_BUNDLED_FOLDER_BYTES)
        version = winner.version or digest
        if winner.layer == "managed" and winner.version is not None:
            # An operator's edit can keep the shipped ``metadata.version``, so the digest tells two edits apart.
            version = f"{winner.version}+{digest[:12]}"
        source_name = winner.source_name
        source_id = winner.team_source.source_id if winner.team_source is not None else None
        bundled = BundledSkill(
            name=slug, layer=winner.layer, source_name=source_name, source_id=source_id, version=version,
            replaced=[layer.layer for layer in below],
            skipped_files=sorted([*left_out, *plugin_files(folder=snapshot).skipped]), content_hash=digest,
        )
        item = ResolvedSkill(
            id=identity, kind="skill", name=slug, description=winner.description,
            origin=_RESOLVED_ORIGINS[winner.layer], source_id=source_id, source_name=source_name, source_path=slug,
            version=bundled.version, content_hash=digest,
        )
        return bundled, item

    def _copy_skill(
        self, *, source: Path, target_root: Path, preferred_name: str, identity: str, used_names: set[str],
    ) -> Path:
        """Copy a Code task's skill folder into ``target_root`` under a name of its own (``_copy_folder``)."""
        destination = target_root / _snapshot_name(preferred_name, identity, used_names)
        _copy_folder(source=source, destination=destination, name=preferred_name, factory=False)
        return destination

    @staticmethod
    def _content_hash(*, path: Path, limit: int = _MAX_SKILL_BYTES) -> str:
        """The hash of the file or folder at ``path``, whose files hold at most ``limit`` bytes. Raises
        ``SnapshotTooLarge`` past it."""
        digest = hashlib.sha256()
        total = 0
        if path.is_file():
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(64 * 1024), b""):
                    total += len(chunk)
                    if total > limit:
                        raise SnapshotTooLarge(f"Skill {path.name!r} is too large to include in a coding task")
                    digest.update(chunk)
            return digest.hexdigest()
        root = path.resolve()
        for child in sorted(path.rglob("*")):
            if child.is_symlink() or not child.is_file():
                continue
            resolved = child.resolve()
            if not resolved.is_relative_to(root):
                continue
            digest.update(child.relative_to(path).as_posix().encode())
            with child.open("rb") as stream:
                for chunk in iter(lambda: stream.read(64 * 1024), b""):
                    total += len(chunk)
                    if total > limit:
                        raise SnapshotTooLarge(f"Skill {path.name!r} is too large to include in a coding task")
                    digest.update(chunk)
        return digest.hexdigest()
