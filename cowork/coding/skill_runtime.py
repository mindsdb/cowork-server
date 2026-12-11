from __future__ import annotations

import hashlib
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from anton.core.tools.skill_format import normalize_name

from cowork.coding.contracts import CodingSession, ResolvedSkill
from cowork.coding.guidance_items import discover_guidance_items, factory_document, is_factory_guidance, read_guidance_text
from cowork.coding.project_models import CodeProject
from cowork.coding.skill_layers import (
    BUNDLE_FILE,
    REPLACED_BUILT_IN,
    REPLACED_TEAM,
    BundledSkill,
    LayerCandidate,
    SkillBundle,
    SkillFrontmatterError,
    SkillLayer,
    SkillLayers,
    SkillUnavailable,
    adapt_skill_markdown,
    inherited_metadata,
    layer_candidates,
    plugin_files,
    read_bundle,
    shipped_candidate,
)
from cowork.coding.skill_library import SKILL_LIBRARY_FOLDER, SkillLibraryService
from cowork.coding.skill_models import SkillResolution
from cowork.models.skill import is_factory_skill
from cowork.services.skills import BUILTIN_RUNTIME_SIDECAR, BUILTIN_SKILLS_DIR, CodeSkillService

#: A Code store's session snapshots, under its skill library's folder (``SkillLibraryService.root``).
SNAPSHOTS_FOLDER = "snapshots"
_MAX_SNAPSHOT_BYTES = 8 * 1024 * 1024
_MAX_INSTRUCTION_BYTES = 120_000

#: The origin a Code task's skill list shows for each layer's winner. That list has no managed origin, and the
#: operator's managed skills are the organization's, as a team's are.
_RESOLVED_ORIGINS: dict[SkillLayer, Literal["team", "personal", "built_in"]] = {
    "managed": "team", "yours": "personal", "team": "team", "built_in": "built_in",
}


class SnapshotTooLarge(ValueError):
    """A skill past ``_MAX_SNAPSHOT_BYTES``, which no task's snapshot holds."""


def remove_skill_snapshot(*, coding_root: Path, session_id: str) -> None:
    """Remove a session's skill snapshot from the Code store at ``coding_root``, as
    ``SkillRuntimeResolver.cleanup`` does, without making the store's folders."""
    shutil.rmtree(coding_root / SKILL_LIBRARY_FOLDER / SNAPSHOTS_FOLDER / session_id, ignore_errors=True)


def _snapshot_name(preferred_name: str, identity: str, used_names: set[str]) -> str:
    base = normalize_name(preferred_name) or f"skill-{hashlib.sha256(identity.encode()).hexdigest()[:8]}"
    slug = base
    suffix = 2
    while slug.casefold() in used_names:
        slug = f"{base}-{suffix}"
        suffix += 1
    used_names.add(slug.casefold())
    return slug


def _summary(items: list[ResolvedSkill]) -> str | None:
    if not items:
        return None
    skill_count = sum(item.kind == "skill" for item in items)
    team_count = sum(item.origin == "team" for item in items)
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
        shutil.rmtree(staging, ignore_errors=True)
        shutil.rmtree(target, ignore_errors=True)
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
                    source, cache = self.library.cache_for(binding.source_id)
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
                            snapshot = self._copy_skill(source_file.parent, staging, spec.name, item_id, used_names)
                            digest = self._content_hash(snapshot)
                        else:
                            content = read_guidance_text(cache, spec.path, limit=48_000)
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
                    snapshot = self._copy_skill(source_dir, staging, skill.name, item_id, used_names)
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
                            content_hash=self._content_hash(snapshot),
                        )
                    )

            staging.rename(target)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            shutil.rmtree(target, ignore_errors=True)
            raise

        instructions = ""
        if instruction_sections:
            instructions = "\n\n".join([
                "# MindsHub shared engineering guidance",
                "These project-selected items are pinned to the task's creation-time revisions.",
                *instruction_sections,
            ])
        roots = [str(target)] if any(item.kind == "skill" for item in items) else []
        return SkillResolution(items=items, roots=roots, developer_instructions=instructions, summary=_summary(items))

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
        previous = _summary(session.resolved_skills)
        summary = session.guidance_summary or ""
        if previous and summary.endswith(previous):
            playbook = summary.removesuffix(previous).removesuffix(" · ")
            summary = " · ".join(part for part in (playbook, _summary(visible)) if part)
        return session.model_copy(update={"resolved_skills": visible, "guidance_summary": summary or None})

    def clone(self, source_session_id: str, target_session_id: str) -> list[str]:
        source = self.snapshots / source_session_id
        target = self.snapshots / target_session_id
        if not source.is_dir():
            return []
        shutil.copytree(source, target)
        return [str(target)]

    def cleanup(self, session_id: str) -> None:
        shutil.rmtree(self.snapshots / session_id, ignore_errors=True)

    def factory_bundle(self, session_id: str) -> SkillBundle:
        """The bundle's list in the session's snapshot. Raises ``FileNotFoundError`` when it holds none
        (``read_bundle``)."""
        return read_bundle(self.snapshots / session_id)

    def _bundle_factory_skill(
        self, *, slug: str, staging: Path, used_names: set[str], layers: SkillLayers,
    ) -> tuple[BundledSkill, ResolvedSkill]:
        """Copy the winner of ``slug``'s layers into ``staging``, with the team skill and the built-in it replaced
        beside it, and adapt the copy's ``SKILL.md``. The winner's own folder is only read. Raises
        ``SkillUnavailable`` for a winner above the built-in that is past the snapshot limit or can't be read or
        adapted."""
        built_in, shipped = shipped_candidate(name=slug, folder=BUILTIN_SKILLS_DIR / slug)
        winner, *below = layer_candidates(name=slug, layers=layers, built_in=built_in)
        try:
            return self._bundle_winner(
                slug=slug, staging=staging, used_names=used_names, winner=winner, below=below, shipped=shipped,
            )
        except (SnapshotTooLarge, SkillFrontmatterError, OSError, UnicodeError) as error:
            # The shipped package is ours, so its failure stays the server's error.
            if winner.layer == "built_in":
                raise
            raise SkillUnavailable(name=slug, layer=winner.layer) from error

    def _bundle_winner(
        self, *, slug: str, staging: Path, used_names: set[str], winner: LayerCandidate,
        below: Sequence[LayerCandidate], shipped: bytes,
    ) -> tuple[BundledSkill, ResolvedSkill]:
        identity = f"factory:{slug}"
        snapshot = self._copy_skill(winner.folder, staging, slug, identity, used_names)
        if winner.layer == "yours":
            # Anton's usage counters, which the store writes beside the skill, are no file of the skill's.
            (snapshot / BUILTIN_RUNTIME_SIDECAR).unlink(missing_ok=True)
        if winner.layer != "built_in":
            replaced = {REPLACED_BUILT_IN: shipped}
            team = next((layer for layer in below if layer.layer == "team"), None)
            if team is not None:
                replaced[REPLACED_TEAM] = (team.folder / "SKILL.md").read_bytes()
            folder = snapshot / "replaced"
            if folder.exists() and not folder.is_dir():
                # The bundle's files win at their paths, over a file of the winner's that holds the folder's name.
                folder.unlink()
            folder.mkdir(exist_ok=True)
            for relative, content in replaced.items():
                (snapshot / relative).write_bytes(content)
        document = snapshot / "SKILL.md"
        text = document.read_bytes().decode("utf-8")
        adapted = adapt_skill_markdown(
            text, inherit=inherited_metadata(winner=winner.metadata, below=[layer.metadata for layer in below]),
        )
        if adapted != text:
            document.write_bytes(adapted.encode("utf-8"))
        digest = self._content_hash(snapshot)
        source_name = winner.source_name
        bundled = BundledSkill(
            name=slug, layer=winner.layer, source_name=source_name, version=winner.version or digest,
            replaced=[layer.layer for layer in below], skipped_files=plugin_files(snapshot).skipped,
            content_hash=digest,
        )
        item = ResolvedSkill(
            id=identity, kind="skill", name=slug, description=winner.description,
            origin=_RESOLVED_ORIGINS[winner.layer],
            source_id=winner.team_source.source_id if winner.team_source is not None else None,
            source_name=source_name, source_path=slug, version=bundled.version, content_hash=digest,
        )
        return bundled, item

    def _copy_skill(
        self,
        source: Path,
        target_root: Path,
        preferred_name: str,
        identity: str,
        used_names: set[str],
    ) -> Path:
        slug = _snapshot_name(preferred_name, identity, used_names)
        destination = target_root / slug
        destination.mkdir()
        total = 0
        root = source.resolve()
        for directory, subdirs, files in source.walk():
            # Codex discovers nested SKILL.md files even inside a selected skill.
            subdirs[:] = [name for name in subdirs if not is_factory_guidance(directory / name, "SKILL.md")]
            for name in files:
                child = directory / name
                if child.is_symlink() or not child.is_file() or not child.resolve().is_relative_to(root):
                    continue
                total += child.stat().st_size
                if total > _MAX_SNAPSHOT_BYTES:
                    raise SnapshotTooLarge(f"Skill {preferred_name!r} is too large to include in a coding task")
                output = destination / child.relative_to(source)
                output.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(child, output)
        return destination

    @staticmethod
    def _content_hash(path: Path) -> str:
        digest = hashlib.sha256()
        total = 0
        if path.is_file():
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(64 * 1024), b""):
                    total += len(chunk)
                    if total > _MAX_SNAPSHOT_BYTES:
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
                    if total > _MAX_SNAPSHOT_BYTES:
                        raise SnapshotTooLarge(f"Skill {path.name!r} is too large to include in a coding task")
                    digest.update(chunk)
        return digest.hexdigest()
