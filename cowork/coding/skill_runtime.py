from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

from anton.core.tools.skill_format import normalize_name, parse_skill_dir

from cowork.coding.contracts import CodingSession, ResolvedSkill
from cowork.coding.guidance_items import discover_guidance_items, factory_document, is_factory_guidance, read_guidance_text
from cowork.coding.project_models import CodeProject
from cowork.coding.skill_library import SkillLibraryService
from cowork.coding.skill_models import SkillResolution
from cowork.factory.contract import GUIDANCE_MAX_BYTES
from cowork.models.skill import is_factory_skill
from cowork.services.skills import BUILTIN_SKILLS_DIR, CodeSkillService

_MAX_SNAPSHOT_BYTES = 8 * 1024 * 1024
_MAX_INSTRUCTION_BYTES = 120_000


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
        self.snapshots = library.root / "snapshots"
        self.snapshots.mkdir(parents=True, exist_ok=True)

    def resolve(
        self,
        session_id: str,
        project: CodeProject | None,
        code_skills: CodeSkillService | None = None,
        *,
        factory_skill_names: tuple[str, ...] = (),
    ) -> SkillResolution:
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
            for slug in factory_skill_names:
                identity = f"factory:{slug}"
                snapshot = self._copy_skill(BUILTIN_SKILLS_DIR / slug, staging, slug, identity, used_names)
                skill = parse_skill_dir(snapshot)
                if skill is None or skill.name != slug or not skill.metadata.get("version"):
                    raise ValueError(f"Invalid packaged Factory skill: {slug}")
                items.append(ResolvedSkill(
                    id=identity, kind="skill", name=slug, description=skill.description, origin="built_in",
                    source_name="MindsHub", source_path=slug, version=skill.metadata["version"],
                    content_hash=self._content_hash(snapshot),
                ))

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
                    raise ValueError(f"Skill {preferred_name!r} is too large to include in a coding task")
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
                        raise ValueError(f"Skill {path.name!r} is too large to include in a coding task")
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
                        raise ValueError(f"Skill {path.name!r} is too large to include in a coding task")
                    digest.update(chunk)
        return digest.hexdigest()
