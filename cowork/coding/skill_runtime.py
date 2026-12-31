from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal, NamedTuple

from anton.core.tools.skill_format import SKILL_FILE, normalize_name
from pydantic import BaseModel, Field

from cowork.coding.contracts import CodingSession, ResolvedSkill
from cowork.coding.guidance_items import discover_guidance_items, factory_document, is_factory_guidance, read_guidance_text
from cowork.coding.project_models import CodeProject
from cowork.coding.skill_layers import (
    ADAPTED_FORM,
    AGENTS_KEY,
    BUNDLE_FILE,
    BUNDLED_FOLDER_MAX_BYTES,
    EXHAUSTED_ERRNOS,
    REPLACED_BUILT_IN,
    REPLACED_FOLDER,
    REPLACED_TEAM,
    REPLACED_TEAM_FOLDER,
    SKILL_MAX_BYTES,
    BundledSkill,
    LayerCandidate,
    SkillBundle,
    SkillFrontmatterError,
    SkillLayer,
    SkillLayers,
    agent_pairs,
    bundle_leaves_out_folder,
    bundle_skips_name,
    bundled_skill_markdown,
    confirm_team_revisions,
    hash_file_header,
    inherited_layers,
    inherited_metadata,
    layer_candidates,
    managed_winner,
    plugin_files,
    read_bundle,
    shipped_candidate,
    text_layer,
)
from cowork.coding.skill_library import SkillLibraryService
from cowork.coding.skill_models import SKILL_LIBRARY_FOLDER, SNAPSHOTS_FOLDER, SkillResolution
from cowork.common.paths import (
    O_NOFOLLOW, O_NONBLOCK, PinnedDir, dir_atomic_write, dir_lstat, dir_open, dir_rename, dir_rmdir,
    dir_scandir, dir_unlink, direct_child_name, is_child_name, open_pinned_child, pinned_dir, retry_while_file_is_held,
    safe_join,
)
from cowork.factory.ask_records import Harness
from cowork.factory.contract import GUIDANCE_MAX_BYTES, PLUGIN_SKILL_NAME_PATTERN
from cowork.factory.stage_steps import (
    CUSTOMIZABLE_STAGES, KIND_STEP_KEYS, STEPS_KEY, StageStep, StepsError, StepsErrorCode, built_in_step,
    declaration_text, parse_declaration, resolve_steps,
)
from cowork.factory.starter_skills import AGENT_SKILLS, FACTORY_PLUGIN_SKILL_PREFIX, KIND_SKILLS
from cowork.factory.work_item_contracts import FlowAgent, WorkKind, flow_agents
from cowork.models.skill import is_factory_skill
from cowork.schemas.skills import AdaptedForm
from cowork.services.skill_adaptation import adapted_team_copy, team_copy_store
from cowork.services.skills import BUILTIN_RUNTIME_SIDECAR, BUILTIN_SKILLS_DIR, BUILTIN_SKILL_SLUGS, CodeSkillService

#: The 8 MB limit per skill: one skill's copy in a snapshot holds at most this many bytes. A Factory winner and the
#: team's skill it replaced count toward their own limits.
_MAX_SKILL_BYTES = SKILL_MAX_BYTES
#: The most bytes one bundled Factory skill's folder holds: the winner and the team's skill it replaced, each within
#: the 8 MB limit per skill, with room for the bundle's own ``SKILL.md`` and ``replaced/built-in.md``, which neither
#: copy counts.
_MAX_BUNDLED_FOLDER_BYTES = BUNDLED_FOLDER_MAX_BYTES
_MAX_INSTRUCTION_BYTES = 120_000
#: A failed copy with one of these is the server's own trouble, out of room, files or memory, though copying a file
#: can report it under the file's own name (``shutil``'s fast copies do), so it never blames the skill.
SERVERS_OWN_ERRNOS = EXHAUSTED_ERRNOS | {errno.ENOSPC, errno.EDQUOT}

#: The origin a Code task records for each layer's winner (``ResolvedSkill.origin``), which no desktop screen shows
#: today. That field has no managed origin, so the operator's managed skills, which are the organization's as a
#: team's are, file under the team's, with no source and no pinned version (``_summary``).
_RESOLVED_ORIGINS: dict[SkillLayer, Literal["team", "personal", "built_in"]] = {
    "managed": "team", "yours": "personal", "team": "team", "built_in": "built_in",
}


class FactorySkillNode(BaseModel):
    name: str
    layer: SkillLayer
    source_name: str
    version: str | None
    replaced: list[SkillLayer]
    requires: list[str]


class FactorySkillWarning(BaseModel):
    code: Literal["skill_disabled", "skill_depth", "skill_entry_budget", "skill_catalog_budget",
                  "skill_step_invalid", "skill_stop_reserved", "skill_stop_replaced", "skill_step_reserved",
                  "skill_steps_unused", "stage_skill_disabled"]
    name: str
    #: The skill or the step the warning is about. ``skill_stop_replaced`` gives the stop's label, for a person to read.
    parent: str | None = None
    #: Why a skill's step declaration can't be used, for ``skill_step_invalid`` alone.
    reason: StepsErrorCode | None = Field(default=None, exclude_if=lambda value: value is None)


#: The warnings that only inform. Every other one holds the start until the person confirms it.
_INFORMATIONAL_WARNINGS = frozenset({"skill_disabled", "skill_step_reserved", "skill_steps_unused"})


class FactorySkillRefusal(BaseModel):
    code: Literal["skill_missing", "skill_cycle"]
    name: str
    chain: list[str]


class FactorySkillPreview(BaseModel):
    warning_revision: str | None = None
    roots: list[str]
    skills: list[FactorySkillNode]
    warnings: list[FactorySkillWarning]
    refusal: FactorySkillRefusal | None = None


class FactorySkillGraphError(ValueError):
    def __init__(self, refusal: FactorySkillRefusal) -> None:
        self.refusal = refusal
        super().__init__(f"{refusal.code}: {' → '.join(refusal.chain)}")


@dataclass
class FactorySkillGraph:
    """The preview and the exact candidates whose documents produced its roots and edges."""

    agent_skill: str
    preview: FactorySkillPreview
    candidates: dict[str, list[LayerCandidate]]
    stage_steps: list[StageStep] | None = None


def _dependencies(value: str) -> list[str]:
    return list(dict.fromkeys(text for part in value.split(",") if (text := part.strip())))


class SkillReader:
    """The skills of one set of layers by name, each read once, for every graph and stage read through it."""

    def __init__(self, layers: SkillLayers) -> None:
        self.layers = layers
        self.candidates: dict[str, list[LayerCandidate]] = {}
        #: The names a layer holds but has switched off.
        self.disabled: set[str] = set()
        for source in layers.team:
            self.disabled.update(Path(path).parent.name for path in source.available_paths - source.enabled_paths
                                 if Path(path).name == SKILL_FILE)
        self._disabled_team_names: Callable[[], frozenset[str]] | None = layers.disabled_team_names

    def lookup(self, name: str) -> list[LayerCandidate]:
        """Every layer's skill of ``name``, highest first, or none."""
        if name not in self.candidates:
            # A metadata reference is an untrusted slug, never a path to join to a library root.
            if not re.fullmatch(PLUGIN_SKILL_NAME_PATTERN, name):
                self.candidates[name] = []
            else:
                packaged = None
                # The set's own slug names the folder, not the caller's equal string: a path built from Cowork's
                # constant can't carry a request's value, while CodeQL counts no membership test as a check.
                slug = next((known for known in BUILTIN_SKILL_SLUGS if known == name), None)
                if slug is not None:
                    try:
                        packaged = shipped_candidate(name=slug, folder=BUILTIN_SKILLS_DIR / slug)
                    except ValueError as error:
                        if not isinstance(error.__cause__, FileNotFoundError):
                            raise
                self.candidates[name] = layer_candidates(
                    name=name, layers=self.layers, built_in=packaged, disabled=self.disabled,
                )
        return self.candidates[name]

    def metadata(self, name: str) -> dict[str, str]:
        """The winner's metadata with what it inherits (``inherited_metadata``), empty when no layer holds ``name``."""
        matches = self.lookup(name)
        if not matches:
            return {}
        winner, *below = matches
        sources = inherited_layers(winner=winner, below=below)
        return dict(winner.metadata) | inherited_metadata(
            winner=winner.metadata, below=[candidate.metadata for candidate in sources],
        )

    def without_mine(self, name: str) -> "SkillReader":
        """The same skills with the person's own version of ``name`` left out."""
        below = SkillReader(self.layers)
        below.candidates = dict(self.candidates)
        below.disabled = self.disabled
        below.candidates[name] = [candidate for candidate in self.lookup(name) if candidate.layer != "yours"]
        return below

    def is_disabled(self, name: str) -> bool:
        """Whether a missing ``name`` is switched off rather than gone."""
        if name not in self.disabled and self._disabled_team_names is not None:
            self.disabled.update(self._disabled_team_names())
            self._disabled_team_names = None
        return name in self.disabled


class Declared(NamedTuple):
    """A step declaration and the skill that holds it."""

    skill: str
    declaration: str


@dataclass(frozen=True)
class StageSkills:
    """The skill one stage of a kind runs, and the declaration its steps come from."""

    agent: str
    #: The skill that declares the steps: the kind's where it holds the stage's key, and otherwise ``agent``.
    steps_skill: str
    declaration: str
    #: The stage runs the operator's managed skill, which declares steps, by Factory's default or because the kind picks
    #: it without the person's version, so that version runs no other skill there.
    skill_locked: bool
    #: ``agent`` is a managed skill that declares steps, so no lower layer's kind replaces them.
    steps_locked: bool
    #: The kind's skill declares the steps. A kind of one stage can share its skill's name with that stage.
    steps_from_kind: bool = False
    #: The person wrote the text ``agent`` gives: their own skill or their full copy of a built-in, never a thin version,
    #: which adds to the text below it, nor a skill someone shared with them.
    own_text: bool = False
    #: What the kind's key replaces, or would replace: the declaration of the stage's skill, and the key in each lower
    #: layer's version of the kind.
    replaces: tuple[Declared, ...] = ()

    @property
    def edits_steps(self) -> bool:
        """Whether the declaration can rename and remove Factory's work steps."""
        return self.steps_from_kind and self.own_text


def _own_text(*, reader: SkillReader, name: str) -> bool:
    return any(
        winner.layer == "yours" and not winner.shared_with_user and winner.metadata.get(ADAPTED_FORM) != AdaptedForm.THIN
        for winner in reader.lookup(name)[:1]
    )


def _managed_steps(*, name: str, layers: SkillLayers) -> bool:
    managed = managed_winner(name=name, layers=layers) if layers.managed is not None else None
    return managed is not None and bool(declaration_text(managed.metadata.get(STEPS_KEY, "")))


def _picked(*, reader: SkillReader, kind: str, flow_agent: FlowAgent) -> str:
    """The skill the kind's skill picks for the stage, or Factory's own."""
    return agent_pairs(reader.metadata(kind).get(AGENTS_KEY, "")).get(
        flow_agent.replace("_", "-"), AGENT_SKILLS[flow_agent])


def stage_skills(*, reader: SkillReader, work_kind: WorkKind | None, flow_agent: FlowAgent) -> StageSkills:
    """What ``flow_agent`` runs on ``work_kind``. The kind's skill picks the stage's skill (``cowork.agents``) and can
    replace its steps (``KIND_STEP_KEYS``), for that kind alone. A managed skill's steps can hold stops the operator
    added, so only a managed kind's skill changes them, and the person's version of the kind can't pick its way out of
    such a skill."""
    default = AGENT_SKILLS[flow_agent]
    key = KIND_STEP_KEYS.get(flow_agent)
    if work_kind is None or flow_agent in ("coordinator", "sub_session"):
        return StageSkills(agent=default, steps_skill=default, declaration=reader.metadata(default).get(STEPS_KEY, ""),
                           skill_locked=False, steps_locked=False)
    kind = KIND_SKILLS[work_kind]
    metadata = reader.metadata(kind)
    matches = reader.lookup(kind)
    held = key is not None and not any(match.layer == "managed" for match in matches[:1])
    given = (default, _picked(reader=reader.without_mine(kind), kind=kind, flow_agent=flow_agent)) if held else ()
    fixed = next((name for name in given if _managed_steps(name=name, layers=reader.layers)), None)
    agent = fixed or _picked(reader=reader, kind=kind, flow_agent=flow_agent)
    steps_locked = held and _managed_steps(name=agent, layers=reader.layers)
    own_text = _own_text(reader=reader, name=agent)
    declared = reader.metadata(agent).get(STEPS_KEY, "")
    replaces = () if key is None else (Declared(skill=agent, declaration=declared), *(
        Declared(skill=kind, declaration=layer.metadata[key])
        for layer in (inherited_layers(winner=matches[0], below=matches[1:]) if matches else ())
        if key in layer.metadata
    ))
    if key is not None and key in metadata and not steps_locked:
        return StageSkills(agent=agent, steps_skill=kind, declaration=metadata[key], skill_locked=fixed is not None,
                           steps_locked=False, steps_from_kind=True, own_text=own_text, replaces=replaces)
    return StageSkills(agent=agent, steps_skill=agent, declaration=declared, skill_locked=fixed is not None,
                       steps_locked=steps_locked, own_text=own_text, replaces=replaces)


def declared_stops(declaration: str) -> list[StageStep]:
    """The stops of a skill's own in ``declaration``. Raises ``StepsError``."""
    return [step for step in parse_declaration(declaration)
            if step.label is not None and step.kind == "stop" and built_in_step(step.id) is None]


def covers_stop(*, stop: StageStep, steps: Sequence[StageStep]) -> bool:
    """Whether ``steps`` has the stop: a step of its id, also one its author turned into a work step, or another stop
    of its label, as a person gets who adds it back by its name."""
    label = (stop.label or "").casefold()
    return any(step.id == stop.id or step.kind == "stop" and (step.label or "").casefold() == label for step in steps)


def _replaced_stops(*, stage: StageSkills) -> list[FactorySkillWarning]:
    """The stops that go missing because the kind's key replaces the declaration that has them. A stop the key names,
    ``(removed)`` included, is left out on purpose. A declaration that can't be read could hold a stop as well."""
    if not stage.steps_from_kind:
        return []
    try:
        named = parse_declaration(stage.declaration)
    except StepsError:
        return []  # ``skill_step_invalid`` holds the start for the key itself.
    warnings: dict[tuple[str, str | None], FactorySkillWarning] = {}
    for skill, declaration in stage.replaces:
        try:
            missing = [stop for stop in declared_stops(declaration) if not covers_stop(stop=stop, steps=named)]
        except StepsError as error:
            warnings[skill, None] = FactorySkillWarning(code="skill_step_invalid", name=skill, reason=error.code)
            continue
        for stop in missing:
            warnings[skill, stop.label] = FactorySkillWarning(code="skill_stop_replaced", name=skill, parent=stop.label)
    return list(warnings.values())


def _unused_steps(*, reader: SkillReader, roots: Sequence[str], work_kind: WorkKind | None, flow_agent: FlowAgent,
                  stage: StageSkills) -> list[FactorySkillWarning]:
    """The step declarations of the kind's skill and the stage's that no agent of the kind reads."""
    warnings: list[FactorySkillWarning] = []
    flow = flow_agents(work_kind)
    for name in roots:
        metadata = reader.metadata(name)
        is_kind = work_kind is not None and name == KIND_SKILLS[work_kind]
        # Only the role skill of a stage that takes a declaration has its steps read.
        if (name != stage.agent or flow_agent not in CUSTOMIZABLE_STAGES) and declaration_text(metadata.get(STEPS_KEY, "")):
            warnings.append(FactorySkillWarning(code="skill_steps_unused", name=name))
        read = {KIND_STEP_KEYS[agent] for agent in flow if agent in KIND_STEP_KEYS} if is_kind else set()
        if is_kind and stage.steps_locked:
            read.discard(KIND_STEP_KEYS[flow_agent])
        warnings.extend(
            FactorySkillWarning(code="skill_steps_unused", name=name, parent=key.removeprefix(f"{STEPS_KEY}."))
            for key in sorted(metadata) if key.startswith(f"{STEPS_KEY}.") and key not in read
        )
    return warnings


def _walk_skills(
    roots: list[str], nodes: dict[str, FactorySkillNode],
) -> tuple[list[str], FactorySkillRefusal | None]:
    """Walk the selected graph depth first. Only a repeated node on the active path forms a cycle."""
    visited: set[str] = set()
    ordered: list[str] = []
    for root in roots:
        if root not in nodes or root in visited:
            continue
        path: dict[str, int] = {root: 0}
        stack: list[tuple[str, Iterator[str]]] = [(root, iter(nodes[root].requires))]
        ordered.append(root)
        while stack:
            parent, edges = stack[-1]
            child = next(edges, None)
            if child is None:
                stack.pop()
                del path[parent]
                visited.add(parent)
            elif child in path:
                cycle = [*list(path)[path[child]:], child]
                return ordered, FactorySkillRefusal(code="skill_cycle", name=child, chain=cycle)
            elif child in nodes and child not in visited:
                path[child] = len(path)
                ordered.append(child)
                stack.append((child, iter(nodes[child].requires)))
    return ordered, None


def resolve_factory_graph(
    *, work_kind: WorkKind | None, flow_agent: FlowAgent, harness: Harness, layers: SkillLayers,
) -> FactorySkillGraph:
    """Read a launch or Settings preview without writing a session, snapshot, or library skill."""
    reader = SkillReader(layers)
    nodes: dict[str, FactorySkillNode] = {}
    descriptions: dict[str, str] = {}

    def read(name: str) -> None:
        if name in nodes:
            return
        matches = reader.lookup(name)
        if not matches:
            return
        winner, *below = matches
        sources = inherited_layers(winner=winner, below=below)
        descriptions[name] = text_layer(winner=winner, below=below).description or next((source.description for source in sources if source.description.strip()), "")
        nodes[name] = FactorySkillNode(
            name=name, layer=winner.layer, source_name=winner.source_name, version=winner.version,
            replaced=[candidate.layer for candidate in below], requires=_dependencies(reader.metadata(name).get("cowork.requires", "")),
        )

    roots: list[str] = []
    stage = stage_skills(reader=reader, work_kind=work_kind, flow_agent=flow_agent)
    agent = stage.agent
    if work_kind is not None and flow_agent not in ("coordinator", "sub_session"):
        kind = KIND_SKILLS[work_kind]
        read(kind)
        roots.append(kind)
    if agent not in roots:
        roots.append(agent)

    # Find the shortest route from either root first. A helper first encountered beyond the cap can
    # still be in range down another branch. The DFS below then orders exactly the admitted skills.
    queue = deque((root,) for root in roots)
    scheduled = set(roots)
    excluded: dict[str, FactorySkillWarning] = {}
    warnings: list[FactorySkillWarning] = []
    refusal: FactorySkillRefusal | None = None
    while queue:
        chain = queue.popleft()
        name = chain[-1]
        read(name)
        if name not in nodes:
            if reader.is_disabled(name):
                # Without the stage's own skill the agent would run with none of its stops, so the start waits.
                code = "stage_skill_disabled" if name == agent else "skill_disabled"
                warnings.append(FactorySkillWarning(code=code, name=name, parent=chain[-2] if len(chain) > 1 else None))
            elif refusal is None:
                refusal = FactorySkillRefusal(code="skill_missing", name=name, chain=list(chain))
            continue
        for child in nodes[name].requires:
            if len(chain) == 5:
                excluded.setdefault(child, FactorySkillWarning(code="skill_depth", name=child, parent=chain[0]))
            elif child not in scheduled:
                scheduled.add(child)
                queue.append((*chain, child))
    warnings.extend(warning for child, warning in excluded.items() if child not in scheduled)
    ordered, cycle = _walk_skills([agent, *roots], nodes)
    names = list(dict.fromkeys([*(root for root in roots if root in nodes), *ordered, *nodes]))
    # Count the actual names Cowork gives this harness and their descriptions, one catalog entry per line.
    if harness in ("claude_code", "codex_tab", "codex_engine"):
        listing: list[str] = []
        for name in names:
            prefix = FACTORY_PLUGIN_SKILL_PREFIX if harness == "claude_code" else ""
            entry = f"{prefix}{name}: {descriptions[name]}"
            listing.append(entry)
            if len(entry) > 1536:
                warnings.append(FactorySkillWarning(code="skill_entry_budget", name=name))
        budget = 4000 if harness == "claude_code" else 8000
        if len("\n".join(listing)) > budget:
            warnings.append(FactorySkillWarning(code="skill_catalog_budget", name=agent))
    try:
        stage_steps, reserved = resolve_steps(
            declaration=stage.declaration, flow_agent=flow_agent, work_kind=work_kind, edits=stage.edits_steps,
            from_kind=stage.steps_from_kind,
        )
    except StepsError as error:
        stage_steps = None
        warnings.append(FactorySkillWarning(code="skill_step_invalid", name=stage.steps_skill, reason=error.code))
    else:
        warnings.extend(
            FactorySkillWarning(code="skill_stop_reserved" if step.kind == "stop" else "skill_step_reserved",
                                name=stage.steps_skill, parent=step.id)
            for step in reserved
        )
    warnings.extend(_replaced_stops(stage=stage))
    warnings.extend(_unused_steps(reader=reader, roots=roots, work_kind=work_kind, flow_agent=flow_agent, stage=stage))
    # A declaration that can't be used leaves only Factory's own steps, a reserved id leaves its entry out, and a kind's
    # key leaves out what it doesn't repeat. Each can drop a stop where the skill's author asked for a person, so the
    # start waits until a person confirms the warning, in Auto too.
    actionable = sorted((warning.code, warning.name, warning.parent or "", warning.reason or "") for warning in warnings
                        if warning.code not in _INFORMATIONAL_WARNINGS)
    warning_revision = hashlib.sha256(json.dumps(actionable).encode()).hexdigest() if actionable else None
    preview = FactorySkillPreview(warning_revision=warning_revision, roots=roots, skills=[nodes[name] for name in names], warnings=warnings,
                                  refusal=refusal or cycle)
    return FactorySkillGraph(agent_skill=agent, preview=preview, candidates=reader.candidates, stage_steps=stage_steps)


class SnapshotTooLarge(ValueError):
    """A skill past the 8 MB limit per skill (``_MAX_SKILL_BYTES``)."""


def _snapshot_directory(root: Path, name: str) -> Path:
    """Accept legacy session names as single directory entries. A link cannot stand in for a session."""
    child = os.path.basename(name)
    if child != name or not is_child_name(child):
        raise ValueError("A skill snapshot must name one direct child")
    path = safe_join(root, child)
    if (root.is_symlink() or root.is_junction() or path != root.resolve() / child
            or path.is_symlink() or path.is_junction()):
        raise ValueError("A skill snapshot must be a directory under the snapshot root")
    return path


def remove_skill_snapshot(*, coding_root: Path, session_id: str, factory_only: bool = False) -> None:
    """Remove one direct child of this Code store's snapshots, including names from older builds."""
    name = os.path.basename(session_id)
    if name != session_id or not is_child_name(name):
        raise ValueError("A skill snapshot must name one direct child")
    with suppress(FileNotFoundError), pinned_dir(coding_root, nofollow_base=True) as store:
        with _snapshot_subdir(store, SKILL_LIBRARY_FOLDER) as library, _snapshot_subdir(library, SNAPSHOTS_FOLDER) as snapshots:
            # The check above, in the containment form path analysis recognizes, beside the lstat and removal it guards.
            name = direct_child_name(snapshots, name, "A skill snapshot must name one direct child")
            _remove_pinned_snapshot(snapshots, name, factory_only=factory_only)


def _remove_pinned_snapshot(parent: PinnedDir, name: str, *, factory_only: bool) -> None:
    before = dir_lstat(parent, name)
    marker = None

    def remove() -> None:
        nonlocal marker
        with suppress(FileNotFoundError):
            if not os.path.samestat(before, dir_lstat(parent, name)):
                return
            with _snapshot_subdir(parent, name, before=before) as snapshot:
                if factory_only and marker is None:
                    found = dir_lstat(snapshot, BUNDLE_FILE)
                    if not stat.S_ISREG(found.st_mode) or getattr(found, "st_reparse_tag", 0):
                        return
                    marker = found
                _empty_snapshot(snapshot, marker=marker)
            _remove_snapshot_entry(parent, name, before)

    # Keep the original directory and marker identities if a held file or the final rmdir needs a retry.
    retry_while_file_is_held(operation=remove)


@contextmanager
def _snapshot_subdir(parent: PinnedDir, name: str, *, before: os.stat_result | None = None) -> Iterator[PinnedDir]:
    if before is None:
        before = dir_lstat(parent, name)
    if not stat.S_ISDIR(before.st_mode) or getattr(before, "st_reparse_tag", 0):
        raise ValueError("A snapshot directory must be a real directory under the skill store")
    with closing(open_pinned_child(parent, name)) as child:
        if not os.path.samestat(before, dir_lstat(child, ".")):
            raise OSError(errno.EAGAIN, "A snapshot directory moved during cleanup")
        yield child


def _empty_snapshot(snapshot: PinnedDir, *, marker: os.stat_result | None = None, best_effort: bool = False) -> None:
    with dir_scandir(snapshot) as entries:
        children = [entry for entry in entries if marker is None or entry.name != BUNDLE_FILE]
    ignored = (OSError, ValueError) if best_effort else (FileNotFoundError,)
    for entry in children:
        name = entry.name
        with suppress(*ignored):
            info = dir_lstat(snapshot, name)
            if stat.S_ISDIR(info.st_mode) and not getattr(info, "st_reparse_tag", 0):
                with _snapshot_subdir(snapshot, name, before=info) as child:
                    _empty_snapshot(child, best_effort=best_effort)
            _remove_snapshot_entry(snapshot, entry, info)
    if marker is not None:
        with suppress(FileNotFoundError):
            _remove_snapshot_entry(snapshot, BUNDLE_FILE, marker)


def _remove_snapshot_entry(parent: PinnedDir, entry: str | os.DirEntry[str], info: os.stat_result) -> None:
    name = entry if isinstance(entry, str) else entry.name
    directory = stat.S_ISDIR(info.st_mode)
    if parent.fd is not None and not isinstance(entry, str) and "\\" in name:
        # A POSIX directory scan can return a literal backslash in a historical skill's filename.
        leaf = os.path.basename(entry.name)
        if leaf != entry.name or leaf in ("", ".", "..") or "\0" in leaf:
            raise ValueError("A listed snapshot entry must be a native basename")
        remove = partial(os.rmdir if directory else os.unlink, leaf, dir_fd=parent.fd)
    else:
        remove = partial(dir_rmdir if directory else dir_unlink, parent, name)
    if not os.path.samestat(info, dir_lstat(parent, name)):
        return
    try:
        remove()
    except PermissionError:
        # Windows may refuse removal of a read-only copy. Change only this entry's permissions.
        regular_copy = stat.S_ISREG(info.st_mode) and info.st_nlink == 1
        if getattr(info, "st_reparse_tag", 0) or not (stat.S_ISDIR(info.st_mode) or regular_copy):
            raise
        mode = stat.S_IMODE(info.st_mode) | stat.S_IWRITE
        if parent.fd is None:
            if not is_child_name(name) or not os.path.samestat(info, dir_lstat(parent, name)):
                raise
            os.chmod(parent.path / os.path.basename(name), mode)
        else:
            fd = dir_open(parent, name, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
            try:
                if not os.path.samestat(info, os.fstat(fd)):
                    raise
                os.fchmod(fd, mode)
            finally:
                os.close(fd)
        if os.path.samestat(info, dir_lstat(parent, name)):
            remove()


def _remove_folder(*, path: Path, strict: bool) -> None:
    """Remove one directory under its open parent. A best-effort cleanup continues past failed entries."""
    ignored = (FileNotFoundError,) if strict else (OSError, ValueError)
    with suppress(*ignored), pinned_dir(path.parent, nofollow_base=True) as parent:
        info = dir_lstat(parent, path.name)
        with _snapshot_subdir(parent, path.name, before=info) as folder:
            _empty_snapshot(folder, best_effort=not strict)
        _remove_snapshot_entry(parent, path.name, info)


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
            if factory and bundle_skips_name(entry):
                continue
            if bundle_leaves_out_folder(folder):
                left_out.append(folder.relative_to(source).as_posix())
                continue
            kept.append(entry)
        subdirs[:] = kept
        for entry in files:
            child = directory / entry
            if (factory and bundle_skips_name(entry)) or (not document and directory == source and entry == SKILL_FILE):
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
    that names no path, and the server's own trouble (``SERVERS_OWN_ERRNOS``)."""
    if error.errno in SERVERS_OWN_ERRNOS or not isinstance(error.filename, str):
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
        factory_graph: FactorySkillGraph | None = None,
    ) -> SkillResolution:
        """Write the session's snapshot and answer what it holds. Each of ``factory_skill_names`` resolves through
        ``factory_layers`` (``cowork.coding.skill_layers``), and the snapshot then also holds the bundle's list. A
        Factory task takes nothing from the project's sources here: its layers hold the team's skills, and its launch
        text carries the team's standards and instruction files."""
        if factory_graph is not None:
            if factory_graph.preview.refusal is not None:
                raise FactorySkillGraphError(factory_graph.preview.refusal)
            factory_skill_names = tuple(node.name for node in factory_graph.preview.skills)
        factory = factory_graph is not None or bool(factory_skill_names)
        target = _snapshot_directory(self.snapshots, session_id)
        if factory_graph is not None:
            # Build in isolation. A failed legacy-bundle repair must keep the previous snapshot.
            staging = Path(tempfile.mkdtemp(prefix=".snapshot-", dir=self.snapshots))
        else:
            staging = _snapshot_directory(self.snapshots, f".{target.name}.next")
            _remove_folder(path=staging, strict=False)
            _remove_folder(path=target, strict=False)
            staging.mkdir(parents=True)

        bundle_digest = None
        items: list[ResolvedSkill] = []
        instruction_sections: list[str] = []
        instruction_bytes = 0
        used_names: set[str] = set()
        try:
            bundled: list[BundledSkill] = []
            if factory_graph is not None:
                confirm_team_revisions(factory_graph.candidates.items())
            for slug in factory_skill_names:
                skill, item = self._bundle_factory_skill(
                    slug=slug, staging=staging, used_names=used_names, layers=factory_layers,
                    candidates=factory_graph.candidates[slug] if factory_graph is not None else None,
                )
                bundled.append(skill)
                items.append(item)
            if factory:
                if factory_graph is not None:
                    confirm_team_revisions(factory_graph.candidates.items())
                bundle = SkillBundle(schema_version=2 if factory_graph else 1, skills=bundled,
                                     agent_skill=factory_graph.agent_skill if factory_graph else None,
                                     stage_steps=factory_graph.stage_steps if factory_graph else None)
                omitted = {"agent_skill"} if bundle.agent_skill is None else set()
                content = bundle.model_dump_json(exclude=omitted).encode("utf-8")
                bundle_digest = hashlib.sha256(content).hexdigest()
                with pinned_dir(staging, nofollow_base=True) as staged:
                    dir_atomic_write(staged, BUNDLE_FILE, content=content)

            if project and not factory:
                # The person's copy of a team skill (skill_adaptation.adapt_team_skill) is the one the task receives,
                # in the team skill's place, as the copy wins over the team's skill in Factory's layers. Code mode's
                # Skills Library lists it the same way (SkillLibraryService.catalog), through adapted_team_copy.
                team_copies = team_copy_store() if project.skill_sources else None
                for binding in project.skill_sources:
                    source, cache = self.library.cache_for(binding.source_id)
                    selected = set(binding.enabled_paths)
                    for spec in discover_guidance_items(cache):
                        # Only a Factory agent gets a team's standards, in its launch text.
                        if spec.path not in selected or spec.kind == "standard":
                            continue
                        source_file = cache / spec.path
                        content = ""
                        item_id = f"{source.id}:{spec.path}"
                        if spec.kind == "skill":
                            # A team's skill can have the same name as a Factory skill.
                            # Only its declared built-in origin makes it a Factory copy.
                            if is_factory_guidance(cache, spec.path):
                                continue
                            adapted = adapted_team_copy(
                                store=team_copies, source_id=source.id, name=spec.name, project_name=project.name,
                            )
                            if adapted is not None:
                                snapshot = self._copy_skill(
                                    source=adapted.folder, target_root=staging, preferred_name=spec.name,
                                    identity=adapted.item_id, used_names=used_names,
                                )
                                # Anton's usage counters, which the store writes beside the skill, are no file of
                                # the skill's, as the Factory bundle leaves them out of a skill of yours.
                                (snapshot / BUILTIN_RUNTIME_SIDECAR).unlink(missing_ok=True)
                                items.append(ResolvedSkill(
                                    id=adapted.item_id, kind="skill", name=adapted.skill.display_name,
                                    description=adapted.skill.description, origin="personal", source_name="Yours",
                                    source_path=adapted.skill.name,
                                    version=adapted.skill.updated_at.isoformat() if adapted.skill.updated_at else None,
                                    content_hash=self._content_hash(path=snapshot),
                                ))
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

            with pinned_dir(self.snapshots, nofollow_base=True) as root:
                if factory_graph is not None and target.exists():
                    backup = _snapshot_directory(self.snapshots, staging.name + ".old")
                    dir_rename(root, target.name, root, backup.name)
                    try:
                        dir_rename(root, staging.name, root, target.name)
                    except BaseException:
                        dir_rename(root, backup.name, root, target.name)
                        raise
                    _remove_folder(path=backup, strict=False)
                else:
                    dir_rename(root, staging.name, root, target.name)
        except Exception:
            _remove_folder(path=staging, strict=False)
            if factory_graph is None:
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
            factory_bundle_digest=bundle_digest,
        )

    def session_view(self, session: CodingSession) -> CodingSession:
        """Filter marked copies recorded in a task before Factory skill isolation."""
        if not session.skill_roots or not session.resolved_skills:
            return session
        snapshot = _snapshot_directory(self.snapshots, session.id)
        names: set[str] = set()
        visible = []
        for item in session.resolved_skills:
            if item.kind == "skill":
                preferred = item.name if item.origin == "team" or item.factory_snapshot else item.source_path
                slug = _snapshot_name(preferred, item.id, names)
                if not item.factory_snapshot and _marked_snapshot(snapshot / slug):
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
        source = _snapshot_directory(self.snapshots, source_session_id)
        target = _snapshot_directory(self.snapshots, target_session_id)
        if not source.is_dir():
            return []
        shutil.copytree(source, target)
        return [str(target)]

    def cleanup(self, session_id: str) -> None:
        _remove_folder(path=_snapshot_directory(self.snapshots, session_id), strict=False)

    def factory_bundle(self, session_id: str) -> SkillBundle:
        """The bundle's list in the session's snapshot. Raises ``FileNotFoundError`` when it holds none
        (``read_bundle``)."""
        return read_bundle(snapshot=_snapshot_directory(self.snapshots, session_id))

    def _bundle_factory_skill(
        self, *, slug: str, staging: Path, used_names: set[str], layers: SkillLayers,
        candidates: list[LayerCandidate] | None = None,
    ) -> tuple[BundledSkill, ResolvedSkill]:
        """Copy the winner of ``slug``'s layers into ``staging``, with the team skill and the built-in it replaced
        beside it, and write the copy's ``SKILL.md`` (``bundled_skill_markdown``). The winner's own folder is only
        read. Raises ``SkillUnavailable`` for a skill above the built-in that holds ``slug`` but can't be read
        (``layer_candidates``), for a winner above the built-in that is past the 8 MB limit per skill or can't be
        adapted, for the team's skill a winner replaced that is past its own 8 MB, and for a skill above the built-in
        whose own folder fails a read while it is copied. Any other failure, such as a write into the snapshot or a
        full disk, raises as it comes, since it is Cowork's own."""
        hash_version = 1 if candidates is None else 2
        if candidates is None:
            built_in = shipped_candidate(name=slug, folder=BUILTIN_SKILLS_DIR / slug)
            candidates = layer_candidates(name=slug, layers=layers, built_in=built_in)
        winner, *below = candidates
        try:
            return self._bundle_winner(
                slug=slug, staging=staging, used_names=used_names, winner=winner, below=below, hash_version=hash_version,
            )
        except (SnapshotTooLarge, SkillFrontmatterError, UnicodeError) as error:
            text = text_layer(winner=winner, below=below)
            if text.layer == "built_in":
                raise
            raise text.unavailable(name=slug) from error
        except OSError as error:
            failed = _failed_read_of(error=error, candidates=[winner, *below])
            if failed is None:
                raise
            raise failed.unavailable(name=slug) from error

    def _bundle_winner(
        self, *, slug: str, staging: Path, used_names: set[str], winner: LayerCandidate,
        below: Sequence[LayerCandidate], hash_version: int,
    ) -> tuple[BundledSkill, ResolvedSkill]:
        identity = f"factory:{slug}"
        snapshot = staging / slug
        used_names.add(slug.casefold())
        text = text_layer(winner=winner, below=below)
        copied = _copy_folder(source=text.folder, destination=snapshot, name=slug, factory=True)
        # The bundle writes the copy's SKILL.md itself below, so a linked one the copy left out is no file it misses.
        left_out = [path for path in copied.left_out if path != SKILL_FILE]
        if text.layer == "yours":
            # Anton's usage counters, which the store writes beside the skill, are no file of the skill's.
            (snapshot / BUILTIN_RUNTIME_SIDECAR).unlink(missing_ok=True)
        replaced_layers = [layer for layer in below if layer is not text]
        if replaced_layers:
            # The bundle's files and folders win at their paths over anything of the winner's there.
            if not (snapshot / REPLACED_FOLDER).is_dir():
                _clear(path=snapshot / REPLACED_FOLDER)
                (snapshot / REPLACED_FOLDER).mkdir()
            replaced = {REPLACED_BUILT_IN: layer.document for layer in replaced_layers if layer.layer == "built_in"}
            team = next((layer for layer in replaced_layers if layer.layer == "team"), None)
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
        digest = self._content_hash(path=snapshot, limit=_MAX_BUNDLED_FOLDER_BYTES, hash_version=hash_version)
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
            id=identity, kind="skill", name=slug, description=text.description,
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
    def _content_hash(*, path: Path, limit: int = _MAX_SKILL_BYTES, hash_version: int = 1) -> str:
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
            info = child.stat()
            digest.update(hash_file_header(child.relative_to(path).as_posix(), size=info.st_size,
                                          executable=bool(info.st_mode & 0o111), version=hash_version))
            with child.open("rb") as stream:
                for chunk in iter(lambda: stream.read(64 * 1024), b""):
                    total += len(chunk)
                    if total > limit:
                        raise SnapshotTooLarge(f"Skill {path.name!r} is too large to include in a coding task")
                    digest.update(chunk)
        return digest.hexdigest()
