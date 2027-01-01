"""The layers a Factory agent's skill comes from, and the bundle its launch holds.

For each of an agent's skill names, the highest layer that holds the name wins, in ``SKILL_LAYERS``'s order: the
operator's managed skills, the user's own skills in Cowork's Skills library, the team's Git skill sources switched on
for the Project, at each source's applied revision, and the shipped built-in. A skill joins a layer above the built-in
for a packaged Factory slug only when its ``cowork.builtin`` names that slug. Other slugs select library helpers by name. A skill above the built-in that holds a name but can't be read refuses the launch
(``SkillUnavailable``) rather than leaving the name to a lower layer. ``SkillRuntimeResolver``
(``cowork.coding.skill_runtime``) copies each winner's whole folder into the session's snapshot, puts the built-in it
replaced beside it as ``replaced/built-in.md`` and the team's skill it replaced as ``replaced/team.md`` with its other
files under ``replaced/team/``, writes the bundle's ``SKILL.md`` (``bundled_skill_markdown``) and writes the bundle's
list (``SkillBundle``) as ``bundle.json``.
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import re
import stat
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal, NamedTuple, get_args

import yaml
from yaml.tokens import AliasToken, AnchorToken, FlowMappingStartToken, ScalarToken, TagToken
from anton.core.tools.skill_format import SKILL_FILE, parse_skill_text
from anton.core.utils.yaml_cache import safe_load_cached
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cowork.factory.contract import (
    PLUGIN_SKILL_FILES_MAX, PluginSkill, PluginSkillFile, PluginSkillName, plugin_skill_file_path_key,
)
from cowork.coding.guidance_items import is_factory_guidance
from cowork.coding.workspace import GitRunner, WorkspaceError
from cowork.common.paths import (
    O_NOFOLLOW, O_NONBLOCK, PinnedDir, dir_lstat, dir_open, dir_scandir, open_pinned_child, read_bounded,
)
from cowork.factory.lineage import CheckoutUnreadable, checkout_head
from cowork.factory.watched_files import is_link
from cowork.factory.stage_steps import KIND_STEP_KEYS, STEPS_KEY, StageStep
from cowork.factory.starter_skills import FACTORY_BUILTIN_ORIGIN, FACTORY_PLUGIN_SKILL_PREFIX, FACTORY_SKILL_SLUGS
from cowork.managed import ManagedSkills, readonly_skill_dirs
from cowork.models.skill import Skill
from cowork.schemas.skills import AdaptedForm
from cowork.services.skills import SkillService, reaches_project

logger = logging.getLogger(__name__)

#: Where a Factory skill's name can come from, highest first. The first layer here that holds a name wins.
SkillLayer = Literal["managed", "yours", "team", "built_in"]
SKILL_LAYERS: tuple[SkillLayer, ...] = get_args(SkillLayer)
#: The source each layer names in the bundle's list. A team skill names its Git skill source instead.
LAYER_SOURCE_NAMES: Mapping[SkillLayer, str] = {"managed": "Managed", "yours": "Yours", "built_in": "MindsHub"}

#: The bundle's list, beside the skill folders in the session's snapshot.
BUNDLE_FILE = "bundle.json"
#: The 8 MB limit per skill: one skill's copy, in a snapshot, a bundle or a person's copy of a team's skill, holds at
#: most this many bytes.
SKILL_MAX_BYTES = 8 * 1024 * 1024
#: The winner, the packaged original and the replaced team folder can each use 8 MiB.
BUNDLED_FOLDER_MAX_BYTES = 3 * SKILL_MAX_BYTES
#: The folder of a winner's bundled copy that holds the skills it replaced, which the bundle's files take over.
REPLACED_FOLDER = "replaced"
#: The shipped ``SKILL.md`` a winner above the built-in replaced, in the winner's bundled folder.
REPLACED_BUILT_IN = f"{REPLACED_FOLDER}/built-in.md"
#: The team's ``SKILL.md`` a winner above the team layer replaced, in the winner's bundled folder. A path it names,
#: such as ``references/lint.md``, sits under ``REPLACED_TEAM_FOLDER`` rather than beside it or the winner's own files,
#: so a thin override of a team skill says "Follow `replaced/team.md`; the files it names are under `replaced/team/`".
REPLACED_TEAM = f"{REPLACED_FOLDER}/team.md"
#: The first line of a thin version's body (``AdaptedForm.THIN``). It names the shipped text as ``REPLACED_BUILT_IN``,
#: which the bundle puts beside the person's version. mindsdb/cowork mirrors both lines in
#: src/renderer/cowork/lib/skillAdaptContract.ts, and its test src/shared/factory-contract.test.ts checks that they match.
THIN_HEADER = f"Follow `{REPLACED_BUILT_IN}`, with these changes:"
#: The first line of a thin version of a team's skill, which names the team's ``SKILL.md`` as ``REPLACED_TEAM``.
TEAM_THIN_HEADER = f"Follow `{REPLACED_TEAM}`, with these changes:"
#: The other files of the team's skill a winner above the team layer replaced, in the winner's bundled folder, so a
#: path the team's ``SKILL.md`` names, such as ``references/lint.md``, is at ``replaced/team/references/lint.md``.
REPLACED_TEAM_FOLDER = f"{REPLACED_FOLDER}/team"
#: The metadata keys a winner that leaves one out takes from the next layer below that has it.
AGENTS_KEY = "cowork.agents"
CASCADED_KEYS = (AGENTS_KEY, "cowork.requires", STEPS_KEY, *KIND_STEP_KEYS.values())
#: Flat metadata keys an adapted skill's ``SKILL.md`` carries (``cowork.services.skill_adaptation``).
ADAPTED_FROM = "cowork.adapted_from"
ADAPTED_FORM = "cowork.adapted_form"
#: ``ADAPTED_FROM`` names the shipped text as this prefix and its fingerprint.
SOURCE_PREFIX = "built-in@"
#: Claude Code keeps a skill with this key set out of the agent's own reach, so the bundle's copy drops it.
DISABLE_MODEL_INVOCATION = "disable-model-invocation"

#: A read that fails with one of these found nothing there: no file, a path through a file or to a folder, or a
#: link loop.
_NOTHING_THERE = frozenset({errno.ENOENT, errno.ENOTDIR, errno.EISDIR, errno.ELOOP})
#: The server's own exhaustion, which no skill causes, so it stays the server's error.
EXHAUSTED_ERRNOS = frozenset({errno.EMFILE, errno.ENFILE, errno.ENOMEM})


class TeamLayerSource(BaseModel):
    """One team Git skill source switched on for the Project, read at its applied revision."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    name: str
    applied_revision: str
    #: The source's clone (``SkillLibraryService.cache_for``). Its working tree holds whatever its HEAD names, which
    #: Apply moves before it records ``applied_revision``, so the team layer reads it only at that revision.
    cache: Path
    #: The Project's switched-on paths in the source, such as ``skills/kickoff-ticket/SKILL.md``.
    enabled_paths: frozenset[str]
    available_paths: frozenset[str] = frozenset()


@dataclass(frozen=True)
class ManagedLayer:
    """The operator's managed skills, as a Factory launch reads them."""

    #: The managed folder's ``skills/`` (``ManagedFolder.skills_dir``).
    root: Path
    #: What ``root`` holds (``readonly_skill_dirs``). Each name it reserves, readable or not, is the operator's, so
    #: the user's own skill of that name stays out, as the Skills library hides it.
    skills: ManagedSkills
    #: The managed skills the person turned off for themselves (``off_for_me``), whose names fall to the layers
    #: below the user's own.
    off: frozenset[str] = frozenset()

    @classmethod
    def read(cls, *, root: Path, off: frozenset[str] = frozenset()) -> ManagedLayer:
        return cls(root=root, skills=readonly_skill_dirs(root), off=off)


@dataclass(frozen=True)
class SkillLayers:
    """What the layers above the built-in read. With nothing set, a name resolves to the built-in alone."""

    #: The operator's managed skills; None where no managed folder is set (``COWORK_MANAGED_DIR``).
    managed: ManagedLayer | None = None
    #: The user's own Skills library; None where the server holds no single user's store, as in org mode.
    own: SkillService | None = None
    #: The Project's name, which a skill's ``projects`` names to limit it to that Project (``reaches_project``).
    project_name: str | None = None
    #: The team's Git skill sources switched on for the Project. One Project switches on at most one team skill of
    #: a name across its sources (``SkillLibraryService``), so at most one of them holds a name.
    team: tuple[TeamLayerSource, ...] = ()
    #: Read the broader catalog only to classify a name that none of this project's layers supplied.
    disabled_team_names: Callable[[], frozenset[str]] = frozenset


@dataclass(frozen=True)
class LayerCandidate:
    """A skill that holds a Factory name in one layer, read from its ``SKILL.md``."""

    layer: SkillLayer
    folder: Path
    metadata: Mapping[str, str]
    description: str
    #: The skill's ``metadata.version``, the team source's applied revision, or for the user's own skill its last
    #: save; None when it has none.
    version: str | None
    #: The ``SKILL.md`` the layer's reader parsed, which the bundle's copy is made from. A linked ``SKILL.md``'s
    #: text is here, though the folder's copy leaves the link out.
    document: bytes
    #: The team source a team skill comes from; None in every other layer.
    team_source: TeamLayerSource | None = None
    shared_with_user: bool = False
    #: The user's own version that changes only Factory's keys (``changes_settings_only``): its text and files are the
    #: next layer's.
    settings_only: bool = False

    def __post_init__(self) -> None:
        if (self.layer == "team") != (self.team_source is not None):
            raise ValueError("A team skill names its team source, and a skill of another layer names none")

    @property
    def source_name(self) -> str:
        """The source the bundle's list names for the skill."""
        if self.shared_with_user:
            return "Shared with you"
        return self.team_source.name if self.team_source is not None else LAYER_SOURCE_NAMES[self.layer]

    def unavailable(self, *, name: str) -> SkillUnavailable:
        """The refusal for this skill of ``name`` when it can't go in the bundle."""
        return SkillUnavailable(name=name, layer=self.layer, team_source=self.team_source)


class BundledSkill(BaseModel):
    """One winner in the bundle's list."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: PluginSkillName
    layer: SkillLayer
    source_name: str
    #: A team winner's Git skill source, which two sources can share a ``source_name`` with; None in every other layer.
    source_id: str | None = None
    #: The winner's version: a team winner's applied revision, the user's own skill's last save, a managed winner's
    #: ``metadata.version`` with its content hash's first 12 characters after a ``+``, or its content hash when it
    #: carries none.
    version: str
    #: The lower layers that also held the name, highest first.
    replaced: list[SkillLayer] = Field(default_factory=list)
    #: The bundled folder's paths a Claude Code plugin skill leaves out, sorted: the links, junctions, other
    #: non-files and nested Factory skills the copy left out, and the files ``plugin_files`` skips. The copy leaves
    #: out hidden paths without a word, as chat does.
    skipped_files: list[str] = Field(default_factory=list)
    content_hash: str


class SkillBundle(BaseModel):
    """The bundle's list, as ``bundle.json`` holds it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1, 2] = 1
    skills: list[BundledSkill]
    agent_skill: PluginSkillName | None = None
    stage_steps: list[StageStep] | None = Field(default=None, exclude_if=lambda value: value is None)


class SkillUnavailable(Exception):
    """A skill above the built-in that holds one of the agent's names can't go in the bundle: it is over the
    8 MB limit per skill, or can't be read."""

    def __init__(self, *, name: str, layer: SkillLayer, team_source: TeamLayerSource | None = None) -> None:
        if (layer == "team") != (team_source is not None):
            raise ValueError("A team skill names its team source, and a skill of another layer names none")
        super().__init__(f"The {layer} skill {name!r} can't go in the bundle")
        self.name = name
        self.layer = layer
        #: The team source's display name for a team skill, which the refusal names; None in every other layer.
        self.source_name = team_source.name if team_source is not None else None


def log_skill_unavailable(*, error: SkillUnavailable, session_id: str) -> None:
    """Name the skill a refused launch couldn't bundle, which the refusal's code alone doesn't: the go check's and the
    relaunch's 409, and a Codex engine task's failed preparation."""
    logger.warning(
        "A Factory launch was refused: a skill above the built-in can't go in its bundle",
        extra={"event": "factory_skill_unavailable", "session_id": session_id, "skill": error.name,
               "layer": error.layer, "error_class": type(error.__cause__).__name__},
    )


def _holds_name(*, skill: Skill, name: str) -> bool:
    if name in FACTORY_SKILL_SLUGS:
        return skill.metadata.get(FACTORY_BUILTIN_ORIGIN) == name
    return skill.name == name


@contextmanager
def _refusing(*, name: str, layer: SkillLayer, team_source: TeamLayerSource | None = None) -> Iterator[None]:
    """Refuse ``name`` in ``layer`` when a read inside fails or isn't UTF-8, so the name never falls to a lower
    layer over a skill that holds it but can't be read. The server's own exhaustion stays its own error."""
    try:
        yield
    except OSError as error:
        if error.errno in EXHAUSTED_ERRNOS:
            raise
        raise SkillUnavailable(name=name, layer=layer, team_source=team_source) from error
    except UnicodeError as error:
        raise SkillUnavailable(name=name, layer=layer, team_source=team_source) from error


class _Document(NamedTuple):
    """A skill folder's ``SKILL.md``, as read once, and the skill it parses as."""

    content: bytes
    skill: Skill


def _read_document(*, folder: Path) -> _Document | None:
    """``folder``'s ``SKILL.md``, following a link as chat does. None when nothing is there to read
    (``_NOTHING_THERE``) and when Anton finds no frontmatter in it. Raises the read's ``OSError`` and the
    decode's ``UnicodeError`` otherwise, which ``_refusing`` maps."""
    try:
        content = (folder / SKILL_FILE).read_bytes()
    except OSError as error:
        if error.errno in _NOTHING_THERE:
            return None
        raise
    parsed = parse_skill_text(_universal_newlines(text=content.decode("utf-8")), folder.name)
    if parsed is None:
        return None
    return _Document(content=content, skill=Skill.model_construct(**dict(parsed)))


def shipped_candidate(*, name: str, folder: Path) -> LayerCandidate:
    """The built-in ``name`` in its packaged ``folder``. Raises ``ValueError`` for a package that lacks the file,
    names another skill or carries no version or description."""
    try:
        content = (folder / SKILL_FILE).read_bytes()
        text = content.decode("utf-8")
    except (OSError, UnicodeError) as error:
        raise ValueError(f"Invalid packaged Factory skill: {name}") from error
    skill = parse_skill_text(_universal_newlines(text=text), folder.name)
    if (skill is None or skill.name != name or not skill.description.strip()
            or (name in FACTORY_SKILL_SLUGS and not skill.metadata.get("version"))):
        raise ValueError(f"Invalid packaged Factory skill: {name}")
    return LayerCandidate(
        layer="built_in", folder=folder, metadata=skill.metadata, description=skill.description,
        version=skill.metadata.get("version") or None, document=content,
    )


def _managed_candidate(*, name: str, layers: SkillLayers, disabled: set[str]) -> LayerCandidate | None:
    managed = layers.managed
    if managed is None:
        return None
    if managed.skills.listing_error is not None:
        # Unlisted, any of the agent's names may be the operator's, and the start check refuses a lost root too
        # (``server._refuse_unreadable_managed_stores``), so the layer fails closed.
        raise SkillUnavailable(name=name, layer="managed") from managed.skills.listing_error
    # A reserved name whose folder the listing couldn't read is read here, so its failure refuses with its cause.
    if name not in managed.skills.reserved:
        return None
    if name in managed.off:
        disabled.add(name)
        return None
    folder = managed.root / name
    with _refusing(name=name, layer="managed"):
        document = _read_document(folder=folder)
    if document is None:
        return None
    skill = document.skill
    if not _holds_name(skill=skill, name=name):
        return None
    if not skill.enabled:
        disabled.add(name)
        return None
    return LayerCandidate(
        layer="managed", folder=folder, metadata=skill.metadata, description=skill.description,
        version=skill.metadata.get("version") or None, document=document.content,
    )


def _own_candidate(*, name: str, layers: SkillLayers, disabled: set[str], packaged: bool) -> LayerCandidate | None:
    own = layers.own
    if own is None:
        return None
    # The Skills library hides a skill of the user's under a name the managed folder holds, and chat never links it
    # (``SkillService.list_visible_skills``), so it never joins in Factory either.
    if layers.managed is not None and name in layers.managed.skills.reserved:
        return None
    folder = own.root / name
    shared = False
    with _refusing(name=name, layer="yours"):
        if folder.is_symlink():
            # Chat drops a linked skill folder too (``select_turn_skills``).
            logger.warning(
                "A linked folder in the Skills library stays out of Factory",
                extra={"event": "factory_skill_link_skipped", "skill": name},
            )
            return None
        document = _read_document(folder=folder)
        if document is None:
            shared_folder = own.shared_with_owner().get(name)
            if shared_folder is None or shared_folder.is_symlink():
                return None
            folder = shared_folder
            document = _read_document(folder=folder)
            shared = True
        if document is None or not _holds_name(skill=document.skill, name=name):
            return None
        skill = document.skill
        if not shared and (not own.allows_skill(name) or not own.visible_to_viewer(skill)):
            return None
        if not skill.enabled or name in own.off_for_me() or not reaches_project(skill, project_name=layers.project_name):
            disabled.add(name)
            return None
        if not shared and packaged and own.is_shipped_copy(slug=name):
            return None
    return LayerCandidate(
        layer="yours", folder=folder, metadata=skill.metadata, description=skill.description,
        version=skill.updated_at.isoformat() if skill.updated_at else None, document=document.content,
        shared_with_user=shared,
        settings_only=packaged and changes_settings_only(metadata=skill.metadata, body=skill.instructions),
    )


def _clone_head(*, cache: Path) -> str | None:
    """The commit a team source's clone at ``cache`` has checked out, or None when the folder holds no ``.git``. It
    is read from the clone's git files (``checkout_head``), which starts no process. A clone that keeps its refs in
    git's reftable format, as one cloned under a user's ``init.defaultRefFormat=reftable`` without
    ``skill_library.CLONE_ENVIRONMENT``, holds no file that names its HEAD, so git reads it there
    (``git rev-parse``), as the Skills Library reads the revision it records. Raises ``CheckoutUnreadable`` when
    neither read answers."""
    if (cache / ".git" / "reftable").is_dir():
        try:
            return GitRunner().run(cache, "rev-parse", "--verify", "HEAD^{commit}").stdout.strip()
        except WorkspaceError as error:
            raise CheckoutUnreadable("git can't read the clone's HEAD") from error
    head = checkout_head(folder=cache)
    return None if head is None else head.commit


def _at_applied_revision(*, source: TeamLayerSource) -> bool:
    """Whether ``source``'s clone holds its applied revision (``_clone_head``). Apply moves the clone before it
    records the revision, and a failed Apply whose rollback fails leaves it moved, so a clone elsewhere is left out
    with a warning. That narrows the window to the read without closing it. Raises ``CheckoutUnreadable`` when the
    clone's HEAD can't be read."""
    head = _clone_head(cache=source.cache)
    if head == source.applied_revision:
        return True
    logger.warning(
        "A team skill source's clone isn't at its applied revision, so its skills stay out of the bundle",
        extra={"event": "factory_team_source_unavailable", "source_id": source.source_id,
               "error_class": "RevisionMoved" if head is not None else "NoCheckout"},
    )
    return False


def confirm_team_revisions(candidates: Iterable[tuple[str, Sequence[LayerCandidate]]]) -> None:
    """Fail the launch if a selected team checkout moved between selection and copying."""
    checked: set[TeamLayerSource] = set()
    for name, layers in candidates:
        for layer in layers:
            source = layer.team_source
            if source is None or source in checked:
                continue
            try:
                if not _at_applied_revision(source=source):
                    raise layer.unavailable(name=name)
            except CheckoutUnreadable as error:
                raise layer.unavailable(name=name) from error
            checked.add(source)


def _team_candidate(*, name: str, layers: SkillLayers) -> LayerCandidate | None:
    for source in layers.team:
        for path in sorted(source.enabled_paths):
            relative = PurePosixPath(path)
            if relative.name != SKILL_FILE or relative.parent.name != name:
                continue
            folder = source.cache / relative.parent
            with _refusing(name=name, layer="team", team_source=source):
                # The repository's own symlinks stay out, as Code mode's discovery (``discover_guidance_items``)
                # leaves them.
                if folder.is_symlink() or folder.is_junction() or (folder / SKILL_FILE).is_symlink():
                    continue
                if not folder.resolve().is_relative_to(source.cache.resolve()):
                    continue
                try:
                    at_revision = _at_applied_revision(source=source)
                except CheckoutUnreadable as error:
                    raise SkillUnavailable(name=name, layer="team", team_source=source) from error
                if not at_revision:
                    break
                document = _read_document(folder=folder)
            if document is None or not _holds_name(skill=document.skill, name=name):
                continue
            skill = document.skill
            return LayerCandidate(
                layer="team", folder=folder, metadata=skill.metadata, description=skill.description,
                version=source.applied_revision, document=document.content, team_source=source,
            )
    return None


def managed_winner(*, name: str, layers: SkillLayers) -> LayerCandidate | None:
    """The operator's managed skill of ``name``, which wins over every other layer, or None. Raises
    ``SkillUnavailable`` for one that can't be read."""
    return _managed_candidate(name=name, layers=layers, disabled=set())


def layer_candidates(
    *, name: str, layers: SkillLayers, built_in: LayerCandidate | None, disabled: set[str] | None = None,
) -> list[LayerCandidate]:
    """Every layer that holds ``name``, highest first. A packaged built-in is always last. Raises ``SkillUnavailable`` for
    a layer whose skill of ``name`` can't be read, whichever layer wins."""
    disabled = disabled if disabled is not None else set()
    found: dict[SkillLayer, LayerCandidate | None] = {
        "managed": _managed_candidate(name=name, layers=layers, disabled=disabled),
        "yours": _own_candidate(name=name, layers=layers, disabled=disabled, packaged=built_in is not None),
        "team": _team_candidate(name=name, layers=layers),
        "built_in": built_in,
    }
    return [candidate for layer in SKILL_LAYERS if (candidate := found[layer]) is not None]


def changes_settings_only(*, metadata: Mapping[str, str], body: str) -> bool:
    """Whether a thin version (``AdaptedForm.THIN``) holds nothing but its first line, so all it changes is its
    ``CASCADED_KEYS``. Any other text is the person's, a single line included, and reaches the agent."""
    return metadata.get(ADAPTED_FORM) == AdaptedForm.THIN and body.lstrip("\ufeff").strip() in (
        "", THIN_HEADER, TEAM_THIN_HEADER)


def agent_pairs(value: str) -> dict[str, str]:
    """Each role ``cowork.agents`` names, with its skill. A declaration can repeat a role: the first skill counts."""
    pairs: dict[str, str] = {}
    for pair in value.split(","):
        role, separator, name = pair.partition(":")
        if separator and name.strip():
            pairs.setdefault(role.strip(), name.strip())
    return pairs


def agents_text(pairs: Mapping[str, str]) -> str:
    return ", ".join(f"{role}: {name}" for role, name in pairs.items())


def _inherited_agents(*, own: str, below: Sequence[Mapping[str, str]]) -> str | None:
    """The winner's ``cowork.agents`` with each role it leaves out from the next layer below that names one, so a
    version that changes one stage's skill pins no other. None when it leaves out nothing, and when it is empty, which
    clears it."""
    pairs = agent_pairs(own)
    if not pairs:
        return None
    merged = dict(pairs)
    for metadata in below:
        if AGENTS_KEY not in metadata:
            continue
        lower = agent_pairs(metadata[AGENTS_KEY])
        if not lower:
            break
        merged = lower | merged
    return agents_text(merged) if merged.keys() != pairs.keys() else None


def _skill_names(value: str) -> list[str]:
    return [name for item in value.split(",") if (name := item.strip())]


def _thin_requires(*, winner: Mapping[str, str], below: Sequence[Mapping[str, str]]) -> str | None:
    """The requirements of a thin version (``AdaptedForm.THIN``) whose own list lacks a skill that the text it follows
    requires now: its own list, then each one it lacks. The version saves its list when it is made, and the text it
    follows can require a new skill later. None when the list lacks nothing, and when it is empty, which clears it."""
    own = _skill_names(winner.get("cowork.requires", ""))
    if not own or winner.get(ADAPTED_FORM) != AdaptedForm.THIN:
        return None
    # ``replaced/built-in.md`` is the lowest layer's text, and ``replaced/team.md`` the next layer's.
    followed = below[-1:] if winner.get(ADAPTED_FROM, "").startswith(SOURCE_PREFIX) else below
    current = next((metadata["cowork.requires"] for metadata in followed if "cowork.requires" in metadata), "")
    missing = [name for name in _skill_names(current) if name not in own]
    return ", ".join([*own, *missing]) if missing else None


def inherited_metadata(*, winner: Mapping[str, str], below: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Each of ``CASCADED_KEYS`` the winner leaves out, with its value in the next layer below that has it. A key
    present with an empty value counts as present, so it clears the key for every layer under it. A thin version's
    own requirements also gain what the text it follows requires (``_thin_requires``), and the agents a winner names gain
    each role it leaves out (``_inherited_agents``)."""
    inherited: dict[str, str] = {}
    requires = _thin_requires(winner=winner, below=below)
    if requires is not None:
        inherited["cowork.requires"] = requires
    agents = _inherited_agents(own=winner.get(AGENTS_KEY, ""), below=below)
    if agents is not None:
        inherited[AGENTS_KEY] = agents
    for key in CASCADED_KEYS:
        if key in winner:
            continue
        source = next((metadata for metadata in below if key in metadata), None)
        if source is not None:
            inherited[key] = source[key]
    return inherited


def inherited_layers(*, winner: LayerCandidate, below: Sequence[LayerCandidate]) -> list[LayerCandidate]:
    """A managed winner only inherits from the package. Other winners inherit from all layers below."""
    return [layer for layer in below if winner.layer != "managed" or layer.layer == "built_in"]


def text_layer(*, winner: LayerCandidate, below: Sequence[LayerCandidate]) -> LayerCandidate:
    """The layer whose text and files an agent gets for ``winner``: the next one for a version that changes only
    Factory's keys, and ``winner`` itself otherwise."""
    return below[0] if winner.settings_only else winner


def bundled_skill_markdown(*, name: str, winner: LayerCandidate, below: Sequence[LayerCandidate]) -> str:
    """The bundle's ``SKILL.md`` for ``winner``, the skill of ``name`` that won over ``below``: the text its layer's
    reader read, adapted (``adapt_skill_markdown``). Its frontmatter ``name`` is ``name``, which Claude Code and
    Codex list the skill by. Each of ``CASCADED_KEYS`` and a description it leaves out come from the layers it
    inherits from: every layer below, except that the operator's managed skill takes them from the built-in alone,
    so no person's layer changes the operator's policy. Raises ``UnicodeError`` and ``SkillFrontmatterError``."""
    sources = inherited_layers(winner=winner, below=below)
    inherit = inherited_metadata(winner=winner.metadata, below=[layer.metadata for layer in sources])
    if winner.settings_only:
        inherit = {key: winner.metadata[key] for key in CASCADED_KEYS if key in winner.metadata} | inherit
    return adapt_skill_markdown(
        text=text_layer(winner=winner, below=below).document.decode("utf-8"), name=name, inherit=inherit,
        description=next((layer.description for layer in sources if layer.description.strip()), None),
    )


class SkillFrontmatterError(ValueError):
    """A ``SKILL.md`` whose frontmatter the bundle's copy can't be made from."""


# A line that opens or closes the frontmatter, as Anton's ``parse_skill_text`` reads it after its universal-newline
# read, here on the text's own newlines.
_DELIMITER = re.compile(r"---[^\S\r\n]*(?:\r\n|\r|\n|\Z)")
_NEWLINE = re.compile(r"\r\n|\r|\n")


def _universal_newlines(*, text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


class _Split(NamedTuple):
    """A ``SKILL.md`` at its frontmatter's delimiters."""

    #: The opening delimiter's line.
    opening: str
    #: The YAML between the delimiters.
    frontmatter: str
    #: The closing delimiter's line and the body after it.
    rest: str


def _split(*, text: str) -> _Split:
    opening = _DELIMITER.match(text)
    if opening is not None:
        position = opening.end()
        while (closing := _DELIMITER.match(text, position)) is None:
            newline = _NEWLINE.search(text, position)
            if newline is None:
                break
            position = newline.end()
        if closing is not None:
            return _Split(text[:opening.end()], text[opening.end():position], text[position:])
    raise SkillFrontmatterError("SKILL.md has no frontmatter")


def adapt_skill_markdown(
    *, text: str, name: str, inherit: Mapping[str, str], description: str | None = None,
) -> str:
    """The bundle's copy of a winner's ``SKILL.md``: its frontmatter ``name`` set to ``name`` where it is missing or
    differs, since Claude Code and Codex list a skill by that field and the agent loads its skill by the folder's
    name; ``description`` where the frontmatter has none or an empty one, since Codex skips a skill without one;
    without ``disable-model-invocation``, top-level or in ``metadata``, so the agent can load every skill in its
    bundle; and with each ``inherit`` key set in ``metadata``. The frontmatter is the YAML mapping, dumped again,
    so Claude Code's own top-level keys stay where they are, while comments and quoting change, and so does a
    scalar YAML 1.1 reads as another type: ``on`` and ``no`` are written as ``true`` and ``false``, ``1.10`` as
    ``1.1`` and ``1:20`` as ``80``. The closing delimiter and the body keep their bytes, and a text with nothing to
    change is returned as it is.

    Raises ``SkillFrontmatterError`` for a text with no frontmatter, a frontmatter that is no YAML mapping, a
    ``metadata`` that is no mapping when a key goes in it, and a result Anton doesn't read back as the change."""
    split = _split(text=text)
    try:
        data = safe_load_cached(_universal_newlines(text=split.frontmatter))
    except yaml.YAMLError as error:
        raise SkillFrontmatterError("SKILL.md's frontmatter is no YAML") from error
    if not isinstance(data, dict):
        raise SkillFrontmatterError("SKILL.md's frontmatter is no mapping")
    metadata = data.get("metadata")
    nested = isinstance(metadata, dict) and DISABLE_MODEL_INVOCATION in metadata
    renamed = data.get("name") != name
    present = data.get("description")
    described = description is not None and not (isinstance(present, str) and present.strip())
    if DISABLE_MODEL_INVOCATION not in data and not nested and not inherit and not renamed and not described:
        return text

    if renamed or described:
        front: dict[object, object] = {"name": name}
        if described:
            front["description"] = description
        data = front | {key: value for key, value in data.items() if key not in front}
    data.pop(DISABLE_MODEL_INVOCATION, None)
    if nested:
        del metadata[DISABLE_MODEL_INVOCATION]
    if inherit:
        if metadata is None:
            metadata = data["metadata"] = {}
        elif not isinstance(metadata, dict):
            raise SkillFrontmatterError("SKILL.md's metadata is no mapping")
        metadata.update(inherit)
    # Each value stays on its one line, as Claude Code reads a description.
    dumped = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, default_flow_style=False, width=float("inf"))
    newline = split.opening[len(split.opening.rstrip("\r\n")):]
    result = split.opening + dumped.replace("\n", newline) + split.rest
    parsed = parse_skill_text(_universal_newlines(text=result), "skill")
    if (parsed is None or DISABLE_MODEL_INVOCATION in parsed.metadata or parsed.name != name
            or (described and parsed.description != description)
            or any(parsed.metadata.get(key) != value for key, value in inherit.items())):
        raise SkillFrontmatterError("Could not adapt SKILL.md's frontmatter for the bundle")
    return result


class PluginFiles(NamedTuple):
    """A bundled skill folder's files for its Claude Code plugin skill, and the paths left out."""

    files: list[PluginSkillFile]
    skipped: list[str]


class FolderFile(NamedTuple):
    """One file of a bundled skill's folder, as ``plugin_files`` reads it."""

    #: The file's path from the folder, with forward slashes.
    relative: str
    content: bytes
    #: Whether the file has an executable bit (``st_mode & 0o111``), which its plugin skill file keeps.
    executable: bool = False


class SkillFolderTooLarge(ValueError):
    """A skill folder past the 8 MB limit per skill (``SKILL_MAX_BYTES``) or the file cap (``PLUGIN_SKILL_FILES_MAX``)
    that ``skill_folder_files`` reads it under."""


def bundle_skips_name(name: str) -> bool:
    """Whether a Factory bundle's copy of a skill folder leaves out the entry ``name`` at any level: a hidden one, as
    chat does, which takes in ``.git``, a linked worktree's ``.git`` file and the store's write temps."""
    return name.startswith(".")


def bundle_leaves_out_folder(folder: Path) -> bool:
    """Whether a skill's copy leaves out its subfolder ``folder``: a junction (Windows' folder link, which Python
    3.12 walks into), or a subfolder that holds a Factory ``SKILL.md``, which Codex discovers even inside a selected
    skill."""
    return folder.is_junction() or is_factory_guidance(folder, SKILL_FILE)


def skill_folder_files(folder: PinnedDir, *, document: bool = True, size: int = 0) -> list[FolderFile]:
    """Every file of the opened skill folder ``folder`` that a Factory bundle's copy takes (``bundle_skips_name``,
    ``bundle_leaves_out_folder``), binary ones included, by path, each with whether it has an executable bit. The
    walk goes through the opened folder's descriptor and opens each folder and file below it without following a
    link, so a link, or anything but a folder or a regular file, stays out. Without ``document``, the folder's own
    ``SKILL.md``, in any case as discovery finds it, stays out too, counted in ``size`` by the caller. Raises ``SkillFolderTooLarge`` once the bytes,
    ``size`` included, pass ``SKILL_MAX_BYTES``, or the files pass ``PLUGIN_SKILL_FILES_MAX``, the most a plugin
    skill carries beside its ``SKILL.md``. A failed read of a folder or a file raises, so a copy never leaves out a
    file it couldn't read."""
    files: list[FolderFile] = []
    total = size

    def visit(directory: PinnedDir, prefix: tuple[str, ...]) -> None:
        nonlocal total
        with dir_scandir(directory) as entries:
            names = sorted(entry.name for entry in entries)
        for name in names:
            parts = (*prefix, name)
            if bundle_skips_name(name) or (not document and not prefix and name.casefold() == SKILL_FILE.casefold()):
                continue
            try:
                info = dir_lstat(directory, name)
            except FileNotFoundError:
                continue
            if is_link(info=info):
                continue
            if stat.S_ISDIR(info.st_mode):
                if bundle_leaves_out_folder(directory.path / name):
                    continue
                try:
                    child = open_pinned_child(directory, name)
                except OSError as error:
                    if error.errno in _NOTHING_THERE:
                        continue
                    raise
                try:
                    visit(child, parts)
                finally:
                    child.close()
                continue
            if not stat.S_ISREG(info.st_mode):
                continue
            try:
                fd = dir_open(directory, name, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
            except OSError as error:
                if error.errno in _NOTHING_THERE:
                    continue
                raise
            try:
                opened = os.fstat(fd)
                if not stat.S_ISREG(opened.st_mode):
                    continue
                total += opened.st_size
                if total > SKILL_MAX_BYTES or len(files) == PLUGIN_SKILL_FILES_MAX:
                    raise SkillFolderTooLarge(f"The skill folder {directory.path.name!r} is past a skill's limits")
                content = b"".join(read_bounded(fd, opened.st_size))
            finally:
                os.close(fd)
            files.append(FolderFile(
                relative="/".join(parts), content=content, executable=bool(opened.st_mode & 0o111),
            ))

    visit(folder, ())
    return files


def select_plugin_files(*, found: Iterable[FolderFile]) -> PluginFiles:
    """Of a skill folder's files other than its ``SKILL.md``, in order, the ones a plugin skill can carry: UTF-8 text
    at a path ``PluginSkillFile`` takes, which refuses a code point this server's Unicode leaves unassigned, the first
    of the paths equal ignoring case, up to ``PLUGIN_SKILL_FILES_MAX``. Each other path goes in ``skipped``."""
    files: list[PluginSkillFile] = []
    skipped: list[str] = []
    taken: set[str] = set()
    for file in found:
        try:
            entry = PluginSkillFile(path=file.relative, text=file.content.decode("utf-8"), executable=file.executable)
        except (UnicodeDecodeError, ValidationError):
            skipped.append(file.relative)
            continue
        key = plugin_skill_file_path_key(path=file.relative)
        if key in taken or len(files) == PLUGIN_SKILL_FILES_MAX:
            skipped.append(file.relative)
            continue
        taken.add(key)
        files.append(entry)
    return PluginFiles(files=files, skipped=skipped)


def _plugin_rank(*, relative: str) -> tuple[int, str]:
    """Where the file at ``relative`` in a bundled skill's folder goes in its plugin skill's ``files``: first the
    replaced ``SKILL.md`` files a thin override follows, then the files of the team's skill that ``replaced/team.md``
    names, then the winner's own, each by path."""
    if relative in (REPLACED_BUILT_IN, REPLACED_TEAM):
        return 0, relative
    if relative.startswith(f"{REPLACED_TEAM_FOLDER}/"):
        return 1, relative
    return 2, relative


def plugin_files(*, folder: Path) -> PluginFiles:
    """``select_plugin_files`` over every file of a bundled skill's ``folder`` but its ``SKILL.md``, in
    ``_plugin_rank``'s order, so neither the file cap nor a folded path of the winner's takes the place of what the
    bundle puts beside it before the winner's own files, each with whether its mode has an executable bit. The Codex
    snapshot keeps the whole folder."""
    found = sorted(
        (
            (path.relative_to(folder).as_posix(), path)
            for path in folder.rglob("*") if path.is_file() and not path.is_symlink()
        ),
        key=lambda entry: _plugin_rank(relative=entry[0]),
    )
    return select_plugin_files(found=(
        FolderFile(relative=relative, content=path.read_bytes(), executable=bool(path.stat().st_mode & 0o111))
        for relative, path in found if relative != SKILL_FILE
    ))


def read_bundle(*, snapshot: Path) -> SkillBundle:
    """The bundle's list in a session's snapshot. Raises ``FileNotFoundError`` when the snapshot holds none, as for
    a session that launched before bundles, and any other read or validation error as it comes."""
    return SkillBundle.model_validate_json((snapshot / BUNDLE_FILE).read_bytes())


def pinned_manifest(snapshot: Path, expected: str | None = None, *, verify_files: bool = False) -> tuple[SkillBundle, str]:
    path = snapshot / BUNDLE_FILE
    if snapshot.is_symlink() or snapshot.is_junction() or not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("The pinned skill manifest is no longer in the session folder")
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError("The pinned skill manifest changed")
    bundle = SkillBundle.model_validate_json(content)
    if verify_files:
        verified_plugin_page(snapshot=snapshot, bundle=bundle, offset=0, limit=0, namespace_requires=False, verify_all=True)
    return bundle, digest


def hash_file_header(relative: str, *, size: int, executable: bool, version: int) -> bytes:
    """V1 hashed each path immediately followed by its bytes. V2 also pins their boundaries and executable bit."""
    path = relative.encode("utf-8")
    if version == 1:
        return path
    return len(path).to_bytes(4, "big") + path + size.to_bytes(8, "big") + bytes([executable])


def verified_plugin_page(*, snapshot: Path, bundle: SkillBundle, offset: int, limit: int,
                         namespace_requires: bool, verify_all: bool = False) -> list[PluginSkill]:
    """Check creation-time file hashes. A relaunch checks every page before committing the launch.
    Only the returned page's files are decoded for the plugin, from the bytes already checked."""
    result = []
    for index, skill in enumerate(bundle.skills):
        included = offset <= index < offset + limit
        if not included and not verify_all:
            continue
        folder = snapshot / skill.name
        if folder.is_symlink() or folder.is_junction() or not folder.is_dir():
            raise FileNotFoundError("A pinned skill folder is unavailable")
        digest = hashlib.sha256()
        files: list[FolderFile] = []
        markdown = None
        size = 0
        for path in sorted(folder.rglob("*")):
            info = path.lstat()
            if path.is_junction() or stat.S_ISLNK(info.st_mode):
                raise ValueError("A pinned skill file was replaced by a link")
            if stat.S_ISDIR(info.st_mode):
                continue
            if not stat.S_ISREG(info.st_mode) or size + info.st_size > BUNDLED_FOLDER_MAX_BYTES:
                raise ValueError("A pinned skill file is unavailable")
            with path.open("rb") as stream:
                content = stream.read(info.st_size + 1)
            if len(content) != info.st_size:
                raise ValueError("A pinned skill file changed during the read")
            size += len(content)
            relative = path.relative_to(folder).as_posix()
            executable = bool(info.st_mode & 0o111)
            digest.update(hash_file_header(relative, size=len(content), executable=executable, version=bundle.schema_version))
            digest.update(content)
            if included:
                if relative == SKILL_FILE:
                    markdown = content.decode("utf-8")
                else:
                    files.append(FolderFile(relative, content, executable))
        if digest.hexdigest() != skill.content_hash:
            raise ValueError("The pinned skill files changed")
        if included:
            if markdown is None:
                raise FileNotFoundError("The pinned skill document is unavailable")
            if namespace_requires:
                markdown = _plugin_requirements(markdown, skill.name)
            files.sort(key=lambda file: _plugin_rank(relative=file.relative))
            result.append(PluginSkill(name=skill.name, markdown=markdown, files=select_plugin_files(found=files).files))
    return result


def _mapping_pair(node: yaml.Node | None, key: str) -> tuple[yaml.Node, yaml.Node] | None:
    if isinstance(node, yaml.MappingNode):
        return next(((k, v) for k, v in reversed(node.value) if isinstance(k, yaml.ScalarNode) and k.value == key), None)
    return None


def _plugin_requirements(markdown: str, name: str) -> str:
    """Qualify the requirement names in the plugin's copy, retaining the surrounding YAML and body."""
    parsed = parse_skill_text(_universal_newlines(text=markdown), name)
    requires = parsed.metadata.get("cowork.requires", "") if parsed is not None else ""
    names = [part.strip() for part in requires.split(",") if part.strip()]
    if not names or all(part.startswith(FACTORY_PLUGIN_SKILL_PREFIX) for part in names):
        return markdown
    qualified = ", ".join(FACTORY_PLUGIN_SKILL_PREFIX + part.removeprefix(FACTORY_PLUGIN_SKILL_PREFIX) for part in names)
    split = _split(text=markdown)
    front = split.frontmatter
    root = yaml.compose(front, Loader=yaml.SafeLoader)
    metadata = _mapping_pair(root, "metadata")
    nested = _mapping_pair(metadata[1], "cowork.requires") if metadata else None
    effective_metadata = safe_load_cached(_universal_newlines(text=front)).get("metadata")
    in_metadata = isinstance(effective_metadata, dict) and "cowork.requires" in effective_metadata
    field = nested if in_metadata else _mapping_pair(root, "cowork.requires")
    encoded = json.dumps(qualified, ensure_ascii=False)
    tokens = yaml.scan(front)
    # PyYAML's scalar token positions exclude comments and anchors. An alias points back to its
    # defining node in the composed tree, so scope the edit to the value token after this key.
    if field and (not nested or metadata[1].start_mark.index >= metadata[0].end_mark.index):
        key, value = field
        properties = []
        for token in tokens:
            if token.start_mark.index < key.end_mark.index:
                continue
            if isinstance(token, (AnchorToken, TagToken)):
                properties.append(token)
            elif isinstance(token, (ScalarToken, AliasToken)):
                break
        start, end = token.start_mark.index, token.end_mark.index
        if isinstance(value, yaml.ScalarNode) and value.style in ("|", ">"):
            encoded += front[start:end][len(front[start:end].rstrip("\r\n")):]
        tail = front[end:]
        anchor = next((prop for prop in properties if isinstance(prop, AnchorToken)), None)
        if anchor is not None and isinstance(value, yaml.ScalarNode):
            # Move the original definition to its first use. Further aliases still resolve to
            # the same scalar, including its YAML type and the contents of a folded block.
            alias = next((t for t in tokens if isinstance(t, AliasToken) and t.value == anchor.value), None)
            if alias is not None:
                original = json.dumps(value.value, ensure_ascii=False)
                if value.tag != "tag:yaml.org,2002:str":
                    original = f"!<{value.tag}> {original}"
                tail = front[end:alias.start_mark.index] + f"&{anchor.value} {original}" + front[alias.end_mark.index:]
            else:
                properties.remove(anchor)
        prefix = front[:start]
        for prop in reversed(properties):
            prefix = prefix[:prop.start_mark.index] + prefix[prop.end_mark.index:]
        return split.opening + prefix + encoded + tail + split.rest
    # An aliased mapping needs a local override. Leave the anchor and its other users alone.
    pair = f"cowork.requires: {encoded}"
    if in_metadata and metadata and metadata[1].start_mark.index < metadata[0].end_mark.index:
        alias = next(t for t in tokens if t.start_mark.index >= metadata[0].end_mark.index and isinstance(t, AliasToken))
        start, end = alias.start_mark.index, alias.end_mark.index
        return split.opening + front[:start] + "{<<: " + front[start:end] + ", " + pair + "}" + front[end:] + split.rest
    # A YAML merge may supply the key without any local value. Insert an explicit override
    # in the receiving mapping while retaining each existing character.
    mapping = metadata[1] if in_metadata and metadata else root
    if in_metadata and not metadata:
        updated = effective_metadata | {"cowork.requires": qualified}
        pair = "metadata: " + yaml.safe_dump(updated, default_flow_style=True, width=float("inf")).rstrip()
    if mapping.flow_style:
        token = next(t for t in tokens if t.start_mark.index >= mapping.start_mark.index and isinstance(t, FlowMappingStartToken))
        position = token.end_mark.index
        insertion = pair + ", "
    else:
        mark = mapping.value[0][0].start_mark
        position = mark.index
        insertion = pair + split.opening[len(split.opening.rstrip("\r\n")):] + " " * mark.column
    return split.opening + front[:position] + insertion + front[position:] + split.rest


def bundle_plugin_skills(
    *, snapshot: Path, bundle: SkillBundle, namespace_requires: bool = False, offset: int = 0, limit: int | None = None,
) -> list[PluginSkill]:
    """The Claude Code plugin skills of ``bundle`` in ``snapshot``, in the bundle's order: each winner's ``SKILL.md``
    and the files ``plugin_files`` keeps."""
    skills = []
    if offset < 0 or (limit is not None and limit < 0):
        raise ValueError("A bundle page needs a non-negative offset and limit")
    end = offset + limit if limit is not None else None
    for bundled in bundle.skills[offset:end]:
        folder = snapshot / bundled.name
        markdown = (folder / SKILL_FILE).read_bytes().decode("utf-8")
        if namespace_requires:
            markdown = _plugin_requirements(markdown, bundled.name)
        skills.append(PluginSkill(
            name=bundled.name, markdown=markdown,
            files=plugin_files(folder=folder).files,
        ))
    return skills
