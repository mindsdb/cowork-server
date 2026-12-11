"""The layers a Factory agent's skill comes from, and the bundle its launch holds.

For each of an agent's skill names, the highest layer that holds the name wins, in ``SKILL_LAYERS``'s order: the
operator's managed skills, the user's own skills in Cowork's Skills library, the team's Git skill sources switched on
for the Project, at each source's applied revision, and the shipped built-in. A skill joins a layer above the built-in
only from a folder named for the name whose ``cowork.builtin`` names it too, so a chat skill that merely shares the
name stays out. ``SkillRuntimeResolver`` (``cowork.coding.skill_runtime``) copies each winner's whole folder into the
session's snapshot, puts the built-in it replaced beside it as ``replaced/built-in.md`` and the team's skill it
replaced as ``replaced/team.md``, adapts the copy's ``SKILL.md`` (``adapt_skill_markdown``) and writes the bundle's
list (``SkillBundle``) as ``bundle.json``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Literal, NamedTuple, get_args

import yaml
from anton.core.tools.skill_format import SKILL_FILE, parse_skill_dir, parse_skill_text
from anton.core.utils.yaml_cache import safe_load_cached
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cowork.factory.contract import (
    PLUGIN_SKILL_FILES_MAX, PluginSkill, PluginSkillFile, PluginSkillName, plugin_skill_file_path_key,
)
from cowork.factory.starter_skills import FACTORY_BUILTIN_ORIGIN
from cowork.services.skills import SkillNotFoundError, SkillService, reaches_project

#: Where a Factory skill's name can come from, highest first. The first layer here that holds a name wins.
SkillLayer = Literal["managed", "yours", "team", "built_in"]
SKILL_LAYERS: tuple[SkillLayer, ...] = get_args(SkillLayer)
#: The source each layer names in the bundle's list. A team skill names its Git skill source instead.
LAYER_SOURCE_NAMES: Mapping[SkillLayer, str] = {"managed": "Managed", "yours": "Yours", "built_in": "MindsHub"}

#: The bundle's list, beside the skill folders in the session's snapshot.
BUNDLE_FILE = "bundle.json"
#: The shipped ``SKILL.md`` a winner above the built-in replaced, in the winner's bundled folder.
REPLACED_BUILT_IN = "replaced/built-in.md"
#: The team's ``SKILL.md`` a winner above the team layer replaced, in the winner's bundled folder.
REPLACED_TEAM = "replaced/team.md"
#: The metadata keys a winner that leaves one out takes from the next layer below that has it.
CASCADED_KEYS = ("cowork.agents", "cowork.requires")
#: Claude Code keeps a skill with this key set out of the agent's own reach, so the bundle's copy drops it.
DISABLE_MODEL_INVOCATION = "disable-model-invocation"


class TeamLayerSource(BaseModel):
    """One team Git skill source switched on for the Project, read at its applied revision."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    name: str
    applied_revision: str
    #: The source's clone, whose working tree sits at ``applied_revision`` (``SkillLibraryService.cache_for``).
    cache: Path
    #: The Project's switched-on paths in the source, such as ``skills/kickoff-ticket/SKILL.md``.
    enabled_paths: frozenset[str]


@dataclass(frozen=True)
class SkillLayers:
    """What the layers above the built-in read. With nothing set, a name resolves to the built-in alone."""

    #: The operator's managed skills, by folder name (``ManagedFolder.skill_dirs``).
    managed: Mapping[str, Path] = field(default_factory=dict)
    #: The user's own Skills library; None where the server holds no single user's store, as in org mode.
    own: SkillService | None = None
    #: The Project's name, which a skill's ``projects`` names to limit it to that Project (``reaches_project``).
    project_name: str | None = None
    #: The team's Git skill sources switched on for the Project. One Project switches on at most one team skill of
    #: a name across its sources (``SkillLibraryService``), so at most one of them holds a name.
    team: tuple[TeamLayerSource, ...] = ()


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
    #: The team source a team skill comes from; None in every other layer.
    team_source: TeamLayerSource | None = None

    @property
    def source_name(self) -> str:
        """The source the bundle's list names for the skill."""
        return self.team_source.name if self.team_source is not None else LAYER_SOURCE_NAMES[self.layer]


class BundledSkill(BaseModel):
    """One winner in the bundle's list."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: PluginSkillName
    layer: SkillLayer
    source_name: str
    #: The winner's version, or its content hash when it carries none.
    version: str
    #: The lower layers that also held the name, highest first.
    replaced: list[SkillLayer] = Field(default_factory=list)
    #: The folder's files a Claude Code plugin leaves out (``plugin_files``), by relative path.
    skipped_files: list[str] = Field(default_factory=list)
    content_hash: str


class SkillBundle(BaseModel):
    """The bundle's list, as ``bundle.json`` holds it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    skills: list[BundledSkill]


def _claims(metadata: Mapping[str, str], name: str) -> bool:
    return metadata.get(FACTORY_BUILTIN_ORIGIN) == name


def shipped_candidate(*, name: str, folder: Path) -> tuple[LayerCandidate, bytes]:
    """The built-in ``name`` in its packaged ``folder``, and its ``SKILL.md``'s bytes. Raises ``ValueError`` for a
    package that lacks the file, names another skill or carries no version."""
    try:
        content = (folder / SKILL_FILE).read_bytes()
        text = content.decode("utf-8")
    except (OSError, UnicodeError) as error:
        raise ValueError(f"Invalid packaged Factory skill: {name}") from error
    skill = parse_skill_text(_universal_newlines(text), folder.name)
    if skill is None or skill.name != name or not skill.metadata.get("version"):
        raise ValueError(f"Invalid packaged Factory skill: {name}")
    candidate = LayerCandidate(
        layer="built_in", folder=folder, metadata=skill.metadata, description=skill.description,
        version=skill.metadata["version"],
    )
    return candidate, content


def _managed_candidate(*, name: str, layers: SkillLayers) -> LayerCandidate | None:
    folder = layers.managed.get(name)
    if folder is None:
        return None
    skill = parse_skill_dir(folder)
    if skill is None or not _claims(skill.metadata, name):
        return None
    return LayerCandidate(
        layer="managed", folder=folder, metadata=skill.metadata, description=skill.description,
        version=skill.metadata.get("version") or None,
    )


def _own_candidate(*, name: str, layers: SkillLayers) -> LayerCandidate | None:
    own = layers.own
    if own is None:
        return None
    try:
        skill = own.get_skill(name)
    except SkillNotFoundError:
        return None
    if not _claims(skill.metadata, name) or not skill.enabled:
        return None
    if not reaches_project(skill, project_name=layers.project_name):
        return None
    # A seeded copy that still matches the shipped one is the built-in.
    if own.is_packaged_skill(skill):
        return None
    return LayerCandidate(
        layer="yours", folder=own.root / name, metadata=skill.metadata, description=skill.description,
        version=skill.updated_at.isoformat() if skill.updated_at else None,
    )


def _team_candidate(*, name: str, layers: SkillLayers) -> LayerCandidate | None:
    for source in layers.team:
        for path in sorted(source.enabled_paths):
            relative = PurePosixPath(path)
            if relative.name != SKILL_FILE or relative.parent.name != name:
                continue
            folder = source.cache / relative.parent
            # The repository's own symlinks stay out, as Code mode's discovery (``discover_guidance_items``) leaves
            # them.
            if folder.is_symlink() or (folder / SKILL_FILE).is_symlink():
                continue
            if not folder.resolve().is_relative_to(source.cache.resolve()):
                continue
            skill = parse_skill_dir(folder)
            if skill is None or not _claims(skill.metadata, name):
                continue
            return LayerCandidate(
                layer="team", folder=folder, metadata=skill.metadata, description=skill.description,
                version=source.applied_revision, team_source=source,
            )
    return None


def layer_candidates(*, name: str, layers: SkillLayers, built_in: LayerCandidate) -> list[LayerCandidate]:
    """Every layer that holds ``name``, highest first. The built-in is always last."""
    found: dict[SkillLayer, LayerCandidate | None] = {
        "managed": _managed_candidate(name=name, layers=layers),
        "yours": _own_candidate(name=name, layers=layers),
        "team": _team_candidate(name=name, layers=layers),
        "built_in": built_in,
    }
    return [candidate for layer in SKILL_LAYERS if (candidate := found[layer]) is not None]


def inherited_metadata(*, winner: Mapping[str, str], below: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Each of ``CASCADED_KEYS`` the winner leaves out, with its value in the next layer below that has it. A key
    present with an empty value counts as present, so it clears the key for every layer under it."""
    inherited: dict[str, str] = {}
    for key in CASCADED_KEYS:
        if key in winner:
            continue
        source = next((metadata for metadata in below if key in metadata), None)
        if source is not None:
            inherited[key] = source[key]
    return inherited


class SkillFrontmatterError(ValueError):
    """A ``SKILL.md`` whose frontmatter the bundle's copy can't be made from."""


class SkillUnavailable(Exception):
    """A skill above the built-in that holds one of the agent's names can't go in the bundle: it is over the
    snapshot limit or can't be read."""

    def __init__(self, *, name: str, layer: SkillLayer) -> None:
        super().__init__(f"The {layer} skill {name!r} can't go in the bundle")
        self.name = name
        self.layer = layer


# A line that opens or closes the frontmatter, as Anton's ``parse_skill_text`` reads it after its universal-newline
# read, here on the text's own newlines.
_DELIMITER = re.compile(r"---[^\S\r\n]*(?:\r\n|\r|\n|\Z)")
_NEWLINE = re.compile(r"\r\n|\r|\n")


def _universal_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


class _Split(NamedTuple):
    """A ``SKILL.md`` at its frontmatter's delimiters."""

    #: The opening delimiter's line.
    opening: str
    #: The YAML between the delimiters.
    frontmatter: str
    #: The closing delimiter's line and the body after it.
    rest: str


def _split(text: str) -> _Split:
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


def adapt_skill_markdown(text: str, *, inherit: Mapping[str, str]) -> str:
    """The bundle's copy of a winner's ``SKILL.md``: without ``disable-model-invocation``, top-level or in
    ``metadata``, so the agent can load every skill in its bundle, and with each ``inherit`` key added to
    ``metadata``. The frontmatter is the YAML mapping, dumped again, so Claude Code's own top-level keys stay where
    they are and only comments and quoting change. The closing delimiter and the body keep their bytes, and a text
    with nothing to change is returned as it is.

    Raises ``SkillFrontmatterError`` for a text with no frontmatter, a frontmatter that is no YAML mapping, a
    ``metadata`` that is no mapping when a key goes in it, and a result Anton doesn't read back as the change."""
    split = _split(text)
    try:
        data = safe_load_cached(_universal_newlines(split.frontmatter))
    except yaml.YAMLError as error:
        raise SkillFrontmatterError("SKILL.md's frontmatter is no YAML") from error
    if not isinstance(data, dict):
        raise SkillFrontmatterError("SKILL.md's frontmatter is no mapping")
    metadata = data.get("metadata")
    nested = isinstance(metadata, dict) and DISABLE_MODEL_INVOCATION in metadata
    if DISABLE_MODEL_INVOCATION not in data and not nested and not inherit:
        return text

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
    parsed = parse_skill_text(_universal_newlines(result), "skill")
    if (parsed is None or DISABLE_MODEL_INVOCATION in parsed.metadata
            or any(parsed.metadata.get(key) != value for key, value in inherit.items())):
        raise SkillFrontmatterError("Could not adapt SKILL.md's frontmatter for the bundle")
    return result


class PluginFiles(NamedTuple):
    """A bundled skill folder's files for its Claude Code plugin skill, and the paths left out."""

    files: list[PluginSkillFile]
    skipped: list[str]


def select_plugin_files(found: Iterable[tuple[str, bytes]]) -> PluginFiles:
    """Of a skill folder's files other than its ``SKILL.md``, by relative path in order, the ones a plugin skill can
    carry: UTF-8 text at a path ``PluginSkillFile`` takes, the first of the paths equal ignoring case, up to
    ``PLUGIN_SKILL_FILES_MAX``. Each other path goes in ``skipped``."""
    files: list[PluginSkillFile] = []
    skipped: list[str] = []
    taken: set[str] = set()
    for relative, content in found:
        try:
            entry = PluginSkillFile(path=relative, text=content.decode("utf-8"))
        except (UnicodeDecodeError, ValidationError):
            skipped.append(relative)
            continue
        key = plugin_skill_file_path_key(relative)
        if key in taken or len(files) == PLUGIN_SKILL_FILES_MAX:
            skipped.append(relative)
            continue
        taken.add(key)
        files.append(entry)
    return PluginFiles(files=files, skipped=skipped)


def plugin_files(folder: Path) -> PluginFiles:
    """``select_plugin_files`` over every file of a bundled skill's ``folder`` but its ``SKILL.md``, sorted by path.
    The Codex snapshot keeps the whole folder."""
    found = sorted(
        (path.relative_to(folder).as_posix(), path)
        for path in folder.rglob("*") if path.is_file() and not path.is_symlink()
    )
    return select_plugin_files((relative, path.read_bytes()) for relative, path in found if relative != SKILL_FILE)


def read_bundle(snapshot: Path) -> SkillBundle:
    """The bundle's list in a session's snapshot. Raises ``FileNotFoundError`` when the snapshot holds none, as for
    a session that launched before bundles, and any other read or validation error as it comes."""
    return SkillBundle.model_validate_json((snapshot / BUNDLE_FILE).read_bytes())


def bundle_plugin_skills(*, snapshot: Path, bundle: SkillBundle) -> list[PluginSkill]:
    """The Claude Code plugin skills of ``bundle`` in ``snapshot``, in the bundle's order: each winner's ``SKILL.md``
    and the files ``plugin_files`` keeps."""
    skills = []
    for bundled in bundle.skills:
        folder = snapshot / bundled.name
        skills.append(PluginSkill(
            name=bundled.name, markdown=(folder / SKILL_FILE).read_bytes().decode("utf-8"),
            files=plugin_files(folder).files,
        ))
    return skills
