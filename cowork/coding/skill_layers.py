"""The layers a Factory agent's skill comes from, and the bundle its launch holds.

For each of an agent's skill names, the highest layer that holds the name wins, in ``SKILL_LAYERS``'s order: the
operator's managed skills, the user's own skills in Cowork's Skills library, the team's Git skill sources switched on
for the Project, at each source's applied revision, and the shipped built-in. A skill joins a layer above the built-in
only from a folder named for the name whose ``cowork.builtin`` names it too, so a chat skill that merely shares the
name stays out. A skill above the built-in that holds a name but can't be read refuses the launch
(``SkillUnavailable``) rather than leaving the name to a lower layer. ``SkillRuntimeResolver``
(``cowork.coding.skill_runtime``) copies each winner's whole folder into the session's snapshot, puts the built-in it
replaced beside it as ``replaced/built-in.md`` and the team's skill it replaced as ``replaced/team.md`` with its other
files under ``replaced/team/``, writes the bundle's ``SKILL.md`` (``bundled_skill_markdown``) and writes the bundle's
list (``SkillBundle``) as ``bundle.json``.
"""

from __future__ import annotations

import errno
import logging
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal, NamedTuple, get_args

import yaml
from anton.core.tools.skill_format import SKILL_FILE, parse_skill_text
from anton.core.utils.yaml_cache import safe_load_cached
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cowork.factory.contract import (
    PLUGIN_SKILL_FILES_MAX, PluginSkill, PluginSkillFile, PluginSkillName, plugin_skill_file_path_key,
)
from cowork.coding.workspace import GitRunner, WorkspaceError
from cowork.factory.lineage import CheckoutUnreadable, checkout_head
from cowork.factory.starter_skills import FACTORY_BUILTIN_ORIGIN
from cowork.managed import ManagedSkills, readonly_skill_dirs
from cowork.models.skill import Skill
from cowork.services.skills import SkillService, reaches_project

logger = logging.getLogger(__name__)

#: Where a Factory skill's name can come from, highest first. The first layer here that holds a name wins.
SkillLayer = Literal["managed", "yours", "team", "built_in"]
SKILL_LAYERS: tuple[SkillLayer, ...] = get_args(SkillLayer)
#: The source each layer names in the bundle's list. A team skill names its Git skill source instead.
LAYER_SOURCE_NAMES: Mapping[SkillLayer, str] = {"managed": "Managed", "yours": "Yours", "built_in": "MindsHub"}

#: The bundle's list, beside the skill folders in the session's snapshot.
BUNDLE_FILE = "bundle.json"
#: The folder of a winner's bundled copy that holds the skills it replaced, which the bundle's files take over.
REPLACED_FOLDER = "replaced"
#: The shipped ``SKILL.md`` a winner above the built-in replaced, in the winner's bundled folder.
REPLACED_BUILT_IN = f"{REPLACED_FOLDER}/built-in.md"
#: The team's ``SKILL.md`` a winner above the team layer replaced, in the winner's bundled folder. A path it names,
#: such as ``references/lint.md``, sits under ``REPLACED_TEAM_FOLDER`` rather than beside it or the winner's own files,
#: so a thin override of a team skill says "Follow `replaced/team.md`; the files it names are under `replaced/team/`".
REPLACED_TEAM = f"{REPLACED_FOLDER}/team.md"
#: The other files of the team's skill a winner above the team layer replaced, in the winner's bundled folder, so a
#: path the team's ``SKILL.md`` names, such as ``references/lint.md``, is at ``replaced/team/references/lint.md``.
REPLACED_TEAM_FOLDER = f"{REPLACED_FOLDER}/team"
#: The metadata keys a winner that leaves one out takes from the next layer below that has it.
CASCADED_KEYS = ("cowork.agents", "cowork.requires")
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

    def __post_init__(self) -> None:
        if (self.layer == "team") != (self.team_source is not None):
            raise ValueError("A team skill names its team source, and a skill of another layer names none")

    @property
    def source_name(self) -> str:
        """The source the bundle's list names for the skill."""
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

    schema_version: Literal[1] = 1
    skills: list[BundledSkill]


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


def _claims(*, metadata: Mapping[str, str], name: str) -> bool:
    return metadata.get(FACTORY_BUILTIN_ORIGIN) == name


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
    if skill is None or skill.name != name or not skill.metadata.get("version") or not skill.description.strip():
        raise ValueError(f"Invalid packaged Factory skill: {name}")
    return LayerCandidate(
        layer="built_in", folder=folder, metadata=skill.metadata, description=skill.description,
        version=skill.metadata["version"], document=content,
    )


def _managed_candidate(*, name: str, layers: SkillLayers) -> LayerCandidate | None:
    managed = layers.managed
    if managed is None:
        return None
    if managed.skills.listing_error is not None:
        # Unlisted, any of the agent's names may be the operator's, and the start check refuses a lost root too
        # (``server._refuse_unreadable_managed_stores``), so the layer fails closed.
        raise SkillUnavailable(name=name, layer="managed") from managed.skills.listing_error
    # A reserved name whose folder the listing couldn't read is read here, so its failure refuses with its cause.
    if name not in managed.skills.reserved or name in managed.off:
        return None
    folder = managed.root / name
    with _refusing(name=name, layer="managed"):
        document = _read_document(folder=folder)
    if document is None:
        return None
    skill = document.skill
    if not _claims(metadata=skill.metadata, name=name) or not skill.enabled:
        return None
    return LayerCandidate(
        layer="managed", folder=folder, metadata=skill.metadata, description=skill.description,
        version=skill.metadata.get("version") or None, document=document.content,
    )


def _own_candidate(*, name: str, layers: SkillLayers) -> LayerCandidate | None:
    own = layers.own
    if own is None:
        return None
    # The Skills library hides a skill of the user's under a name the managed folder holds, and chat never links it
    # (``SkillService.list_visible_skills``), so it never joins in Factory either.
    if layers.managed is not None and name in layers.managed.skills.reserved:
        return None
    folder = own.root / name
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
            return None
        skill = document.skill
        if not _claims(metadata=skill.metadata, name=name) or not skill.enabled:
            return None
        if not reaches_project(skill, project_name=layers.project_name):
            return None
        if own.is_shipped_copy(slug=name):
            return None
    return LayerCandidate(
        layer="yours", folder=folder, metadata=skill.metadata, description=skill.description,
        version=skill.updated_at.isoformat() if skill.updated_at else None, document=document.content,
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
            if document is None or not _claims(metadata=document.skill.metadata, name=name):
                continue
            skill = document.skill
            return LayerCandidate(
                layer="team", folder=folder, metadata=skill.metadata, description=skill.description,
                version=source.applied_revision, document=document.content, team_source=source,
            )
    return None


def layer_candidates(*, name: str, layers: SkillLayers, built_in: LayerCandidate) -> list[LayerCandidate]:
    """Every layer that holds ``name``, highest first. The built-in is always last. Raises ``SkillUnavailable`` for
    a layer whose skill of ``name`` can't be read, whichever layer wins."""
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


def bundled_skill_markdown(*, name: str, winner: LayerCandidate, below: Sequence[LayerCandidate]) -> str:
    """The bundle's ``SKILL.md`` for ``winner``, the skill of ``name`` that won over ``below``: the text its layer's
    reader read, adapted (``adapt_skill_markdown``). Its frontmatter ``name`` is ``name``, which Claude Code and
    Codex list the skill by. Each of ``CASCADED_KEYS`` and a description it leaves out come from the layers it
    inherits from: every layer below, except that the operator's managed skill takes them from the built-in alone,
    so no person's layer changes the operator's policy. Raises ``UnicodeError`` and ``SkillFrontmatterError``."""
    sources = [layer for layer in below if winner.layer != "managed" or layer.layer == "built_in"]
    return adapt_skill_markdown(
        text=winner.document.decode("utf-8"), name=name,
        inherit=inherited_metadata(winner=winner.metadata, below=[layer.metadata for layer in sources]),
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
    bundle; and with each ``inherit`` key added to ``metadata``. The frontmatter is the YAML mapping, dumped again,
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


def bundle_plugin_skills(*, snapshot: Path, bundle: SkillBundle) -> list[PluginSkill]:
    """The Claude Code plugin skills of ``bundle`` in ``snapshot``, in the bundle's order: each winner's ``SKILL.md``
    and the files ``plugin_files`` keeps."""
    skills = []
    for bundled in bundle.skills:
        folder = snapshot / bundled.name
        skills.append(PluginSkill(
            name=bundled.name, markdown=(folder / SKILL_FILE).read_bytes().decode("utf-8"),
            files=plugin_files(folder=folder).files,
        ))
    return skills
