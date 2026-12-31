"""A Factory agent's skills resolve through the managed, yours, team and built-in layers into the session's bundle."""

import errno
import json
import logging
import os
import shutil
import stat
import unicodedata
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import NamedTuple, get_args
from unittest.mock import Mock

import pytest
from anton.core.tools.skill_format import parse_skill_dir, parse_skill_text

from cowork.coding.skill_layers import (
    BUNDLE_FILE,
    LAYER_SOURCE_NAMES,
    REPLACED_BUILT_IN,
    REPLACED_TEAM,
    REPLACED_TEAM_FOLDER,
    FolderFile,
    LayerCandidate,
    ManagedLayer,
    SkillBundle,
    SkillFrontmatterError,
    SkillLayers,
    SkillUnavailable,
    THIN_HEADER,
    TeamLayerSource,
    adapt_skill_markdown,
    bundle_plugin_skills,
    inherited_metadata,
    plugin_files,
    read_bundle,
    select_plugin_files,
    shipped_candidate,
    verified_plugin_page,
)
from cowork.coding import skill_runtime
from cowork.coding.project_models import CodeProject
from cowork.coding.skill_models import (
    SKILL_LIBRARY_FOLDER,
    SNAPSHOTS_FOLDER,
    ProjectSkillSource,
    SkillResolution,
    TeamSkillSource,
)
from cowork.coding.skill_runtime import SkillRuntimeResolver, SnapshotTooLarge
from cowork.common import paths
from cowork.common.settings import get_app_settings
from cowork.common.structured_logging import make_formatter
from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory.contract import PLUGIN_SKILL_FILES_MAX, PluginSkill
from cowork.factory.starter_skills import FACTORY_BUILTIN_ORIGIN, starter_skill_names
from cowork.factory.work_item_contracts import FlowAgent, WorkKind
from cowork.managed import ManagedFolder
from cowork.schemas.skills import FactorySkillFields
from cowork.services import skills as skill_service
from cowork.services.skills import BUILTIN_RUNTIME_SIDECAR, BUILTIN_SKILLS_DIR, CodeSkillService, SkillService

NAME = "review-own-pr"
BUILT_IN = shipped_candidate(name=NAME, folder=BUILTIN_SKILLS_DIR / NAME)
SHIPPED = BUILT_IN.document
#: The built-in's own cascaded key, which a winner above it without one takes.
SHIPPED_REQUIRES = BUILT_IN.metadata["cowork.requires"]
#: POSIX modes stop no read of root's.
POSIX_MODES = pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="POSIX modes, enforced for non-root")
#: Making a link on Windows needs a privilege or Developer Mode, which a runner needn't hold.
LINKS = pytest.mark.skipif(os.name == "nt", reason="A link on Windows needs a privilege or Developer Mode")
ORIGINS = {"managed": "team", "yours": "personal", "built_in": "built_in"}
#: A team source's applied revision, and where its clone holds the skill.
REVISION = "a" * 40
TEAM_PATH = f"skills/{NAME}/SKILL.md"


@pytest.fixture(autouse=True)
def isolated_stores(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("COWORK_SKILLS_DIR", str(tmp_path / "skills"))
    get_app_settings.cache_clear()
    yield
    get_app_settings.cache_clear()


@pytest.fixture
def own() -> SkillService:
    return SkillService(LOCAL_SCOPE)


@pytest.fixture
def managed(tmp_path) -> ManagedFolder:
    folder = ManagedFolder.at(tmp_path / "managed")
    folder.skills_dir.mkdir(parents=True)
    return folder


@pytest.fixture
def resolver(tmp_path) -> SkillRuntimeResolver:
    return SkillRuntimeResolver(Mock(root=tmp_path / "library"))


def skill_md(
    *, name: str, claims: str | None = NAME, metadata: Mapping[str, str] | None = None, top: str = "",
    body: str = "Their own instructions.",
) -> str:
    entries = ({FACTORY_BUILTIN_ORIGIN: claims} if claims else {}) | dict(metadata or {})
    block = "metadata:\n" + "".join(f"  {key}: {json.dumps(value)}\n" for key, value in entries.items())
    return f"---\nname: {name}\ndescription: Their take on it.\n{top}{block if entries else ''}---\n\n{body}\n"


def write(folder: Path, *, text: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "SKILL.md"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


@pytest.fixture
def team_cache(tmp_path) -> Path:
    """A team source's clone, whose HEAD is the applied revision, as Apply leaves it."""
    cache = tmp_path / "team"
    (cache / ".git").mkdir(parents=True)
    (cache / ".git" / "HEAD").write_text(f"{REVISION}\n", encoding="utf-8", newline="\n")
    return cache


def team_of(cache: Path, *enabled_paths: str) -> TeamLayerSource:
    return TeamLayerSource(
        source_id="team-source", name="Team standards", applied_revision=REVISION, cache=cache,
        enabled_paths=frozenset(enabled_paths),
    )


def layers_of(
    *, managed: ManagedFolder, own: SkillService, project_name: str | None = "alpha",
    team: TeamLayerSource | None = None, off: frozenset[str] = frozenset(),
) -> SkillLayers:
    return SkillLayers(
        managed=ManagedLayer.read(root=managed.skills_dir, off=off), own=own, project_name=project_name,
        team=(team,) if team is not None else (),
    )


class Resolved(NamedTuple):
    resolution: SkillResolution
    bundle: SkillBundle
    snapshot: Path


def resolve(
    resolver: SkillRuntimeResolver, *, layers: SkillLayers = SkillLayers(), names: tuple[str, ...] = (NAME,),
    session_id: str = "session",
) -> Resolved:
    resolution = resolver.resolve(session_id, None, factory_skill_names=names, factory_layers=layers)
    return Resolved(resolution, resolver.factory_bundle(session_id), resolver.snapshots / session_id)


def files_of(folder: Path) -> dict[str, bytes]:
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in folder.rglob("*") if path.is_file()}


@pytest.mark.parametrize(("present", "winner", "replaced"), [
    # The user's own skill under a name the managed folder holds stays out, as the Skills library hides it.
    (("managed", "yours"), "managed", ["built_in"]),
    (("managed",), "managed", ["built_in"]),
    (("yours",), "yours", ["built_in"]),
    ((), "built_in", []),
])
def test_the_highest_layer_that_holds_the_name_wins(resolver, own, managed, present, winner, replaced):
    folders = {"managed": managed.skills_dir / NAME, "yours": own.root / NAME}
    for layer in present:
        write(folders[layer], text=skill_md(name=NAME, metadata={"cowork.requires": ""}, body=f"The {layer} take."))
    resolution, bundle, snapshot = resolve(resolver, layers=layers_of(managed=managed, own=own))

    [bundled] = bundle.skills
    assert (bundled.name, bundled.layer, bundled.replaced) == (NAME, winner, replaced)
    assert bundled.source_name == LAYER_SOURCE_NAMES[winner]
    assert bundled.version == (BUILT_IN.version if winner == "built_in" else bundled.content_hash)
    [item] = resolution.items
    assert (item.id, item.origin, item.source_name, item.version) == (
        f"factory:{NAME}", ORIGINS[winner], LAYER_SOURCE_NAMES[winner], bundled.version,
    )
    assert item.factory_snapshot and resolution.roots == [str(snapshot)]
    copied = snapshot / NAME
    if winner == "built_in":
        assert files_of(copied) == {"SKILL.md": SHIPPED}
    else:
        assert f"The {winner} take." in (copied / "SKILL.md").read_text(encoding="utf-8")
        assert (copied / REPLACED_BUILT_IN).read_bytes() == SHIPPED
    assert json.loads((snapshot / BUNDLE_FILE).read_text(encoding="utf-8"))["schema_version"] == 1


@pytest.mark.parametrize("layer", ["managed", "yours"])
@pytest.mark.parametrize(("folder", "claims"), [
    # A renamed copy of the built-in never joins under the built-in's name.
    ("their-review", NAME),
    # A chat skill that only shares the name.
    (NAME, None),
    (NAME, "small-fix"),
])
def test_a_skill_joins_a_layer_only_in_a_folder_of_the_name_that_claims_it(
    resolver, own, managed, layer, folder, claims,
):
    root = managed.skills_dir if layer == "managed" else own.root
    write(root / folder, text=skill_md(name=folder, claims=claims))
    _, bundle, snapshot = resolve(resolver, layers=layers_of(managed=managed, own=own))
    assert [skill.layer for skill in bundle.skills] == ["built_in"]
    assert files_of(snapshot / NAME) == {"SKILL.md": SHIPPED}


@pytest.mark.parametrize(("projects", "project_name", "joins"), [
    (None, "alpha", True),
    ("beta, alpha", "alpha", True),
    ("beta", "alpha", False),
    # A Project this store doesn't hold has no name, so only a skill for every Project reaches it.
    ("alpha", None, False),
    (None, None, True),
])
def test_your_skill_joins_only_where_its_projects_reach(resolver, own, managed, projects, project_name, joins):
    write(own.root / NAME, text=skill_md(name=NAME, metadata={"projects": projects} if projects else None))
    _, bundle, _ = resolve(resolver, layers=layers_of(managed=managed, own=own, project_name=project_name))
    assert bundle.skills[0].layer == ("yours" if joins else "built_in")


def test_your_turned_off_skill_leaves_the_built_in(resolver, own, managed):
    write(own.root / NAME, text=skill_md(name=NAME, metadata={"enabled": "false"}))
    _, bundle, _ = resolve(resolver, layers=layers_of(managed=managed, own=own))
    assert bundle.skills[0].layer == "built_in"


OLDER = SHIPPED.replace(b"Verify the Factory", b"Check the Factory")


def _seeded(*, own: SkillService, body: bytes = SHIPPED, beside: Mapping[str, str] | None = None) -> Path:
    folder = own.root / NAME
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_bytes(body)
    for name, text in {BUILTIN_RUNTIME_SIDECAR: '{"uses": 3}', **(beside or {})}.items():
        (folder / name).write_text(text, encoding="utf-8", newline="\n")
    return folder


@pytest.mark.parametrize(("body", "beside"), [
    pytest.param(SHIPPED, None, id="as_seeded"),
    # Finder's folder file, from a plain visit, and an interrupted save's temp.
    pytest.param(SHIPPED, {".DS_Store": "\x00Bud1", ".SKILL.md.abc123.tmp": "half"}, id="with_dot_files"),
    # An older shipped version, which a failed boot refresh left behind.
    pytest.param(OLDER, None, id="older_shipped_version"),
])
def test_a_seeded_copy_of_the_built_in_is_the_built_in(resolver, own, managed, monkeypatch, body, beside):
    shipped = skill_service.shipped_builtin_fingerprints(NAME)
    older = skill_service.fingerprint_skill_files({"SKILL.md": OLDER})
    monkeypatch.setattr(skill_service, "shipped_builtin_fingerprints", lambda slug: shipped | {older})
    _seeded(own=own, body=body, beside=beside)
    _, bundle, snapshot = resolve(resolver, layers=layers_of(managed=managed, own=own))
    assert (bundle.skills[0].layer, bundle.skills[0].replaced) == ("built_in", [])
    assert files_of(snapshot / NAME) == {"SKILL.md": SHIPPED}


def test_a_seeded_copy_turned_off_and_on_and_given_projects_is_still_the_built_in(resolver, own, managed):
    """A switch or a Projects pick rewrites the whole file with the store's bookkeeping, and is no edit."""
    _seeded(own=own)
    own.update_skill(NAME, enabled=False)
    own.update_skill(NAME, enabled=True, projects=["alpha"])
    assert (own.root / NAME / "SKILL.md").read_bytes() != SHIPPED
    _, bundle, snapshot = resolve(resolver, layers=layers_of(managed=managed, own=own))
    assert (bundle.skills[0].layer, files_of(snapshot / NAME)) == ("built_in", {"SKILL.md": SHIPPED})


@pytest.mark.parametrize(("listed", "layer"), [(True, "built_in"), (False, "yours")])
def test_an_older_seeded_copy_turned_off_and_on_counts_as_the_version_it_was_seeded_from(
    resolver, own, managed, monkeypatch, listed, layer,
):
    """The store rewrote the copy while an older version was current, so its bytes match no shipped version. Once
    the store's bookkeeping is left out, its skill matches the version the manifest lists, and the current built-in
    runs. A text no shipped version holds is the user's."""
    shipped = skill_service.shipped_skill_fingerprints(slug=NAME)
    older = skill_service.shipped_skill_fingerprint(slug=NAME, document=OLDER)
    assert older is not None and older not in shipped
    monkeypatch.setattr(
        skill_service, "shipped_skill_fingerprints", lambda *, slug: shipped | ({older} if listed else set()),
    )
    _seeded(own=own, body=OLDER)
    own.update_skill(NAME, enabled=False)
    own.update_skill(NAME, enabled=True, projects=["alpha"])
    assert own.is_shipped_copy(slug=NAME) is listed
    _, bundle, snapshot = resolve(resolver, layers=layers_of(managed=managed, own=own))
    assert bundle.skills[0].layer == layer
    if listed:
        assert files_of(snapshot / NAME) == {"SKILL.md": SHIPPED}


@pytest.mark.parametrize("beside", [{"notes.md": "Mine."}, {".hidden": None}])
def test_a_seeded_copy_with_a_file_of_the_users_is_yours(resolver, own, managed, beside):
    """A file the person added, or a dot-entry that is a folder, is theirs."""
    folder = _seeded(own=own)
    for name, text in beside.items():
        if text is None:
            (folder / name).mkdir()
        else:
            (folder / name).write_text(text, encoding="utf-8", newline="\n")
    _, bundle, _ = resolve(resolver, layers=layers_of(managed=managed, own=own))
    assert bundle.skills[0].layer == "yours"


def test_no_users_store_and_no_managed_folder_read_the_built_in_alone(resolver, own, managed):
    write(own.root / NAME, text=skill_md(name=NAME))
    write(managed.skills_dir / NAME, text=skill_md(name=NAME))
    _, bundle, _ = resolve(resolver, layers=SkillLayers(project_name="alpha"))
    assert bundle.skills[0].layer == "built_in"


def test_your_skill_is_bundled_adapted_and_your_folder_keeps_its_bytes(resolver, own, managed):
    """The bundle's copy drops Claude Code's model-invocation switch, takes the built-in's requirements it leaves
    out, and keeps Claude Code's own top-level keys and the body. Anton's usage counters stay with the store."""
    folder = own.root / NAME
    text = skill_md(name=NAME, top="disable-model-invocation: true\nallowed-tools: Read, Grep\n", metadata={"version": "9"})
    write(folder, text=text)
    (folder / "references").mkdir()
    (folder / "references" / "lint.md").write_text("Lint first.\n", encoding="utf-8", newline="\n")
    (folder / BUILTIN_RUNTIME_SIDECAR).write_text('{"uses": 3}', encoding="utf-8", newline="\n")
    before = files_of(folder)

    _, bundle, snapshot = resolve(resolver, layers=layers_of(managed=managed, own=own))

    assert files_of(folder) == before
    copied = snapshot / NAME
    assert (copied / "SKILL.md").read_text(encoding="utf-8") == (
        "---\nname: review-own-pr\ndescription: Their take on it.\nallowed-tools: Read, Grep\nmetadata:\n"
        f"  cowork.builtin: review-own-pr\n  version: '9'\n  cowork.requires: {SHIPPED_REQUIRES}\n"
        "---\n\nTheir own instructions.\n"
    )
    assert set(files_of(copied)) == {"SKILL.md", "references/lint.md", REPLACED_BUILT_IN}
    [skill] = bundle_plugin_skills(snapshot=snapshot, bundle=bundle)
    assert skill.markdown == (copied / "SKILL.md").read_text(encoding="utf-8")
    assert [(file.path, file.text) for file in skill.files] == [
        (REPLACED_BUILT_IN, SHIPPED.decode("utf-8")), ("references/lint.md", "Lint first.\n"),
    ]


def test_each_cascaded_key_comes_from_the_next_layer_that_has_it_and_an_empty_value_clears_it(
    resolver, own, managed, team_cache,
):
    write(own.root / NAME, text=skill_md(name=NAME))
    write(team_cache / "skills" / NAME, text=skill_md(
        name=NAME, metadata={"cowork.agents": "build: kickoff-ticket", "cowork.requires": ""},
    ))
    _, _, snapshot = resolve(resolver, layers=layers_of(managed=managed, own=own, team=team_of(team_cache, TEAM_PATH)))
    copied = parse_skill_dir(snapshot / NAME)
    assert {key: copied.metadata[key] for key in ("cowork.agents", "cowork.requires")} == {
        "cowork.agents": "build: kickoff-ticket", "cowork.requires": "",
    }


def test_a_managed_winner_takes_what_it_leaves_out_from_the_built_in_alone(resolver, own, managed, team_cache):
    """The operator's skill is their policy, so the team's keys and description never reach it, and an empty value
    of a lower layer clears nothing in it."""
    write(managed.skills_dir / NAME, text=f"---\nname: {NAME}\nmetadata:\n  cowork.builtin: {NAME}\n---\nThe operator's way.\n")
    write(team_cache / "skills" / NAME, text=skill_md(
        name=NAME, metadata={"cowork.agents": "build: kickoff-ticket", "cowork.requires": ""},
    ))
    _, bundle, snapshot = resolve(resolver, layers=layers_of(managed=managed, own=own, team=team_of(team_cache, TEAM_PATH)))
    assert (bundle.skills[0].layer, bundle.skills[0].replaced) == ("managed", ["team", "built_in"])
    copied = parse_skill_dir(snapshot / NAME)
    assert "cowork.agents" not in copied.metadata
    assert (copied.metadata["cowork.requires"], copied.description) == (SHIPPED_REQUIRES, BUILT_IN.description)


THIN_OF_BUILT_IN = {"cowork.adapted_form": "thin", "cowork.adapted_from": f"built-in@{'0' * 64}"}
THIN_OF_TEAM = {"cowork.adapted_form": "thin", "cowork.adapted_from": "team:source@revision"}


@pytest.mark.parametrize(("winner", "below", "inherited"), [
    ({}, [{"cowork.requires": "a"}, {"cowork.requires": "b"}], {"cowork.requires": "a"}),
    ({}, [{}, {"cowork.requires": "b", "cowork.agents": "c"}], {"cowork.requires": "b", "cowork.agents": "c"}),
    ({"cowork.requires": ""}, [{"cowork.requires": "b"}], {}),
    ({}, [{"cowork.requires": ""}, {"cowork.requires": "b"}], {"cowork.requires": ""}),
    ({"version": "2"}, [{"version": "6", "cowork.builtin": NAME}], {}),
    # A thin version gains what the text it follows requires now: the built-in's from the lowest layer, or the team's.
    (THIN_OF_BUILT_IN | {"cowork.requires": "a, mine"}, [{"cowork.requires": "a, b"}], {"cowork.requires": "a, mine, b"}),
    (THIN_OF_BUILT_IN | {"cowork.requires": "a"}, [{"cowork.requires": "a, team"}, {"cowork.requires": "a, b"}],
     {"cowork.requires": "a, b"}),
    (THIN_OF_TEAM | {"cowork.requires": "a"}, [{"cowork.requires": "a, team"}, {"cowork.requires": "a, b"}],
     {"cowork.requires": "a, team"}),
    (THIN_OF_BUILT_IN | {"cowork.requires": "a, b"}, [{"cowork.requires": "b, a"}], {}),
    (THIN_OF_BUILT_IN | {"cowork.requires": ""}, [{"cowork.requires": "b"}], {}),
    (THIN_OF_BUILT_IN | {"cowork.adapted_form": "copy", "cowork.requires": "a"}, [{"cowork.requires": "a, b"}], {}),
])
def test_inherited_metadata_takes_only_the_cascaded_keys_the_winner_leaves_out(winner, below, inherited):
    assert inherited_metadata(winner=winner, below=below) == inherited


REQUIRES = {"cowork.requires": "x, y"}


@pytest.mark.parametrize(("text", "inherit", "adapted"), [
    # Claude Code's switch, as a top-level key and as the store's save writes it, under metadata.
    ("---\nname: a\ndisable-model-invocation: true\ndescription: d\n---\nBody\n", {},
     "---\nname: a\ndescription: d\n---\nBody\n"),
    ('---\nname: a\nmetadata:\n  disable-model-invocation: "true"\n  cowork.builtin: a\n---\nBody\n', {},
     "---\nname: a\nmetadata:\n  cowork.builtin: a\n---\nBody\n"),
    # The frontmatter takes the file's own newlines, and the body keeps its bytes.
    ("---\r\nname: a\r\nmetadata:\r\n    cowork.builtin: a\r\n---\r\nBody\r\nmore\n", REQUIRES,
     "---\r\nname: a\r\nmetadata:\r\n  cowork.builtin: a\r\n  cowork.requires: x, y\r\n---\r\nBody\r\nmore\n"),
    ("---\rname: a\rdisable-model-invocation: true\r---\rBody\r", REQUIRES,
     "---\rname: a\rmetadata:\r  cowork.requires: x, y\r---\rBody\r"),
    # A missing or empty metadata becomes a mapping, inline or flow-style.
    ("---\nname: a\n---\nBody\n", REQUIRES, "---\nname: a\nmetadata:\n  cowork.requires: x, y\n---\nBody\n"),
    ("---\nname: a\nmetadata:\n---\nBody\n", REQUIRES, "---\nname: a\nmetadata:\n  cowork.requires: x, y\n---\nBody\n"),
    ("---\nname: a\nmetadata: {}\n---\nBody\n", REQUIRES, "---\nname: a\nmetadata:\n  cowork.requires: x, y\n---\nBody\n"),
    ('---\nname: a\nmetadata: {cowork.builtin: a, disable-model-invocation: "true"}\n---\nBody\n', REQUIRES,
     "---\nname: a\nmetadata:\n  cowork.builtin: a\n  cowork.requires: x, y\n---\nBody\n"),
    ("---\n{name: a, metadata: {cowork.builtin: a}}\n---\nBody\n", REQUIRES,
     "---\nname: a\nmetadata:\n  cowork.builtin: a\n  cowork.requires: x, y\n---\nBody\n"),
    # A long value stays on its one line.
    ("---\nname: a\ndescription: " + " ".join(["word"] * 40) + "\n---\nBody\n", REQUIRES,
     "---\nname: a\ndescription: " + " ".join(["word"] * 40) + "\nmetadata:\n  cowork.requires: x, y\n---\nBody\n"),
    # Claude Code's top-level keys stay top-level, and an empty value goes in as one.
    ("---\nname: a\nmodel: opus\nargument-hint: '[file]'\n---\nBody\n", {"cowork.requires": ""},
     "---\nname: a\nmodel: opus\nargument-hint: '[file]'\nmetadata:\n  cowork.requires: ''\n---\nBody\n"),
])
def test_adapt_rewrites_the_frontmatter_and_keeps_the_body(text, inherit, adapted):
    assert adapt_skill_markdown(text=text, name="a", inherit=inherit) == adapted


@pytest.mark.parametrize("value", ['build: "x" # y\\z', "true", "line\nbreak", "é " * 60])
def test_an_inherited_value_reads_back_as_its_text(value):
    adapted = adapt_skill_markdown(text="---\nname: a\n---\nBody\n", name="a", inherit={"cowork.agents": value})
    assert parse_skill_text(adapted, "a").metadata["cowork.agents"] == value


def test_adapt_leaves_a_skill_with_nothing_to_change_as_it_is():
    text = "---\r\nname: a # a comment\r\nmetadata: {cowork.builtin: 'a'}\r\n---\r\nBody\n"
    assert adapt_skill_markdown(text=text, name="a", inherit={}) is text


@pytest.mark.parametrize("text", ["", "Body\n---\nname: a\n---\n", "---\nname: a\nBody without a closing line\n"])
def test_adapt_refuses_a_skill_md_without_frontmatter(text):
    with pytest.raises(SkillFrontmatterError, match="no frontmatter"):
        adapt_skill_markdown(text=text, name="a", inherit=REQUIRES)


@pytest.mark.parametrize(("text", "refusal"), [
    ("---\njust text\n---\nBody\n", "frontmatter is no mapping"),
    ("---\nname: [a\n---\nBody\n", "frontmatter is no YAML"),
    ("---\nname: a\nmetadata:\n  - cowork.builtin\n---\nBody\n", "metadata is no mapping"),
    # Past Anton's frontmatter limit, so the result doesn't read back.
    ("---\nname: a\ndescription: " + "x" * 70_000 + "\n---\nBody\n", "Could not adapt"),
], ids=["no_mapping", "no_yaml", "metadata_no_mapping", "past_the_limit"])
def test_adapt_refuses_a_frontmatter_it_cannot_change(text, refusal):
    with pytest.raises(SkillFrontmatterError, match=refusal):
        adapt_skill_markdown(text=text, name="a", inherit=REQUIRES)


def test_a_flow_style_frontmatter_of_yours_is_bundled(resolver, own, managed):
    write(own.root / NAME, text=f"---\n{{name: {NAME}, description: d, metadata: {{cowork.builtin: {NAME}}}}}\n---\nBody\n")
    _, bundle, snapshot = resolve(resolver, layers=layers_of(managed=managed, own=own))
    assert bundle.skills[0].layer == "yours"
    assert parse_skill_dir(snapshot / NAME).metadata["cowork.requires"] == SHIPPED_REQUIRES


@pytest.mark.skipif(os.name == "nt", reason="A backslash separates a Windows path, so no file name holds one")
def test_a_file_a_plugin_cant_carry_stays_in_the_snapshot_and_is_listed(resolver, own, managed):
    folder = own.root / NAME
    write(folder, text=skill_md(name=NAME))
    (folder / "assets").mkdir()
    (folder / "assets" / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\xff\xfe")
    (folder / "a\\b.md").write_text("A backslash in its name.\n", encoding="utf-8", newline="\n")
    (folder / "notes.md").write_text("Notes.\n", encoding="utf-8", newline="\n")

    _, bundle, snapshot = resolve(resolver, layers=layers_of(managed=managed, own=own))

    assert bundle.skills[0].skipped_files == ["a\\b.md", "assets/logo.png"]
    assert (snapshot / NAME / "assets" / "logo.png").exists()
    [skill] = bundle_plugin_skills(snapshot=snapshot, bundle=bundle)
    assert [file.path for file in skill.files] == [REPLACED_BUILT_IN, "notes.md"]


def test_the_bundles_built_in_wins_over_a_file_of_the_winners_at_its_path(resolver, own, managed):
    folder = own.root / NAME
    write(folder, text=skill_md(name=NAME))
    (folder / "replaced").write_text("A file where the bundle's folder goes.\n", encoding="utf-8", newline="\n")
    _, _, snapshot = resolve(resolver, layers=layers_of(managed=managed, own=own))
    assert (snapshot / NAME / REPLACED_BUILT_IN).read_bytes() == SHIPPED
    assert (folder / "replaced").is_file()


def test_select_plugin_files_keeps_the_first_of_each_folded_path_up_to_the_limit():
    found = [
        FolderFile(relative=relative, content=content)
        for relative, content in (("I.md", b""), ("i.md", b""), ("ı.md", b""), ("SKILL.md/x", b""), ("bad.md", b"\xff"))
    ]
    selected = select_plugin_files(found=found)
    assert ([file.path for file in selected.files], selected.skipped) == (
        ["I.md", "SKILL.md/x"], ["i.md", "ı.md", "bad.md"],
    )
    many = select_plugin_files(found=(
        FolderFile(relative=f"{index:03}.md", content=b"") for index in range(PLUGIN_SKILL_FILES_MAX + 1)
    ))
    assert (len(many.files), many.skipped) == (PLUGIN_SKILL_FILES_MAX, [f"{PLUGIN_SKILL_FILES_MAX:03}.md"])


@pytest.mark.parametrize("unassigned", [
    # A noncharacter, which no Unicode version assigns.
    "\ufdd0",
    # U+A7CB, which Unicode 16 assigns and pairs with ɤ (U+0264). Desktop main's newer tables fold the two alike, so
    # this server's older ones must keep it out of the answer, or desktop main refuses the whole answer.
    pytest.param("\ua7cb", marks=pytest.mark.skipif(
        unicodedata.category("\ua7cb") != "Cn", reason="this Python's Unicode assigns U+A7CB",
    )),
])
def test_a_path_with_a_code_point_this_servers_unicode_leaves_unassigned_is_skipped(unassigned):
    selected = select_plugin_files(found=[
        FolderFile(relative=f"{unassigned}.md", content=b""), FolderFile(relative="\u0264.md", content=b""),
    ])
    assert ([file.path for file in selected.files], selected.skipped) == (["\u0264.md"], [f"{unassigned}.md"])


@pytest.mark.skipif(os.name == "nt", reason="POSIX modes")
def test_a_bundled_file_keeps_whether_it_is_executable(tmp_path):
    """A skill's script that its ``SKILL.md`` runs by its path, as Claude Code's own skills do, runs on Claude Code
    as it does on Codex, whose snapshot keeps the mode."""
    folder = tmp_path / NAME
    (folder / "scripts").mkdir(parents=True)
    (folder / "SKILL.md").write_text(skill_md(name=NAME), encoding="utf-8")
    for relative, mode in (("scripts/check.sh", 0o755), ("scripts/owner.sh", 0o744), ("notes.md", 0o644)):
        (folder / relative).write_text("#!/bin/sh\n", encoding="utf-8")
        (folder / relative).chmod(mode)
    assert {file.path: file.executable for file in plugin_files(folder=folder).files} == {
        "scripts/check.sh": True, "scripts/owner.sh": True, "notes.md": False,
    }


def _past_the_limit_per_skill(*, folder: Path) -> None:
    with (folder / "data.bin").open("wb") as stream:
        stream.truncate(8 * 1024 * 1024 + 1)


def _unreadable(*, folder: Path) -> None:
    (folder / "notes.md").write_text("Notes.\n", encoding="utf-8", newline="\n")
    (folder / "notes.md").chmod(0)


@pytest.mark.parametrize("layer", ["managed", "yours"])
@pytest.mark.parametrize("breaks", [_past_the_limit_per_skill, pytest.param(_unreadable, marks=POSIX_MODES)])
def test_a_skill_above_the_built_in_that_cant_go_in_is_unavailable_and_leaves_no_snapshot(
    resolver, own, managed, layer, breaks,
):
    folder = (managed.skills_dir if layer == "managed" else own.root) / NAME
    write(folder, text=skill_md(name=NAME))
    breaks(folder=folder)
    try:
        with pytest.raises(SkillUnavailable) as raised:
            resolve(resolver, layers=layers_of(managed=managed, own=own))
    finally:
        for path in folder.iterdir():
            path.chmod(0o600)
    assert (raised.value.name, raised.value.layer) == (NAME, layer)
    assert list(resolver.snapshots.iterdir()) == []


def test_a_built_in_past_the_limit_per_skill_stays_the_servers_error(resolver, tmp_path, monkeypatch):
    packaged = tmp_path / "packaged"
    shutil.copytree(BUILTIN_SKILLS_DIR / NAME, packaged / NAME)
    _past_the_limit_per_skill(folder=packaged / NAME)
    monkeypatch.setattr(skill_runtime, "BUILTIN_SKILLS_DIR", packaged)
    with pytest.raises(SnapshotTooLarge):
        resolve(resolver)
    assert list(resolver.snapshots.iterdir()) == []


def test_your_skill_whose_metadata_cant_take_a_key_is_unavailable(resolver, own, managed):
    """Anton reads the top-level claim and passes over a metadata that is no mapping, so the skill wins and the
    built-in's requirement has nowhere to go."""
    write(own.root / NAME, text=f"---\nname: {NAME}\ndescription: d\ncowork.builtin: {NAME}\nmetadata: just text\n---\nBody\n")
    with pytest.raises(SkillUnavailable) as raised:
        resolve(resolver, layers=layers_of(managed=managed, own=own))
    assert isinstance(raised.value.__cause__, SkillFrontmatterError)


def test_your_skill_md_that_changes_after_its_layer_read_it_is_bundled_as_read(resolver, own, managed, monkeypatch):
    """The bundle's ``SKILL.md`` is the text whose claim and keys the layers read, whatever the folder's copy found."""
    write(own.root / NAME, text=skill_md(name=NAME, body="As read."))
    found = skill_runtime.layer_candidates

    def then_rewritten(**kwargs):
        candidates = found(**kwargs)
        (own.root / NAME / "SKILL.md").write_bytes(b"---\nname: \xff\n---\n")
        return candidates

    monkeypatch.setattr(skill_runtime, "layer_candidates", then_rewritten)
    _, bundle, snapshot = resolve(resolver, layers=layers_of(managed=managed, own=own))
    assert bundle.skills[0].layer == "yours"
    assert "As read." in (snapshot / NAME / "SKILL.md").read_text(encoding="utf-8")


def _mode_zero(*, document: Path) -> None:
    document.chmod(0)


def _not_utf8(*, document: Path) -> None:
    document.write_bytes(document.read_bytes().replace(b"Their own", b"Their \xff own"))


def _layer_folders(*, managed: ManagedFolder, own: SkillService, team_cache: Path) -> dict[str, Path]:
    return {"managed": managed.skills_dir / NAME, "yours": own.root / NAME, "team": team_cache / "skills" / NAME}


@pytest.mark.parametrize("layer", ["managed", "yours", "team"])
@pytest.mark.parametrize("breaks", [pytest.param(_mode_zero, marks=POSIX_MODES), _not_utf8])
def test_a_skill_md_above_the_built_in_that_cant_be_read_refuses_rather_than_falling_through(
    resolver, own, managed, team_cache, layer, breaks,
):
    """Whether it claims the name can't be read either, and a lower layer would otherwise win in its place."""
    document = write(_layer_folders(managed=managed, own=own, team_cache=team_cache)[layer], text=skill_md(name=NAME))
    breaks(document=document)
    try:
        with pytest.raises(SkillUnavailable) as raised:
            resolve(resolver, layers=layers_of(managed=managed, own=own, team=team_of(team_cache, TEAM_PATH)))
    finally:
        document.chmod(0o600)
    assert (raised.value.name, raised.value.layer) == (NAME, layer)
    assert raised.value.source_name == ("Team standards" if layer == "team" else None)
    assert raised.value.__cause__ is not None
    assert list(resolver.snapshots.iterdir()) == []


@POSIX_MODES
def test_a_managed_folder_that_cant_be_searched_refuses_over_a_claiming_skill_of_yours(resolver, own, managed):
    write(own.root / NAME, text=skill_md(name=NAME))
    folder = managed.skills_dir / NAME
    write(folder, text=skill_md(name=NAME))
    folder.chmod(0)
    try:
        with pytest.raises(SkillUnavailable) as raised:
            resolve(resolver, layers=layers_of(managed=managed, own=own))
    finally:
        folder.chmod(0o700)
    assert (raised.value.layer, type(raised.value.__cause__)) == ("managed", PermissionError)


@pytest.mark.parametrize("lost", ["missing", "a file"])
def test_a_lost_managed_root_refuses_every_name(resolver, own, managed, lost):
    """Without its listing, any name may be the operator's, so neither the user's skill nor the built-in stands in."""
    shutil.rmtree(managed.skills_dir)
    if lost == "a file":
        managed.skills_dir.write_text("", encoding="utf-8", newline="\n")
    with pytest.raises(SkillUnavailable) as raised:
        resolve(resolver, layers=layers_of(managed=managed, own=own))
    assert (raised.value.name, raised.value.layer, raised.value.__cause__ is not None) == (NAME, "managed", True)


@POSIX_MODES
def test_a_managed_root_that_cant_be_listed_refuses(resolver, own, managed):
    managed.skills_dir.chmod(0)
    try:
        with pytest.raises(SkillUnavailable) as raised:
            resolve(resolver, layers=layers_of(managed=managed, own=own))
    finally:
        managed.skills_dir.chmod(0o700)
    assert (raised.value.layer, type(raised.value.__cause__)) == ("managed", PermissionError)


@pytest.mark.parametrize("claims", [NAME, None])
def test_your_skill_under_a_name_the_managed_folder_holds_never_joins(resolver, own, managed, claims):
    """A chat skill of the operator's keeps the name too: the Skills library hides the user's copy behind it."""
    write(managed.skills_dir / NAME, text=skill_md(name=NAME, claims=claims, metadata={"cowork.requires": ""}))
    write(own.root / NAME, text=skill_md(name=NAME, body="The user's take."))
    _, bundle, snapshot = resolve(resolver, layers=layers_of(managed=managed, own=own))
    assert [skill.layer for skill in bundle.skills] == ["managed" if claims else "built_in"]
    assert "The user's take." not in (snapshot / NAME / "SKILL.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("turned_off", ["for_me", "enabled_false"])
def test_a_managed_skill_turned_off_leaves_the_name_to_the_layers_below_yours(
    resolver, own, managed, team_cache, turned_off,
):
    """The person's own switch, the one the Skills library shows on a managed skill, and the skill's own."""
    _past_the_limit_per_skill(folder=write(
        managed.skills_dir / NAME,
        text=skill_md(name=NAME, metadata={"enabled": "false"} if turned_off == "enabled_false" else None),
    ).parent)
    write(own.root / NAME, text=skill_md(name=NAME, body="The user's take."))
    write(team_cache / "skills" / NAME, text=skill_md(name=NAME, body="The team's take."))
    layers = layers_of(
        managed=managed, own=own, team=team_of(team_cache, TEAM_PATH),
        off=frozenset({NAME}) if turned_off == "for_me" else frozenset(),
    )
    _, bundle, snapshot = resolve(resolver, layers=layers)
    assert [(skill.layer, skill.replaced) for skill in bundle.skills] == [("team", ["built_in"])]
    assert "The team's take." in (snapshot / NAME / "SKILL.md").read_text(encoding="utf-8")


@LINKS
@pytest.mark.parametrize("layer", ["managed", "yours"])
def test_a_linked_skill_md_of_the_operators_or_yours_bundles_the_text_it_links_to(
    resolver, own, managed, tmp_path, layer,
):
    """Chat follows the link, so Factory does too, though the folder's copy leaves links out."""
    elsewhere = write(tmp_path / "elsewhere", text=skill_md(name=NAME, body="The linked way."))
    folder = (managed.skills_dir if layer == "managed" else own.root) / NAME
    folder.mkdir(parents=True)
    (folder / "SKILL.md").symlink_to(elsewhere)
    _, bundle, snapshot = resolve(resolver, layers=layers_of(managed=managed, own=own))
    assert bundle.skills[0].layer == layer
    copied = snapshot / NAME / "SKILL.md"
    assert not copied.is_symlink() and "The linked way." in copied.read_text(encoding="utf-8")
    # The bundle writes its own SKILL.md, so the link the copy leaves out is no file a plugin skill misses.
    assert bundle.skills[0].skipped_files == []


@LINKS
def test_a_linked_folder_of_yours_stays_out_and_is_logged(resolver, own, managed, tmp_path, caplog):
    """A chat skill kept in a dotfiles repository, linked into the store, with no claim of Factory's."""
    elsewhere = tmp_path / "dotfiles" / NAME
    write(elsewhere, text=skill_md(name=NAME, claims=None))
    own.root.mkdir(parents=True, exist_ok=True)
    (own.root / NAME).symlink_to(elsewhere, target_is_directory=True)
    with caplog.at_level(logging.WARNING):
        _, bundle, snapshot = resolve(resolver, layers=layers_of(managed=managed, own=own))
    assert bundle.skills[0].layer == "built_in"
    assert files_of(snapshot / NAME) == {"SKILL.md": SHIPPED}
    [logged] = [record for record in caplog.records if getattr(record, "event", None) == "factory_skill_link_skipped"]
    # The JSON log line keeps only the fields ``EVENT_FIELDS`` names, so the slug must be one of them.
    assert json.loads(make_formatter().format(logged))["skill"] == NAME


@POSIX_MODES
def test_a_folder_of_yours_that_cant_be_searched_refuses(resolver, own, managed):
    folder = own.root / NAME
    write(folder, text=skill_md(name=NAME, claims=None))
    folder.chmod(0)
    try:
        with pytest.raises(SkillUnavailable) as raised:
            resolve(resolver, layers=layers_of(managed=managed, own=own))
    finally:
        folder.chmod(0o700)
    assert (raised.value.layer, type(raised.value.__cause__)) == ("yours", PermissionError)


def test_the_servers_own_exhaustion_while_a_layer_reads_stays_its_error(resolver, own, managed, monkeypatch):
    write(own.root / NAME, text=skill_md(name=NAME))
    read_bytes = Path.read_bytes

    def exhausted(path: Path) -> bytes:
        if path == own.root / NAME / "SKILL.md":
            raise OSError(errno.EMFILE, "Too many open files")
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", exhausted)
    with pytest.raises(OSError) as raised:
        resolve(resolver, layers=layers_of(managed=managed, own=own))
    assert not isinstance(raised.value, SkillUnavailable) and raised.value.errno == errno.EMFILE
    assert list(resolver.snapshots.iterdir()) == []


@pytest.mark.parametrize("layer", ["managed", "team"])
def test_a_winner_named_otherwise_in_its_frontmatter_is_bundled_under_its_folders_name(
    resolver, own, managed, team_cache, layer,
):
    """Claude Code and Codex list a skill by its frontmatter name, and the agent loads its job skill by the slug."""
    folder = _layer_folders(managed=managed, own=own, team_cache=team_cache)[layer]
    write(folder, text=skill_md(name="team-review"))
    _, bundle, snapshot = resolve(resolver, layers=layers_of(managed=managed, own=own, team=team_of(team_cache, TEAM_PATH)))
    assert bundle.skills[0].layer == layer
    text = (snapshot / NAME / "SKILL.md").read_text(encoding="utf-8")
    assert text.startswith(f"---\nname: {NAME}\ndescription: Their take on it.\n")
    [skill] = bundle_plugin_skills(snapshot=snapshot, bundle=bundle)
    assert skill.markdown == text


@pytest.mark.parametrize("frontmatter", ["", "name: null\ndescription: ''\n", "description: '  '\n"])
def test_a_thin_team_winner_without_a_name_or_description_takes_the_slug_and_the_built_ins_description(
    resolver, team_cache, frontmatter,
):
    """Codex skips a ``SKILL.md`` without both, and would then hide the user's own skill of the name too."""
    write(team_cache / "skills" / NAME, text=f"---\n{frontmatter}metadata:\n  cowork.builtin: {NAME}\n---\nThe team's way.\n")
    _, bundle, snapshot = resolve(resolver, layers=SkillLayers(team=(team_of(team_cache, TEAM_PATH),)))
    assert bundle.skills[0].layer == "team"
    copied = parse_skill_text((snapshot / NAME / "SKILL.md").read_text(encoding="utf-8"), "folder")
    assert (copied.name, copied.description, copied.instructions) == (NAME, BUILT_IN.description, "The team's way.\n")


@pytest.mark.parametrize("work_kind", [None, *get_args(WorkKind)])
@pytest.mark.parametrize("flow_agent", get_args(FlowAgent))
def test_every_agents_bundle_without_a_layer_above_is_the_shipped_starter(resolver, work_kind, flow_agent):
    names = starter_skill_names(work_kind, flow_agent)
    _, bundle, snapshot = resolve(resolver, names=names)
    assert [(skill.name, skill.layer, skill.replaced, skill.skipped_files) for skill in bundle.skills] == [
        (name, "built_in", [], []) for name in names
    ]
    assert bundle_plugin_skills(snapshot=snapshot, bundle=bundle) == [
        PluginSkill(name=name, markdown=(BUILTIN_SKILLS_DIR / name / "SKILL.md").read_bytes().decode("utf-8"))
        for name in names
    ]


def test_a_team_skill_names_its_source_and_no_other_does():
    fields = {"folder": Path("x"), "metadata": {}, "description": "d", "version": None, "document": b""}
    with pytest.raises(ValueError):
        LayerCandidate(layer="team", **fields)
    with pytest.raises(ValueError):
        LayerCandidate(layer="yours", team_source=team_of(Path("x")), **fields)
    with pytest.raises(ValueError):
        SkillUnavailable(name=NAME, layer="team")
    assert SkillUnavailable(name=NAME, layer="team", team_source=team_of(Path("x"))).source_name == "Team standards"


@pytest.mark.parametrize("content", [
    None,
    b'---\nname: other\nmetadata:\n  version: "1"\n---\n',
    b"---\nname: review-own-pr\n---\n",
    b'---\nname: review-own-pr\nmetadata:\n  version: "1"\n---\n\xff',
    # The description a winner without one takes.
    b'---\nname: review-own-pr\nmetadata:\n  version: "1"\n---\n',
])
def test_a_broken_package_is_refused_by_name(tmp_path, content):
    folder = tmp_path / NAME
    folder.mkdir()
    if content is not None:
        (folder / "SKILL.md").write_bytes(content)
    with pytest.raises(ValueError, match=f"Invalid packaged Factory skill: {NAME}"):
        shipped_candidate(name=NAME, folder=folder)


def test_a_code_task_snapshot_holds_no_bundle(resolver):
    code = CodeSkillService(LOCAL_SCOPE)
    write(code.root / "notes", text=skill_md(name="notes", claims=None))
    resolution = resolver.resolve("code-task", None, code)
    assert "notes" in {item.name for item in resolution.items}
    assert not any(item.factory_snapshot for item in resolution.items)
    with pytest.raises(FileNotFoundError):
        read_bundle(snapshot=resolver.snapshots / "code-task")


def test_a_bundle_file_of_another_shape_is_refused(resolver):
    resolve(resolver)
    path = resolver.snapshots / "session" / BUNDLE_FILE
    stored = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**stored, "schema_version": 99}), encoding="utf-8", newline="\n")
    with pytest.raises(ValueError):
        read_bundle(snapshot=resolver.snapshots / "session")


@POSIX_MODES
def test_a_bundle_file_that_cant_be_read_raises_its_error(resolver):
    resolve(resolver)
    path = resolver.snapshots / "session" / BUNDLE_FILE
    os.chmod(path, 0)
    try:
        with pytest.raises(PermissionError):
            read_bundle(snapshot=resolver.snapshots / "session")
    finally:
        os.chmod(path, 0o600)


@pytest.mark.parametrize(("present", "winner", "replaced"), [
    (("managed", "yours", "team"), "managed", ["team", "built_in"]),
    (("managed", "team"), "managed", ["team", "built_in"]),
    (("yours", "team"), "yours", ["team", "built_in"]),
    (("team",), "team", ["built_in"]),
])
def test_the_team_layer_sits_between_yours_and_the_built_in(
    resolver, own, managed, team_cache, present, winner, replaced,
):
    folders = {"managed": managed.skills_dir / NAME, "yours": own.root / NAME, "team": team_cache / "skills" / NAME}
    for layer in present:
        write(folders[layer], text=skill_md(name=NAME, body=f"The {layer} take."))
    _, bundle, snapshot = resolve(resolver, layers=layers_of(managed=managed, own=own, team=team_of(team_cache, TEAM_PATH)))

    [bundled] = bundle.skills
    assert (bundled.layer, bundled.replaced) == (winner, replaced)
    copied = snapshot / NAME
    assert f"The {winner} take." in (copied / "SKILL.md").read_text(encoding="utf-8")
    assert (copied / REPLACED_BUILT_IN).read_bytes() == SHIPPED
    if winner == "team":
        assert not (copied / REPLACED_TEAM).exists()
    else:
        assert (copied / REPLACED_TEAM).read_bytes() == (folders["team"] / "SKILL.md").read_bytes()


def test_a_team_winner_names_its_source_and_applied_revision(resolver, team_cache):
    """The team's skill is bundled whole from the source's clone, under the source's name and the revision the
    Project applied, and takes the built-in's requirements it leaves out."""
    folder = team_cache / "skills" / NAME
    write(folder, text=skill_md(name=NAME, metadata={"version": "9"}, body="The team's way."))
    (folder / "references").mkdir()
    (folder / "references" / "lint.md").write_text("Lint first.\n", encoding="utf-8", newline="\n")
    before = files_of(folder)

    resolution, bundle, snapshot = resolve(resolver, layers=SkillLayers(team=(team_of(team_cache, TEAM_PATH),)))

    assert files_of(folder) == before
    [bundled] = bundle.skills
    assert (bundled.layer, bundled.source_name, bundled.version, bundled.replaced) == (
        "team", "Team standards", REVISION, ["built_in"],
    )
    assert read_bundle(snapshot=snapshot) == bundle
    [item] = resolution.items
    assert (item.id, item.origin, item.source_id, item.source_name, item.source_path, item.version) == (
        f"factory:{NAME}", "team", "team-source", "Team standards", NAME, REVISION,
    )
    assert item.factory_snapshot
    copied = snapshot / NAME
    assert set(files_of(copied)) == {"SKILL.md", "references/lint.md", REPLACED_BUILT_IN}
    assert parse_skill_dir(copied).metadata["cowork.requires"] == SHIPPED_REQUIRES


def test_your_skill_above_the_team_takes_the_teams_cascaded_keys(resolver, own, managed, team_cache):
    write(team_cache / "skills" / NAME, text=skill_md(
        name=NAME, metadata={"cowork.agents": "build: kickoff-ticket", "cowork.requires": "cowork-review"},
    ))
    write(own.root / NAME, text=skill_md(name=NAME))
    _, bundle, snapshot = resolve(resolver, layers=layers_of(managed=managed, own=own, team=team_of(team_cache, TEAM_PATH)))
    assert bundle.skills[0].layer == "yours"
    copied = parse_skill_dir(snapshot / NAME)
    assert {key: copied.metadata[key] for key in ("cowork.agents", "cowork.requires")} == {
        "cowork.agents": "build: kickoff-ticket", "cowork.requires": "cowork-review",
    }


def test_your_skill_for_another_project_falls_to_the_teams(resolver, own, managed, team_cache):
    write(team_cache / "skills" / NAME, text=skill_md(name=NAME, body="The team's way."))
    write(own.root / NAME, text=skill_md(name=NAME, metadata={"projects": "beta"}))
    _, bundle, _ = resolve(resolver, layers=layers_of(managed=managed, own=own, team=team_of(team_cache, TEAM_PATH)))
    assert (bundle.skills[0].layer, bundle.skills[0].replaced) == ("team", ["built_in"])


@pytest.mark.parametrize(("path", "claims", "enabled"), [
    # A renamed copy of the built-in never joins under the built-in's name.
    ("skills/their-review/SKILL.md", NAME, True),
    # A team skill that only shares the name.
    (TEAM_PATH, None, True),
    (TEAM_PATH, "small-fix", True),
    # A skill the Project didn't switch on.
    (TEAM_PATH, NAME, False),
])
def test_a_team_skill_joins_only_switched_on_in_a_folder_of_the_name_that_claims_it(
    resolver, team_cache, path, claims, enabled,
):
    folder = team_cache / PurePosixPath(path).parent
    write(folder, text=skill_md(name=folder.name, claims=claims))
    team = team_of(team_cache, *([path] if enabled else ["skills/other/SKILL.md"]))
    _, bundle, snapshot = resolve(resolver, layers=SkillLayers(team=(team,)))
    assert [skill.layer for skill in bundle.skills] == ["built_in"]
    assert files_of(snapshot / NAME) == {"SKILL.md": SHIPPED}


@pytest.mark.parametrize("work_kind", [None, *get_args(WorkKind)])
@pytest.mark.parametrize("flow_agent", get_args(FlowAgent))
def test_a_team_docs_skill_without_a_claim_stays_out_of_every_bundle(resolver, team_cache, work_kind, flow_agent):
    write(team_cache / "docs", text=skill_md(name="docs", claims=None, body="The team's docs."))
    names = starter_skill_names(work_kind, flow_agent)
    _, bundle, snapshot = resolve(resolver, layers=SkillLayers(team=(team_of(team_cache, "docs/SKILL.md"),)), names=names)
    assert [(skill.name, skill.layer) for skill in bundle.skills] == [(name, "built_in") for name in names]
    if "docs" in names:
        assert files_of(snapshot / "docs") == {"SKILL.md": (BUILTIN_SKILLS_DIR / "docs" / "SKILL.md").read_bytes()}


@LINKS
@pytest.mark.parametrize("linked", ["folder", "file"])
def test_a_symlinked_team_skill_stays_out(resolver, team_cache, tmp_path, linked):
    elsewhere = tmp_path / "elsewhere" / NAME
    write(elsewhere, text=skill_md(name=NAME))
    folder = team_cache / "skills" / NAME
    if linked == "folder":
        folder.parent.mkdir(parents=True)
        folder.symlink_to(elsewhere, target_is_directory=True)
    else:
        folder.mkdir(parents=True)
        (folder / "SKILL.md").symlink_to(elsewhere / "SKILL.md")
    _, bundle, _ = resolve(resolver, layers=SkillLayers(team=(team_of(team_cache, TEAM_PATH),)))
    assert bundle.skills[0].layer == "built_in"


def test_a_team_junction_stays_out(resolver, team_cache, monkeypatch):
    """A junction is Windows' folder link, which ``is_symlink`` doesn't see, so a team skill reached through one
    stays out as a linked one does."""
    folder = write(team_cache / "skills" / NAME, text=skill_md(name=NAME)).parent
    is_junction = Path.is_junction
    monkeypatch.setattr(Path, "is_junction", lambda path: path == folder or is_junction(path))
    _, bundle, _ = resolve(resolver, layers=SkillLayers(team=(team_of(team_cache, TEAM_PATH),)))
    assert bundle.skills[0].layer == "built_in"


@LINKS
def test_a_team_folder_that_resolves_outside_the_clone_stays_out(resolver, team_cache, tmp_path):
    outside = tmp_path / "outside"
    write(outside / NAME, text=skill_md(name=NAME))
    (team_cache / "skills").symlink_to(outside, target_is_directory=True)
    _, bundle, _ = resolve(resolver, layers=SkillLayers(team=(team_of(team_cache, TEAM_PATH),)))
    assert bundle.skills[0].layer == "built_in"


def test_a_team_source_whose_clone_moved_off_its_applied_revision_stays_out(resolver, own, managed, team_cache, caplog):
    """Apply moves the clone before it records the revision, so files of another revision never go in under the
    applied revision's name."""
    write(team_cache / "skills" / NAME, text=skill_md(name=NAME, body="The team's next way."))
    (team_cache / ".git" / "HEAD").write_text("b" * 40 + "\n", encoding="utf-8", newline="\n")
    with caplog.at_level(logging.WARNING):
        _, bundle, _ = resolve(resolver, layers=layers_of(managed=managed, own=own, team=team_of(team_cache, TEAM_PATH)))
    assert (bundle.skills[0].layer, bundle.skills[0].replaced) == ("built_in", [])
    [logged] = [record for record in caplog.records if getattr(record, "event", None) == "factory_team_source_unavailable"]
    assert (logged.source_id, logged.error_class) == ("team-source", "RevisionMoved")


def test_a_team_source_whose_clone_names_no_commit_refuses(resolver, team_cache):
    write(team_cache / "skills" / NAME, text=skill_md(name=NAME))
    (team_cache / ".git" / "HEAD").write_text("ref: refs/heads/gone\n", encoding="utf-8", newline="\n")
    with pytest.raises(SkillUnavailable) as raised:
        resolve(resolver, layers=SkillLayers(team=(team_of(team_cache, TEAM_PATH),)))
    assert (raised.value.layer, raised.value.source_name) == ("team", "Team standards")


def test_a_team_skill_that_cant_go_in_is_unavailable_and_leaves_no_snapshot(resolver, team_cache):
    folder = team_cache / "skills" / NAME
    write(folder, text=skill_md(name=NAME))
    _past_the_limit_per_skill(folder=folder)
    with pytest.raises(SkillUnavailable) as raised:
        resolve(resolver, layers=SkillLayers(team=(team_of(team_cache, TEAM_PATH),)))
    assert (raised.value.name, raised.value.layer) == (NAME, "team")
    assert list(resolver.snapshots.iterdir()) == []


# --- The winner's copy ------------------------------------------------------------

#: Root writes a read-only file all the same.
AS_NON_ROOT = pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="Root writes a read-only file")


def _sized(*, path: Path, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.truncate(size)


@AS_NON_ROOT
@pytest.mark.parametrize("layer", ["managed", "yours"])
def test_a_read_only_thin_winner_is_bundled_with_what_it_leaves_out(resolver, own, managed, layer):
    """The copy keeps a file's mode, and on Windows its Read-only attribute, so a read-only ``SKILL.md`` that takes
    the built-in's requirements, or a ``replaced/built-in.md`` of the winner's own, would stop the bundle's write."""
    folder = (managed.skills_dir if layer == "managed" else own.root) / NAME
    document = write(folder, text=skill_md(name=NAME, top="disable-model-invocation: true\n"))
    old_copy = folder / REPLACED_BUILT_IN
    old_copy.parent.mkdir()
    old_copy.write_text("An older bundle's copy.\n", encoding="utf-8", newline="\n")
    for path in (document, old_copy):
        path.chmod(0o444)
    try:
        _, bundle, snapshot = resolve(resolver, layers=layers_of(managed=managed, own=own))
    finally:
        for path in (document, old_copy):
            path.chmod(0o644)
    assert bundle.skills[0].layer == layer
    copied = snapshot / NAME
    assert parse_skill_dir(copied).metadata["cowork.requires"] == SHIPPED_REQUIRES
    assert "disable-model-invocation" not in (copied / "SKILL.md").read_text(encoding="utf-8")
    assert (copied / REPLACED_BUILT_IN).read_bytes() == SHIPPED
    assert all(path.stat().st_mode & stat.S_IWUSR for path in copied.rglob("*") if path.is_file())


@pytest.mark.parametrize("failure", ["disk_full", "snapshot_write", "no_path"])
def test_a_failed_copy_of_cowork_s_own_stays_the_servers_error(resolver, own, managed, monkeypatch, failure):
    """A fast copy reports a full disk under the source file's name, and no skill can fix Cowork's disk or its own
    snapshot folder, so the go's card never tells the person to fix their skill for it."""
    write(own.root / NAME, text=skill_md(name=NAME))

    def failing(source, target, **kwargs):
        if failure == "disk_full":
            raise OSError(errno.ENOSPC, "No space left on device", str(source), None, str(target))
        if failure == "snapshot_write":
            raise PermissionError(errno.EACCES, "Permission denied", str(target))
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(skill_runtime.shutil, "copy2", failing)
    with pytest.raises(OSError) as raised:
        resolve(resolver, layers=layers_of(managed=managed, own=own))
    assert not isinstance(raised.value, SkillUnavailable)
    assert raised.value.errno == {"disk_full": errno.ENOSPC, "snapshot_write": errno.EACCES, "no_path": errno.EIO}[
        failure
    ]
    assert list(resolver.snapshots.iterdir()) == []


@pytest.mark.parametrize("layer", ["yours", "team"])
def test_a_file_a_skills_folder_cant_give_refuses_that_skills_layer(
    resolver, own, managed, team_cache, monkeypatch, layer,
):
    """The team's skill the user's own replaced travels too, so a file of its own that can't be read is the team's."""
    write(own.root / NAME, text=skill_md(name=NAME))
    team = write(team_cache / "skills" / NAME, text=skill_md(name=NAME)).parent
    (team / "references").mkdir()
    (team / "references" / "lint.md").write_text("Lint first.\n", encoding="utf-8", newline="\n")
    broken = own.root / NAME if layer == "yours" else team
    copy2 = shutil.copy2

    def failing(source, target, **kwargs):
        if Path(source).is_relative_to(broken):
            raise PermissionError(errno.EACCES, "Permission denied", str(source))
        return copy2(source, target, **kwargs)

    monkeypatch.setattr(skill_runtime.shutil, "copy2", failing)
    with pytest.raises(SkillUnavailable) as raised:
        resolve(resolver, layers=layers_of(managed=managed, own=own, team=team_of(team_cache, TEAM_PATH)))
    assert (raised.value.layer, raised.value.source_name) == (layer, "Team standards" if layer == "team" else None)
    assert type(raised.value.__cause__) is PermissionError
    assert list(resolver.snapshots.iterdir()) == []


@POSIX_MODES
def test_a_subfolder_of_your_skill_the_server_cant_list_refuses_rather_than_dropping_out(resolver, own, managed):
    """A walk passes over a folder it can't list, here one the server may search but not read, so the bundle would
    go without the references the skill names."""
    references = write(own.root / NAME, text=skill_md(name=NAME)).parent / "references"
    references.mkdir()
    (references / "lint.md").write_text("Lint first.\n", encoding="utf-8", newline="\n")
    references.chmod(stat.S_IXUSR)
    try:
        with pytest.raises(SkillUnavailable) as raised:
            resolve(resolver, layers=layers_of(managed=managed, own=own))
    finally:
        references.chmod(0o700)
    assert (raised.value.layer, type(raised.value.__cause__)) == ("yours", PermissionError)
    assert list(resolver.snapshots.iterdir()) == []


@pytest.mark.parametrize("layer", ["managed", "yours"])
def test_a_winners_hidden_paths_stay_out_of_its_bundle(resolver, own, managed, layer):
    """A skill kept as a git clone: its history, and the credential its remote URL can hold, never travel, and its
    9 MB of history count toward nothing, as chat leaves hidden files out of the same folder. A linked worktree's
    ``.git`` file, Finder's folder file and an interrupted save's temp stay out too."""
    folder = (managed.skills_dir if layer == "managed" else own.root) / NAME
    write(folder, text=skill_md(name=NAME))
    (folder / ".git" / "objects" / "pack").mkdir(parents=True)
    (folder / ".git" / "config").write_text(
        '[remote "origin"]\n\turl = https://x-access-token:secret@github.com/acme/skills\n',
        encoding="utf-8", newline="\n",
    )
    _sized(path=folder / ".git" / "objects" / "pack" / "big.pack", size=9 * 1024 * 1024)
    (folder / ".DS_Store").write_bytes(b"\x00Bud1")
    (folder / ".SKILL.md.abc123.tmp").write_text("half", encoding="utf-8", newline="\n")
    (folder / "worktree").mkdir()
    (folder / "worktree" / ".git").write_text("gitdir: /elsewhere/.git/worktrees/x\n", encoding="utf-8", newline="\n")
    (folder / "worktree" / "notes.md").write_text("Notes.\n", encoding="utf-8", newline="\n")

    _, bundle, snapshot = resolve(resolver, layers=layers_of(managed=managed, own=own))

    [bundled] = bundle.skills
    assert (bundled.layer, bundled.skipped_files) == (layer, [])
    assert set(files_of(snapshot / NAME)) == {"SKILL.md", "worktree/notes.md", REPLACED_BUILT_IN}
    [skill] = bundle_plugin_skills(snapshot=snapshot, bundle=bundle)
    assert [file.path for file in skill.files] == [REPLACED_BUILT_IN, "worktree/notes.md"]


def test_the_bundles_replaced_skills_keep_their_plugin_slots_past_the_file_cap(resolver, own, managed, team_cache):
    """A thin override follows them, and the team's ``SKILL.md`` follows its own references, so the cap leaves out
    the winner's own files instead, though they sort first."""
    folder = write(own.root / NAME, text=skill_md(name=NAME, body="Follow `replaced/team.md`, with these changes.")).parent
    (folder / "references").mkdir()
    for index in range(300):
        (folder / "references" / f"{index:03}.md").write_text(f"Page {index}.\n", encoding="utf-8", newline="\n")
    team = write(team_cache / "skills" / NAME, text=skill_md(name=NAME, body="Run the checks in references/lint.md.")).parent
    (team / "references").mkdir()
    (team / "references" / "lint.md").write_text("Lint first.\n", encoding="utf-8", newline="\n")

    _, bundle, snapshot = resolve(resolver, layers=layers_of(managed=managed, own=own, team=team_of(team_cache, TEAM_PATH)))

    [skill] = bundle_plugin_skills(snapshot=snapshot, bundle=bundle)
    kept = PLUGIN_SKILL_FILES_MAX - 3
    assert [file.path for file in skill.files] == [
        REPLACED_BUILT_IN, REPLACED_TEAM, f"{REPLACED_TEAM_FOLDER}/references/lint.md",
        *(f"references/{index:03}.md" for index in range(kept)),
    ]
    assert bundle.skills[0].skipped_files == [f"references/{index:03}.md" for index in range(kept, 300)]


def test_your_skill_above_the_team_carries_the_teams_whole_skill(resolver, own, managed, team_cache):
    """The team's ``SKILL.md`` names its references by their paths in its own folder, which ``replaced/team/``
    keeps, while its hidden files stay out, as the winner's do."""
    team = write(team_cache / "skills" / NAME, text=skill_md(name=NAME, body="Run the checks in references/lint.md.")).parent
    (team / "references").mkdir()
    (team / "references" / "lint.md").write_text("Lint first.\n", encoding="utf-8", newline="\n")
    (team / ".notes.md").write_text("Hidden.\n", encoding="utf-8", newline="\n")
    write(own.root / NAME, text=skill_md(name=NAME, body="Follow `replaced/team.md`, with these changes."))

    _, bundle, snapshot = resolve(resolver, layers=layers_of(managed=managed, own=own, team=team_of(team_cache, TEAM_PATH)))

    copied = snapshot / NAME
    assert (bundle.skills[0].layer, bundle.skills[0].replaced) == ("yours", ["team", "built_in"])
    assert (copied / REPLACED_TEAM).read_bytes() == (team / "SKILL.md").read_bytes()
    assert files_of(copied / REPLACED_TEAM_FOLDER) == {"references/lint.md": b"Lint first.\n"}
    [skill] = bundle_plugin_skills(snapshot=snapshot, bundle=bundle)
    assert f"{REPLACED_TEAM_FOLDER}/references/lint.md" in {file.path for file in skill.files}


def test_the_teams_replaced_skill_counts_toward_its_own_8_mb(resolver, own, managed, team_cache):
    """The team's skill is a skill of its own, so a winner of 4 MB over a team skill of 5 MB goes in whole."""
    _sized(path=write(team_cache / "skills" / NAME, text=skill_md(name=NAME)).parent / "data.bin", size=5 * 1024 * 1024)
    _sized(path=write(own.root / NAME, text=skill_md(name=NAME)).parent / "data.bin", size=4 * 1024 * 1024)
    _, bundle, snapshot = resolve(
        resolver, layers=layers_of(managed=managed, own=own, team=team_of(team_cache, TEAM_PATH)),
    )
    assert (bundle.skills[0].layer, bundle.skills[0].replaced) == ("yours", ["team", "built_in"])
    assert (snapshot / NAME / "data.bin").stat().st_size == 4 * 1024 * 1024
    assert (snapshot / NAME / REPLACED_TEAM_FOLDER / "data.bin").stat().st_size == 5 * 1024 * 1024


@pytest.mark.parametrize("over", ["file", "skill_md"])
def test_a_replaced_team_skill_over_its_own_8_mb_refuses_naming_the_team_skill(
    resolver, own, managed, team_cache, monkeypatch, over,
):
    """The refusal names the skill that is over the limit, so the card sends the person to the team source, and the
    copy stops before it writes past the limit. The team's ``SKILL.md`` counts toward the team skill's limit, though
    it travels as ``replaced/team.md``."""
    padding = "x" * (8 * 1024 * 1024) if over == "skill_md" else "The team's take."
    team = write(team_cache / "skills" / NAME, text=skill_md(name=NAME, body=padding)).parent
    if over == "file":
        _sized(path=team / "data.bin", size=8 * 1024 * 1024)
    write(own.root / NAME, text=skill_md(name=NAME, body="Follow `replaced/team.md`, with these changes."))
    copied: list[int] = []
    copy2 = shutil.copy2

    def counting(source, target, **kwargs):
        copied.append(Path(source).stat().st_size)
        return copy2(source, target, **kwargs)

    monkeypatch.setattr(skill_runtime.shutil, "copy2", counting)
    with pytest.raises(SkillUnavailable) as raised:
        resolve(resolver, layers=layers_of(managed=managed, own=own, team=team_of(team_cache, TEAM_PATH)))
    assert (raised.value.name, raised.value.layer, raised.value.source_name) == (NAME, "team", "Team standards")
    assert type(raised.value.__cause__) is SnapshotTooLarge
    assert sum(copied) <= 8 * 1024 * 1024
    assert list(resolver.snapshots.iterdir()) == []


@LINKS
def test_what_the_copy_leaves_out_is_listed_beside_what_a_plugin_skips(resolver, own, managed, tmp_path):
    """An unedited copy of the shipped skill kept in a subfolder claims the name, so Codex would list it, and a link
    may point anywhere. Neither travels, and the bundle's list names both."""
    folder = write(own.root / NAME, text=skill_md(name=NAME)).parent
    write(folder / "original", text=SHIPPED.decode("utf-8"))
    shared = write(tmp_path / "shared", text="Shared.\n").parent
    (folder / "lint.md").symlink_to(shared / "SKILL.md")
    (folder / "references").symlink_to(shared, target_is_directory=True)
    (folder / "assets").mkdir()
    (folder / "assets" / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\xff\xfe")

    _, bundle, snapshot = resolve(resolver, layers=layers_of(managed=managed, own=own))

    assert bundle.skills[0].skipped_files == ["assets/logo.png", "lint.md", "original", "references"]
    assert set(files_of(snapshot / NAME)) == {"SKILL.md", "assets/logo.png", REPLACED_BUILT_IN}


def test_a_folder_windows_calls_a_junction_stays_out_of_the_bundle(resolver, own, managed, monkeypatch):
    """Python 3.12 walks into a junction, as a folder, though a link's files never travel."""
    folder = write(own.root / NAME, text=skill_md(name=NAME)).parent
    (folder / "references").mkdir()
    (folder / "references" / "lint.md").write_text("Lint first.\n", encoding="utf-8", newline="\n")
    (folder / "loop").mkdir()
    (folder / "loop" / "lint.md").write_text("Lint first.\n", encoding="utf-8", newline="\n")
    is_junction = Path.is_junction
    monkeypatch.setattr(Path, "is_junction", lambda path: path == folder / "loop" or is_junction(path))
    _, bundle, snapshot = resolve(resolver, layers=layers_of(managed=managed, own=own))
    assert set(files_of(snapshot / NAME)) == {"SKILL.md", "references/lint.md", REPLACED_BUILT_IN}
    assert bundle.skills[0].skipped_files == ["loop"]


@pytest.mark.skipif(os.name != "nt", reason="A junction is Windows' folder link")
def test_a_junction_in_your_skill_stays_out_of_the_bundle(resolver, own, managed):
    import _winapi

    folder = write(own.root / NAME, text=skill_md(name=NAME)).parent
    (folder / "references").mkdir()
    (folder / "references" / "lint.md").write_text("Lint first.\n", encoding="utf-8", newline="\n")
    _winapi.CreateJunction(str(folder / "references"), str(folder / "loop"))
    _, bundle, snapshot = resolve(resolver, layers=layers_of(managed=managed, own=own))
    assert set(files_of(snapshot / NAME)) == {"SKILL.md", "references/lint.md", REPLACED_BUILT_IN}
    assert bundle.skills[0].skipped_files == ["loop"]


def test_a_managed_winner_that_keeps_the_shipped_version_records_its_content_too(resolver, own, managed):
    """An operator's edit of a copied built-in keeps its ``metadata.version``, so two edits differ by their digest.
    A managed winner pins no team revision, so the task's summary counts no team item for it."""
    write(managed.skills_dir / NAME, text=skill_md(name=NAME, metadata={"version": "6"}, body="The operator's edit."))
    resolution, bundle, _ = resolve(resolver, layers=layers_of(managed=managed, own=own))
    [bundled] = bundle.skills
    assert (bundled.layer, bundled.version) == ("managed", f"6+{bundled.content_hash[:12]}")
    assert (resolution.items[0].version, resolution.summary) == (bundled.version, "1 skill")


def test_a_team_winner_names_its_source_by_id(resolver, team_cache):
    write(team_cache / "skills" / NAME, text=skill_md(name=NAME))
    resolution, bundle, _ = resolve(resolver, layers=SkillLayers(team=(team_of(team_cache, TEAM_PATH),)))
    assert (bundle.skills[0].source_id, bundle.skills[0].source_name) == ("team-source", "Team standards")
    assert resolution.summary == "1 skill · 1 team item version-pinned"


def test_adapt_writes_a_yaml_1_1_scalar_as_the_value_it_reads_as():
    """The frontmatter is read as YAML 1.1 and dumped again, so ``on`` comes back as ``true``, as the docstring and
    FACTORY.md say."""
    adapted = adapt_skill_markdown(text="---\nname: a\nargument-hint: on\n---\nBody\n", name="a", inherit=REQUIRES)
    assert adapted == "---\nname: a\nargument-hint: true\nmetadata:\n  cowork.requires: x, y\n---\nBody\n"


def test_a_snapshot_with_a_file_the_skill_kept_read_only_can_be_removed(own, managed, tmp_path):
    """On Windows a read-only file refuses its unlink, so the copy leaves none for a records delete to trip on."""
    resolver = SkillRuntimeResolver(Mock(root=tmp_path / "coding" / SKILL_LIBRARY_FOLDER))
    folder = write(own.root / NAME, text=skill_md(name=NAME)).parent
    lint = folder / "references" / "lint.md"
    lint.parent.mkdir()
    lint.write_text("Lint first.\n", encoding="utf-8", newline="\n")
    lint.chmod(stat.S_IREAD)
    try:
        _, _, snapshot = resolve(resolver, layers=layers_of(managed=managed, own=own))
    finally:
        lint.chmod(0o644)
    assert (snapshot / NAME / "references" / "lint.md").stat().st_mode & stat.S_IWUSR
    skill_runtime.remove_skill_snapshot(coding_root=tmp_path / "coding", session_id="session")
    assert not snapshot.exists()


def _read_only_snapshot_as_windows(*, snapshot: Path, monkeypatch) -> None:
    """A snapshot holding a read-only file, with an unlink that refuses one, as Windows' does. A Code task's copy,
    or one an earlier build made, can hold such a file."""
    lint = write(snapshot / NAME, text="Mine.\n").parent / "lint.md"
    lint.write_text("Lint first.\n", encoding="utf-8", newline="\n")
    lint.chmod(stat.S_IREAD)
    unlink = os.unlink

    def as_windows(path, *, dir_fd=None):
        if not os.stat(path, dir_fd=dir_fd, follow_symlinks=False).st_mode & stat.S_IWRITE:
            raise PermissionError(errno.EACCES, "Access is denied", path)
        unlink(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "unlink", as_windows)


def test_a_snapshot_removal_clears_a_read_only_bit_that_refuses_an_unlink(tmp_path, monkeypatch):
    snapshot = tmp_path / SKILL_LIBRARY_FOLDER / SNAPSHOTS_FOLDER / "session"
    _read_only_snapshot_as_windows(snapshot=snapshot, monkeypatch=monkeypatch)
    skill_runtime.remove_skill_snapshot(coding_root=tmp_path, session_id="session")
    assert not snapshot.exists()
    # A repeated cleanup is already complete and skips the held-file retry delay.
    clock = Mock(spec=paths.time)
    monkeypatch.setattr(paths, "time", clock)
    skill_runtime.remove_skill_snapshot(coding_root=tmp_path, session_id="session")
    clock.sleep.assert_not_called()


@pytest.mark.skipif(os.name == "nt", reason="Directory descriptors are available on POSIX")
def test_legacy_snapshot_removes_a_reference_with_a_literal_posix_backslash(tmp_path):
    root = tmp_path / SKILL_LIBRARY_FOLDER / SNAPSHOTS_FOLDER
    snapshot = root / "legacy-session"
    references = snapshot / "research" / "references"
    references.mkdir(parents=True)
    (references / r"chapter\notes.md").write_text("Legacy research notes")
    sibling = root / "other-session"
    sibling.mkdir()

    skill_runtime.remove_skill_snapshot(coding_root=tmp_path, session_id=snapshot.name)

    assert not snapshot.exists()
    assert sibling.is_dir()


@pytest.mark.skipif(os.name == "nt", reason="Directory descriptors are available on POSIX")
def test_an_unmarked_legacy_snapshot_is_removed_through_its_open_parent(tmp_path, monkeypatch):
    root = tmp_path / SKILL_LIBRARY_FOLDER / SNAPSHOTS_FOLDER
    snapshot = root / "legacy-session"
    snapshot.mkdir(parents=True)
    (snapshot / "instructions.md").write_text("Launch instructions")
    sibling = root / "other-session"
    sibling.mkdir()
    root_stat, snapshot_stat = root.stat(), snapshot.stat()
    unlink, rmdir = os.unlink, os.rmdir
    descriptors = []

    def unlink_file(path, *, dir_fd=None):
        if path == "instructions.md":
            assert os.path.samestat(os.fstat(dir_fd), snapshot_stat)
            descriptors.append(dir_fd)
        return unlink(path, dir_fd=dir_fd)

    def remove_directory(path, *, dir_fd=None):
        if path == snapshot.name:
            assert os.path.samestat(os.fstat(dir_fd), root_stat)
            descriptors.append(dir_fd)
        return rmdir(path, dir_fd=dir_fd)

    with monkeypatch.context() as patch:
        patch.setattr(os, "unlink", unlink_file)
        patch.setattr(os, "rmdir", remove_directory)
        skill_runtime.remove_skill_snapshot(coding_root=tmp_path, session_id=snapshot.name)

    assert not snapshot.exists() and sibling.is_dir()
    assert len(descriptors) == 2
    for fd in descriptors:
        with pytest.raises(OSError) as closed:
            os.fstat(fd)
        assert closed.value.errno == errno.EBADF


def test_marked_snapshot_finishes_removal_when_the_empty_directory_is_briefly_held(tmp_path, monkeypatch):
    root = tmp_path / SKILL_LIBRARY_FOLDER / SNAPSHOTS_FOLDER
    snapshot = root / "session"
    snapshot.mkdir(parents=True)
    (snapshot / BUNDLE_FILE).write_text("{}")
    (snapshot / "SKILL.md").write_text("Temporary instructions")
    sibling = root / "other-session"
    sibling.mkdir()
    (sibling / "SKILL.md").write_text("Keep these instructions")
    rmdir = os.rmdir
    attempts = []

    def held_once(path, *, dir_fd=None):
        if (dir_fd is None and Path(path) == snapshot) or (
            dir_fd is not None and path == snapshot.name and os.path.samestat(os.fstat(dir_fd), root.stat())
        ):
            attempts.append(path)
            if len(attempts) == 1:
                assert not list(snapshot.iterdir())
                raise OSError(errno.EBUSY, "Directory is held")
        return rmdir(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "rmdir", held_once)
    monkeypatch.setattr(paths, "_HELD_FILE_RETRY_S", 0)
    skill_runtime.remove_skill_snapshot(coding_root=tmp_path, session_id=snapshot.name, factory_only=True)

    assert len(attempts) == 2 and not snapshot.exists()
    assert (sibling / "SKILL.md").read_text() == "Keep these instructions"


@LINKS
def test_a_linked_bundle_marker_cannot_establish_ownership_of_a_snapshot(tmp_path):
    snapshot = tmp_path / SKILL_LIBRARY_FOLDER / SNAPSHOTS_FOLDER / "session"
    snapshot.mkdir(parents=True)
    marker = tmp_path / "another-bundle.json"
    marker.write_text("{}")
    (snapshot / BUNDLE_FILE).symlink_to(marker)
    instructions = snapshot / "SKILL.md"
    instructions.write_text("Keep the ordinary snapshot")

    skill_runtime.remove_skill_snapshot(coding_root=tmp_path, session_id="session", factory_only=True)

    assert instructions.read_text() == "Keep the ordinary snapshot"
    assert (snapshot / BUNDLE_FILE).is_symlink() and marker.read_text() == "{}"


@pytest.mark.skipif(os.name == "nt", reason="Removal through a pinned directory descriptor is POSIX-only")
def test_factory_snapshot_cleanup_preserves_a_replacement_at_the_same_path(tmp_path, monkeypatch):
    snapshot = tmp_path / SKILL_LIBRARY_FOLDER / SNAPSHOTS_FOLDER / "session"
    snapshot.mkdir(parents=True)
    (snapshot / BUNDLE_FILE).write_text("{}")
    (snapshot / "SKILL.md").write_text("Factory copy")
    moved = snapshot.with_name("previous")
    scan = skill_runtime.dir_scandir

    def move_before_listing(directory):
        snapshot.rename(moved)
        snapshot.mkdir()
        (snapshot / "SKILL.md").write_text("Replacement")
        return scan(directory)

    monkeypatch.setattr(skill_runtime, "dir_scandir", move_before_listing)
    skill_runtime.remove_skill_snapshot(coding_root=tmp_path, session_id="session", factory_only=True)

    assert (snapshot / "SKILL.md").read_text() == "Replacement"
    assert list(moved.iterdir()) == []


@pytest.mark.parametrize("removal", ["cleanup", "resolve_again"])
def test_a_snapshot_a_task_leaves_read_only_is_removed_and_replaced(resolver, own, managed, monkeypatch, removal):
    """A task's cleanup, and a resolve that writes the session's snapshot afresh, clear the same bit, so the old
    copy neither stays behind nor stops the new one's rename."""
    _read_only_snapshot_as_windows(snapshot=resolver.snapshots / "session", monkeypatch=monkeypatch)
    if removal == "cleanup":
        resolver.cleanup("session")
        assert not (resolver.snapshots / "session").exists()
    else:
        write(own.root / NAME, text=skill_md(name=NAME, body="Mine, again."))
        _, bundle, snapshot = resolve(resolver, layers=layers_of(managed=managed, own=own))
        assert bundle.skills[0].layer == "yours"
        assert not (snapshot / NAME / "lint.md").exists()


def _write_helper(folder: Path, name: str, *, requires: str = "", projects: str = "", description: str = "rules") -> Path:
    text = skill_md(name=name, claims=None, metadata={"cowork.requires": requires, "projects": projects})
    return write(folder / name, text=text.replace("Their take on it.", description, 1))


def _build_lite(own: SkillService, *, kind_requires: str = "findings-format") -> None:
    write(own.root / "feature", text=skill_md(name="feature", claims="feature", metadata={
        "cowork.agents": "start-work: start-work, build: build-lite, review: review-own-pr",
        "cowork.requires": kind_requires,
    }))


def _graph(own: SkillService, *, harness="claude_code", kind="feature", role="build", **layers):
    return skill_runtime.resolve_factory_graph(
        work_kind=kind, flow_agent=role, harness=harness, layers=SkillLayers(own=own, project_name="auth", **layers),
    )


@pytest.mark.parametrize(("kind", "agent"), [
    ("feature", "build"), ("feature", "review"), ("feature", "start_work"), ("general", "answer"),
    ("pr_review", "pr_review"), ("pr_fix", "review"), ("debug", "debug"), (None, "build"), (None, "coordinator"),
])
def test_packaged_graph_preserves_default_bundles_and_old_items(own, kind, agent):
    graph = _graph(own, kind=kind, role=agent)
    assert graph.preview.refusal is None
    assert graph.preview.warnings == []
    assert [skill.name for skill in graph.preview.skills] == list(starter_skill_names(kind, agent))


@pytest.mark.parametrize(("form", "gets_it"), [("thin", True), ("copy", False)])
def test_a_thin_version_saved_before_the_built_in_required_a_skill_gets_it(own, form, gets_it):
    # A copy's own text is as old as its list, so it names no skill the list lacks.
    write(own.root / "kickoff-ticket", text=skill_md(name="kickoff-ticket", claims="kickoff-ticket", metadata=THIN_OF_BUILT_IN | {
        "cowork.adapted_form": form, "cowork.requires": "cowork-review, findings-format",
    }))
    graph = _graph(own)
    assert graph.preview.refusal is None
    build = next(skill for skill in graph.preview.skills if skill.name == "kickoff-ticket")
    assert build.layer == "yours"
    assert ("work-item-format" in {skill.name for skill in graph.preview.skills}) is gets_it


def test_an_edited_packaged_helper_supplies_its_own_body_and_dependencies(resolver, own):
    _build_lite(own, kind_requires="")
    _write_helper(own.root, "build-lite", requires="pdf")
    shutil.copytree(BUILTIN_SKILLS_DIR / "pdf", own.root / "pdf")
    assert _graph(own).candidates["pdf"][0].layer == "built_in"
    own.update_skill("pdf", projects=["auth"])
    assert _graph(own).candidates["pdf"][0].layer == "built_in"

    own.update_skill("pdf", instructions="Use our PDF instructions.",
                     factory_fields=FactorySkillFields(factory_requires="pdf-check"))
    _write_helper(own.root, "pdf-check")
    graph = _graph(own)
    assert graph.preview.refusal is None
    assert graph.candidates["pdf"][0].layer == "yours"
    assert next(node for node in graph.preview.skills if node.name == "pdf").requires == ["pdf-check"]
    resolver.resolve("edited", None, factory_graph=graph)
    skills = bundle_plugin_skills(snapshot=resolver.snapshots / "edited", bundle=resolver.factory_bundle("edited"))
    assert "Use our PDF instructions." in next(skill.markdown for skill in skills if skill.name == "pdf")
    assert "pdf-check" in {skill.name for skill in skills}


def test_a_legacy_duplicate_role_uses_its_first_nonempty_skill(own):
    write(own.root / "feature", text=skill_md(name="feature", claims="feature", metadata={
        "cowork.agents": "build: , build: build-one, build: build-two",
    }))
    _write_helper(own.root, "build-one")
    graph = _graph(own)
    assert graph.preview.refusal is None and graph.agent_skill == "build-one"
    assert "build-two" not in graph.candidates


def test_selected_graph_pins_each_helper_and_rewrites_only_plugin_references(resolver, own):
    _build_lite(own, kind_requires="findings-format, test-first")
    path = _write_helper(own.root, "build-lite", requires="git-hygiene, test-first")
    body = "Use git-hygiene, test-first, and literal cowork.requires here.\r\n"
    path.write_bytes(path.read_text().split("Their own instructions.")[0].replace("\n", "\r\n").encode() + body.encode())
    _write_helper(own.root, "git-hygiene", requires="commit-style")
    _write_helper(own.root, "test-first", requires="commit-style")
    _write_helper(own.root, "commit-style")
    graph = _graph(own)
    assert graph.preview.roots == ["feature", "build-lite"]
    assert graph.agent_skill == "build-lite"
    assert graph.preview.refusal is None
    names = [node.name for node in graph.preview.skills]
    assert names == ["feature", "build-lite", "git-hygiene", "commit-style", "test-first", "findings-format"]
    # Even an edit between selection and copying must not change the selected document or its edges.
    _write_helper(own.root, "build-lite", requires="new-helper")
    resolver.resolve("first", None, factory_graph=graph)
    snapshot = resolver.snapshots / "first"
    bundle = resolver.factory_bundle("first")
    assert bundle.agent_skill == "build-lite"
    assert [entry.name for entry in bundle.skills] == names
    assert [entry.layer for entry in bundle.skills] == ["yours"] * 5 + ["built_in"]
    assert all(entry.version for entry in bundle.skills)
    assert not (snapshot / "build-lite" / "replaced").exists()
    assert (snapshot / "feature" / "replaced" / "built-in.md").exists()
    [native] = bundle_plugin_skills(snapshot=snapshot, bundle=bundle, offset=1, limit=1)
    [plugin] = bundle_plugin_skills(snapshot=snapshot, bundle=bundle, offset=1, limit=1, namespace_requires=True)
    assert parse_skill_text(native.markdown, native.name).metadata["cowork.requires"] == "git-hygiene, test-first"
    assert parse_skill_text(plugin.markdown, plugin.name).metadata["cowork.requires"] == (
        "cowork-factory:git-hygiene, cowork-factory:test-first"
    )
    assert native.markdown.endswith(body) and plugin.markdown.endswith(body)
    assert _graph(own).preview.refusal.name == "new-helper"
    assert (snapshot / "build-lite" / "SKILL.md").read_bytes() == native.markdown.encode()
    assert bundle_plugin_skills(snapshot=snapshot, bundle=bundle, offset=len(bundle.skills), limit=2) == []


def test_missing_cycle_and_repair_do_not_leave_a_snapshot(resolver, own):
    _build_lite(own)
    _write_helper(own.root, "build-lite", requires="git-hygiene")
    _write_helper(own.root, "git-hygiene", requires="commit-style")
    missing = _graph(own)
    assert missing.preview.refusal.model_dump() == {
        "code": "skill_missing", "name": "commit-style", "chain": ["build-lite", "git-hygiene", "commit-style"],
    }
    _write_helper(own.root, "commit-style", requires="build-lite")
    cycle = _graph(own)
    assert cycle.preview.refusal.model_dump() == {
        "code": "skill_cycle", "name": "build-lite", "chain": ["build-lite", "git-hygiene", "commit-style", "build-lite"],
    }
    for refused in [missing, cycle]:
        with pytest.raises(skill_runtime.FactorySkillGraphError) as error:
            resolver.resolve("retry", None, factory_graph=refused)
        assert error.value.refusal == refused.preview.refusal
        assert list(resolver.snapshots.iterdir()) == []
    _write_helper(own.root, "commit-style")
    resolver.resolve("retry", None, factory_graph=_graph(own))
    assert resolver.factory_bundle("retry").agent_skill == "build-lite"


def test_absent_packaged_document_can_be_supplied_by_a_higher_layer(own, tmp_path, monkeypatch):
    monkeypatch.setattr(skill_runtime, "BUILTIN_SKILLS_DIR", tmp_path / "missing-package")
    assert _graph(own, kind=None, role="coordinator").preview.refusal.name == "coordinator"
    write(own.root / "coordinator", text=skill_md(name="coordinator", claims="coordinator"))
    graph = _graph(own, kind=None, role="coordinator")
    assert graph.preview.refusal is None
    assert [(node.name, node.layer) for node in graph.preview.skills] == [("coordinator", "yours")]


def test_moved_team_source_preserves_a_previous_pin_on_failed_retry(resolver, own, team_cache):
    _build_lite(own, kind_requires="")
    _write_helper(team_cache / "skills", "build-lite")
    team = team_of(team_cache, "skills/build-lite/SKILL.md")
    graph = _graph(own, team=(team,))
    resolver.resolve("session", None, factory_graph=graph)
    previous = files_of(resolver.snapshots / "session")
    (team_cache / ".git" / "HEAD").write_text("b" * 40 + "\n")
    with pytest.raises(SkillUnavailable) as moved:
        resolver.resolve("session", None, factory_graph=graph)
    assert moved.value.name == "build-lite" and moved.value.layer == "team"
    assert files_of(resolver.snapshots / "session") == previous
    assert [path.name for path in resolver.snapshots.iterdir()] == ["session"]


def test_snapshot_publish_failure_restores_the_original_legacy_session(resolver, own, monkeypatch):
    session_id = "legacy session_1.2"
    graph = _graph(own, kind=None, role="coordinator")
    resolver.resolve(session_id, None, factory_graph=graph)
    previous = files_of(resolver.snapshots / session_id)
    rename = skill_runtime.dir_rename

    def fail_publish(source, source_name, destination, destination_name):
        if destination_name == session_id and not source_name.endswith(".old"):
            raise OSError("snapshot publication interrupted")
        rename(source, source_name, destination, destination_name)

    monkeypatch.setattr(skill_runtime, "dir_rename", fail_publish)
    with pytest.raises(OSError, match="publication interrupted"):
        resolver.resolve(session_id, None, factory_graph=graph)
    assert files_of(resolver.snapshots / session_id) == previous
    assert [path.name for path in resolver.snapshots.iterdir()] == [session_id]


@pytest.mark.parametrize("factory", [False, True], ids=["code", "factory"])
def test_a_factory_task_takes_no_instruction_file_or_workflow_from_a_source(tmp_path, own, factory):
    """A Factory agent's launch text carries the team's instruction files, so its task holds no second copy."""
    cache = tmp_path / "source"
    (cache / ".github" / "workflows").mkdir(parents=True)
    (cache / ".github" / "workflows" / "lint.yml").write_text("name: lint\n", encoding="utf-8")
    (cache / "AGENTS.md").write_text("Run the linter first.\n", encoding="utf-8")
    source = TeamSkillSource(
        id="team", name="factory-skills", repository="sample", applied_revision=REVISION,
        available_revision=REVISION, cache_path=str(cache),
    )
    library = Mock(root=tmp_path / "library")
    library.cache_for.return_value = (source, cache)
    project = CodeProject(id="auth", name="auth", skill_sources=[
        ProjectSkillSource(source_id=source.id, enabled_paths=["AGENTS.md", ".github/workflows/lint.yml"]),
    ])
    graph = _graph(own, kind=None, role="coordinator") if factory else None

    resolution = SkillRuntimeResolver(library).resolve("session", project, factory_graph=graph)

    team = [(item.kind, item.source_path) for item in resolution.items if item.origin == "team"]
    if factory:
        assert team == []
        assert resolution.developer_instructions == ""
        library.cache_for.assert_not_called()
    else:
        assert team == [("instructions", "AGENTS.md"), ("workflow", ".github/workflows/lint.yml")]
        assert "## Instructions: AGENTS.md" in resolution.developer_instructions
        assert "## Workflow: lint" in resolution.developer_instructions


def test_snapshot_name_must_be_one_directory_entry(resolver, own):
    graph = _graph(own, kind=None, role="coordinator")
    with pytest.raises(ValueError, match="one direct child"):
        resolver.resolve("group/session", None, factory_graph=graph)
    assert list(resolver.snapshots.iterdir()) == []


@pytest.mark.parametrize("current", [False, True], ids=["legacy", "current"])
def test_pinned_page_verifies_each_file_including_the_plugin_payload(resolver, own, current):
    folder = write(own.root / "coordinator", text=skill_md(name="coordinator", claims="coordinator")).parent
    (folder / "run").write_text("original")
    if current:
        resolver.resolve("session", None, factory_graph=_graph(own, kind=None, role="coordinator"))
    else:
        resolver.resolve("session", None, factory_layers=SkillLayers(own=own), factory_skill_names=("coordinator",))
    snapshot = resolver.snapshots / "session"
    bundle = resolver.factory_bundle("session")
    assert bundle.schema_version == (2 if current else 1)
    page = dict(snapshot=snapshot, bundle=bundle, offset=0, limit=32, namespace_requires=False)
    assert verified_plugin_page(**page) == bundle_plugin_skills(snapshot=snapshot, bundle=bundle)
    pinned = snapshot / "coordinator" / "run"
    if current and os.name != "nt":
        mode = pinned.stat().st_mode
        pinned.chmod(mode ^ 0o100)
        with pytest.raises(ValueError, match="pinned skill files changed"):
            verified_plugin_page(**page)
        pinned.chmod(mode)
    pinned.write_text("edited")
    with pytest.raises(ValueError, match="pinned skill files changed"):
        verified_plugin_page(**page)


@pytest.mark.parametrize("requirements", [
    '  cowork.requires: "helper" # local comment',
    "  cowork.requires: >-\n    helper",
    "  <<: {cowork.requires: helper}",
    "  cowork.requires: &deps helper\n  other: *deps\n  more: *deps",
    "  cowork.requires: &deps >-\n    helper\n  other: *deps\n  more: *deps",
])
def test_plugin_requirements_preserve_other_yaml_and_line_endings(resolver, own, requirements):
    label = "coordinator"
    yaml = ('---\nname: coordinator\ndescription: "Keep my quoting." # untouched\nmetadata:\n'
            '  cowork.builtin: "coordinator"\n  version: "1.10"\n' + requirements + "\n---\nBody mentions helper.\n")
    write(own.root / label, text=yaml)
    (own.root / label / "SKILL.md").write_bytes(yaml.replace("\n", "\r\n").encode())
    _write_helper(own.root, "helper")
    graph = _graph(own, kind=None, role=label)
    resolver.resolve("session", None, factory_graph=graph)
    bundle = resolver.factory_bundle("session")
    [plugin] = bundle_plugin_skills(snapshot=resolver.snapshots / "session", bundle=bundle,
                                   namespace_requires=True, limit=1)
    metadata = parse_skill_text(plugin.markdown.replace("\r\n", "\n"), label).metadata
    assert metadata["cowork.requires"] == "cowork-factory:helper"
    if "&deps" in requirements:
        assert metadata["other"] == metadata["more"] == "helper"
    assert 'description: "Keep my quoting." # untouched\r\n' in plugin.markdown
    assert '  version: "1.10"\r\n' in plugin.markdown
    assert plugin.markdown.endswith("---\r\nBody mentions helper.\r\n")


def test_fifth_hop_warns_but_an_alternate_short_path_loads_its_dependencies(own):
    _build_lite(own, kind_requires="")
    for name, requires in [("build-lite", "git-hygiene"), ("git-hygiene", "commit-style"), ("commit-style", "d1"),
                           ("d1", "d2"), ("d2", "d3"), ("d3", "d4"), ("d4", "")]:
        _write_helper(own.root, name, requires=requires)
    graph = _graph(own)
    assert graph.preview.refusal is None
    assert [w.model_dump() for w in graph.preview.warnings] == [{"code": "skill_depth", "name": "d3", "parent": "build-lite"}]
    assert "d2" in graph.candidates and "d3" not in graph.candidates
    _build_lite(own, kind_requires="d2")
    graph = _graph(own)
    assert graph.preview.warnings == [] and graph.preview.refusal is None
    assert {"d2", "d3", "d4"}.issubset(node.name for node in graph.preview.skills)


def test_off_for_project_is_distinct_from_absent_and_an_enabled_lower_layer_can_win(own, team_cache):
    _build_lite(own, kind_requires="")
    _write_helper(own.root, "build-lite", requires="other-notes")
    _write_helper(own.root, "other-notes", requires="never-looked-up", projects="billing")
    graph = _graph(own)
    assert graph.preview.refusal is None
    assert [w.model_dump() for w in graph.preview.warnings] == [
        {"code": "skill_disabled", "name": "other-notes", "parent": "build-lite"},
    ]
    assert "never-looked-up" not in graph.candidates
    _write_helper(team_cache, "other-notes")
    source = team_of(team_cache, "other-notes/SKILL.md")
    graph = _graph(own, team=(source,))
    assert graph.preview.warnings == []
    winner = next(node for node in graph.preview.skills if node.name == "other-notes")
    assert (winner.layer, winner.source_name, winner.version) == ("team", "Team standards", REVISION)
    _write_helper(own.root, "build-lite", requires="team-off")
    graph = _graph(own, disabled_team_names=lambda: frozenset({"team-off"}))
    assert graph.preview.refusal is None and graph.preview.warnings[0].code == "skill_disabled"


def test_visible_shared_helper_requires_transitively_and_own_copy_wins(personal_deployment, monkeypatch, tmp_path):
    from tests.test_shared_skills import ALICE, BOB, PARTITION_A, SUB_A, _entry, _write_list

    monkeypatch.setenv("COWORK_SHARED_DIR", str(tmp_path / "registry"))
    get_app_settings.cache_clear()
    own = SkillService(BOB)
    _build_lite(own, kind_requires="")
    _write_helper(own.root, "build-lite", requires="shared-rules")
    _write_helper(SkillService(ALICE).root, "shared-rules", requires="shared-format")
    _write_helper(own.root, "shared-format")
    _write_list([_entry(sub=SUB_A, partition=PARTITION_A, skill="shared-rules")])
    assert SkillService(LOCAL_SCOPE).shared_with_owner() == {}
    graph = _graph(own)
    assert graph.preview.refusal is None
    assert next(s for s in graph.preview.skills if s.name == "shared-rules").source_name == "Shared with you"
    assert "shared-format" in graph.candidates
    _write_helper(own.root, "shared-rules")
    graph = _graph(own)
    assert "shared-format" not in graph.candidates
    assert next(s for s in graph.preview.skills if s.name == "shared-rules").source_name == "Yours"


@pytest.mark.parametrize(("harness", "prefix", "budget"), [
    ("claude_code", "cowork-factory:", 4000), ("codex_engine", "", 8000), ("codex_tab", "", 8000),
])
def test_catalog_boundary_uses_characters_and_distinguishes_entry_and_listing(own, harness, prefix, budget):
    names = ["coordinator", *(f"helper-{index}" for index in range(7))]
    def write_listing(lengths):
        for name, length in zip(names, lengths, strict=True):
            metadata = {"cowork.requires": ", ".join(names[1:])} if name == "coordinator" else {}
            md = skill_md(name=name, claims="coordinator" if name == "coordinator" else None, metadata=metadata)
            description = "é" * (length - len(prefix + name + ": "))
            write(own.root / name, text=md.replace("Their take on it.", description))

    # Seven newlines join eight skills. Every catalog entry is within the single-entry budget.
    size, remainder = divmod(budget - 7, 8)
    lengths = [size + (i < remainder) for i in range(8)]
    write_listing(lengths)
    graph = _graph(own, kind=None, role="coordinator", harness=harness)
    assert graph.preview.warnings == []
    lengths[0] += 1
    write_listing(lengths)
    assert [w.code for w in _graph(own, kind=None, role="coordinator", harness=harness).preview.warnings] == ["skill_catalog_budget"]
    lengths = [1536] + [40] * 7
    write_listing(lengths)
    assert _graph(own, kind=None, role="coordinator", harness=harness).preview.warnings == []
    lengths[0] = 1537
    write_listing(lengths)
    assert [w.code for w in _graph(own, kind=None, role="coordinator", harness=harness).preview.warnings] == ["skill_entry_budget"]


def test_33_skills_page_from_the_same_bundle(resolver, own):
    names = [f"lib-{i}" for i in range(32)]
    write(own.root / "coordinator", text=skill_md(name="coordinator", claims="coordinator", metadata={
        "cowork.requires": ", ".join(names),
    }))
    for name in names:
        _write_helper(own.root, name)
    graph = _graph(own, kind=None, role="coordinator")
    assert graph.preview.warnings == [] and graph.preview.refusal is None
    resolver.resolve("large", None, factory_graph=graph)
    bundle = resolver.factory_bundle("large")
    snapshot = resolver.snapshots / "large"
    assert [item.name for item in bundle_plugin_skills(snapshot=snapshot, bundle=bundle, limit=32)] == ["coordinator", *names[:-1]]
    _write_helper(own.root, names[-1], requires="after-launch")
    (snapshot / names[0] / "SKILL.md").unlink()  # Page 2 must not read a skill from page 1.
    for _ in range(2):
        [last] = bundle_plugin_skills(snapshot=snapshot, bundle=bundle, offset=32, limit=32)
        assert last.name == names[-1] and "after-launch" not in last.markdown


@pytest.mark.parametrize("own_declaration", [None, "", "checks: Checks (stop)"])
def test_thin_role_uses_its_nearest_steps_and_pins_the_resolved_role(resolver, own, team_cache, own_declaration):
    from cowork.factory.stage_steps import default_steps

    write(team_cache / NAME, text=skill_md(name=NAME, metadata={"cowork.steps": "team_check: Team check"}))
    metadata = dict(THIN_OF_TEAM)
    if own_declaration is not None:
        metadata["cowork.steps"] = own_declaration
    write(own.root / NAME, text=skill_md(name=NAME, metadata=metadata))
    graph = _graph(own, role="review", team=(team_of(team_cache, f"{NAME}/SKILL.md"),))
    steps = graph.stage_steps or default_steps("review", "feature")
    custom = [(step.id, step.kind) for step in steps if step.label is not None]
    expected = {"": [], None: [("team_check", "work")], "checks: Checks (stop)": [("checks", "stop")]}
    assert custom == expected[own_declaration]
    resolver.resolve("review-stage", None, factory_graph=graph)
    assert resolver.factory_bundle("review-stage").stage_steps == graph.stage_steps


def test_kind_and_helper_steps_never_become_the_role_steps(own):
    write(own.root / "feature", text=skill_md(name="feature", claims="feature", metadata={
        "cowork.agents": "build: build-lite", "cowork.requires": "findings-format", "cowork.steps": "kind_only: Kind",
    }))
    for name, value in [("build-lite", "design: Design (stop), sign_off: Work"), ("findings-format", "wrong: Wrong")]:
        write(own.root / name, text=skill_md(name=name, claims=name, metadata={"cowork.steps": value}))
    graph = _graph(own)
    assert [step.id for step in graph.stage_steps] == ["plan", "code", "design", "sign_off"]
    assert [(w.code, w.name, w.parent) for w in graph.preview.warnings] == [
        ("skill_step_reserved", "build-lite", "sign_off"), ("skill_steps_unused", "feature", None),
    ]
    # Neither drops a stop from the stage, so the start doesn't wait for a confirmation.
    assert graph.preview.warning_revision is None


def _role_steps(own: SkillService, declaration: str) -> skill_runtime.FactorySkillGraph:
    """The Build graph whose role skill holds ``declaration``, on a work item with no kind of work."""
    write(own.root / "kickoff-ticket", text=skill_md(
        name="kickoff-ticket", claims="kickoff-ticket", metadata={"cowork.steps": declaration},
    ))
    return _graph(own, kind=None)


def test_a_declaration_that_cant_be_read_holds_the_start_and_says_why(own):
    revisions = set()
    for declaration, reason in [
        ("design: Design (stop), Risks: Risks", "id"), ("design: Design (stop).", "marker"),
        ("design: Design (stop), code, lint: Lint, code", "repeated"),
    ]:
        graph = _role_steps(own, declaration)
        assert graph.stage_steps is None
        assert [w.model_dump() for w in graph.preview.warnings] == [
            {"code": "skill_step_invalid", "name": "kickoff-ticket", "parent": None, "reason": reason},
        ]
        revisions.add(graph.preview.warning_revision)
    # A confirmation covers the reason the person read, so another one asks again.
    assert None not in revisions and len(revisions) == 3


def test_a_stop_written_on_a_factory_id_holds_the_start_and_keeps_the_other_steps(own):
    graph = _role_steps(own, "verify: Check it with me (stop), code, design: Design (stop)")
    assert [step.id for step in graph.stage_steps] == ["plan", "code", "design", "sign_off"]
    assert [(w.code, w.name, w.parent) for w in graph.preview.warnings] == [
        ("skill_stop_reserved", "kickoff-ticket", "verify"),
    ]
    assert graph.preview.warning_revision is not None


@pytest.mark.parametrize("declaration", ["", "None", "plan, code, sign_off", "plan, code, design: Design (stop), sign_off"])
def test_an_empty_declaration_or_one_that_lists_factory_steps_alone_gives_no_warning(own, declaration):
    graph = _role_steps(own, declaration)
    assert (graph.preview.warnings, graph.preview.warning_revision) == ([], None)


def test_a_yaml_key_with_no_value_reads_as_an_empty_declaration(own, team_cache):
    write(team_cache / NAME, text=skill_md(name=NAME, metadata={"cowork.steps": "team_check: Team check (stop)"}))
    text = skill_md(name=NAME, metadata={"cowork.steps": ""})
    write(own.root / NAME, text=text.replace('cowork.steps: ""', "cowork.steps:"))
    graph = _graph(own, role="review", team=(team_of(team_cache, f"{NAME}/SKILL.md"),))
    assert (graph.stage_steps, graph.preview.warnings) == (None, [])


@pytest.mark.parametrize(("kind", "role", "skill"), [
    ("debug", "debug", "find-and-fix"), ("general", "answer", "answer-question"), ("pr_review", "pr_review", "pr-review"),
])
def test_steps_on_a_role_that_takes_no_declaration_are_named_as_unused(own, kind, role, skill):
    for declaration, expected in [("design: Design (stop)", ["skill_steps_unused"]), ("BROKEN", ["skill_steps_unused"]), ("", [])]:
        write(own.root / skill, text=skill_md(name=skill, claims=skill, metadata={"cowork.steps": declaration}))
        graph = _graph(own, kind=kind, role=role)
        assert graph.stage_steps is None and graph.preview.warning_revision is None
        assert [(w.code, w.name) for w in graph.preview.warnings] == [(code, skill) for code in expected]


def test_a_version_that_changes_only_keys_runs_the_text_of_the_layer_below(resolver, own, managed, team_cache):
    """A person's version of a kind holds the one key they changed, so the team's text and files still reach the
    agent, and a later change to that text does too."""
    folder = team_cache / "skills" / NAME
    write(folder, text=skill_md(name=NAME, body="The team's way."))
    (folder / "notes.md").write_text("Team notes.\n", encoding="utf-8", newline="\n")
    write(own.root / NAME, text=skill_md(
        name=NAME, body=THIN_HEADER, metadata={**THIN_OF_BUILT_IN, "cowork.steps.review": "checks: Checks (stop)"}))
    layers = layers_of(managed=managed, own=own, team=team_of(team_cache, TEAM_PATH))

    _, bundle, snapshot = resolve(resolver, layers=layers)
    text = (snapshot / NAME / "SKILL.md").read_text(encoding="utf-8")
    assert "The team's way." in text and THIN_HEADER not in text and "cowork.steps.review" in text
    assert (snapshot / NAME / "notes.md").read_text(encoding="utf-8") == "Team notes.\n"
    assert (bundle.skills[0].layer, bundle.skills[0].replaced) == ("yours", ["team", "built_in"])
    # One line of its own makes it an ordinary thin version, whose text the agent reads.
    write(own.root / NAME, text=skill_md(name=NAME, body=f"{THIN_HEADER}\n- Read the logs.", metadata=THIN_OF_BUILT_IN))
    _, _, mine = resolve(resolver, layers=layers, session_id="second")
    assert "- Read the logs." in (mine / NAME / "SKILL.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("body", [
    "Always reproduce the bug first.", f"{THIN_HEADER} Always reproduce the bug first.",
    "Follow `replaced/built-in.md`, with these changes.",
])
def test_a_thin_version_of_one_line_keeps_that_line(resolver, own, managed, body):
    """Only the first line Cowork writes says nothing. Any other single line is the person's."""
    write(own.root / NAME, text=skill_md(name=NAME, body=body, metadata=THIN_OF_BUILT_IN))
    _, _, snapshot = resolve(resolver, layers=layers_of(managed=managed, own=own))
    assert body in (snapshot / NAME / "SKILL.md").read_text(encoding="utf-8")


def test_a_kind_that_names_one_role_keeps_the_roles_the_layer_below_names(own, team_cache):
    """Naming Build's skill never drops the review skill a team's kind names, whose steps can hold a stop."""
    write(team_cache / "feature", text=skill_md(name="feature", claims="feature", metadata={
        "cowork.agents": "build: team-build, review: team-review"}))
    write(own.root / "team-review", text=skill_md(name="team-review", claims=None, metadata={
        "cowork.steps": "legal: Legal (stop)"}))
    write(own.root / "my-build", text=skill_md(name="my-build", claims=None))
    write(own.root / "feature", text=skill_md(name="feature", claims="feature", metadata={
        "cowork.agents": "build: my-build"}))
    team = (team_of(team_cache, "feature/SKILL.md"),)
    assert _graph(own, team=team).agent_skill == "my-build"
    review = _graph(own, role="review", team=team)
    assert review.agent_skill == "team-review"
    assert "legal" in [step.id for step in review.stage_steps]
