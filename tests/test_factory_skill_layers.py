"""A Factory agent's skills resolve through the managed, yours, team and built-in layers into the session's bundle."""

import json
import os
import shutil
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
    SkillBundle,
    SkillFrontmatterError,
    SkillLayers,
    SkillUnavailable,
    TeamLayerSource,
    adapt_skill_markdown,
    bundle_plugin_skills,
    inherited_metadata,
    read_bundle,
    select_plugin_files,
    shipped_candidate,
)
from cowork.coding import skill_runtime
from cowork.coding.skill_models import SkillResolution
from cowork.coding.skill_runtime import SkillRuntimeResolver, SnapshotTooLarge
from cowork.common.settings import get_app_settings
from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory.contract import PLUGIN_SKILL_FILES_MAX, PluginSkill
from cowork.factory.starter_skills import FACTORY_BUILTIN_ORIGIN, starter_skill_names
from cowork.factory.work_item_contracts import FlowAgent, WorkKind
from cowork.managed import ManagedFolder
from cowork.services.skills import BUILTIN_RUNTIME_SIDECAR, BUILTIN_SKILLS_DIR, CodeSkillService, SkillService

NAME = "review-own-pr"
SHIPPED = (BUILTIN_SKILLS_DIR / NAME / "SKILL.md").read_bytes()
#: The built-in's own cascaded key, which a winner above it without one takes.
SHIPPED_REQUIRES = "cowork-review, findings-format"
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
    return ManagedFolder.at(tmp_path / "managed")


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


def write(folder: Path, text: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "SKILL.md"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def team_cache(tmp_path) -> Path:
    return tmp_path / "team"


def team_of(cache: Path, *enabled_paths: str) -> TeamLayerSource:
    return TeamLayerSource(
        source_id="team-source", name="Team standards", applied_revision=REVISION, cache=cache,
        enabled_paths=frozenset(enabled_paths),
    )


def layers_of(
    *, managed: ManagedFolder, own: SkillService, project_name: str | None = "alpha",
    team: TeamLayerSource | None = None,
) -> SkillLayers:
    return SkillLayers(
        managed=managed.skill_dirs(), own=own, project_name=project_name, team=(team,) if team is not None else (),
    )


class Resolved(NamedTuple):
    resolution: SkillResolution
    bundle: SkillBundle
    snapshot: Path


def resolve(
    resolver: SkillRuntimeResolver, layers: SkillLayers = SkillLayers(), *, names: tuple[str, ...] = (NAME,),
    session_id: str = "session",
) -> Resolved:
    resolution = resolver.resolve(session_id, None, factory_skill_names=names, factory_layers=layers)
    return Resolved(resolution, resolver.factory_bundle(session_id), resolver.snapshots / session_id)


def files_of(folder: Path) -> dict[str, bytes]:
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in folder.rglob("*") if path.is_file()}


@pytest.mark.parametrize(("present", "winner", "replaced"), [
    (("managed", "yours"), "managed", ["yours", "built_in"]),
    (("managed",), "managed", ["built_in"]),
    (("yours",), "yours", ["built_in"]),
    ((), "built_in", []),
])
def test_the_highest_layer_that_holds_the_name_wins(resolver, own, managed, present, winner, replaced):
    folders = {"managed": managed.skills_dir / NAME, "yours": own.root / NAME}
    for layer in present:
        write(folders[layer], skill_md(name=NAME, metadata={"cowork.requires": ""}, body=f"The {layer} take."))
    resolution, bundle, snapshot = resolve(resolver, layers_of(managed=managed, own=own))

    [bundled] = bundle.skills
    assert (bundled.name, bundled.layer, bundled.replaced) == (NAME, winner, replaced)
    assert bundled.source_name == LAYER_SOURCE_NAMES[winner]
    assert bundled.version == ("6" if winner == "built_in" else bundled.content_hash)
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
    write(root / folder, skill_md(name=folder, claims=claims))
    _, bundle, snapshot = resolve(resolver, layers_of(managed=managed, own=own))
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
    write(own.root / NAME, skill_md(name=NAME, metadata={"projects": projects} if projects else None))
    _, bundle, _ = resolve(resolver, layers_of(managed=managed, own=own, project_name=project_name))
    assert bundle.skills[0].layer == ("yours" if joins else "built_in")


def test_your_turned_off_skill_leaves_the_built_in(resolver, own, managed):
    write(own.root / NAME, skill_md(name=NAME, metadata={"enabled": "false"}))
    _, bundle, _ = resolve(resolver, layers_of(managed=managed, own=own))
    assert bundle.skills[0].layer == "built_in"


def test_a_seeded_copy_of_the_built_in_is_the_built_in(resolver, own, managed):
    (own.root / NAME).mkdir(parents=True)
    (own.root / NAME / "SKILL.md").write_bytes(SHIPPED)
    (own.root / NAME / BUILTIN_RUNTIME_SIDECAR).write_text('{"uses": 3}', encoding="utf-8")
    _, bundle, snapshot = resolve(resolver, layers_of(managed=managed, own=own))
    assert (bundle.skills[0].layer, bundle.skills[0].replaced) == ("built_in", [])
    assert files_of(snapshot / NAME) == {"SKILL.md": SHIPPED}


def test_no_users_store_and_no_managed_folder_read_the_built_in_alone(resolver, own, managed):
    write(own.root / NAME, skill_md(name=NAME))
    write(managed.skills_dir / NAME, skill_md(name=NAME))
    _, bundle, _ = resolve(resolver, SkillLayers(project_name="alpha"))
    assert bundle.skills[0].layer == "built_in"


def test_your_skill_is_bundled_adapted_and_your_folder_keeps_its_bytes(resolver, own, managed):
    """The bundle's copy drops Claude Code's model-invocation switch, takes the built-in's requirements it leaves
    out, and keeps Claude Code's own top-level keys and the body. Anton's usage counters stay with the store."""
    folder = own.root / NAME
    text = skill_md(name=NAME, top="disable-model-invocation: true\nallowed-tools: Read, Grep\n", metadata={"version": "9"})
    write(folder, text)
    (folder / "references").mkdir()
    (folder / "references" / "lint.md").write_text("Lint first.\n", encoding="utf-8")
    (folder / BUILTIN_RUNTIME_SIDECAR).write_text('{"uses": 3}', encoding="utf-8")
    before = files_of(folder)

    _, bundle, snapshot = resolve(resolver, layers_of(managed=managed, own=own))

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
        ("references/lint.md", "Lint first.\n"), (REPLACED_BUILT_IN, SHIPPED.decode("utf-8")),
    ]


def test_each_cascaded_key_comes_from_the_next_layer_that_has_it_and_an_empty_value_clears_it(resolver, own, managed):
    write(managed.skills_dir / NAME, skill_md(name=NAME))
    write(own.root / NAME, skill_md(name=NAME, metadata={"cowork.agents": "build: kickoff-ticket", "cowork.requires": ""}))
    _, _, snapshot = resolve(resolver, layers_of(managed=managed, own=own))
    copied = parse_skill_dir(snapshot / NAME)
    assert {key: copied.metadata[key] for key in ("cowork.agents", "cowork.requires")} == {
        "cowork.agents": "build: kickoff-ticket", "cowork.requires": "",
    }


@pytest.mark.parametrize(("winner", "below", "inherited"), [
    ({}, [{"cowork.requires": "a"}, {"cowork.requires": "b"}], {"cowork.requires": "a"}),
    ({}, [{}, {"cowork.requires": "b", "cowork.agents": "c"}], {"cowork.requires": "b", "cowork.agents": "c"}),
    ({"cowork.requires": ""}, [{"cowork.requires": "b"}], {}),
    ({}, [{"cowork.requires": ""}, {"cowork.requires": "b"}], {"cowork.requires": ""}),
    ({"version": "2"}, [{"version": "6", "cowork.builtin": NAME}], {}),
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
    assert adapt_skill_markdown(text, inherit=inherit) == adapted


@pytest.mark.parametrize("value", ['build: "x" # y\\z', "true", "line\nbreak", "é " * 60])
def test_an_inherited_value_reads_back_as_its_text(value):
    adapted = adapt_skill_markdown("---\nname: a\n---\nBody\n", inherit={"cowork.agents": value})
    assert parse_skill_text(adapted, "a").metadata["cowork.agents"] == value


def test_adapt_leaves_a_skill_with_nothing_to_change_as_it_is():
    text = "---\r\nname: a # a comment\r\nmetadata: {cowork.builtin: 'a'}\r\n---\r\nBody\n"
    assert adapt_skill_markdown(text, inherit={}) is text


@pytest.mark.parametrize("text", ["", "Body\n---\nname: a\n---\n", "---\nname: a\nBody without a closing line\n"])
def test_adapt_refuses_a_skill_md_without_frontmatter(text):
    with pytest.raises(SkillFrontmatterError, match="no frontmatter"):
        adapt_skill_markdown(text, inherit=REQUIRES)


@pytest.mark.parametrize(("text", "refusal"), [
    ("---\njust text\n---\nBody\n", "frontmatter is no mapping"),
    ("---\nname: [a\n---\nBody\n", "frontmatter is no YAML"),
    ("---\nname: a\nmetadata:\n  - cowork.builtin\n---\nBody\n", "metadata is no mapping"),
    # Past Anton's frontmatter limit, so the result doesn't read back.
    ("---\nname: a\ndescription: " + "x" * 70_000 + "\n---\nBody\n", "Could not adapt"),
])
def test_adapt_refuses_a_frontmatter_it_cannot_change(text, refusal):
    with pytest.raises(SkillFrontmatterError, match=refusal):
        adapt_skill_markdown(text, inherit=REQUIRES)


def test_a_flow_style_frontmatter_of_yours_is_bundled(resolver, own, managed):
    write(own.root / NAME, f"---\n{{name: {NAME}, description: d, metadata: {{cowork.builtin: {NAME}}}}}\n---\nBody\n")
    _, bundle, snapshot = resolve(resolver, layers_of(managed=managed, own=own))
    assert bundle.skills[0].layer == "yours"
    assert parse_skill_dir(snapshot / NAME).metadata["cowork.requires"] == SHIPPED_REQUIRES


def test_a_file_a_plugin_cant_carry_stays_in_the_snapshot_and_is_listed(resolver, own, managed):
    folder = own.root / NAME
    write(folder, skill_md(name=NAME))
    (folder / "assets").mkdir()
    (folder / "assets" / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\xff\xfe")
    (folder / "a\\b.md").write_text("A backslash in its name.\n", encoding="utf-8")
    (folder / "notes.md").write_text("Notes.\n", encoding="utf-8")

    _, bundle, snapshot = resolve(resolver, layers_of(managed=managed, own=own))

    assert bundle.skills[0].skipped_files == ["a\\b.md", "assets/logo.png"]
    assert (snapshot / NAME / "assets" / "logo.png").exists()
    [skill] = bundle_plugin_skills(snapshot=snapshot, bundle=bundle)
    assert [file.path for file in skill.files] == ["notes.md", REPLACED_BUILT_IN]


def test_the_bundles_built_in_wins_over_a_file_of_the_winners_at_its_path(resolver, own, managed):
    folder = own.root / NAME
    write(folder, skill_md(name=NAME))
    (folder / "replaced").write_text("A file where the bundle's folder goes.\n", encoding="utf-8")
    _, _, snapshot = resolve(resolver, layers_of(managed=managed, own=own))
    assert (snapshot / NAME / REPLACED_BUILT_IN).read_bytes() == SHIPPED
    assert (folder / "replaced").is_file()


def test_select_plugin_files_keeps_the_first_of_each_folded_path_up_to_the_limit():
    found = [("I.md", b""), ("i.md", b""), ("ı.md", b""), ("SKILL.md/x", b""), ("bad.md", b"\xff")]
    selected = select_plugin_files(found)
    assert ([file.path for file in selected.files], selected.skipped) == (
        ["I.md", "SKILL.md/x"], ["i.md", "ı.md", "bad.md"],
    )
    many = select_plugin_files((f"{index:03}.md", b"") for index in range(PLUGIN_SKILL_FILES_MAX + 1))
    assert (len(many.files), many.skipped) == (PLUGIN_SKILL_FILES_MAX, [f"{PLUGIN_SKILL_FILES_MAX:03}.md"])


def _past_the_snapshot_limit(folder: Path) -> None:
    with (folder / "data.bin").open("wb") as stream:
        stream.truncate(8 * 1024 * 1024 + 1)


def _unreadable(folder: Path) -> None:
    (folder / "notes.md").write_text("Notes.\n", encoding="utf-8")
    (folder / "notes.md").chmod(0)


@pytest.mark.parametrize("layer", ["managed", "yours"])
@pytest.mark.parametrize("breaks", [_past_the_snapshot_limit, _unreadable])
def test_a_skill_above_the_built_in_that_cant_go_in_is_unavailable_and_leaves_no_snapshot(
    resolver, own, managed, layer, breaks,
):
    folder = (managed.skills_dir if layer == "managed" else own.root) / NAME
    write(folder, skill_md(name=NAME))
    breaks(folder)
    try:
        with pytest.raises(SkillUnavailable) as raised:
            resolve(resolver, layers_of(managed=managed, own=own))
    finally:
        for path in folder.iterdir():
            path.chmod(0o600)
    assert (raised.value.name, raised.value.layer) == (NAME, layer)
    assert list(resolver.snapshots.iterdir()) == []


def test_a_built_in_past_the_snapshot_limit_stays_the_servers_error(resolver, tmp_path, monkeypatch):
    packaged = tmp_path / "packaged"
    shutil.copytree(BUILTIN_SKILLS_DIR / NAME, packaged / NAME)
    _past_the_snapshot_limit(packaged / NAME)
    monkeypatch.setattr(skill_runtime, "BUILTIN_SKILLS_DIR", packaged)
    with pytest.raises(SnapshotTooLarge):
        resolve(resolver)
    assert list(resolver.snapshots.iterdir()) == []


def test_your_skill_whose_metadata_cant_take_a_key_is_unavailable(resolver, own, managed):
    """Anton reads the top-level claim and passes over a metadata that is no mapping, so the skill wins and the
    built-in's requirement has nowhere to go."""
    write(own.root / NAME, f"---\nname: {NAME}\ndescription: d\ncowork.builtin: {NAME}\nmetadata: just text\n---\nBody\n")
    with pytest.raises(SkillUnavailable) as raised:
        resolve(resolver, layers_of(managed=managed, own=own))
    assert isinstance(raised.value.__cause__, SkillFrontmatterError)


def test_your_skill_md_that_changes_to_another_encoding_mid_resolve_is_unavailable(resolver, own, managed, monkeypatch):
    write(own.root / NAME, skill_md(name=NAME))
    found = skill_runtime.layer_candidates

    def then_rewritten(**kwargs):
        candidates = found(**kwargs)
        (own.root / NAME / "SKILL.md").write_bytes(b"---\nname: \xff\n---\n")
        return candidates

    monkeypatch.setattr(skill_runtime, "layer_candidates", then_rewritten)
    with pytest.raises(SkillUnavailable) as raised:
        resolve(resolver, layers_of(managed=managed, own=own))
    assert isinstance(raised.value.__cause__, UnicodeError)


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


@pytest.mark.parametrize("content", [
    None,
    b'---\nname: other\nmetadata:\n  version: "1"\n---\n',
    b"---\nname: review-own-pr\n---\n",
    b'---\nname: review-own-pr\nmetadata:\n  version: "1"\n---\n\xff',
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
    write(code.root / "notes", skill_md(name="notes", claims=None))
    resolution = resolver.resolve("code-task", None, code)
    assert "notes" in {item.name for item in resolution.items}
    assert not any(item.factory_snapshot for item in resolution.items)
    with pytest.raises(FileNotFoundError):
        read_bundle(resolver.snapshots / "code-task")


def test_a_bundle_file_of_another_shape_is_refused(resolver):
    resolve(resolver)
    path = resolver.snapshots / "session" / BUNDLE_FILE
    stored = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**stored, "schema_version": 2}), encoding="utf-8")
    with pytest.raises(ValueError):
        read_bundle(resolver.snapshots / "session")
    os.chmod(path, 0)
    try:
        with pytest.raises(PermissionError):
            read_bundle(resolver.snapshots / "session")
    finally:
        os.chmod(path, 0o600)


@pytest.mark.parametrize(("present", "winner", "replaced"), [
    (("managed", "yours", "team"), "managed", ["yours", "team", "built_in"]),
    (("managed", "team"), "managed", ["team", "built_in"]),
    (("yours", "team"), "yours", ["team", "built_in"]),
    (("team",), "team", ["built_in"]),
])
def test_the_team_layer_sits_between_yours_and_the_built_in(
    resolver, own, managed, team_cache, present, winner, replaced,
):
    folders = {"managed": managed.skills_dir / NAME, "yours": own.root / NAME, "team": team_cache / "skills" / NAME}
    for layer in present:
        write(folders[layer], skill_md(name=NAME, body=f"The {layer} take."))
    _, bundle, snapshot = resolve(resolver, layers_of(managed=managed, own=own, team=team_of(team_cache, TEAM_PATH)))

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
    write(folder, skill_md(name=NAME, metadata={"version": "9"}, body="The team's way."))
    (folder / "references").mkdir()
    (folder / "references" / "lint.md").write_text("Lint first.\n", encoding="utf-8")
    before = files_of(folder)

    resolution, bundle, snapshot = resolve(resolver, SkillLayers(team=(team_of(team_cache, TEAM_PATH),)))

    assert files_of(folder) == before
    [bundled] = bundle.skills
    assert (bundled.layer, bundled.source_name, bundled.version, bundled.replaced) == (
        "team", "Team standards", REVISION, ["built_in"],
    )
    assert read_bundle(snapshot) == bundle
    [item] = resolution.items
    assert (item.id, item.origin, item.source_id, item.source_name, item.source_path, item.version) == (
        f"factory:{NAME}", "team", "team-source", "Team standards", NAME, REVISION,
    )
    assert item.factory_snapshot
    copied = snapshot / NAME
    assert set(files_of(copied)) == {"SKILL.md", "references/lint.md", REPLACED_BUILT_IN}
    assert parse_skill_dir(copied).metadata["cowork.requires"] == SHIPPED_REQUIRES


def test_your_skill_above_the_team_takes_the_teams_cascaded_keys(resolver, own, managed, team_cache):
    write(team_cache / "skills" / NAME, skill_md(
        name=NAME, metadata={"cowork.agents": "build: kickoff-ticket", "cowork.requires": "cowork-review"},
    ))
    write(own.root / NAME, skill_md(name=NAME))
    _, bundle, snapshot = resolve(resolver, layers_of(managed=managed, own=own, team=team_of(team_cache, TEAM_PATH)))
    assert bundle.skills[0].layer == "yours"
    copied = parse_skill_dir(snapshot / NAME)
    assert {key: copied.metadata[key] for key in ("cowork.agents", "cowork.requires")} == {
        "cowork.agents": "build: kickoff-ticket", "cowork.requires": "cowork-review",
    }


def test_your_skill_for_another_project_falls_to_the_teams(resolver, own, managed, team_cache):
    write(team_cache / "skills" / NAME, skill_md(name=NAME, body="The team's way."))
    write(own.root / NAME, skill_md(name=NAME, metadata={"projects": "beta"}))
    _, bundle, _ = resolve(resolver, layers_of(managed=managed, own=own, team=team_of(team_cache, TEAM_PATH)))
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
    write(folder, skill_md(name=folder.name, claims=claims))
    team = team_of(team_cache, *([path] if enabled else ["skills/other/SKILL.md"]))
    _, bundle, snapshot = resolve(resolver, SkillLayers(team=(team,)))
    assert [skill.layer for skill in bundle.skills] == ["built_in"]
    assert files_of(snapshot / NAME) == {"SKILL.md": SHIPPED}


@pytest.mark.parametrize("work_kind", [None, *get_args(WorkKind)])
@pytest.mark.parametrize("flow_agent", get_args(FlowAgent))
def test_a_team_docs_skill_without_a_claim_stays_out_of_every_bundle(resolver, team_cache, work_kind, flow_agent):
    write(team_cache / "docs", skill_md(name="docs", claims=None, body="The team's docs."))
    names = starter_skill_names(work_kind, flow_agent)
    _, bundle, snapshot = resolve(resolver, SkillLayers(team=(team_of(team_cache, "docs/SKILL.md"),)), names=names)
    assert [(skill.name, skill.layer) for skill in bundle.skills] == [(name, "built_in") for name in names]
    if "docs" in names:
        assert files_of(snapshot / "docs") == {"SKILL.md": (BUILTIN_SKILLS_DIR / "docs" / "SKILL.md").read_bytes()}


@pytest.mark.parametrize("linked", ["folder", "file"])
def test_a_symlinked_team_skill_stays_out(resolver, team_cache, tmp_path, linked):
    elsewhere = tmp_path / "elsewhere" / NAME
    write(elsewhere, skill_md(name=NAME))
    folder = team_cache / "skills" / NAME
    if linked == "folder":
        folder.parent.mkdir(parents=True)
        folder.symlink_to(elsewhere, target_is_directory=True)
    else:
        folder.mkdir(parents=True)
        (folder / "SKILL.md").symlink_to(elsewhere / "SKILL.md")
    _, bundle, _ = resolve(resolver, SkillLayers(team=(team_of(team_cache, TEAM_PATH),)))
    assert bundle.skills[0].layer == "built_in"


def test_a_team_folder_that_resolves_outside_the_clone_stays_out(resolver, team_cache, tmp_path):
    outside = tmp_path / "outside"
    write(outside / NAME, skill_md(name=NAME))
    team_cache.mkdir()
    (team_cache / "skills").symlink_to(outside, target_is_directory=True)
    _, bundle, _ = resolve(resolver, SkillLayers(team=(team_of(team_cache, TEAM_PATH),)))
    assert bundle.skills[0].layer == "built_in"


def test_a_team_skill_that_cant_go_in_is_unavailable_and_leaves_no_snapshot(resolver, team_cache):
    folder = team_cache / "skills" / NAME
    write(folder, skill_md(name=NAME))
    _past_the_snapshot_limit(folder)
    with pytest.raises(SkillUnavailable) as raised:
        resolve(resolver, SkillLayers(team=(team_of(team_cache, TEAM_PATH),)))
    assert (raised.value.name, raised.value.layer) == (NAME, "team")
    assert list(resolver.snapshots.iterdir()) == []
