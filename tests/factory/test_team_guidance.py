"""The standards and instruction files a Project switches on in a team source: the reader, the text it becomes, and
what an agent on each harness gets when a file or its source is damaged, cleared, moved or updated. Every source is a
real repository cloned into the desktop's Code store. test_standards_both_ways.py compares each harness with a source
on, off and absent."""

import logging
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import NamedTuple, get_args

import pytest

from cowork.coding.contracts import CodingSession
from cowork.coding.skill_models import ProjectSkillSource
from cowork.coding.workspace import BLOB_BATCH, GitRunner, WorkspaceError
from cowork.factory import team_guidance
from cowork.factory.contract import STANDARD_MAX_BYTES
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.launch_memory import engine_memory_instructions
from cowork.factory.memory_versions import save_standard
from cowork.factory.standards import (
    STANDARD_AGENTS, STANDARDS_HEADING, STANDARDS_PRECEDENCE, TEAM_BEFORE_MEMORY_PRECEDENCE, TEAM_INSTRUCTIONS_HEADING,
    TEAM_PRECEDENCE, TEAM_STANDARDS_HEADING, with_standards,
)
from cowork.factory.team_guidance import (
    NO_TEAM_GUIDANCE, UNNAMED_SOURCE, MissingTeamFile, TeamFile, TeamGuidance, read_team_guidance, team_bindings,
)
from cowork.factory.work_item_contracts import FlowAgent
from cowork.factory.write_path import read_transaction
from cowork.harnesses.memory.registry import STANDARD_REGISTRY, StandardSlot
from tests.factory.both_ways_standards import (  # noqa: F401 - anton_store and starts are fixtures
    StandardsCase, TeamSource, add_team_source, anton_store, run_anton_case, run_standards_case, starts,
)
from tests.factory.test_hosted_tab_relaunch import exited, launched, relaunch
from tests.factory.test_launch_go import OWNER, _client, _session, store, store_go_directly  # noqa: F401 - a fixture
from tests.factory.test_standards import TEXTS, _fit_kind, _save_all
from tests.factory.test_standards_launch import ENGINE_PICK, _engine_go, team_reads
from tests.factory.test_start_box import api, body  # noqa: F401 - fixtures
from tests.factory.test_team_skill_layer import UNREADABLE_CATALOGS
from tests.factory.test_writer_relaunch import repository  # noqa: F401 - a fixture
from tests.test_coding_skill_library import git

CODING, WRITING, REVIEW = StandardSlot.CODING, StandardSlot.WRITING, StandardSlot.REVIEW
CODING_PATH = "standards/coding-standards.md"
WRITING_PATH = "standards/writing-register.md"
AGENTS_PATH = "AGENTS.md"
NOTES_PATH = "skills/notes/SKILL.md"
CODING_TEXT = "Team: keep each function short."
WRITING_TEXT = "Team: write in the present tense."
AGENTS_TEXT = "Team: ask before you add a dependency."
FILES = {
    CODING_PATH: CODING_TEXT.encode(), WRITING_PATH: WRITING_TEXT.encode(), AGENTS_PATH: AGENTS_TEXT.encode(),
    NOTES_PATH: b"---\nname: notes\ndescription: Notes.\n---\nTake notes.\n",
}
GUIDED = [CODING_PATH, WRITING_PATH, AGENTS_PATH]
FLOW_AGENTS: tuple[FlowAgent, ...] = get_args(FlowAgent)


@pytest.fixture(autouse=True)
def signed_in(monkeypatch):
    """The relaunch route and the engine's go act for the signed-in account."""
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)


@pytest.fixture
def add_source(store, tmp_path, monkeypatch) -> Callable[..., TeamSource]:  # noqa: F811
    """Add a source that holds ``FILES`` and ``files``, with nothing switched on."""

    def add(files: Mapping[str, bytes] = {}, *, name: str = "Team standards") -> TeamSource:
        return add_team_source(root=tmp_path, db_uri=store.db_uri, project_id=store.project_id,
                               files={**FILES, **files}, monkeypatch=monkeypatch, name=name)

    return add


def _read(source: TeamSource, *paths: str) -> TeamGuidance:
    return read_team_guidance(bindings=(ProjectSkillSource(source_id=source.source_id, enabled_paths=list(paths)),))


def _clone(source: TeamSource) -> Path:
    return Path(source.library.store.get(source.source_id).cache_path)


def _missing(path: str, reason: str, *, source_name: str = "Team standards") -> MissingTeamFile:
    kind = {CODING_PATH: CODING, WRITING_PATH: WRITING}.get(path)
    return MissingTeamFile(source_name=source_name, path=path, standard=kind, reason=reason)


def _events(caplog) -> list[str]:
    return [record.event for record in caplog.records if record.name == team_guidance.__name__]


def _git_cant_read_files(monkeypatch) -> None:
    """Fail the reader's own git as one that hangs does, and leave every other git as it is."""
    run = GitRunner.run

    def refusing(self, cwd, *args, **kwargs):
        if args[-2:] == BLOB_BATCH:
            raise WorkspaceError("Git could not run: timed out")
        return run(self, cwd, *args, **kwargs)

    monkeypatch.setattr(GitRunner, "run", refusing)


def _move_the_clone(source: TeamSource) -> None:
    """Leave the clone as an Apply that moved its working tree and never recorded the revision."""
    source.fetch({CODING_PATH: b"Unapplied standard.", AGENTS_PATH: b"Unapplied instructions."})
    git(_clone(source), "checkout", "--detach", source.library.store.get(source.source_id).available_revision)
    assert (_clone(source) / AGENTS_PATH).read_bytes() == b"Unapplied instructions."


# The reader.


def test_the_reader_answers_each_files_text_and_the_revision_it_read(add_source):
    source = add_source({"docs/agents.md": b"Docs."})
    guidance = _read(source, AGENTS_PATH, NOTES_PATH, CODING_PATH, "docs/agents.md")

    def file(path: str, text: str) -> TeamFile:
        return TeamFile(source_name="Team standards", path=path, revision=source.revision(), text=text)

    assert guidance == TeamGuidance(
        standards={CODING: file(CODING_PATH, CODING_TEXT)},
        instructions=(file(AGENTS_PATH, AGENTS_TEXT), file("docs/agents.md", "Docs.")), missing=(),
    )


@pytest.mark.parametrize("paths", [[], [NOTES_PATH], [NOTES_PATH, ".github/workflows/ci.yml", "standards/other.md"]])
def test_the_reader_opens_nothing_with_no_standard_or_instruction_file_on(monkeypatch, paths):
    monkeypatch.setattr(team_guidance, "desktop_skill_library", lambda: pytest.fail("The reader opened the catalog"))
    bindings = [ProjectSkillSource(source_id="source", enabled_paths=paths)] if paths else []
    assert read_team_guidance(bindings=bindings) is NO_TEAM_GUIDANCE


@pytest.mark.parametrize("content", [
    pytest.param(b"One.\r\nTwo.\r\n\r\n", id="crlf"),
    pytest.param("Señal: ø\u2028 \U0001f680".encode(), id="non-ascii"),
    pytest.param(b"x" * STANDARD_MAX_BYTES, id="at-the-limit"),
    pytest.param(b"deadbeef missing\n" * 3, id="reads-like-an-answer-of-git"),
])
def test_the_text_holds_the_files_exact_bytes(add_source, content):
    # A repository's own setting keeps git from changing the line ends as it adds the file.
    source = add_source({".gitattributes": b"* -text\n", AGENTS_PATH: content})
    guidance = _read(source, AGENTS_PATH, CODING_PATH)
    assert guidance.instructions[0].text.encode() == content
    assert guidance.standards[CODING].text == CODING_TEXT


def test_the_reader_starts_one_git_process_for_each_source(add_source, monkeypatch):
    sources = [add_source(name="Team standards"), add_source(name="Other team")]
    started: list[list[str]] = []
    run = subprocess.run

    def counted(argv, *args, **kwargs):
        started.append(argv)
        return run(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", counted)
    read_team_guidance(bindings=[
        ProjectSkillSource(source_id=source.source_id, enabled_paths=GUIDED) for source in sources
    ])
    assert [tuple(argv[-2:]) for argv in started] == [BLOB_BATCH, BLOB_BATCH]


def test_a_clone_that_moved_before_its_revision_was_recorded_still_gives_the_applied_text(add_source):
    source = add_source()
    _move_the_clone(source)
    guidance = _read(source, *GUIDED)
    assert guidance.standards[CODING].text == CODING_TEXT
    assert [file.text for file in guidance.instructions] == [AGENTS_TEXT]
    assert guidance.missing == ()


def test_an_inherited_git_dir_never_redirects_the_read(add_source, tmp_path, monkeypatch):
    source = add_source()
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "elsewhere"))
    assert _read(source, AGENTS_PATH).instructions[0].text == AGENTS_TEXT


@pytest.mark.parametrize(("content", "reason"), [
    (b"x" * (STANDARD_MAX_BYTES + 1), "too_large"), (b"caf\xe9", "not_utf8"),
])
@pytest.mark.parametrize("path", [AGENTS_PATH, CODING_PATH])
def test_a_file_agents_cant_load_is_missing_and_the_others_still_arrive(add_source, caplog, path, content, reason):
    source = add_source({path: content})
    with caplog.at_level(logging.WARNING, logger=team_guidance.__name__):
        guidance = _read(source, *GUIDED)
    assert guidance.missing == (_missing(path, reason),)
    assert guidance.standards[WRITING].text == WRITING_TEXT
    assert len(guidance.standards) + len(guidance.instructions) == 2
    assert _events(caplog) == ["factory_team_file_missing"]
    assert caplog.records[-1].reason == reason


@pytest.mark.skipif(sys.platform == "win32", reason="git on Windows checks a link out as a file")
def test_a_link_in_a_files_place_is_missing_as_a_link(add_source):
    source = add_source()
    (source.repo / AGENTS_PATH).unlink()
    (source.repo / AGENTS_PATH).symlink_to(CODING_PATH)
    source.apply({"README.md": b"A link.\n"})
    assert _read(source, AGENTS_PATH) == TeamGuidance(missing=(_missing(AGENTS_PATH, "link"),))


def test_instruction_files_past_their_limit_together_are_missing_and_a_smaller_one_still_arrives(add_source, caplog):
    first, second = add_source({AGENTS_PATH: b"x" * 70_000}), add_source({
        AGENTS_PATH: b"y" * 50_001, "docs/AGENTS.md": b"z" * 50_000}, name="Other team")
    with caplog.at_level(logging.WARNING, logger=team_guidance.__name__):
        guidance = read_team_guidance(bindings=(
            ProjectSkillSource(source_id=first.source_id, enabled_paths=[AGENTS_PATH]),
            ProjectSkillSource(source_id=second.source_id, enabled_paths=[AGENTS_PATH, "docs/AGENTS.md"]),
        ))
    assert [(file.source_name, file.path) for file in guidance.instructions] == [
        ("Team standards", AGENTS_PATH), ("Other team", "docs/AGENTS.md"),
    ]
    assert guidance.missing == (_missing(AGENTS_PATH, "over_total", source_name="Other team"),)
    assert _events(caplog) == ["factory_team_file_missing"]


def test_a_folder_the_clone_lost_makes_its_file_unreadable(add_source):
    source = add_source({"docs/team/AGENTS.md": b"Docs."})
    clone = _clone(source)
    lost = git(clone, "rev-parse", "HEAD:docs/team")
    git(clone, "repack", "-adf")
    for pack in (clone / ".git/objects/pack").glob("*.pack"):
        pack.rename(clone / pack.name)
        with (clone / pack.name).open("rb") as packed:
            subprocess.run(["git", "unpack-objects", "-q"], cwd=clone, stdin=packed, check=True)
    lost_file = clone / ".git/objects" / lost[:2] / lost[2:]
    lost_file.unlink()
    assert _read(source, "docs/team/AGENTS.md", "docs/other/AGENTS.md", AGENTS_PATH) == TeamGuidance(
        instructions=_read(source, AGENTS_PATH).instructions,
        missing=(_missing("docs/team/AGENTS.md", "unreadable"), _missing("docs/other/AGENTS.md", "not_applied")),
    )


def test_a_source_read_after_the_time_ran_out_starts_no_git(add_source, monkeypatch):
    source = add_source()
    monkeypatch.setattr(team_guidance, "TEAM_READ_SECONDS", 0)
    monkeypatch.setattr(GitRunner, "run", lambda *args, **kwargs: pytest.fail("The reader started git"))
    assert _read(source, AGENTS_PATH) == TeamGuidance(missing=(_missing(AGENTS_PATH, "unreadable"),))


@pytest.mark.parametrize("path", [
    "docs/AGENTS.md", "docs/team/AGENTS.md", "standards/AGENTS.md", "standards/team/AGENTS.md", "README.md/AGENTS.md",
])
def test_a_path_the_revision_lacks_is_missing_and_an_empty_file_is_left_out(add_source, path):
    source = add_source({CODING_PATH: b" \n"})
    assert _read(source, path, CODING_PATH) == TeamGuidance(missing=(_missing(path, "not_applied"),))


def test_a_file_a_save_took_while_apply_moved_the_clone_is_missing_until_the_update_is_recorded(add_source):
    source = add_source()
    source.fetch({"docs/AGENTS.md": b"Docs."})
    git(_clone(source), "checkout", "--detach", source.library.store.get(source.source_id).available_revision)
    source.switch_on([AGENTS_PATH, "docs/AGENTS.md"])
    guidance = _read(source, AGENTS_PATH, "docs/AGENTS.md")
    assert [file.path for file in guidance.instructions] == [AGENTS_PATH]
    assert guidance.missing == (_missing("docs/AGENTS.md", "not_applied"),)


@pytest.mark.parametrize("submodule", ["vendor", "vendor/AGENTS.md"])
def test_a_submodule_in_a_files_way_leaves_the_sources_other_files_readable(add_source, submodule):
    source = add_source()
    clone = _clone(source)
    git(clone, "update-index", "--add", "--cacheinfo", f"160000,{'1' * 40},{submodule}")
    git(clone, "config", "user.email", "cowork@example.invalid")
    git(clone, "config", "user.name", "Cowork Test")
    git(clone, "commit", "-m", "Add a submodule")
    source.library.store.update(source.source_id, lambda saved: setattr(
        saved, "applied_revision", git(clone, "rev-parse", "HEAD")))
    guidance = _read(source, "vendor/AGENTS.md", AGENTS_PATH)
    assert [file.text for file in guidance.instructions] == [AGENTS_TEXT]
    assert guidance.missing == (_missing("vendor/AGENTS.md", "unreadable"),)


@pytest.mark.parametrize("damage", ["git", "revision"])
def test_a_source_git_cant_read_names_each_of_its_files(add_source, monkeypatch, caplog, damage):
    source = add_source()
    if damage == "git":
        _git_cant_read_files(monkeypatch)
    else:
        source.library.store.update(
            source.source_id, lambda record: setattr(record, "applied_revision", "0" * 40),
        )
    with caplog.at_level(logging.WARNING, logger=team_guidance.__name__):
        guidance = _read(source, *GUIDED)
    assert guidance == TeamGuidance(missing=tuple(_missing(path, "unreadable") for path in GUIDED))
    assert _events(caplog) == ["factory_team_source_unreadable", *["factory_team_file_missing"] * 3]


@pytest.mark.parametrize("catalog", UNREADABLE_CATALOGS)
def test_a_catalog_that_cant_be_read_names_each_file_without_its_source(add_source, caplog, catalog):
    source = add_source()
    source.library.store.path.write_text(catalog, encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger=team_guidance.__name__):
        guidance = _read(source, NOTES_PATH, AGENTS_PATH)
    assert guidance == TeamGuidance(missing=(_missing(AGENTS_PATH, "unreadable", source_name=UNNAMED_SOURCE),))
    assert _events(caplog) == ["factory_team_sources_unreadable", "factory_team_file_missing"]


@pytest.mark.parametrize("gone", ["record", "clone"])
def test_a_source_whose_record_or_clone_is_gone_is_left_out_with_a_warning(add_source, caplog, gone):
    source, other = add_source(), add_source(name="Other team")
    if gone == "record":
        source.library.store.delete(source.source_id)
    else:
        shutil.rmtree(_clone(source))
    with caplog.at_level(logging.WARNING, logger=team_guidance.__name__):
        guidance = read_team_guidance(bindings=[
            ProjectSkillSource(source_id=one.source_id, enabled_paths=[AGENTS_PATH]) for one in (source, other)
        ])
    assert [file.source_name for file in guidance.instructions] == ["Other team"]
    assert guidance.missing == ()
    assert _events(caplog) == ["factory_team_source_unavailable"]


def test_the_first_source_keeps_a_standard_and_every_source_gives_its_instructions(add_source):
    first = add_source()
    second = add_source({CODING_PATH: b"Other: name each test."}, name="Other team")
    guidance = read_team_guidance(bindings=[
        ProjectSkillSource(source_id=source.source_id, enabled_paths=GUIDED) for source in (first, second)
    ])
    assert guidance.standards[CODING].text == CODING_TEXT
    assert [file.source_name for file in guidance.instructions] == ["Team standards", "Other team"]


def test_the_bindings_are_the_projects_own_and_none_without_a_project_or_a_single_user(store, add_source, monkeypatch):  # noqa: F811
    source = add_source()
    source.switch_on(GUIDED)
    with read_transaction(db_uri=store.db_uri) as db:
        [binding] = team_bindings(session=db, project_id=store.project_id)
        assert (binding.source_id, sorted(binding.enabled_paths)) == (source.source_id, sorted(GUIDED))
        for project_id in (None, "not-a-project", _session()):
            assert team_bindings(session=db, project_id=project_id) == ()
        monkeypatch.setattr(team_guidance, "tenant_scope_required", lambda: True)
        assert team_bindings(session=db, project_id=store.project_id) == ()


# The text.


def _file(path: str, text: str, *, source_name: str = "Team standards") -> TeamFile:
    return TeamFile(source_name=source_name, path=path, revision="0123456789abcdef" * 2 + "01234567", text=text)


TEAM = TeamGuidance(
    standards={CODING: _file(CODING_PATH, CODING_TEXT), WRITING: _file(WRITING_PATH, WRITING_TEXT),
               REVIEW: _file("standards/review-rules.md", "Team: run the change.")},
    instructions=(_file(AGENTS_PATH, AGENTS_TEXT),),
)


@pytest.mark.parametrize("held", [(), (CODING,), (WRITING,), (CODING, WRITING, REVIEW)], ids=lambda held: "+".join(held) or "none")
@pytest.mark.parametrize("flow_agent", FLOW_AGENTS)
def test_each_agent_gets_the_team_standards_it_takes_and_the_user_lacks_then_the_instructions(flow_agent, held):
    own = {kind: TEXTS[kind] for kind in held}
    text = with_standards(memory_md="Memory.", standards=own, flow_agent=flow_agent, team=TEAM)
    before = with_standards(memory_md="Memory.", standards=own, flow_agent=flow_agent)
    assert text.startswith(before + "\n\n")
    sections = [f'## {STANDARD_REGISTRY[kind].description} from Team standards at 0123456789ab: "{file.path}"\n{file.text}'
                for kind, file in TEAM.standards.items() if flow_agent in STANDARD_AGENTS[kind] and kind not in held]
    instructions = f'## AGENTS.md from Team standards at 0123456789ab: "AGENTS.md"\n{AGENTS_TEXT}'
    expected = (
        [TEAM_STANDARDS_HEADING, TEAM_PRECEDENCE, *sections, TEAM_INSTRUCTIONS_HEADING, instructions] if sections
        else [TEAM_INSTRUCTIONS_HEADING, TEAM_PRECEDENCE, instructions]
    )
    assert text.removeprefix(before + "\n\n") == "\n\n".join(expected)


@pytest.mark.parametrize("memory_md", ["", "Memory."])
def test_no_team_file_leaves_the_text_as_it_was(memory_md):
    assert with_standards(memory_md=memory_md, standards={}, flow_agent="build", team=NO_TEAM_GUIDANCE) == memory_md
    own = with_standards(memory_md=memory_md, standards={CODING: "Own."}, flow_agent="build", team=NO_TEAM_GUIDANCE)
    block = f"{STANDARDS_HEADING}\n\n{STANDARDS_PRECEDENCE}\n\n## Coding standards\nOwn."
    assert own == (f"{memory_md}\n\n{block}" if memory_md else block)


def test_each_missing_file_the_agent_would_have_got_has_a_line():
    team = TeamGuidance(missing=(
        _missing(CODING_PATH, "too_large"), _missing(WRITING_PATH, "not_utf8"), _missing(AGENTS_PATH, "unreadable"),
    ))
    tell = "Tell the user before you change anything."
    coding = f'Missing: "{CODING_PATH}" from Team standards is over 96,000 bytes. {tell}'
    writing = f'Missing: "{WRITING_PATH}" from Team standards isn\'t UTF-8 text. {tell}'
    instructions = f'{TEAM_INSTRUCTIONS_HEADING}\n\nMissing: "AGENTS.md" from Team standards couldn\'t be read. {tell}'

    def text(flow_agent: FlowAgent, standards: Mapping[StandardSlot, str] = {}) -> str:
        return with_standards(memory_md="", standards=standards, flow_agent=flow_agent, team=team)

    head = f"{TEAM_STANDARDS_HEADING}\n\n{TEAM_PRECEDENCE}\n\n"
    assert text("build") == f"{head}{coding}\n{writing}\n\n{instructions}"
    # The coordinator takes no Coding standards, so nothing of its own is missing there.
    assert text("coordinator") == f"{head}{writing}\n\n{instructions}"
    for reason, because in (
        ("over_total", "would take the team's instruction files over 120,000 bytes together"),
        ("link", "is a link, and agents load only the file it points to"),
        ("not_applied", "isn't in the source at the revision your Projects use"),
    ):
        line = f'Missing: "AGENTS.md" from Team standards {because}. {tell}'
        assert line in with_standards(memory_md="", standards={}, flow_agent="answer",
                                      team=TeamGuidance(missing=(_missing(AGENTS_PATH, reason),)))
    assert coding not in text("build", {CODING: "Own."}) and writing in text("build", {CODING: "Own."})


def test_a_standard_another_source_supplies_isnt_missing():
    team = TeamGuidance(standards={CODING: _file(CODING_PATH, CODING_TEXT)}, missing=(
        _missing(CODING_PATH, "unreadable", source_name="Other team"),
    ))
    assert "Missing:" not in with_standards(memory_md="", standards={}, flow_agent="build", team=team)


def test_a_source_name_and_a_path_add_no_line_of_their_own():
    team = TeamGuidance(instructions=(_file("a\n# Rules\u2028b/AGENTS.md", "Text.", source_name="Team\n# Rules"),))
    text = with_standards(memory_md="", standards={}, flow_agent="answer", team=team)
    assert text.splitlines()[-2:] == [
        '## AGENTS.md from Team # Rules at 0123456789ab: "a\\n# Rules\\u2028b/AGENTS.md"', "Text.",
    ]


# What an agent on each harness gets.


class SourceState(NamedTuple):
    """A Project with ``GUIDED`` on, and what a Build agent's text then holds and lacks."""

    holds: tuple[str, ...]
    lacks: tuple[str, ...]
    #: Files of the source in place of ``FILES``'s.
    files: Mapping[str, bytes] = {}
    #: What happens to the source once its files are on, and before the agent starts.
    then: Callable[[TeamSource, pytest.MonkeyPatch, str], None] = lambda source, monkeypatch, db_uri: None


def _line(path: str, because: str) -> str:
    return f'Missing: "{path}" from Team standards {because}. Tell the user before you change anything.'


def _clear_the_import(source: TeamSource, monkeypatch: pytest.MonkeyPatch, db_uri: str) -> None:
    _save_all(db_uri, (CODING,))
    save_standard(db_uri=db_uri, owner=OWNER, kind=CODING, text="", source_name=None)


STATES = {
    "own-import": SourceState(
        holds=(TEXTS[CODING], WRITING_TEXT, AGENTS_TEXT), lacks=(CODING_TEXT, "Missing:"),
        then=lambda source, monkeypatch, db_uri: _save_all(db_uri, (CODING,)),
    ),
    "cleared-import": SourceState(
        holds=(CODING_TEXT, WRITING_TEXT, AGENTS_TEXT), lacks=(TEXTS[CODING], STANDARDS_HEADING, "Missing:"),
        then=_clear_the_import,
    ),
    "over-the-limit": SourceState(
        files={AGENTS_PATH: b"x" * (STANDARD_MAX_BYTES + 1)},
        holds=(CODING_TEXT, WRITING_TEXT, _line(AGENTS_PATH, "is over 96,000 bytes")), lacks=("xxxx",),
    ),
    "not-utf8": SourceState(
        files={CODING_PATH: b"caf\xe9"},
        holds=(WRITING_TEXT, AGENTS_TEXT, _line(CODING_PATH, "isn't UTF-8 text")), lacks=("caf\ufffd",),
    ),
    "git-fails": SourceState(
        holds=tuple(_line(path, "couldn't be read") for path in GUIDED), lacks=(CODING_TEXT, WRITING_TEXT, AGENTS_TEXT),
        then=lambda source, monkeypatch, db_uri: _git_cant_read_files(monkeypatch),
    ),
    "clone-moved": SourceState(
        holds=(CODING_TEXT, WRITING_TEXT, AGENTS_TEXT), lacks=("Unapplied", "Missing:"),
        then=lambda source, monkeypatch, db_uri: _move_the_clone(source),
    ),
    "record-gone": SourceState(
        holds=(), lacks=(TEAM_STANDARDS_HEADING, TEAM_INSTRUCTIONS_HEADING, "Missing:"),
        then=lambda source, monkeypatch, db_uri: source.library.store.delete(source.source_id),
    ),
}
EVERY_STATE = pytest.mark.parametrize("state", [pytest.param(state, id=name) for name, state in STATES.items()])


@EVERY_STATE
@pytest.mark.parametrize("harness", ["claude_code", "codex_tab", "codex_engine"])
async def test_a_build_starts_and_comes_back_with_what_its_source_can_give(
    store, add_source, stored_memory_enabled, monkeypatch, harness, state,  # noqa: F811
):
    source = add_source(state.files)
    source.leave_on(GUIDED)
    state.then(source, monkeypatch, store.db_uri)
    async with _client() as client:
        launches = await run_standards_case(
            client=client, store=store, stored_memory_enabled=stored_memory_enabled,
            case=StandardsCase(harness=harness, flow_agent="build", memory_enabled=False),
        )
    assert [launch.step for launch in launches] == ["go", "relaunch"]
    for launch in launches:
        text = launch.memory_md if harness != "codex_engine" else launch.engine_instructions
        assert [held for held in state.holds if held not in text] == [], launch.step
        assert [held for held in state.lacks if held in text] == [], launch.step


@EVERY_STATE
async def test_an_anton_turn_carries_what_its_source_can_give(
    anton_store, api, body, starts, repository, factory_home, tmp_path, monkeypatch, state,  # noqa: F811
):
    source = add_team_source(root=tmp_path, db_uri=anton_store, project_id=body["project_id"],
                             files={**FILES, **state.files}, monkeypatch=monkeypatch)
    source.leave_on(GUIDED)
    state.then(source, monkeypatch, anton_store)
    reads = team_reads(anton_store, monkeypatch)
    async with api as client:
        turns = await run_anton_case(client=client, factory_home=factory_home, body=body, pick=starts,
                                     monkeypatch=monkeypatch, standards_saved=False)
    builds = [turn.standards for turn in turns if turn.flow_agent == "build"]
    assert len(builds) == 2
    for text in builds:
        assert [held for held in state.holds if held not in text] == []
        assert [held for held in state.lacks if held in text] == []
        assert (TEAM_BEFORE_MEMORY_PRECEDENCE in text) == bool(state.holds)
        assert TEAM_PRECEDENCE not in text
    # Each of the four turns reads the source once, with no writer lock held and no transaction open.
    assert reads == [(False, 0)] * 4


@pytest.mark.parametrize("paths", [[NOTES_PATH], [NOTES_PATH, AGENTS_PATH]], ids=["skills-only", "instructions-too"])
async def test_a_relaunch_goes_on_when_the_catalog_breaks_after_the_go(store, add_source, paths):  # noqa: F811
    """The relaunch reads its pinned skills from its snapshot, so a Project with team skills alone never opens the
    catalog, and one with an instruction file on comes back with a line that names it."""
    source = add_source()
    source.switch_on(paths)
    async with _client() as client:
        agent = await launched(client=client, store=store)
        await exited(client=client, agent=agent, quitting=True)
        source.library.store.path.write_text('{"schema_version": 1, "items": [', encoding="utf-8")
        response = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
    assert response.status_code == 200, response.text
    line = f'Missing: "AGENTS.md" from {UNNAMED_SOURCE} couldn\'t be read. Tell the user before you change anything.'
    assert (line in response.json()["memory_md"]) == (AGENTS_PATH in paths)
    assert ("Missing:" in response.json()["memory_md"]) == (AGENTS_PATH in paths)


@pytest.mark.parametrize("applied", [False, True], ids=["fetched", "applied"])
async def test_an_update_reaches_the_next_relaunch_once_the_user_applies_it(store, add_source, applied):  # noqa: F811
    source = add_source()
    source.switch_on(GUIDED)
    async with _client() as client:
        agent = await launched(client=client, store=store)
        await exited(client=client, agent=agent, quitting=True)
        (source.apply if applied else source.fetch)({AGENTS_PATH: b"Team: two."})
        response = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
    assert response.status_code == 200, response.text
    memory_md = response.json()["memory_md"]
    assert ("Team: two." in memory_md, AGENTS_TEXT in memory_md) == (applied, not applied)
    assert f"at {source.revision()[:12]}:" in memory_md


# An engine task saved before its launch text carried the team's files.

SAVED_BLOCK = "\n\n".join([
    "# MindsHub shared engineering guidance",
    "These project-selected items are pinned to the task's creation-time revisions.",
    f"## Instructions: AGENTS.md\nSource: Team standards@0123456789ab · AGENTS.md\n{AGENTS_TEXT}\n",
])
SETUP_NOTE = "A setup command failed. Run it again before you test."


def _saved_task(note: str) -> tuple[str, CodingSession]:
    """The saved instructions of an older task, as the session factory joined them, and the task."""
    instructions = f"Developer.\n\n{SAVED_BLOCK}".strip()
    if note:
        instructions = f"{instructions}\n\n{note}".strip()
    return instructions, CodingSession.model_construct(skill_instructions=SAVED_BLOCK)


@pytest.mark.parametrize("note", ["", SETUP_NOTE], ids=["as-saved", "with-a-setup-note"])
@pytest.mark.parametrize("state", ["on", "off", "updated"])
def test_an_older_engine_task_gets_the_teams_file_once_and_only_while_it_is_on(store, add_source, state, note):  # noqa: F811
    source = add_source()
    if state != "off":
        source.switch_on([AGENTS_PATH])
    if state == "updated":
        source.apply({AGENTS_PATH: b"Team: two."})
    _fit_kind(store, "build")
    store_go_directly(store, pick=ENGINE_PICK, go_by="click")
    session_id = _session()
    _engine_go(store, session_id=session_id)
    instructions, task = _saved_task(note)
    text = engine_memory_instructions(db_uri=store.db_uri, session_id=session_id, project_id=store.project_id,
                                      instructions=instructions, task=task)
    assert "# MindsHub shared engineering guidance" not in text and "@0123456789ab" not in text
    assert text.count(AGENTS_TEXT) == (1 if state == "on" else 0)
    assert text.count("Team: two.") == (1 if state == "updated" else 0)
    # Only the block went: what the task saved around it stays, one blank line apart.
    assert ("Developer.\n\n" + note if note else "Developer.") in text
    assert (TEAM_INSTRUCTIONS_HEADING in text) == (state != "off")


def test_a_task_no_factory_launch_started_keeps_its_saved_guidance_and_reads_no_source(store, add_source, monkeypatch):  # noqa: F811
    add_source().switch_on(GUIDED)
    monkeypatch.setattr(team_guidance, "desktop_skill_library", lambda: pytest.fail("A Code task read a team source"))
    instructions, task = _saved_task("")
    text = engine_memory_instructions(db_uri=store.db_uri, session_id=_session(), project_id=store.project_id,
                                      instructions=instructions, task=task)
    assert instructions in text and TEAM_INSTRUCTIONS_HEADING not in text
