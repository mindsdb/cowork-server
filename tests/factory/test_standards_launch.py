"""What a launch gets beside test_standards.py's cases: a Codex tab's standards, a Build's Coding standards after
Cowork quits and restores it, a Project's own Claude Code memory folder at a relaunch, a stored memory folder that
Cowork now refuses, and the memory folder that only Claude Code takes. The engine's instructions read the session's
launch once, and each harness reads the team's files with no writer lock and no transaction held."""

import logging
from pathlib import Path
from uuid import UUID

import pytest
from pydantic import ValidationError

from cowork.factory import launch_memory, launches, other_stores, standards, team_guidance, write_path
from cowork.factory import relaunch as relaunches
from cowork.factory.contract import CodexRelaunchAnswer, ExtraFoldersWrite, GoCheckAnswer, GoCheckRequest
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.go_records import GoPick
from cowork.factory.launch_memory import engine_memory_instructions
from cowork.factory.launches import use_go_in_transaction
from cowork.factory.memory_versions import save_standard
from cowork.factory.project_extra_folders import save_extra_folders
from cowork.factory.standards import STANDARDS_HEADING, set_memory_folder
from cowork.factory.write_path import write_transaction, writer_lock
from cowork.harnesses.memory.registry import STANDARD_REGISTRY, StandardSlot
from cowork.models.project import Project
from tests.factory.both_ways_standards import add_team_source
from tests.factory.test_codex_tab import CODEX_PICK, codex_check, codex_launched, exit_tab
from tests.factory.test_hosted_tab_relaunch import exited, launched, relaunch
from tests.factory.test_launch_go import (  # noqa: F401
    ASK, OWNER, PICK, Store, _client, _session, check, plant_memory, store, store_go_directly,
)
from tests.factory.test_library_folder import _add_project, _set_folder
from tests.factory.test_library_memory_folder import other_store  # noqa: F401  (a fixture)
from tests.factory.test_standards import TEXTS, _expected, _fit_kind, _headings, _save_all
from tests.factory.test_standards_memory_folder import below_a_link_loop, link_loops_raise, posix_paths
from tests.factory.test_start_box import api, body  # noqa: F401
from tests.factory.test_writer_relaunch import _build, _exit, _relaunch, repository  # noqa: F401

DEFAULT_FOLDER = "/memory/default"
PROJECT_FOLDER = "/memory/alpha"
ENGINE_PICK = GoPick(flow_agent="build", harness="codex_engine", mode="manual")
PICKS = {"claude_code": PICK, "codex_tab": CODEX_PICK, "codex_engine": ENGINE_PICK}


@pytest.fixture(autouse=True)
def signed_in(monkeypatch):
    """The relaunch routes and the engine's go act for the signed-in account."""
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)


def _choose_folders(store: Store) -> None:
    """The user's default memory folder, and the store's Project's own."""
    set_memory_folder(db_uri=store.db_uri, owner=OWNER, project_id=None, path=DEFAULT_FOLDER)
    set_memory_folder(db_uri=store.db_uri, owner=OWNER, project_id=UUID(store.project_id), path=PROJECT_FOLDER)


def _turns_into_a_file(folder: Path) -> None:
    folder.parent.mkdir(parents=True)
    folder.write_text("notes\n")


def _sits_below_a_link_loop(folder: Path) -> None:
    below_a_link_loop(folder.parent)


def _refusals(caplog) -> list[str]:
    """The reason of each warning that a launch ignored the stored memory folder."""
    return [record.reason for record in caplog.records
            if record.name == standards.__name__ and record.levelno == logging.WARNING]


def _checks_under_the_writer_lock(db_uri: str, monkeypatch) -> list[bool]:
    """For each memory folder check from here on, whether the thread that ran it held the store's writer lock, which
    every write transaction takes too."""
    lock = write_path._engines_for(db_uri=db_uri).write_lock
    check = standards.memory_folder_refusal
    held: list[bool] = []

    def checked(**kwargs):
        held.append(lock._is_owned())
        return check(**kwargs)

    monkeypatch.setattr(standards, "memory_folder_refusal", checked)
    return held


def team_reads(db_uri: str, monkeypatch) -> list[tuple[bool, int]]:
    """For each read of a team source from here on, its catalog and its git process alike, whether the thread that ran
    it held the store's writer lock, and how many of the store's connections a transaction held."""
    engines = write_path._engines_for(db_uri=db_uri)
    read = team_guidance._source_files
    held: list[tuple[bool, int]] = []

    def reading(**kwargs):
        in_transactions = engines.readers.pool.checkedout() + engines.writer.pool.checkedout()
        held.append((engines.write_lock._is_owned(), in_transactions))
        return read(**kwargs)

    monkeypatch.setattr(team_guidance, "_source_files", reading)
    return held


def _engine_go(store: Store, *, session_id: str) -> GoCheckAnswer:
    """The Codex engine's go write on the stored go, as ``engine_launch.launch_engine`` binds it."""
    request = GoCheckRequest(ask_id=ASK, session_id=session_id, telemetry="cowork", harness_version=None,
                             harness="codex_engine")
    with writer_lock(db_uri=store.db_uri), write_transaction(db_uri=store.db_uri) as db:
        answer = use_go_in_transaction(
            session=db, request=request, memory_md="", extra_folders=[], library_folders=[],
        )
    assert isinstance(answer, GoCheckAnswer)
    return answer


def _section(kind: StandardSlot) -> str:
    return f"## {STANDARD_REGISTRY[kind].description}\n{TEXTS[kind]}"


# The standards.


async def test_a_codex_tab_go_for_build_carries_builds_standards_after_its_memory(store):
    plant_memory(store)
    _save_all(store.db_uri)
    store_go_directly(store, pick=CODEX_PICK.model_copy(update={"flow_agent": "build"}), go_by="click")
    async with _client() as client:
        response = await codex_check(client, session_id=_session())
    assert response.status_code == 200, response.text
    memory_md = response.json()["memory_md"]
    assert _headings(memory_md) == _expected("build") == {StandardSlot.CODING, StandardSlot.WRITING}
    assert _section(StandardSlot.CODING) in memory_md and TEXTS[StandardSlot.REVIEW] not in memory_md
    # A Codex tab's memory.md takes no frame: the memory, then the standards.
    assert "Your job skill is" not in memory_md
    assert memory_md.index("Always run the tests before a commit.") < memory_md.index(STANDARDS_HEADING)


async def test_a_build_that_comes_back_after_cowork_quits_still_holds_its_coding_standards(
    api, body, factory_home, repository,
):
    """A hand-off starts Build in its branch folders, Cowork quits under it, and the next start restores it."""
    async with api as client:
        _, build, _ = await _build(client, body, factory_home)
        _save_all(factory_home.db_uri)
        await _exit(client, build, None, quitting=True)
        restored = await _relaunch(client, factory_home, build, "restore")
    assert restored.status_code == 200, restored.text
    memory_md = restored.json()["memory_md"]
    assert _headings(memory_md) == {StandardSlot.CODING, StandardSlot.WRITING}
    assert _section(StandardSlot.CODING) in memory_md and TEXTS[StandardSlot.REVIEW] not in memory_md
    # Build's frame first, then the standards.
    assert memory_md.index("Your job skill is") < memory_md.index(STANDARDS_HEADING)


async def test_build_runtime_instructions_hold_a_96000_byte_standard_to_its_last_newline(store):
    text = "ø" * 47_999 + "x\n"
    save_standard(db_uri=store.db_uri, owner=OWNER, kind=StandardSlot.CODING, text=text, source_name="coding.md")
    _fit_kind(store, "build")
    store_go_directly(store, pick=ENGINE_PICK, go_by="click")
    session_id = _session()
    _engine_go(store, session_id=session_id)
    prompt = engine_memory_instructions(db_uri=store.db_uri, session_id=session_id, project_id=store.project_id,
                                      instructions="Developer.")
    assert text.encode() in prompt.encode()


async def test_the_engine_instructions_read_the_sessions_launch_once(store, monkeypatch):
    """The frame and the standards both follow the session's launch, and one read gives both."""
    _save_all(store.db_uri)
    _fit_kind(store, "build")
    store_go_directly(store, pick=ENGINE_PICK, go_by="click")
    session_id = _session()
    _engine_go(store, session_id=session_id)
    reads: list[str] = []
    read_launch = launch_memory.last_launch_state_in_transaction

    def counted(*, session, session_id: str):
        reads.append(session_id)
        return read_launch(session=session, session_id=session_id)

    monkeypatch.setattr(launch_memory, "last_launch_state_in_transaction", counted)
    text = engine_memory_instructions(db_uri=store.db_uri, session_id=session_id, project_id=store.project_id,
                                      instructions="Developer.")
    assert reads == [session_id]
    assert _headings(text) == _expected("build")
    assert text.index("Your job skill is") < text.index("Developer.") < text.index(STANDARDS_HEADING)


@pytest.mark.parametrize("harness", PICKS)
async def test_the_team_files_are_read_while_no_writer_lock_and_no_transaction_is_held(
    store, tmp_path, monkeypatch, harness,
):
    """The read opens the sources' catalog and starts git, which can hang on a network volume that dropped. The go
    and the relaunch of a hosted tab, and an engine session's opening, each run it with nothing held, so every other
    Factory write goes on meanwhile. Anton's turns have the same check in test_team_guidance.py."""
    source = add_team_source(root=tmp_path, db_uri=store.db_uri, project_id=store.project_id,
                             files={"AGENTS.md": b"Team: ask before you add a dependency."}, monkeypatch=monkeypatch)
    source.switch_on(["AGENTS.md"])
    held = team_reads(store.db_uri, monkeypatch)
    if harness == "codex_engine":
        _fit_kind(store, "build")
        store_go_directly(store, pick=ENGINE_PICK, go_by="click")
        session_id = _session()
        _engine_go(store, session_id=session_id)
        # The engine's go reads none, since its runtime reads them when it opens.
        assert held == []
        text = engine_memory_instructions(db_uri=store.db_uri, session_id=session_id, project_id=store.project_id,
                                          instructions="Developer.")
        assert held == [(False, 0)]
    else:
        async with _client() as client:
            if harness == "claude_code":
                agent = await launched(client=client, store=store)
                await exited(client=client, agent=agent, quitting=True)
                session_id, seq = agent.session_id, agent.launch_seq
            else:
                session_id, seq = await codex_launched(client, store)
                await exit_tab(client, session_id=session_id, seq=seq, quitting=True, exit_code=None)
            response = await relaunch(client=client, session_id=session_id, intent="restore", seq=seq)
        assert response.status_code == 200, response.text
        text = response.json()["memory_md"]
        assert held == [(False, 0)] * 2
    assert "Team: ask before you add a dependency." in text


# Claude Code's memory folder.


async def test_a_relaunch_in_a_project_with_its_own_memory_folder_answers_that_folder(store):
    async with _client() as client:
        agent = await launched(client=client, store=store)
        await exited(client=client, agent=agent, quitting=True)
        _choose_folders(store)
        response = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
    assert response.status_code == 200, response.text
    assert response.json()["auto_memory_directory"] == PROJECT_FOLDER


@pytest.mark.parametrize("registered", [False, True], ids=["unregistered", "registered-before-the-relaunch"])
async def test_a_relaunch_leaves_claude_code_its_own_folder_once_a_project_holds_the_stored_one(
    store, tmp_path, caplog, registered,
):
    """A Project registered between the go and the relaunch makes Cowork refuse the stored folder, so the relaunch
    names none and Claude Code keeps its own."""
    folder = tmp_path / "beta" / "memory"
    set_memory_folder(db_uri=store.db_uri, owner=OWNER, project_id=None, path=str(folder))
    async with _client() as client:
        agent = await launched(client=client, store=store)
        await exited(client=client, agent=agent, quitting=True)
        if registered:
            with write_transaction(db_uri=store.db_uri) as db:
                db.add(Project(name="beta", path=str(folder.parent)))
        with caplog.at_level(logging.WARNING, logger=standards.__name__):
            response = await relaunch(
                client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq,
            )
    assert response.status_code == 200, response.text
    assert response.json()["auto_memory_directory"] == (None if registered else str(folder))
    assert _refusals(caplog) == (["memory_folder_overlaps_code"] if registered else [])


async def test_the_memory_folder_check_runs_while_no_writer_lock_is_held(store, monkeypatch):
    """The check reads the disk, which can hang on a network volume that dropped. The ``PUT``, the go and the relaunch
    run it outside the writer lock, so every other Factory write goes on meanwhile."""
    held = _checks_under_the_writer_lock(store.db_uri, monkeypatch)
    set_memory_folder(db_uri=store.db_uri, owner=OWNER, project_id=None, path=DEFAULT_FOLDER)
    async with _client() as client:
        agent = await launched(client=client, store=store)
        await exited(client=client, agent=agent, quitting=True)
        response = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
    assert response.status_code == 200, response.text
    assert response.json()["auto_memory_directory"] == DEFAULT_FOLDER
    # The PUT checks the folder and then its answer, and the go and the relaunch check it once each.
    assert held == [False] * 4


@posix_paths
@pytest.mark.parametrize("change", [
    pytest.param(_turns_into_a_file, id="turns-into-a-file"),
    pytest.param(_sits_below_a_link_loop, id="sits-below-a-link-loop", marks=link_loops_raise),
])
async def test_a_go_leaves_claude_code_its_own_folder_once_the_stored_one_fails_the_puts_shape_rules(
    store, tmp_path, caplog, change,
):
    """The ``PUT`` would now refuse the stored folder as ``invalid_argument``: it names a file, or a link loop keeps
    its links from resolving. The go then names no folder and logs why, rather than fail."""
    folder = tmp_path / "notes" / "loop" / "memory"
    set_memory_folder(db_uri=store.db_uri, owner=OWNER, project_id=None, path=str(folder))
    change(folder)
    store_go_directly(store, pick=PICK, go_by="click")
    async with _client() as client:
        with caplog.at_level(logging.WARNING, logger=standards.__name__):
            response = await check(client, session_id=_session())
    assert response.status_code == 200, response.text
    assert response.json()["auto_memory_directory"] is None
    assert _refusals(caplog) == ["invalid_argument"]


@pytest.mark.parametrize(("harness", "folder"), [
    # Must hold: Claude Code takes the Project's own folder.
    ("claude_code", PROJECT_FOLDER),
    # Must stay free: Codex has no memory folder setting.
    ("codex_tab", None), ("codex_engine", None),
])
async def test_only_a_claude_code_go_answers_the_memory_folder(store, harness, folder):
    _choose_folders(store)
    _fit_kind(store, "build")
    store_go_directly(store, pick=PICKS[harness].model_copy(update={"flow_agent": "build"}), go_by="click")
    if harness == "codex_engine":
        answer = _engine_go(store, session_id=_session()).model_dump(mode="json")
    else:
        async with _client() as client:
            response = await (check(client, session_id=_session()) if harness == "claude_code"
                              else codex_check(client, session_id=_session()))
        assert response.status_code == 200, response.text
        answer = response.json()
    assert answer["auto_memory_directory"] == folder
    # The contract holds the same rule for any answer.
    planted = {**answer, "auto_memory_directory": PROJECT_FOLDER}
    if harness == "claude_code":
        assert GoCheckAnswer.model_validate(planted).auto_memory_directory == PROJECT_FOLDER
    else:
        with pytest.raises(ValidationError, match="only Claude Code takes a memory folder"):
            GoCheckAnswer.model_validate(planted)


async def test_a_codex_tab_relaunch_answers_no_memory_folder(store):
    _choose_folders(store)
    async with _client() as client:
        session_id, seq = await codex_launched(client, store)
        await exit_tab(client, session_id=session_id, seq=seq, quitting=True, exit_code=None)
        response = await relaunch(client=client, session_id=session_id, intent="restore", seq=seq)
    assert response.status_code == 200, response.text
    answer = response.json()
    assert (answer["harness"], answer["auto_memory_directory"]) == ("codex_tab", None)
    with pytest.raises(ValidationError):
        CodexRelaunchAnswer.model_validate({**answer, "auto_memory_directory": PROJECT_FOLDER})


# Every saved Library folder of this build's stores.


def _library_folders_on_this_desktop(store: Store, other_store, tmp_path: Path) -> list[str]:
    """Save a Library folder for a second Project in this store and one for a Project in another organization's
    store of this build, and answer both as saved, sorted."""
    here, there = tmp_path / "notes", tmp_path / "Dropbox" / "Team notes"
    beta = _add_project(db_uri=store.db_uri, name="beta", path=tmp_path / "beta")
    _set_folder(db_uri=store.db_uri, project_id=beta, folder=here)
    other = other_store(store.home / "orgs" / "work")
    _set_folder(db_uri=other, project_id=_add_project(db_uri=other, name="team", path=tmp_path / "team"), folder=there)
    return sorted([str(here), str(there)])


@pytest.mark.sqlite_only
@pytest.mark.parametrize("harness", ["claude_code", "codex_tab"])
async def test_a_hosted_tabs_go_answers_every_library_folder_saved_on_this_desktop(store, other_store, tmp_path, harness):
    """A Library folder's Save refuses the agents' config folders as the sidecar's own environment names them, and a
    tab runs with the login shell's, which can move them. So the go answers every saved Library folder, this store's
    and every other store's, for desktop main to compare with the tab's own config folders."""
    folders = _library_folders_on_this_desktop(store, other_store, tmp_path)
    _fit_kind(store, "build")
    store_go_directly(store, pick=PICKS[harness].model_copy(update={"flow_agent": "build"}), go_by="click")
    async with _client() as client:
        response = await (check(client, session_id=_session()) if harness == "claude_code"
                          else codex_check(client, session_id=_session()))
    assert response.status_code == 200, response.text
    assert sorted(response.json()["library_folders"]) == folders


@pytest.mark.sqlite_only
@pytest.mark.parametrize("harness", ["claude_code", "codex_tab"])
async def test_a_relaunch_answers_every_library_folder_saved_on_this_desktop_when_it_writes(
    store, other_store, tmp_path, harness,
):
    """A Library folder saved after the go counts at the relaunch, which reads the list again."""
    async with _client() as client:
        if harness == "claude_code":
            agent = await launched(client=client, store=store)
            await exited(client=client, agent=agent, quitting=True)
            session_id, seq = agent.session_id, agent.launch_seq
        else:
            session_id, seq = await codex_launched(client, store)
            await exit_tab(client, session_id=session_id, seq=seq, quitting=True, exit_code=None)
        folders = _library_folders_on_this_desktop(store, other_store, tmp_path)
        response = await relaunch(client=client, session_id=session_id, intent="restore", seq=seq)
    assert response.status_code == 200, response.text
    assert (response.json()["harness"], sorted(response.json()["library_folders"])) == (harness, folders)


@pytest.mark.sqlite_only
@pytest.mark.parametrize("harness", ["claude_code", "codex_tab"])
async def test_a_go_answers_the_library_folders_it_could_read_when_another_store_cant_be_read(
    store, other_store, tmp_path, caplog, harness,
):
    """The answer's list is advisory: desktop main's config-folder stop compares a tab's own config folders with it,
    and the Save made the same check when it stored each folder. So the go still starts when another store's
    database can't be read, leaves that store's folders out and logs a warning."""
    folders = _library_folders_on_this_desktop(store, other_store, tmp_path)
    broken = store.home / "orgs" / "broken"
    broken.mkdir(parents=True)
    (broken / "cowork.db").write_bytes(b"not a database\n" * 512)
    _fit_kind(store, "build")
    store_go_directly(store, pick=PICKS[harness].model_copy(update={"flow_agent": "build"}), go_by="click")
    with caplog.at_level(logging.WARNING, logger=other_stores.__name__):
        async with _client() as client:
            response = await (check(client, session_id=_session()) if harness == "claude_code"
                              else codex_check(client, session_id=_session()))
    assert response.status_code == 200, response.text
    assert sorted(response.json()["library_folders"]) == folders
    unread = [(record.event, record.store_folder) for record in caplog.records if record.name == other_stores.__name__]
    assert unread == [("factory_other_store_unread", "orgs/broken")]


@pytest.mark.sqlite_only
async def test_a_go_and_a_relaunch_with_a_stored_memory_folder_read_the_library_folders_once_each(
    store, other_store, tmp_path, monkeypatch,
):
    """The memory folder's check, the extra folders' check and the answer use the same list, so a Library Save between
    them can't split them, and each other store is opened once at the go and once at the relaunch."""
    _choose_folders(store)
    shared = tmp_path / "shared"
    shared.mkdir()
    write = ExtraFoldersWrite(folders=[str(shared)])
    save_extra_folders(db_uri=store.db_uri, project_id=UUID(store.project_id), write=write)
    others = [Path(other_store(store.home / "orgs" / name).removeprefix("sqlite:///")) for name in ("work", "team")]
    read, opened = other_stores._read, []
    library_read = standards.desktop_library_folders
    library_reads: list[str] = []

    def reading(*, database, queries):
        opened.append(database)
        return read(database=database, queries=queries)

    def reading_library(**kwargs):
        library_reads.append("read")
        return library_read(**kwargs)

    monkeypatch.setattr(other_stores, "_read", reading)
    monkeypatch.setattr(standards, "desktop_library_folders", reading_library)
    monkeypatch.setattr(launches, "desktop_library_folders", reading_library)
    monkeypatch.setattr(relaunches, "desktop_library_folders", reading_library)
    async with _client() as client:
        agent = await launched(client=client, store=store)
        assert (len(library_reads), sorted(opened)) == (1, sorted(others))
        await exited(client=client, agent=agent, quitting=True)
        response = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
    assert response.status_code == 200, response.text
    answer = response.json()
    assert (answer["auto_memory_directory"], answer["extra_folders"]) == (PROJECT_FOLDER, [str(shared.resolve())])
    assert (len(library_reads), sorted(opened)) == (2, sorted(others * 2))


async def test_the_go_and_the_relaunch_read_the_library_folders_while_no_writer_lock_is_held(store, monkeypatch):
    """Each reads every other store's database, which can wait on a busy disk, so each reads before it takes the
    writer lock, as it checks the memory folder."""
    lock = write_path._engines_for(db_uri=store.db_uri).write_lock
    read = standards.desktop_library_folders
    held: list[bool] = []

    def reading(**kwargs):
        held.append(lock._is_owned())
        return read(**kwargs)

    monkeypatch.setattr(launches, "desktop_library_folders", reading)
    monkeypatch.setattr(relaunches, "desktop_library_folders", reading)
    async with _client() as client:
        agent = await launched(client=client, store=store)
        await exited(client=client, agent=agent, quitting=True)
        response = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
    assert response.status_code == 200, response.text
    assert held == [False, False]
