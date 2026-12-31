"""The user's standards and Claude Code's memory folder: their routes, their versions, and what each launch gets."""

import os
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import get_args
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlmodel import select

from cowork import app_secret
from cowork.common.settings.app_settings import get_app_settings
from cowork.common.settings.user_settings import UserSettings
from cowork.db import session as db_session
from cowork.factory import launch_memory
from cowork.factory.ask_answers import AskError
from cowork.factory.contract import FACTORY_SIGNED_IN_HEADER, STANDARD_MAX_BYTES
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event
from cowork.factory.events import SessionLaunching, SessionLaunchingData
from cowork.factory.launch_memory import (
    FactoryLaunchMemory,
    engine_memory_instructions,
    memory_project_path,
)
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.memory_instructions import MEMORY_PROPOSAL_INSTRUCTION
from cowork.factory.memory_versions import save_standard
from cowork.factory.memory_watch import capture_outside_slots, check_memory_slot
from cowork.factory.models import AskRow, FactoryWorkItemRow, MemorySlotVersion, PageBlobRow
from cowork.factory.standards import (
    STANDARD_AGENTS,
    STANDARDS_HEADING,
    STANDARDS_PRECEDENCE,
    launch_standards,
    list_standards,
    normalized_memory_folder,
    set_memory_folder,
    with_standards,
)
from cowork.factory.standards_contract import (
    FACTORY_MEMORY_FOLDER_PATH,
    FACTORY_STANDARD_PATH,
    FACTORY_STANDARDS_PATH,
    StandardTooLargeDetail,
)
from cowork.factory.starter_skills import AGENT_SKILLS
from cowork.factory.watched_files import STANDARDS_KEY
from cowork.factory.work_item_contracts import FlowAgent
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.harnesses.memory.registry import STANDARD_REGISTRY, StandardSlot
from cowork.server import create_app
from tests._launch_handoff import PROOF, TOKEN
from tests.factory.test_hosted_tab_relaunch import exited, launched, relaunch
from tests.factory.test_launch_go import (  # noqa: F401
    OWNER,
    PICK,
    Store,
    _client,
    _session,
    check,
    plant_memory,
    store,
    store_go_directly,
)

BEARER = {"Authorization": f"Bearer {TOKEN}"}
WINDOW = {**BEARER, app_secret.WINDOW_PROOF_HEADER: PROOF, FACTORY_SIGNED_IN_HEADER: "1"}
FLOW_AGENTS: tuple[FlowAgent, ...] = get_args(FlowAgent)
#: The agents a plain go starts. A sub-session's go needs its parent (tests/factory/test_sub_sessions.py).
PLAIN_GO_AGENTS = tuple(agent for agent in FLOW_AGENTS if agent != "sub_session")
TEXTS = {
    StandardSlot.CODING: "Prefer typed models over loose dicts.",
    StandardSlot.WRITING: "Write full sentences.",
    StandardSlot.REVIEW: "Name the file and line of each finding.",
}
#: Every set of standards the user can hold.
STANDARD_SETS = [frozenset(kinds) for size in range(4) for kinds in combinations(StandardSlot, size)]
MEMORY_OFF = UserSettings(memory_enabled=False, memory_mode="off")


def _headings(memory_md: str) -> set[StandardSlot]:
    return {kind for kind in StandardSlot if f"## {STANDARD_REGISTRY[kind].description}\n" in memory_md}


def _expected(flow_agent: FlowAgent, held: frozenset[StandardSlot] = frozenset(StandardSlot)) -> set[StandardSlot]:
    return {kind for kind in held if flow_agent in STANDARD_AGENTS[kind]}


def _save_all(db_uri: str, kinds=tuple(StandardSlot)) -> None:
    for kind in kinds:
        save_standard(db_uri=db_uri, owner=OWNER, kind=kind, text=TEXTS[kind], source_name=f"{kind.value}.md")


@pytest.fixture
def standards_home(factory_home, factory_work_item_project, monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    run_factory_migrations(db_uri=factory_home.db_uri)
    return factory_home.db_uri


@pytest.fixture
def settings_client(standards_home, handoff_held, monkeypatch):
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    client = TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 12345))
    try:
        yield client
    finally:
        client.close()


def _standard_file(kind: StandardSlot) -> Path:
    return Path(os.environ["COWORK_HOME"]) / "standards" / STANDARD_REGISTRY[kind].filename


def _versions(db_uri: str, kind: StandardSlot) -> list[tuple]:
    with read_transaction(db_uri=db_uri) as db:
        rows = db.exec(select(MemorySlotVersion).where(
            MemorySlotVersion.project_key == STANDARDS_KEY, MemorySlotVersion.slot == kind.value,
        ).order_by(MemorySlotVersion.version)).all()
        return [(v.version, v.actor, v.source_name, db.get_one(PageBlobRow, v.sha256).body) for v in rows]


# The composer.


def test_writing_reaches_every_flow_agent_and_the_mapping_names_only_flow_agents():
    assert set(AGENT_SKILLS) == set(FLOW_AGENTS) == STANDARD_AGENTS[StandardSlot.WRITING]
    assert STANDARD_AGENTS[StandardSlot.CODING] == {"build", "review", "debug", "pr_review", "sub_session"}
    assert STANDARD_AGENTS[StandardSlot.REVIEW] == {"review", "pr_review"}


@pytest.mark.parametrize("held", STANDARD_SETS, ids=lambda held: "+".join(sorted(held)) or "none")
@pytest.mark.parametrize("flow_agent", FLOW_AGENTS)
@pytest.mark.parametrize("memory_md", ["", "## Behavioral Rules\n- Run the tests."], ids=["no-memory", "memory"])
def test_each_flow_agent_gets_the_standards_it_takes_after_its_memory(flow_agent, held, memory_md):
    standards = {kind: TEXTS[kind] for kind in StandardSlot if kind in held}
    composed = with_standards(memory_md=memory_md, standards=standards, flow_agent=flow_agent)
    expected = _expected(flow_agent, held)
    assert _headings(composed) == expected
    if not expected:
        # No empty heading: the memory is byte for byte what it was.
        assert composed == memory_md
        return
    sections = "\n\n".join(f"## {STANDARD_REGISTRY[kind].description}\n{TEXTS[kind]}"
                           for kind in StandardSlot if kind in expected)
    block = f"{STANDARDS_HEADING}\n\n{STANDARDS_PRECEDENCE}\n\n{sections}"
    assert composed == (f"{memory_md}\n\n{block}" if memory_md else block)


# Saves, versions and the bound.


def test_a_save_records_its_source_actor_and_time_and_writes_the_file(standards_home):
    before = datetime.now(UTC)
    saved = save_standard(db_uri=standards_home, owner=OWNER, kind=StandardSlot.CODING, text="Typed models.\n",
                          source_name="team-coding.md")
    assert (saved.text, saved.bytes, saved.source, saved.source_name, saved.version, saved.over_cap_on_disk) == (
        "Typed models.\n", 14, "imported", "team-coding.md", 2, False,
    )
    assert saved.updated_at >= before
    edited = save_standard(db_uri=standards_home, owner=OWNER, kind=StandardSlot.CODING, text="Boring code.",
                           source_name=None)
    assert (edited.source, edited.source_name, edited.version) == ("edited", None, 3)
    # A file the user imported under the name "edited" is still an import.
    named = save_standard(db_uri=standards_home, owner=OWNER, kind=StandardSlot.CODING, text="Named.",
                          source_name="edited")
    assert (named.source, named.source_name, named.version) == ("imported", "edited", 4)
    assert _standard_file(StandardSlot.CODING).read_bytes() == b"Named."
    # The first version is the file as Cowork found it: missing. Text typed in Cowork stores the empty source.
    assert _versions(standards_home, StandardSlot.CODING) == [
        (1, {"kind": "external"}, None, b""),
        (2, {"kind": "user", "id": OWNER}, "team-coding.md", b"Typed models.\n"),
        (3, {"kind": "user", "id": OWNER}, "", b"Boring code."),
        (4, {"kind": "user", "id": OWNER}, "edited", b"Named."),
    ]
    with read_transaction(db_uri=standards_home) as db:
        rows = {row.kind: row for row in list_standards(session=db)}
    assert rows[StandardSlot.CODING] == named
    assert rows[StandardSlot.WRITING].model_dump() == {
        "kind": StandardSlot.WRITING, "text": "", "bytes": 0, "source": None, "source_name": None, "version": None,
        "updated_at": None, "over_cap_on_disk": False, "unreadable_on_disk": False,
    }


def test_the_routes_save_refuse_over_the_bound_and_clear(settings_client, standards_home):
    path = FACTORY_STANDARD_PATH.format(kind="coding")
    first = settings_client.put(path, headers=WINDOW, json={"text": "Keep it.", "source_name": "coding.md"})
    assert first.status_code == 200, first.text
    text = " " + "é" * 47_999 + "\n"
    assert len(text.encode("utf-8")) == STANDARD_MAX_BYTES == 96_000
    at_bound = settings_client.put(path, headers=WINDOW, json={"text": text})
    assert at_bound.status_code == 200 and at_bound.json()["bytes"] == STANDARD_MAX_BYTES
    with read_transaction(db_uri=standards_home) as db:
        prompt = with_standards(memory_md="", standards=launch_standards(session=db), flow_agent="build")
    assert prompt.endswith(text)
    restored = settings_client.put(path, headers=WINDOW, json={"text": "Keep it.", "source_name": "coding.md"})
    assert restored.json()["version"] == 4
    history = _versions(standards_home, StandardSlot.CODING)

    # One byte over, counted in UTF-8: refused whole, never cut.
    over = "é" * (STANDARD_MAX_BYTES // 2) + "x"
    refused = settings_client.put(path, headers=WINDOW, json={"text": over, "source_name": "big.md"})
    assert (refused.status_code, refused.json()) == (
        413, {"detail": {"error": "too_large", "bytes": STANDARD_MAX_BYTES + 1, "limit": STANDARD_MAX_BYTES}},
    )
    assert StandardTooLargeDetail.model_validate(refused.json()["detail"]).bytes == STANDARD_MAX_BYTES + 1
    assert _versions(standards_home, StandardSlot.CODING) == history
    assert _standard_file(StandardSlot.CODING).read_bytes() == b"Keep it."

    cleared = settings_client.delete(path, headers=WINDOW)
    assert cleared.status_code == 200, cleared.text
    assert (cleared.json()["text"], cleared.json()["version"], cleared.json()["source"],
            cleared.json()["source_name"]) == ("", 5, "edited", None)
    assert _standard_file(StandardSlot.CODING).read_bytes() == b""
    assert _versions(standards_home, StandardSlot.CODING)[-1] == (5, {"kind": "user", "id": OWNER}, "", b"")
    listed = settings_client.get(FACTORY_STANDARDS_PATH, headers=BEARER)
    assert listed.status_code == 200
    assert [row["kind"] for row in listed.json()] == ["coding", "writing", "review"]
    with read_transaction(db_uri=standards_home) as db:
        assert launch_standards(session=db) == {}
    assert settings_client.put(FACTORY_STANDARD_PATH.format(kind="profile"), headers=WINDOW,
                               json={"text": "x"}).status_code == 422


@pytest.mark.parametrize("size", [STANDARD_MAX_BYTES + 1, 3 * 1024 * 1024], ids=["recorded", "beyond-the-writer"])
def test_an_outside_edit_over_the_bound_loads_the_last_version_within_it_and_is_flagged(standards_home, size):
    save_standard(db_uri=standards_home, owner=OWNER, kind=StandardSlot.WRITING, text="Write plainly.",
                  source_name=None)
    _standard_file(StandardSlot.WRITING).write_bytes(b"w" * size)
    check_memory_slot(db_uri=standards_home, project_key=STANDARDS_KEY, slot="writing")
    with read_transaction(db_uri=standards_home) as db:
        rows = {row.kind: row for row in list_standards(session=db)}
        loaded = launch_standards(session=db)
    # The writer records an edit up to the Library's bound; a larger one keeps the history as it was.
    assert len(_versions(standards_home, StandardSlot.WRITING)) == (3 if size == STANDARD_MAX_BYTES + 1 else 2)
    assert (rows[StandardSlot.WRITING].text, rows[StandardSlot.WRITING].version) == ("Write plainly.", 2)
    assert rows[StandardSlot.WRITING].over_cap_on_disk
    assert not rows[StandardSlot.CODING].over_cap_on_disk
    assert loaded == {StandardSlot.WRITING: "Write plainly."}


def test_a_save_replaces_a_file_cowork_cannot_record(standards_home):
    _standard_file(StandardSlot.REVIEW).parent.mkdir(parents=True)
    _standard_file(StandardSlot.REVIEW).write_bytes(b"\xff\xfe not text")
    saved = save_standard(db_uri=standards_home, owner=OWNER, kind=StandardSlot.REVIEW, text="Cite lines.",
                          source_name=None)
    assert (saved.text, saved.version) == ("Cite lines.", 1)
    assert _standard_file(StandardSlot.REVIEW).read_bytes() == b"Cite lines."


# An outside edit.


def test_an_outside_edit_opens_a_card_naming_the_standard_and_revert_restores_the_save(standards_home):
    from cowork.factory.memory_change_versions import (
        publish_memory_revert,
        stage_memory_change,
    )

    save_standard(db_uri=standards_home, owner=OWNER, kind=StandardSlot.CODING, text="Saved in Cowork.\n",
                  source_name="coding.md")
    _standard_file(StandardSlot.CODING).write_bytes(b"Changed in an editor.\n")
    capture_outside_slots(db_uri=standards_home)
    with read_transaction(db_uri=standards_home) as db:
        (card,) = db.exec(select(AskRow).where(AskRow.kind == "memory_change")).all()
    change = card.memory_change
    assert (change["scope"], change["slot"], card.summary) == (
        "standards", "coding", "Your coding standards changed outside Cowork",
    )
    assert "-Saved in Cowork." in change["diff"] and "+Changed in an editor." in change["diff"]
    with read_transaction(db_uri=standards_home) as db:
        assert launch_standards(session=db)[StandardSlot.CODING] == "Changed in an editor.\n"

    with write_transaction(db_uri=standards_home) as db:
        row = db.get_one(AskRow, card.ask_id)
        assert stage_memory_change(session=db, row=row, decision="revert",
                                   external_version_id=change["external_version_id"], at=datetime.now(UTC)) == "pending"
    publish_memory_revert(db_uri=standards_home, ask_id=card.ask_id)
    assert _standard_file(StandardSlot.CODING).read_bytes() == b"Saved in Cowork.\n"
    with read_transaction(db_uri=standards_home) as db:
        assert db.get_one(AskRow, card.ask_id).decision == "revert"
        assert launch_standards(session=db)[StandardSlot.CODING] == "Saved in Cowork.\n"
    # The restore keeps the restored version's source, so the row still names the imported file.
    assert _versions(standards_home, StandardSlot.CODING)[-1][1:] == ({"kind": "user", "id": OWNER}, "coding.md",
                                                                       b"Saved in Cowork.\n")
    with read_transaction(db_uri=standards_home) as db:
        row = {row.kind: row for row in list_standards(session=db)}[StandardSlot.CODING]
    assert (row.source, row.source_name, row.text) == ("imported", "coding.md", "Saved in Cowork.\n")


def test_a_save_supersedes_an_open_outside_edit_card(standards_home):
    save_standard(db_uri=standards_home, owner=OWNER, kind=StandardSlot.CODING, text="One.", source_name=None)
    _standard_file(StandardSlot.CODING).write_bytes(b"Two.")
    check_memory_slot(db_uri=standards_home, project_key=STANDARDS_KEY, slot="coding")
    save_standard(db_uri=standards_home, owner=OWNER, kind=StandardSlot.CODING, text="Three.", source_name=None)
    with read_transaction(db_uri=standards_home) as db:
        (card,) = db.exec(select(AskRow).where(AskRow.kind == "memory_change")).all()
    assert card.state == "withdrawn"
    assert [body for *_, body in _versions(standards_home, StandardSlot.CODING)] == [b"", b"One.", b"Two.", b"Three."]


def test_a_save_waits_for_a_pending_revert(standards_home):
    save_standard(db_uri=standards_home, owner=OWNER, kind=StandardSlot.CODING, text="One.", source_name=None)
    _standard_file(StandardSlot.CODING).write_bytes(b"Two.")
    check_memory_slot(db_uri=standards_home, project_key=STANDARDS_KEY, slot="coding")
    with write_transaction(db_uri=standards_home) as db:
        (row,) = db.exec(select(AskRow).where(AskRow.kind == "memory_change")).all()
        row.memory_change = {**row.memory_change, "pending_revert_at": datetime.now(UTC).isoformat()}
        db.add(row)
    with pytest.raises(AskError, match="memory_publication_pending"):
        save_standard(db_uri=standards_home, owner=OWNER, kind=StandardSlot.CODING, text="Three.", source_name=None)


def test_standards_stay_out_of_the_memory_listing(standards_home):
    from cowork.harnesses.memory.registry import SLOT_REGISTRY
    from cowork.harnesses.memory.store import GlobalMemoryStore

    _save_all(standards_home)
    assert {slot.value for slot in SLOT_REGISTRY} == {"profile", "rules", "lessons"}
    assert set(GlobalMemoryStore().list_slots()) == set(SLOT_REGISTRY)
    assert FactoryLaunchMemory().compose(project_path=None) == ""


# What each launch gets.


def _memory(monkeypatch, *, enabled: bool) -> None:
    if not enabled:
        monkeypatch.setattr(launch_memory, "get_user_settings", lambda _scope: MEMORY_OFF)


def _fit_kind(store, flow_agent: FlowAgent) -> None:
    """Gives the store's work item, the only one in its project, a kind whose flow holds ``flow_agent``, as the
    agent's frame requires."""
    kind = {
        "build": "feature", "review": "feature", "debug": "debug", "answer": "general", "pr_review": "pr_review",
    }.get(flow_agent)
    if kind is not None:
        with write_transaction(db_uri=store.db_uri) as db:
            db.exec(select(FactoryWorkItemRow).where(
                FactoryWorkItemRow.owner_user_id == OWNER, FactoryWorkItemRow.project_id == store.project_id,
            )).one().work_kind = kind


@pytest.mark.parametrize("enabled", [True, False], ids=["memory-on", "memory-off"])
@pytest.mark.parametrize("flow_agent", PLAIN_GO_AGENTS)
async def test_the_go_adds_the_standards_its_agent_takes(store, monkeypatch, flow_agent, enabled):
    plant_memory(store)
    _memory(monkeypatch, enabled=enabled)
    _save_all(store.db_uri)
    _fit_kind(store, flow_agent)
    store_go_directly(store, pick=PICK.model_copy(update={"flow_agent": flow_agent}), go_by="click",
                      on_work_item=flow_agent != "coordinator")
    async with _client() as client:
        response = await check(client, session_id=_session())
    assert response.status_code == 200, response.text
    memory_md = response.json()["memory_md"]
    assert _headings(memory_md) == _expected(flow_agent)
    assert ("Always run the tests before a commit." in memory_md) == enabled
    # The standards come last: after the agent's frame, and after the memory when Memory mode is on.
    assert memory_md.index(STANDARDS_HEADING) > memory_md.find("Always run the tests")
    assert ("Your job skill is" in memory_md) == (flow_agent != "coordinator")


@pytest.mark.parametrize("enabled", [True, False], ids=["memory-on", "memory-off"])
@pytest.mark.parametrize("cleared", [False, True], ids=["never-saved", "cleared"])
async def test_the_go_with_no_standard_answers_the_memory_alone(store, monkeypatch, enabled, cleared):
    plant_memory(store)
    _memory(monkeypatch, enabled=enabled)
    if cleared:
        for kind in StandardSlot:
            save_standard(db_uri=store.db_uri, owner=OWNER, kind=kind, text="  \n", source_name=None)
    _fit_kind(store, "build")
    store_go_directly(store, pick=PICK.model_copy(update={"flow_agent": "build"}), go_by="click")
    async with _client() as client:
        response = await check(client, session_id=_session())
    with read_transaction(db_uri=store.db_uri) as db:
        project_path = memory_project_path(session=db, project_id=store.project_id)
    memory = FactoryLaunchMemory().compose(project_path=project_path)
    # Build's frame, then the memory alone.
    assert response.json()["memory_md"].endswith(memory) and _headings(response.json()["memory_md"]) == set()
    assert (memory == "") != enabled


@pytest.mark.parametrize("enabled", [True, False], ids=["memory-on", "memory-off"])
async def test_a_relaunch_adds_the_standards_and_the_memory_folder(store, monkeypatch, enabled):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    plant_memory(store)
    _memory(monkeypatch, enabled=enabled)
    async with _client() as client:
        agent = await launched(client=client, store=store)
        await exited(client=client, agent=agent, quitting=True)
        _save_all(store.db_uri)
        set_memory_folder(db_uri=store.db_uri, owner=OWNER, project_id=None, path="/memory/default")
        response = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
    assert response.status_code == 200, response.text
    answer = response.json()
    assert _headings(answer["memory_md"]) == _expected("start_work") == {StandardSlot.WRITING}
    assert ("Never touch the vendored folder." in answer["memory_md"]) == enabled
    assert answer["auto_memory_directory"] == "/memory/default"


@pytest.mark.parametrize("enabled", [True, False], ids=["memory-on", "memory-off"])
@pytest.mark.parametrize("flow_agent", [agent for agent in PLAIN_GO_AGENTS if agent != "coordinator"])
def test_a_codex_engine_session_gets_the_standards_its_agent_takes(store, monkeypatch, flow_agent, enabled):
    plant_memory(store)
    _memory(monkeypatch, enabled=enabled)
    _save_all(store.db_uri)
    session_id = _session()

    def instructions() -> str:
        return engine_memory_instructions(db_uri=store.db_uri, session_id=session_id, project_id=store.project_id,
                                          instructions="Developer.")

    # A session no Factory launch started takes no standard.
    assert _headings(instructions()) == set()
    _fit_kind(store, flow_agent)
    append_event(db_uri=store.db_uri, event=SessionLaunching(
        user_id=OWNER, project_id=store.project_id, session_id=session_id, work_item_id=store.work_item_id,
        harness="codex_engine", source="launcher", data=SessionLaunchingData(
            name=f"{flow_agent}-1", flow_agent=flow_agent, launch_mode=None, model="gpt", effort=None,
            ultracode=False, mode="manual", started_by="user",
        ),
    ))
    text = instructions()
    assert _headings(text) == _expected(flow_agent)
    # The frame, then the session's own instructions, the memory, the standards and the proposal instruction.
    assert text.index("Your job skill is") < text.index("Developer.\n\n") < text.index(STANDARDS_HEADING)
    assert text.endswith(MEMORY_PROPOSAL_INSTRUCTION)
    assert ("Sam, staff engineer" in text) == enabled


# Claude Code's memory folder.


def test_the_memory_folder_takes_a_default_a_project_folder_and_back_to_the_default(
    settings_client, factory_work_item_project,
):
    project = {"project_id": factory_work_item_project}

    def folders(**params) -> dict:
        reply = settings_client.get(FACTORY_MEMORY_FOLDER_PATH, headers=BEARER, params=params)
        assert reply.status_code == 200, reply.text
        return reply.json()

    assert folders(**project) == {"default": None, "project": None, "effective": None}
    saved = settings_client.put(FACTORY_MEMORY_FOLDER_PATH, headers=WINDOW, json={"path": "/memory/./all//"})
    assert saved.json() == {"default": "/memory/all", "project": None, "effective": "/memory/all"}
    own = settings_client.put(FACTORY_MEMORY_FOLDER_PATH, headers=WINDOW,
                              json={"path": "/memory/alpha", **project})
    assert own.json() == {"default": "/memory/all", "project": "/memory/alpha", "effective": "/memory/alpha"}
    assert folders() == {"default": "/memory/all", "project": None, "effective": "/memory/all"}
    other = str(uuid4())
    assert settings_client.put(FACTORY_MEMORY_FOLDER_PATH, headers=WINDOW,
                               json={"path": "/memory/x", "project_id": other}).status_code == 404
    # "Use the default".
    used = settings_client.delete(FACTORY_MEMORY_FOLDER_PATH, headers=WINDOW, params=project)
    assert used.json() == {"default": "/memory/all", "project": None, "effective": "/memory/all"}
    cleared = settings_client.delete(FACTORY_MEMORY_FOLDER_PATH, headers=WINDOW)
    assert cleared.json() == {"default": None, "project": None, "effective": None}


@pytest.mark.parametrize("path", ["memory", "./memory", "~/memory", "../memory", "/memory\0x"])
def test_a_memory_folder_that_is_no_absolute_path_is_refused(settings_client, path):
    refused = settings_client.put(FACTORY_MEMORY_FOLDER_PATH, headers=WINDOW, json={"path": path})
    assert (refused.status_code, refused.json()) == (422, {"detail": "invalid_argument"})
    assert settings_client.get(FACTORY_MEMORY_FOLDER_PATH, headers=BEARER).json()["default"] is None


def test_normalizing_keeps_an_absolute_path_on_this_machine():
    assert normalized_memory_folder(path="/a/b/../c/") == os.path.normpath("/a/c")
    with pytest.raises(ValueError):
        normalized_memory_folder(path="a/b")


@pytest.mark.parametrize("folder", [None, "project", "default"])
async def test_the_go_answers_the_projects_memory_folder(store, folder):
    if folder is not None:
        set_memory_folder(db_uri=store.db_uri, owner=OWNER, project_id=None, path="/memory/default")
    if folder == "project":
        set_memory_folder(db_uri=store.db_uri, owner=OWNER, project_id=UUID(store.project_id), path="/memory/alpha")
    # Another owner's folder is never this owner's.
    set_memory_folder(db_uri=store.db_uri, owner="someone-else", project_id=None, path="/memory/theirs")
    store_go_directly(store, pick=PICK, go_by="click")
    async with _client() as client:
        response = await check(client, session_id=_session())
    assert response.status_code == 200, response.text
    assert response.json()["auto_memory_directory"] == {
        None: None, "project": "/memory/alpha", "default": "/memory/default",
    }[folder]


@pytest.mark.parametrize("registered", [False, True], ids=["unregistered", "registered-later"])
async def test_the_go_leaves_claude_code_its_own_folder_once_a_project_holds_the_stored_one(
    store, tmp_path, registered,
):
    """A Project registered after the folder was stored makes Cowork refuse that folder, so the go names none and
    Claude Code keeps its own."""
    from cowork.models.project import Project

    folder = tmp_path / "beta" / "memory"
    set_memory_folder(db_uri=store.db_uri, owner=OWNER, project_id=None, path=str(folder))
    if registered:
        with write_transaction(db_uri=store.db_uri) as db:
            db.add(Project(name="beta", path=str(folder.parent)))
    store_go_directly(store, pick=PICK, go_by="click")
    async with _client() as client:
        response = await check(client, session_id=_session())
    assert response.status_code == 200, response.text
    assert response.json()["auto_memory_directory"] == (None if registered else str(folder))


def test_deleting_a_project_removes_its_memory_folder(factory_home, empty_factory_database, handoff_held, monkeypatch):
    from cowork.dev_setup import run_dev_setup
    from cowork.models.project import Project

    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    get_app_settings.cache_clear()
    monkeypatch.setattr(db_session.settings.database, "uri", factory_home.db_uri)
    run_dev_setup()
    with write_transaction(db_uri=factory_home.db_uri) as db:
        projects = [Project(name=name, path=str(factory_home.home / "projects" / name)) for name in ("alpha", "beta")]
        db.add_all(projects)
        alpha, beta = (str(project.id) for project in projects)
    with TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 12345)) as client:
        for body in ({"path": "/memory/all"}, {"path": "/memory/alpha", "project_id": alpha},
                     {"path": "/memory/beta", "project_id": beta}):
            assert client.put(FACTORY_MEMORY_FOLDER_PATH, headers=WINDOW, json=body).status_code == 200
        deleted = client.delete(f"/api/v1/projects/{alpha}", headers=WINDOW)
        assert deleted.status_code == 204, deleted.text
    assert sorted(factory_home.rows(sql="SELECT owner_user_id, project_key, path FROM factory_memory_folders")) == [
        (OWNER, "", "/memory/all"), (OWNER, beta, "/memory/beta"),
    ]


# The window proof.


def test_every_write_requires_the_signed_in_window(settings_client, standards_home, monkeypatch):
    coding = FACTORY_STANDARD_PATH.format(kind="coding")
    writes = [
        ("PUT", coding, {"text": "x"}), ("DELETE", coding, None),
        ("PUT", FACTORY_MEMORY_FOLDER_PATH, {"path": "/memory"}), ("DELETE", FACTORY_MEMORY_FOLDER_PATH, None),
    ]
    for method, path, data in writes:
        refused = settings_client.request(method, path, json=data, headers=BEARER)
        assert (refused.status_code, refused.headers.get("X-Cowork-Reason")) == (403, "window_proof_required")
        unsigned = {**BEARER, app_secret.WINDOW_PROOF_HEADER: PROOF}
        assert settings_client.request(method, path, json=data, headers=unsigned).status_code == 401
        with monkeypatch.context() as standalone:
            standalone.setattr(app_secret, "_handoff", None)
            refused = settings_client.request(method, path, json=data, headers=WINDOW)
            assert (refused.status_code, refused.headers.get("X-Cowork-Reason")) == (403, "window_proof_required")
    assert _versions(standards_home, StandardSlot.CODING) == []
    assert not _standard_file(StandardSlot.CODING).exists()
    assert settings_client.get(FACTORY_MEMORY_FOLDER_PATH, headers=BEARER).json()["default"] is None
    assert [row["version"] for row in settings_client.get(FACTORY_STANDARDS_PATH, headers=BEARER).json()] == [None] * 3


def test_the_standards_sit_beside_the_database_that_holds_their_versions(tmp_path, monkeypatch):
    from cowork.harnesses.memory.store import StandardsStore

    store = tmp_path / "orgs" / "org-1"
    monkeypatch.setenv("DATABASE_URI", f"sqlite:///{store / 'cowork.db'}")
    get_app_settings.cache_clear()
    try:
        assert StandardsStore().root == store / "standards"
    finally:
        monkeypatch.undo()
        get_app_settings.cache_clear()
