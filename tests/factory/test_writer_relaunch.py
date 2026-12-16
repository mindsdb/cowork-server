"""A code-writing agent's relaunch through the real app.

An agent whose process ends alone keeps its branch folders and the ports its
go reserved, so its Resume starts in those folders with those ports. Exit 0
after the harness started and End agent give them up, End agent even when its
process ends as Cowork quits. An agent that another agent's Start displaced is
neither restored nor resumed into folders it no longer holds.
"""

from uuid import UUID, uuid4

import pytest

from cowork.coding.project_models import RepositoryResource
from cowork.factory.contract import (
    HOSTED_TAB_EXIT_PATH, HOSTED_TAB_PATH, HOSTED_TAB_RELAUNCH_PATH, HOSTED_TAB_REOPEN_PATH, HOSTED_TABS_RESTORABLE_PATH,
    LAUNCH_SEQ_HEADER, SESSION_END_PATH,
)
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event
from cowork.factory.events import SessionStarted, SessionStartedData
from cowork.factory.library import write_page
from cowork.factory.models import AskRow, FactoryHostedTab
from cowork.factory.worktree_ports import session_ports
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.models.project import Project
from tests.factory import test_start_box
from tests.factory.test_handoff_answers import _answer, _branch_start, _gate, _launch, _only_card, _set_state, _start_item
from tests.factory.test_launch_go import DESKTOP, HARNESS_VERSION, OWNER, START_HEADERS, WINDOW
from tests.factory.test_tray_reopen import add_note, send_notes
from tests.factory.tray_setup import FIRST
from tests.factory.test_start_box import PICK
from tests.factory.test_worktrees import make_repository

api = test_start_box.api
body = test_start_box.body

ROUTE = "/api/v1/factory/worktrees"
CONVERSATION = str(uuid4())


@pytest.fixture(autouse=True)
def signed_in(monkeypatch):
    """The relaunch routes act for the signed-in account."""
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)


@pytest.fixture
def repository(body, factory_home, tmp_path, add_work_item_project_resources):
    """The work item's project: one repository and one development port."""
    add_work_item_project_resources(RepositoryResource(
        id="parser", name="parser", source_url="https://github.com/example/parser",
        local_path=str(make_repository(tmp_path, "parser")), default_branch="staging",
    ))
    with write_transaction(db_uri=factory_home.db_uri) as db:
        db.get(Project, UUID(body["project_id"])).code_environment = {"port_names": ["PORT"]}


async def _spawn(client, session_id, folders, *, seq=None):
    headers = {**DESKTOP, LAUNCH_SEQ_HEADER: str(seq)} if seq is not None else DESKTOP
    return await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=headers, json={
        "harness_session_id": CONVERSATION, "pid": 1234, "cwd": folders[0]["path"],
        "worktree": folders[0]["worktree_id"], "extra_dirs": [entry["path"] for entry in folders[1:]],
        "resume_effort": None, "permission_pick": None, "cowork_tools": "flags",
    })


async def _prepare(client, card, session_id, *, holder=None):
    prepared = await client.post(ROUTE, headers=WINDOW, json={
        "work_item_id": card.work_item_id, "flow_agent": card.proposal.flow_agent, "ask_id": card.ask_id,
        "opened_seq": card.opened_seq, "session_id": session_id, "expected_holder_session_id": holder, "env": {},
    })
    assert prepared.status_code == 200, prepared.text
    spawned = await _spawn(client, session_id, prepared.json()["worktrees"])
    assert spawned.status_code == 204, spawned.text
    return prepared.json()


async def _build(client, body, home):
    """A Build agent on a feature's branch, its process registered in the folders its go prepared."""
    item, _ = await _start_item(client, body, "feature")
    await _gate(client, item)
    card = _only_card(home)
    assert (await _branch_start(client, card, pick=PICK)).status_code == 200
    session_id = await _launch(client, card.ask_id, confirm=False)
    return item, session_id, await _prepare(client, card, session_id)


async def _exit(client, session_id, exit_code, *, quitting=False):
    posted = await client.post(HOSTED_TAB_EXIT_PATH.format(session_id=session_id), headers=DESKTOP,
                               json={"quitting": quitting, "exit_code": exit_code, "pid": 1234})
    assert posted.status_code == 204, posted.text


async def _relaunch(client, home, session_id, intent):
    with read_transaction(db_uri=home.db_uri) as db:
        seq = db.get(FactoryHostedTab, session_id).launch_seq
    return await client.post(HOSTED_TAB_RELAUNCH_PATH.format(session_id=session_id), headers={
        **DESKTOP, LAUNCH_SEQ_HEADER: str(seq),
    }, json={
        "intent": intent, "harness_version": HARNESS_VERSION, "telemetry": "cowork",
    })


async def _authorized(client, session_id) -> bool:
    return (await client.get(f"{ROUTE}/authority/{session_id}", headers=WINDOW)).json()["authorized"]


def _started(home, session_id) -> None:
    """Claude Code's SessionStart hook: the writer's process reached its harness."""
    with read_transaction(db_uri=home.db_uri) as db:
        tab = db.get(FactoryHostedTab, session_id)
        scope = {"user_id": tab.user_id, "project_id": tab.project_id, "work_item_id": tab.work_item_id}
    append_event(db_uri=home.db_uri, event=SessionStarted(
        **scope, session_id=session_id, harness="claude_code", harness_session_id=CONVERSATION, source="hook",
        data=SessionStartedData(cwd="/repo"),
    ))


def _ports(home, session_id) -> dict[str, int]:
    with read_transaction(db_uri=home.db_uri) as db:
        return session_ports(session=db, session_id=session_id)


@pytest.mark.parametrize("exit_code", [1, None])
async def test_a_writer_resumed_after_an_exit_alone_starts_in_its_folders_with_its_ports(
    api, body, factory_home, repository, exit_code,
):
    async with api as client:
        _, build, prepared = await _build(client, body, factory_home)
        assert set(prepared["ports"]) == {"PORT"}
        await _exit(client, build, exit_code)
        assert await _authorized(client, build)
        assert _ports(factory_home, build) == prepared["ports"]

        resumed = await _relaunch(client, factory_home, build, "resume")
        assert resumed.status_code == 200, resumed.text
        assert resumed.json()["ports"] == prepared["ports"]
        spawned = await _spawn(client, build, prepared["worktrees"], seq=resumed.json()["launch_seq"])
        assert spawned.status_code == 204, spawned.text


@pytest.mark.parametrize(("ending", "quitting"), [("exit_0", False), ("end_agent", False), ("end_agent", True)])
async def test_a_writer_that_ended_gives_up_its_folders_and_ports(
    api, body, factory_home, repository, ending, quitting,
):
    async with api as client:
        _, build, _ = await _build(client, body, factory_home)
        _started(factory_home, build)
        if ending == "end_agent":
            assert (await client.post(SESSION_END_PATH.format(session_id=build), headers=DESKTOP)).status_code == 204
        await _exit(client, build, 0 if ending == "exit_0" else 129, quitting=quitting)
        assert not await _authorized(client, build)
        assert _ports(factory_home, build) == {}


async def test_a_writer_that_exits_0_before_its_harness_started_keeps_its_folders_and_ports(
    api, body, factory_home, repository,
):
    """Its process ended before any start, as at a declined trust prompt, so it reads Failed and its Resume starts
    in the same folders with the same ports (``hosted_tabs._reached_harness``)."""
    async with api as client:
        _, build, prepared = await _build(client, body, factory_home)
        await _exit(client, build, 0)
        assert await _authorized(client, build)
        assert _ports(factory_home, build) == prepared["ports"]


async def test_a_writer_another_start_displaced_is_neither_restored_nor_resumed(api, body, factory_home, repository):
    async with api as client:
        item, build, _ = await _build(client, body, factory_home)
        await _gate(client, item, "sign_off")
        assert (await _answer(client, _only_card(factory_home), "sign_off")).status_code == 200
        await _gate(client, item)
        review_card = _only_card(factory_home)
        assert review_card.proposal.flow_agent == "review"
        # Cowork crashed under Build mid-turn, and Review's Start took the folder.
        _set_state(factory_home, build, "interrupted")
        assert (await _answer(client, review_card, "start", pick=PICK)).status_code == 200
        review = await _launch(client, review_card.ask_id, confirm=False)
        await _prepare(client, review_card, review, holder=build)
        assert not await _authorized(client, build)

        assert build not in [tab["session_id"] for tab in (await client.get(
            HOSTED_TABS_RESTORABLE_PATH, headers=DESKTOP)).json()["tabs"]]
        refused = await _relaunch(client, factory_home, build, "restore")
        assert (refused.status_code, refused.json()) == (409, {"detail": "branch_not_held"})

        # Build's process exits alone later, and its Resume is refused the same way.
        await _exit(client, build, 1)
        refused = await _relaunch(client, factory_home, build, "resume")
        assert (refused.status_code, refused.json()) == (409, {"detail": "branch_not_held"})


async def test_an_ended_build_reopened_with_a_tray_send_takes_its_folders_and_ports_back(
    api, body, factory_home, repository,
):
    """End agent released Build's folders and ports, so a plain reopen finds no branch to start in. The tray's
    reopen, on the go its send's Reopen recorded, takes them back first, as Resume's reacquire does."""
    async with api as client:
        item, build, prepared = await _build(client, body, factory_home)
        _started(factory_home, build)
        assert (await client.post(SESSION_END_PATH.format(session_id=build), headers=DESKTOP)).status_code == 204
        await _exit(client, build, 129)
        assert not await _authorized(client, build)
        refused = await _relaunch(client, factory_home, build, "reopen")
        assert (refused.status_code, refused.json()) == (409, {"detail": "branch_not_held"})

        with read_transaction(db_uri=factory_home.db_uri) as db:
            tab = db.get(FactoryHostedTab, build)
            project_id, seq = tab.project_id, tab.launch_seq
        page = write_page(
            db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=project_id, session_id=build,
            flow_agent="build", harness="claude_code", work_item_id=item, kind="findings", title="Clock test",
            markdown=FIRST, base_version=None,
        )
        note = await add_note(client=client, page_id=page.page_id)
        answer = (await send_notes(client=client, page_id=page.page_id, notes=[note])).json()
        assert answer["delivered"] == "proposed"
        ask_id = answer["reopen"]["ask_id"]
        with read_transaction(db_uri=factory_home.db_uri) as db:
            opened_seq = db.get(AskRow, ask_id).opened_seq
        reopen = {"send_id": answer["send_id"], "harness_version": HARNESS_VERSION, "telemetry": "cowork"}
        reopen_path, reopen_headers = HOSTED_TAB_REOPEN_PATH.format(session_id=build), {
            **DESKTOP, LAUNCH_SEQ_HEADER: str(seq),
        }
        # Before the user's Reopen, the reopen takes nothing back and names the missing go.
        early = await client.post(reopen_path, headers=reopen_headers, json=reopen)
        assert (early.status_code, early.json()) == (409, {"detail": "reopen_unavailable"})
        assert not await _authorized(client, build)
        go = await client.post(f"/api/v1/factory/asks/{ask_id}/answer", headers=START_HEADERS,
                               json={"decision": "reopen", "opened_seq": opened_seq})
        assert go.status_code == 200, go.text
        reopened = await client.post(reopen_path, headers=reopen_headers, json=reopen)
        assert reopened.status_code == 200, reopened.text
        launch = reopened.json()["launch"]
        assert launch["cwd"] == prepared["worktrees"][0]["path"]
        assert await _authorized(client, build)
        assert set(_ports(factory_home, build)) == {"PORT"}
        assert launch["ports"] == _ports(factory_home, build)
