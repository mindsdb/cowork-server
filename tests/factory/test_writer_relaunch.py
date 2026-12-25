"""A code-writing agent's relaunch through the real app.

An agent whose process ends alone keeps its branch folders and the ports its
go reserved, so its Resume starts in those folders with those ports. Exit 0
after the harness started and End agent give them up, End agent even when its
process ends as Cowork quits. An agent that another agent's Start displaced is
neither restored nor resumed into folders it no longer holds. A tray send's
reopen takes an ended writer's folders back on that send's go, and gives them
back when it then launches nothing.
"""

import logging
from uuid import UUID, uuid4

import pytest

from cowork.coding.project_models import RepositoryResource
from cowork.coding.skill_layers import SkillUnavailable
from cowork.factory import branch_worktrees, launch_routes, launches, tray
from cowork.factory import events as ev
from cowork.factory import relaunch as relaunch_module
from cowork.factory.contract import (
    ERROR_CODE_HEADER, FACTORY_LIBRARY_THREAD_PATH, FACTORY_TRAY_COORDINATOR_PATH, FACTORY_TRAY_REOPEN_PATH, FACTORY_TRAY_RESOLVE_PATH,
    FACTORY_TRAY_SENDS_PATH, FACTORY_TRAY_TAKE_BACK_PATH, FACTORY_WORK_ITEMS_PATH,
    HOSTED_TAB_EXIT_PATH, HOSTED_TAB_PATH, HOSTED_TAB_RELAUNCH_PATH, HOSTED_TAB_REOPEN_PATH, HOSTED_TABS_RESTORABLE_PATH,
    LAUNCH_SEQ_HEADER, SESSION_END_PATH,
)
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.events import SessionStarted, SessionStartedData
from cowork.factory.library import get_page, write_page
from cowork.factory.models import AskRow, FactoryHostedTab, FactorySessionRow, FactoryWorkItemRow, LibraryTraySendRow
from cowork.factory.project_extra_folders import ExtraFolderUnavailable
from cowork.factory.tray_reopen import ReopenRefused, take_branch_back
from cowork.factory.worktree_ports import session_ports
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.models.project import Project
from tests.factory import test_start_box
from tests.factory.test_handoff_answers import _answer, _branch_start, _gate, _launch, _only_card, _set_state, _start_item
from tests.factory.test_handoff_engine_roles import PICK as ENGINE_PICK, prepare as prepare_engine, start_engine
from tests.factory.test_launch_go import DESKTOP, HARNESS_VERSION, OWNER, START_HEADERS, WINDOW
from tests.factory.test_tray_native_reopen import code  # noqa: F401
from tests.factory.test_tray_reopen import TRAY, add_note, send_notes
from tests.factory.tray_setup import FIRST, set_state, spawn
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
    in the same folders with the same ports (``session_launches.reached_harness``)."""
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
    api, body, factory_home, repository, monkeypatch,
):
    """End agent released Build's folders and ports, so a plain reopen finds no branch to start in. The tray's
    reopen, on the go its send's Reopen recorded, takes them back first, as Resume's reacquire does, and keeps them
    once it recorded its launch."""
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
        give_backs = _give_backs(monkeypatch)
        reopened = await client.post(reopen_path, headers=reopen_headers, json=reopen)
        assert reopened.status_code == 200, reopened.text
        launch = reopened.json()["launch"]
        assert launch["cwd"] == prepared["worktrees"][0]["path"]
        assert await _authorized(client, build)
        assert set(_ports(factory_home, build)) == {"PORT"}
        assert launch["ports"] == _ports(factory_home, build)
        assert give_backs == []


def _give_backs(monkeypatch) -> list[str]:
    """The writers whose folders a reopen then tries to give back, which waits on the branch's lock. A reopen that
    recorded its launch keeps its folders, so it never tries, and its answer never waits on that lock."""
    tried: list[str] = []
    give_back = tray.give_branch_back

    def recorded(**arguments) -> None:
        tried.append(arguments["session_id"])
        give_back(**arguments)

    monkeypatch.setattr(relaunch_module, "give_branch_back", recorded)
    monkeypatch.setattr(tray, "give_branch_back", recorded)
    return tried


def _build_page(home, *, item: str, build: str, harness: str = "claude_code") -> str:
    """Build's findings page; its id."""
    with read_transaction(db_uri=home.db_uri) as db:
        project_id = db.get(FactorySessionRow, build).project_id
    return write_page(
        db_uri=home.db_uri, owner_user_id=OWNER, project_id=project_id, session_id=build, flow_agent="build",
        harness=harness, work_item_id=item, kind="findings", title="Clock test", markdown=FIRST, base_version=None,
    ).page_id


async def _send_from(client, page_id: str) -> dict:
    """A send of a new note on the page, which waits Proposed on the go to reopen the page's ended writer."""
    note = await add_note(client=client, page_id=page_id)
    answer = (await send_notes(client=client, page_id=page_id, notes=[note])).json()
    assert answer["delivered"] == "proposed", answer
    return answer


async def _proposed_send(client, home, *, item: str, build: str, harness: str = "claude_code") -> dict:
    """A send of a note on Build's findings page, which waits Proposed on the go to reopen the ended Build."""
    return await _send_from(client, _build_page(home, item=item, build=build, harness=harness))


async def _end_build(client, home, build: str) -> None:
    _started(home, build)
    assert (await client.post(SESSION_END_PATH.format(session_id=build), headers=DESKTOP)).status_code == 204
    await _exit(client, build, 129)
    assert not await _authorized(client, build)


async def _listed_reopen(client, send_id: str) -> dict:
    listed = await client.get(FACTORY_TRAY_SENDS_PATH, params={"open": True}, headers=TRAY)
    assert listed.status_code == 200, listed.text
    (row,) = [row for row in listed.json()["sends"] if row["send_id"] == send_id]
    return row["reopen"]


def _launch_count(home) -> int:
    return sum(row.kind == "session.launching" for row in events_after(db_uri=home.db_uri, after=0))


def _go_state(home, ask_id: str) -> tuple:
    with read_transaction(db_uri=home.db_uri) as db:
        ask = db.get(AskRow, ask_id)
    return ask.state, ask.go_recorded_at, ask.go_used_at


async def _post_go(client, home, *, ask_id: str):
    """The user's Reopen on the send's Sent row, at the opening it showed."""
    with read_transaction(db_uri=home.db_uri) as db:
        opened_seq = db.get(AskRow, ask_id).opened_seq
    return await client.post(f"/api/v1/factory/asks/{ask_id}/answer", headers=START_HEADERS,
                             json={"decision": "reopen", "opened_seq": opened_seq})


async def _go_moves_on(client, home, *, ask_id: str) -> None:
    """The user's Reopen is refused with ``moved_on`` and changes nothing: an open go stays unrecorded, and a
    recorded one stays unused."""
    before, launched = _go_state(home, ask_id), _launch_count(home)
    go = await _post_go(client, home, ask_id=ask_id)
    assert (go.status_code, go.json()) == (409, {"reason": "moved_on"})
    assert _go_state(home, ask_id) == before
    assert before[2] is None
    assert _launch_count(home) == launched


async def test_an_ended_builds_send_offers_no_reopen_once_a_successor_holds_its_branch(
    api, body, factory_home, repository,
):
    """Review's Start took the branch End agent released, so the take-back would stop Review: the send names Review
    instead of offering a Reopen that would answer ``branch_not_held``."""
    async with api as client:
        item, build, _ = await _build(client, body, factory_home)
        await _gate(client, item, "sign_off")
        assert (await _answer(client, _only_card(factory_home), "sign_off")).status_code == 200
        await _end_build(client, factory_home, build)
        answer = await _proposed_send(client, factory_home, item=item, build=build)
        assert (answer["reopen"]["off"], answer["reopen"]["held_by"]) == (None, None)

        # Start on the card Build's end opened proposes Review, whose Start takes the branch Build released.
        assert (await _answer(client, _only_card(factory_home), "start")).status_code == 200
        review_card = _only_card(factory_home)
        assert review_card.proposal.flow_agent == "review"
        assert (await _answer(client, review_card, "start", pick=PICK)).status_code == 200
        review = await _launch(client, review_card.ask_id, confirm=False)
        await _prepare(client, review_card, review)
        with read_transaction(db_uri=factory_home.db_uri) as db:
            review_name = db.get(FactorySessionRow, review).projection["name"]
        reopen = await _listed_reopen(client, answer["send_id"])
        assert (reopen["off"], reopen["held_by"]) == ("branch_held", review_name)
        await _go_moves_on(client, factory_home, ask_id=answer["reopen"]["ask_id"])


async def test_an_ended_builds_send_offers_no_reopen_once_its_released_folder_is_removed(
    api, body, factory_home, repository,
):
    async with api as client:
        item, build, prepared = await _build(client, body, factory_home)
        await _end_build(client, factory_home, build)
        answer = await _proposed_send(client, factory_home, item=item, build=build)
        removed = await client.delete(f"{ROUTE}/{prepared['worktrees'][0]['worktree_id']}", headers=WINDOW)
        assert (removed.status_code, removed.json()) == (200, {"removed": True})
        reopen = await _listed_reopen(client, answer["send_id"])
        assert (reopen["off"], reopen["held_by"]) == ("branch_folder_removed", None)
        await _go_moves_on(client, factory_home, ask_id=answer["reopen"]["ask_id"])


async def _close(client, home, item: str, action: str) -> None:
    """The user's Done or Drop of the work item, confirmed when the close asks for it."""
    path = f"{FACTORY_WORK_ITEMS_PATH}/{item}/{action}"
    checked = await client.post(path, headers=START_HEADERS, json={})
    assert checked.status_code == 200, checked.text
    if checked.json()["needs_confirm"]:
        confirmed = await client.post(path, headers=START_HEADERS, json={
            "confirm": True, "confirmation_token": checked.json()["confirmation_token"],
        })
        assert confirmed.status_code == 200, confirmed.text
    with read_transaction(db_uri=home.db_uri) as db:
        assert db.get(FactoryWorkItemRow, item).state == {"done": "done", "drop": "dropped"}[action]


@pytest.mark.parametrize(("action", "sent_before", "go_before"), [
    ("done", False, False), ("drop", True, False), ("done", True, True),
], ids=["done-send-after", "drop-send-before", "done-go-before"])
async def test_an_ended_builds_send_offers_no_reopen_on_a_closed_work_item(
    api, body, factory_home, repository, action, sent_before, go_before,
):
    """Its folders can't come back on a closed item, so its Reopen would answer ``branch_not_held``. A Reopen
    repeated on a go recorded before the close moves on too, and leaves that go unused."""
    async with api as client:
        item, build, _ = await _build(client, body, factory_home)
        await _end_build(client, factory_home, build)
        answer = await _proposed_send(client, factory_home, item=item, build=build) if sent_before else None
        if go_before:
            recorded = await _post_go(client, factory_home, ask_id=answer["reopen"]["ask_id"])
            assert recorded.status_code == 200, recorded.text
        await _close(client, factory_home, item, action)
        if answer is None:
            answer = await _proposed_send(client, factory_home, item=item, build=build)
            assert answer["reopen"]["off"] == "work_item_closed"
        reopen = await _listed_reopen(client, answer["send_id"])
        assert (reopen["off"], reopen["go"]) == ("work_item_closed", "recorded" if go_before else "open")
        await _go_moves_on(client, factory_home, ask_id=answer["reopen"]["ask_id"])


async def _reopen(client, home, build: str, send_id: str, *, notes=()):
    """Desktop main's reopen of Build with the send's notes, on Build's newest launch."""
    with read_transaction(db_uri=home.db_uri) as db:
        seq = db.get(FactoryHostedTab, build).launch_seq
    return await client.post(HOSTED_TAB_REOPEN_PATH.format(session_id=build), headers={
        **DESKTOP, LAUNCH_SEQ_HEADER: str(seq),
    }, json={"send_id": send_id, "harness_version": HARNESS_VERSION, "telemetry": "cowork", "notes": list(notes)})


async def _composer_send(client, send_id: str, *, notes=()):
    """The user's Send from the Chat composer that holds the Proposed send's notes."""
    return await client.post(FACTORY_TRAY_REOPEN_PATH.replace("{send_id}", send_id), headers=TRAY,
                             json={"attempt_id": "ra_" + uuid4().hex, "notes": list(notes)})


def _send_state(home, send_id: str) -> tuple[str, str | None]:
    with read_transaction(db_uri=home.db_uri) as db:
        send = db.get(LibraryTraySendRow, send_id)
    return send.state, send.reason


def _given_back(home, session_id: str) -> bool:
    """Whether the writer's branch folders and ports are free: it has no branch authority, no agent holds its
    trees, and it holds no port."""
    with read_transaction(db_uri=home.db_uri) as db:
        leases = branch_worktrees.branch_leases(session=db, session_id=session_id)
        return (bool(leases) and not branch_worktrees.has_branch_authority(session=db, session_id=session_id)
                and all(entry.tree.holder_session_id is None for entry in leases)
                and not session_ports(session=db, session_id=session_id))


async def _review_after_the_end(client, home) -> str:
    """Start on the card Build's end opened, after its sign-off, proposes Review, whose Start takes the branch Build
    released; Review's session."""
    assert (await _answer(client, _only_card(home), "start")).status_code == 200
    return await _review_takes_the_branch(client, home)


async def _review_takes_the_branch(client, home, *, holder: str | None = None) -> str:
    """Review's Start on its card takes the branch from ``holder``, or from no one; Review's session."""
    review_card = _only_card(home)
    assert review_card.proposal.flow_agent == "review"
    assert (await _answer(client, review_card, "start", pick=PICK)).status_code == 200
    review = await _launch(client, review_card.ask_id, confirm=False)
    await _prepare(client, review_card, review, holder=holder)
    assert await _authorized(client, review)
    return review


def _coordinator(home, project_id: str) -> None:
    """The project's coordinator, idle in its tab, which a send moved to it reaches."""
    coordinator = str(uuid4())
    seq = append_event(db_uri=home.db_uri, event=ev.SessionLaunching(
        user_id=OWNER, project_id=project_id, session_id=coordinator, harness="claude_code", source="launcher",
        data=ev.SessionLaunchingData(name="coord-alpha", mode="manual", flow_agent="coordinator",
                                     launch_mode="own_login"),
    )).row.seq
    spawn(db_uri=home.db_uri, session_id=coordinator, expected_seq=seq)
    set_state(db_uri=home.db_uri, state="idle", session_id=coordinator)


class _Clock:
    """The relaunch module's ``time``, whose ``monotonic`` the test moves."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now


def _extra_folder_missing(monkeypatch) -> None:
    def missing(**_):
        raise ExtraFolderUnavailable(folder="/gone/shared")

    monkeypatch.setattr(relaunch_module, "launch_extra_folders", missing)


def _skill_unavailable(monkeypatch) -> None:
    def unavailable(**_):
        raise SkillUnavailable(name="build", layer="yours")

    monkeypatch.setattr(relaunch_module, "relaunch_plugin_skills", unavailable)


def _slow_take_back(monkeypatch) -> None:
    """The take-back waits on the branch's lock past the relaunch's budget."""
    clock, take_back = _Clock(), relaunch_module.take_branch_back

    def slow(**arguments):
        took = take_back(**arguments)
        clock.now += relaunch_module.GO_CHECK_BUDGET_SECONDS + 1
        return took

    monkeypatch.setattr(relaunch_module, "time", clock)
    monkeypatch.setattr(relaunch_module, "take_branch_back", slow)


@pytest.mark.parametrize(("refuse", "expected"), [
    (_extra_folder_missing, (409, {"detail": "extra_folder_unavailable"})),
    (_skill_unavailable, (409, {"detail": "skill_unavailable"})),
    (_slow_take_back, (503, {"detail": "relaunch_late"})),
], ids=["extra-folder-missing", "skill-unavailable", "relaunch-late"])
async def test_a_reopen_refused_after_its_take_back_gives_the_branch_back(
    api, body, factory_home, repository, monkeypatch, refuse, expected,
):
    """The reopen took the ended Build's folders back, then its relaunch refused and recorded no launch. The go
    stays unused and the send Proposed, the folders and ports go back, and once the user sends the notes to the
    coordinator, the next agent's Start takes the branch. The relaunch's budget counts from before the take-back,
    so a slow take-back answers ``relaunch_late``."""
    async with api as client:
        item, build, _ = await _build(client, body, factory_home)
        await _gate(client, item, "sign_off")
        assert (await _answer(client, _only_card(factory_home), "sign_off")).status_code == 200
        await _end_build(client, factory_home, build)
        answer = await _proposed_send(client, factory_home, item=item, build=build)
        ask_id = answer["reopen"]["ask_id"]
        assert (await _post_go(client, factory_home, ask_id=ask_id)).status_code == 200
        refuse(monkeypatch)
        launched = _launch_count(factory_home)
        refused = await _reopen(client, factory_home, build, answer["send_id"])
        assert (refused.status_code, refused.json()) == expected
        assert _go_state(factory_home, ask_id)[2] is None
        assert _send_state(factory_home, answer["send_id"]) == ("proposed", None)
        assert _launch_count(factory_home) == launched
        assert _given_back(factory_home, build)

        with read_transaction(db_uri=factory_home.db_uri) as db:
            project_id = db.get(FactorySessionRow, build).project_id
        _coordinator(factory_home, project_id)
        moved = await client.post(FACTORY_TRAY_COORDINATOR_PATH.replace("{send_id}", answer["send_id"]),
                                  json={"attempt_id": "ra_" + uuid4().hex}, headers=TRAY)
        assert moved.status_code == 200, moved.text
        assert _given_back(factory_home, build)
        await _review_after_the_end(client, factory_home)


@pytest.mark.parametrize("path", [
    FACTORY_TRAY_RESOLVE_PATH, FACTORY_TRAY_TAKE_BACK_PATH, FACTORY_TRAY_COORDINATOR_PATH, FACTORY_LIBRARY_THREAD_PATH,
], ids=["resolve", "back-to-tray", "coordinator", "resolve-thread"])
async def test_a_send_that_leaves_proposed_with_its_go_gives_back_the_branch_a_failed_give_back_left(
    api, body, factory_home, repository, monkeypatch, caplog, path,
):
    """The refused reopen's give-back failed, which it logs, and the refusal still answers. Resolve, Back to tray or
    Send to the coordinator on the send, whose go is recorded, then gives the folders back."""
    async with api as client:
        item, build, _ = await _build(client, body, factory_home)
        await _end_build(client, factory_home, build)
        page_id = _build_page(factory_home, item=item, build=build)
        answer = await _send_from(client, page_id)
        assert (await _post_go(client, factory_home, ask_id=answer["reopen"]["ask_id"])).status_code == 200
        _skill_unavailable(monkeypatch)
        release = branch_worktrees.release_in_transaction

        def failing(**_):
            raise OSError("The disk is full")

        monkeypatch.setattr(branch_worktrees, "release_in_transaction", failing)
        with caplog.at_level(logging.WARNING):
            refused = await _reopen(client, factory_home, build, answer["send_id"])
        assert (refused.status_code, refused.json()) == (409, {"detail": "skill_unavailable"})
        assert [record.session_id for record in caplog.records
                if getattr(record, "event", None) == "factory_reopen_branch_not_given_back"] == [build]
        assert await _authorized(client, build)

        monkeypatch.setattr(branch_worktrees, "release_in_transaction", release)
        if path == FACTORY_TRAY_COORDINATOR_PATH:
            with read_transaction(db_uri=factory_home.db_uri) as db:
                project_id = db.get(FactorySessionRow, build).project_id
            _coordinator(factory_home, project_id)
            moved = await client.post(path.replace("{send_id}", answer["send_id"]),
                                      json={"attempt_id": "ra_" + uuid4().hex}, headers=TRAY)
        elif path == FACTORY_LIBRARY_THREAD_PATH:
            moved = await client.patch(path.format(page_id=page_id, thread_id=answer["send_id"]), headers=TRAY,
                                       json={"action": "resolve", "revision": 1, "version": get_page(
                                           db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=page_id,
                                       ).version})
        else:
            moved = await client.post(path.replace("{send_id}", answer["send_id"]), headers=TRAY)
        assert moved.status_code == 200, moved.text
        assert _given_back(factory_home, build)


async def test_a_reopen_whose_branch_another_start_holds_uses_no_go_and_leaves_the_holder(
    api, body, factory_home, repository,
):
    """The user's Reopen recorded the go, and Review's Start then took the branch Build's End released. Both
    reopen routes answer ``branch_not_held`` and change nothing: the go stays unused, the send Proposed, and
    Review keeps the branch in its state."""
    async with api as client:
        item, build, _ = await _build(client, body, factory_home)
        await _gate(client, item, "sign_off")
        assert (await _answer(client, _only_card(factory_home), "sign_off")).status_code == 200
        await _end_build(client, factory_home, build)
        answer = await _proposed_send(client, factory_home, item=item, build=build)
        ask_id = answer["reopen"]["ask_id"]
        assert (await _post_go(client, factory_home, ask_id=ask_id)).status_code == 200
        review = await _review_after_the_end(client, factory_home)
        with read_transaction(db_uri=factory_home.db_uri) as db:
            review_state = db.get(FactorySessionRow, review).projection["state"]
        launched = _launch_count(factory_home)

        hosted = await _reopen(client, factory_home, build, answer["send_id"])
        assert (hosted.status_code, hosted.json()) == (409, {"detail": "branch_not_held"})
        composer = await _composer_send(client, answer["send_id"])
        assert (composer.status_code, composer.json()["detail"]) == (409, "branch_not_held")
        with pytest.raises(ReopenRefused) as refused:
            take_branch_back(db_uri=factory_home.db_uri, owner=OWNER, session_id=build, send_id=answer["send_id"])
        assert refused.value.code == "branch_not_held"

        assert _go_state(factory_home, ask_id)[2] is None
        assert _send_state(factory_home, answer["send_id"]) == ("proposed", None)
        assert _launch_count(factory_home) == launched
        assert await _authorized(client, review)
        with read_transaction(db_uri=factory_home.db_uri) as db:
            assert db.get(FactorySessionRow, review).projection["state"] == review_state


@pytest.mark.parametrize("breaks", ["moved_checkout", "git_fails"])
async def test_a_reopen_whose_checkout_git_cant_read_answers_branch_not_held(
    api, body, factory_home, repository, tmp_path, monkeypatch, breaks,
):
    """The checkout Build's folder came from moved, or git fails, so its folders can't come back: both reopen
    routes refuse ``branch_not_held`` with the go unused."""
    async with api as client:
        item, build, _ = await _build(client, body, factory_home)
        await _end_build(client, factory_home, build)
        answer = await _proposed_send(client, factory_home, item=item, build=build)
        ask_id = answer["reopen"]["ask_id"]
        assert (await _post_go(client, factory_home, ask_id=ask_id)).status_code == 200
        if breaks == "moved_checkout":
            (tmp_path / "parser").rename(tmp_path / "parser-moved")
        else:
            def failing(**_):
                raise OSError("git could not run")

            monkeypatch.setattr(branch_worktrees, "verify_folder", failing)
        hosted = await _reopen(client, factory_home, build, answer["send_id"])
        assert (hosted.status_code, hosted.json()) == (409, {"detail": "branch_not_held"})
        composer = await _composer_send(client, answer["send_id"])
        assert (composer.status_code, composer.json()["detail"]) == (409, "branch_not_held")
        assert _go_state(factory_home, ask_id)[2] is None
        assert _send_state(factory_home, answer["send_id"]) == ("proposed", None)
        assert not await _authorized(client, build)


async def test_a_reopen_takes_the_branch_back_only_on_the_go_of_the_send_it_names(
    api, body, factory_home, repository,
):
    """Only the second send's go is recorded, so a reopen naming the first takes nothing back."""
    async with api as client:
        item, build, _ = await _build(client, body, factory_home)
        await _end_build(client, factory_home, build)
        page_id = _build_page(factory_home, item=item, build=build)
        first, second = await _send_from(client, page_id), await _send_from(client, page_id)
        assert (await _post_go(client, factory_home, ask_id=second["reopen"]["ask_id"])).status_code == 200
        assert not take_branch_back(db_uri=factory_home.db_uri, owner=OWNER, session_id=build,
                                    send_id=first["send_id"])
        assert not await _authorized(client, build)
        refused = await _reopen(client, factory_home, build, first["send_id"])
        assert (refused.status_code, refused.json()) == (409, {"detail": "reopen_unavailable"})
        assert not await _authorized(client, build)
        assert take_branch_back(db_uri=factory_home.db_uri, owner=OWNER, session_id=build, send_id=second["send_id"])
        assert await _authorized(client, build)


async def test_a_reopen_of_a_writer_that_runs_again_and_lost_its_branch_takes_the_send_as_a_retry(
    api, body, factory_home, repository,
):
    """The first send's reopen brought Build back, and Review's Start then took the branch from the idle Build,
    which stopped. The second send's reopen takes nothing back: desktop main's reopen answers ``not_reopenable``
    with the go unused, and the composer's route it falls back to takes the send as a Retry to the stopped Build."""
    async with api as client:
        item, build, prepared = await _build(client, body, factory_home)
        await _end_build(client, factory_home, build)
        page_id = _build_page(factory_home, item=item, build=build)
        first, second = await _send_from(client, page_id), await _send_from(client, page_id)
        for answer in (first, second):
            assert (await _post_go(client, factory_home, ask_id=answer["reopen"]["ask_id"])).status_code == 200
        reopened = await _reopen(client, factory_home, build, first["send_id"])
        assert reopened.status_code == 200, reopened.text
        spawned = await _spawn(client, build, prepared["worktrees"], seq=reopened.json()["launch"]["launch_seq"])
        assert spawned.status_code == 204, spawned.text
        _started(factory_home, build)
        await _gate(client, item, "sign_off")
        assert (await _answer(client, _only_card(factory_home), "sign_off")).status_code == 200
        await _gate(client, item)
        _set_state(factory_home, build, "idle")
        review = await _review_takes_the_branch(client, factory_home, holder=build)
        with read_transaction(db_uri=factory_home.db_uri) as db:
            assert db.get(FactorySessionRow, build).projection["state"] == "stopped"
        launched = _launch_count(factory_home)

        # The handoff to Review added a change-log entry. The reader re-resolves the selected Build passage.
        head = get_page(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=page_id)
        with read_transaction(db_uri=factory_home.db_uri) as db:
            ((link, note),) = tray._carried_notes(session=db, send_id=second["send_id"])
            resolved = [{"note_id": link.note_id, "resolved_version": head.version,
                         "line": head.body_markdown.splitlines().index(note.anchor["quote"]) + 1}]
        refused = await _reopen(client, factory_home, build, second["send_id"], notes=resolved)
        assert (refused.status_code, refused.json()) == (409, {"detail": "not_reopenable"})
        assert _go_state(factory_home, second["reopen"]["ask_id"])[2] is None
        assert _launch_count(factory_home) == launched
        assert await _authorized(client, review)
        retried = await _composer_send(client, second["send_id"], notes=resolved)
        assert retried.status_code == 200, retried.text
        assert (retried.json()["delivered"], retried.json()["reason"]) == ("queued", "stopped")
        assert _launch_count(factory_home) == launched


async def _engine_build(client, body, home, monkeypatch) -> tuple[str, str]:
    """A Codex · MindsHub Build on a feature's branch, launched from its go in the folders the go prepared, as
    desktop does, then ended with End agent, which releases its folders and ports. Code mode's task creation binds
    the go, and no engine runs (``test_auto_mode._created_engine_task``); the item and Build's session."""
    # test_auto_mode imports this module through test_anton_launch, so it is imported here.
    from tests.factory.test_auto_mode import _created_engine_task

    monkeypatch.setattr(launch_routes, "engine_task_creator", lambda *, db_uri: _created_engine_task)
    item, _ = await _start_item(client, body, "feature")
    await _gate(client, item)
    card = _only_card(home)
    assert (await _branch_start(client, card, pick=ENGINE_PICK)).status_code == 200
    build = str(uuid4())
    prepared = await prepare_engine(client, card, build)
    assert prepared.status_code == 200, prepared.text
    started = await start_engine(client, card, build)
    assert started.status_code == 200, started.text
    assert await _authorized(client, build)
    assert (await client.post(SESSION_END_PATH.format(session_id=build), headers=DESKTOP)).status_code == 204
    assert not await _authorized(client, build)
    assert _ports(home, build) == {}
    return item, build


async def test_an_ended_engine_build_reopened_at_the_composers_send_takes_its_folders_and_ports_back(
    api, body, factory_home, repository, monkeypatch, code,
):
    async with api as client:
        item, build = await _engine_build(client, body, factory_home, monkeypatch)
        answer = await _proposed_send(client, factory_home, item=item, build=build, harness="codex_engine")
        assert (await _post_go(client, factory_home, ask_id=answer["reopen"]["ask_id"])).status_code == 200
        give_backs = _give_backs(monkeypatch)
        reopened = await _composer_send(client, answer["send_id"])
        assert reopened.status_code == 200, reopened.text
        assert await _authorized(client, build)
        assert set(_ports(factory_home, build)) == {"PORT"}
        assert give_backs == []


async def test_an_engine_build_reopen_refused_at_the_skill_pin_gives_the_branch_back(
    api, body, factory_home, repository, monkeypatch, code,
):
    async with api as client:
        item, build = await _engine_build(client, body, factory_home, monkeypatch)
        answer = await _proposed_send(client, factory_home, item=item, build=build, harness="codex_engine")
        ask_id = answer["reopen"]["ask_id"]
        assert (await _post_go(client, factory_home, ask_id=ask_id)).status_code == 200
        launched = _launch_count(factory_home)

        def unavailable(*, session, session_id, **_):
            assert session_id == build
            assert branch_worktrees.has_branch_authority(session=session, session_id=build)
            raise SkillUnavailable(name="build", layer="yours")

        monkeypatch.setattr(launches, "launch_plugin_skills", unavailable)
        refused = await _composer_send(client, answer["send_id"])
        assert (refused.status_code, refused.json()["detail"]) == (409, "skill_unavailable")
        assert _go_state(factory_home, ask_id)[2] is None
        assert _send_state(factory_home, answer["send_id"]) == ("proposed", None)
        assert _launch_count(factory_home) == launched
        assert _given_back(factory_home, build)
        assert code.turns == []


@pytest.mark.parametrize("after_pin", [False, True], ids=["before-take-back", "after-pin"])
async def test_an_engine_build_reopen_whose_passage_went_stale_gives_the_branch_back(
    api, body, factory_home, repository, monkeypatch, code, after_pin,
):
    """A stale passage returns the send before the writer takes its folders back. A change after the pin returns
    it in the launch write instead and releases both the folders and the unused skill snapshot."""
    async with api as client:
        item, build = await _engine_build(client, body, factory_home, monkeypatch)
        page_id = _build_page(factory_home, item=item, build=build, harness="codex_engine")
        answer = await _send_from(client, page_id)
        assert (await _post_go(client, factory_home, ask_id=answer["reopen"]["ask_id"])).status_code == 200
        with read_transaction(db_uri=factory_home.db_uri) as db:
            project_id = db.get(FactorySessionRow, build).project_id
        snapshot = launches.hosted_skill_runtime().snapshots / build

        def change_page():
            write_page(
                db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=project_id, session_id=build,
                flow_agent="build", harness="codex_engine", work_item_id=item, kind="findings", title="Clock test",
                markdown=FIRST + "\nA later line.\n", page_id=page_id, base_version=get_page(
                    db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=page_id,
                ).version,
            )

        if after_pin:
            pin = tray.pin_reopen_skills

            def pin_then_change(**arguments):
                digest = pin(**arguments)
                assert digest and snapshot.is_dir()
                with read_transaction(db_uri=factory_home.db_uri) as db:
                    assert branch_worktrees.has_branch_authority(session=db, session_id=build)
                change_page()
                return digest

            monkeypatch.setattr(tray, "pin_reopen_skills", pin_then_change)
        else:
            change_page()

            def unexpected(**_):
                pytest.fail("A stale send reached branch take-back or skill pinning")

            monkeypatch.setattr(tray, "take_branch_back", unexpected)
            monkeypatch.setattr(tray, "pin_reopen_skills", unexpected)

        launched = _launch_count(factory_home)
        stale = await _composer_send(client, answer["send_id"])
        assert (stale.status_code, stale.headers[ERROR_CODE_HEADER]) == (422, "stale_passage"), stale.text
        assert _send_state(factory_home, answer["send_id"]) == ("returned", "stale_passage")
        assert _go_state(factory_home, answer["reopen"]["ask_id"])[2] is None
        assert _launch_count(factory_home) == launched
        assert _given_back(factory_home, build)
        assert not snapshot.exists()
        assert code.turns == []
