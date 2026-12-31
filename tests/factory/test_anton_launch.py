"""An Anton go binds a real conversation and its prepared checkout before the first send."""

import asyncio
import os
import shutil
import threading
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from fastapi import HTTPException
from sqlmodel import Session, select

from cowork.coding.project_models import RepositoryResource
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.db.session import get_engine
from cowork.dev_setup import run_dev_setup
from cowork.factory import anton_events, anton_launch, launch_routes
from cowork.factory.anton_launch import AntonTooOld, AntonWorkspaceUnavailable, anton_turn_workspace, installed_anton_version
from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH, GO_CHECK_PATH, LAUNCH_FAILED_PATH, SESSION_END_PATH
from cowork.factory.handoff_answers import NextAgentRefused, NextAgentRequest, open_next_agent
from cowork.factory.input_contracts import TrayInput
from cowork.factory.launch_frame import FACTORY_SAFETY_RULES
from cowork.factory.launches import hosted_skill_runtime
from cowork.factory.library import store_library_folder
from cowork.factory.models import (
    AskRow, FactoryBranchLease, FactoryEventRow, FactoryLaunchCancellation, FactorySessionRecordRow, FactoryWorkItemRow,
    FactoryWorktree,
)
from cowork.factory.snapshot import read_factory_state
from cowork.factory.standards import STANDARDS_BEFORE_MEMORY_PRECEDENCE, STANDARDS_HEADING
from cowork.factory.work_item_contracts import CLOSED_WORK_ITEM_STATES
from cowork.factory.worktree_ports import session_ports
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.handlers.response_routing import DELEGATED_AGENTIC
from cowork.handlers.responses import ResponsesHandler, _start_turn
from cowork.harnesses.memory.registry import StandardSlot
from cowork.models.conversation import Conversation
from cowork.models.message import Message
from cowork.models.project import Project
from cowork.schemas.responses import ResponsesRequest
from cowork.services.conversations import ConversationService
from cowork.services.skills import SkillService
from cowork.streaming.buffer import FileStreamBuffer
from cowork.streaming.registry import RunRegistry, TurnLifecycle, mark_question_saved
from cowork.streaming.registry import registry as turns
from tests._fakes import PausedHarness, opens
from tests.factory import test_start_box
from tests.factory.test_anton_events import AntonTurnDriver
from tests.factory.test_engine_launch import _prepare
from tests.factory.test_handoff_answers import _answer, _branch_start, _gate, _only_card, _set_state, _start_item
from tests.factory.test_handoff_engine_roles import prepare
from tests.factory.test_launch_go import DESKTOP, OWNER, WINDOW, _your_start_work, check
from tests.factory import test_writer_relaunch
from tests.factory.test_standards import TEXTS, _expected, _headings, _save_all
from tests.factory.test_start_box import PICK, START
from tests.factory.test_worktrees import git, make_repository

repository = test_writer_relaunch.repository
api = test_start_box.api
body = test_start_box.body


@pytest.fixture(autouse=True)
def app_store(factory_home, empty_factory_database):
    # The real desktop boots both the public conversations and the Factory in this store.
    assert run_dev_setup() == factory_home.db_uri


@pytest.fixture
def starts(monkeypatch):
    monkeypatch.setattr(anton_launch, "installed_anton_version", lambda: "available")
    monkeypatch.setattr(launch_routes, "anton_package_version", lambda: "available")
    monkeypatch.setattr("cowork.harnesses.base.available_harness_ids", lambda: ["anton"])
    return {
        "harness": "anton",
        "model": "claude-sonnet-5-5",
        "effort": "medium",
        "ultracode": False,
    }


async def _opening(client, body, pick):
    response = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**body, "pick": pick})
    assert response.status_code == 201, response.text
    return response.json()


def _go(receipt, session_id):
    return {"ask_id": receipt["proposal_ask_id"], "session_id": session_id, "harness": "anton",
            "telemetry": "cowork", "harness_version": None}


async def _refused_send(*, db_uri, conversation_id) -> str:
    """The 409 detail a send to a Factory chat answers while the window's request is still being read, with
    nothing saved to the chat."""
    def read():
        with Session(get_engine(db_uri)) as db:
            ResponsesHandler()._read_turn_start(ScopedSession(db, LOCAL_SCOPE), request=ResponsesRequest(
                conversation=conversation_id, input="Next step", harness="anton", stream=True,
            ), has_disabled_connections=False)

    with Session(get_engine(db_uri)) as db:
        saved = len(db.exec(select(Message.id).where(Message.conversation_id == UUID(conversation_id))).all())
    with pytest.raises(HTTPException) as refused:
        await asyncio.to_thread(read)
    with Session(get_engine(db_uri)) as db:
        assert len(db.exec(select(Message.id).where(Message.conversation_id == UUID(conversation_id))).all()) == saved
    assert refused.value.status_code == 409
    return refused.value.detail


async def _first_event_cwd(*, db_uri, session_id):
    adapter = anton_events.AntonEvents(db_uri=db_uri)
    adapter.start()
    try:
        turn = AntonTurnDriver(adapter=adapter, conversation_id=session_id)
        turn.feed(frames=await turn.frames())
        turn.end()
        with read_transaction(db_uri=db_uri) as db:
            started = db.exec(select(FactoryEventRow).where(
                FactoryEventRow.session_id == session_id, FactoryEventRow.kind == "session.started",
            )).one()
            return started.data["cwd"]
    finally:
        adapter.close(timeout=5)


async def test_anton_binds_one_launch_before_sending_in_an_ordered_worktree(
    api, body, factory_home, starts, monkeypatch, tmp_path, add_work_item_project_resources,
):
    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    for name in ("first", "second"):
        repo = make_repository(tmp_path, name)
        add_work_item_project_resources(RepositoryResource(
            id=name, name=name, source_url=f"https://github.com/example/{name}", local_path=str(repo),
            default_branch="staging",
        ))
    db_uri = factory_home.db_uri
    session_id = str(uuid4())
    seen = []
    async with api as client:
        receipt = await _opening(client, body, starts)
        paths = await _prepare(client=client, receipt=receipt, session_id=session_id)

        async def send(*, turn, ui_locale):
            with Session(get_engine(db_uri)) as public:
                chat = public.get(Conversation, UUID(session_id))
                assert (chat.harness, chat.model, chat.reasoning_effort) == ("anton", turn.model, turn.reasoning_effort)
            with read_transaction(db_uri=db_uri) as db:
                record = db.get(FactorySessionRecordRow, session_id)
                assert (record.work_item_id, record.work_kind, record.started_by) == (receipt["id"], "small_fix", "user")
                launch = db.exec(select(FactoryEventRow).where(FactoryEventRow.kind == "session.launching",
                                                               FactoryEventRow.session_id == session_id)).one()
                assert (launch.harness_session_id, launch.source) == (turn.conversation, "launcher")
            with anton_turn_workspace(db_uri=db_uri, conversation_id=session_id, project_id=body["project_id"]) as ws:
                assert ws.folders == tuple(paths)
                assert FACTORY_SAFETY_RULES in turn.input
                assert str(paths[1]) in turn.input
                assert not ws.ports
            seen.append(turn)

        monkeypatch.setattr(launch_routes, "start_anton_turn", send)
        go = _go(receipt, session_id)
        launched = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=go)
        assert launched.status_code == 200, launched.text
        assert len(seen) == 1
        assert await _first_event_cwd(db_uri=db_uri, session_id=session_id) == str(paths[0])
        duplicate = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=go)
        assert (duplicate.status_code, duplicate.json()["detail"]) == (409, "go_used")
        late = await client.post(LAUNCH_FAILED_PATH.format(session_id=session_id), headers=DESKTOP,
                                 json={"reason": "go_check_unanswered", "ask_id": go["ask_id"]})
        assert late.status_code == 204
        assert len(seen) == 1
        with anton_turn_workspace(db_uri=db_uri, conversation_id=session_id, project_id=body["project_id"]) as ws:
            assert ws.folders[0] == paths[0]
        ended = await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP, json={})
        assert ended.status_code == 204
        with pytest.raises(AntonWorkspaceUnavailable), anton_turn_workspace(
            db_uri=db_uri, conversation_id=session_id, project_id=body["project_id"],
        ):
            pytest.fail("An ended Factory chat admitted a turn in its old checkout")
        with anton_turn_workspace(db_uri=db_uri, conversation_id=str(uuid4()), project_id=body["project_id"]) as ws:
            assert ws is None


async def test_anton_go_and_resumed_turn_use_the_approved_roles_original_helpers(api, body, factory_home, starts, monkeypatch):
    from cowork.db import session as db_session

    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    root = SkillService(LOCAL_SCOPE).root
    for name, metadata in {
        "small-fix": '  cowork.builtin: "small-fix"\n  cowork.agents: "start-work: custom-start"\n',
        "custom-start": '  cowork.requires: "helper"\n  cowork.steps: "design: Design (stop)"\n',
        "helper": '  cowork.requires: "nested-helper"\n',
        "nested-helper": '  cowork.requires: ""\n',
    }.items():
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {name}.\nmetadata:\n{metadata}---\nOriginal {name}.\n")
    monkeypatch.setattr(db_session.settings.database, "uri", factory_home.db_uri)
    monkeypatch.setattr(anton_events, "registered_anton_store", lambda: factory_home.db_uri)
    seen = []
    session_id = str(uuid4())
    turn_context = dict(db_uri=factory_home.db_uri, conversation_id=session_id, project_id=body["project_id"])

    async def send(*, turn, ui_locale):
        seen.append(turn)
        with anton_turn_workspace(**turn_context) as workspace:
            assert {"small-fix", "custom-start", "helper", "nested-helper"} <= dict(workspace.pinned_skills).keys()
            assert 'design ("Design", skill stop)' in turn.input
            # The frame lists the skill's stop after Factory's own, and never sends it to ask_user.
            assert turn.input.index("(sign_off): ") < turn.input.index("- Skill stops: design. ")
            assert "In a skill written for another tool, except at the skill stops above, an approval" in turn.input
            assert "Your job skill is custom-start." in turn.input

    monkeypatch.setattr(launch_routes, "start_anton_turn", send)
    async with api as client:
        receipt = await _opening(client, body, starts)
        # No approved split names this label, so the agent still owns its stage and keeps its skill's stops.
        with write_transaction(db_uri=factory_home.db_uri) as db:
            row = db.get(AskRow, receipt["proposal_ask_id"])
            row.proposal = {**row.proposal, "part_label": "api"}
            db.add(row)
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        answer = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt, session_id))
        assert answer.status_code == 200, answer.text
        assert len(seen) == 1 and "small-fix and custom-start" in answer.json()["start_line"]
        _set_state(factory_home, session_id, "idle")
        source = root / "nested-helper" / "SKILL.md"
        source.write_text("Edited after the go.\n")
        (root / "small-fix" / "SKILL.md").unlink()
        with anton_turn_workspace(**turn_context) as resumed:
            folders = dict(resumed.pinned_skills)
            pinned = folders["nested-helper"] / "SKILL.md"
            assert "custom-start" in folders and "start-work" not in folders
            assert pinned.read_text().endswith("Original nested-helper.\n")
        pinned.unlink()
        sent = await client.post("/api/v1/responses/", headers=WINDOW, json={
            "conversation": session_id, "input": "Next step", "harness": "anton", "stream": True,
        })
        assert (sent.status_code, sent.json().get("detail")) == (409, "skill_unavailable"), sent.text
        with read_transaction(db_uri=factory_home.db_uri) as db:
            assert db.exec(select(Message.id).where(Message.conversation_id == UUID(session_id))).all() == []
        ended = await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP, json={})
        assert ended.status_code == 204, ended.text
        assert not (hosted_skill_runtime().snapshots / session_id).exists()


@pytest.mark.parametrize(("child", "reason"), [("absent-helper", "skill_missing"), ("start-work", "skill_cycle")])
async def test_anton_go_rechecks_the_graph_before_spending_the_approval(api, body, factory_home, starts, monkeypatch, child, reason):
    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    session_id = str(uuid4())
    dispatched = []

    async def send(*, turn, ui_locale):
        dispatched.append(turn)

    monkeypatch.setattr(launch_routes, "start_anton_turn", send)
    async with api as client:
        receipt = await _opening(client, body, starts)
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        go = _go(receipt, session_id)
        folder = _your_start_work(metadata=f'  cowork.requires: "{child}"\n')
        refused = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=go)
        assert (refused.status_code, refused.json().get("detail")) == (409, reason), refused.text
        assert not dispatched and not (hosted_skill_runtime().snapshots / session_id).exists()
        with read_transaction(db_uri=factory_home.db_uri) as db:
            assert db.get(Conversation, UUID(session_id)) is None
            assert db.get(FactorySessionRecordRow, session_id) is None
            assert db.get_one(AskRow, go["ask_id"]).go_used_at is None
        path = folder / "SKILL.md"
        path.write_text(path.read_text().replace(f'cowork.requires: "{child}"', 'cowork.requires: ""'))
        retried = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=go)
        assert retried.status_code == 200, retried.text
        assert len(dispatched) == 1


@pytest.mark.parametrize(("change", "answer"), [
    ({"title": "Export drops empty rows"}, (200, None)), ({"priority": 1}, (409, "go_changed")),
])
async def test_a_title_that_lands_during_the_go_check_refuses_no_start(
    api, body, factory_home, starts, monkeypatch, change, answer,
):
    """A source's title can fill in at any time. Any other change of the work item still refuses the go."""
    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    session_id = str(uuid4())
    check = anton_launch._workspace

    async def send(*, turn, ui_locale):
        pass

    def write(work_item_id):
        with write_transaction(db_uri=factory_home.db_uri) as db:
            row = db.get_one(FactoryWorkItemRow, work_item_id)
            for name, value in change.items():
                setattr(row, name, value)
            row.updated_at = datetime.now(UTC)

    def changed_during_the_check(*, item, **kwargs):
        writer = threading.Thread(target=write, args=(item.id,))
        writer.start()
        writer.join(5)
        assert not writer.is_alive()
        return check(item=item, **kwargs)

    monkeypatch.setattr(launch_routes, "start_anton_turn", send)
    monkeypatch.setattr(anton_launch, "_workspace", changed_during_the_check)
    async with api as client:
        receipt = await _opening(client, body, starts)
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        response = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt, session_id))
    assert (response.status_code, response.json().get("detail")) == answer, response.text


@pytest.mark.parametrize("failure", ["old_anton", "dispatch", "missing_checkout"])
async def test_an_unsuccessful_start_creates_no_orphan_chat(
    api, body, factory_home, starts, monkeypatch, failure,
):
    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    session_id = str(uuid4())
    dispatched = []

    def installed():
        raise AntonTooOld(problem="too_old", installed="2.1")

    async def refuse(*, turn, ui_locale):
        dispatched.append(turn)
        raise RuntimeError("Failed first send")

    monkeypatch.setattr(launch_routes, "start_anton_turn", refuse)
    async with api as client:
        receipt = await _opening(client, body, starts)
        if failure != "missing_checkout":
            await _prepare(client=client, receipt=receipt, session_id=session_id)
        if failure == "old_anton":
            monkeypatch.setattr(anton_launch, "installed_anton_version", installed)
        response = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt, session_id))
        assert response.status_code == 409, response.text
        expected = {"old_anton": "anton_too_old", "dispatch": "anton_start_failed",
                    "missing_checkout": "anton_worktree_not_ready"}
        assert response.json()["detail"] == expected[failure]
        if failure == "old_anton":
            assert response.headers[anton_launch.ANTON_INSTALLED_HEADER] == "2.1"
            assert response.headers[anton_launch.ANTON_REQUIRED_HEADER] == anton_launch.ANTON_REQUIRED_VERSION
            assert response.headers[anton_launch.ANTON_PROBLEM_HEADER] == "too_old"
        assert len(dispatched) == int(failure == "dispatch")
        assert not (hosted_skill_runtime().snapshots / session_id).exists()
        with read_transaction(db_uri=factory_home.db_uri) as db:
            assert db.get(Conversation, UUID(session_id)) is None
            assert (db.get(FactorySessionRecordRow, session_id) is not None) == (failure == "dispatch")


@pytest.mark.parametrize(("installed", "problem"), [(None, "not_installed"), ("2.26.12.10.1rc4", "too_old")])
async def test_a_missing_or_old_anton_refuses_the_go_before_it_waits_for_the_warm_up(
    api, body, factory_home, starts, monkeypatch, installed, problem,
):
    from importlib.metadata import PackageNotFoundError

    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    session_id = str(uuid4())
    warmed = []

    def package_version(_name):
        if installed is None:
            raise PackageNotFoundError("anton-agent")
        return installed

    async def warm(request, deadline):
        warmed.append(deadline)

    async with api as client:
        receipt = await _opening(client, body, starts)
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        monkeypatch.setattr(anton_launch, "version", package_version)
        monkeypatch.setattr(launch_routes, "anton_package_version", anton_launch.anton_package_version)
        monkeypatch.setattr(launch_routes, "_warm_anton_before", warm)
        response = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt, session_id))
    assert (response.status_code, response.json()["detail"]) == (409, "anton_too_old"), response.text
    assert response.headers[anton_launch.ANTON_PROBLEM_HEADER] == problem
    assert response.headers.get(anton_launch.ANTON_INSTALLED_HEADER) == installed
    assert warmed == []
    with read_transaction(db_uri=factory_home.db_uri) as db:
        assert db.get(Conversation, UUID(session_id)) is None


async def test_only_factory_chats_skip_the_direct_router_and_ended_chats_refuse_a_send(
    api, body, factory_home, starts, monkeypatch,
):
    db_uri = factory_home.db_uri
    monkeypatch.setattr(anton_events, "registered_anton_store", lambda: db_uri)

    async def accepted(*, turn, ui_locale):
        pass

    monkeypatch.setattr(launch_routes, "start_anton_turn", accepted)
    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    agent = str(uuid4())
    ordinary = uuid4()
    with Session(get_engine(db_uri)) as db:
        db.add(Conversation(id=ordinary, topic="Personal chat", project_id=UUID(body["project_id"]), harness="anton"))
        db.commit()
    handler = ResponsesHandler()

    def start(cid, *, tray=False):
        turn = ResponsesHandler()
        text = "snd_" + "a" * 32 + ": Library notes" if tray else "Hi"
        if tray:
            turn.tray_input = TrayInput.from_text(text=text, attempt_id="ra_" + "b" * 32)
        with Session(get_engine(db_uri)) as db:
            return turn._read_turn_start(
                ScopedSession(db, LOCAL_SCOPE), request=ResponsesRequest(
                    conversation=str(cid), input=text, harness="anton" if tray else "other",
                    project_id=UUID(body["project_id"]), stream=True,
                ), has_disabled_connections=False,
            )

    async with api as client:
        receipt = await _opening(client, body, starts)
        await _prepare(client=client, receipt=receipt, session_id=agent)
        launched = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt, agent))
        assert launched.status_code == 200, launched.text
        assert not (await asyncio.to_thread(start, ordinary)).factory_anton
        with pytest.raises(HTTPException) as not_factory:
            await asyncio.to_thread(start, ordinary, tray=True)
        assert (not_factory.value.status_code, not_factory.value.detail) == (409, "tray_handoff_changed")
        assert (await asyncio.to_thread(start, agent, tray=True)).factory_anton
        _set_state(factory_home, agent, "stopped")  # Stopping a turn keeps this agent's folder for its next send.
        routed = await asyncio.to_thread(start, agent)
        assert routed.factory_anton and routed.harness_name == "anton"
        with anton_turn_workspace(db_uri=db_uri, conversation_id=agent, project_id=body["project_id"]) as workspace:
            assert workspace.folders and workspace.folders[0].is_dir()
        decision, binding = await handler._route_request(
            conversation_id=routed.conversation_id, harness_input=routed.harness_input, gate_rows=routed.gate_rows,
            has_attachments=False, has_disabled_connections=False, is_factory_anton=routed.factory_anton,
        )
        assert (decision.route, decision.reason, binding) == (DELEGATED_AGENTIC, "factory_anton", None)
        ended = await client.post(SESSION_END_PATH.format(session_id=agent), headers=DESKTOP)
        assert ended.status_code == 204, ended.text
        with pytest.raises(HTTPException) as stopped:
            await asyncio.to_thread(start, agent)
        assert stopped.value.status_code == 409


async def test_review_takes_an_idle_anton_writers_checkout_and_releases_its_ports_after_end(
    api, body, starts, factory_home, repository, monkeypatch,
):
    db_uri = factory_home.db_uri
    build, review = str(uuid4()), str(uuid4())
    observed = {}

    async def send(*, turn, ui_locale):
        with anton_turn_workspace(db_uri=db_uri, conversation_id=turn.conversation, project_id=body["project_id"]) as ws:
            observed[turn.conversation] = ws

    monkeypatch.setattr(launch_routes, "start_anton_turn", send)
    async with api as client:
        item, _ = await _start_item(client, body, "feature")
        await _gate(client, item)
        card = _only_card(factory_home)
        approved = await _branch_start(client, card, pick=starts)
        assert approved.status_code == 200, approved.text
        prepared = await prepare(client, card, build)
        assert prepared.status_code == 200, prepared.text
        go = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go({"proposal_ask_id": card.ask_id}, build))
        assert go.status_code == 200, go.text
        build_ws = observed[build]
        assert build_ws.folders == (Path(prepared.json()["worktrees"][0]["path"]),)
        assert build_ws.ports == prepared.json()["ports"] and "PORT" in build_ws.ports
        (build_ws.folders[0] / "uncommitted.txt").write_text("carry into Review")
        _set_state(factory_home, build, "idle")
        await _gate(client, item, "sign_off")
        assert (await _answer(client, _only_card(factory_home), "sign_off")).status_code == 200
        await _gate(client, item)
        card = _only_card(factory_home)
        assert card.proposal.flow_agent == "review"
        assert (await _answer(client, card, "start", pick=starts)).status_code == 200
        with anton_turn_workspace(db_uri=db_uri, conversation_id=build, project_id=body["project_id"]):
            held = await prepare(client, card, review, build)
            assert held.status_code == 409, held.text
        takeover = await prepare(client, card, review, build)
        assert takeover.status_code == 200, takeover.text
        go = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go({"proposal_ask_id": card.ask_id}, review))
        assert go.status_code == 200, go.text
        assert await _first_event_cwd(db_uri=db_uri, session_id=review) == str(build_ws.folders[0])
        assert observed[review].folders == build_ws.folders
        assert (observed[review].folders[0] / "uncommitted.txt").read_text() == "carry into Review"
        with pytest.raises(AntonWorkspaceUnavailable, match=anton_launch.BRANCH_LOST), anton_turn_workspace(
            db_uri=db_uri, conversation_id=build, project_id=body["project_id"],
        ):
            pytest.fail("Build regained Review's checkout")
        # Build is idle, not stopped, and its send is refused before it is saved.
        monkeypatch.setattr(anton_events, "registered_anton_store", lambda: db_uri)
        assert await _refused_send(db_uri=db_uri, conversation_id=build) == anton_launch.BRANCH_LOST
        with anton_turn_workspace(db_uri=db_uri, conversation_id=review, project_id=body["project_id"]):
            ended = await client.post(SESSION_END_PATH.format(session_id=review), headers=DESKTOP)
            assert ended.status_code == 204
            early = await client.post("/api/v1/factory/worktrees/release", headers=WINDOW, json={"session_id": review})
            assert early.status_code == 409, early.text
            with read_transaction(db_uri=db_uri) as db:
                assert session_ports(session=db, session_id=review) == observed[review].ports
        with read_transaction(db_uri=db_uri) as db:
            assert not session_ports(session=db, session_id=review)


async def test_the_work_item_pages_start_waits_for_an_anton_gos_first_question(
    api, body, starts, factory_home, repository, monkeypatch,
):
    """An Anton go advances the work item when it binds the chat, and counts as used only once the agent saves its
    first question. Until then the page's Start answers that a Start is pending, not that the item has no agent."""
    db_uri = factory_home.db_uri
    build = str(uuid4())

    def page_start(item_id, flow_agent):
        try:
            return open_next_agent(db_uri=db_uri, owner=OWNER, work_item_id=item_id,
                                   request=NextAgentRequest(flow_agent=flow_agent)).created
        except NextAgentRefused as refused:
            return refused.body.error

    during = {}

    async def send(*, turn, ui_locale):
        for agent in ("build", "review"):
            during[agent] = await asyncio.to_thread(page_start, item, agent)

    monkeypatch.setattr(launch_routes, "start_anton_turn", send)
    async with api as client:
        item, _ = await _start_item(client, body, "feature")
        await _gate(client, item)
        card = _only_card(factory_home)
        assert (await _branch_start(client, card, pick=starts)).status_code == 200
        assert (await prepare(client, card, build)).status_code == 200
        go = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go({"proposal_ask_id": card.ask_id}, build))
        assert go.status_code == 200, go.text
    assert during == {"build": "go_pending", "review": "go_pending"}
    assert await asyncio.to_thread(page_start, item, "build") == "agent_running"
    assert await asyncio.to_thread(page_start, item, "review") is True


async def test_first_send_that_ends_before_its_question_reopens_start_for_one_explicit_retry(
    api, body, factory_home, starts, monkeypatch, tmp_path,
):
    registry = RunRegistry()
    db_uri = factory_home.db_uri
    admitted = asyncio.Event()
    persist = asyncio.Event()
    finish = asyncio.Event()
    failed, retry = str(uuid4()), str(uuid4())
    handles = []
    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)

    async def handle(handler, turn):
        lifecycle = TurnLifecycle(harness="anton")

        async def produce(buffer):
            admitted.set()
            await persist.wait()
            if turn.conversation == failed:
                await buffer.close("error")
                return

            def save():
                with Session(get_engine(db_uri)) as db:
                    return _start_turn(ScopedSession(db, LOCAL_SCOPE), lifecycle=lifecycle,
                                       conversation_id=UUID(turn.conversation), content=turn.input,
                                       sent_at=datetime.now(UTC))

            assert await asyncio.to_thread(save) is not None
            await mark_question_saved(lifecycle=lifecycle, conversation_id=turn.conversation)
            await finish.wait()
            await buffer.close("completed")

        handler.last_run_handle = await registry.start(
            conversation_id=turn.conversation, turn_id=0, lifecycle=lifecycle, produce=produce,
            open_buffer=opens(FileStreamBuffer(tmp_path / f"{turn.conversation}.jsonl")),
        )
        handles.append(handler.last_run_handle)

        async def stream():
            yield ""

        return stream()

    monkeypatch.setattr(ResponsesHandler, "handle", handle)
    async with api as client:
        receipt = await _opening(client, body, starts)
        ask_id = receipt["proposal_ask_id"]
        item_path = FACTORY_WORK_ITEMS_PATH + "/" + receipt["id"]
        await _prepare(client=client, receipt=receipt, session_id=failed)
        checking = asyncio.create_task(client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt, failed)))
        try:
            await asyncio.wait_for(admitted.wait(), 5)
            opening = await client.get(item_path + "/launch-opening", headers=START, params={"ask_id": ask_id})
            assert (opening.json()["state"], opening.json()["session_id"]) == ("approved", None)
            fence = await client.post(LAUNCH_FAILED_PATH.format(session_id=failed), headers=DESKTOP,
                                      json={"reason": "go_check_unanswered", "ask_id": ask_id})
            assert fence.status_code == 204
            assert not checking.done()
        finally:
            persist.set()
        response = await checking
        assert (response.status_code, response.json()["detail"]) == (409, "anton_start_failed")
        with Session(get_engine(db_uri)) as db:
            assert db.get(Conversation, UUID(failed)) is None
        reopened = (await client.get(item_path + "/first-start", headers=START)).json()
        assert (reopened["ask_id"], reopened["state"], reopened["session_id"]) == (ask_id, "open", None)
        clicked = await client.post(f"/api/v1/factory/asks/{ask_id}/answer", headers=START, json={
            "decision": "start", "opened_seq": reopened["opened_seq"], "pick": starts, "memory_level": None,
        })
        assert clicked.status_code == 200, clicked.text
        await _prepare(client=client, receipt=receipt, session_id=retry)
        try:
            answer = await asyncio.wait_for(client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt, retry)), 5)
            assert answer.status_code == 200, answer.text
            assert not handles[-1].task.done()
            duplicate = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt, retry))
            assert duplicate.status_code == 409
            opening = await client.get(item_path + "/launch-opening", headers=START, params={"ask_id": ask_id})
            assert (opening.json()["state"], opening.json()["session_id"]) == ("used", retry)
            with Session(get_engine(db_uri)) as db:
                saved = db.exec(select(Message.content).where(Message.conversation_id == UUID(retry))).one()
                assert saved.startswith("You are the Plan agent ")
                assert saved.endswith(answer.json()["start_line"])
        finally:
            finish.set()
            await asyncio.gather(*(run.task for run in handles))



@pytest.mark.parametrize("saves", [True, False], ids=["saved", "ended-unsaved"])
async def test_the_go_answers_once_the_real_first_turn_saves_its_question(
    api, body, factory_home, starts, monkeypatch, saves,
):
    """The go runs the real ``start_anton_turn`` and ``ResponsesHandler``, with only the harness that answers stood
    in. It answers once the first turn saved its question, while the agent still answers, and answers
    ``anton_start_failed`` when the turn ends before it saves."""
    from cowork.db import session as db_session
    from cowork.handlers import responses

    # The turn's own database units write to the app's store, as the desktop's do.
    monkeypatch.setattr(db_session.settings.database, "uri", factory_home.db_uri)
    gate = PausedHarness()
    monkeypatch.setattr(responses, "get_harness", lambda _name: gate)
    if not saves:
        def unsaved(*_args, **_kwargs):
            raise RuntimeError("the question's save failed")

        monkeypatch.setattr(responses, "_start_turn", unsaved)
    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    session_id = str(uuid4())
    try:
        async with api as client:
            receipt = await _opening(client, body, starts)
            await _prepare(client=client, receipt=receipt, session_id=session_id)
            answer = await asyncio.wait_for(client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt, session_id)),
                                            10)
            run = turns.get(session_id)
            if not saves:
                assert (answer.status_code, answer.json()["detail"]) == (409, "anton_start_failed")
                assert gate.started == 0
                with Session(get_engine(factory_home.db_uri)) as db:
                    assert db.get(Conversation, UUID(session_id)) is None
                return
            assert answer.status_code == 200, answer.text
            # The question is saved and the agent still answers: the go waited for the save, not for the reply.
            assert run is not None and run.is_running and run.lifecycle.saved_question
            with Session(get_engine(factory_home.db_uri)) as db:
                saved = db.exec(select(Message.content).where(Message.conversation_id == UUID(session_id))).one()
            assert saved.endswith(answer.json()["start_line"])
            # The chat reads which part of the question is the start line, while the turn still runs.
            monkeypatch.setattr(anton_events, "registered_anton_store", lambda: factory_home.db_uri)
            with Session(get_engine(factory_home.db_uri)) as db:
                [question] = ConversationService(ScopedSession(db, LOCAL_SCOPE)).get_messages(UUID(session_id))
            assert question["start_line"] == answer.json()["start_line"]
            assert question["content"] == saved
            gate.release.set()
            await asyncio.wait_for(run.task, 10)
    finally:
        gate.release.set()
        turns.reset()


async def test_slow_warmup_reaches_deadline_before_creating_a_chat(api, body, starts, monkeypatch, factory_home):
    async def warm(_request):
        await asyncio.Event().wait()

    monkeypatch.setattr("cowork.agent_warmup.wait_for_request_agent_runtime", warm)
    monkeypatch.setattr(launch_routes, "GO_CHECK_BUDGET_SECONDS", 0.02)
    session_id = str(uuid4())
    async with api as client:
        receipt = await _opening(client, body, starts)
        response = await asyncio.wait_for(client.post(GO_CHECK_PATH, headers=DESKTOP,
                                                      json=_go(receipt, session_id)), 2)
        assert (response.status_code, response.json()["detail"]) == (503, "go_check_late")
    with Session(get_engine(factory_home.db_uri)) as db:
        assert db.get(Conversation, UUID(session_id)) is None


def test_old_and_intermediate_anton_builds_name_the_required_worktree_capability(monkeypatch):
    from anton.core import session as anton
    from anton.core.llm import provider

    def capable(sink, *, disable_model_failover, on_gateway_request, on_gateway_attempt):
        pass

    monkeypatch.setattr(provider, "observe_usage", capable, raising=False)
    record = SimpleNamespace(model_fields={"attempt_id": None, "agent_id": None})
    monkeypatch.setattr(provider, "ProviderUsageRecord", record, raising=False)
    monkeypatch.setattr(anton_launch, "version", lambda _: "intermediate")
    monkeypatch.setattr(anton_launch, "asks_before_outside_writes", lambda: True)
    monkeypatch.setattr(anton, "ChatSessionConfig", SimpleNamespace(__dataclass_fields__={"cell_working_directory": None}))
    monkeypatch.setattr(anton, "ChatSession", SimpleNamespace())
    with pytest.raises(AntonTooOld) as version_error:
        anton_launch.installed_anton_version()
    assert (version_error.value.installed, version_error.value.problem) == ("intermediate", "missing_support")
    monkeypatch.setattr(anton.ChatSession, "close_worktree_backends", lambda: None, raising=False)
    with pytest.raises(AntonTooOld):
        anton_launch.installed_anton_version()
    monkeypatch.setattr(anton.ChatSessionConfig, "__dataclass_fields__", {"cell_working_directory": None, "worktree_dirs": None})
    assert anton_launch.installed_anton_version() == "intermediate"
    with monkeypatch.context() as cant_ask:
        # Its scratchpad steps and its browser would change things outside Cowork with no card.
        cant_ask.setattr(anton_launch, "asks_before_outside_writes", lambda: False)
        with pytest.raises(AntonTooOld) as cant_hold:
            anton_launch.installed_anton_version()
        assert cant_hold.value.problem == "missing_support"
    with monkeypatch.context() as old_receipt:
        old_receipt.setattr(record, "model_fields", {"request_id": None})
        with pytest.raises(AntonTooOld) as missing_identity:
            anton_launch.installed_anton_version()
        assert missing_identity.value.problem == "missing_support"
    monkeypatch.setattr(provider, "observe_usage", lambda sink: None)
    with pytest.raises(AntonTooOld) as missing_failover:
        anton_launch.installed_anton_version()
    assert missing_failover.value.problem == "missing_support"
    monkeypatch.setattr(provider, "observe_usage", capable)
    monkeypatch.setattr(anton.ChatSessionConfig, "__dataclass_fields__", {})
    with pytest.raises(AntonTooOld):
        anton_launch.installed_anton_version()


@pytest.mark.parametrize(("installed", "has_support", "problem"), [
    (None, True, "not_installed"),
    ("2.26.12.10.1rc4", True, "too_old"),
    ("2.26.12.10.1rc3.dev5+g1234abc", True, "too_old"),
    # A build past rc4 without the worktree support, as factory-m0 builds before the support lands.
    ("2.26.12.10.1rc5.dev1+g44de8160", False, "missing_support"),
    ("2.26.12.20.1", False, "missing_support"),
    (anton_launch.ANTON_REQUIRED_VERSION + "+g35a84c2a6", False, "missing_support"),
    # The worktree support merged by squash sits fewer commits past rc4 than its branch did, and still runs.
    ("2.26.12.10.1rc5.dev2+g1234abc", True, None),
    ("2.26.12.20.1", True, None),
])
def test_the_version_refusal_names_what_keeps_anton_from_factory(monkeypatch, installed, has_support, problem):
    """A release newer than the floor that lacks the worktree support no longer reads as too old, and a missing
    package sends no installed version."""
    from importlib.metadata import PackageNotFoundError

    from anton.core import session as anton
    from anton.core.llm import provider

    def capable(sink, *, disable_model_failover, on_gateway_request, on_gateway_attempt):
        pass

    monkeypatch.setattr(provider, "observe_usage", capable, raising=False)
    monkeypatch.setattr(provider, "ProviderUsageRecord",
                        SimpleNamespace(model_fields={"attempt_id": None, "agent_id": None}), raising=False)

    def package_version(_name):
        if installed is None:
            raise PackageNotFoundError("anton-agent")
        return installed

    fields = {"cell_working_directory": None, "worktree_dirs": None} if has_support else {"cell_working_directory": None}
    monkeypatch.setattr(anton_launch, "version", package_version)
    monkeypatch.setattr(anton_launch, "asks_before_outside_writes", lambda: True)
    monkeypatch.setattr(anton, "ChatSessionConfig", SimpleNamespace(__dataclass_fields__=fields))
    monkeypatch.setattr(anton, "ChatSession", SimpleNamespace(close_worktree_backends=lambda: None))
    if problem is None:
        assert anton_launch.installed_anton_version() == installed
        return
    with pytest.raises(AntonTooOld) as refused:
        anton_launch.installed_anton_version()
    assert (refused.value.problem, refused.value.installed) == (problem, installed)
    headers = refused.value.headers
    assert headers[anton_launch.ANTON_REQUIRED_HEADER] == anton_launch.ANTON_REQUIRED_VERSION
    assert headers[anton_launch.ANTON_PROBLEM_HEADER] == problem
    assert headers.get(anton_launch.ANTON_INSTALLED_HEADER) == installed


@pytest.mark.parametrize(("kind", "roles"), [("feature", ("build", "review")), ("debug", ("debug",))])
async def test_confined_writers_require_git_storage_in_the_project(
    api, body, starts, factory_home, repository, tmp_path, monkeypatch, kind, roles,
):
    """Every agent that writes code commits in the source clone's Git storage, so a confined one refuses at
    prepare and at the go while that storage sits outside the Project. Each refusal reopens the go's card, whose
    next click starts the agent once the Project holds that storage."""
    from cowork.factory import branch_worktrees

    db_uri = factory_home.db_uri
    original = tmp_path / "parser"
    separate = tmp_path / "separate-project"
    separate.mkdir()

    def set_project(path):
        with write_transaction(db_uri=db_uri) as db:
            db.get(Project, UUID(body["project_id"])).path = str(path)

    monkeypatch.setattr(branch_worktrees, "desktop_sandbox_on", lambda: True)
    monkeypatch.setattr(anton_launch, "desktop_sandbox_on", lambda: True)
    sent = []

    async def send(*, turn, ui_locale):
        sent.append(turn.input)

    monkeypatch.setattr(launch_routes, "start_anton_turn", send)
    set_project(separate)
    async with api as client:
        item, _ = await _start_item(client, body, kind)
        await _gate(client, item)
        holder = None
        for role in roles:
            agent = str(uuid4())
            card = _only_card(factory_home)
            assert card.proposal.flow_agent == role

            async def approve(card):
                if role != "review":
                    approved = await _branch_start(client, card, pick=starts)
                else:
                    approved = await _answer(client, card, "start", pick=starts)
                assert approved.status_code == 200, approved.text

            def reopened(card):
                again = _only_card(factory_home)
                assert (again.ask_id, again.launch_failure_reason, again.proposal.harness) == (
                    card.ask_id, "anton_git_source_unwritable", "anton")
                assert again.opened_seq > card.opened_seq
                return again

            await approve(card)
            set_project(separate)
            refused = await prepare(client, card, agent, holder)
            assert refused.status_code == 422, refused.text
            assert "Open the source repository as the Project" in refused.json()["git"]
            with read_transaction(db_uri=db_uri) as db:
                assert not session_ports(session=db, session_id=agent)
                if holder:
                    assert session_ports(session=db, session_id=holder)
            card = reopened(card)
            await approve(card)
            set_project(original)
            prepared = await prepare(client, card, agent, holder)
            assert prepared.status_code == 200, prepared.text
            go = _go({"proposal_ask_id": card.ask_id}, agent)
            set_project(separate)
            refused = await client.post(GO_CHECK_PATH, headers=DESKTOP,
                                        json={**go, "expected_opened_seq": card.opened_seq})
            assert (refused.status_code, refused.json()["detail"]) == (409, "anton_git_source_unwritable")
            with read_transaction(db_uri=db_uri) as db:
                assert db.get(Conversation, UUID(agent)) is None
            # Desktop releases the refused session's folders, which leaves them with no holder, so the reopened
            # card's next go takes them.
            assert (await client.post("/api/v1/factory/worktrees/release", headers=WINDOW,
                                      json={"session_id": agent})).status_code == 200
            card = reopened(card)
            await approve(card)
            set_project(original)
            agent = str(uuid4())
            prepared = await prepare(client, card, agent)
            assert prepared.status_code == 200, prepared.text
            go = _go({"proposal_ask_id": card.ask_id}, agent)
            launched = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=go)
            assert launched.status_code == 200, launched.text
            assert len(sent) == roles.index(role) + 1
            assert f"You are the {role.capitalize()} agent " in sent[-1]
            assert FACTORY_SAFETY_RULES in sent[-1]
            assert "Sign-off (sign_off)" in sent[-1] and "To hand off:" in sent[-1]
            assert "Recall anton-git-pr before working with the repository or a pull request." in sent[-1]
            assert sent[-1].endswith(launched.json()["start_line"])
            # A stopped writer that takes its folders back is checked the same way.
            _set_state(factory_home, agent, "stopped")
            set_project(separate)
            refused = await client.post("/api/v1/factory/worktrees/reacquire", headers=WINDOW,
                                        json={"session_id": agent, "expected_holder_session_id": None})
            assert (refused.status_code, refused.json()["error"]) == (422, "anton_git_source_unwritable"), refused.text
            set_project(original)
            if role == "build":
                _set_state(factory_home, agent, "idle")
                await _gate(client, item, "sign_off")
                assert (await _answer(client, _only_card(factory_home), "sign_off")).status_code == 200
                await _gate(client, item)
                holder = agent


async def test_answer_receives_the_factory_rules_in_its_first_anton_turn(api, body, starts, factory_home, monkeypatch):
    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    sent = []

    async def send(*, turn, ui_locale):
        sent.append(turn.input)

    monkeypatch.setattr(launch_routes, "start_anton_turn", send)
    async with api as client:
        item, _ = await _start_item(client, body, "general")
        await _gate(client, item)
        card = _only_card(factory_home)
        assert card.proposal.flow_agent == "answer"
        approved = await _answer(client, card, "start", pick=starts)
        assert approved.status_code == 200, approved.text
        session_id = str(uuid4())
        prepared = await prepare(client, card, session_id)
        assert prepared.status_code == 200, prepared.text
        go = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go({"proposal_ask_id": card.ask_id}, session_id))
        assert go.status_code == 200, go.text
    prompt, = sent
    assert prompt.startswith("You are the Answer agent ")
    assert FACTORY_SAFETY_RULES in prompt


async def test_start_work_keeps_its_detached_revision_after_build_creates_the_branch(
    api, body, starts, factory_home, repository, monkeypatch,
):
    async def send(*, turn, ui_locale):
        pass

    monkeypatch.setattr(launch_routes, "start_anton_turn", send)
    reader, build = str(uuid4()), str(uuid4())
    async with api as client:
        receipt = await _opening(client, {**body, "work_kind": "feature"}, starts)
        folders = await _prepare(client=client, receipt=receipt, session_id=reader)
        first = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt, reader))
        assert first.status_code == 200, first.text
        await _gate(client, receipt["id"])
        card = _only_card(factory_home)
        assert (await _branch_start(client, card, pick=starts)).status_code == 200
        assert (await prepare(client, card, build)).status_code == 200
        launched = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go({"proposal_ask_id": card.ask_id}, build))
        assert launched.status_code == 200, launched.text
        with anton_turn_workspace(db_uri=factory_home.db_uri, conversation_id=reader, project_id=body["project_id"]) as ws:
            assert ws.folders == tuple(folders)
        revision = git(folders[0], "rev-parse", "HEAD")
        other = git(folders[0], "rev-parse", "main")
        assert other != revision
        monkeypatch.setattr(anton_events, "registered_anton_store", lambda: factory_home.db_uri)
        for move in (("checkout", "--detach", other), ("checkout", "-b", "notes", revision)):
            git(folders[0], *move)
            with pytest.raises(AntonWorkspaceUnavailable, match=anton_launch.CHECKOUT_MOVED), anton_turn_workspace(
                db_uri=factory_home.db_uri, conversation_id=reader, project_id=body["project_id"],
            ):
                pytest.fail("Reader resumed at a different revision")
            assert await _refused_send(db_uri=factory_home.db_uri, conversation_id=reader) == anton_launch.CHECKOUT_MOVED


@pytest.mark.parametrize("role", ["start_work", "build"])
async def test_a_send_to_an_agent_whose_checkout_is_gone_is_refused_before_it_is_saved(
    api, body, starts, factory_home, repository, monkeypatch, role,
):
    """The person deleted the agent's checkout on disk. The send route answers 409 with the sentence the tab shows,
    and saves nothing, as it does for the agent's other refusals."""
    from cowork.db import session as db_session

    async def send(*, turn, ui_locale):
        pass

    db_uri = factory_home.db_uri
    # The send route reads and saves the chat in the app's store, which on the desktop holds the Factory too.
    monkeypatch.setattr(db_session.settings.database, "uri", db_uri)
    monkeypatch.setattr(launch_routes, "start_anton_turn", send)
    agent = str(uuid4())
    async with api as client:
        if role == "start_work":
            receipt = await _opening(client, {**body, "work_kind": "feature"}, starts)
            checkout = (await _prepare(client=client, receipt=receipt, session_id=agent))[0]
            go = _go(receipt, agent)
        else:
            item, _ = await _start_item(client, body, "feature")
            await _gate(client, item)
            card = _only_card(factory_home)
            assert (await _branch_start(client, card, pick=starts)).status_code == 200
            prepared = await prepare(client, card, agent)
            assert prepared.status_code == 200, prepared.text
            checkout = Path(prepared.json()["worktrees"][0]["path"])
            go = _go({"proposal_ask_id": card.ask_id}, agent)
        launched = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=go)
        assert launched.status_code == 200, launched.text
        _set_state(factory_home, agent, "idle")
        shutil.rmtree(checkout)
        monkeypatch.setattr(anton_events, "registered_anton_store", lambda: db_uri)

        sent = await asyncio.wait_for(client.post("/api/v1/responses/", headers=WINDOW, json={
            "conversation": agent, "input": "Next step", "harness": "anton", "stream": True,
        }), 60)

        assert (sent.status_code, sent.json().get("detail")) == (409, anton_launch.CHECKOUT_GONE), sent.text
        with read_transaction(db_uri=db_uri) as db:
            assert db.exec(select(Message.id).where(Message.conversation_id == UUID(agent))).all() == []
        with pytest.raises(AntonWorkspaceUnavailable, match=anton_launch.CHECKOUT_GONE), anton_turn_workspace(
            db_uri=db_uri, conversation_id=agent, project_id=body["project_id"],
        ):
            pytest.fail("A turn started without its checkout")


@pytest.mark.parametrize("linked", [False, True])
async def test_each_turn_reads_its_projects_images_folder_and_a_link_there_grants_nothing(
    api, body, starts, factory_home, repository, monkeypatch, tmp_path, linked,
):
    """Every Anton turn gets its project's Library images/ to read (``AntonTurnWorkspace.read_folders``), made when
    missing, whatever Shared context says. A link at images/ grants nothing, and the turn still starts."""
    db_uri = factory_home.db_uri
    images = store_library_folder(db_uri=db_uri) / body["project_id"] / "images"
    elsewhere = tmp_path / "elsewhere"
    if linked:
        elsewhere.mkdir()
        images.parent.mkdir(parents=True)
        images.symlink_to(elsewhere, target_is_directory=True)
    folders: dict[str, tuple[Path, ...]] = {}

    async def send(*, turn, ui_locale):
        with anton_turn_workspace(db_uri=db_uri, conversation_id=turn.conversation, project_id=body["project_id"]) as ws:
            folders[turn.conversation] = ws.read_folders

    monkeypatch.setattr(launch_routes, "start_anton_turn", send)
    reader = str(uuid4())
    async with api as client:
        receipt = await _opening(client, {**body, "work_kind": "feature"}, starts)
        await _prepare(client=client, receipt=receipt, session_id=reader)
        launched = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt, reader))
        assert launched.status_code == 200, launched.text

    if linked:
        assert folders == {reader: ()}
        assert list(elsewhere.iterdir()) == []
    else:
        assert folders == {reader: (Path(os.path.realpath(images)),)}
        assert images.is_dir()


async def test_each_turn_carries_the_standards_its_agents_role_takes(
    api, body, starts, factory_home, repository, monkeypatch,
):
    """A Build go's turn gets the user's Coding and Writing standards and a Start work turn the Writing standard
    alone, as a Codex engine agent's instructions carry them (``engine_memory_instructions``)."""
    db_uri = factory_home.db_uri
    _save_all(db_uri)
    standards: dict[str, str] = {}

    async def send(*, turn, ui_locale):
        with anton_turn_workspace(db_uri=db_uri, conversation_id=turn.conversation, project_id=body["project_id"]) as ws:
            standards[turn.conversation] = ws.standards

    monkeypatch.setattr(launch_routes, "start_anton_turn", send)
    reader, build = str(uuid4()), str(uuid4())
    async with api as client:
        receipt = await _opening(client, {**body, "work_kind": "feature"}, starts)
        await _prepare(client=client, receipt=receipt, session_id=reader)
        assert (await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt, reader))).status_code == 200
        await _gate(client, receipt["id"])
        card = _only_card(factory_home)
        assert (await _branch_start(client, card, pick=starts)).status_code == 200
        assert (await prepare(client, card, build)).status_code == 200
        launched = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go({"proposal_ask_id": card.ask_id}, build))
        assert launched.status_code == 200, launched.text

    assert _headings(standards[build]) == _expected("build") == {StandardSlot.CODING, StandardSlot.WRITING}
    assert _headings(standards[reader]) == _expected("start_work") == {StandardSlot.WRITING}
    for text in standards.values():
        assert text.startswith(f"{STANDARDS_HEADING}\n\n{STANDARDS_BEFORE_MEMORY_PRECEDENCE}\n\n")
    assert TEXTS[StandardSlot.CODING] in standards[build]


async def test_writer_rechecks_without_blocking_other_writes_and_delete_releases_its_lease(
    api, body, starts, factory_home, repository, monkeypatch, tmp_path,
):
    from cowork.factory import branch_worktrees

    db_uri = factory_home.db_uri
    agent = str(uuid4())
    entered = threading.Event()
    resume = threading.Event()
    verify = branch_worktrees.verify_folder

    def wait_for_drive(**kwargs):
        entered.set()
        assert resume.wait(5)
        return verify(**kwargs)

    def other_write():
        with write_transaction(db_uri=db_uri) as db:
            db.get(Project, UUID(body["project_id"])).display_name = "Other work completed"

    async def send(*, turn, ui_locale):
        pass

    monkeypatch.setattr(launch_routes, "start_anton_turn", send)
    async with api as client:
        item, _ = await _start_item(client, body, "feature")
        await _gate(client, item)
        card = _only_card(factory_home)
        assert (await _branch_start(client, card, pick=starts)).status_code == 200
        assert (await prepare(client, card, agent)).status_code == 200
        go = _go({"proposal_ask_id": card.ask_id}, agent)
        source = tmp_path / "parser"
        moved = source.rename(tmp_path / "moved")
        try:
            refused = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=go)
            assert (refused.status_code, refused.json()["detail"]) == (409, "anton_worktree_not_ready")
        finally:
            moved.rename(source)

        monkeypatch.setattr(branch_worktrees, "verify_folder", wait_for_drive)
        checking = asyncio.create_task(client.post(GO_CHECK_PATH, headers=DESKTOP, json=go))
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            await asyncio.wait_for(asyncio.to_thread(other_write), 2)
        finally:
            resume.set()
            launched = await checking
        assert launched.status_code == 200, launched.text
        with read_transaction(db_uri=db_uri) as db:
            assert session_ports(session=db, session_id=agent)
        adapter = anton_events.AntonEvents(db_uri=db_uri)
        adapter.start()
        adapter.chat_deleted(agent)
        await asyncio.to_thread(adapter.close, timeout=5)
        with read_transaction(db_uri=db_uri) as db:
            assert not branch_worktrees.has_branch_authority(session=db, session_id=agent)
            assert not session_ports(session=db, session_id=agent)


@pytest.mark.parametrize("port", ["PYTHON_APP_PORT", "DS_APP_PORT"])
async def test_anton_refuses_an_undeliverable_port_before_claiming_the_checkout(
    api, body, starts, factory_home, repository, port,
):
    """Prepare refuses the port name before it claims the checkout. The same go would meet that refusal again, so
    its card reopens for a new pick."""
    agent = str(uuid4())
    async with api as client:
        item, _ = await _start_item(client, body, "feature")
        await _gate(client, item)
        card = _only_card(factory_home)
        assert (await _branch_start(client, card, pick=starts)).status_code == 200
        with write_transaction(db_uri=factory_home.db_uri) as db:
            db.get(Project, UUID(body["project_id"])).code_environment = {"port_names": [port]}
        refused = await prepare(client, card, agent)
        assert refused.status_code == 422, refused.text
        assert refused.json() == {"error": "anton_port_name_not_supported", "git": port}
        with read_transaction(db_uri=factory_home.db_uri) as db:
            assert not session_ports(session=db, session_id=agent)
        reopened = _only_card(factory_home)
        assert (reopened.ask_id, reopened.state, reopened.launch_failure_reason, reopened.proposal.harness) == (
            card.ask_id, "open", "anton_port_name_not_supported", "anton")
        assert reopened.opened_seq > card.opened_seq


async def test_the_go_check_reopens_an_anton_go_whose_port_name_it_cant_deliver(
    api, body, starts, factory_home, repository, monkeypatch,
):
    """The go check reads the session's ports again before it writes the go. A port name Anton can't pass to its
    cells refuses the go there too, with the name in a header, and reopens its card for a new pick."""
    from cowork.factory.worktree_ports import AntonPortNameUnsupported

    def undeliverable(names):
        raise AntonPortNameUnsupported("web-ui")

    agent = str(uuid4())
    async with api as client:
        item, _ = await _start_item(client, body, "feature")
        await _gate(client, item)
        card = _only_card(factory_home)
        assert (await _branch_start(client, card, pick=starts)).status_code == 200
        prepared = await prepare(client, card, agent)
        assert prepared.status_code == 200, prepared.text
        monkeypatch.setattr(anton_launch, "validate_anton_ports", undeliverable)
        refused = await client.post(GO_CHECK_PATH, headers=DESKTOP, json={
            **_go({"proposal_ask_id": card.ask_id}, agent), "expected_opened_seq": card.opened_seq,
        })
        assert (refused.status_code, refused.json()["detail"]) == (409, "anton_port_name_not_supported"), refused.text
        assert refused.headers["X-Cowork-Port-Name"] == "web-ui"
        with read_transaction(db_uri=factory_home.db_uri) as db:
            assert db.get(Conversation, UUID(agent)) is None
        reopened = _only_card(factory_home)
        assert (reopened.ask_id, reopened.state, reopened.launch_failure_reason, reopened.proposal.harness) == (
            card.ask_id, "open", "anton_port_name_not_supported", "anton")
        assert reopened.opened_seq > card.opened_seq


async def test_restart_releases_abandoned_readers_independently(
    api, body, starts, factory_home, repository, tmp_path, monkeypatch,
):
    async def send(*, turn, ui_locale):
        pass

    from cowork.factory.worktree_roots import FACTORY_FOLDER

    # Simulate a sidecar exit after binding a go and before its first question was saved.
    monkeypatch.setattr(launch_routes, "start_anton_turn", send)
    monkeypatch.setattr(anton_launch, "confirm_anton_first_turn", lambda **kwargs: None)
    unavailable, healthy = str(uuid4()), str(uuid4())
    async with api as client:
        for agent in (unavailable, healthy):
            receipt = await _opening(client, {**body, "request_id": str(uuid4()), "text": agent}, starts)
            folders = await _prepare(client=client, receipt=receipt, session_id=agent)
            launched = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt, agent))
            assert launched.status_code == 200, launched.text
        with write_transaction(db_uri=factory_home.db_uri) as db:
            row = db.exec(select(FactoryWorktree).where(FactoryWorktree.session_id == unavailable)).one()
            original_root = row.root_path
            unavailable_folder = Path(row.path)
            row.root_path = str(tmp_path / "unmounted" / FACTORY_FOLDER)
        await asyncio.to_thread(anton_events.sweep_interrupted_anton_agents, db_uri=factory_home.db_uri)
        assert not folders[0].exists()
        with read_transaction(db_uri=factory_home.db_uri) as db:
            missing = db.exec(select(FactoryWorktree).where(FactoryWorktree.session_id == unavailable)).one()
            assert missing.removed_at is None
            assert all(db.get(Conversation, UUID(agent)) is None for agent in (healthy, unavailable))
        assert unavailable_folder.exists()
        with write_transaction(db_uri=factory_home.db_uri) as db:
            row = db.exec(select(FactoryWorktree).where(FactoryWorktree.session_id == unavailable)).one()
            row.root_path = original_root
        await asyncio.to_thread(anton_events.sweep_interrupted_anton_agents, db_uri=factory_home.db_uri)
        assert not unavailable_folder.exists()


async def test_failed_anton_writer_handoff_restores_the_predecessor_and_reopens_the_card(
    api, body, starts, factory_home, repository, monkeypatch,
):
    async def refuse(*, turn, ui_locale):
        raise RuntimeError("first turn refused")

    monkeypatch.setattr(launch_routes, "start_anton_turn", refuse)
    async with api as client:
        item, predecessor = await _start_item(client, body, "feature")
        await _gate(client, item)
        card = _only_card(factory_home)
        approved = await _branch_start(client, card, pick=starts)
        assert approved.status_code == 200, approved.text
        session_id = str(uuid4())
        prepared = await prepare(client, card, session_id)
        assert prepared.status_code == 200, prepared.text
        go = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go({"proposal_ask_id": card.ask_id}, session_id))
        assert (go.status_code, go.json()["detail"]) == (409, "anton_start_failed")
        reopened = _only_card(factory_home)
        assert (reopened.ask_id, reopened.session_id) == (card.ask_id, predecessor)
        assert reopened.opened_seq > card.opened_seq
        with read_transaction(db_uri=factory_home.db_uri) as db:
            assert not session_ports(session=db, session_id=session_id)
            assert db.get(Conversation, UUID(session_id)) is None


@pytest.mark.parametrize("closed", [None, *sorted(CLOSED_WORK_ITEM_STATES)])
async def test_end_before_the_first_question_never_readopts_the_empty_chat(
    api, body, starts, monkeypatch, factory_home, closed,
):
    """End before the first question discards the empty chat and binds its cancellation. The go's ask reopens for
    one explicit retry, unless the work item closed while the agent was starting: no go on it can start, so the ask
    stays answered."""
    db_uri = factory_home.db_uri
    monkeypatch.setattr(anton_events, "registered_anton_store", lambda: db_uri)
    preparing, ended = asyncio.Event(), asyncio.Event()
    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    session_id = str(uuid4())

    async def delayed_send(*, turn, ui_locale):
        preparing.set()
        await ended.wait()

        def read():
            with Session(get_engine(db_uri)) as db:
                ResponsesHandler()._read_turn_start(ScopedSession(db, LOCAL_SCOPE), request=turn,
                                                    has_disabled_connections=False)

        await asyncio.to_thread(read)

    monkeypatch.setattr(launch_routes, "start_anton_turn", delayed_send)
    async with api as client:
        receipt = await _opening(client, body, starts)
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        checking = asyncio.create_task(client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt, session_id)))
        try:
            await asyncio.wait_for(preparing.wait(), 4)
            if closed is not None:
                with write_transaction(db_uri=db_uri) as db:
                    db.get(FactoryWorkItemRow, receipt["id"]).state = closed
            reply = await asyncio.wait_for(client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP), 4)
            assert reply.status_code == 204, reply.text
        finally:
            ended.set()
        result = await checking
        assert result.status_code == 409, result.text
        if closed is None:
            assert _only_card(factory_home).ask_id == receipt["proposal_ask_id"]
        else:
            assert read_factory_state(db_uri=db_uri).open_asks == []
        with Session(get_engine(db_uri)) as db:
            assert db.get(Conversation, UUID(session_id)) is None
            go = db.get(AskRow, receipt["proposal_ask_id"])
            assert go.state == ("open" if closed is None else "answered")
            assert db.get(FactoryLaunchCancellation, session_id).ask_id == go.ask_id


async def _prepare_opening(client, *, receipt, session_id, opened_seq):
    return await client.post("/api/v1/factory/worktrees", headers=WINDOW, json={
        "work_item_id": receipt["id"], "session_id": session_id, "flow_agent": "start_work", "env": {},
        "ask_id": receipt["proposal_ask_id"], "opened_seq": opened_seq,
    })


def _opened_seq(factory_home, ask_id):
    with read_transaction(db_uri=factory_home.db_uri) as db:
        return db.get(AskRow, ask_id).opened_seq


async def test_prepare_refuses_an_anton_opening_before_it_makes_anything(
    api, body, starts, factory_home, repository, monkeypatch,
):
    """Prepare answers the go check's version refusal, with its headers, for a reader's and a writer's opening
    whose go picked Anton, before it makes a worktree, reserves a branch or runs setup. Other openings pass."""
    def unusable():
        raise AntonTooOld(problem="not_installed", installed=None)

    def made(session_id):
        with read_transaction(db_uri=factory_home.db_uri) as db:
            return (db.exec(select(FactoryWorktree.id).where(FactoryWorktree.session_id == session_id)).first(),
                    db.exec(select(FactoryBranchLease.worktree_id).where(FactoryBranchLease.session_id == session_id)).first(),
                    session_ports(session=db, session_id=session_id))

    reader, writer, claude = str(uuid4()), str(uuid4()), str(uuid4())
    async with api as client:
        receipt = await _opening(client, {**body, "work_kind": "feature"}, starts)
        claude_receipt = await _opening(client, {**body, "request_id": str(uuid4()), "work_kind": "feature"},
                                        {**PICK, "harness": "claude_code"})
        item, _ = await _start_item(client, {**body, "request_id": str(uuid4())}, "feature")
        await _gate(client, item)
        card = _only_card(factory_home)
        assert (await _branch_start(client, card, pick=starts)).status_code == 200
        monkeypatch.setattr(anton_launch, "installed_anton_version", unusable)
        refusals = (
            await _prepare_opening(client, receipt=receipt, session_id=reader,
                                   opened_seq=_opened_seq(factory_home, receipt["proposal_ask_id"])),
            await prepare(client, card, writer),
        )
        for refused, session_id in zip(refusals, (reader, writer), strict=True):
            assert (refused.status_code, refused.json()) == (409, {"detail": "anton_too_old"}), refused.text
            assert refused.headers[anton_launch.ANTON_PROBLEM_HEADER] == "not_installed"
            assert refused.headers[anton_launch.ANTON_REQUIRED_HEADER] == anton_launch.ANTON_REQUIRED_VERSION
            assert anton_launch.ANTON_INSTALLED_HEADER not in refused.headers
            assert made(session_id) == (None, None, {})
        other = await _prepare_opening(client, receipt=claude_receipt, session_id=claude,
                                       opened_seq=_opened_seq(factory_home, claude_receipt["proposal_ask_id"]))
        assert other.status_code == 200, other.text


@pytest.mark.parametrize("step", ["prepare", "go_check"])
async def test_an_old_anton_reopens_the_unused_go_so_the_next_click_can_pick_claude_code(
    api, body, starts, factory_home, monkeypatch, step,
):
    """Prepare and the go check refuse an Anton go the same way until the person updates Anton, so each refusal
    reopens the go's ask with the go's Anton pick and the refusal as its reason. The reopened card's next click
    starts the agent on Claude Code. A Claude Code opening, and another Anton opening, stay answered."""
    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    session_id, claude = str(uuid4()), str(uuid4())

    def unusable():
        raise AntonTooOld(problem="too_old", installed="2.26.12.10.1rc4")

    def state(ask_id):
        with read_transaction(db_uri=factory_home.db_uri) as db:
            row = db.get(AskRow, ask_id)
            return row.state, row.opened_seq, row.launch_failure_reason

    async with api as client:
        receipt = await _opening(client, body, starts)
        ask_id = receipt["proposal_ask_id"]
        other = await _opening(client, {**body, "request_id": str(uuid4())}, starts)
        claude_receipt = await _opening(client, {**body, "request_id": str(uuid4())},
                                        {**PICK, "harness": "claude_code"})
        opened_seq = _opened_seq(factory_home, ask_id)
        if step == "go_check":
            await _prepare(client=client, receipt=receipt, session_id=session_id)
        monkeypatch.setattr(anton_launch, "installed_anton_version", unusable)
        if step == "prepare":
            refused = await _prepare_opening(client, receipt=receipt, session_id=session_id, opened_seq=opened_seq)
        else:
            refused = await client.post(GO_CHECK_PATH, headers=DESKTOP,
                                        json={**_go(receipt, session_id), "expected_opened_seq": opened_seq})
        assert (refused.status_code, refused.json()["detail"]) == (409, "anton_too_old"), refused.text
        reopened_state, reopened_seq, reason = state(ask_id)
        assert (reopened_state, reason) == ("open", "anton_too_old")
        assert reopened_seq > opened_seq
        reopened = (await client.get(f"{FACTORY_WORK_ITEMS_PATH}/{receipt['id']}/first-start", headers=START)).json()
        assert (reopened["state"], reopened["opened_seq"], reopened["pick"]["harness"]) == (
            "open", reopened_seq, "anton")
        assert reopened["launch_failure_reason"] == "anton_too_old"
        assert state(other["proposal_ask_id"])[0] == "answered"
        claude_seq = _opened_seq(factory_home, claude_receipt["proposal_ask_id"])
        claude_prepared = await _prepare_opening(client, receipt=claude_receipt, session_id=claude,
                                                 opened_seq=claude_seq)
        assert claude_prepared.status_code == 200, claude_prepared.text
        assert state(claude_receipt["proposal_ask_id"])[0] == "answered"
        clicked = await client.post(f"/api/v1/factory/asks/{ask_id}/answer", headers=START, json={
            "decision": "start", "opened_seq": reopened_seq, "pick": {**PICK, "harness": "claude_code"},
            "memory_level": None,
        })
        assert clicked.status_code == 200, clicked.text
        started = await check(client, session_id=str(uuid4()), ask_id=ask_id, expected_opened_seq=reopened_seq)
        assert started.status_code == 200, started.text


async def test_a_failure_after_the_go_commits_answers_that_the_start_is_unconfirmed(
    api, body, starts, factory_home, monkeypatch,
):
    """Once the go committed and the first turn may run, a later error that isn't a refusal answers 503
    anton_start_unconfirmed, which desktop main shows with Retry, instead of a 500 it would poll on."""
    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    session_id = str(uuid4())
    sent = []

    async def send(*, turn, ui_locale):
        sent.append(turn)

    def unwritable(**_kwargs):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(launch_routes, "start_anton_turn", send)
    monkeypatch.setattr(anton_launch, "confirm_anton_first_turn", unwritable)
    async with api as client:
        receipt = await _opening(client, body, starts)
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        response = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt, session_id))
        assert (response.status_code, response.json()["detail"]) == (503, anton_launch.ANTON_START_UNCONFIRMED)
        assert len(sent) == 1
        with Session(get_engine(factory_home.db_uri)) as db:
            assert db.get(Conversation, UUID(session_id)) is not None


@pytest.mark.parametrize("failure", ["work_item_gone", "other_owner", "chat_exists", "launched_by_another_go"])
async def test_an_anton_go_answers_the_refusals_desktop_main_acts_on(
    api, body, starts, factory_home, monkeypatch, failure,
):
    """A work item that is gone or isn't this owner's reads as closed, which releases the prepared worktree, and a
    chat that already launched reads as a used go, whose start desktop main recovers."""
    from cowork.factory import launches
    from cowork.factory.work_items import WorkItemNotFound

    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    session_id = str(uuid4())

    def gone(**_kwargs):
        raise WorkItemNotFound

    async with api as client:
        receipt = await _opening(client, body, starts)
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        if failure == "work_item_gone":
            monkeypatch.setattr(launches, "get_work_item_in_transaction", gone)
        elif failure == "other_owner":
            monkeypatch.setattr(anton_launch, "factory_owner_user_id", lambda: "another-account")
        elif failure == "chat_exists":
            with Session(get_engine(factory_home.db_uri)) as db:
                db.add(Conversation(id=UUID(session_id), project_id=UUID(body["project_id"]), topic="Launched", harness="anton"))
                db.commit()
        else:
            # Another opening's go already spent itself on this session, so the session has launched.
            other = await _opening(client, {**body, "request_id": str(uuid4())}, starts)
            with write_transaction(db_uri=factory_home.db_uri) as db:
                spent = db.get(AskRow, other["proposal_ask_id"])
                spent.launch_session_id = session_id
                db.add(spent)
        response = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt, session_id))
    expected = "go_used" if failure in ("chat_exists", "launched_by_another_go") else "go_work_item_closed"
    assert (response.status_code, response.json()["detail"]) == (409, expected)


async def test_a_cancelled_launch_never_reads_as_started(api, body, starts, factory_home, monkeypatch):
    """A launch whose start failed or ended, while its ask couldn't reopen, keeps its answered ask. Its opening
    then reads as not found, never as a used Start whose chat desktop main would open."""
    async def send(*, turn, ui_locale):
        pass

    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(launch_routes, "start_anton_turn", send)
    session_id = str(uuid4())
    async with api as client:
        receipt = await _opening(client, body, starts)
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        assert (await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt, session_id))).status_code == 200
        item_path = FACTORY_WORK_ITEMS_PATH + "/" + receipt["id"]
        params = {"ask_id": receipt["proposal_ask_id"]}
        opening = await client.get(item_path + "/launch-opening", headers=START, params=params)
        assert (opening.json()["state"], opening.json()["session_id"]) == ("used", session_id)
        with write_transaction(db_uri=factory_home.db_uri) as db:
            db.add(FactoryLaunchCancellation(session_id=session_id, ask_id=receipt["proposal_ask_id"]))
        cancelled = await client.get(item_path + "/launch-opening", headers=START, params=params)
        assert (cancelled.status_code, cancelled.json()["detail"]) == (404, "launch_opening_not_found")
        first = await client.get(item_path + "/first-start", headers=START)
        assert (first.json()["state"], first.json()["session_id"]) == ("used", None)


async def test_a_closed_items_anton_opening_reads_as_not_found(api, body, starts, factory_home):
    """A lost go answer's fence reads the opening before it fails the launch. A work item that closed has no go that
    can start, so its opening reads as not found."""
    async with api as client:
        receipt = await _opening(client, body, starts)
        opening_path = FACTORY_WORK_ITEMS_PATH + "/" + receipt["id"] + "/launch-opening"
        params = {"ask_id": receipt["proposal_ask_id"]}
        assert (await client.get(opening_path, headers=START, params=params)).json()["state"] == "approved"
        for state in sorted(CLOSED_WORK_ITEM_STATES):
            with write_transaction(db_uri=factory_home.db_uri) as db:
                db.get(FactoryWorkItemRow, receipt["id"]).state = state
            closed = await client.get(opening_path, headers=START, params=params)
            assert (closed.status_code, closed.json()["detail"]) == (404, "launch_opening_not_found"), state


@pytest.mark.parametrize("harness", ["anton", "claude_code"])
@pytest.mark.parametrize("state", ["draft", *sorted(CLOSED_WORK_ITEM_STATES)])
async def test_an_unanswered_go_checks_fence_reopens_a_first_start_only_while_its_item_is_open(
    api, body, factory_home, request, harness, state,
):
    """After an unanswered go check, desktop main fences the attempt before it reads the opening. The fence binds the
    cancellation whatever the item's state, and reopens the first start's ask only while the item is open, for an
    Anton go as for a Claude Code one."""
    pick = request.getfixturevalue("starts") if harness == "anton" else PICK
    session_id = str(uuid4())
    async with api as client:
        receipt = await _opening(client, body, pick)
        ask_id = receipt["proposal_ask_id"]
        with write_transaction(db_uri=factory_home.db_uri) as db:
            db.get(FactoryWorkItemRow, receipt["id"]).state = state
        fence = await client.post(LAUNCH_FAILED_PATH.format(session_id=session_id), headers=DESKTOP,
                                  json={"reason": "go_check_unanswered", "ask_id": ask_id})
        assert fence.status_code == 204
    with read_transaction(db_uri=factory_home.db_uri) as db:
        assert db.get(FactoryLaunchCancellation, session_id).ask_id == ask_id
        assert db.get(AskRow, ask_id).state == ("open" if state == "draft" else "answered")


async def test_a_claude_code_opening_reads_as_before_once_its_launch_is_cancelled_or_its_item_closes(
    api, body, factory_home,
):
    """Only an Anton go's opening hides a cancelled launch or a closed item. A Claude Code first start keeps naming
    its launch, as it did before Anton agents."""
    session_id = str(uuid4())
    async with api as client:
        receipt = await _opening(client, body, PICK)
        assert (await check(client, session_id=session_id, ask_id=receipt["proposal_ask_id"])).status_code == 200
        item_path = FACTORY_WORK_ITEMS_PATH + "/" + receipt["id"]
        params = {"ask_id": receipt["proposal_ask_id"]}

        async def read() -> tuple[dict, dict]:
            opening = await client.get(item_path + "/launch-opening", headers=START, params=params)
            assert opening.status_code == 200, opening.text
            return opening.json(), (await client.get(item_path + "/first-start", headers=START)).json()

        opening, first_start = await read()
        assert (opening["session_id"], first_start["session_id"]) == (session_id, session_id)
        with write_transaction(db_uri=factory_home.db_uri) as db:
            db.add(FactoryLaunchCancellation(session_id=session_id, ask_id=receipt["proposal_ask_id"]))
        assert await read() == (opening, first_start)
        with write_transaction(db_uri=factory_home.db_uri) as db:
            db.get(FactoryWorkItemRow, receipt["id"]).state = "dropped"
        assert (await read())[0] == opening


async def test_the_first_turn_replies_in_the_apps_language(api, body, starts, factory_home, monkeypatch):
    """The go check's X-Cowork-UI-Locale reaches the first turn, as a send from the window carries it."""
    from cowork.handlers import responses

    seen = []

    class Handler:
        def __init__(self, **kwargs):
            seen.append(kwargs)
            self.last_run_handle = None

        async def handle(self, body):
            async def stream():
                yield ""

            return stream()

    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(responses, "ResponsesHandler", Handler)
    session_id = str(uuid4())
    async with api as client:
        receipt = await _opening(client, body, starts)
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        response = await client.post(GO_CHECK_PATH, headers={**DESKTOP, "X-Cowork-UI-Locale": "pt-PT"},
                                     json=_go(receipt, session_id))
    # This stand-in starts no producer, so the start fails after the handler took the locale.
    assert (response.status_code, response.json()["detail"]) == (409, "anton_start_failed")
    assert seen == [{"ui_locale": "pt-BR"}]


async def test_non_streaming_request_to_a_launched_agent_records_the_call_and_preserves_its_json_answer(
    api, body, factory_home, starts, monkeypatch,
):
    from datetime import timedelta

    from anton.core.llm import provider
    from anton.core.llm.provider import StreamTextDelta
    from cowork.db import session as db_session
    from cowork.factory.measurement_writer import flush_due_requests
    from cowork.handlers.response_routing import RouteDecision
    from cowork.factory.models import FactoryRequestRecordRow, FactoryTurnRecordRow
    from cowork.harnesses.anton_harness.stream_formatter import format_responses_stream
    from tests.factory.test_anton_events import provider_call

    async def accepted(*, turn, ui_locale):
        pass

    class Harness:
        id = "anton"
        formatter = staticmethod(format_responses_stream)

        async def stream_response(self, **kwargs):
            observer = anton_events.turn_observer()
            if str(kwargs["conversation"].id) == agent:
                assert observer is not None
                observer.record_usage(provider_call("inline-request"))
            else:
                assert observer is None
            yield StreamTextDelta(text="Collected answer.")

    monkeypatch.setattr(launch_routes, "start_anton_turn", accepted)
    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    agent = str(uuid4())
    db_uri = factory_home.db_uri
    monkeypatch.setattr(db_session.settings.database, "uri", db_uri)
    async with api as client:
        receipt = await _opening(client, body, starts)
        await _prepare(client=client, receipt=receipt, session_id=agent)
        launched = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt, agent))
        assert launched.status_code == 200, launched.text

    adapter = anton_events.AntonEvents(db_uri=db_uri)
    adapter.start()
    adapter.register()
    monkeypatch.setattr(anton_events, "registered_anton_store", lambda: db_uri)
    try:
        handler = ResponsesHandler()
        handler.harness = Harness()
        reply = await handler.handle(ResponsesRequest(conversation=agent, input="Next step", stream=False,
                                                     model=starts["model"], project_id=UUID(body["project_id"])))
        assert reply.output[0].content[0].text == "Collected answer."
        assert adapter.writer.flush(timeout=5)
        flush_due_requests(db_uri=db_uri, now=datetime.now(UTC) + timedelta(minutes=5))
        with read_transaction(db_uri=db_uri) as db:
            assert db.get(FactoryRequestRecordRow, (agent, "inline-request", 0)).turn_index == 1
            assert db.get(FactoryTurnRecordRow, (agent, 1)).complete

        # A sidecar still on the pinned package finds the saved Factory agent on its next ordinary send.
        # Exercise the production capability check after this launch fixture's successful go.
        monkeypatch.setattr(anton_launch, "version", lambda _: "2.26.12.15.1rc4")
        monkeypatch.setattr(anton_launch, "installed_anton_version", installed_anton_version)
        monkeypatch.delattr(provider, "observe_usage", raising=False)
        with pytest.raises(HTTPException) as refused:
            await handler.handle(ResponsesRequest(conversation=agent, input="Next step", stream=True,
                                                  project_id=UUID(body["project_id"])))
        assert (refused.value.status_code, refused.value.detail) == (409, "anton_too_old")
        assert refused.value.headers[anton_launch.ANTON_PROBLEM_HEADER] == "missing_support"
        assert refused.value.headers[anton_launch.ANTON_INSTALLED_HEADER] == "2.26.12.15.1rc4"

        async def delegate(**kwargs):
            assert not kwargs["is_factory_anton"]
            return RouteDecision(route=DELEGATED_AGENTIC, reason="fixture"), None

        monkeypatch.setattr(handler, "_route_request", delegate)
        ordinary = await handler.handle(ResponsesRequest(conversation=str(uuid4()), input="Another task",
                                                        model=starts["model"], project_id=UUID(body["project_id"])))
        assert ordinary.output[0].content[0].text == "Collected answer."
    finally:
        adapter.close(timeout=5)
