"""An Anton go binds a real conversation and its prepared checkout before the first send."""

import asyncio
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
from cowork.factory.anton_launch import AntonTooOld, AntonWorkspaceUnavailable, anton_turn_workspace
from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH, GO_CHECK_PATH, LAUNCH_FAILED_PATH, SESSION_END_PATH
from cowork.factory.models import FactoryEventRow, FactorySessionRecordRow, FactoryWorktree
from cowork.factory.worktree_ports import session_ports
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.handlers.response_routing import DELEGATED_AGENTIC
from cowork.handlers.responses import ResponsesHandler, _start_turn
from cowork.models.conversation import Conversation
from cowork.models.message import Message
from cowork.models.project import Project
from cowork.schemas.responses import ResponsesRequest
from cowork.streaming.buffer import FileStreamBuffer
from cowork.streaming.registry import RunRegistry, TurnLifecycle, mark_question_saved
from tests._fakes import opens
from tests.factory import test_start_box
from tests.factory.test_anton_events import AntonTurnDriver
from tests.factory.test_engine_launch import _prepare
from tests.factory.test_handoff_answers import _answer, _branch_start, _gate, _only_card, _set_state, _start_item
from tests.factory.test_handoff_engine_roles import prepare
from tests.factory.test_launch_go import DESKTOP, WINDOW
from tests.factory import test_writer_relaunch
from tests.factory.test_start_box import START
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

        async def send(turn):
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


@pytest.mark.parametrize("failure", ["old_anton", "dispatch", "missing_checkout"])
async def test_an_unsuccessful_start_creates_no_orphan_chat(
    api, body, factory_home, starts, monkeypatch, failure,
):
    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    session_id = str(uuid4())
    dispatched = []

    def installed():
        raise AntonTooOld("2.1")

    async def refuse(turn):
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
        assert len(dispatched) == int(failure == "dispatch")
        with read_transaction(db_uri=factory_home.db_uri) as db:
            assert db.get(Conversation, UUID(session_id)) is None
            assert (db.get(FactorySessionRecordRow, session_id) is not None) == (failure == "dispatch")


async def test_only_factory_chats_skip_the_direct_router_and_ended_chats_refuse_a_send(
    api, body, factory_home, starts, monkeypatch,
):
    db_uri = factory_home.db_uri
    monkeypatch.setattr(anton_events, "registered_anton_store", lambda: db_uri)

    async def accepted(turn):
        pass

    monkeypatch.setattr(launch_routes, "start_anton_turn", accepted)
    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    agent = str(uuid4())
    ordinary = uuid4()
    with Session(get_engine(db_uri)) as db:
        db.add(Conversation(id=ordinary, topic="Personal chat", project_id=UUID(body["project_id"]), harness="anton"))
        db.commit()
    handler = ResponsesHandler()

    def start(cid):
        with Session(get_engine(db_uri)) as db:
            return handler._read_turn_start(
                ScopedSession(db, LOCAL_SCOPE), request=ResponsesRequest(
                    conversation=str(cid), input="Hi", harness="other", stream=True,
                ), has_disabled_connections=False,
            )

    async with api as client:
        receipt = await _opening(client, body, starts)
        await _prepare(client=client, receipt=receipt, session_id=agent)
        launched = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt, agent))
        assert launched.status_code == 200, launched.text
        assert not (await asyncio.to_thread(start, ordinary)).factory_anton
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

    async def send(turn):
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
        with pytest.raises(AntonWorkspaceUnavailable), anton_turn_workspace(
            db_uri=db_uri, conversation_id=build, project_id=body["project_id"],
        ):
            pytest.fail("Build regained Review's checkout")
        with anton_turn_workspace(db_uri=db_uri, conversation_id=review, project_id=body["project_id"]):
            ended = await client.post(SESSION_END_PATH.format(session_id=review), headers=DESKTOP)
            assert ended.status_code == 204
            early = await client.post("/api/v1/factory/worktrees/release", headers=WINDOW, json={"session_id": review})
            assert early.status_code == 409, early.text
            with read_transaction(db_uri=db_uri) as db:
                assert session_ports(session=db, session_id=review) == observed[review].ports
        with read_transaction(db_uri=db_uri) as db:
            assert not session_ports(session=db, session_id=review)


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
                assert saved.startswith("You are Start work ")
                assert saved.endswith(answer.json()["start_line"])
        finally:
            finish.set()
            await asyncio.gather(*(run.task for run in handles))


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

    monkeypatch.setattr(anton_launch, "version", lambda _: "intermediate")
    monkeypatch.setattr(anton, "ChatSessionConfig", SimpleNamespace(__dataclass_fields__={"cell_working_directory": None}))
    monkeypatch.setattr(anton, "ChatSession", SimpleNamespace())
    with pytest.raises(AntonTooOld) as version_error:
        anton_launch.installed_anton_version()
    assert version_error.value.installed == "intermediate"
    monkeypatch.setattr(anton.ChatSession, "close_worktree_backends", lambda: None, raising=False)
    with pytest.raises(AntonTooOld):
        anton_launch.installed_anton_version()
    monkeypatch.setattr(anton.ChatSessionConfig, "__dataclass_fields__", {"cell_working_directory": None, "worktree_dirs": None})
    assert anton_launch.installed_anton_version() == "intermediate"
    monkeypatch.setattr(anton.ChatSessionConfig, "__dataclass_fields__", {})
    with pytest.raises(AntonTooOld):
        anton_launch.installed_anton_version()


async def test_confined_build_and_review_require_git_storage_in_the_project(
    api, body, starts, factory_home, repository, tmp_path, monkeypatch,
):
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

    async def send(turn):
        sent.append(turn.input)

    monkeypatch.setattr(launch_routes, "start_anton_turn", send)
    set_project(separate)
    async with api as client:
        item, _ = await _start_item(client, body, "feature")
        await _gate(client, item)
        holder = None
        for role in ("build", "review"):
            agent = str(uuid4())
            card = _only_card(factory_home)
            assert card.proposal.flow_agent == role
            if role == "build":
                approved = await _branch_start(client, card, pick=starts)
            else:
                approved = await _answer(client, card, "start", pick=starts)
            assert approved.status_code == 200, approved.text
            set_project(separate)
            refused = await prepare(client, card, agent, holder)
            assert refused.status_code == 422, refused.text
            assert "Open the source repository as the Project" in refused.json()["git"]
            with read_transaction(db_uri=db_uri) as db:
                assert not session_ports(session=db, session_id=agent)
                if holder:
                    assert session_ports(session=db, session_id=holder)
            set_project(original)
            prepared = await prepare(client, card, agent, holder)
            assert prepared.status_code == 200, prepared.text
            go = _go({"proposal_ask_id": card.ask_id}, agent)
            set_project(separate)
            refused = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=go)
            assert (refused.status_code, refused.json()["detail"]) == (409, "anton_git_source_unwritable")
            with read_transaction(db_uri=db_uri) as db:
                assert db.get(Conversation, UUID(agent)) is None
            set_project(original)
            launched = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=go)
            assert launched.status_code == 200, launched.text
            assert len(sent) == (1 if role == "build" else 2)
            assert f"You are {role.capitalize()} " in sent[-1]
            assert "Your sign-off" in sent[-1] and "To hand off:" in sent[-1]
            assert sent[-1].endswith(launched.json()["start_line"])
            if role == "build":
                _set_state(factory_home, agent, "idle")
                await _gate(client, item, "sign_off")
                assert (await _answer(client, _only_card(factory_home), "sign_off")).status_code == 200
                await _gate(client, item)
                holder = agent


async def test_start_work_keeps_its_detached_revision_after_build_creates_the_branch(
    api, body, starts, factory_home, repository, monkeypatch,
):
    async def send(turn):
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
        git(folders[0], "checkout", "--detach", other)
        with pytest.raises(AntonWorkspaceUnavailable), anton_turn_workspace(
            db_uri=factory_home.db_uri, conversation_id=reader, project_id=body["project_id"],
        ):
            pytest.fail("Reader resumed at a different revision")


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

    async def send(turn):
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


async def test_restart_releases_abandoned_readers_independently(
    api, body, starts, factory_home, repository, tmp_path, monkeypatch,
):
    async def send(turn):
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
    async def refuse(turn):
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


async def test_end_before_the_first_question_never_readopts_the_empty_chat(
    api, body, starts, monkeypatch, factory_home,
):
    db_uri = factory_home.db_uri
    monkeypatch.setattr(anton_events, "registered_anton_store", lambda: db_uri)
    preparing, ended = asyncio.Event(), asyncio.Event()
    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    session_id = str(uuid4())

    async def delayed_send(turn):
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
            reply = await asyncio.wait_for(client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP), 4)
            assert reply.status_code == 204, reply.text
        finally:
            ended.set()
        result = await checking
        assert result.status_code == 409, result.text
        assert _only_card(factory_home).ask_id == receipt["proposal_ask_id"]
        with Session(get_engine(db_uri)) as db:
            assert db.get(Conversation, UUID(session_id)) is None
