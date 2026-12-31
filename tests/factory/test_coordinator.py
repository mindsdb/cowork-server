"""The coordinator starts from its panel's card, once per user and project, and its proposals start nothing alone."""

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import httpx
import pytest

from cowork import app_secret
from cowork import capability_tokens as caps
from cowork.capability_tokens import SessionScope
from cowork.coding.project_models import RepositoryResource
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import coordinator, start_box
from cowork.factory.ask_broker import get_ask_broker, reopen_launch_ask
from cowork.factory.ask_records import Ask, Proposal
from cowork.factory.contract import (
    FACTORY_COORDINATOR_PATH, FACTORY_WORK_ITEMS_PATH, HOSTED_TAB_EXIT_PATH, HOSTED_TAB_PATH, HOSTED_TABS_RESTORABLE_PATH,
    LAUNCH_FAILED_PATH, SESSION_CLOSE_CHECK_PATH, HOSTED_TAB_RELAUNCH_PATH, LAUNCH_SEQ_HEADER, SESSION_END_PATH,
    STOP_NOW_PATH,
)
from cowork.factory.coordinator import coordinator_name
from cowork.factory.credentials import MCP_PATH, MCP_TOKEN_HEADER
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.events import (
    ReasonData, SessionEnded, SessionStarted, SessionStartedData, TurnEnded, TurnEndedData, TurnStarted, TurnStartedData,
)
from cowork.factory.hooks import create_hook_app
from cowork.factory.kind_of_work import seed_kind_of_work
from cowork.factory.kind_pick_contract import FACTORY_DEFAULT_PICKS_PATH, FACTORY_START_PREFILL_PATH
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.mail import read_mail, send_mail, wait_for_mail
from cowork.factory.models import AskRow, FactoryEventRow, FactoryLaunchCancellation, FactoryWorkItemRow
from cowork.factory.records import ProposalSessionRecord, StartBoxSessionRecord, read_interventions, read_session_record
from cowork.factory.snapshot import read_factory_state
from cowork.factory.start_box import AgentProposal, propose_agent
from cowork.factory.work_item_contracts import WorkItemCreate, WorkKind
from cowork.factory.work_items import create_work_item, get_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.server import create_app
from tests.factory.test_launch_go import BEARER, DESKTOP, HANDOFF, HARNESS_VERSION, OWNER, WINDOW, check, settle_processes
from tests.factory.test_start_box import PICK, START


@pytest.fixture
def api(factory_home, factory_work_item_project, monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    monkeypatch.setattr(app_secret, "_handoff", HANDOFF)
    get_app_settings.cache_clear()
    run_factory_migrations(db_uri=factory_home.db_uri)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://127.0.0.1:8769")


def _start(project_id: str, **fields) -> dict:
    return {"request_id": str(uuid4()), "project_id": project_id, "pick": PICK, "memory_level": None, **fields}


def _kinds(factory_home) -> list[str]:
    return [event.kind for event in events_after(db_uri=factory_home.db_uri, after=0)]


def _launch_seq(factory_home, *, session_id: str) -> int:
    """The seq of the session's newest launch."""
    return [row.seq for row in events_after(db_uri=factory_home.db_uri, after=0)
            if row.session_id == session_id and row.kind == "session.launching"][-1]


def _end(factory_home, *, project_id: str, session_id: str) -> None:
    append_event(db_uri=factory_home.db_uri, event=SessionEnded(
        user_id=OWNER, project_id=project_id, session_id=session_id, harness="claude_code", source="launcher",
        data=ReasonData(reason="closed"),
    ))


@pytest.mark.parametrize(("label", "slug", "name"), [
    ("auth", "auth", "coord-auth"),
    ("My Project", "my-project", "coord-my-project"),
    ("  Q4\tlaunch  plan ", "q4", "coord-q4-launch-plan"),
    # Accents fold to their base letters, and a run of punctuation is one hyphen.
    ("Café / R&D", "cafe", "coord-cafe-r-d"),
    ("auth/service", "auth", "coord-auth-service"),
    ("Straße—Ops (EU)", "ops", "coord-strasse-ops-eu"),
    ("api_v2.1", "api", "coord-api_v2.1"),
    ("日本語", "nihongo", "coord-nihongo"),
    ("***", "", "coord-project"),
])
def test_the_coordinators_name_is_its_project_label(label, slug, name):
    assert coordinator_name(label=label, slug=slug) == name


def test_a_long_label_makes_a_bounded_name():
    assert coordinator_name(label="word " * 40, slug="long") == "coord-" + "-".join(["word"] * 13)


async def test_the_start_card_launches_one_coordinator_on_no_work_item(api, factory_home, factory_work_item_project):
    body = _start(factory_work_item_project, memory_level="warning")
    session_id = str(uuid4())
    async with api as client:
        empty = await client.get(FACTORY_COORDINATOR_PATH, params={"project_id": factory_work_item_project},
                                 headers=BEARER)
        assert empty.json() == {
            "project_id": factory_work_item_project, "name": "coord-alpha", "coordinator": None, "replies": [],
            "started": [], "lifecycle": None,
        }
        posted, replay = await asyncio.gather(*[
            client.post(FACTORY_COORDINATOR_PATH, headers=START, json=body) for _ in range(2)
        ])
        assert posted.status_code == replay.status_code == 201, posted.text
        receipt = posted.json()
        assert replay.json() == receipt
        assert receipt == {"proposal_ask_id": receipt["proposal_ask_id"], "name": "coord-alpha"}
        assert _kinds(factory_home) == ["ask.opened", "ask.answered"]
        # The go records the memory pressure the panel showed at the click.
        assert events_after(db_uri=factory_home.db_uri, after=0)[-1].data["memory_level"] == "warning"
        different = await client.post(FACTORY_COORDINATOR_PATH, headers=START, json={**body, "pick": {**PICK, "model": None}})
        assert (different.status_code, different.json()["reason"]) == (409, "start_request_conflict")

        launch = await check(client, session_id=session_id, ask_id=receipt["proposal_ask_id"])
        assert launch.status_code == 200, launch.text
        answer = launch.json()
        assert (answer["flow_agent"], answer["work_item_id"], answer["name"]) == ("coordinator", None, "coord-alpha")
        assert answer["model"] == PICK["model"]
        assert answer["start_line"].startswith('You are the coordinator for the Cowork project "alpha".')
        for tool in ("session_list", "work_item_list", "work_item_get", "session_propose"):
            assert tool in answer["start_line"]
        # A Codex tab coordinator loads no skill, so its start line carries the project pages' rules.
        for words in ("latest_findings_page_id from session_list with library_read",
                      "library_read as project:state, project:log and project:context",
                      "Add one Log entry with library_write and kind log for each close, drop, reopen or hand-off",
                      "check work_item_list's done and dropped work items against the Log",
                      "Keep Context's Repositories section equal to work_item_list's project.repositories",
                      "never write the README"):
            assert words in answer["start_line"]
        # The coordinator has no kind of work, so its plugin holds only its own skill.
        assert [skill["name"] for skill in answer["plugin_skills"]] == ["coordinator"]
        assert answer["plugin_skills"][0]["markdown"].startswith("---\nname: coordinator\n")

        panel = (await client.get(FACTORY_COORDINATOR_PATH, params={"project_id": factory_work_item_project},
                                  headers=BEARER)).json()
        assert panel["coordinator"]["session_id"] == session_id
        assert (panel["coordinator"]["name"], panel["coordinator"]["state"]) == ("coord-alpha", "starting")
        assert (panel["coordinator"]["launch_seq"], panel["coordinator"]["harness"]) == (
            _launch_seq(factory_home, session_id=session_id), "claude_code",
        )
        assert panel["coordinator"]["launched_at"]
        assert panel["replies"] == []
        # The coordinator's own start is no proposal of a coordinator.
        assert panel["started"] == []

        sent = send_mail(
            scope=_scope(factory_home, project_id=factory_work_item_project, flow_agent="coordinator"),
            session_id=session_id, to="user", subject="Work item 12", body="Build is waiting on your go.",
            in_reply_to=None,
        )
        (reply,) = (await client.get(FACTORY_COORDINATOR_PATH, params={"project_id": factory_work_item_project},
                                     headers=BEARER)).json()["replies"]
        assert {key: value for key, value in reply.items() if key != "sent_at"} == {
            "id": sent.id, "sender": "coord-alpha", "subject": "Work item 12", "body": "Build is waiting on your go.",
        }
        assert datetime.fromisoformat(reply["sent_at"]).utcoffset() == timedelta(0)

        before = _kinds(factory_home)
        second = await client.post(FACTORY_COORDINATOR_PATH, headers=START, json=_start(factory_work_item_project))
        assert (second.status_code, second.json()) == (409, {"reason": "coordinator_running"})
        assert _kinds(factory_home) == [*before, "ask.opened", "ask.opened", "ask.withdrawn"]
        stale_card = (await client.get(FACTORY_COORDINATOR_PATH, params={"project_id": factory_work_item_project},
                                       headers=BEARER)).json()["lifecycle"]
        assert (stale_card["kind"], stale_card["stage"], stale_card["session_id"]) == (
            "coordinator_replace", "offer", session_id,
        )

        _end(factory_home, project_id=factory_work_item_project, session_id=session_id)
        assert (await client.get(FACTORY_COORDINATOR_PATH, params={"project_id": factory_work_item_project},
                                 headers=BEARER)).json()["coordinator"] is None
        again = await client.post(FACTORY_COORDINATOR_PATH, headers=START, json=_start(factory_work_item_project))
        assert again.status_code == 201, again.text
    record = read_session_record(db_uri=factory_home.db_uri, session_id=session_id)
    assert isinstance(record, StartBoxSessionRecord)
    assert (record.started_by, record.flow_agent, record.work_item_id) == ("user", "coordinator", None)
    assert factory_home.rows(sql="SELECT count(*) FROM factory_work_items") == [(0,)]


@pytest.mark.parametrize("payer", ["mindshub", "own_login"])
async def test_start_replaces_a_legacy_metering_held_coordinator_ask(api, factory_home, factory_work_item_project, payer):
    async with api as client:
        request = _start(factory_work_item_project, pick={**PICK, "launch_mode": "mindshub"})
        legacy = await client.post(FACTORY_COORDINATOR_PATH, headers=START, json=request)
        old_id = legacy.json()["proposal_ask_id"]
        # Seed the open ask an older sidecar retained on its first metering refusal.
        with write_transaction(db_uri=factory_home.db_uri) as db:
            reopen_launch_ask(session=db, row=db.get(AskRow, old_id), reason="mindshub_cost_records_pending")
        start = await client.post(FACTORY_COORDINATOR_PATH, headers=START, json=_start(
            factory_work_item_project, pick={**PICK, "launch_mode": payer},
        ))
        assert start.status_code == 201, start.text
        ask_id = start.json()["proposal_ask_id"]
        assert ask_id != old_id
        go = await check(client, session_id=str(uuid4()), ask_id=ask_id)
        assert go.status_code == 200, go.text
        assert (go.json()["launch_mode"], go.json()["flow_agent"]) == (payer, "coordinator")
        params = {"project_id": factory_work_item_project}
        panel = (await client.get(FACTORY_COORDINATOR_PATH, params=params, headers=BEARER)).json()
        assert panel["coordinator"]["launch_mode"] == payer
    assert _row(old_id).state == "withdrawn"
    assert read_factory_state(db_uri=factory_home.db_uri).open_asks == []


async def test_the_project_label_names_the_coordinator(api, add_factory_project):
    project_id = add_factory_project(name="my-project", display_name="My Project")
    async with api as client:
        posted = await client.post(FACTORY_COORDINATOR_PATH, headers=START, json=_start(project_id))
        assert posted.json()["name"] == "coord-my-project"
        launch = await check(client, session_id=str(uuid4()), ask_id=posted.json()["proposal_ask_id"])
        assert launch.json()["name"] == "coord-my-project"
        assert '"My Project"' in launch.json()["start_line"]


async def test_a_coordinator_start_needs_the_window_and_an_account(api, factory_home, factory_work_item_project, monkeypatch):
    body = _start(factory_work_item_project)
    async with api as client:
        refused = await client.post(FACTORY_COORDINATOR_PATH, headers=BEARER, json=body)
        assert (refused.status_code, refused.json()["detail"]) == (403, "window_proof_required")
        assert (await client.post(FACTORY_COORDINATOR_PATH, headers=WINDOW, json=body)).status_code == 401
        missing = await client.post(FACTORY_COORDINATOR_PATH, headers=START, json=_start(str(uuid4())))
        assert (missing.status_code, missing.json()["detail"]) == (404, "project_not_found")
        for changes in ({"pick": {**PICK, "effort": "unsupported"}}, {"work_item_id": "wi_1"}, {"project_id": "alpha"},
                        {"memory_level": "unknown"}):
            assert (await client.post(FACTORY_COORDINATOR_PATH, headers=START, json={**body, **changes})).status_code == 422
        # The panel always says what memory pressure it showed, null included.
        unsaid = {key: value for key, value in body.items() if key != "memory_level"}
        assert (await client.post(FACTORY_COORDINATOR_PATH, headers=START, json=unsaid)).status_code == 422
        assert (await client.get(FACTORY_COORDINATOR_PATH, params={"project_id": str(uuid4())},
                                 headers=BEARER)).status_code == 404
        monkeypatch.delenv(FACTORY_OWNER_USER_ID_VAR)
        assert (await client.get(FACTORY_COORDINATOR_PATH, params={"project_id": factory_work_item_project},
                                 headers=BEARER)).status_code == 401
        monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
        monkeypatch.setattr(app_secret, "_handoff", None)
        refused = await client.post(FACTORY_COORDINATOR_PATH, headers=START, json=body)
        assert (refused.status_code, refused.json()["detail"]) == (403, "window_proof_required")
    assert _kinds(factory_home) == []


async def test_a_second_go_recorded_before_the_first_launch_is_refused(api, factory_home, factory_work_item_project):
    async with api as client:
        first, second = [
            (await client.post(FACTORY_COORDINATOR_PATH, headers=START, json=_start(factory_work_item_project))).json()
            for _ in range(2)
        ]
        incumbent = str(uuid4())
        assert (await check(client, session_id=incumbent, ask_id=first["proposal_ask_id"])).status_code == 200
        refused = await check(client, session_id=str(uuid4()), ask_id=second["proposal_ask_id"])
        assert (refused.status_code, refused.json()["detail"]) == (409, "coordinator_running")
        panel = await client.get(FACTORY_COORDINATOR_PATH, params={"project_id": factory_work_item_project}, headers=BEARER)
        card = panel.json()["lifecycle"]
        assert (card["kind"], card["session_id"], card["stage"]) == ("coordinator_replace", incumbent, "offer")
    assert _kinds(factory_home).count("session.launching") == 1


@pytest.mark.parametrize("reason", ["spawn_failed", "go_check_unanswered"])
async def test_a_failed_coordinator_launch_withdraws_its_ask(api, factory_home, factory_work_item_project, reason):
    """No view shows a coordinator's reopened ask, so a failed launch withdraws it, and the next start opens a fresh
    one. A Start box launch that fails reopens its card, as before."""
    async with api as client:
        body = _start(factory_work_item_project)
        first = (await client.post(FACTORY_COORDINATOR_PATH, headers=START, json=body)).json()
        session_id = str(uuid4())
        if reason == "spawn_failed":
            assert (await check(client, session_id=session_id, ask_id=first["proposal_ask_id"])).status_code == 200
        failed = await client.post(LAUNCH_FAILED_PATH.format(session_id=session_id), headers=DESKTOP,
                                   json={"reason": reason, "ask_id": first["proposal_ask_id"]})
        assert failed.status_code == 204, failed.text
        assert read_factory_state(db_uri=factory_home.db_uri).open_asks == []
        assert factory_home.rows(sql=f"SELECT state FROM asks WHERE ask_id = '{first['proposal_ask_id']}'") == [
            ("withdrawn",),
        ]
        withdrawn = [event for event in events_after(db_uri=factory_home.db_uri, after=0) if event.kind == "ask.withdrawn"]
        assert [(event.data["ask_id"], event.data["reason"]) for event in withdrawn] == [(first["proposal_ask_id"], reason)]
        assert "ask.opened" not in _kinds(factory_home)[2:], "the ask never reopens"
        refused = await check(client, session_id=str(uuid4()), ask_id=first["proposal_ask_id"])
        assert (refused.status_code, refused.json()) == (404, {"detail": "go_not_found"})
        # A retry of the same request answers its receipt and opens nothing.
        replay = await client.post(FACTORY_COORDINATOR_PATH, headers=START, json=body)
        assert (replay.status_code, replay.json()) == (201, first)
        assert read_factory_state(db_uri=factory_home.db_uri).open_asks == []

        second = (await client.post(FACTORY_COORDINATOR_PATH, headers=START, json=_start(factory_work_item_project))).json()
        assert second["proposal_ask_id"] != first["proposal_ask_id"]
        assert (await check(client, session_id=str(uuid4()), ask_id=second["proposal_ask_id"])).status_code == 200

        # The allowed twin: a failed Start box launch still reopens its card for a fresh click.
        boxed = (await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=_box(factory_work_item_project))).json()
        boxed_session = str(uuid4())
        assert (await check(client, session_id=boxed_session, ask_id=boxed["proposal_ask_id"])).status_code == 200
        await client.post(LAUNCH_FAILED_PATH.format(session_id=boxed_session), headers=DESKTOP,
                          json={"reason": "spawn_failed"})
        (card,) = read_factory_state(db_uri=factory_home.db_uri).open_asks
        assert (card.ask_id, card.launch_failure_reason) == (boxed["proposal_ask_id"], "spawn_failed")


def _box(project_id: str, *, kind: WorkKind = "small_fix") -> dict:
    return {"request_id": str(uuid4()), "project_id": project_id, "work_kind": kind, "text": "Fix the build",
            "pick": PICK, "memory_level": None}


async def test_a_start_retry_answers_from_the_stored_row_first(api, factory_home, factory_work_item_project):
    async with api as client:
        body = _start(factory_work_item_project)
        first = await client.post(FACTORY_COORDINATOR_PATH, headers=START, json=body)
        assert first.status_code == 201, first.text
        # The stored row decides the retry, so a changed body is a conflict even for a project that doesn't exist.
        moved = await client.post(FACTORY_COORDINATOR_PATH, headers=START, json={**body, "project_id": str(uuid4())})
        assert (moved.status_code, moved.json()) == (409, {"reason": "start_request_conflict"})
        # Its allowed twin: a new request for a project that doesn't exist.
        missing = await client.post(FACTORY_COORDINATOR_PATH, headers=START, json=_start(str(uuid4())))
        assert (missing.status_code, missing.json()["detail"]) == (404, "project_not_found")


def _proposal(*, factory_home, project_id: str, flow_agent: str = "start_work") -> tuple[str, str]:
    item = create_work_item(
        db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=project_id,
        item=WorkItemCreate(title="Fix the login test", work_kind="tests"),
    )
    ask_id = propose_agent(
        db_uri=factory_home.db_uri, owner=OWNER, project_id=project_id, proposed_by_session_id="coord",
        proposed_by_name="coord-alpha",
        proposal=AgentProposal(flow_agent=flow_agent, work_item_id=item.id, start_line="Work on the login test."),
    ).ask_id
    return item.id, ask_id


def _answer_path(ask_id: str) -> str:
    return f"/api/v1/factory/asks/{ask_id}/answer"


def _scope(factory_home, *, project_id: str, flow_agent: str = "coordinator") -> SessionScope:
    return SessionScope(
        db_uri=factory_home.db_uri, user_id=OWNER, project_id=project_id, work_item_id=None, harness="claude_code",
        flow_agent=flow_agent, launch_mode="own_login",
    )


async def _proposer_notices(factory_home, *, project_id: str, session_id: str = "coord") -> list[dict]:
    """The notices waiting for the proposing coordinator, which ``_proposal`` names ``coord``.
    A notice never ends a wait, so a wait right before the read returns nothing."""
    scope = _scope(factory_home, project_id=project_id)
    assert await wait_for_mail(scope=scope, session_id=session_id, timeout_seconds=0) == []
    return list(read_mail(scope=scope, session_id=session_id, unread_only=True))


async def test_not_now_closes_the_proposal_with_no_go(api, factory_home, factory_work_item_project):
    item_id, ask_id = _proposal(factory_home=factory_home, project_id=factory_work_item_project)
    async with api as client:
        (card,) = read_factory_state(db_uri=factory_home.db_uri).open_asks
        not_now = {"decision": "not_now", "opened_seq": card.opened_seq}
        assert (await client.post(_answer_path(ask_id), headers=BEARER, json=not_now)).status_code == 403
        assert (await client.post(_answer_path(ask_id), headers=WINDOW, json=not_now)).status_code == 401
        stale = await client.post(_answer_path(ask_id), headers=START, json={**not_now, "opened_seq": card.opened_seq + 1})
        assert stale.status_code == 409
        before = _kinds(factory_home)
        answered = await client.post(_answer_path(ask_id), headers=START, json=not_now)
        assert (answered.status_code, answered.json()["state"]) == (200, "answered"), answered.text
        assert read_factory_state(db_uri=factory_home.db_uri).open_asks == []
        assert factory_home.rows(sql=f"SELECT decision, go_recorded_at FROM asks WHERE ask_id = '{ask_id}'") == [
            ("not_now", None),
        ]
        assert (await check(client, session_id=str(uuid4()), ask_id=ask_id)).status_code == 404
        start = {"decision": "start", "opened_seq": card.opened_seq, "pick": PICK, "memory_level": None}
        closed = await client.post(_answer_path(ask_id), headers=START, json=start)
        assert (closed.status_code, closed.json()) == (409, {"reason": "ask_closed"})
        again = await client.post(_answer_path(ask_id), headers=START, json=not_now)
        assert (again.status_code, again.json()) == (409, {"reason": "ask_closed"})
        panel = await client.get(FACTORY_COORDINATOR_PATH, params={"project_id": factory_work_item_project},
                                 headers=BEARER)
        assert panel.json()["started"] == []
    # Not now wrote its answer and nothing else, and none of the refused calls after it wrote anything.
    assert _kinds(factory_home)[len(before):] == ["ask.answered"]
    (notice,) = await _proposer_notices(factory_home, project_id=factory_work_item_project)
    assert (notice["kind"], notice["from"], notice["subject"]) == ("notice", None, f"start_work on {item_id} not started")
    assert notice["body"] == f"The user chose Not now on your proposal {ask_id}, start_work on {item_id}. Nothing started."


def _spawned(session_id: str) -> dict:
    return {
        "harness_session_id": session_id, "pid": 4242, "cwd": "/work/wt", "worktree": None, "extra_dirs": [],
        "resume_effort": None, "permission_pick": None, "cowork_tools": "flags",
    }


async def test_end_agent_ends_the_coordinator_on_no_work_item(api, factory_home, factory_work_item_project, monkeypatch):
    """The coordinator's own ``session_close``, End agent's close check and desktop main's end all take an agent
    on no work item. The end frees the project for a new coordinator, and the ended process can't register again."""
    monkeypatch.setattr(caps, "_records", {})
    session_id = str(uuid4())
    tab = HOSTED_TAB_PATH.format(session_id=session_id)
    async with api as client:
        posted = await client.post(FACTORY_COORDINATOR_PATH, headers=START, json=_start(factory_work_item_project))
        launch = await check(client, session_id=session_id, ask_id=posted.json()["proposal_ask_id"])
        assert launch.status_code == 200, launch.text
        assert (await client.put(tab, headers=DESKTOP, json=_spawned(session_id))).status_code == 204
        (launch_seq,) = [row.seq for row in events_after(db_uri=factory_home.db_uri, after=0)
                         if row.session_id == session_id and row.kind == "session.launching"]
        scope = replace(_scope(factory_home, project_id=factory_work_item_project), launch_seq=launch_seq)
        token = caps.mint(purpose="mcp", session_id=session_id, scope=scope)
        hooks = httpx.ASGITransport(app=create_hook_app(db_uri=factory_home.db_uri))
        async with httpx.AsyncClient(transport=hooks, base_url="http://cowork") as agent:
            called = await agent.post(MCP_PATH, headers={MCP_TOKEN_HEADER: token}, json={
                "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "session_close", "arguments": {}},
            })
        result = called.json()["result"]
        assert result["isError"] is False, result
        assert json.loads(result["content"][0]["text"]) == {"closed": False, "needs_confirm": True, "open_asks": []}
        (request,) = [ask for ask in read_factory_state(db_uri=factory_home.db_uri).open_asks
                      if ask.kind == "session_close"]
        assert (request.session_id, request.work_item_id, request.summary) == (session_id, None, "End Coordinator?")

        close_check = await client.get(SESSION_CLOSE_CHECK_PATH.format(session_id=session_id), headers=BEARER)
        assert close_check.status_code == 200, close_check.text
        assert (close_check.json()["name"], close_check.json()["open_asks"]) == ("coord-alpha", [])
        end = await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP, json={"ask_ids": []})
        assert end.status_code == 204, end.text

        panel = await client.get(FACTORY_COORDINATOR_PATH, params={"project_id": factory_work_item_project},
                                 headers=BEARER)
        assert panel.json()["coordinator"] is None
        respawn = await client.put(tab, headers=DESKTOP, json=_spawned(session_id))
        assert (respawn.status_code, respawn.json()) == (404, {"detail": "launch_ended"})
        again = await client.post(FACTORY_COORDINATOR_PATH, headers=START, json=_start(factory_work_item_project))
        assert again.status_code == 201, again.text
    (ended,) = [row for row in events_after(db_uri=factory_home.db_uri, after=0)
                if row.session_id == session_id and row.kind == "session.ended"]
    assert (ended.source, ended.work_item_id, ended.data["reason"]) == ("launcher", None, "end_agent")
    assert factory_home.rows(sql=f"SELECT state, decision FROM asks WHERE ask_id = '{request.ask_id}'") == [
        ("answered", "end_agent"),
    ]
    assert [(entry.kind, entry.actor) for entry in read_interventions(db_uri=factory_home.db_uri, session_id=session_id)] == [
        ("end", "user"),
    ]
    state = read_factory_state(db_uri=factory_home.db_uri, owner_user_id=OWNER)
    (row,) = [row for row in state.sessions if row.session_id == session_id]
    assert (row.work_item_id, row.group) == (None, "ended")
    # The Agents list's cost reads the coordinator's run rollup as it reads any agent's.
    (cost,) = state.session_costs
    assert (cost.session_id, cost.usd_priced, cost.unpriced_requests, cost.working_seconds) == (session_id, 0, 0, 0)


async def _stopped_coordinator(client, factory_home, project_id: str, *, payer: str = "own_login") -> str:
    """A coordinator that started, ran a turn and took the user's Stop, its process still registered."""
    session_id = str(uuid4())
    posted = await client.post(FACTORY_COORDINATOR_PATH, headers=START,
                               json=_start(project_id, pick={**PICK, "launch_mode": payer}))
    launch = await check(client, session_id=session_id, ask_id=posted.json()["proposal_ask_id"])
    assert launch.status_code == 200, launch.text
    spawned = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=DESKTOP, json=_spawned(session_id))
    assert spawned.status_code == 204
    scope = dict(user_id=OWNER, project_id=project_id, session_id=session_id, harness="claude_code", source="hook")
    for event in (TurnStarted(**scope, data=TurnStartedData(turn_index=1, opened_by="user")),
                  TurnEnded(**scope, data=TurnEndedData(turn_index=1, reason="stop"))):
        append_event(db_uri=factory_home.db_uri, event=event)
    stopped = await client.post(STOP_NOW_PATH, headers=DESKTOP, json={"session_id": session_id})
    assert stopped.status_code == 200, stopped.text
    await settle_processes(client=client, batch=stopped.json())
    return session_id


async def _exited(client, *, session_id: str, seq: int, quitting: bool, exit_code: int | None) -> None:
    posted = await client.post(HOSTED_TAB_EXIT_PATH.format(session_id=session_id),
                               headers={**DESKTOP, LAUNCH_SEQ_HEADER: str(seq)},
                               json={"quitting": quitting, "exit_code": exit_code, "pid": 4242})
    assert posted.status_code == 204, posted.text


async def _resumed(client, *, session_id: str, seq: int) -> httpx.Response:
    return await client.post(
        HOSTED_TAB_RELAUNCH_PATH.format(session_id=session_id), headers={**DESKTOP, LAUNCH_SEQ_HEADER: str(seq)},
        json={"intent": "resume", "harness_version": HARNESS_VERSION, "telemetry": "cowork"},
    )


@pytest.mark.parametrize("payer", ["own_login", "mindshub"])
async def test_a_resume_brings_a_stopped_coordinator_back_out_of_stopped_and_a_quit_then_restores_it(
    api, factory_home, factory_work_item_project, payer,
):
    """Stop keeps the coordinator's launch open, so the panel still reads it, Stopped, with the seq and harness
    that a relaunch with intent ``resume`` takes to bring it back on its own conversation. The Resume is the
    user's go, so the coordinator leaves Stopped and waits at its prompt, and a quit then leaves it for the next
    start's restore."""
    params = {"project_id": factory_work_item_project}
    async with api as client:
        session_id = await _stopped_coordinator(client, factory_home, factory_work_item_project, payer=payer)

        coordinator = (await client.get(FACTORY_COORDINATOR_PATH, params=params, headers=BEARER)).json()["coordinator"]
        assert {key: value for key, value in coordinator.items() if key != "launched_at"} == {
            "session_id": session_id, "name": "coord-alpha", "state": "stopped",
            "launch_seq": _launch_seq(factory_home, session_id=session_id), "harness": "claude_code",
            "launch_mode": payer, "left_stopped": False,
        }
        resumed = await _resumed(client, session_id=session_id, seq=coordinator["launch_seq"])
        assert resumed.status_code == 200, resumed.text
        assert resumed.json()["launch_mode"] == payer
        again = (await client.get(FACTORY_COORDINATOR_PATH, params=params, headers=BEARER)).json()["coordinator"]
        assert resumed.json()["launch_seq"] == again["launch_seq"] > coordinator["launch_seq"]
        assert (again["session_id"], again["state"], again["harness"]) == (session_id, "starting", "claude_code")

        seq = again["launch_seq"]
        respawned = await client.put(HOSTED_TAB_PATH.format(session_id=session_id),
                                     headers={**DESKTOP, LAUNCH_SEQ_HEADER: str(seq)}, json=_spawned(session_id))
        assert respawned.status_code == 204, respawned.text
        append_event(db_uri=factory_home.db_uri, event=SessionStarted(
            user_id=OWNER, project_id=factory_work_item_project, session_id=session_id, harness="claude_code",
            source="hook", harness_session_id=session_id, data=SessionStartedData(cwd="/work/wt"),
        ))
        back = (await client.get(FACTORY_COORDINATOR_PATH, params=params, headers=BEARER)).json()["coordinator"]
        assert (back["state"], back["launch_seq"]) == ("idle", seq)

        await _exited(client, session_id=session_id, seq=seq, quitting=True, exit_code=None)
        listed = await client.get(HOSTED_TABS_RESTORABLE_PATH, headers=DESKTOP)
    assert listed.status_code == 200, listed.text
    assert [(tab["session_id"], tab["launch_seq"], tab["state"]) for tab in listed.json()["tabs"]] == [
        (session_id, seq, "idle"),
    ]


async def test_coordinator_payer_changes_only_when_the_target_process_registers(
    api, factory_home, factory_work_item_project,
):
    project_id = factory_work_item_project
    async with api as client:
        async def coordinator():
            panel = await client.get(FACTORY_COORDINATOR_PATH, params={"project_id": project_id}, headers=BEARER)
            return panel.json()["coordinator"]

        session_id = await _stopped_coordinator(client, factory_home, project_id, payer="mindshub")
        seq = (await coordinator())["launch_seq"]
        switched = await client.post(
            HOSTED_TAB_RELAUNCH_PATH.format(session_id=session_id),
            headers={**DESKTOP, **WINDOW, LAUNCH_SEQ_HEADER: str(seq)},
            json={"intent": "resume", "harness_version": HARNESS_VERSION, "telemetry": "cowork", "launch_mode": "own_login"},
        )
        assert switched.status_code == 200, switched.text
        next_seq = switched.json()["launch_seq"]
        assert switched.json()["launch_mode"] == "own_login" and next_seq > seq
        pending = await coordinator()
        assert (pending["session_id"], pending["launch_seq"], pending["launch_mode"]) == (session_id, next_seq, "mindshub")
        assert (await _resumed(client, session_id=session_id, seq=seq)).status_code == 412
        spawned = await client.put(HOSTED_TAB_PATH.format(session_id=session_id),
                                   headers={**DESKTOP, LAUNCH_SEQ_HEADER: str(next_seq)}, json=_spawned(session_id))
        assert spawned.status_code == 204, spawned.text
        assert (await coordinator())["launch_mode"] == "own_login"


async def test_a_coordinator_launched_before_payer_tracking_defaults_to_personal(api, factory_home, factory_work_item_project):
    async with api as client:
        start = await client.post(FACTORY_COORDINATOR_PATH, headers=START, json=_start(factory_work_item_project))
        launch = await check(client, session_id=str(uuid4()), ask_id=start.json()["proposal_ask_id"])
        assert launch.status_code == 200, launch.text
        with write_transaction(db_uri=factory_home.db_uri) as db:
            old = db.get(FactoryEventRow, launch.json()["launch_seq"])
            old.data = {key: value for key, value in old.data.items() if key != "launch_mode"}
        panel = await client.get(FACTORY_COORDINATOR_PATH, params={"project_id": factory_work_item_project}, headers=BEARER)
        assert panel.json()["coordinator"]["launch_mode"] == "own_login"


@pytest.mark.parametrize("payer", ["own_login", "mindshub"])
async def test_a_coordinator_whose_process_failed_while_cowork_ran_is_still_the_projects_one(
    api, factory_home, factory_work_item_project, payer,
):
    """A Stopped coordinator whose process exits with an error while Cowork runs closes its launch, but its row
    still offers Resume, so the read answers it, Failed, with the launch a resume names, and the start route
    refuses a second coordinator beside it."""
    params = {"project_id": factory_work_item_project}
    async with api as client:
        session_id = await _stopped_coordinator(client, factory_home, factory_work_item_project, payer=payer)
        seq = _launch_seq(factory_home, session_id=session_id)
        await _exited(client, session_id=session_id, seq=seq, quitting=False, exit_code=1)

        coordinator = (await client.get(FACTORY_COORDINATOR_PATH, params=params, headers=BEARER)).json()["coordinator"]
        assert (coordinator["session_id"], coordinator["state"], coordinator["launch_seq"]) == (session_id, "failed", seq)
        assert coordinator["launch_mode"] == payer
        second = await client.post(FACTORY_COORDINATOR_PATH, headers=START, json=_start(factory_work_item_project))
        assert (second.status_code, second.json()) == (409, {"reason": "coordinator_running"})
        resumed = await _resumed(client, session_id=session_id, seq=seq)
    assert resumed.status_code == 200, resumed.text
    assert resumed.json()["launch_mode"] == payer


async def test_a_coordinator_that_exited_cleanly_leaves_the_project_without_one(
    api, factory_home, factory_work_item_project,
):
    """A clean exit is the coordinator's end and offers no Resume, so the read answers no coordinator, and the
    start route starts a new one."""
    params = {"project_id": factory_work_item_project}
    async with api as client:
        session_id = await _stopped_coordinator(client, factory_home, factory_work_item_project)
        await _exited(client, session_id=session_id, seq=_launch_seq(factory_home, session_id=session_id),
                      quitting=False, exit_code=0)
        read = (await client.get(FACTORY_COORDINATOR_PATH, params=params, headers=BEARER)).json()
        second = await client.post(FACTORY_COORDINATOR_PATH, headers=START, json=_start(factory_work_item_project))
    assert read["coordinator"] is None
    assert second.status_code == 201, second.text


async def test_a_failed_coordinator_whose_launch_was_cancelled_is_not_the_projects_one(
    api, factory_home, factory_work_item_project,
):
    """A cancelled launch is never relaunched, so a failed coordinator whose launch was cancelled has no Resume
    to offer: the read answers no coordinator, as ``coordinator_lifecycle.current_launch`` skips that launch too,
    and the start route starts a new one."""
    params = {"project_id": factory_work_item_project}
    async with api as client:
        session_id = await _stopped_coordinator(client, factory_home, factory_work_item_project)
        await _exited(client, session_id=session_id, seq=_launch_seq(factory_home, session_id=session_id),
                      quitting=False, exit_code=1)
        with write_transaction(db_uri=factory_home.db_uri) as db:
            db.add(FactoryLaunchCancellation(session_id=session_id, ask_id="cancelled-go"))
        read = (await client.get(FACTORY_COORDINATOR_PATH, params=params, headers=BEARER)).json()
        second = await client.post(FACTORY_COORDINATOR_PATH, headers=START, json=_start(factory_work_item_project))
    assert read["coordinator"] is None
    assert second.status_code == 201, second.text


async def test_start_on_a_first_agent_proposal_launches_it_as_proposed(api, factory_home, factory_work_item_project):
    item_id, ask_id = _proposal(factory_home=factory_home, project_id=factory_work_item_project)
    session_id = str(uuid4())
    async with api as client:
        (card,) = read_factory_state(db_uri=factory_home.db_uri).open_asks
        start = {"decision": "start", "opened_seq": card.opened_seq, "pick": PICK, "memory_level": None}
        assert (await client.post(_answer_path(ask_id), headers=START, json=start)).status_code == 200
        # The agent has no name until the go check launches it.
        assert await _proposer_notices(factory_home, project_id=factory_work_item_project) == []
        launch = await check(client, session_id=session_id, ask_id=ask_id)
        assert launch.status_code == 200, launch.text
        assert (launch.json()["flow_agent"], launch.json()["work_item_id"]) == ("start_work", item_id)
        assert launch.json()["start_line"] == "Work on the login test."
        # Its process isn't running yet, so no "started" notice either.
        assert await _proposer_notices(factory_home, project_id=factory_work_item_project) == []
        for _ in range(2):
            spawned = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=DESKTOP,
                                       json=_spawned(session_id))
            assert spawned.status_code == 204, spawned.text
        # A Start box start of another work item is no coordinator's proposal.
        boxed = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={
            "request_id": str(uuid4()), "project_id": factory_work_item_project, "work_kind": "small_fix",
            "text": "Fix the build", "pick": PICK, "memory_level": None,
        })
        assert boxed.status_code == 201, boxed.text
        boxed_launch = await check(client, session_id=str(uuid4()), ask_id=boxed.json()["proposal_ask_id"])
        assert boxed_launch.status_code == 200, boxed_launch.text
        panel = (await client.get(FACTORY_COORDINATOR_PATH, params={"project_id": factory_work_item_project},
                                  headers=BEARER)).json()
    (started,) = panel["started"]
    assert {key: value for key, value in started.items() if key != "started_at"} == {
        "ask_id": ask_id, "flow_agent": "start_work", "work_item_id": item_id, "work_item_title": "Fix the login test",
    }
    assert datetime.fromisoformat(started["started_at"]).utcoffset() == timedelta(0)
    name = launch.json()["name"]
    (notice,) = await _proposer_notices(factory_home, project_id=factory_work_item_project)
    assert (notice["kind"], notice["subject"]) == ("notice", f"{name} started")
    assert notice["body"] == f"The user started {name}, start_work on {item_id}, from your proposal {ask_id}."
    assert "claude" not in json.dumps(notice)
    record = read_session_record(db_uri=factory_home.db_uri, session_id=session_id)
    assert isinstance(record, ProposalSessionRecord)
    assert (record.started_by, record.flow_agent, record.work_item_id) == ("proposal", "start_work", item_id)
    item = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=item_id)
    assert (item.state, item.flow_step, item.session_ids) == ("in_progress", "start_work", [session_id])


async def test_the_coordinator_and_its_proposals_open_on_no_kind_of_work_and_launch_at_the_shells_effort(
    api, factory_home, factory_work_item_project,
):
    """The coordinator has no kind of work, so its start card carries no ``opening`` and a request that names one
    fails validation. A coordinator's proposal opens on Claude Code's defaults with no kind of work, here its
    recommendation, never on the kind-of-work table's picks for its work item's kind. Both launches record that
    prefill as what the card opened on, and the effort the user's shell exports as what launched, as every Claude
    Code go does."""
    seed_kind_of_work(db_uri=factory_home.db_uri, owner=OWNER)
    docs = create_work_item(
        db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=factory_work_item_project,
        item=WorkItemCreate(title="Update the guide", work_kind="docs"),
    )
    # The Docs row ships in Auto, so a new Docs work item starts in Auto and its opening says so.
    recommended = {**PICK, "model": "opus"}
    table_pick = {"harness": "claude_code", "launch_mode": "own_login", "model": "sonnet", "effort": "low",
                  "ultracode": False, "mode": "auto"}
    async with api as client:
        # The table holds a Claude Code pick for the item's kind, which a Start box start would open on.
        prefill = await client.get(FACTORY_START_PREFILL_PATH, headers=START,
                                   params={"work_kind": "docs", "project_id": factory_work_item_project})
        assert prefill.json() == {"prefill_source": "kind_of_work_table", "prefill": table_pick}
        refused = await client.post(FACTORY_COORDINATOR_PATH, headers=START, json=_start(
            factory_work_item_project, opening=prefill.json(),
        ))
        assert refused.status_code == 422
        assert _kinds(factory_home) == ["work_item.created"]

        posted = await client.post(FACTORY_COORDINATOR_PATH, headers=START,
                                   json=_start(factory_work_item_project, pick=recommended))
        assert posted.status_code == 201, posted.text
        coordinator_session = str(uuid4())
        launch = await check(client, session_id=coordinator_session, ask_id=posted.json()["proposal_ask_id"],
                             shell_effort_override="low")
        assert (launch.status_code, launch.json()["effort"]) == (200, PICK["effort"]), launch.text

        ask_id = _propose(factory_home, project_id=factory_work_item_project, work_item_id=docs.id)
        (card,) = read_factory_state(db_uri=factory_home.db_uri).open_asks
        assert (card.proposal.harness, card.proposal.launch_mode, card.proposal.model, card.proposal.effort) == (
            "claude_code", "own_login", recommended["model"], PICK["effort"],
        )
        assert (await _start_card(client, ask_id=ask_id, pick=recommended)).status_code == 200
        proposed_session = str(uuid4())
        launch = await check(client, session_id=proposed_session, ask_id=ask_id, shell_effort_override="low")
        assert (launch.status_code, launch.json()["effort"]) == (200, PICK["effort"]), launch.text
    for session_id in (coordinator_session, proposed_session):
        record = read_session_record(db_uri=factory_home.db_uri, session_id=session_id).launch
        assert (record.prefill_source, record.prefill.model, record.prefill.effort) == (
            "recommended", recommended["model"], PICK["effort"],
        )
        assert (record.launched.model, record.launched.effort, record.took) == (recommended["model"], "low", "prefill")
    of_coordinator, of_proposal = [
        event.data for event in events_after(db_uri=factory_home.db_uri, after=0) if event.kind == "ask.answered"
    ]
    # The coordinator's own start has no work item and keeps no opening. Its proposal's answer carries the opening
    # the card showed, as a hand-off's does.
    assert not {"work_kind", "prefill", "prefill_source"} & of_coordinator.keys()
    assert (of_proposal["work_kind"], of_proposal["prefill_source"], of_proposal["prefill"]) == ("docs", "recommended", {
        "harness": "claude_code", "launch_mode": "own_login", "model": recommended["model"], "effort": PICK["effort"],
        "ultracode": False, "mode": "manual",
    })


SONNET_LOW = {"model": "claude-sonnet-5-5", "effort": "low", "ultracode": False}


@pytest.mark.parametrize(("saved", "pick", "opened_on", "took"), [
    (None, {**PICK, "effort": "medium"}, ("recommended", "opus", PICK["effort"]), "own_pick"),
    (SONNET_LOW, SONNET_LOW, ("user_default", "claude-sonnet-5-5", "low"), "prefill"),
    (SONNET_LOW, PICK, ("user_default", "claude-sonnet-5-5", "low"), "own_pick"),
    # A saved line with nothing picked keeps Claude Code's own model and effort.
    ({"model": None, "effort": None, "ultracode": False}, PICK, ("harness_default", None, None), "own_pick"),
])
async def test_the_coordinators_launch_records_the_defaults_its_card_opened_on(
    api, factory_home, factory_work_item_project, saved, pick, opened_on, took,
):
    """The coordinator's card opens on the user's default pick for its harness, or else on the harness's
    recommendation, and its launch says whether the start kept them."""
    async with api as client:
        if saved is not None:
            put = await client.put(f"{FACTORY_DEFAULT_PICKS_PATH}/claude_code", headers=START, json=saved)
            assert put.status_code == 200, put.text
        posted = await client.post(FACTORY_COORDINATOR_PATH, headers=START, json=_start(factory_work_item_project, pick=pick))
        assert posted.status_code == 201, posted.text
        session_id = str(uuid4())
        launch = await check(client, session_id=session_id, ask_id=posted.json()["proposal_ask_id"])
        assert launch.status_code == 200, launch.text
    record = read_session_record(db_uri=factory_home.db_uri, session_id=session_id).launch
    assert (record.prefill_source, record.prefill.model, record.prefill.effort) == opened_on
    assert (record.launched.model, record.launched.effort, record.took) == (pick["model"], pick["effort"], took)


@pytest.mark.parametrize(("saved", "pick", "opened_on", "took"), [
    (None, {**PICK, "effort": "medium"}, ("recommended", "opus", PICK["effort"]), "own_pick"),
    (SONNET_LOW, SONNET_LOW, ("user_default", "claude-sonnet-5-5", "low"), "prefill"),
    # A saved line with nothing picked keeps Claude Code's own model and effort.
    ({"model": None, "effort": None, "ultracode": False}, PICK, ("harness_default", None, None), "own_pick"),
])
async def test_a_coordinators_proposal_opens_on_claude_codes_defaults_and_its_launch_records_them(
    api, factory_home, factory_work_item_project, saved, pick, opened_on, took,
):
    """The proposal's card opens on the user's default pick for Claude Code, or else on its recommendation. The
    model and effort the coordinator suggests stay stored with the proposal and change neither the card's picks nor
    the launch's record."""
    item = create_work_item(
        db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=factory_work_item_project,
        item=WorkItemCreate(title="Fix the export", work_kind="small_fix"),
    )
    async with api as client:
        if saved is not None:
            put = await client.put(f"{FACTORY_DEFAULT_PICKS_PATH}/claude_code", headers=START, json=saved)
            assert put.status_code == 200, put.text
        ask_id = propose_agent(
            db_uri=factory_home.db_uri, owner=OWNER, project_id=factory_work_item_project,
            proposed_by_session_id="coord", proposed_by_name="coord-name",
            proposal=AgentProposal(flow_agent="start_work", work_item_id=item.id, start_line="Work on it.",
                                   recommended_model="claude-haiku-5-5", recommended_effort="max"),
        ).ask_id
        (card,) = read_factory_state(db_uri=factory_home.db_uri).open_asks
        source, model, effort = opened_on
        assert (card.proposal.harness, card.proposal.launch_mode, card.proposal.model, card.proposal.effort) == (
            "claude_code", "own_login", model, effort,
        )
        assert (card.proposal.recommended_model, card.proposal.recommended_effort) == ("claude-haiku-5-5", "max")
        assert (await _start_card(client, ask_id=ask_id, pick=pick)).status_code == 200
        session_id = str(uuid4())
        launch = await check(client, session_id=session_id, ask_id=ask_id)
        assert launch.status_code == 200, launch.text
    record = read_session_record(db_uri=factory_home.db_uri, session_id=session_id).launch
    assert (record.prefill_source, record.prefill.model, record.prefill.effort) == opened_on
    assert (record.launched.model, record.launched.effort, record.took) == (pick["model"], pick["effort"], took)
    assert record.recommended is None


@pytest.mark.parametrize("flow_agent", ["build", "review", "debug", "answer"])
async def test_start_on_a_later_agent_proposal_stays_refused(api, factory_home, factory_work_item_project, flow_agent):
    _, ask_id = _proposal(factory_home=factory_home, project_id=factory_work_item_project, flow_agent=flow_agent)
    async with api as client:
        (card,) = read_factory_state(db_uri=factory_home.db_uri).open_asks
        start = {"decision": "start", "opened_seq": card.opened_seq, "pick": PICK, "memory_level": None}
        refused = await client.post(_answer_path(ask_id), headers=START, json=start)
        assert (refused.status_code, refused.json()["detail"]) == (422, "unsupported_start_proposal")
        assert (await check(client, session_id=str(uuid4()), ask_id=ask_id)).status_code == 404
    assert [card.ask_id for card in read_factory_state(db_uri=factory_home.db_uri).open_asks] == [ask_id]


def test_a_proposal_for_another_projects_work_item_opens_nothing(factory_home, factory_work_item_project, add_factory_project):
    run_factory_migrations(db_uri=factory_home.db_uri)
    item = create_work_item(
        db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=add_factory_project(name="beta"),
        item=WorkItemCreate(title="Elsewhere"),
    )
    with pytest.raises(start_box.WorkItemNotFound):
        propose_agent(
            db_uri=factory_home.db_uri, owner=OWNER, project_id=factory_work_item_project, proposed_by_session_id="coord",
            proposed_by_name="coord-alpha",
            proposal=AgentProposal(flow_agent="build", work_item_id=item.id, start_line="Build."),
        )
    assert factory_home.rows(sql="SELECT count(*) FROM asks") == [(0,)]


async def _start_card(client, *, ask_id: str, pick=None) -> httpx.Response:
    row = _row(ask_id)
    start = {"decision": "start", "opened_seq": row.opened_seq, "pick": PICK if pick is None else pick, "memory_level": None}
    return await client.post(_answer_path(ask_id), headers=START, json=start)


def _row(ask_id: str) -> AskRow:
    with read_transaction(db_uri=get_app_settings().database.uri) as db:
        return db.get(AskRow, ask_id)


def _set_state(db_uri: str, work_item_id: str, state: str) -> None:
    with write_transaction(db_uri=db_uri) as db:
        db.get(FactoryWorkItemRow, work_item_id).state = state


def _propose(
    factory_home, *, project_id: str, work_item_id: str, flow_agent: str = "start_work", by: str = "coord",
) -> str:
    return propose_agent(
        db_uri=factory_home.db_uri, owner=OWNER, project_id=project_id, proposed_by_session_id=by,
        proposed_by_name=f"{by}-name",
        proposal=AgentProposal(flow_agent=flow_agent, work_item_id=work_item_id, start_line="Work on it."),
    ).ask_id


async def test_a_failed_launch_leaves_no_started_notice(api, factory_home, factory_work_item_project):
    """The notice waits for the launched agent's process, so a launch that fails before it says nothing started."""
    _, ask_id = _proposal(factory_home=factory_home, project_id=factory_work_item_project)
    session_id = str(uuid4())
    async with api as client:
        assert (await _start_card(client, ask_id=ask_id)).status_code == 200
        assert (await check(client, session_id=session_id, ask_id=ask_id)).status_code == 200
        failed = await client.post(LAUNCH_FAILED_PATH.format(session_id=session_id), headers=DESKTOP,
                                   json={"reason": "worktree_failed"})
        assert failed.status_code == 204, failed.text
        # The failed launch can't register a process afterwards.
        late = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=DESKTOP, json=_spawned(session_id))
        assert late.status_code == 404
        assert await _proposer_notices(factory_home, project_id=factory_work_item_project) == []

        # The reopened card starts again, and that launch's process leaves the one notice.
        assert (await _start_card(client, ask_id=ask_id)).status_code == 200
        retry = str(uuid4())
        launch = await check(client, session_id=retry, ask_id=ask_id)
        assert launch.status_code == 200, launch.text
        assert (await client.put(HOSTED_TAB_PATH.format(session_id=retry), headers=DESKTOP,
                                 json=_spawned(retry))).status_code == 204
    (notice,) = await _proposer_notices(factory_home, project_id=factory_work_item_project)
    assert notice["subject"] == f"{launch.json()['name']} started"


@pytest.mark.parametrize(("kind", "flow_agent", "allowed"), [
    ("tests", "start_work", True), ("pr_review", "pr_review", True),
    ("feature", "pr_review", False), ("pr_review", "start_work", False), (None, "start_work", False),
], ids=["start_work_on_tests", "pr_review_on_pr_review", "pr_review_on_feature", "start_work_on_pr_review", "no_kind"])
async def test_start_follows_the_drafts_first_agent(api, factory_home, factory_work_item_project, kind, flow_agent, allowed):
    """A coordinator's proposal starts only the first agent of the Draft's kind, as the Start box does. A Draft with
    no kind waits for its kind."""
    item = create_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=factory_work_item_project,
                            item=WorkItemCreate(title="Fix the login test", work_kind=kind))
    ask_id = _propose(factory_home, project_id=factory_work_item_project, work_item_id=item.id, flow_agent=flow_agent)
    async with api as client:
        answered = await _start_card(client, ask_id=ask_id)
        if allowed:
            assert answered.status_code == 200, answered.text
            assert (await check(client, session_id=str(uuid4()), ask_id=ask_id)).status_code == 200
        else:
            assert (answered.status_code, answered.json()) == (422, {"detail": "unsupported_start_proposal"})
            assert _row(ask_id).state == "open" and _row(ask_id).go_recorded_at is None
    state = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=item.id)
    assert (state.state, state.flow_step) == (("in_progress", flow_agent) if allowed else ("draft", "start_work"))


@pytest.mark.parametrize("state", ["done", "dropped", "combined", "in_progress"])
async def test_start_on_a_proposal_for_an_item_past_draft_is_refused(api, factory_home, factory_work_item_project, state):
    item_id, ask_id = _proposal(factory_home=factory_home, project_id=factory_work_item_project)
    _set_state(factory_home.db_uri, item_id, state)
    async with api as client:
        refused = await _start_card(client, ask_id=ask_id)
    assert (refused.status_code, refused.json()) == (422, {"detail": "unsupported_start_proposal"})
    assert _row(ask_id).go_recorded_at is None


async def test_a_second_first_agent_on_the_same_draft_is_refused(api, factory_home, factory_work_item_project):
    """Two Start work proposals on one Draft both take a click while it is a Draft, and the go check lets only the
    first launch. The second's go check then closes its proposal and tells its proposer, so no answered ask keeps a
    go that can't launch. Once the first runs, a third's Start is refused too."""
    item_id, first = _proposal(factory_home=factory_home, project_id=factory_work_item_project)
    # The same coordinator's repeat answers its open proposal, so each of these comes from another coordinator.
    second = _propose(factory_home, project_id=factory_work_item_project, work_item_id=item_id, by="coord-2")
    third = _propose(factory_home, project_id=factory_work_item_project, work_item_id=item_id, by="coord-3")
    async with api as client:
        for ask_id in (first, second):
            assert (await _start_card(client, ask_id=ask_id)).status_code == 200
        assert (await check(client, session_id=str(uuid4()), ask_id=first)).status_code == 200
        refused = await check(client, session_id=str(uuid4()), ask_id=second)
        assert (refused.status_code, refused.json()) == (409, {"detail": "go_changed"})
        assert (_row(second).state, _row(second).go_used_at) == ("withdrawn", None)
        again = await check(client, session_id=str(uuid4()), ask_id=second)
        assert (again.status_code, again.json()) == (404, {"detail": "go_not_found"})
        late = await _start_card(client, ask_id=third)
        assert (late.status_code, late.json()) == (422, {"detail": "unsupported_start_proposal"})
    item = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=item_id)
    assert len(item.session_ids) == 1
    assert [card.ask_id for card in read_factory_state(db_uri=factory_home.db_uri).open_asks] == [third]
    withdrawn = [event.data for event in events_after(db_uri=factory_home.db_uri, after=0)
                 if event.kind == "ask.withdrawn"]
    assert [(data["ask_id"], data["reason"]) for data in withdrawn] == [(second, "go_changed")]
    (notice,) = await _proposer_notices(factory_home, project_id=factory_work_item_project, session_id="coord-2")
    assert notice["subject"] == f"start_work on {item_id} not started"
    assert notice["body"] == (
        f"The user clicked Start on your proposal {second}, start_work on {item_id}, but {item_id} changed before the"
        " launch: another agent started it, or its kind of work changed. Nothing started."
    )
    # The first proposal's agent hasn't registered its process, so its proposer has no notice yet.
    assert await _proposer_notices(factory_home, project_id=factory_work_item_project) == []


@pytest.mark.parametrize("state", ["done", "dropped", "combined"])
@pytest.mark.parametrize("payer", ["own_login", "mindshub"])
async def test_a_go_on_an_item_closed_since_its_start_closes_its_ask(
    api, factory_home, factory_work_item_project, state, payer,
):
    """The work item closed between the user's Start and the go check. The go check closes the coordinator's
    proposal and the Start box's ask in its write, and tells the proposer, so neither keeps a go that can't
    launch."""
    item_id, ask_id = _proposal(factory_home=factory_home, project_id=factory_work_item_project)
    async with api as client:
        pick = {**PICK, "launch_mode": payer}
        box = {**_box(factory_work_item_project), "pick": pick}
        boxed = (await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=box)).json()
        assert (await _start_card(client, ask_id=ask_id, pick=pick)).status_code == 200
        for closed in (item_id, boxed["id"]):
            _set_state(factory_home.db_uri, closed, state)
        for go in (ask_id, boxed["proposal_ask_id"]):
            refused = await check(client, session_id=str(uuid4()), ask_id=go)
            assert (refused.status_code, refused.json()) == (409, {"detail": "go_work_item_closed"}), go
            assert (_row(go).state, _row(go).go_used_at) == ("withdrawn", None)
            again = await check(client, session_id=str(uuid4()), ask_id=go)
            assert (again.status_code, again.json()) == (404, {"detail": "go_not_found"})
    events = events_after(db_uri=factory_home.db_uri, after=0)
    assert [event for event in events if event.kind == "session.launching"] == []
    assert [(event.data["ask_id"], event.data["reason"]) for event in events if event.kind == "ask.withdrawn"] == [
        (ask_id, "go_work_item_closed"), (boxed["proposal_ask_id"], "go_work_item_closed"),
    ]
    (notice,) = await _proposer_notices(factory_home, project_id=factory_work_item_project)
    assert notice["subject"] == f"start_work on {item_id} not started"
    assert notice["body"] == (
        f"The user clicked Start on your proposal {ask_id}, start_work on {item_id}, but {item_id} closed before the"
        " launch: it is done, dropped or combined. Nothing started."
    )


def _set_ask_state(home, ask_id: str, state: str) -> None:
    with write_transaction(db_uri=home.db_uri) as session:
        session.get(AskRow, ask_id).state = state


async def test_a_held_start_box_go_cant_join_a_second_first_agent(api, factory_home, factory_work_item_project):
    """Desktop main holds the Start box's launch on a launch warning, so its go waits unused while the item is a
    Draft. Meanwhile the user starts the same Draft from a coordinator's proposal. The held go's check then closes
    the Start box's ask, so a second Start work never joins the In progress item. The allowed twin is the Start
    box's own retry after its launch failed, on the item that launch started."""
    async with api as client:
        boxed = (await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=_box(factory_work_item_project))).json()
        box_ask = boxed["proposal_ask_id"]
        # A held go opens no proposal beside it now. A store an earlier build wrote can hold both.
        assert _propose(factory_home, project_id=factory_work_item_project, work_item_id=boxed["id"]) == box_ask
        _set_ask_state(factory_home, box_ask, "withdrawn")
        ask_id = _propose(factory_home, project_id=factory_work_item_project, work_item_id=boxed["id"])
        _set_ask_state(factory_home, box_ask, "answered")
        assert (await _start_card(client, ask_id=ask_id)).status_code == 200
        session_id = str(uuid4())
        assert (await check(client, session_id=session_id, ask_id=ask_id)).status_code == 200
        held = await check(client, session_id=str(uuid4()), ask_id=box_ask)
        assert (held.status_code, held.json()) == (409, {"detail": "go_changed"})
        assert (_row(box_ask).state, _row(box_ask).go_used_at) == ("withdrawn", None)
        again = await check(client, session_id=str(uuid4()), ask_id=box_ask)
        assert (again.status_code, again.json()) == (404, {"detail": "go_not_found"})

        retried = (await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=_box(factory_work_item_project))).json()
        failed_id = str(uuid4())
        assert (await check(client, session_id=failed_id, ask_id=retried["proposal_ask_id"])).status_code == 200
        failed = await client.post(LAUNCH_FAILED_PATH.format(session_id=failed_id), headers=DESKTOP,
                                   json={"reason": "worktree_failed"})
        assert failed.status_code == 204, failed.text
        assert (await _start_card(client, ask_id=retried["proposal_ask_id"])).status_code == 200
        retry = await check(client, session_id=str(uuid4()), ask_id=retried["proposal_ask_id"])
        assert retry.status_code == 200, retry.text
    item = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=boxed["id"])
    assert (item.state, item.flow_step, item.session_ids) == ("in_progress", "start_work", [session_id])
    withdrawn = [event.data for event in events_after(db_uri=factory_home.db_uri, after=0)
                 if event.kind == "ask.withdrawn"]
    assert [(data["ask_id"], data["reason"]) for data in withdrawn] == [(box_ask, "go_changed")]


async def test_not_now_answers_only_a_coordinators_proposal(api, factory_home, factory_work_item_project):
    """The Start box's own reopened card keeps its Start, whether its item is still a Draft or In progress after
    a failed spawn: Not now there would leave the item with no card that starts it. A coordinator's proposal
    takes Not now."""
    async with api as client:
        boxed = (await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=_box(factory_work_item_project))).json()
        session_id = str(uuid4())
        assert (await check(client, session_id=session_id, ask_id=boxed["proposal_ask_id"])).status_code == 200
        await client.post(LAUNCH_FAILED_PATH.format(session_id=session_id), headers=DESKTOP,
                          json={"reason": "worktree_failed"})
        card = _row(boxed["proposal_ask_id"])
        assert card.state == "open"
        not_now = {"decision": "not_now", "opened_seq": card.opened_seq}
        refused = await client.post(_answer_path(card.ask_id), headers=START, json=not_now)
        assert (refused.status_code, refused.json()) == (422, {"detail": "invalid_start_proposal"})
        assert _row(card.ask_id).state == "open"
        assert (await _start_card(client, ask_id=card.ask_id)).status_code == 200

        # A go check that never answered reopens the card on the item it never started, which stays a Draft.
        drafted = (await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=_box(factory_work_item_project))).json()
        unanswered = await client.post(LAUNCH_FAILED_PATH.format(session_id=str(uuid4())), headers=DESKTOP,
                                       json={"reason": "go_check_unanswered", "ask_id": drafted["proposal_ask_id"]})
        assert unanswered.status_code == 204, unanswered.text
        reopened = _row(drafted["proposal_ask_id"])
        assert reopened.state == "open"
        assert get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=drafted["id"]).state == "draft"
        refused = await client.post(_answer_path(reopened.ask_id), headers=START,
                                    json={"decision": "not_now", "opened_seq": reopened.opened_seq})
        assert (refused.status_code, refused.json()) == (422, {"detail": "invalid_start_proposal"})
        first_start = await client.get(f"{FACTORY_WORK_ITEMS_PATH}/{drafted['id']}/first-start", headers=START)
        assert (first_start.status_code, first_start.json()["state"]) == (200, "open"), first_start.text

        _, ask_id = _proposal(factory_home=factory_home, project_id=factory_work_item_project)
        answered = await client.post(_answer_path(ask_id), headers=START,
                                     json={"decision": "not_now", "opened_seq": _row(ask_id).opened_seq})
        assert (answered.status_code, answered.json()["state"]) == (200, "answered"), answered.text
        assert _row(ask_id).decision == "not_now"


async def test_not_now_leaves_a_proposal_that_started_its_work_item(api, factory_home, factory_work_item_project):
    """A coordinator's Start started the Draft and its launch failed, so the item stays In progress under that
    proposal and its card reopens. Not now there would close the one card that can start the item, so that card
    keeps only its Start. A fresh coordinator proposal still takes Not now."""
    item_id, ask_id = _proposal(factory_home=factory_home, project_id=factory_work_item_project)
    session_id = str(uuid4())
    async with api as client:
        assert (await _start_card(client, ask_id=ask_id)).status_code == 200
        assert (await check(client, session_id=session_id, ask_id=ask_id)).status_code == 200
        failed = await client.post(LAUNCH_FAILED_PATH.format(session_id=session_id), headers=DESKTOP,
                                   json={"reason": "worktree_failed"})
        assert failed.status_code == 204, failed.text
        card = _row(ask_id)
        assert card.state == "open"
        refused = await client.post(_answer_path(ask_id), headers=START,
                                    json={"decision": "not_now", "opened_seq": card.opened_seq})
        assert (refused.status_code, refused.json()) == (422, {"detail": "invalid_start_proposal"})
        assert (_row(ask_id).state, _row(ask_id).decision) == ("open", None)
        assert await _proposer_notices(factory_home, project_id=factory_work_item_project) == []
        assert (await _start_card(client, ask_id=ask_id)).status_code == 200

        # The allowed twin: a fresh proposal on another Draft, from the same coordinator.
        fresh_id, fresh = _proposal(factory_home=factory_home, project_id=factory_work_item_project)
        answered = await client.post(_answer_path(fresh), headers=START,
                                     json={"decision": "not_now", "opened_seq": _row(fresh).opened_seq})
        assert (answered.status_code, answered.json()["state"]) == (200, "answered"), answered.text
    item = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=item_id)
    assert (item.state, item.flow_step) == ("in_progress", "start_work")
    (notice,) = await _proposer_notices(factory_home, project_id=factory_work_item_project)
    assert notice["subject"] == f"start_work on {fresh_id} not started"


def _open_unpaired(factory_home, *, project_id: str, ask_id: str, flow_agent: str, work_item_id: str | None) -> None:
    """A sidecar proposal that pairs the coordinator with a work item, or another agent with none."""
    get_ask_broker(db_uri=factory_home.db_uri).open(ask=Ask(
        ask_id=ask_id, kind="next_agent", summary="Start", answerable_in=["inbox"], work_item_id=work_item_id,
        proposal=Proposal(flow_agent=flow_agent, work_item_id=work_item_id, start_line="Go.", harness="claude_code",
                          launch_mode="own_login", working_folder=""),
    ), user_id=OWNER, project_id=project_id, source="sidecar")


async def test_the_answer_route_refuses_a_proposal_whose_work_item_doesnt_fit_its_agent(
    api, factory_home, factory_work_item_project,
):
    item = create_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=factory_work_item_project,
                            item=WorkItemCreate(title="Fix the login test", work_kind="tests"))
    _open_unpaired(factory_home, project_id=factory_work_item_project, ask_id="no-item", flow_agent="start_work",
                   work_item_id=None)
    _open_unpaired(factory_home, project_id=factory_work_item_project, ask_id="coordinator-on-item",
                   flow_agent="coordinator", work_item_id=item.id)
    _open_unpaired(factory_home, project_id=factory_work_item_project, ask_id="paired", flow_agent="start_work",
                   work_item_id=item.id)
    async with api as client:
        for ask_id in ("no-item", "coordinator-on-item"):
            refused = await _start_card(client, ask_id=ask_id)
            assert (refused.status_code, refused.json()) == (422, {"detail": "invalid_start_proposal"}), ask_id
            assert _row(ask_id).go_recorded_at is None
        assert (await _start_card(client, ask_id="paired")).status_code == 200


async def test_a_stored_start_line_start_cant_record_is_a_422(api, factory_home, factory_work_item_project):
    """A proposal stored past the tool's checks with a blank start line gets a 422 at Start, never a 500."""
    item = create_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=factory_work_item_project,
                            item=WorkItemCreate(title="Fix the login test", work_kind="tests"))
    for ask_id, line in (("blank", "   "), ("written", "Start work.")):
        get_ask_broker(db_uri=factory_home.db_uri).open(ask=Ask(
            ask_id=ask_id, kind="next_agent", summary="Start work", answerable_in=["inbox"], work_item_id=item.id,
            proposal=Proposal(flow_agent="start_work", work_item_id=item.id, start_line=line, harness="claude_code",
                              launch_mode="own_login", working_folder="", proposed_by_session_id="coord"),
        ), user_id=OWNER, project_id=factory_work_item_project, source="sidecar")
    async with api as client:
        refused = await _start_card(client, ask_id="blank")
        assert (refused.status_code, refused.json()) == (422, {"detail": "invalid_start_proposal"})
        assert _row("blank").state == "open"
        assert (await _start_card(client, ask_id="written")).status_code == 200


async def test_the_state_read_sends_a_proposals_start_line_and_proposer(api, factory_home, factory_work_item_project):
    """The next-agent card shows the start line and who proposed it, from the ask in the state read."""
    _, ask_id = _proposal(factory_home=factory_home, project_id=factory_work_item_project)
    async with api as client:
        boxed = (await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=_box(factory_work_item_project))).json()
        session_id = str(uuid4())
        assert (await check(client, session_id=session_id, ask_id=boxed["proposal_ask_id"])).status_code == 200
        await client.post(LAUNCH_FAILED_PATH.format(session_id=session_id), headers=DESKTOP,
                          json={"reason": "worktree_failed"})
        state = (await client.get("/api/v1/factory/state", headers=BEARER)).json()
    proposals = {ask["ask_id"]: ask["proposal"] for ask in state["open_asks"]}
    assert {key: proposals[ask_id][key] for key in ("start_line", "proposed_by_session_id", "proposed_by_name")} == {
        "start_line": "Work on the login test.", "proposed_by_session_id": "coord", "proposed_by_name": "coord-alpha",
    }
    boxed_proposal = proposals[boxed["proposal_ask_id"]]
    assert boxed_proposal["start_line"].startswith("Plan on work item")
    # The Start box's card has no proposer, and the read still sends both keys.
    assert {key: boxed_proposal[key] for key in ("proposed_by_session_id", "proposed_by_name")} == {
        "proposed_by_session_id": None, "proposed_by_name": None,
    }


@pytest.mark.parametrize(("resource", "detail"), [
    ({"default_branch": None}, "Repository Server (srv) is missing its default branch"),
    ({"default_branch": "release candidate"}, "Repository Server (srv) has an invalid default branch"),
    ({"local_path": None}, "Clone this repository to start an agent on it."),
    ({}, None),
    # A checkout with no remote, or one whose source is its own path, is a plain folder the coordinator reads in
    # place, so it starts the coordinator with or without a default branch.
    ({"source_url": None, "computer_id": "desktop", "default_branch": None}, None),
    ({"source_url": None, "computer_id": "desktop"}, None),
    ({"source_url": "/work/server"}, None),
], ids=[
    "no_default_branch", "invalid_default_branch", "no_checkout", "local_only_no_default_branch", "allowed",
    "local_only", "local_source",
])
async def test_a_coordinator_start_refuses_a_repository_every_launch_would_fail_on(
    api, factory_home, factory_work_item_project, add_work_item_project_resources, resource, detail,
):
    """The coordinator gets a worktree of each of the project's repositories with a remote at its default branch, so
    a new start checks what those worktrees need, a checkout and a valid default branch, before it writes anything."""
    add_work_item_project_resources(RepositoryResource(**{
        "id": "srv", "name": "Server", "source_url": "https://github.com/acme/server", "local_path": "/work/server",
        "default_branch": "main", **resource,
    }))
    async with api as client:
        response = await client.post(FACTORY_COORDINATOR_PATH, headers=START, json=_start(factory_work_item_project))
    if detail is None:
        assert response.status_code == 201, response.text
        assert _kinds(factory_home) == ["ask.opened", "ask.answered"]
    else:
        assert (response.status_code, response.json()) == (422, {"detail": detail})
        assert _kinds(factory_home) == []
        assert factory_home.rows(sql="SELECT count(*) FROM asks") == [(0,)]


async def test_the_panel_lists_the_newest_replies_and_starts_oldest_first(
    api, factory_home, factory_work_item_project, add_factory_project, monkeypatch,
):
    """Each list keeps its newest ``PANEL_LIST_LIMIT`` entries, oldest first, from this owner's project alone. A
    launch that failed is no start."""
    monkeypatch.setattr(coordinator, "PANEL_LIST_LIMIT", 2)
    other_project = add_factory_project(name="beta")
    scope = _scope(factory_home, project_id=factory_work_item_project)
    replies = [
        send_mail(scope=scope, session_id="coord", to="user", subject=f"Reply {number}", body=f"Reply {number}.",
                  in_reply_to=None).id
        for number in range(3)
    ]
    started = []
    async with api as client:
        for number in range(4):
            item = create_work_item(
                db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=factory_work_item_project,
                item=WorkItemCreate(title=f"Item {number}", work_kind="tests"),
            )
            ask_id = _propose(factory_home, project_id=factory_work_item_project, work_item_id=item.id)
            assert (await _start_card(client, ask_id=ask_id)).status_code == 200
            session_id = str(uuid4())
            assert (await check(client, session_id=session_id, ask_id=ask_id)).status_code == 200
            started.append((ask_id, item.id))
        # The newest launch fails before its spawn, so it leaves the list.
        failed = await client.post(LAUNCH_FAILED_PATH.format(session_id=session_id), headers=DESKTOP,
                                   json={"reason": "worktree_failed"})
        assert failed.status_code == 204, failed.text

        # Newer than all of those: another project's reply and start, and another account's reply and start.
        send_mail(scope=replace(scope, project_id=other_project), session_id="coord-beta", to="user",
                  subject="Beta's", body="Another project's.", in_reply_to=None)
        send_mail(scope=replace(scope, user_id="other-owner"), session_id="coord-theirs", to="user",
                  subject="Theirs", body="Another account's.", in_reply_to=None)
        beta_item = create_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=other_project,
                                     item=WorkItemCreate(title="Beta's item", work_kind="tests"))
        beta_ask = _propose(factory_home, project_id=other_project, work_item_id=beta_item.id, by="coord-beta")
        assert (await _start_card(client, ask_id=beta_ask)).status_code == 200
        assert (await check(client, session_id=str(uuid4()), ask_id=beta_ask)).status_code == 200
        _started_by_another_account(factory_home, project_id=factory_work_item_project, work_item_id=started[0][1])

        panel = (await client.get(FACTORY_COORDINATOR_PATH, params={"project_id": factory_work_item_project},
                                  headers=BEARER)).json()
        beta = (await client.get(FACTORY_COORDINATOR_PATH, params={"project_id": other_project}, headers=BEARER)).json()
    assert [reply["id"] for reply in panel["replies"]] == replies[1:]
    assert [(start["ask_id"], start["work_item_id"]) for start in panel["started"]] == started[1:3]
    assert [reply["subject"] for reply in beta["replies"]] == ["Beta's"]
    assert [start["ask_id"] for start in beta["started"]] == [beta_ask]


def _started_by_another_account(factory_home, *, project_id: str, work_item_id: str) -> None:
    """A used go on a coordinator's proposal in this project and on this work item, in another account's rows."""
    get_ask_broker(db_uri=factory_home.db_uri).open(ask=Ask(
        ask_id="theirs", kind="next_agent", summary="Start work", answerable_in=["inbox"], work_item_id=work_item_id,
        proposal=Proposal(flow_agent="start_work", work_item_id=work_item_id, start_line="Go.", harness="claude_code",
                          launch_mode="own_login", working_folder="", proposed_by_session_id="coord"),
    ), user_id="other-owner", project_id=project_id, source="sidecar")
    with write_transaction(db_uri=factory_home.db_uri) as db:
        row = db.get(AskRow, "theirs")
        row.state, row.launch_session_id, row.go_used_at = "answered", "their-session", datetime.now(UTC)
