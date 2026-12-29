"""End agent through the real app: the close check, desktop main's end, the Inbox's Cancel and ``session_close``."""

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import get_args
from uuid import uuid4

import httpx
import pytest
from sqlmodel import select

from cowork import app_secret
from cowork import capability_tokens as caps
from cowork.capability_tokens import SessionScope
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import events as ev
from cowork.factory import session_end
from cowork.factory.ask_broker import finish_in_transaction, get_ask_broker, settle_in_transaction
from cowork.factory.ask_records import (
    Ask, AskKind, DraftPr, Grant, MemoryChange, Proposal, RepositoryAddRequest, RuleItem, WorkItemChange,
)
from cowork.factory.claude_hook_adapter import store_hook_with_permissions
from cowork.factory.claude_permission_asks import ClaudePermissions
from cowork.factory.contract import (
    SESSION_CLOSE_CHECK_PATH, SESSION_CLOSE_KEEP_PATH, SESSION_END_PATH, HostedTabExit, HostedTabSpawned,
)
from cowork.factory.coordinator_lifecycle import propose_replacement
from cowork.factory.credentials import MCP_PATH, MCP_TOKEN_HEADER
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.hook_inputs import HOOK_INPUT
from cowork.factory.hooks import ReceivedHook, create_hook_app
from cowork.factory.hosted_tabs import record_exit, record_spawned
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.linear_contracts import (
    LinearPart, LinearPartsCard, LinearTextChange, LinearTicketCard, LinearUpdateCard,
)
from cowork.factory.models import AskRow, FactoryHostedTab
from cowork.factory.records import read_interventions, launch_pick
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_contracts import FLOW_AGENT_LABELS, FlowAgent, WorkItemCreate
from cowork.factory.work_items import create_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.server import create_app
from tests.factory.kept_cards import kept_card
from tests.factory.test_coordinator_lifecycle import card, coordinator
from tests.factory.test_hosted_tab_relaunch import stop_now
from tests.factory.test_launch_go import store as coordinator_store  # noqa: F401
from tests.factory.test_session_resume import write_note

HANDOFF = app_secret.LaunchHandoff(app_secret="a" * 64, auth_token="b" * 64, window_proof="c" * 64)
BEARER = {"Authorization": "Bearer " + HANDOFF.auth_token}
DESKTOP = {**BEARER, app_secret.HEADER: HANDOFF.app_secret}
WINDOW = {**BEARER, app_secret.WINDOW_PROOF_HEADER: HANDOFF.window_proof}
OWNER = "owner"


@dataclass(frozen=True)
class Store:
    db_uri: str
    project_id: str
    work_item_id: str


@pytest.fixture
def store(factory_home, factory_work_item_project, monkeypatch) -> Store:
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setattr(app_secret, "_handoff", HANDOFF)
    monkeypatch.setattr(caps, "_records", {})
    get_app_settings.cache_clear()
    run_factory_migrations(db_uri=factory_home.db_uri)
    item = create_work_item(
        db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=factory_work_item_project,
        item=WorkItemCreate(title="Add retry to the sync job"),
    )
    return Store(db_uri=factory_home.db_uri, project_id=factory_work_item_project, work_item_id=item.id)


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://127.0.0.1:8769")


def _envelope(store: Store, session_id: str, harness: str) -> dict:
    return {"user_id": OWNER, "project_id": store.project_id, "session_id": session_id,
            "work_item_id": store.work_item_id, "harness": harness}


def launch(store: Store, *, harness: str = "claude_code", flow_agent: str = "build",
           name: str = "build-3f9a1c2e") -> tuple[str, int]:
    """A launched agent with its session record, working on its first turn."""
    session_id = str(uuid4())
    pick = ev.HarnessPick(harness=harness, model="opus", mode="manual",
                          launch_mode="own_login" if harness == "claude_code" else None)
    seq = append_event(db_uri=store.db_uri, event=ev.SessionLaunching(
        **_envelope(store, session_id, harness), source="launcher", data=ev.SessionLaunchingData(
            name=name, flow_agent=flow_agent, mode="manual", model="opus",
            launch_mode=pick.launch_mode, launch=launch_pick(launched=pick), started_by="user",
        ),
    )).row.seq
    source = "hook" if harness == "claude_code" else "engine"
    append_event(db_uri=store.db_uri, event=ev.SessionStarted(
        **_envelope(store, session_id, harness), source=source, data=ev.SessionStartedData(cwd="/w"),
    ))
    append_event(db_uri=store.db_uri, event=ev.TurnStarted(
        **_envelope(store, session_id, harness), source=source, data=ev.TurnStartedData(turn_index=0, opened_by="user"),
    ))
    return session_id, seq


def stop_with_background(store: Store, session_id: str, *, tasks: int, crons: int, recurring: bool = True) -> None:
    append_event(db_uri=store.db_uri, event=ev.TurnEnded(
        **_envelope(store, session_id, "claude_code"), source="hook", data=ev.TurnEndedData(
            turn_index=0, reason="stop", background_tasks={"count": tasks},
            session_crons={"count": crons, "recurring": recurring},
        ),
    ))


def open_ask(store: Store, session_id: str | None, kind: str, *, harness: str = "claude_code",
             ask_id: str | None = None, **fields) -> str:
    """Open one ask of ``kind`` on the agent, or on no agent when ``session_id`` is None, the way its producer opens it."""
    ask_id = ask_id or f"{kind}-{uuid4().hex[:8]}"
    source, tool_name = ("hook" if harness == "claude_code" else "engine"), None
    extra: dict = {}
    if kind == "permission":
        extra, tool_name = {"grant": Grant(type="command", command="pnpm test")}, "Bash"
    elif kind == "skill_stop":
        extra, source = {"skill_step_id": "design"}, "sidecar"
    elif kind == "rule_proposal":
        extra, source = {"rules": [RuleItem(slot="rules", text="Run the tests first", scope="project")]}, "sidecar"
    elif kind == "next_agent":
        source = "sidecar"
        extra = {"proposal": Proposal(flow_agent="review", work_item_id=store.work_item_id, start_line="Review it",
                                      harness="claude_code", working_folder="/w")}
    elif kind == "work_item_change":
        source = "sidecar"
        extra = {"changes": [WorkItemChange(action="set_priority", work_item_id=store.work_item_id, value=1,
                                            reason="Urgent", selected=True)]}
    elif kind == "memory_change":
        source = "sidecar"
        extra = {"memory_change": MemoryChange(slot="rules", scope="project", external_version_id="v2",
                                               diff="+ Run the tests first")}
    elif kind == "writer_reopen":
        source = "sidecar"
    elif kind == "question" and fields.get("page_id"):
        source = "sidecar"
    elif kind == "question" and fields.get("expiry_effect") == "no_answer":
        # An agent's ``ask_user`` question, which the Factory MCP server opens.
        source = "mcp"
    elif kind == "repository_add":
        # An agent's ``repository_add`` call, which the Factory MCP server opens and waits on.
        source = "mcp"
        extra = {"repository_add": RepositoryAddRequest(resource_id="r-web", name="web", repo="example/web",
                                                        reason="The page this changes lives there.")}
    opened = get_ask_broker(db_uri=store.db_uri).open(
        ask=Ask(ask_id=ask_id, kind=kind, session_id=session_id, work_item_id=store.work_item_id,
                harness=harness if session_id is not None else None,
                summary=f"The {kind} ask", answerable_in=["inbox"], **extra, **fields),
        user_id=OWNER, project_id=store.project_id, source=source, tool_name=tool_name,
    )
    assert opened is not None
    return ask_id


#: The conversation a Claude Code agent's hooks name.
CONVERSATION = "6f1d2a3b-4c5d-4e6f-8a7b-9c0d1e2f3a4b"


def hook_ask(store: Store, session_id: str, launch_seq: int, kind: str, **fields) -> str:
    """Store one hook of a Claude Code agent as the hook route does, and return the id of the ask it opened."""
    capability = caps.CapabilityRecord(purpose="hooks", session_id=session_id, scope=SessionScope(
        db_uri=store.db_uri, user_id=OWNER, project_id=store.project_id, work_item_id=store.work_item_id,
        harness="claude_code", flow_agent="build", launch_mode="own_login", launch_seq=launch_seq,
    ))
    store_hook_with_permissions(ReceivedHook(
        capability=capability, received_at=datetime.now(UTC), payload=HOOK_INPUT.validate_python(
            {"session_id": CONVERSATION, "hook_event_name": kind, "cwd": "/w", "prompt_id": "p1", **fields},
        ),
    ), permissions=ClaudePermissions(store.db_uri))
    with read_transaction(db_uri=store.db_uri) as db:
        return db.exec(select(AskRow.ask_id).where(AskRow.session_id == session_id, AskRow.source == "hook")
                       .order_by(AskRow.opened_seq.desc())).first()


def codex_tab_question(store: Store, session_id: str) -> str:
    """Open a Codex tab's Plan mode question as its hook adapter does: named by its tool, for the tab alone."""
    opened = get_ask_broker(db_uri=store.db_uri).open(
        ask=Ask(ask_id=f"codex-question-{uuid4().hex[:8]}", kind="question", summary="request_user_input",
                session_id=session_id, work_item_id=store.work_item_id, harness="codex_tab", answerable_in=["tab"]),
        user_id=OWNER, project_id=store.project_id, source="hook", tool_name="request_user_input",
    )
    assert opened is not None
    return opened.ask_id


def ask_row(store: Store, ask_id: str) -> AskRow:
    with read_transaction(db_uri=store.db_uri) as db:
        return db.get(AskRow, ask_id)


def open_ask_ids(store: Store) -> set[str]:
    """Every open ask in the store, of any agent or of none."""
    with read_transaction(db_uri=store.db_uri) as db:
        return set(db.exec(select(AskRow.ask_id).where(AskRow.state == "open")))


def settle(store: Store, ask_id: str, decision: str) -> None:
    with write_transaction(db_uri=store.db_uri) as db:
        settle_in_transaction(session=db, row=db.get(AskRow, ask_id), decision=decision, source="window",
                              answered_in="inbox")


def row_of(store: Store, session_id: str):
    (row,) = [row for row in read_factory_state(db_uri=store.db_uri).sessions if row.session_id == session_id]
    return row


def ends_of(store: Store, session_id: str) -> list:
    return [row for row in events_after(db_uri=store.db_uri, after=0)
            if row.session_id == session_id and row.kind == "session.ended"]


def interventions_of(store: Store, session_id: str) -> list[tuple[str, str]]:
    return [(i.kind, i.actor) for i in read_interventions(db_uri=store.db_uri, session_id=session_id)]


def request_close(store: Store, session_id: str, launch_seq: int, *, harness: str = "claude_code",
                  flow_agent: str = "build"):
    scope = SessionScope(db_uri=store.db_uri, user_id=OWNER, project_id=store.project_id,
                         work_item_id=store.work_item_id, harness=harness, flow_agent=flow_agent,
                         launch_mode="own_login" if harness == "claude_code" else None, launch_seq=launch_seq)
    return session_end.request_close(scope=scope, session_id=session_id)


def close_requests(store: Store, session_id: str) -> list[AskRow]:
    with read_transaction(db_uri=store.db_uri) as db:
        return list(db.exec(select(AskRow).where(AskRow.session_id == session_id, AskRow.kind == "session_close")))


class FakeRuntimes:
    def __init__(self, calls: list[tuple[str, str]]) -> None:
        self.calls = calls

    def close_session(self, session_id: str) -> None:
        self.calls.append(("close", session_id))


class FakeCoding:
    """Code mode's service as End agent calls it: the turn's cancel, then the runtime's close, in one log."""

    def __init__(self, error: Exception | None = None) -> None:
        self.calls: list[tuple[str, str]] = []
        self.error = error
        self.runtimes = FakeRuntimes(self.calls)

    def cancel(self, session_id: str) -> None:
        self.calls.append(("cancel", session_id))
        if self.error is not None:
            raise self.error


# The both-ways run: each case's asks against what End agent's confirm must name.
# Must hold: an ask to the user that End withdraws. Must stay free: everything else.
#: The ask kinds an agent opens that hold it.
HOLD_KINDS = ["permission", "question", "plan_review", "sign_off", "skill_stop", "reaches_people"]
COORDINATOR_CARDS = ["coordinator_replace", "coordinator_restart"]
HOLDS = [*HOLD_KINDS, "engine_hold", "hold_after_failure", "agent_question", "agent_repository_add", "kept_card"]
FREE = ["no_ask", "rule_card", "library_question", "answered", "expired", "expired_agent_question", "other_agent",
        "other_agents_close_request",
        "next_agent", "sessionless_next_agent", "work_item_change", "memory_change", "own_close_request",
        "stopped_engine", "failed_after_exit", "writer_reopen"]
#: The cases that plant on a Codex · MindsHub agent; every other case plants on Claude Code.
ENGINE_CASES = {"expired", "engine_hold", "stopped_engine"}


def plant(store: Store, case: str, session_id: str, launch_seq: int) -> str | None:
    """Plant ``case`` on the agent; the id of the ask the confirm must name, or None."""
    if case in HOLD_KINDS:
        return open_ask(store, session_id, case)
    if case == "engine_hold":
        return open_ask(store, session_id, "permission", harness="codex_engine")
    if case == "kept_card":
        # A kept card waits for the user while its agent runs, and End agent closes it.
        opened = get_ask_broker(db_uri=store.db_uri).open(
            ask=kept_card(original_id="cut-plan", session_id=session_id, work_item_id=store.work_item_id),
            user_id=OWNER, project_id=store.project_id, source="sidecar",
        )
        assert opened is not None
        return opened.ask_id
    if case == "agent_question":
        # The agent's ``ask_user`` call waits on the question until the user answers.
        return open_ask(store, session_id, "question", expiry_effect="no_answer",
                        expires_at=datetime.now(UTC) + timedelta(minutes=10))
    if case == "agent_repository_add":
        # The agent's ``repository_add`` call waits on its ask until the user allows or denies it.
        return open_ask(store, session_id, "repository_add", expiry_effect="no_answer",
                        expires_at=datetime.now(UTC) + timedelta(minutes=10))
    if case == "hold_after_failure":
        # Claude's StopFailure fails the agent and settles only its own prompt's dialogs. It
        # leaves the process and every other open ask (an earlier prompt's card, an
        # ``ask_user`` question), since no Claude Code ``failed`` withdraws an ask, and End
        # from Failed withdraws them.
        held = open_ask(store, session_id, "permission")
        append_event(db_uri=store.db_uri, event=ev.Failed(
            **_envelope(store, session_id, "claude_code"), source="hook", source_event_id="stop-failure",
            data=ev.FailedData(reason="server_error"),
        ))
        assert row_of(store, session_id).state == "failed"
        return held
    if case == "rule_card":
        open_ask(store, session_id, "rule_proposal")
    elif case == "library_question":
        open_ask(store, session_id, "question", page_id="pg_1", item_key="q1")
    elif case == "answered":
        settle(store, open_ask(store, session_id, "question"), "allow_once")
    elif case == "expired":
        # An engine agent's question expires on the engine's own record, which the
        # engine adapter closes; an ``ask_user`` question expires on its deadline (the next case).
        open_ask(store, session_id, "question", harness="codex_engine", ask_id="expiring")
        with write_transaction(db_uri=store.db_uri) as db:
            finish_in_transaction(session=db, row=db.get(AskRow, "expiring"), state="expired", source="engine")
    elif case == "expired_agent_question":
        # Its ten minutes ran out, and the Inbox keeps showing it as expired.
        open_ask(store, session_id, "question", ask_id="expiring", expiry_effect="no_answer",
                 expires_at=datetime.now(UTC) + timedelta(minutes=10))
        get_ask_broker(db_uri=store.db_uri).expire(ask_id="expiring")
    elif case == "other_agent":
        other, _ = launch(store, name="build-3f9a1c2e-b")
        open_ask(store, other, "permission")
    elif case == "other_agents_close_request":
        other, other_seq = launch(store, name="build-3f9a1c2e-b")
        assert request_close(store, other, other_seq) is not None
    elif case in ("next_agent", "work_item_change"):
        open_ask(store, session_id, case)
    elif case == "writer_reopen":
        # A tray send's go to reopen the agent, which only that send's Sent row answers or withdraws.
        open_ask(store, session_id, "writer_reopen")
    elif case == "sessionless_next_agent":
        # A Next agent ask no agent raised, on the agent's own work item.
        open_ask(store, None, "next_agent")
    elif case == "memory_change":
        # The design opens a memory change for no agent.
        open_ask(store, None, "memory_change")
    elif case == "own_close_request":
        assert request_close(store, session_id, launch_seq) is not None
    elif case == "stopped_engine":
        # The user's Stop withdrew the engine agent's hold before End from Stopped.
        open_ask(store, session_id, "permission", harness="codex_engine")
        append_event(db_uri=store.db_uri, event=ev.TurnEnded(
            **_envelope(store, session_id, "codex_engine"), source="engine",
            data=ev.TurnEndedData(turn_index=0, reason="interrupt"),
        ))
        assert row_of(store, session_id).state == "stopped"
    elif case == "failed_after_exit":
        # The process exits with code 1 while a permission is open. The exit stores
        # ``failed`` and its own ``session.ended``, which withdraws the ask before End from Failed.
        spawned = HostedTabSpawned(harness_session_id=session_id, pid=42, cwd="/w", worktree=None, extra_dirs=[],
                                   resume_effort=None, permission_pick=None, cowork_tools="flags")
        record_spawned(db_uri=store.db_uri, session_id=session_id, spawned=spawned)
        exited = open_ask(store, session_id, "permission")
        record_exit(db_uri=store.db_uri, session_id=session_id,
                    exited=HostedTabExit(quitting=False, exit_code=1, pid=spawned.pid))
        assert (row_of(store, session_id).state, ask_row(store, exited).state) == ("failed", "withdrawn")
    return None


@pytest.mark.parametrize("case", HOLDS + FREE)
async def test_the_close_check_names_exactly_the_asks_end_withdraws(store, monkeypatch, case):
    monkeypatch.setattr(session_end, "get_coding_service", lambda: FakeCoding())
    session_id, launch_seq = launch(store, harness="codex_engine" if case in ENGINE_CASES else "claude_code")
    expected = plant(store, case, session_id, launch_seq)
    async with _client() as client:
        check = await client.get(SESSION_CLOSE_CHECK_PATH.format(session_id=session_id), headers=BEARER)
        assert check.status_code == 200
        named = [ask["ask_id"] for ask in check.json()["open_asks"]]
        assert named == ([expected] if expected else [])
        # Every other open ask, of any agent or of none, outlives the end,
        # which answers the agent's own close request instead.
        outliving = open_ask_ids(store) - set(named) - {request.ask_id for request in close_requests(store, session_id)}
        end = await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP, json={"ask_ids": named})
        assert end.status_code == 204
    # End withdraws exactly what the confirm named, and leaves the rest as it was.
    assert open_ask_ids(store) == outliving
    if expected:
        assert (ask_row(store, expected).state, ask_row(store, expected).decision) == ("withdrawn", None)
    assert row_of(store, session_id).group == "ended"


@pytest.mark.parametrize("kind", COORDINATOR_CARDS)
async def test_ending_the_coordinator_retires_its_card_without_a_blocking_ask(coordinator_store, monkeypatch, kind):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    store = coordinator_store
    async with _client() as client:
        agent = await coordinator(client, store, datetime.now(UTC))
        if kind == "coordinator_restart":
            write_note(store=store, agent=agent, text="Resume here", coordinator=True)
            await stop_now(client=client, agent=agent)
        else:
            propose_replacement(db_uri=store.db_uri, owner=OWNER, project_id=store.project_id, session_id=agent.session_id)
        opened = await card(client, store)
        assert opened["kind"] == kind
        check = await client.get(SESSION_CLOSE_CHECK_PATH.format(session_id=agent.session_id), headers=BEARER)
        assert check.json()["open_asks"] == []
        end = await client.post(SESSION_END_PATH.format(session_id=agent.session_id), headers=DESKTOP, json={"ask_ids": []})
        assert end.status_code == 204
        assert ask_row(store, opened["ask_id"]).state == "withdrawn"


def test_the_both_ways_table_covers_every_ask_kind():
    planted = {*HOLD_KINDS, *COORDINATOR_CARDS, "rule_proposal", "question", "next_agent", "work_item_change",
               "memory_change", "session_close", "writer_reopen", "kept_ask", "repository_add"}
    assert planted == set(get_args(AskKind))
    assert len(HOLDS) + len(FREE) >= 12


async def test_the_close_check_names_a_running_turn_background_tasks_and_wakeups(store):
    session_id, _ = launch(store)
    async with _client() as client:
        path = SESSION_CLOSE_CHECK_PATH.format(session_id=session_id)
        working = (await client.get(path, headers=BEARER)).json()
        assert working == {"session_id": session_id, "name": "build-3f9a1c2e", "open_asks": [], "running_turn": True,
                           "background_tasks": 0, "recurring_crons": 0, "pending_wakeups": 0,
                           "closes_question": False}
        stop_with_background(store, session_id, tasks=2, crons=1)
        waiting = (await client.get(path, headers=BEARER)).json()
        assert (waiting["running_turn"], waiting["background_tasks"], waiting["recurring_crons"],
                waiting["pending_wakeups"]) == (False, 2, 1, 1)
        missing = await client.get(SESSION_CLOSE_CHECK_PATH.format(session_id=str(uuid4())), headers=BEARER)
        assert (missing.status_code, missing.json()) == (404, {"detail": "session_not_found"})
        not_an_id = await client.get(SESSION_CLOSE_CHECK_PATH.format(session_id="tab"), headers=BEARER)
        assert not_an_id.status_code == 422


#: A draft PR ask's push and PR, as ``pr_create_draft`` opens it.
DRAFT_PR = DraftPr(repo="acme/alpha", head="build/retry-sync", base="main", title="Retry the sync job",
                   body="Retries the sync job.", merge_after=["acme/beta#7"], agent="build")


async def test_the_close_check_names_a_draft_pr_asks_push_and_pr_for_the_window_to_word(store):
    session_id, _ = launch(store)
    draft_pr = open_ask(store, session_id, "reaches_people", draft_pr=DRAFT_PR)
    permission = open_ask(store, session_id, "permission")
    async with _client() as client:
        check = await client.get(SESSION_CLOSE_CHECK_PATH.format(session_id=session_id), headers=BEARER)
    assert check.status_code == 200
    assert check.json()["open_asks"] == [
        {"ask_id": draft_pr, "kind": "reaches_people", "summary": "The reaches_people ask",
         "draft_pr": DRAFT_PR.model_dump(mode="json")},
        # Every other ask leaves the field off.
        {"ask_id": permission, "kind": "permission", "summary": "The permission ask"},
    ]


@pytest.mark.parametrize("card", [
    LinearTicketCard(team="ENG", priority=2, title="Retry the sync job", description="Retries it."),
    LinearPartsCard(team="ENG", priority=2, parent="ENG-12",
                    parts=[LinearPart(label="a", title="Retry the sync job", description="Retries it.")]),
    LinearUpdateCard(team="ENG", issue="ENG-12",
                     changes=[LinearTextChange(label="status", before="Todo", after="In Progress")]),
], ids=lambda card: card.kind)
async def test_the_close_check_names_what_a_linear_ask_writes_for_the_window_to_word(store, card):
    session_id, _ = launch(store)
    linear = open_ask(store, session_id, "reaches_people", linear_write=card)
    other = open_ask(store, session_id, "reaches_people")
    async with _client() as client:
        check = await client.get(SESSION_CLOSE_CHECK_PATH.format(session_id=session_id), headers=BEARER)
    assert check.status_code == 200
    assert check.json()["open_asks"] == [
        {"ask_id": linear, "kind": "reaches_people", "summary": "The reaches_people ask", "linear_kind": card.kind},
        # Every other ask leaves the field off.
        {"ask_id": other, "kind": "reaches_people", "summary": "The reaches_people ask"},
    ]


#: A multi-select question whose label holds ", ", which a multi-select answer would read as two, so only the
#: agent's tab answers it.
CHECKS = {"question": "Which checks run?", "multiSelect": True,
          "options": [{"label": "Lint, format"}, {"label": "Tests"}]}
PARSER = {"question": "Which parser?", "options": [{"label": "streaming"}, {"label": "batch"}]}


def claude_code_asks(store: Store, session_id: str, launch_seq: int) -> dict[str, str]:
    """Open, oldest first, a draft PR ask, two Claude Code questions, an MCP server's form and an ``ask_user``
    question on the agent, the way each one's producer opens it, by the names the close checks' tests read."""
    return {
        "draft_pr": open_ask(store, session_id, "reaches_people", draft_pr=DRAFT_PR),
        "checks": hook_ask(store, session_id, launch_seq, "PermissionRequest", tool_name="AskUserQuestion",
                           tool_input={"questions": [CHECKS]}),
        "two": hook_ask(store, session_id, launch_seq, "PermissionRequest", tool_name="AskUserQuestion",
                        tool_input={"questions": [PARSER, {**CHECKS, "question": "Which checks run first?"}]}),
        # An MCP server's form is a Claude Code question that holds no questions.
        "form": hook_ask(store, session_id, launch_seq, "Elicitation", mcp_server_name="calendar",
                         message="Pick a slot", elicitation_id="form-1"),
        # The agent's ``ask_user`` call, whose question the Factory MCP server opens.
        "ask_user": open_ask(store, session_id, "question", expiry_effect="no_answer",
                             expires_at=datetime.now(UTC) + timedelta(minutes=10)),
    }


async def test_the_close_check_names_a_claude_code_question_by_its_texts_as_its_card_does(store):
    session_id, launch_seq = launch(store)
    opened = claude_code_asks(store, session_id, launch_seq)
    codex_tab, _ = launch(store, harness="codex_tab", name="build-3f9a1c2e-b")
    codex_question = codex_tab_question(store, codex_tab)
    async with _client() as client:
        check = await client.get(SESSION_CLOSE_CHECK_PATH.format(session_id=session_id), headers=BEARER)
        codex_check = await client.get(SESSION_CLOSE_CHECK_PATH.format(session_id=codex_tab), headers=BEARER)
    assert check.status_code == codex_check.status_code == 200
    assert check.json()["open_asks"] == [
        {"ask_id": opened["draft_pr"], "kind": "reaches_people", "summary": "The reaches_people ask",
         "draft_pr": DRAFT_PR.model_dump(mode="json")},
        {"ask_id": opened["checks"], "kind": "question", "summary": "AskUserQuestion",
         "question_texts": ["Which checks run?"]},
        {"ask_id": opened["two"], "kind": "question", "summary": "AskUserQuestion",
         "question_texts": ["Which parser?", "Which checks run first?"]},
        # Every other question leaves the field off and keeps its summary.
        {"ask_id": opened["form"], "kind": "question", "summary": "calendar"},
        {"ask_id": opened["ask_user"], "kind": "question", "summary": "The question ask"},
    ]
    assert codex_check.json()["open_asks"] == [
        {"ask_id": codex_question, "kind": "question", "summary": "request_user_input"},
    ]


async def test_the_close_check_names_a_one_shot_wakeup(store):
    session_id, _ = launch(store)
    stop_with_background(store, session_id, tasks=0, crons=1, recurring=False)
    async with _client() as client:
        check = (await client.get(SESSION_CLOSE_CHECK_PATH.format(session_id=session_id), headers=BEARER)).json()
    assert (check["running_turn"], check["recurring_crons"], check["pending_wakeups"]) == (False, 0, 1)


async def test_a_turn_that_waits_on_an_ask_is_still_mid_turn(store):
    """A permission prompt opens mid-turn, and the turn goes on only after its answer."""
    session_id, _ = launch(store)
    open_ask(store, session_id, "permission")
    assert row_of(store, session_id).state == "needs_you"
    async with _client() as client:
        check = (await client.get(SESSION_CLOSE_CHECK_PATH.format(session_id=session_id), headers=BEARER)).json()
    assert check["running_turn"] is True


async def test_end_agent_ends_the_agent_once_with_one_end_intervention(store):
    session_id, launch_seq = launch(store)
    permission = open_ask(store, session_id, "permission")
    rule_card = open_ask(store, session_id, "rule_proposal")
    request_close(store, session_id, launch_seq)
    (request,) = close_requests(store, session_id)
    assert row_of(store, session_id).state == "needs_you"
    async with _client() as client:
        end = SESSION_END_PATH.format(session_id=session_id)
        assert (await client.post(end, headers=DESKTOP)).status_code == 204
        row = row_of(store, session_id)
        assert (row.state, row.group, row.line_code) == ("done", "ended", "done")
        assert (ask_row(store, permission).state, ask_row(store, rule_card).state) == ("withdrawn", "open")
        assert (ask_row(store, request.ask_id).state, ask_row(store, request.ask_id).decision) == ("answered", "end_agent")
        # A second click, or a retry after a lost answer, writes nothing more.
        assert (await client.post(end, headers=DESKTOP)).status_code == 204
    (ended,) = ends_of(store, session_id)
    assert (ended.source, ended.data["reason"]) == ("launcher", "end_agent")
    assert interventions_of(store, session_id) == [("end", "user")]


async def test_end_agent_with_the_asks_the_confirm_named_ends_the_agent(store):
    session_id, _ = launch(store)
    permission = open_ask(store, session_id, "permission")
    question = open_ask(store, session_id, "question")
    quiet_id, _ = launch(store, name="build-3f9a1c2e-b")
    async with _client() as client:
        # The confirm's ids count as a set, in any order.
        end = await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP,
                                json={"ask_ids": [question, permission]})
        assert end.status_code == 204
        # An empty list ends an agent with no ask to withdraw.
        quiet = await client.post(SESSION_END_PATH.format(session_id=quiet_id), headers=DESKTOP, json={"ask_ids": []})
        assert quiet.status_code == 204
    assert (row_of(store, session_id).group, row_of(store, quiet_id).group) == ("ended", "ended")
    assert (ask_row(store, permission).state, ask_row(store, question).state) == ("withdrawn", "withdrawn")


@pytest.mark.parametrize("change", ["opened", "closed"])
async def test_a_change_since_the_close_check_refuses_the_end_and_writes_nothing(store, change):
    session_id, launch_seq = launch(store)
    shown = open_ask(store, session_id, "permission")
    request_close(store, session_id, launch_seq)
    (request,) = close_requests(store, session_id)
    async with _client() as client:
        check = (await client.get(SESSION_CLOSE_CHECK_PATH.format(session_id=session_id), headers=BEARER)).json()
        named = [ask["ask_id"] for ask in check["open_asks"]]
        assert named == [shown]
        if change == "opened":
            # The agent opens an ask behind the confirm, which the user never saw.
            behind = open_ask(store, session_id, "reaches_people")
        else:
            # The user answers the shown ask in the terminal before the click.
            settle(store, shown, "allow_once")
        refused = await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP,
                                    json={"ask_ids": named})
        assert (refused.status_code, refused.json()) == (409, {"detail": "close_check_changed"})
    assert row_of(store, session_id).group != "ended" and ends_of(store, session_id) == []
    assert ask_row(store, request.ask_id).state == "open"
    if change == "opened":
        assert (ask_row(store, shown).state, ask_row(store, behind).state) == ("open", "open")
    assert ("end", "user") not in interventions_of(store, session_id)


@pytest.mark.parametrize("body", [None, {"ask_ids": None}])
async def test_an_end_without_the_confirms_asks_ends_without_comparing(store, body):
    """The window sends null when its close check failed and it told the user that any open ask closes."""
    session_id, _ = launch(store)
    unseen = open_ask(store, session_id, "permission")
    async with _client() as client:
        end = await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP,
                                **({} if body is None else {"json": body}))
        assert end.status_code == 204
    assert row_of(store, session_id).group == "ended"
    assert ask_row(store, unseen).state == "withdrawn"


async def test_an_agent_already_ended_answers_204_whatever_asks_are_sent(store):
    session_id, _ = launch(store)
    async with _client() as client:
        end = SESSION_END_PATH.format(session_id=session_id)
        assert (await client.post(end, headers=DESKTOP, json={"ask_ids": []})).status_code == 204
        for body in ({"ask_ids": ["permission-gone"]}, {"ask_ids": []}, {"ask_ids": None}):
            assert (await client.post(end, headers=DESKTOP, json=body)).status_code == 204
    assert len(ends_of(store, session_id)) == 1
    assert interventions_of(store, session_id) == [("end", "user")]


async def test_only_desktop_main_can_end_an_agent(store):
    session_id, _ = launch(store)
    async with _client() as client:
        end = SESSION_END_PATH.format(session_id=session_id)
        for headers in (BEARER, WINDOW, {**BEARER, app_secret.HEADER: "f" * 64}):
            refused = await client.post(end, headers=headers)
            assert (refused.status_code, refused.json()["detail"]) == (403, "app_secret_required")
        no_bearer = await client.post(end, headers={app_secret.HEADER: HANDOFF.app_secret})
        assert no_bearer.status_code == 401
        missing = await client.post(SESSION_END_PATH.format(session_id=str(uuid4())), headers=DESKTOP)
        assert (missing.status_code, missing.json()) == (404, {"detail": "session_not_found"})
        not_an_id = await client.post(SESSION_END_PATH.format(session_id="tab"), headers=DESKTOP)
        assert not_an_id.status_code == 422
        for body in ({"ask_ids": "permission-1"}, {"ask_ids": [], "force": True}):
            bad = await client.post(end, headers=DESKTOP, json=body)
            assert (bad.status_code, bad.json()) == (422, {"detail": "invalid launch request"})
    assert row_of(store, session_id).state == "working" and ends_of(store, session_id) == []


@pytest.mark.parametrize("error", [None, RuntimeError("There is no active turn to stop"), KeyError("gone")])
async def test_end_agent_stops_a_codex_engine_agents_turn_and_closes_its_runtime(store, monkeypatch, error):
    """The cancel stops a running turn and the close follows it. With no turn
    running, or no task, the cancel refuses and the close still ends the
    runtime, its credentials and its tokens."""
    coding = FakeCoding(error)
    monkeypatch.setattr(session_end, "get_coding_service", lambda: coding)
    session_id, _ = launch(store, harness="codex_engine")
    async with _client() as client:
        assert (await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP)).status_code == 204
    assert coding.calls == [("cancel", session_id), ("close", session_id)]
    assert row_of(store, session_id).group == "ended"
    assert interventions_of(store, session_id) == [("end", "user")]


async def test_end_agent_closes_an_idle_codex_engine_agents_runtime(store, monkeypatch):
    coding = FakeCoding(RuntimeError("There is no active turn to stop"))
    monkeypatch.setattr(session_end, "get_coding_service", lambda: coding)
    session_id, _ = launch(store, harness="codex_engine")
    append_event(db_uri=store.db_uri, event=ev.TurnEnded(
        **_envelope(store, session_id, "codex_engine"), source="engine",
        data=ev.TurnEndedData(turn_index=0, reason="stop"),
    ))
    assert row_of(store, session_id).state == "idle"
    async with _client() as client:
        assert (await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP)).status_code == 204
    assert coding.calls == [("cancel", session_id), ("close", session_id)]
    assert row_of(store, session_id).group == "ended"


async def test_a_cancel_that_fails_another_way_still_closes_the_runtime(store, monkeypatch, caplog):
    """The app-server is gone once the end is stored. The cancel's error is
    logged, the close still runs, and the end answers 204, so desktop main
    never retries an agent that is already Ended."""
    coding = FakeCoding(OSError("app-server gone"))
    monkeypatch.setattr(session_end, "get_coding_service", lambda: coding)
    session_id, _ = launch(store, harness="codex_engine")
    async with _client() as client:
        with caplog.at_level(logging.WARNING, logger=session_end.__name__):
            end = await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP)
    assert end.status_code == 204
    assert coding.calls == [("cancel", session_id), ("close", session_id)]
    assert row_of(store, session_id).group == "ended"
    assert [record.message for record in caplog.records if record.name == session_end.__name__] == [
        "factory_end_engine_cancel_failed",
    ]


async def test_end_agent_leaves_a_claude_code_agent_to_desktop_main(store, monkeypatch):
    coding = FakeCoding()
    monkeypatch.setattr(session_end, "get_coding_service", lambda: coding)
    session_id, _ = launch(store)
    async with _client() as client:
        assert (await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP)).status_code == 204
    assert coding.calls == []


async def test_end_agent_closes_the_hosted_tab_row_and_keeps_its_pid_for_the_exit(store):
    """An ended agent's row closes with the end, so no restore brings it back,
    and the exit that desktop main's stop then reports still matches its pid."""
    session_id, _ = launch(store)
    record_spawned(db_uri=store.db_uri, session_id=session_id, spawned=HostedTabSpawned(
        harness_session_id=session_id, pid=42, cwd="/w", worktree=None, extra_dirs=[], resume_effort=None,
        permission_pick=None, cowork_tools="flags",
    ))
    async with _client() as client:
        assert (await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP)).status_code == 204
        with read_transaction(db_uri=store.db_uri) as db:
            tab = db.get(FactoryHostedTab, session_id)
            assert (tab.pid, tab.closed_at is not None) == (42, True)
        closed_at = tab.closed_at
        # A second click leaves the row as the first one closed it.
        assert (await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP)).status_code == 204
    record_exit(db_uri=store.db_uri, session_id=session_id, exited=HostedTabExit(quitting=False, exit_code=None, pid=42))
    with read_transaction(db_uri=store.db_uri) as db:
        tab = db.get(FactoryHostedTab, session_id)
    assert (tab.pid, tab.closed_at is not None) == (None, True)
    assert closed_at is not None and row_of(store, session_id).state == "done"


async def test_cancel_on_the_inbox_confirm_keeps_the_agent_running(store):
    session_id, launch_seq = launch(store)
    request_close(store, session_id, launch_seq)
    (request,) = close_requests(store, session_id)
    keep = SESSION_CLOSE_KEEP_PATH.format(session_id=session_id)
    async with _client() as client:
        refused = await client.post(keep, headers=BEARER)
        assert refused.status_code == 403 and ask_row(store, request.ask_id).state == "open"
        assert (await client.post(keep, headers=WINDOW)).status_code == 204
        again = await client.post(keep, headers=WINDOW)
        assert (again.status_code, again.json()) == (404, {"detail": "close_request_not_found"})
    assert (ask_row(store, request.ask_id).state, ask_row(store, request.ask_id).decision) == ("answered", "keep_running")
    assert row_of(store, session_id).state == "working" and ends_of(store, session_id) == []
    assert read_interventions(db_uri=store.db_uri, session_id=session_id) == []


# session_close through the agent's own MCP endpoint.


@pytest.fixture
async def agent(store):
    session_id, launch_seq = launch(store)
    scope = SessionScope(db_uri=store.db_uri, user_id=OWNER, project_id=store.project_id,
                         work_item_id=store.work_item_id, harness="claude_code", flow_agent="build",
                         launch_mode="own_login", launch_seq=launch_seq)
    token = caps.mint(purpose="mcp", session_id=session_id, scope=scope)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_hook_app(db_uri=store.db_uri)),
                                 base_url="http://cowork") as client:
        async def call() -> dict:
            response = await client.post(MCP_PATH, headers={MCP_TOKEN_HEADER: token}, json={
                "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "session_close", "arguments": {}},
            })
            response.raise_for_status()
            result = response.json()["result"]
            assert result["isError"] is False
            return json.loads(result["content"][0]["text"])

        yield session_id, call


async def test_session_close_with_an_open_ask_asks_the_user_and_ends_nothing(store, agent):
    session_id, call = agent
    permission = open_ask(store, session_id, "permission")
    open_ask(store, session_id, "rule_proposal")
    assert await call() == {"closed": False, "needs_confirm": True, "open_asks": [permission]}
    # A second call reuses the one request the Inbox shows.
    assert await call() == {"closed": False, "needs_confirm": True, "open_asks": [permission]}
    (request,) = close_requests(store, session_id)
    state = read_factory_state(db_uri=store.db_uri)
    (shown,) = [ask for ask in state.open_asks if ask.kind == "session_close"]
    # The summary names the agent's kind, never its handle build-3f9a1c2e.
    assert (shown.ask_id, shown.session_id, shown.answerable_in, shown.summary) == (
        request.ask_id, session_id, ["inbox"], "End Build?",
    )
    assert shown.queue_blocked is False
    assert row_of(store, session_id).state == "needs_you"
    assert ends_of(store, session_id) == [] and ask_row(store, permission).state == "open"


async def test_session_close_without_an_open_ask_still_waits_for_the_user(store, agent):
    session_id, call = agent
    assert await call() == {"closed": False, "needs_confirm": True, "open_asks": []}
    (request,) = close_requests(store, session_id)
    # The request never holds the agent: it keeps working until the user answers.
    assert row_of(store, session_id).state == "working" and ends_of(store, session_id) == []
    async with _client() as client:
        assert (await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP)).status_code == 204
    assert ask_row(store, request.ask_id).decision == "end_agent"
    assert row_of(store, session_id).group == "ended"
    # A new request after the user kept the agent running opens a new card.
    session_id_2, seq_2 = launch(store, name="Review")
    request_close(store, session_id_2, seq_2)
    async with _client() as client:
        keep = SESSION_CLOSE_KEEP_PATH.format(session_id=session_id_2)
        assert (await client.post(keep, headers=WINDOW)).status_code == 204
    request_close(store, session_id_2, seq_2)
    assert sorted(row.state for row in close_requests(store, session_id_2)) == ["answered", "open"]


@pytest.mark.parametrize(("flow_agent", "name", "summary"), [
    ("build", "build-3f9a1c2e", "End Build?"),
    ("build", "build-3f9a1c2e-b", "End Build?"),
    ("build", "build-3f9a1c2e-27", "End Build?"),
    ("start_work", "start-work-3f9a1c2e", "End Scope?"),
    ("pr_review", "pr-review-3f9a1c2e-c", "End PR review?"),
])
def test_the_close_request_names_the_agents_kind_not_its_handle(store, flow_agent, name, summary):
    session_id, launch_seq = launch(store, flow_agent=flow_agent, name=name)
    assert request_close(store, session_id, launch_seq, flow_agent=flow_agent) is not None
    (request,) = close_requests(store, session_id)
    assert request.summary == summary


def test_every_flow_agent_has_a_label():
    assert set(FLOW_AGENT_LABELS) == set(get_args(FlowAgent))


def test_session_close_from_another_users_scope_is_refused(store):
    session_id, launch_seq = launch(store)
    scope = SessionScope(db_uri=store.db_uri, user_id="someone-else", project_id=store.project_id,
                         work_item_id=store.work_item_id, harness="claude_code", flow_agent="build",
                         launch_mode="own_login", launch_seq=launch_seq)
    with pytest.raises(session_end.SessionNotFound):
        session_end.request_close(scope=scope, session_id=session_id)
    assert close_requests(store, session_id) == []


def test_a_scope_with_another_launch_opens_nothing(store):
    session_id, launch_seq = launch(store)
    assert request_close(store, session_id, launch_seq + 1000) is None
    assert close_requests(store, session_id) == []
