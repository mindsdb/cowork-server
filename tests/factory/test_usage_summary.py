"""The usage summary: every local day's counts, the cost lines, the no-text
rule, and the read-only route that Factory health's Export… saves."""

from __future__ import annotations

import io
import json
import socket
import time
import zipfile
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from types import UnionType
from typing import Annotated, Union, get_args, get_origin
from uuid import uuid4
from zoneinfo import ZoneInfo

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from pydantic import BaseModel

from cowork.api.v1.endpoints.health import package_version
from cowork.coding.project_models import RepositoryResource
from cowork.common.settings.app_settings import get_app_settings
from cowork.common.settings.user_settings import UserSettings
from cowork.factory import codex_health, rule_proposals
from cowork.factory import events as ev
from cowork.factory.ask_records import RuleItem
from cowork.factory.codex_hook_inputs import CodexHook
from cowork.factory.contract import FACTORY_COORDINATOR_PATH, FACTORY_WORK_ITEMS_PATH, SESSION_END_PATH
from cowork.factory.coverage import TELEMETRY_OFF, TelemetryReading, read_factory_coverage, telemetry_readings
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event
from cowork.factory.cost_line_contracts import cost_line_key
from cowork.factory.hook_inputs import ClaudeHook
from cowork.factory.models import (
    FACTORY_METADATA,
    AskRow,
    FactoryEventRow,
    FactoryHookTimingRow,
    FactoryPromptSubmission,
    FactorySessionRecordRow,
    FactoryWorkItemRow,
)
from cowork.factory.queries.__main__ import main
from cowork.factory.records import launch_pick, record_request
from cowork.factory.schemas import FACTORY_USAGE_SUMMARY_PATH
from cowork.factory.snapshot import _read_snapshot, read_factory_state
from cowork.factory.usage_summary import (
    HookKind,
    SummaryVersions,
    UsageSummary,
    accepted_version,
    read_usage_summary,
    usage_summary_zip,
)
from cowork.factory.work_item_contracts import SourceLink
from cowork.factory.work_item_cost import read_cost_lines
from cowork.factory.work_items import get_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.server import create_app
from tests._launch_handoff import TOKEN
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_start_box
from tests.factory.test_agent_costs import _request, _turn
from tests.factory.test_coordinator import _answer_path, _propose, _proposal, _row, _set_state
from tests.factory.test_coordinator import _start as coordinator_card
from tests.factory.test_factory_coverage import START, _request_row, _turn_row
from tests.factory.test_handoff_answers import (
    _answer, _branch_start, _gate, _launch as _launch_agent, _launch_writer, _only_card, _release, _route,
    _routed_cards, _start_item, _submit_draft,
)
from tests.factory.test_launch_go import DESKTOP, check
from tests.factory.test_repository_facts import _undo, _window_post, agent, memory_on, work  # noqa: F401 - fixtures
from tests.factory.test_rule_cards import QUOTE, boundary
from tests.factory.test_rule_cards import call as propose_rule
from tests.factory.test_session_records import OWNER, _append, _turn_started
from tests.factory.test_start_box import PICK
from tests.factory.test_work_item_cost import TITLE, Store
from tests.factory.test_worktrees import make_repository

api = test_start_box.api
body = test_start_box.body

#: The sidecar's zone in these tests: 1 November 2026 ends daylight saving time.
ZONE = "America/New_York"
#: 08:00 local on 1 November, after daylight saving time ended at 02:00, and 09:00 local on 2 and 3 November.
DAY_1 = datetime(2026, 11, 1, 13, tzinfo=UTC)
DAY_2 = datetime(2026, 11, 2, 14, tzinfo=UTC)
DAY_3 = datetime(2026, 11, 3, 14, tzinfo=UTC)
#: 18:00 local on 3 November.
NOW = datetime(2026, 11, 3, 23, tzinfo=UTC)
MARKER = "marker-export-check-5521"
BRANCH = "wi-12-login-flake"
#: Another account in the same store, whose records no file of OWNER's holds.
SOMEONE = "someone"
VERSIONS = SummaryVersions(
    server="0.26.12.10.1rc11.dev302+g4ce9ed78f.d20261214", server_commit="a" * 40, api_digest="0123456789ab",
    api_markers=["usage-summary"], anton="2.26.12.15.1rc2", app="2.26.12.14.1", claude="2.1.322", codex=None,
)


@pytest.fixture(autouse=True)
def local_zone(monkeypatch):
    monkeypatch.setenv("TZ", ZONE)
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


@pytest.fixture
def store(factory_home, factory_work_item_project) -> Store:
    return Store(factory_home, factory_work_item_project)


def _launch(store: Store, session_id: str, *, at: datetime, harness: str = "claude_code", user_id: str = OWNER,
            **data) -> None:
    """A launch whose name and start line carry the day's marker and branch, which the file must leave out."""
    pick = ev.HarnessPick(harness=harness, mode="manual")
    append_event(db_uri=store.db_uri, event=ev.SessionLaunching(
        user_id=user_id, project_id=store.project, session_id=session_id, harness=harness, source="launcher", at=at,
        harness_session_id=session_id if harness == "anton" else None,
        data=ev.SessionLaunchingData(
            name=f"{MARKER} on {BRANCH}", flow_agent="start_work", mode="manual",
            launch=launch_pick(launched=pick),
            started_by="user", **data,
        ),
    ))


def _event(store: Store, event) -> None:
    append_event(db_uri=store.db_uri, event=event)


def _envelope(store: Store, session_id: str, at: datetime, harness: str = "claude_code") -> dict:
    return dict(user_id=OWNER, project_id=store.project, session_id=session_id, harness=harness, at=at)


def _proposed(store: Store, session_id: str, at: datetime, *, origin: str = "quoted", result: str = "pending",
              harness: str = "claude_code") -> None:
    _event(store, ev.MemoryProposed(**_envelope(store, session_id, at, harness), source="mcp", data=ev.MemoryProposedData(
        result=result, quote_passed=True, origin=origin, slot="rule", scope="project", ask_id="rule-card",
    )))


def _decided(store: Store, session_id: str, at: datetime, decision: str, *, waited: float,
             origin: str = "quoted", ask_id: str = "rule-card", index: int = 0) -> None:
    _event(store, ev.MemoryDecision(**_envelope(store, session_id, at), source="window", data=ev.RuleDecisionData(
        ask_id=ask_id, index=index, origin=origin, decision=decision, waited_seconds=waited,
    )))


def _rule_card(store: Store, ask_id: str, at: datetime, *, items: int, lessons: int = 0,
               harness: str = "claude_code") -> None:
    """A rule card that opened at ``at`` with ``items`` of the agent's rules and ``lessons`` that Anton learned, as
    ``rule_proposals._open_draft`` stores its items."""
    rules = [RuleItem(slot="rules", rule_kind="always", text=f"{MARKER} rule {index}", scope="global")
             for index in range(items)]
    rules += [RuleItem(slot="lessons", text=f"{MARKER} lesson {index}", scope="project", learned_by_anton=True)
              for index in range(lessons)]
    with write_transaction(db_uri=store.db_uri) as session:
        session.add(AskRow(
            ask_id=ask_id, user_id=OWNER, project_id=store.project, source="sidecar", kind="rule_proposal",
            harness=harness, summary=f"{MARKER} rules", questions=[], parts=[], secret=False,
            rules=[rule.model_dump(mode="json") for rule in rules], messages_unchecked=False, changes=[], files=[],
            answerable_in=["inbox"], state="open", opened_at=at,
        ))


def _local(day: int, hour: int, minute: int, zone: str = ZONE) -> datetime:
    """``hour``:``minute`` on ``day`` November 2026 in ``zone``, in UTC."""
    return datetime(2026, 11, day, hour, minute, tzinfo=ZoneInfo(zone)).astimezone(UTC)


def _answered_ask(store: Store, ask_id: str, at: datetime, *, level: str, decision: str,
                  start_box: bool = False) -> None:
    with write_transaction(db_uri=store.db_uri) as session:
        session.add(AskRow(
            ask_id=ask_id, user_id=OWNER, project_id=store.project, source="sidecar", kind="next_agent",
            summary=f"{MARKER} next agent", questions=[], parts=[], secret=False, rules=[], messages_unchecked=False,
            changes=[], files=[], answerable_in=["inbox"], state="answered", opened_at=at - timedelta(minutes=1),
            answered_at=at, closed_at=at, answered_in="inbox", decision=decision, memory_level=level,
            start_request_digest="d" * 64 if start_box else None,
        ))


def _hook_times(store: Store, at: datetime, kind: str, values: list[float], *, harness: str = "claude_code",
                user_id: str = OWNER) -> None:
    with write_transaction(db_uri=store.db_uri) as session:
        session.add_all(FactoryHookTimingRow(received_at=at, user_id=user_id, harness=harness, kind=kind,
                                             handling_ms=value) for value in values)


def _summary(store: Store, *, now: datetime = NOW) -> UsageSummary:
    with read_transaction(db_uri=store.db_uri) as session:
        return read_usage_summary(session=session, user_id=OWNER, now=now, versions=VERSIONS,
                                  cost_lines=read_cost_lines(session=session, owner_user_id=OWNER))


def _json_text(summary: UsageSummary) -> str:
    archive = zipfile.ZipFile(io.BytesIO(usage_summary_zip(summary)))
    member, = archive.namelist()
    return archive.read(member).decode()


def _day(summary: UsageSummary, day: date):
    found, = [entry for entry in summary.days if entry.date == day]
    return found


def _path(summary: UsageSummary, day: date, path: str):
    found, = [entry for entry in _day(summary, day).paths if entry.launch_path == path]
    return found


def test_a_file_on_day_3_holds_days_1_2_and_3_with_counts_per_harness_and_path(store):
    _launch(store, "claude-1", at=DAY_1, telemetry="cowork")
    _turn(store=store, project=store.project, session_id="claude-1", index=0, began=DAY_1 + timedelta(minutes=1),
          requests=[_request(session_id="claude-1", request_id="a", turn=0, at=DAY_1 + timedelta(minutes=1),
                             cost="0.01")])
    _launch(store, "codex-tab", at=DAY_2, harness="codex_tab")
    _launch(store, "codex-engine", at=DAY_2, harness="codex_engine")
    _launch(store, "anton", at=DAY_3, harness="anton")
    _launch(store, "theirs", at=DAY_3, user_id="someone")

    summary = _summary(store)

    assert [day.date for day in summary.days] == [date(2026, 11, 1), date(2026, 11, 2), date(2026, 11, 3)]
    first = _path(summary, date(2026, 11, 1), "claude_own_login")
    assert (first.agents, first.turns, first.turns_with_requests, first.priced_requests) == (1, 1, 1, 1)
    codex, = [entry for entry in _day(summary, date(2026, 11, 2)).harnesses if entry.harness == "codex"]
    assert (codex.agents, codex.per_path) == (2, {"codex_tab": 1, "codex_engine": 1})
    # Another account's agent counts nowhere.
    assert [(path.launch_path, path.agents) for path in _day(summary, date(2026, 11, 3)).paths] == [("anton", 1)]
    assert summary.versions == VERSIONS
    assert summary.utc_offset_minutes == -300


def test_a_day_counts_rule_cards_with_antons_lessons_apart(store):
    """Criterion 5's rule cards: 2 proposals, 1 save and 1 drop. The proposals are the items on the day's cards, so
    a proposal of an item already on the card adds none. The answer routes' tests below count its next-agent asks,
    and the writers' test below its cards."""
    _launch(store, "agent", at=DAY_3)
    _rule_card(store, "rule-card", DAY_3, items=2)
    for result in ("pending", "pending", "pending", "duplicate"):
        _proposed(store, "agent", DAY_3, result=result)
    # The card's first answer waited 20 seconds. Its second item's 40 seconds count in no median.
    _decided(store, "agent", DAY_3 + timedelta(minutes=1), "save", waited=20)
    _decided(store, "agent", DAY_3 + timedelta(minutes=2), "drop", waited=40, index=1)
    _rule_card(store, "lesson-card", DAY_3, items=0, lessons=1, harness="anton")
    _decided(store, "agent", DAY_3 + timedelta(minutes=3), "save", waited=5, origin="learned_by_anton",
             ask_id="lesson-card")

    today = _day(_summary(store), date(2026, 11, 3))

    cards = today.rule_cards
    assert (cards.cards.proposals, cards.cards.saves, cards.cards.drops, cards.cards.edits) == (2, 1, 1, 0)
    assert cards.cards.median_answer_seconds == 20
    assert cards.proposals_by_harness == {"claude_code": 2}
    assert (cards.anton_lessons.proposals, cards.anton_lessons.saves) == (1, 1)
    assert cards.anton_lessons.median_answer_seconds == 5


def test_the_median_takes_one_wait_per_card_and_autopilot_saves_count_apart(store):
    _launch(store, "agent", at=DAY_3)
    for ask_id, waits in (("slow", (60, 61, 62)), ("quick", (10,))):
        _rule_card(store, ask_id, DAY_3, items=len(waits))
        for index, waited in enumerate(waits):
            _decided(store, "agent", DAY_3 + timedelta(seconds=waited), "save", waited=waited, ask_id=ask_id,
                     index=index)
    _proposed(store, "agent", DAY_3, result="saved")

    cards = _day(_summary(store), date(2026, 11, 3)).rule_cards.cards

    # One wait per card: 60 and 10, where one per item would give 60.5.
    assert cards.median_answer_seconds == 35
    assert (cards.proposals, cards.saves, cards.autosaves) == (4, 4, 1)


def _rule_counts(home) -> dict[str, int]:
    """Every day's rule-card counts summed, so a test that runs across local midnight counts the same."""
    with read_transaction(db_uri=home.db_uri) as session:
        summary = read_usage_summary(session=session, user_id=OWNER, now=datetime.now(UTC), versions=VERSIONS,
                                     cost_lines=read_cost_lines(session=session, owner_user_id=OWNER))
    counts: Counter[str] = Counter()
    for day in summary.days:
        cards = day.rule_cards.cards
        counts.update(proposals=cards.proposals, saves=cards.saves, edits=cards.edits, drops=cards.drops,
                      undos=cards.undos, autosaves=cards.autosaves)
        counts.update({f"by_{harness}": count for harness, count in day.rule_cards.proposals_by_harness.items()})
    return {name: count for name, count in counts.items() if count}


async def test_the_writers_rule_cards_count_each_item_once_with_undos_and_autopilot_saves_apart(
    agent, memory_on, handoff_held, monkeypatch, factory_home,
):
    scope, token, client = agent
    boundary(scope, start=True)
    pending = await propose_rule(client, token)
    # The same item again adds nothing to the turn's card, though it writes a second pending proposal.
    assert await propose_rule(client, token) == pending
    assert await propose_rule(client, token, text="Use green.") == pending
    boundary(scope, start=False)
    choices = {"items": [{"index": 0, "decision": "save"}, {"index": 1, "decision": "drop"}]}
    answered = await _window_post(f"/asks/{pending['ask_id']}/answer", json=choices)
    assert answered.status_code == 200, answered.text
    assert (await _undo(pending["ask_id"])).status_code == 200
    # Autopilot saves a project lesson with no card.
    (factory_home.home / "projects" / "alpha").mkdir(parents=True)
    monkeypatch.setattr(rule_proposals, "get_user_settings", lambda scope: UserSettings(memory_mode="autopilot"))
    boundary(scope, start=True, index=2)
    saved = await mcp.library_call(client, token, "memory_propose", slot="lessons", scope="project",
                                   text="Prefer purple in every chart.", quote=QUOTE)
    assert saved == {"state": "saved"}

    assert _rule_counts(factory_home) == {
        "proposals": 2, "saves": 1, "drops": 1, "undos": 1, "autosaves": 1, "by_claude_code": 2,
    }


def test_a_day_counts_rule_card_edits_and_undos_and_each_stopped_watchers_project_once(store):
    _launch(store, "agent", at=DAY_3)
    _rule_card(store, "rule-card", DAY_3, items=1)
    _decided(store, "agent", DAY_3 + timedelta(minutes=1), "edit", waited=10)
    _decided(store, "agent", DAY_3 + timedelta(minutes=2), "undo", waited=0)
    other_project = str(uuid4())
    for project_id in (store.project, store.project, other_project):
        _event(store, ev.LibraryWatcherStopped(user_id=OWNER, project_id=project_id, at=DAY_3,
                                               data=ev.LibraryWatcherStoppedData(project_id=project_id, entries=9,
                                                                                 largest_folder="note")))

    today = _day(_summary(store), date(2026, 11, 3))

    assert (today.rule_cards.cards.edits, today.rule_cards.cards.undos) == (1, 1)
    assert today.library_watchers_stopped == 2


def _next_agent_counts(home) -> dict:
    """Every day's next-agent counts summed, so a test that runs across local midnight counts the same."""
    with read_transaction(db_uri=home.db_uri) as session:
        summary = read_usage_summary(session=session, user_id=OWNER, now=datetime.now(UTC), versions=VERSIONS,
                                     cost_lines=read_cost_lines(session=session, owner_user_id=OWNER))
    counts = {"answered": Counter(), "starts": Counter(), "coordinator_proposals": Counter(),
              "coordinator_proposal_starts": Counter(), "start_box": Counter(), "coordinator_starts": Counter(),
              "without_level": 0, "under_pressure": 0}
    for day in summary.days:
        asks = day.next_agent_asks
        counts["answered"].update(asks.answered_by_level)
        counts["starts"].update(asks.starts_by_level)
        counts["coordinator_proposals"].update(asks.coordinator_proposals_answered_by_level)
        counts["coordinator_proposal_starts"].update(asks.coordinator_proposal_starts_by_level)
        counts["start_box"].update(asks.start_box_starts_by_level)
        counts["coordinator_starts"].update(asks.coordinator_starts_by_level)
        counts["without_level"] += asks.answered_without_level
        counts["under_pressure"] += asks.starts_under_pressure
    return counts


def _stored_level(home, ask_id: str) -> str | None:
    with read_transaction(db_uri=home.db_uri) as session:
        return session.get(AskRow, ask_id).memory_level


async def test_next_agent_answers_count_by_the_level_each_answer_sent(api, body, factory_home):
    """Criterion 5 through the answer routes: the Start box's Start, a hand-off's Not now with a level and one
    with none, its Start, an ended card's Rerun and a Project's coordinator Start each count by the level its card
    sent, and each origin in its own count."""
    async with api as client:
        item_id, first = await _start_item(client, body, "general")
        item = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=item_id)
        sign_off = _submit_draft(db_uri=factory_home.db_uri, item=item, sid=first, draft="Draft for the next agent")
        # Only a next-agent ask takes a level, so a sign-off that sends one is refused and stays open.
        refused = await _answer(client, sign_off, "sign_off", memory_level="warning")
        assert refused.status_code == 422, refused.text
        assert (await _answer(client, sign_off, "sign_off")).status_code == 200

        warned = _only_card(factory_home)
        assert (await _answer(client, warned, "not_now", memory_level="warning")).status_code == 200
        await _gate(client, item_id)
        unread = _only_card(factory_home)
        assert (await _answer(client, unread, "not_now")).status_code == 200
        await _gate(client, item_id)
        started = _only_card(factory_home)
        answer = await _answer(client, started, "start", pick=PICK, memory_level="critical")
        assert answer.status_code == 200, answer.text
        session_id = await _launch_agent(client, started.ask_id)
        ended = await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP)
        assert ended.status_code == 204, ended.text
        recovery = _only_card(factory_home)
        assert recovery.handoff.kind == "ended"
        assert (await _answer(client, recovery, "rerun", memory_level="normal")).status_code == 200
        coordinator = await client.post(FACTORY_COORDINATOR_PATH, headers=test_start_box.START,
                                        json=coordinator_card(body["project_id"], memory_level="critical"))
        assert coordinator.status_code == 201, coordinator.text

    assert [_stored_level(factory_home, card.ask_id) for card in (warned, unread, started, recovery)] == [
        "warning", None, "critical", "normal",
    ]
    counts = _next_agent_counts(factory_home)
    assert counts["answered"] == {"warning": 1, "critical": 1, "normal": 1}
    assert counts["starts"] == {"critical": 1}
    assert counts["start_box"] == {"warning": 1}
    # A coordinator's Start counts apart from the Start box's first agents.
    assert counts["coordinator_starts"] == {"critical": 1}
    assert counts["without_level"] == 1
    assert counts["under_pressure"] == 3


async def test_three_hand_off_asks_answered_at_warning_count_three_answers_and_their_one_start(
    api, body, factory_home,
):
    """Criterion 5's next-agent counts through the answer routes: two Not nows and a Start, each at warning, count
    three answers and one Start at warning. The Start box's own Start counts apart."""
    async with api as client:
        item_id, _ = await _start_item(client, body, "general")
        await _gate(client, item_id)
        for _ in range(2):
            declined = _only_card(factory_home)
            assert (await _answer(client, declined, "not_now", memory_level="warning")).status_code == 200
            await _gate(client, item_id)
        started = _only_card(factory_home)
        answer = await _answer(client, started, "start", pick=PICK, memory_level="warning")
        assert answer.status_code == 200, answer.text

    counts = _next_agent_counts(factory_home)
    assert counts["answered"] == {"warning": 3}
    assert counts["starts"] == {"warning": 1}
    assert counts["start_box"] == {"warning": 1}
    assert counts["without_level"] == 0


async def test_a_coordinators_proposal_counts_its_not_now_and_once_when_a_hand_offs_start_answers_it(
    api, body, factory_home,
):
    async with api as client:
        item_id, proposal, gate = await _routed_cards(client, body, factory_home)
        declined = _propose(factory_home, project_id=body["project_id"], work_item_id=item_id, flow_agent="build")
        card, = [card for card in read_factory_state(db_uri=factory_home.db_uri).open_asks if card.ask_id == declined]
        assert (await _answer(client, card, "not_now", memory_level="critical")).status_code == 200
        routed = await _answer(client, gate, "start", pick=PICK, memory_level="warning", **_route(proposal))
        assert routed.status_code == 200, routed.text

    assert _stored_level(factory_home, declined) == "critical"
    # The proposal the hand-off's Start answered keeps the level too, which counts once its go no longer names it.
    assert _stored_level(factory_home, proposal.ask_id) == "warning"
    counts = _next_agent_counts(factory_home)
    # The hand-off's Start answered the coordinator's proposal with it, and the click counts once.
    assert counts["answered"] == {"warning": 1}
    assert counts["starts"] == {"warning": 1}
    # The coordinator's other proposal counts apart from the hand-offs' asks.
    assert counts["coordinator_proposals"] == {"critical": 1}
    assert counts["coordinator_proposal_starts"] == {}
    assert counts["without_level"] == 0


async def test_an_ended_cards_start_counts_as_an_answer_and_only_the_agent_it_opens_counts_as_a_start(
    api, body, factory_home, tmp_path, add_work_item_project_resources,
):
    """A Build agent that ends without a hand-off leaves an ended card. Its Start starts no agent: it opens Review's
    card, whose own Start starts Review."""
    async with api as client:
        item_id, _ = await _start_item(client, body, "small_fix")
        await _gate(client, item_id)
        build = _only_card(factory_home)
        checkout = make_repository(tmp_path, "parser")
        add_work_item_project_resources(RepositoryResource(
            id="parser", name="parser", source_url="https://github.com/example/parser",
            local_path=str(checkout), default_branch="staging",
        ))
        started = await _branch_start(client, build, pick=PICK, memory_level="normal")
        assert started.status_code == 200, started.text
        writer = await _launch_writer(client, build)
        ended = await client.post(SESSION_END_PATH.format(session_id=writer), headers=DESKTOP)
        assert ended.status_code == 204, ended.text
        await _release(client, writer)
        recovery = _only_card(factory_home)
        assert recovery.handoff.kind == "ended"
        answered = await _answer(client, recovery, "start", memory_level="warning")
        assert answered.status_code == 200, answered.text
        review = _only_card(factory_home)
        assert review.proposal.flow_agent == "review"
        answered = await _answer(client, review, "start", pick=PICK, memory_level="warning")
        assert answered.status_code == 200, answered.text

    assert _stored_level(factory_home, recovery.ask_id) == "warning"
    counts = _next_agent_counts(factory_home)
    assert counts["answered"] == {"normal": 1, "warning": 2}
    assert counts["starts"] == {"normal": 1, "warning": 1}
    # Review's Start and the Start box's first agent, which the Start box started at warning.
    assert counts["start_box"] == {"warning": 1}
    assert counts["under_pressure"] == 2


async def test_a_go_that_the_go_check_withdrew_counts_as_an_answer_and_not_as_a_start(api, body, factory_home):
    """The work item closed between the Start and the go check, so no agent started: the coordinator's proposal
    counts as an answer at its level and not as a Start, and the Start box's first agent counts nowhere."""
    item_id, proposal = _proposal(factory_home=factory_home, project_id=body["project_id"])
    async with api as client:
        start = {"decision": "start", "opened_seq": _row(proposal).opened_seq, "pick": PICK, "memory_level": "warning"}
        answered = await client.post(_answer_path(proposal), headers=test_start_box.START, json=start)
        assert answered.status_code == 200, answered.text
        boxed = await client.post(FACTORY_WORK_ITEMS_PATH, headers=test_start_box.START, json=body)
        assert boxed.status_code == 201, boxed.text
        recorded = _next_agent_counts(factory_home)
        assert (recorded["coordinator_proposal_starts"], recorded["start_box"]) == ({"warning": 1}, {"warning": 1})
        for closed in (item_id, boxed.json()["id"]):
            _set_state(factory_home.db_uri, closed, "dropped")
        for go in (proposal, boxed.json()["proposal_ask_id"]):
            refused = await check(client, session_id=str(uuid4()), ask_id=go)
            assert (refused.status_code, refused.json()) == (409, {"detail": "go_work_item_closed"}), go
            assert (_row(go).state, _stored_level(factory_home, go)) == ("withdrawn", "warning")

    counts = _next_agent_counts(factory_home)
    assert counts["coordinator_proposals"] == {"warning": 1}
    assert counts["coordinator_proposal_starts"] == {}
    assert counts["start_box"] == {}
    assert counts["under_pressure"] == 0


def test_each_harness_and_hook_kind_has_its_p50_and_p95_per_day(store):
    _hook_times(store, DAY_1, "PreToolUse", [float(ms) for ms in range(100, 0, -1)])
    _hook_times(store, DAY_1, "Stop", [4.0])
    _hook_times(store, DAY_1, "PreToolUse", [300.0, 100.0], harness="codex_tab")
    _hook_times(store, DAY_2, "PreToolUse", [20.0, 10.0])
    _hook_times(store, DAY_2, f"{MARKER} hook", [1.0])
    _hook_times(store, DAY_2, f"another {MARKER} hook", [3.0])
    # Another account's hooks count in no file of OWNER's, on a day of OWNER's or on a day of their own.
    _hook_times(store, DAY_1, "PreToolUse", [9000.0], user_id=SOMEONE)
    _hook_times(store, DAY_1 - timedelta(days=1), "Stop", [1.0], user_id=SOMEONE)

    summary = _summary(store)

    first = _day(summary, date(2026, 11, 1)).hook_times
    assert sorted(first) == ["claude_code", "codex_tab"]
    claude, codex = first["claude_code"], first["codex_tab"]
    assert (claude["PreToolUse"].hooks, claude["PreToolUse"].p50_ms, claude["PreToolUse"].p95_ms) == (100, 50.5, 95.05)
    assert (claude["Stop"].p50_ms, claude["Stop"].p95_ms) == (4.0, 4.0)
    assert (codex["PreToolUse"].hooks, codex["PreToolUse"].p50_ms, codex["PreToolUse"].p95_ms) == (2, 200.0, 290.0)
    second = _day(summary, date(2026, 11, 2)).hook_times
    assert sorted(second["claude_code"]) == ["PreToolUse", "other"]
    assert second["claude_code"]["PreToolUse"].p50_ms == 15.0
    # Two kinds outside the hook events' names count as one ``other``.
    other = second["claude_code"]["other"]
    assert (other.hooks, other.p50_ms) == (2, 2.0)
    assert summary.days[0].date == date(2026, 11, 1)
    # A later file holds the earlier day's times unchanged: they live in the store.
    assert _day(_summary(store, now=NOW + timedelta(days=1)), date(2026, 11, 1)).hook_times == first


def test_telemetry_off_counts_as_coverage_reads_it_with_no_requests_and_untrusted_hooks_per_day(store):
    """The telemetry-off count reads the same states Factory health shows. The no-request count reads the request
    records alone, and Factory health shows no figure for it."""
    _launch(store, "exporter", at=DAY_3, telemetry="user_exporter")
    _turn(store=store, project=store.project, session_id="exporter", index=0, began=DAY_3 + timedelta(minutes=1),
          requests=[])
    _launch(store, "quiet", at=DAY_3, telemetry="cowork")
    _turn(store=store, project=store.project, session_id="quiet", index=0, began=DAY_3 + timedelta(minutes=1),
          requests=[])
    _launch(store, "working", at=DAY_3, telemetry="cowork")
    _turn(store=store, project=store.project, session_id="working", index=0, began=DAY_3 + timedelta(minutes=1),
          requests=[_request(session_id="working", request_id="w", turn=0, at=DAY_3 + timedelta(minutes=1),
                             cost="0.01")])
    _launch(store, "anton", at=DAY_3, harness="anton")
    _launch(store, "codex", at=DAY_3, harness="codex_tab")
    _event(store, ev.SessionTrustPending(**_envelope(store, "codex", DAY_3 + timedelta(seconds=10), "codex_tab"),
                                         source="sidecar"))

    summary = _summary(store)

    claude = _path(summary, date(2026, 11, 3), "claude_own_login")
    assert (claude.agents, claude.telemetry_off, claude.no_request_records) == (3, 2, 2)
    with read_transaction(db_uri=store.db_uri) as session:
        coverage = read_factory_coverage(session=session, user_id=OWNER, now=NOW)
    assert sum(row.telemetry in TELEMETRY_OFF for row in coverage.sessions) == sum(
        path.telemetry_off for path in _day(summary, date(2026, 11, 3)).paths
    )
    # An Anton agent with no request records counts in the day's figure.
    assert _path(summary, date(2026, 11, 3), "anton").no_request_records == 1
    assert _path(summary, date(2026, 11, 3), "codex_tab").untrusted_hooks == 1


@pytest.mark.parametrize("zone", [ZONE, "Pacific/Auckland"])
def test_records_on_either_side_of_local_midnight_count_on_their_local_days(store, monkeypatch, zone):
    """23:30 and 00:30 local fall on one UTC date west of UTC and on two east of it, so a day taken from the UTC
    date would move one of them."""
    monkeypatch.setenv("TZ", zone)
    time.tzset()
    late, early = _local(2, 23, 30, zone), _local(3, 0, 30, zone)
    _launch(store, "agent", at=late, telemetry="cowork")
    _turn(store=store, project=store.project, session_id="agent", index=0, began=late, requests=[
        _request(session_id="agent", request_id="late", turn=0, at=late + timedelta(seconds=1), cost="0.01"),
    ])
    _rule_card(store, "rule-card", late, items=1)
    _decided(store, "agent", early, "save", waited=3600)
    _answered_ask(store, "next", early, level="warning", decision="start")
    _hook_times(store, late, "Stop", [2.0])
    _hook_times(store, early, "Stop", [4.0, 6.0])

    summary = _summary(store, now=early + timedelta(hours=1))

    assert [day.date for day in summary.days] == [date(2026, 11, 2), date(2026, 11, 3)]
    before, after = summary.days
    path, = before.paths
    assert (path.agents, path.turns, path.priced_requests) == (1, 1, 1)
    assert after.paths == []
    assert (before.rule_cards.cards.proposals, before.rule_cards.cards.saves) == (1, 0)
    assert (after.rule_cards.cards.proposals, after.rule_cards.cards.saves) == (0, 1)
    assert (before.next_agent_asks.answered_by_level, after.next_agent_asks.answered_by_level) == ({}, {"warning": 1})
    assert (before.hook_times["claude_code"]["Stop"].hooks, after.hook_times["claude_code"]["Stop"].hooks) == (1, 2)


@pytest.mark.parametrize("running", [False, True])
def test_a_turn_that_runs_past_midnight_counts_its_agent_with_requests_on_both_days(store, running):
    """A turn still running at the export has no turn record yet, so its clock marks the day it began."""
    began = _local(2, 23, 58)
    _launch(store, "agent", at=began - timedelta(minutes=1), telemetry="cowork")
    if running:
        _append(store=store, event=_turn_started(project=store.project, session_id="agent", index=0, at=began))
        for minute in (3, 4):
            # The second request settles the first while the turn still runs, and itself waits to settle.
            record_request(db_uri=store.db_uri, request=_request(
                session_id="agent", request_id=f"after-midnight-{minute}", turn=0,
                at=began + timedelta(minutes=minute), cost="0.01",
            ), now=began + timedelta(minutes=minute))
    else:
        _turn(store=store, project=store.project, session_id="agent", index=0, began=began, seconds=300, requests=[
            _request(session_id="agent", request_id="after-midnight", turn=0, at=began + timedelta(minutes=3),
                     cost="0.01"),
        ])

    summary = _summary(store)

    first, second = (_path(summary, day, "claude_own_login") for day in (date(2026, 11, 2), date(2026, 11, 3)))
    # The turn began on day 2 and holds the requests, so day 2's agent has its requests. Only a closed turn counts
    # in the day's turns.
    closed = 0 if running else 1
    assert (first.agents, first.turns, first.turns_with_requests, first.no_request_records) == (1, closed, closed, 0)
    assert first.requests_by_maker == {}
    # Day 3 holds the request and the agent that made it.
    assert (second.agents, second.turns, second.no_request_records, second.requests_by_maker) == (
        1, 0, 0, {"session": 1},
    )


@pytest.mark.parametrize("relaunch", ["restore", "resume", "reopen"])
def test_a_later_launch_of_an_idle_agent_starts_no_agent_that_day(store, relaunch):
    _launch(store, "agent", at=DAY_2, telemetry="cowork")
    _launch(store, "agent", at=DAY_3, telemetry="cowork", relaunch=relaunch)
    _launch(store, "tab", at=DAY_3, harness="codex_tab", telemetry="cowork", trust_step=True)
    _launch(store, "tab", at=DAY_3 + timedelta(minutes=1), harness="codex_tab", telemetry="cowork")

    summary = _summary(store)

    assert [(day.date, [(path.launch_path, path.agents, path.no_request_records) for path in day.paths])
            for day in summary.days] == [
        (date(2026, 11, 2), [("claude_own_login", 1, 1)]),
        (date(2026, 11, 3), [("codex_tab", 1, 1)]),
    ]


def test_a_restored_tab_held_at_its_trust_step_counts_on_that_day_as_an_untrusted_agent(store):
    """The restore starts no new agent, but the tab waited on Cowork's hooks being trusted that day, and ran
    nothing."""
    _launch(store, "tab", at=DAY_2, harness="codex_tab", telemetry="cowork")
    _launch(store, "tab", at=DAY_3, harness="codex_tab", telemetry="cowork", relaunch="restore")
    _event(store, ev.AdapterDegraded(**_envelope(store, "tab", DAY_3 + timedelta(seconds=5), "codex_tab"),
                                     source="launcher", data=ev.AdapterDegradedData(reason=ev.TRUST_STEP_REASON)))

    summary = _summary(store)

    tab = _path(summary, date(2026, 11, 3), "codex_tab")
    assert (tab.agents, tab.untrusted_hooks, tab.no_request_records) == (1, 1, 1)
    assert _path(summary, date(2026, 11, 2), "codex_tab").untrusted_hooks == 0


def test_a_request_waiting_to_settle_counts_as_arrived_for_its_agent(store):
    """As the telemetry state counts it: the agent's first turn still runs, so its request waits to settle."""
    _launch(store, "agent", at=DAY_3, telemetry="cowork")
    began = DAY_3 + timedelta(minutes=1)
    _append(store=store, event=_turn_started(project=store.project, session_id="agent", index=0, at=began))
    record_request(db_uri=store.db_uri, request=_request(
        session_id="agent", request_id="waiting", turn=0, at=began + timedelta(seconds=1), cost="0.01",
    ), now=began + timedelta(seconds=1))

    path = _path(_summary(store), date(2026, 11, 3), "claude_own_login")

    assert (path.agents, path.no_request_records, path.telemetry_off, path.turns) == (1, 0, 0, 0)


def test_a_running_turns_settled_request_counts_in_the_route_as_in_the_file(store):
    _launch(store, "agent", at=DAY_3, telemetry="cowork")
    began = DAY_3 + timedelta(minutes=1)
    _append(store=store, event=_turn_started(project=store.project, session_id="agent", index=0, at=began))
    for second in (1, 2):
        # The agent's next request settles the one before it while the turn still runs.
        record_request(db_uri=store.db_uri, request=_request(
            session_id="agent", request_id=f"r{second}", turn=0, at=began + timedelta(seconds=second), cost="0.01",
        ), now=began + timedelta(seconds=second))
    now = began + timedelta(seconds=5)

    with read_transaction(db_uri=store.db_uri) as session:
        group, = read_factory_coverage(session=session, user_id=OWNER, now=now).groups
    path = _path(_summary(store, now=now), date(2026, 11, 3), "claude_own_login")

    assert (group.source, group.turns, group.requests_by_maker, group.priced_requests) == ("hook", 0, {"session": 1}, 1)
    assert (path.requests_by_maker, path.priced_requests) == (group.requests_by_maker, group.priced_requests)


def _missing_telemetry_from(store: Store, session_id: str, at: datetime) -> None:
    """A request the tab's hooks saw at ``at`` on its launch, whose telemetry never arrives."""
    with write_transaction(db_uri=store.db_uri) as session:
        launch_seq = session.scalar(sa.select(FactoryEventRow.seq).where(
            FactoryEventRow.session_id == session_id, FactoryEventRow.kind == "session.launching",
        ))
        codex_health.observe_hook(session=session, session_id=session_id, launch_seq=launch_seq, at=at)


def test_a_codex_tab_whose_telemetry_never_arrives_reads_off_in_the_route_and_the_file_and_keeps_its_spend(store):
    """The route and the file read one state for both tabs. The tab whose
    telemetry stopped arriving keeps its settled spend in view beside its
    warning, while the tab whose own exporter takes its telemetry has no cost.
    test_codex_measurements shows the kept spend on a tab whose hooks run."""
    _launch(store, "tab", at=DAY_3, harness="codex_tab", telemetry="cowork")
    _missing_telemetry_from(store, "tab", DAY_3 + timedelta(minutes=1))
    _launch(store, "own", at=DAY_3, harness="codex_tab", telemetry="user_exporter")
    now = DAY_3 + timedelta(minutes=2)

    with read_transaction(db_uri=store.db_uri) as session:
        coverage = read_factory_coverage(session=session, user_id=OWNER, now=now)
        readings = telemetry_readings(session=session, session_ids=["tab", "own"], now=now)
    snapshot = _read_snapshot(db_uri=store.db_uri, now=now, owner_user_id=OWNER)
    path = _path(_summary(store, now=now), date(2026, 11, 3), "codex_tab")

    assert sorted((row.session_id, row.telemetry) for row in coverage.sessions) == [
        ("own", "codex_not_arriving"), ("tab", "codex_not_arriving"),
    ]
    assert readings == {
        "tab": TelemetryReading(state="codex_not_arriving", cost_unavailable=False),
        "own": TelemetryReading(state="codex_not_arriving", cost_unavailable=True),
    }
    rows = {row.session_id: row for row in snapshot.sessions}
    costs = {cost.session_id: cost for cost in snapshot.session_costs}
    assert rows["tab"].codex_telemetry_missing
    assert costs["own"].cost_unavailable
    assert (path.agents, path.telemetry_off) == (2, 2)


def test_a_codex_gap_that_fired_on_day_3_reads_no_warning_on_the_tabs_earlier_days(store):
    """The tab's launch spans days 1 to 3, and its telemetry stopped arriving on day 3 alone."""
    _launch(store, "tab", at=DAY_1, harness="codex_tab", telemetry="cowork")
    _missing_telemetry_from(store, "tab", DAY_3)
    codex_health.expire_due(db_uri=store.db_uri, now=DAY_3 + timedelta(minutes=1))

    summary = _summary(store)
    with read_transaction(db_uri=store.db_uri) as session:
        coverage = read_factory_coverage(session=session, user_id=OWNER, now=NOW)

    first = _path(summary, date(2026, 11, 1), "codex_tab")
    assert (first.agents, first.telemetry_off) == (1, 0)
    assert [(row.session_id, row.telemetry) for row in coverage.sessions] == [("tab", "codex_not_arriving")]


def test_a_no_row_harness_counts_every_request_unpriced_with_its_reason(store):
    """The coverage tests' rows begin at their ``START``, 04:00 on 2 November here."""
    _launch(store, "agent", at=START, telemetry="cowork")
    _turn_row(store=store, session_id="agent", index=0)
    _turn_row(store=store, session_id="agent", index=1, ended=START + timedelta(minutes=2), complete=False)
    for index in (0, 1):
        _request_row(store=store, session_id="agent", request_id=f"r{index}", turn=0, usd=None, reason="no_row",
                     maker="subagent" if index else "session")

    path = _path(_summary(store, now=START + timedelta(hours=1)), date(2026, 11, 2), "claude_own_login")

    assert (path.turns, path.turns_with_requests, path.incomplete_turns) == (1, 1, 1)
    assert (path.priced_requests, path.unpriced_requests_by_reason) == (0, {"no_row": 2})
    assert path.requests_by_maker == {"session": 1, "subagent": 1}


def test_an_unpriced_reason_the_pricing_never_gives_counts_as_unknown_as_coverage_counts_it(store):
    _launch(store, "agent", at=START, telemetry="cowork")
    _turn_row(store=store, session_id="agent", index=0)
    _request_row(store=store, session_id="agent", request_id="null", turn=0, usd=None, reason=None)
    _request_row(store=store, session_id="agent", request_id="newer", turn=0, usd=None, reason="a_later_reason")

    summary = _summary(store, now=START + timedelta(hours=1))

    assert _path(summary, date(2026, 11, 2), "claude_own_login").unpriced_requests_by_reason == {"unknown": 2}
    assert "a_later_reason" not in _json_text(summary)


def _their_records(store: Store) -> str:
    """Another account's work item, agent and coordinator in the same store. Returns the work item's ID."""
    theirs = store.item(owner=SOMEONE, sources=[SourceLink(
        provider="linear", ref="OPS-7", url="https://linear.app/acme/issue/OPS-7/their-ticket",
    )])
    store.agent("their-build", theirs, "build", model="glm-flash-5-3", user_id=SOMEONE)
    store.request("their-build", "glm-flash-5-3", 3_000)
    store.agent("their-coordinator", None, "coordinator", model="claude-sonnet-5-5", minute=3, user_id=SOMEONE)
    store.request("their-coordinator", "claude-sonnet-5-5", 55)
    return theirs


def test_the_file_holds_no_text_and_names_a_repository_only_inside_a_cost_line(store):
    item = store.item(text=f"{MARKER}: the login test fails on {BRANCH} one run in ten")
    store.agent("build-sess-4d2", item, "build", model="glm-flash-5-3")
    store.request("build-sess-4d2", "glm-flash-5-3", 1_000)
    store.merge(item)
    theirs = _their_records(store)
    _launch(store, "sess-9c1e", at=DAY_3, telemetry="cowork")
    _proposed(store, "sess-9c1e", DAY_3)
    _answered_ask(store, "next", DAY_3, level="warning", decision="start")
    _event(store, ev.LibraryWatcherStopped(user_id=OWNER, project_id=store.project, at=DAY_3,
                                           data=ev.LibraryWatcherStoppedData(project_id=store.project, entries=9,
                                                                             largest_folder="note")))
    # The person's own words: the work item's branch, its agent's branch, and a prompt the window sent.
    with write_transaction(db_uri=store.db_uri) as session:
        session.get(FactoryWorkItemRow, item).branch = BRANCH
        session.get(FactorySessionRecordRow, "build-sess-4d2").branch = BRANCH
        launch_seq = session.scalar(sa.select(FactoryEventRow.seq).where(
            FactoryEventRow.session_id == "sess-9c1e", FactoryEventRow.kind == "session.launching",
        ))
        session.add(FactoryPromptSubmission(launch_seq=launch_seq, id="p1", kind="prompt", native_turn="t1",
                                            at=DAY_3, prompt=f"{MARKER} please fix {BRANCH}", spans=[]))
        # The watcher's event takes only a page kind, so the marker goes into its stored data: the file leaves
        # out whatever the row holds.
        watcher = session.scalars(sa.select(FactoryEventRow).where(
            FactoryEventRow.kind == "library.watcher_stopped",
        )).one()
        watcher.data = {**watcher.data, "largest_folder": f"{MARKER}-folder"}

    summary = _summary(store)
    text = _json_text(summary)

    assert _day(summary, date(2026, 11, 3)).library_watchers_stopped == 1
    for kept_out in (MARKER, BRANCH, TITLE, OWNER, SOMEONE, store.project, "sess-9c1e", "build-sess-4d2",
                     "fix-the-flaky-login-test", theirs, "OPS-7", cost_line_key("their-build"),
                     cost_line_key("their-coordinator")):
        assert kept_out not in text, kept_out
    body = json.loads(text)
    lines = json.dumps(body.pop("cost_lines"))
    assert "org/repo" in lines and "ENG-1" in lines and item in lines
    assert "org/repo" not in json.dumps(body) and "ENG-1" not in json.dumps(body)


def test_daily_anton_payers_and_reasons_follow_the_receipts(store):
    _launch(store, "agent", harness="anton", at=START)
    _turn_row(store=store, session_id="agent", index=0, source="anton")
    _request_row(store=store, session_id="agent", request_id="mh", turn=0, payer="mindshub")
    _request_row(store=store, session_id="agent", request_id="key", turn=0, payer="provider_key",
                 usd=None, reason="usage_unknown")
    _request_row(store=store, session_id="agent", request_id="legacy", turn=0)

    path = _path(_summary(store, now=START + timedelta(hours=1)), date(2026, 11, 2), "anton")

    assert (path.requests_by_maker, path.priced_requests) == ({"session": 3}, 2)
    assert path.anton_requests_by_payer == {"mindshub": 1, "provider_key": 1}
    assert path.unpriced_requests_by_reason == {"usage_unknown": 1}


def _free_text(annotation, path: str, metadata=()) -> list[str]:
    """Each place under ``annotation`` that takes a string, as a value or a key, with no pattern or literal."""
    origin, args = get_origin(annotation), get_args(annotation)
    if origin is Annotated:
        return _free_text(args[0], path, (*metadata, *annotation.__metadata__))
    if annotation is str:
        return [] if any(getattr(entry, "pattern", None) for entry in metadata) else [path]
    if origin in (Union, UnionType):
        return [place for part in args for place in _free_text(part, path)]
    if origin is list:
        return _free_text(args[0], f"{path}[]")
    if origin is dict:
        return _free_text(args[0], f"{path}{{key}}") + _free_text(args[1], f"{path}{{}}")
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return [place for name, field in annotation.model_fields.items()
                for place in _free_text(field.annotation, f"{path}.{name}", field.metadata)]
    return []


def test_only_a_cost_lines_model_names_take_free_text():
    """Every other string the file holds, value or key, takes a pattern or a literal. A cost line's ``model`` is
    the model its Build or Debug agent launched on (the person's pick), ``harness default``, or the served model
    with the most spend or tokens, and its served and other models are the names the harness or the proxy
    reported. No pattern can hold a model's name to an ID's shape."""
    assert sorted(_free_text(UsageSummary, "")) == [
        ".cost_lines.lines[].default_served[]",
        ".cost_lines.lines[].model",
        ".cost_lines.lines[].other_models{key}",
        ".cost_lines.lines[].served[].model",
    ]


def _hook_event_names(hooks) -> set[str]:
    """The ``hook_event_name`` literals of the models in ``hooks``, an ``Annotated`` union of hook inputs."""
    union, *_ = get_args(hooks)
    return {name for model in get_args(union) for name in get_args(model.model_fields["hook_event_name"].annotation)}


def test_the_hook_kinds_are_the_claude_code_and_codex_hook_events_names_and_other():
    """A new hook event in either harness's input must join ``HookKind``, or it would count as ``other``."""
    assert _hook_event_names(ClaudeHook) | _hook_event_names(CodexHook) == set(get_args(HookKind)) - {"other"}


@pytest.mark.sqlite_only
def test_the_routes_cost_lines_equal_the_owners_work_items_and_cost_per_task_reads_the_zip(client, store, tmp_path,
                                                                                            capsys):
    item = store.item()
    store.agent("build", item, "build", model="glm-flash-5-3")
    store.request("build", "glm-flash-5-3", 1_000)
    store.merge(item)
    store.agent("coordinator", None, "coordinator", model="claude-sonnet-5-5", minute=2)
    store.request("coordinator", "claude-sonnet-5-5", 77)
    theirs = _their_records(store)
    response = client.get("/api/v1/factory" + FACTORY_USAGE_SUMMARY_PATH)
    assert response.status_code == 200, response.text
    saved = tmp_path / "summary.zip"
    saved.write_bytes(response.content)

    assert main(["work-items", "--db", str(store.path), "--owner", OWNER]) == 0
    printed = json.loads(capsys.readouterr().out)
    archive = zipfile.ZipFile(saved)
    member, = archive.namelist()
    inside = json.loads(archive.read(member))["cost_lines"]
    for lines in (printed, inside):
        lines.pop("exported_at")
    assert inside == printed
    assert [line["work_item_id"] for line in inside["lines"]] == [item]
    assert [spend["key"] for spend in inside["coordinators"]] == [cost_line_key("coordinator")]
    # The whole store's read holds the other account's work item and coordinator too.
    assert main(["work-items", "--db", str(store.path)]) == 0
    every = json.loads(capsys.readouterr().out)
    assert sorted(line["work_item_id"] for line in every["lines"]) == sorted([item, theirs])
    assert len(every["coordinators"]) == 2

    assert main(["cost-per-task", "--db", str(store.path), "--owner", OWNER, "--json"]) == 0
    from_store = json.loads(capsys.readouterr().out)
    assert main(["cost-per-task", "--lines", str(saved), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == from_store
    with pytest.raises(SystemExit):
        main(["cost-per-task", "--lines", str(saved), "--owner", OWNER])
    with pytest.raises(SystemExit):
        main(["codex-turn-costs", "--db", str(store.path), "--owner", OWNER])


@pytest.mark.parametrize(("sent", "kept"), [
    ("2.1.322", "2.1.322"),
    ("0.170.0-alpha.3", "0.170.0-alpha.3"),
    # The app's release CalVer and its staging and dev builds' git describe.
    ("2.26.12.14.1", "2.26.12.14.1"),
    ("2.26.12.14.1-817-ge6a0d15f8", "2.26.12.14.1-817-ge6a0d15f8"),
    # Anton's release candidate, and the sidecar's hatch-vcs builds from a tag, a dirty tree and no tag.
    ("2.26.12.15.1rc2", "2.26.12.15.1rc2"),
    ("0.26.12.10.1rc11.dev302+g4ce9ed78f.d20261214", "0.26.12.10.1rc11.dev302+g4ce9ed78f.d20261214"),
    ("0.1.dev1+g28373c0ae", "0.1.dev1+g28373c0ae"),
    ("0.0.0.dev0", "0.0.0.dev0"),
    ("2.1.322 (Claude Code)", None),
    (f"{MARKER}", None),
    ("", None),
    ("1.0\n", None),
    ("1-" + "a" * 25, None),
    ("1+fix.login.flake", None),
    ("1-featurebranchname", None),
    ("1.2.3.4.5.6.7", None),
    ("\u0661.\u0662.\u0663", None),
    ("1" * 200, None),
    (None, None),
])
def test_a_version_is_kept_only_when_it_looks_like_a_version(sent, kept):
    assert accepted_version(sent) == kept


@pytest.fixture
def client(store, monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    get_app_settings.cache_clear()
    desktop = TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 12345))
    desktop.headers["Authorization"] = f"Bearer {TOKEN}"
    try:
        yield desktop
    finally:
        desktop.close()


def _row_counts(store: Store) -> dict[str, int]:
    with read_transaction(db_uri=store.db_uri) as session:
        return {table: session.execute(sa.text(f'SELECT COUNT(*) FROM "{table}"')).scalar_one()
                for table in FACTORY_METADATA.tables}


def _refuse_network(monkeypatch) -> None:
    def refused(*args, **kwargs):
        raise AssertionError("the usage summary route opened a network connection")

    for name in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, refused)
    monkeypatch.setattr(socket, "create_connection", refused)


def test_the_route_answers_one_zip_and_writes_nothing(client, store, monkeypatch):
    _launch(store, "agent", at=datetime.now(UTC) - timedelta(minutes=5), telemetry="cowork")
    before = _row_counts(store)
    _refuse_network(monkeypatch)

    response = client.get("/api/v1/factory" + FACTORY_USAGE_SUMMARY_PATH, params={
        "app_version": "2.26.12.14.1-817-ge6a0d15f8", "claude_version": f"2.1.322 {MARKER}",
        "codex_version": "0.170.0",
    })

    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "application/zip"
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    member, = archive.namelist()
    stem = member.removesuffix(".json")
    assert stem.startswith("factory-usage-summary-")
    assert response.headers["content-disposition"] == f'attachment; filename="{stem}.zip"'
    summary = UsageSummary.model_validate_json(archive.read(member))
    assert (summary.versions.app, summary.versions.claude, summary.versions.codex) == (
        "2.26.12.14.1-817-ge6a0d15f8", None, "0.170.0",
    )
    # The server and Anton versions are the ones /health reports, in the shapes each build installs.
    assert package_version("cowork-server") is not None and package_version("anton-agent") is not None
    assert (summary.versions.server, summary.versions.anton) == (
        package_version("cowork-server"), package_version("anton-agent"),
    )
    assert "usage-summary-answer-levels" in summary.versions.api_markers
    assert MARKER.encode() not in archive.read(member)
    assert _row_counts(store) == before


def test_the_route_holds_every_day_from_the_first_record_through_today(client, store):
    for session_id, at in (("first", DAY_1), ("third", DAY_3)):
        _launch(store, session_id, at=at, telemetry="cowork")

    response = client.get("/api/v1/factory" + FACTORY_USAGE_SUMMARY_PATH)

    assert response.status_code == 200, response.text
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    member, = archive.namelist()
    summary = UsageSummary.model_validate_json(archive.read(member))
    today = summary.exported_at.astimezone().date()
    assert [day.date for day in summary.days] == [
        date(2026, 11, 1) + timedelta(days=offset) for offset in range((today - date(2026, 11, 1)).days + 1)
    ]
    # A day with no record holds zeros.
    agents = [sum(path.agents for path in day.paths) for day in summary.days]
    assert agents[:4] == [1, 0, 1, 0] and sum(agents) == 2
    assert all(day.rule_cards.cards.proposals == 0 and not day.hook_times for day in summary.days)


@pytest.mark.parametrize("method", ["post", "put", "patch", "delete"])
def test_the_route_takes_only_a_get(client, store, method):
    _launch(store, "agent", at=DAY_3, telemetry="cowork")
    before = _row_counts(store)

    response = getattr(client, method)("/api/v1/factory" + FACTORY_USAGE_SUMMARY_PATH)

    assert response.status_code == 405, response.text
    assert _row_counts(store) == before


def test_the_route_asks_for_the_bearer(client):
    del client.headers["Authorization"]

    assert client.get("/api/v1/factory" + FACTORY_USAGE_SUMMARY_PATH).status_code == 401


def test_the_route_asks_for_a_signed_in_account(client, monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "")

    assert client.get("/api/v1/factory" + FACTORY_USAGE_SUMMARY_PATH).status_code == 401
