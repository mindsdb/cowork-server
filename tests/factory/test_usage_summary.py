"""The usage summary: every local day's counts, the cost lines, the no-text
rule, and the read-only route that Factory health's Export… saves."""

from __future__ import annotations

import io
import json
import zipfile
from datetime import UTC, date, datetime, timedelta

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import events as ev
from cowork.factory.coverage import TELEMETRY_OFF, read_factory_coverage
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event
from cowork.factory.models import FACTORY_METADATA, AskRow, FactoryHookTimingRow
from cowork.factory.queries.__main__ import main
from cowork.factory.records import launch_pick
from cowork.factory.usage_summary import (
    FACTORY_USAGE_SUMMARY_PATH,
    SummaryVersions,
    UsageSummary,
    accepted_version,
    read_usage_summary,
    usage_summary_zip,
)
from cowork.factory.work_item_cost import read_cost_lines
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.server import create_app
from tests._launch_handoff import TOKEN
from tests.factory.test_agent_costs import _request, _turn
from tests.factory.test_factory_coverage import START, _request_row, _turn_row
from tests.factory.test_session_records import OWNER
from tests.factory.test_work_item_cost import TITLE, Store

#: The sidecar's zone in these tests: 1 November 2026 ends daylight saving time.
ZONE = "America/New_York"
#: 09:00 local on 1, 2 and 3 November.
DAY_1 = datetime(2026, 11, 1, 13, tzinfo=UTC)
DAY_2 = datetime(2026, 11, 2, 14, tzinfo=UTC)
DAY_3 = datetime(2026, 11, 3, 14, tzinfo=UTC)
#: 18:00 local on 3 November.
NOW = datetime(2026, 11, 3, 23, tzinfo=UTC)
MARKER = "marker-export-check-5521"
BRANCH = "wi-12-login-flake"
VERSIONS = SummaryVersions(
    server_commit="a" * 40, api_digest="0123456789ab", api_markers=["usage-summary"], anton=None,
    app="2.26.12.1", claude="2.1.322", codex=None,
)


@pytest.fixture(autouse=True)
def local_zone(monkeypatch):
    import time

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
             origin: str = "quoted") -> None:
    _event(store, ev.MemoryDecision(**_envelope(store, session_id, at), source="window", data=ev.RuleDecisionData(
        ask_id="rule-card", index=0, origin=origin, decision=decision, waited_seconds=waited,
    )))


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


def _hook_times(store: Store, at: datetime, kind: str, values: list[float]) -> None:
    with write_transaction(db_uri=store.db_uri) as session:
        session.add_all(FactoryHookTimingRow(received_at=at, kind=kind, handling_ms=value) for value in values)


def _summary(store: Store, *, now: datetime = NOW) -> UsageSummary:
    with read_transaction(db_uri=store.db_uri) as session:
        return read_usage_summary(session=session, user_id=OWNER, now=now, versions=VERSIONS,
                                  cost_lines=read_cost_lines(session=session))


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


def test_a_day_counts_rule_cards_with_antons_lessons_apart_and_next_agent_asks_by_memory_level(store):
    """Criterion 5: 2 proposals, 1 save and 1 drop; 3 next-agent asks at warning with 1 Start."""
    _launch(store, "agent", at=DAY_3)
    _proposed(store, "agent", DAY_3)
    _proposed(store, "agent", DAY_3 + timedelta(seconds=1))
    _proposed(store, "agent", DAY_3, result="duplicate")
    _decided(store, "agent", DAY_3 + timedelta(minutes=1), "save", waited=20)
    _decided(store, "agent", DAY_3 + timedelta(minutes=2), "drop", waited=40)
    _proposed(store, "agent", DAY_3, origin="learned_by_anton", harness="anton")
    _decided(store, "agent", DAY_3 + timedelta(minutes=3), "save", waited=5, origin="learned_by_anton")
    for index, decision in enumerate(("start", "not_now", "not_now")):
        _answered_ask(store, f"next-{index}", DAY_3 + timedelta(minutes=index), level="warning", decision=decision)
    _answered_ask(store, "start-box", DAY_3, level="critical", decision="start", start_box=True)
    _answered_ask(store, "yesterday", DAY_2, level="normal", decision="start")

    today = _day(_summary(store), date(2026, 11, 3))

    cards = today.rule_cards
    assert (cards.cards.proposals, cards.cards.saves, cards.cards.drops, cards.cards.edits) == (2, 1, 1, 0)
    assert cards.cards.median_answer_seconds == 30
    assert cards.proposals_by_harness == {"claude_code": 2}
    assert (cards.anton_lessons.proposals, cards.anton_lessons.saves) == (1, 1)
    asks = today.next_agent_asks
    assert asks.answered_by_level == {"warning": 3}
    assert asks.starts_by_level == {"warning": 1}
    assert asks.start_box_starts_by_level == {"critical": 1}
    assert asks.starts_under_pressure == 2
    assert _day(_summary(store), date(2026, 11, 2)).next_agent_asks.answered_by_level == {"normal": 1}


def test_each_hook_kind_has_its_p50_and_p95_per_day(store):
    _hook_times(store, DAY_1, "PreToolUse", [float(ms) for ms in range(1, 101)])
    _hook_times(store, DAY_1, "Stop", [4.0])
    _hook_times(store, DAY_2, "PreToolUse", [10.0, 20.0])
    _hook_times(store, DAY_2, f"{MARKER} hook", [1.0])

    summary = _summary(store)

    first = _day(summary, date(2026, 11, 1)).hook_times
    assert (first["PreToolUse"].hooks, first["PreToolUse"].p50_ms, first["PreToolUse"].p95_ms) == (100, 50.5, 95.05)
    assert (first["Stop"].p50_ms, first["Stop"].p95_ms) == (4.0, 4.0)
    second = _day(summary, date(2026, 11, 2)).hook_times
    assert sorted(second) == ["PreToolUse", "other"]
    assert second["PreToolUse"].p50_ms == 15.0
    # A later file holds the earlier day's times unchanged: they live in the store.
    assert _day(_summary(store, now=NOW + timedelta(days=1)), date(2026, 11, 1)).hook_times == first


def test_telemetry_off_untrusted_hooks_and_no_requests_count_per_day_as_coverage_reads_them(store):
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


def test_the_file_holds_no_text_and_names_a_repository_only_inside_a_cost_line(store):
    item = store.item()
    store.agent("build-sess-4d2", item, "build", model="glm-flash-5-3")
    store.request("build-sess-4d2", "glm-flash-5-3", 1_000)
    store.merge(item)
    _launch(store, "sess-9c1e", at=DAY_3, telemetry="cowork")
    _proposed(store, "sess-9c1e", DAY_3)
    _answered_ask(store, "next", DAY_3, level="warning", decision="start")
    _event(store, ev.LibraryWatcherStopped(user_id=OWNER, project_id=store.project, at=DAY_3,
                                           data=ev.LibraryWatcherStoppedData(project_id=store.project, entries=9,
                                                                             largest_folder="note")))

    summary = _summary(store)
    text = zipfile.ZipFile(io.BytesIO(usage_summary_zip(summary))).read(
        "factory-usage-summary-2026-11-03.json").decode()

    assert _day(summary, date(2026, 11, 3)).library_watchers_stopped == 1
    for kept_out in (MARKER, BRANCH, TITLE, OWNER, store.project, "sess-9c1e", "build-sess-4d2", "fix-the-flaky-login-test"):
        assert kept_out not in text, kept_out
    body = json.loads(text)
    lines = json.dumps(body.pop("cost_lines"))
    assert "org/repo" in lines and "ENG-1" in lines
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


def test_the_cost_lines_equal_work_items_and_cost_per_task_reads_the_zip_as_saved(store, tmp_path, capsys):
    item = store.item()
    store.agent("build", item, "build", model="glm-flash-5-3")
    store.request("build", "glm-flash-5-3", 1_000)
    store.merge(item)
    store.agent("coordinator", None, "coordinator", model="claude-sonnet-5-5", minute=2)
    store.request("coordinator", "claude-sonnet-5-5", 77)
    saved = tmp_path / "factory-usage-summary-2026-11-03.zip"
    saved.write_bytes(usage_summary_zip(_summary(store)))

    assert main(["work-items", "--db", str(store.path)]) == 0
    printed = json.loads(capsys.readouterr().out)
    inside = json.loads(zipfile.ZipFile(saved).read("factory-usage-summary-2026-11-03.json"))["cost_lines"]
    for lines in (printed, inside):
        lines.pop("exported_at")
    assert inside == printed

    assert main(["cost-per-task", "--db", str(store.path), "--json"]) == 0
    from_store = json.loads(capsys.readouterr().out)
    assert main(["cost-per-task", "--lines", str(saved), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == from_store


@pytest.mark.parametrize(("sent", "kept"), [
    ("2.1.322", "2.1.322"), ("0.170.0-alpha.3", "0.170.0-alpha.3"), ("2.1.322 (Claude Code)", None),
    (f"{MARKER}", None), ("1.2.3.4.5", None), (None, None),
])
def test_a_window_version_is_kept_only_when_it_looks_like_a_version(sent, kept):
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


def test_the_route_answers_one_zip_and_writes_nothing(client, store):
    _launch(store, "agent", at=datetime.now(UTC) - timedelta(minutes=5), telemetry="cowork")
    before = _row_counts(store)

    response = client.get("/api/v1/factory" + FACTORY_USAGE_SUMMARY_PATH, params={
        "app_version": "2.26.12.1", "claude_version": f"2.1.322 {MARKER}", "codex_version": "0.170.0",
    })

    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "application/zip"
    stem = f"factory-usage-summary-{datetime.now().astimezone().date().isoformat()}"
    assert response.headers["content-disposition"] == f'attachment; filename="{stem}.zip"'
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    assert archive.namelist() == [f"{stem}.json"]
    summary = UsageSummary.model_validate_json(archive.read(f"{stem}.json"))
    assert (summary.versions.app, summary.versions.claude, summary.versions.codex) == ("2.26.12.1", None, "0.170.0")
    assert "usage-summary" in summary.versions.api_markers
    assert MARKER.encode() not in archive.read(f"{stem}.json")
    assert _row_counts(store) == before


def test_the_route_asks_for_a_signed_in_account(client, monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "")

    assert client.get("/api/v1/factory" + FACTORY_USAGE_SUMMARY_PATH).status_code == 401
