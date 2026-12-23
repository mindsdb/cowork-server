"""One session record per agent Factory starts, driven by fixture events on a migrated store."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from pydantic import TypeAdapter, ValidationError

from cowork import app_secret, capability_tokens
from cowork.coding.contracts import SessionCreateRequest, SessionStatus
from cowork.coding.project_models import RepositoryResource
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import events as ev
from cowork.factory import records
from cowork.factory.ask_broker import AskHold, get_ask_broker
from cowork.factory.ask_records import Ask, Grant
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.linear_contracts import LinearPart, LinearPartsCard
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.contract import FACTORY_REDIRECTS_PATH
from cowork.factory.records import (
    LibraryUpdateSessionRecord,
    NextAgentSessionRecord,
    SessionRecord,
    StartBoxSessionRecord,
    launch_pick,
    read_conversations,
    read_interventions,
    read_session_record,
    record_redirect,
    source_ref_without_title,
)
from cowork.factory.session_rows import read_session_state
from cowork.factory.work_item_contracts import RepositorySelection, SourceLink, WorkItemCreate
from cowork.factory.work_items import create_work_item, start_work_item
from cowork.server import create_app
from tests._logging_assertions import assert_log_fields
from tests.support.coding.service_fakes import (
    CREDS,
    FakeEngine,
    repository,
    service_with,
    wait_for_status,
    wait_for_steerable_turn,
    wait_for_steers,
)

OWNER = "owner"
#: In the past, since a redirect later than now counts as now.
START = datetime(2026, 11, 2, 9, 0, tzinfo=UTC)
TICKET_URL = "https://linear.app/acme/issue/ABC-123/fix-the-flaky-login-test"
RECORD_TABLES = ("factory_session_records", "factory_conversation_records", "factory_intervention_records")
HANDOFF = app_secret.LaunchHandoff(app_secret="a" * 64, auth_token="b" * 64, window_proof="c" * 64)
BEARER = {"Authorization": "Bearer " + HANDOFF.auth_token}
WINDOW = {**BEARER, app_secret.WINDOW_PROOF_HEADER: HANDOFF.window_proof}


class Hold(AskHold):
    def __init__(self) -> None:
        self.answers: list[object] = []

    def deliver(self, *, answer) -> None:
        self.answers.append(answer)

    def release(self) -> None:
        pass


@pytest.fixture
def store(factory_home, factory_work_item_project, add_work_item_project_resources):
    run_factory_migrations(db_uri=factory_home.db_uri)
    add_work_item_project_resources(RepositoryResource(
        id="srv", name="Server", source_url="git@github.com:sample/server.git", default_branch="staging",
    ))
    return factory_home


@pytest.fixture
def project(factory_work_item_project) -> str:
    return factory_work_item_project


def _work_item(*, store, project: str, title: str = "fix the flaky login test", url: str = TICKET_URL) -> str:
    item = create_work_item(
        db_uri=store.db_uri, owner_user_id=OWNER, project_id=project, item=WorkItemCreate(
            title=title, work_kind="small_fix", repositories=[RepositorySelection(resource_id="srv")],
            sources=[SourceLink(provider="linear", ref="ABC-123", url=url)],
        ),
    )
    return item.id


def _pick(*, harness: str = "claude_code", model: str | None = "opus", effort: str | None = None) -> ev.HarnessPick:
    return ev.HarnessPick(
        harness=harness, model=model, effort=effort, mode="manual",
        launch_mode="own_login" if harness == "claude_code" else None,
    )


def _envelope(*, project: str, session_id: str, harness: str = "claude_code", **fields) -> dict:
    return {"user_id": OWNER, "project_id": project, "session_id": session_id, "harness": harness, **fields}


def _launch(
    *, store, project: str, session_id: str, work_item_id: str | None, harness: str = "claude_code",
    started_by: str | None = "user", launch: ev.LaunchPick | None = None, at: datetime = START, **data,
) -> None:
    if work_item_id is not None:
        start_work_item(
            db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=work_item_id, session_id=session_id,
            flow_step="start_work", launch_id=f"launch-{session_id}", start_line="start",
        )
    pick = _pick(harness=harness)
    append_event(db_uri=store.db_uri, event=ev.SessionLaunching(
        **_envelope(project=project, session_id=session_id, harness=harness, work_item_id=work_item_id),
        source="launcher", at=at, data=ev.SessionLaunchingData(
            name=f"agent-{session_id}", flow_agent="start_work", mode="manual", model=pick.model,
            launch=launch if launch is not None else launch_pick(launched=pick), started_by=started_by, **data,
        ),
    ))


def _append(*, store, event) -> None:
    append_event(db_uri=store.db_uri, event=event)


def _turn_started(*, project, session_id, index, at, harness="claude_code", source="hook", prompt="go", harness_id=None):
    return ev.TurnStarted(
        **_envelope(project=project, session_id=session_id, harness=harness, harness_session_id=harness_id),
        source=source, at=at, data=ev.TurnStartedData(turn_index=index, opened_by="user", prompt=prompt),
    )


def _turn_ended(*, project, session_id, index, at, reason="stop", source="hook", reply=None):
    return ev.TurnEnded(
        **_envelope(project=project, session_id=session_id), source=source, at=at,
        data=ev.TurnEndedData(turn_index=index, reason=reason, reply=reply),
    )


def _count_rows(store, table: str) -> int:
    return store.rows(sql=f"SELECT COUNT(*) FROM {table}")[0][0]


def test_a_claude_code_launch_writes_one_record_that_matches_its_event(store, project):
    work_item_id = _work_item(store=store, project=project)
    pick = launch_pick(launched=_pick(model="sonnet", effort="high"))
    _launch(store=store, project=project, session_id="tab", work_item_id=work_item_id, launch=pick,
            harness_version="2.1.334 (Claude Code)")
    _append(store=store, event=ev.SessionStarted(
        **_envelope(project=project, session_id="tab", harness_session_id="h-1"), source="hook",
        at=START + timedelta(seconds=2), data=ev.SessionStartedData(cwd="/tmp/worktree"),
    ))
    _append(store=store, event=_turn_started(project=project, session_id="tab", index=0, at=START + timedelta(seconds=3)))

    record = read_session_record(db_uri=store.db_uri, session_id="tab")
    assert isinstance(record, StartBoxSessionRecord)
    assert (record.agent, record.flow_agent, record.work_kind, record.flow_step) == (
        "claude_code", "start_work", "small_fix", "start_work",
    )
    assert record.launch == pick and record.launch.took == "own_pick"
    assert record.agent_step is None
    assert (record.repo, record.branch) == ("sample/server", None)
    assert record.source_ref == SourceLink(
        provider="linear", ref="ABC-123", url="https://linear.app/acme/issue/ABC-123",
    )
    assert record.harness_version == "2.1.334 (Claude Code)"
    assert (record.outcome, record.outcome_source, record.started_by) == ("open", "none", "user")
    assert (record.attempt, record.redo_of, record.continues) == (1, None, None)
    assert record.started_at == START and record.elapsed_seconds == 3.0
    assert record.record_version == 3
    assert _count_rows(store, "factory_session_records") == 1


def test_a_codex_engine_launch_writes_one_record_and_its_first_engine_events_add_none(store, project):
    work_item_id = _work_item(store=store, project=project)
    _launch(store=store, project=project, session_id="task-1", work_item_id=work_item_id, harness="codex_engine")
    _append(store=store, event=ev.SessionStarted(
        **_envelope(project=project, session_id="task-1", harness="codex_engine"), source="engine",
        data=ev.SessionStartedData(cwd="/tmp/task"),
    ))
    _append(store=store, event=_turn_started(
        project=project, session_id="task-1", index=0, at=START, harness="codex_engine", source="engine",
    ))

    record = read_session_record(db_uri=store.db_uri, session_id="task-1")
    assert (record.agent, record.flow_agent, record.launch.launched.harness) == (
        "codex_engine", "start_work", "codex_engine",
    )
    assert _count_rows(store, "factory_session_records") == 1


def test_an_engine_task_factory_didnt_start_gets_no_record(store, project):
    _append(store=store, event=ev.SessionStarted(
        **_envelope(project=project, session_id="code-task", harness="codex_engine"), source="engine",
        data=ev.SessionStartedData(cwd="/tmp/task"),
    ))
    _append(store=store, event=_turn_started(
        project=project, session_id="code-task", index=0, at=START, harness="codex_engine", source="engine",
    ))

    assert record_redirect(db_uri=store.db_uri, session_id="code-task", at=START, source="engine") is False
    assert [_count_rows(store, table) for table in RECORD_TABLES] == [0, 0, 0]


def test_a_launch_without_the_starts_picks_writes_no_record_and_warns(store, project, owned_logger):
    logged = owned_logger("cowork.factory.records", level=logging.WARNING)
    append_event(db_uri=store.db_uri, event=ev.SessionLaunching(
        **_envelope(project=project, session_id="bare"), source="launcher",
        data=ev.SessionLaunchingData(name="bare", flow_agent="start_work", mode="manual"),
    ))

    assert read_session_record(db_uri=store.db_uri, session_id="bare") is None
    assert_log_fields(
        logged.output(), log_level="WARNING", session_id="bare",
        message="factory session launch carries no start picks; no session record written",
    )


def _session_started(*, project, session_id, at, harness_id):
    return ev.SessionStarted(
        **_envelope(project=project, session_id=session_id, harness_session_id=harness_id), source="hook",
        at=at, data=ev.SessionStartedData(cwd="/tmp/worktree"),
    )


def test_a_relaunch_after_the_agent_exited_opens_the_one_record_and_its_conversation_again(store, project):
    work_item_id = _work_item(store=store, project=project)
    _launch(store=store, project=project, session_id="tab", work_item_id=work_item_id, harness_version="2.1.334")
    first = read_session_record(db_uri=store.db_uri, session_id="tab")
    _append(store=store, event=_session_started(project=project, session_id="tab", at=START, harness_id="h-1"))
    _append(store=store, event=_turn_started(project=project, session_id="tab", index=0, at=START, harness_id="h-1"))
    _append(store=store, event=ev.SessionEnded(
        **_envelope(project=project, session_id="tab"), source="hook", at=START + timedelta(minutes=5),
        data=ev.ReasonData(reason="other"),
    ))
    relaunched = START + timedelta(minutes=30)
    _launch(
        store=store, project=project, session_id="tab", work_item_id=work_item_id, at=relaunched,
        launch=launch_pick(launched=_pick(model="haiku")), harness_version="2.1.340",
    )
    _append(store=store, event=_session_started(project=project, session_id="tab", at=relaunched, harness_id="h-1"))
    _append(store=store, event=_turn_started(
        project=project, session_id="tab", index=1, at=START + timedelta(hours=1), harness_id="h-1",
    ))

    record = read_session_record(db_uri=store.db_uri, session_id="tab")
    assert record.ended_at is None and record.elapsed_seconds >= 3600
    assert (record.launch, record.harness_version) == (first.launch, "2.1.340")
    conversations = read_conversations(db_uri=store.db_uri, session_id="tab")
    assert [(c.index, c.harness_session_id, c.turns, c.ended_at) for c in conversations] == [(1, "h-1", 2, None)]
    assert _count_rows(store, "factory_session_records") == 1


def test_a_relaunch_on_a_conversation_with_no_turns_stores_the_fresh_harness_id(store, project):
    _launch(store=store, project=project, session_id="tab", work_item_id=None)
    _append(store=store, event=_session_started(project=project, session_id="tab", at=START, harness_id="h-1"))
    _launch(store=store, project=project, session_id="tab", work_item_id=None, at=START + timedelta(minutes=1))
    _append(store=store, event=_session_started(
        project=project, session_id="tab", at=START + timedelta(minutes=1), harness_id="h-2",
    ))

    conversations = read_conversations(db_uri=store.db_uri, session_id="tab")
    assert [(c.index, c.harness_session_id, c.turns) for c in conversations] == [(1, "h-2", 0)]


def test_a_launch_from_any_source_but_the_launcher_writes_no_record(store, project):
    append_event(db_uri=store.db_uri, event=ev.SessionLaunching(
        **_envelope(project=project, session_id="tab"), source="hook", at=START, data=ev.SessionLaunchingData(
            name="tab", flow_agent="start_work", mode="manual", launch=launch_pick(launched=_pick()),
            started_by="user",
        ),
    ))

    assert read_session_record(db_uri=store.db_uri, session_id="tab") is None


def test_a_record_no_read_could_parse_never_commits(store, project, monkeypatch, owned_logger):
    monkeypatch.setattr(records, "source_ref_without_title", lambda *, source: SourceLink.model_construct(
        provider="jira", ref=source.ref, url=source.url,
    ))
    logged = owned_logger("cowork.factory.records", level=logging.ERROR)
    _launch(store=store, project=project, session_id="tab", work_item_id=_work_item(store=store, project=project))

    assert read_session_record(db_uri=store.db_uri, session_id="tab") is None
    assert [row.kind for row in events_after(db_uri=store.db_uri, after=0)][-1] == "session.launching"
    assert_log_fields(logged.output(), log_level="ERROR", error_type="ValidationError", session_id="tab")


def test_two_clears_leave_three_conversations_and_the_interventions_sum_over_them(store, project):
    _launch(store=store, project=project, session_id="tab", work_item_id=_work_item(store=store, project=project))
    _append(store=store, event=ev.SessionStarted(
        **_envelope(project=project, session_id="tab", harness_session_id="h-1"), source="hook",
        at=START, data=ev.SessionStartedData(cwd="/tmp/worktree"),
    ))
    _append(store=store, event=ev.ModelChanged(
        **_envelope(project=project, session_id="tab", harness_session_id="h-1"), source="hook", at=START,
        data=ev.ModelChangedData(from_model="opus", to_model="sonnet", by="tab"),
    ))
    for minute, harness_id in ((1, "h-2"), (2, "h-3")):
        _append(store=store, event=ev.ConversationEnded(
            **_envelope(project=project, session_id="tab"), source="hook", at=START + timedelta(minutes=minute),
            data=ev.ReasonData(reason="clear"),
        ))
        _append(store=store, event=ev.ConversationStarted(
            **_envelope(project=project, session_id="tab", harness_session_id=harness_id), source="hook",
            at=START + timedelta(minutes=minute), data=ev.ConversationStartedData(opened_by="clear"),
        ))
        _append(store=store, event=_turn_started(
            project=project, session_id="tab", index=0, at=START + timedelta(minutes=minute), harness_id=harness_id,
        ))
        _append(store=store, event=_turn_ended(
            project=project, session_id="tab", index=0, reason="interrupt", source="agent_view",
            at=START + timedelta(minutes=minute, seconds=30),
        ))

    conversations = read_conversations(db_uri=store.db_uri, session_id="tab")
    assert [(c.index, c.opened_by, c.previous_index, c.harness_session_id, c.turns) for c in conversations] == [
        (1, "startup", None, "h-1", 0), (2, "clear", 1, "h-2", 1), (3, "clear", 2, "h-3", 1),
    ]
    assert [c.ended_at is not None for c in conversations] == [True, True, False]
    interventions = read_interventions(db_uri=store.db_uri, session_id="tab")
    assert [(i.kind, i.conversation_index, i.harness_session_id) for i in interventions] == [
        ("model_change", 1, "h-1"), ("interrupt", 2, "h-2"), ("interrupt", 3, "h-3"),
    ]
    record = read_session_record(db_uri=store.db_uri, session_id="tab")
    assert record.interventions == {"model_change": 1, "interrupt": 2}
    assert _count_rows(store, "factory_session_records") == 1


def test_an_inbox_approval_an_esc_and_a_line_sent_while_working_write_one_each(store, project):
    # The broker admits an ask only when it opened after its turn started, so
    # this turn starts just before now. Every time stays in the past, since a
    # redirect later than now counts as now.
    now = datetime.now(UTC) - timedelta(seconds=30)
    _launch(store=store, project=project, session_id="tab", work_item_id=_work_item(store=store, project=project),
            at=now)
    _append(store=store, event=_turn_started(project=project, session_id="tab", index=0, at=now))
    broker = get_ask_broker(db_uri=store.db_uri)
    broker.open(
        ask=Ask(ask_id="run-tests", summary="Run npm test?", kind="permission", session_id="tab",
                harness="claude_code", grant=Grant(type="command", command="npm test"),
                answerable_in=["inbox", "tab"]),
        hold=Hold(), user_id=OWNER, project_id=project, source="hook", tool_name="Bash",
    )
    broker.answer(ask_id="run-tests", body={"decision": "allow_once"})
    broker.confirm(ask_id="run-tests")
    assert record_redirect(db_uri=store.db_uri, session_id="tab", at=now + timedelta(seconds=5), source="window")
    _append(store=store, event=_turn_ended(
        project=project, session_id="tab", index=0, reason="interrupt", source="agent_view",
        at=now + timedelta(seconds=9),
    ))
    # An Enter with no open turn counts nothing.
    assert not record_redirect(db_uri=store.db_uri, session_id="tab", at=now + timedelta(seconds=10), source="window")

    interventions = read_interventions(db_uri=store.db_uri, session_id="tab")
    assert [(i.kind, i.actor, i.turn_index, i.ask_id, i.source) for i in interventions] == [
        ("approval", "user", 0, "run-tests", "window"),
        ("redirect", "user", 0, None, "window"),
        ("interrupt", "user", 0, None, "agent_view"),
    ]
    assert interventions[0].waited_seconds is not None
    record = read_session_record(db_uri=store.db_uri, session_id="tab")
    assert record.interventions == {"approval": 1, "redirect": 1, "interrupt": 1}
    assert record.last_activity_at == now + timedelta(seconds=9)


def test_window_model_and_effort_picks_write_one_change_each(store, project):
    _launch(store=store, project=project, session_id="task-1", work_item_id=None, harness="codex_engine")
    for event in (
        ev.ModelChanged(**_envelope(project=project, session_id="task-1", harness="codex_engine"), source="window",
                        data=ev.ModelChangedData(from_model="gpt-codex", to_model="gpt-sol-6-1", by="window")),
        ev.EffortChanged(**_envelope(project=project, session_id="task-1", harness="codex_engine"), source="window",
                         data=ev.EffortChangedData(from_effort="medium", to_effort="high")),
    ):
        _append(store=store, event=event)

    interventions = read_interventions(db_uri=store.db_uri, session_id="task-1")
    assert [(i.kind, i.actor, i.source, i.turn_index) for i in interventions] == [
        ("model_change", "user", "window", None), ("effort_change", "user", "window", None),
    ]


def test_end_agent_writes_one_end_and_no_stop_and_closes_the_clock(store, project):
    _launch(store=store, project=project, session_id="tab", work_item_id=_work_item(store=store, project=project))
    _append(store=store, event=ev.SessionStarted(
        **_envelope(project=project, session_id="tab", harness_session_id="h-1"), source="hook",
        at=START, data=ev.SessionStartedData(cwd="/tmp/worktree"),
    ))
    _append(store=store, event=ev.SessionEnded(
        **_envelope(project=project, session_id="tab"), source="launcher", at=START + timedelta(minutes=10),
        data=ev.ReasonData(reason="end_agent"),
    ))
    _append(store=store, event=ev.TurnStarted(
        **_envelope(project=project, session_id="other"), source="hook",
        data=ev.TurnStartedData(turn_index=0, opened_by="user"),
    ))

    assert [i.kind for i in read_interventions(db_uri=store.db_uri, session_id="tab")] == ["end"]
    record = read_session_record(db_uri=store.db_uri, session_id="tab")
    assert record.ended_at == START + timedelta(minutes=10)
    assert (record.elapsed_seconds, record.last_activity_at) == (600.0, START + timedelta(minutes=10))
    assert read_conversations(db_uri=store.db_uri, session_id="tab")[0].ended_at == START + timedelta(minutes=10)


@pytest.mark.parametrize(("source", "interventions", "state"), [
    ("launcher", [("end", "user", "launcher")], "done"),
    ("hook", [], "failed"),
])
def test_only_the_launchers_end_agent_counts_as_the_users_end(store, project, source, interventions, state):
    """A hook can send any reason. Its ``end_agent`` still ends the record,
    books no ``end`` by the user, and leaves an agent whose process failed
    Failed rather than Done."""
    _launch(store=store, project=project, session_id="tab", work_item_id=None)
    _append(store=store, event=_session_started(project=project, session_id="tab", at=START, harness_id="h-1"))
    _append(store=store, event=ev.Failed(
        **_envelope(project=project, session_id="tab"), source="launcher", at=START + timedelta(minutes=1),
        data=ev.FailedData(reason="process_exit", exit_code=1),
    ))
    _append(store=store, event=ev.SessionEnded(
        **_envelope(project=project, session_id="tab"), source=source, at=START + timedelta(minutes=2),
        data=ev.ReasonData(reason=ev.END_AGENT_REASON),
    ))

    booked = read_interventions(db_uri=store.db_uri, session_id="tab")
    assert [(i.kind, i.actor, i.source) for i in booked] == interventions
    record = read_session_record(db_uri=store.db_uri, session_id="tab")
    assert record.interventions == {kind: 1 for kind, _, _ in interventions}
    assert record.ended_at == START + timedelta(minutes=2)
    assert read_session_state(db_uri=store.db_uri, user_id=OWNER, project_id=project, session_id="tab") == state


@pytest.mark.parametrize(("interrupted_at", "interventions"), [
    (START + timedelta(seconds=11), [("end", "user")]),
    (START + timedelta(seconds=5), [("end", "user"), ("interrupt", "user")]),
])
def test_the_turn_end_agent_cancels_adds_no_second_user_intervention(store, project, interrupted_at, interventions):
    """End agent on a working Codex · MindsHub agent cancels its turn, and
    the engine reports that turn interrupted after the end: one click counts
    once. An Esc before the end still counts when its report arrives later."""
    engine = dict(project=project, session_id="task-1", harness="codex_engine")
    _launch(store=store, project=project, session_id="task-1", work_item_id=None, harness="codex_engine")
    _append(store=store, event=_turn_started(**engine, index=0, at=START, source="engine"))
    _append(store=store, event=ev.SessionEnded(
        **_envelope(**engine), source="launcher", at=START + timedelta(seconds=10),
        data=ev.ReasonData(reason=ev.END_AGENT_REASON),
    ))
    _append(store=store, event=ev.TurnEnded(
        **_envelope(**engine), source="engine", at=interrupted_at,
        data=ev.TurnEndedData(turn_index=0, reason="interrupt"),
    ))

    booked = read_interventions(db_uri=store.db_uri, session_id="task-1")
    assert [(i.kind, i.actor) for i in booked] == interventions
    record = read_session_record(db_uri=store.db_uri, session_id="task-1")
    assert record.interventions == {kind: 1 for kind, _ in interventions}


def test_a_process_exit_ends_the_session_without_an_intervention(store, project):
    _launch(store=store, project=project, session_id="tab", work_item_id=None)
    _append(store=store, event=ev.SessionEnded(
        **_envelope(project=project, session_id="tab"), source="hook", data=ev.ReasonData(reason="other"),
    ))

    assert read_interventions(db_uri=store.db_uri, session_id="tab") == []
    assert read_session_record(db_uri=store.db_uri, session_id="tab").ended_at is not None


def test_a_correction_counts_only_a_quote_that_passed(store, project):
    _launch(store=store, project=project, session_id="tab", work_item_id=None)
    for passed in (True, False):
        _append(store=store, event=ev.MemoryProposed(
            **_envelope(project=project, session_id="tab"), source="mcp", data=ev.MemoryProposedData(
                result="pending", quote_passed=passed, slot="rules", scope="project",
            ),
        ))

    assert [(i.kind, i.source) for i in read_interventions(db_uri=store.db_uri, session_id="tab")] == [
        ("correction", "mcp"),
    ]


def test_answers_by_auto_and_asks_that_are_starts_or_unlisted(store, project):
    _launch(store=store, project=project, session_id="tab", work_item_id=None)
    broker = get_ask_broker(db_uri=store.db_uri)
    for ask_id, kind in (("next", "next_agent"), ("plan", "plan_review"), ("people", "reaches_people")):
        broker.open(
            ask=Ask(ask_id=ask_id, summary=kind, kind=kind, session_id="tab", harness="claude_code",
                    answerable_in=["inbox"]),
            user_id=OWNER, project_id=project, source="mcp",
        )
    # Auto answering is not built yet, so the event it will write stands in.
    _append(store=store, event=ev.AskAnswered(
        **_envelope(project=project, session_id="tab"), source="sidecar",
        data=ev.AskAnsweredData(ask_id="plan", decision="approve", answered_in="auto"),
    ))
    for ask_id in ("next", "people"):
        _append(store=store, event=ev.AskAnswered(
            **_envelope(project=project, session_id="tab"), source="window",
            data=ev.AskAnsweredData(ask_id=ask_id, decision="yes", answered_in="inbox", pick=_pick()),
        ))

    assert [(i.kind, i.actor, i.ask_id) for i in read_interventions(db_uri=store.db_uri, session_id="tab")] == [
        ("answer", "auto", "plan"),
    ]


def test_continue_at_a_stop_the_skill_declares_counts_as_an_answer_with_its_wait(store, project):
    work_item_id = _work_item(store=store, project=project)
    _launch(store=store, project=project, session_id="tab", work_item_id=work_item_id)
    get_ask_broker(db_uri=store.db_uri).open(
        ask=Ask(ask_id="design", summary="Read the design.", kind="skill_stop", skill_step_id="design",
                session_id="tab", harness="claude_code", work_item_id=work_item_id, answerable_in=["inbox"]),
        user_id=OWNER, project_id=project, source="sidecar",
    )
    _append(store=store, event=ev.AskAnswered(
        **_envelope(project=project, session_id="tab"), source="window",
        data=ev.AskAnsweredData(ask_id="design", decision="continue_step", answered_in="inbox", waited_seconds=90),
    ))

    assert [(i.kind, i.actor, i.waited_seconds, i.ask_id)
            for i in read_interventions(db_uri=store.db_uri, session_id="tab")] == [("answer", "user", 90, "design")]


def test_a_redo_and_a_continuation_are_stored_as_sent(store, project):
    work_item_id = _work_item(store=store, project=project)
    _launch(store=store, project=project, session_id="first", work_item_id=work_item_id)
    _launch(store=store, project=project, session_id="redo", work_item_id=None, started_by="flow_step",
            attempt=2, redo_of="first")
    _launch(store=store, project=project, session_id="resumed", work_item_id=None, started_by="flow_step",
            attempt=2, continues="redo")

    redo = read_session_record(db_uri=store.db_uri, session_id="redo")
    resumed = read_session_record(db_uri=store.db_uri, session_id="resumed")
    assert isinstance(redo, NextAgentSessionRecord) and redo.started_by == "flow_step"
    assert (redo.attempt, redo.redo_of, redo.continues) == (2, "first", None)
    assert (resumed.attempt, resumed.redo_of, resumed.continues) == (2, None, "redo")


def test_no_record_table_holds_the_words_a_session_sent(store, project):
    marker = "zebrafjord"
    work_item_id = _work_item(
        store=store, project=project, title=f"fix {marker} login",
        url=f"https://{marker}:{marker}@linear.app/acme/issue/ABC-123/fix-{marker}?title={marker}",
    )
    _launch(store=store, project=project, session_id="tab", work_item_id=work_item_id)
    _append(store=store, event=_turn_started(
        project=project, session_id="tab", index=0, at=START, prompt=f"use the other {marker} test file",
    ))
    assert record_redirect(db_uri=store.db_uri, session_id="tab", at=START, source="window")
    _append(store=store, event=ev.ToolUsed(
        **_envelope(project=project, session_id="tab"), source="hook",
        data=ev.ToolUsedData(tool_name="Bash", success=True, input={"command": marker}, output=marker),
    ))
    _append(store=store, event=_turn_ended(project=project, session_id="tab", index=0, at=START, reply=marker))

    # The stream keeps text by design, so the marker is planted where a record could copy it.
    assert any(marker in str(row.data) for row in events_after(db_uri=store.db_uri, after=0))
    for table in RECORD_TABLES:
        rows = store.rows(sql=f"SELECT * FROM {table}")
        assert rows and not any(marker in str(value) for row in rows for value in row), table


def test_a_failed_record_update_keeps_the_event_and_logs_it(store, project, monkeypatch, owned_logger):
    _launch(store=store, project=project, session_id="tab", work_item_id=None)
    before = read_session_record(db_uri=store.db_uri, session_id="tab")

    def broken(**_kwargs):
        raise RuntimeError("record writer broke")

    monkeypatch.setattr(records, "_apply", broken)
    logged = owned_logger("cowork.factory.records", level=logging.ERROR)
    result = append_event(
        db_uri=store.db_uri, event=_turn_started(project=project, session_id="tab", index=0, at=START),
    )

    assert result.stored and result.row.kind == "turn.started"
    assert events_after(db_uri=store.db_uri, after=result.row.seq - 1)[0].seq == result.row.seq
    assert read_session_record(db_uri=store.db_uri, session_id="tab") == before
    assert_log_fields(
        logged.output(), log_level="ERROR", operation="update_session_records", error_type="RuntimeError",
        session_id="tab", seq=result.row.seq, event_kind="turn.started",
    )


def test_a_failed_record_update_rolls_back_its_own_writes_only(store, project, monkeypatch):
    _launch(store=store, project=project, session_id="tab", work_item_id=None)
    real = records._add_intervention

    def half_written(**kwargs):
        real(**kwargs)
        raise RuntimeError("after the insert")

    monkeypatch.setattr(records, "_add_intervention", half_written)
    append_event(db_uri=store.db_uri, event=ev.ModelChanged(
        **_envelope(project=project, session_id="tab"), source="window",
        data=ev.ModelChangedData(to_model="sonnet", by="window"),
    ))

    assert read_interventions(db_uri=store.db_uri, session_id="tab") == []
    assert read_session_record(db_uri=store.db_uri, session_id="tab").interventions == {}
    assert [row.kind for row in events_after(db_uri=store.db_uri, after=0)][-1] == "model.changed"


@pytest.mark.parametrize(("source", "url"), [
    (SourceLink(provider="linear", ref="ABC-123", url=TICKET_URL), "https://linear.app/acme/issue/ABC-123"),
    (SourceLink(provider="linear", ref="ABC-123", url="https://linear.app/acme/issue/abc-123/a-title?x=1#c"),
     "https://linear.app/acme/issue/abc-123"),
    (SourceLink(provider="github", ref="sample/server#12", url="https://github.com/sample/server/issues/12"),
     "https://github.com/sample/server/issues/12"),
    (SourceLink(provider="github", ref="sample/server#7", url="https://github.com/sample/server/pull/7/files"),
     "https://github.com/sample/server/pull/7"),
    (SourceLink(provider="linear", ref="ABC-1", url="https://linear.app/acme/view/a-saved-title"),
     "https://linear.app"),
    (SourceLink(provider="github", ref="sample/server#7",
                url="https://x-access-token:ghp_x@github.com:443/sample/server/pull/7"),
     "https://github.com:443/sample/server/pull/7"),
    (SourceLink(provider="linear", ref="ABC-1", url="https://user:pass@linear.app/acme/view/a-saved-title"),
     "https://linear.app"),
])
def test_a_source_link_keeps_its_url_only_to_the_tickets_id(source, url):
    assert source_ref_without_title(source=source) == source.model_copy(update={"url": url})


def test_the_launch_pick_names_which_pick_the_start_took():
    kept = _pick(model=None)
    assert launch_pick(launched=kept).took == "prefill"
    assert launch_pick(launched=kept).prefill_source == "harness_default"
    assert launch_pick(launched=_pick(model="opus")).took == "own_pick"
    recommended = ev.SuggestedModelEffort(model="opus", effort="high")
    assert launch_pick(launched=_pick(model="opus", effort="high"), recommended=recommended).took == "recommendation"
    assert launch_pick(launched=_pick(model="opus", effort="low"), recommended=recommended).took == "own_pick"
    assert launch_pick(launched=_pick(model="opus"), by_auto=True).took == "auto_mode"


def test_only_a_suggestion_may_name_no_model():
    """A start's suggestion may name an effort and keep the harness's own model. A model a session ran on, as its
    record lists them, always has a name."""
    effort_alone = ev.SuggestedModelEffort(effort="high")
    assert (effort_alone.model, effort_alone.effort) == (None, "high")
    took = launch_pick(launched=_pick(model=None, effort="high"), recommended=effort_alone)
    assert (took.took, took.recommended) == ("recommendation", effort_alone)
    assert ev.LaunchPick.model_validate(took.model_dump(mode="json")).recommended == effort_alone
    assert ev.ModelEffort(model="opus").effort is None
    for unnamed in ({"effort": "high"}, {"model": None, "effort": "high"}):
        with pytest.raises(ValidationError):
            ev.ModelEffort.model_validate(unnamed)


def test_a_session_record_has_no_arm_for_a_session_factory_didnt_start(store, project):
    with pytest.raises(ValidationError):
        ev.SessionLaunchingData(name="x", flow_agent="start_work", mode="manual", started_by="new_task_panel")
    _launch(store=store, project=project, session_id="tab", work_item_id=None)
    stored = read_session_record(db_uri=store.db_uri, session_id="tab").model_dump()

    with pytest.raises(ValidationError) as refused:
        TypeAdapter(SessionRecord).validate_python({**stored, "started_by": "new_task_panel"})
    assert refused.value.errors()[0]["type"] == "union_tag_invalid"


UPDATED_PAGE = "pg_" + "a" * 32


def test_a_library_update_launch_writes_its_own_arm_with_the_page(store, project):
    work_item_id = _work_item(store=store, project=project)
    _launch(store=store, project=project, session_id="updater", work_item_id=work_item_id, started_by="library_update",
            update_page_id=UPDATED_PAGE)
    _launch(store=store, project=project, session_id="tab", work_item_id=None)

    record = read_session_record(db_uri=store.db_uri, session_id="updater")
    assert isinstance(record, LibraryUpdateSessionRecord)
    assert (record.started_by, record.update_page_id, record.work_item_id) == ("library_update", UPDATED_PAGE, work_item_id)
    assert isinstance(read_session_record(db_uri=store.db_uri, session_id="tab"), StartBoxSessionRecord)
    stored = store.rows(sql="SELECT session_id, started_by, update_page_id FROM factory_session_records ORDER BY session_id")
    assert stored == [("tab", "user", None), ("updater", "library_update", UPDATED_PAGE)]


@pytest.mark.parametrize(("started_by", "update_page_id"), [
    ("library_update", None), ("user", UPDATED_PAGE), ("flow_step", UPDATED_PAGE), (None, UPDATED_PAGE),
])
def test_only_a_library_update_launch_names_a_page(started_by, update_page_id):
    with pytest.raises(ValidationError, match="a library_update launch names its page"):
        ev.SessionLaunchingData(
            name="x", flow_agent="start_work", mode="manual", started_by=started_by, update_page_id=update_page_id,
        )


@pytest.fixture
def sidecar(store, monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setattr(app_secret, "_handoff", HANDOFF)
    monkeypatch.setattr(capability_tokens, "_records", {})
    get_app_settings.cache_clear()
    return create_app()


def _working(*, store, project: str, session_id: str, harness: str = "claude_code", source: str = "hook") -> None:
    """A session with a record and an open turn, started a second ago."""
    began = datetime.now(UTC) - timedelta(seconds=1)
    _launch(store=store, project=project, session_id=session_id, work_item_id=None, harness=harness, at=began)
    _append(store=store, event=_turn_started(
        project=project, session_id=session_id, index=0, at=began, harness=harness, source=source,
    ))


async def test_desktop_main_counts_a_redirect_over_http_only_with_the_window_proof(sidecar, store, project):
    _working(store=store, project=project, session_id="tab")
    path = FACTORY_REDIRECTS_PATH.format(session_id="tab")
    sent = {"at": datetime.now(UTC).isoformat()}
    transport = httpx.ASGITransport(app=sidecar)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8769") as client:
        assert (await client.post(path, json=sent)).status_code == 401
        refused = await client.post(path, json=sent, headers=BEARER)
        assert refused.status_code == 403 and refused.headers["X-Cowork-Reason"] == "window_proof_required"
        with_text = await client.post(path, json={**sent, "text": "zebrafjord"}, headers=WINDOW)
        assert with_text.status_code == 422
        assert (await client.post(path, json={"at": "2026-12-03T09:00:00"}, headers=WINDOW)).status_code == 422
        unrecorded = await client.post(FACTORY_REDIRECTS_PATH.format(session_id="other"), json=sent, headers=WINDOW)
        assert (unrecorded.status_code, unrecorded.json()) == (200, {"recorded": False})
        counted = await client.post(path, json=sent, headers=WINDOW)

    assert (counted.status_code, counted.json()) == (200, {"recorded": True})
    assert [(i.kind, i.actor, i.source) for i in read_interventions(db_uri=store.db_uri, session_id="tab")] == [
        ("redirect", "user", "window"),
    ]


async def test_a_sidecar_with_no_handoff_refuses_a_redirect(sidecar, store, project, monkeypatch):
    _working(store=store, project=project, session_id="tab")
    monkeypatch.setattr(app_secret, "_handoff", None)
    transport = httpx.ASGITransport(app=sidecar)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8769") as client:
        refused = await client.post(
            FACTORY_REDIRECTS_PATH.format(session_id="tab"), json={"at": datetime.now(UTC).isoformat()},
            headers=WINDOW,
        )

    assert refused.status_code == 403 and refused.headers["X-Cowork-Reason"] == "window_proof_required"
    assert read_interventions(db_uri=store.db_uri, session_id="tab") == []


def _open_permission(*, store, project: str, session_id: str) -> None:
    get_ask_broker(db_uri=store.db_uri).open(
        ask=Ask(ask_id="run-tests", summary="Run npm test?", kind="permission", session_id=session_id,
                harness="claude_code", grant=Grant(type="command", command="npm test"),
                answerable_in=["inbox", "tab"]),
        hold=Hold(), user_id=OWNER, project_id=project, source="hook", tool_name="Bash",
    )


def test_an_enter_while_the_session_waits_on_an_ask_answers_it_and_counts_no_redirect(store, project):
    _working(store=store, project=project, session_id="tab")
    _open_permission(store=store, project=project, session_id="tab")
    waiting = datetime.now(UTC)

    assert not record_redirect(db_uri=store.db_uri, session_id="tab", at=waiting, source="window")
    broker = get_ask_broker(db_uri=store.db_uri)
    broker.answer(ask_id="run-tests", body={"decision": "allow_once"})
    broker.confirm(ask_id="run-tests")
    # An Enter sent before the answer arrived answered the menu, whenever its post lands.
    assert not record_redirect(db_uri=store.db_uri, session_id="tab", at=waiting, source="window")
    assert record_redirect(db_uri=store.db_uri, session_id="tab", at=datetime.now(UTC), source="window")

    assert [i.kind for i in read_interventions(db_uri=store.db_uri, session_id="tab")] == ["approval", "redirect"]


@pytest.mark.parametrize(("source", "counted"), [("sidecar", True), ("mcp", False)])
def test_an_enter_beside_a_linear_card_counts_a_redirect_only_when_the_card_holds_no_agent(store, project, source, counted):
    """Cowork opens the sub-issues' card while Build works on, so an Enter then talks to Build. A card that a tool call
    opened holds its agent, as any ask does."""
    _working(store=store, project=project, session_id="tab")
    get_ask_broker(db_uri=store.db_uri).open(
        ask=Ask(ask_id="linear", summary="Write to Linear", kind="reaches_people", session_id="tab", harness="claude_code",
                grant=Grant(type="mcp_tool", tool_name="mcp__cowork__linear_issue_create"),
                answerable_in=["inbox", "tab"], linear_write=LinearPartsCard(
                    team="ENG", priority=2, parent="ENG-12",
                    parts=[LinearPart(label="a", title="Retry the sync job", description="Part a of ENG-12.")])),
        user_id=OWNER, project_id=project, source=source, tool_name="mcp__cowork__linear_issue_create",
    )
    assert record_redirect(db_uri=store.db_uri, session_id="tab", at=datetime.now(UTC), source="window") is counted


def test_an_enter_counts_no_redirect_once_a_part_waits_on_the_sub_issues_card(store, project):
    """A part's hook or call waits on the card Cowork opened ahead of it, so Build waits there, and an Enter answers
    the card's prompt rather than talking to Build."""
    _working(store=store, project=project, session_id="tab")
    get_ask_broker(db_uri=store.db_uri).open(
        ask=Ask(ask_id="linear", summary="Write to Linear", kind="reaches_people", session_id="tab", harness="claude_code",
                grant=Grant(type="mcp_tool", tool_name="mcp__cowork__linear_issue_create"),
                answerable_in=["inbox", "tab"], linear_write=LinearPartsCard(
                    team="ENG", priority=2, parent="ENG-12",
                    parts=[LinearPart(label="a", title="Retry the sync job", description="Part a of ENG-12.")])),
        user_id=OWNER, project_id=project, source="sidecar", tool_name="mcp__cowork__linear_issue_create",
    )
    waits = datetime.now(UTC)
    assert record_redirect(db_uri=store.db_uri, session_id="tab", at=waits - timedelta(milliseconds=1), source="window")
    _append(store=store, event=ev.AskReturned(
        **_envelope(project=project, session_id="tab"), source="sidecar", at=waits,
        data=ev.AskReturnedData(ask_id="linear", tool_name="mcp__cowork__linear_issue_create"),
    ))
    assert not record_redirect(db_uri=store.db_uri, session_id="tab", at=waits + timedelta(milliseconds=1), source="window")


async def test_the_route_answers_not_recorded_while_the_session_waits_on_an_ask(sidecar, store, project):
    _working(store=store, project=project, session_id="tab")
    _open_permission(store=store, project=project, session_id="tab")
    transport = httpx.ASGITransport(app=sidecar)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8769") as client:
        answered = await client.post(
            FACTORY_REDIRECTS_PATH.format(session_id="tab"), json={"at": datetime.now(UTC).isoformat()},
            headers=WINDOW,
        )

    assert (answered.status_code, answered.json()) == (200, {"recorded": False})
    assert read_interventions(db_uri=store.db_uri, session_id="tab") == []


def test_the_enter_that_opens_a_turn_counts_no_redirect_when_its_turn_arrives_first(store, project):
    entered = datetime.now(UTC) - timedelta(seconds=5)
    _launch(store=store, project=project, session_id="tab", work_item_id=None, at=entered - timedelta(minutes=1))
    _append(store=store, event=_turn_started(
        project=project, session_id="tab", index=0, at=entered + timedelta(milliseconds=50),
    ))

    assert not record_redirect(db_uri=store.db_uri, session_id="tab", at=entered, source="window")


def test_an_enter_just_before_a_turn_ended_counts_when_the_end_arrives_first(store, project):
    entered = datetime.now(UTC) - timedelta(seconds=5)
    _launch(store=store, project=project, session_id="tab", work_item_id=None, at=entered - timedelta(minutes=1))
    _append(store=store, event=_turn_started(
        project=project, session_id="tab", index=0, at=entered - timedelta(seconds=30),
    ))
    _append(store=store, event=_turn_ended(
        project=project, session_id="tab", index=0, at=entered + timedelta(milliseconds=50),
    ))

    assert record_redirect(db_uri=store.db_uri, session_id="tab", at=entered, source="window")
    assert [(i.kind, i.turn_index) for i in read_interventions(db_uri=store.db_uri, session_id="tab")] == [
        ("redirect", 0),
    ]


def test_a_redirect_later_than_now_counts_as_now(store, project):
    _working(store=store, project=project, session_id="tab")

    assert record_redirect(
        db_uri=store.db_uri, session_id="tab", at=datetime.now(UTC) + timedelta(days=1), source="window",
    )
    (redirect,) = read_interventions(db_uri=store.db_uri, session_id="tab")
    assert redirect.at <= datetime.now(UTC)
    assert read_session_record(db_uri=store.db_uri, session_id="tab").elapsed_seconds < 60


def test_a_session_with_nothing_to_count_never_takes_the_writer_lock(store, project, monkeypatch):
    _launch(store=store, project=project, session_id="idle", work_item_id=None)

    def no_write(**_kwargs):
        raise AssertionError("took the writer lock")

    monkeypatch.setattr(records, "write_transaction", no_write)
    for session_id in ("idle", "unknown"):
        assert not record_redirect(db_uri=store.db_uri, session_id=session_id, at=datetime.now(UTC), source="engine")


@pytest.fixture
def engine_task(store, project, tmp_path):
    """Start a running Code mode turn whose task has a session record with an open turn."""
    started: list[tuple[object, str]] = []

    def start(*, factory_store: bool = True):
        engine = FakeEngine(block_until_cancel=True)
        service = service_with(tmp_path, engine, factory_db_uri=store.db_uri if factory_store else None)
        created = service.create_session(
            SessionCreateRequest(path=str(repository(tmp_path)), prompt="Long turn"), CREDS, "fake", "fake-model",
        )
        wait_for_steerable_turn(service, created.id)
        _working(store=store, project=project, session_id=created.id, harness="codex_engine", source="engine")
        started.append((service, created.id))
        return service, engine, created.id

    yield start
    for service, session_id in started:
        service.cancel(session_id)
        wait_for_status(service, session_id, SessionStatus.cancelled)


def test_a_steer_the_engine_took_counts_one_redirect_and_a_command_counts_none(engine_task, store):
    service, engine, session_id = engine_task()

    service.steer(session_id, "/status")
    service.steer(session_id, "use the staging database")
    wait_for_steers(engine)
    queued = service.queue_turn(session_id, "also add a README")
    service.steer_queued_turn(session_id, queued.queued_instructions[0].id)

    assert [(i.kind, i.actor, i.source) for i in read_interventions(db_uri=store.db_uri, session_id=session_id)] == [
        ("redirect", "user", "engine"), ("redirect", "user", "engine"),
    ]


def test_a_steer_the_engine_refused_counts_nothing(engine_task, store):
    service, engine, session_id = engine_task()
    engine.steer_error = True

    with pytest.raises(RuntimeError):
        service.steer(session_id, "use the staging database")
    assert read_interventions(db_uri=store.db_uri, session_id=session_id) == []


def test_a_steer_without_a_factory_store_counts_nothing(engine_task, monkeypatch):
    service, engine, session_id = engine_task(factory_store=False)
    tried: list[dict] = []
    monkeypatch.setattr(records, "record_redirect", lambda **kwargs: tried.append(kwargs))

    service.steer(session_id, "go on")
    wait_for_steers(engine)
    assert tried == []


def test_a_failed_steer_count_keeps_the_steer_and_logs_it(engine_task, store, monkeypatch, owned_logger):
    service, engine, session_id = engine_task()

    def broken(**_kwargs):
        raise RuntimeError("count broke")

    monkeypatch.setattr(records, "record_redirect", broken)
    logged = owned_logger("cowork.factory.records", level=logging.ERROR)

    assert service.steer(session_id, "go on").id == session_id
    wait_for_steers(engine)
    assert engine.steers[-1][1] == "go on"
    assert read_interventions(db_uri=store.db_uri, session_id=session_id) == []
    assert_log_fields(logged.output(), log_level="ERROR", error_type="RuntimeError", session_id=session_id)


@pytest.mark.parametrize(("next_opener", "line"), [
    (None, "stopped"), ("user", "stopped_then_sent"), ("peer_message", "stopped_then_peer_message"),
])
def test_one_stop_intervention_and_turn_boundary_at_the_harness_confirmation(store, project, next_opener, line):
    _launch(store=store, project=project, session_id="tab", work_item_id=None)
    scope = _envelope(project=project, session_id="tab")

    def emit(kind, source, seconds, **data):
        event = TypeAdapter(ev.FactoryEvent).validate_python({
            **scope, "kind": kind, "source": source, "at": START + timedelta(seconds=seconds), "data": data,
            "source_event_id": f"{kind}-{seconds}",
        })
        append_event(db_uri=store.db_uri, event=event)

    emit("turn.started", "hook", 0, turn_index=1, opened_by="user")
    emit("stop.requested", "window", 1, attempt_id="one", how="now")
    emit("stop.updated", "window", 2, attempt_id="one", outcome="claimed")
    emit("stop.updated", "window", 2.5, attempt_id="one", outcome="authorized")
    emit("stop.updated", "window", 3, attempt_id="one", outcome="dispatched")
    emit("turn.ended", "hook", 5, turn_index=1, reason="stop")
    assert store.rows(sql="SELECT COUNT(*) FROM factory_turn_records") == [(0,)]
    assert read_interventions(db_uri=store.db_uri, session_id="tab") == []
    if next_opener:
        emit("turn.started", "hook", 8, turn_index=2, opened_by=next_opener)
    else:
        emit("turn.ended", "agent_view", 8, turn_index=1, reason="interrupt")
    # A replay of an old interrupt keeps the new turn and the one human intervention.
    emit("turn.ended", "agent_view", 8, turn_index=1, reason="interrupt")
    interventions = read_interventions(db_uri=store.db_uri, session_id="tab")
    assert [(record.kind, record.turn_index, record.at) for record in interventions] == [
        ("stop", 1, START + timedelta(seconds=8)),
    ]
    assert store.rows(sql="SELECT working_seconds, interrupted FROM factory_turn_records WHERE turn_index=1") == [(8.0, 1)]
    assert store.rows(sql="SELECT json_extract(projection, '$.line_code') FROM factory_session_rows") == [(line,)]
    assert store.rows(sql="SELECT COUNT(*) FROM factory_events WHERE kind='stopped'") == [(1,)]


@pytest.mark.parametrize("new_prompt", [False, True])
@pytest.mark.parametrize("receipt_first", [False, True])
def test_late_engine_cancel_only_confirms_the_issued_stop_of_its_own_turn(store, project, new_prompt, receipt_first):
    _launch(store=store, project=project, session_id="engine", harness="codex_engine", work_item_id=None)
    scope = _envelope(project=project, session_id="engine", harness="codex_engine")

    def emit(kind, source, second, **data):
        event = ev_type.validate_python({
            **scope, "kind": kind, "source": source, "at": START + timedelta(seconds=second), "data": data,
            "source_event_id": f"{kind}-{second}",
        })
        append_event(db_uri=store.db_uri, event=event)

    ev_type = TypeAdapter(ev.FactoryEvent)
    emit("turn.started", "engine", 1, turn_index=1, opened_by="user")
    emit("stop.requested", "window", 2, attempt_id="a", how="now")
    emit("stop.updated", "window", 3, attempt_id="a", outcome="claimed")
    emit("stop.updated", "window", 4, attempt_id="a", outcome="authorized")
    if receipt_first:
        emit("stop.updated", "window", 5, attempt_id="a", outcome="awaiting_confirmation")
    if new_prompt:
        emit("turn.started", "engine", 6, turn_index=2, opened_by="user")
    emit("turn.ended", "engine", 9, turn_index=1, reason="interrupt")
    emit("turn.ended", "engine", 9, turn_index=1, reason="interrupt")
    if not receipt_first:
        emit("stop.updated", "window", 5, attempt_id="a", outcome="awaiting_confirmation")
    assert store.rows(sql="SELECT COUNT(*) FROM factory_events WHERE kind='stopped'") == [(1,)]
    assert store.rows(sql="SELECT json_extract(projection, '$.line_code') FROM factory_session_rows") == [
        ("working" if new_prompt else "stopped",),
    ]
    interventions = read_interventions(db_uri=store.db_uri, session_id="engine")
    assert [(entry.kind, entry.turn_index) for entry in interventions] == [("stop", 1)]
    if new_prompt:
        assert record_redirect(db_uri=store.db_uri, session_id="engine", at=START + timedelta(seconds=11), source="window")
        assert read_interventions(db_uri=store.db_uri, session_id="engine")[-1].turn_index == 2


@pytest.fixture
def claude_stop_events(store, project):
    _launch(store=store, project=project, session_id="tab", work_item_id=None)
    adapter = TypeAdapter(ev.FactoryEvent)

    def emit(event_kind, source, seconds, **data):
        event = adapter.validate_python({
            **_envelope(project=project, session_id="tab", harness_session_id="original"),
            "kind": event_kind, "source": source, "at": START + timedelta(seconds=seconds), "data": data,
        })
        return append_event(db_uri=store.db_uri, event=event)

    emit("turn.started", "hook", 0, turn_index=1, opened_by="user", prompt="Use the team format",
         spans=[{"start": 0, "end": 19, "origin": "typed"}])
    emit("stop.requested", "window", 1, attempt_id="a")
    emit("stop.updated", "window", 2, attempt_id="a", outcome="claimed")
    emit("stop.updated", "window", 3, attempt_id="a", outcome="authorized")
    return emit


@pytest.mark.parametrize("held_end", [False, True])
def test_confirmed_stop_opens_pending_rule_card(store, claude_stop_events, monkeypatch, held_end):
    from cowork.capability_tokens import SessionScope
    from cowork.factory import rule_proposals
    from cowork.factory.session_launches import active_launch

    monkeypatch.setattr(rule_proposals, "memory_mode", lambda: "copilot")
    monkeypatch.setenv("COWORK_MEMORY_DIR", str(store.home / "memory"))
    launch = active_launch(db_uri=store.db_uri, session_id="tab")
    scope = SessionScope(db_uri=store.db_uri, launch_seq=launch.seq, harness=launch.harness, user_id=launch.user_id,
                         project_id=launch.project_id, work_item_id=launch.work_item_id, flow_agent="start_work", launch_mode=None)
    proposal = rule_proposals.RuleProposalInput(slot="rules", scope="global", kind="always",
                                               text="Follow the team format.", quote="Use the team format")
    ask_id = rule_proposals.propose(scope=scope, session_id="tab", args=proposal)["ask_id"]
    claude_stop_events("stop.updated", "window", 4, attempt_id="a", outcome="dispatched")
    if held_end:
        claude_stop_events("turn.ended", "hook", 5, turn_index=1, reason="stop")
    assert store.rows(sql="SELECT COUNT(*) FROM factory_events WHERE kind='ask.opened'") == [(0,)]
    claude_stop_events("stop.updated", "window", 6, attempt_id="a", outcome="idle_observed")
    assert store.rows(sql="SELECT json_extract(data, '$.ask_id') FROM factory_events WHERE kind='ask.opened'") == [(ask_id,)]
    with pytest.raises(rule_proposals.RuleRefusal, match="quote_not_typed"):
        rule_proposals.propose(scope=scope, session_id="tab", args=proposal)
    claude_stop_events("turn.ended", "hook", 7, turn_index=1, reason="stop")
    assert store.rows(sql="SELECT COUNT(*) FROM factory_events WHERE kind='ask.opened'") == [(1,)]


@pytest.mark.parametrize("written", [True, False])
def test_user_prompt_racing_the_delivery_receipt_uses_the_actual_key_time(store, claude_stop_events, written):
    emit = claude_stop_events
    emit("turn.started", "hook", 5, turn_index=2, opened_by="user")
    assert read_interventions(db_uri=store.db_uri, session_id="tab") == []
    emit("stop.updated", "window", 4 if written else 6, attempt_id="a", outcome="dispatched" if written else "unconfirmed")
    interventions = read_interventions(db_uri=store.db_uri, session_id="tab")
    assert [(entry.kind, entry.turn_index) for entry in interventions] == ([("stop", 1)] if written else [])
    assert store.rows(sql="SELECT json_extract(projection, '$.line_code') FROM factory_session_rows") == [
        ("stopped_then_sent" if written else "working",)
    ]


@pytest.mark.parametrize("outcome", ["no_row", "dialog", "unconfirmed"])
def test_unconfirmed_stop_releases_the_held_natural_end_at_its_original_time(store, claude_stop_events, outcome):
    emit = claude_stop_events
    emit("stop.updated", "window", 4, attempt_id="a", outcome="dispatched")
    emit("turn.ended", "hook", 5, turn_index=1, reason="stop")
    assert store.rows(sql="SELECT COUNT(*) FROM factory_turn_records") == [(0,)]
    emit("stop.updated", "window", 7, attempt_id="a", outcome=outcome)
    assert read_interventions(db_uri=store.db_uri, session_id="tab") == []
    assert store.rows(sql="SELECT working_seconds, interrupted FROM factory_turn_records WHERE turn_index=1") == [(5, 0)]
    assert store.rows(sql="SELECT json_extract(projection, '$.state') FROM factory_session_rows") == [("idle",)]


def test_the_interrupt_hook_of_cowork_s_delivered_stop_counts_one_stop(store, claude_stop_events):
    """Claude Code fires Interrupt, and no Stop, at the Esc Cowork's Stop
    wrote. The stop holds that turn end until it confirms, and the one click
    counts one ``stop``."""
    emit = claude_stop_events
    emit("stop.updated", "window", 4, attempt_id="a", outcome="dispatched")
    emit("turn.ended", "hook", 5, turn_index=1, reason="interrupt")
    assert read_interventions(db_uri=store.db_uri, session_id="tab") == []
    emit("stop.updated", "window", 6, attempt_id="a", outcome="idle_observed")
    assert [(entry.kind, entry.turn_index) for entry in read_interventions(db_uri=store.db_uri, session_id="tab")] == [
        ("stop", 1),
    ]
    assert store.rows(sql="SELECT COUNT(*) FROM factory_events WHERE kind='stopped'") == [(1,)]


def test_the_users_own_esc_counts_an_interrupt(store, claude_stop_events):
    emit = claude_stop_events
    emit("stop.updated", "window", 4, attempt_id="a", outcome="no_row")
    emit("turn.started", "hook", 5, turn_index=2, opened_by="user")
    emit("turn.ended", "hook", 6, turn_index=2, reason="interrupt")
    assert [(entry.kind, entry.turn_index) for entry in read_interventions(db_uri=store.db_uri, session_id="tab")] == [
        ("interrupt", 2),
    ]
    assert store.rows(sql="SELECT json_extract(projection, '$.state') FROM factory_session_rows") == [("idle",)]


def test_a_delivered_key_survives_a_limit_and_settles_an_allowed_tool_at_turn_end(store, claude_stop_events):
    emit = claude_stop_events
    emit("stop.updated", "window", 4, attempt_id="a", outcome="dispatched")
    emit("limit.reached", "hook", 5)
    emit("limit.resumed", "hook", 6)
    assert store.rows(sql="SELECT json_extract(projection, '$.stop_attempt.phase') FROM factory_session_rows") == [("dispatched",)]
    emit("ask.opened", "hook", 7, ask_id="perm", kind="permission", summary="Allow Bash?", answerable_in=["tab"])
    emit("ask.answered", "hook", 8, ask_id="perm", decision="allow_once", answered_in="tab")
    emit("turn.ended", "hook", 9, turn_index=1, reason="stop")
    assert store.rows(sql="SELECT json_extract(projection, '$.state'), json_extract(projection, '$.stop_attempt') FROM factory_session_rows") == [
        ("stopped", None)
    ]
    assert [(entry.kind, entry.turn_index) for entry in read_interventions(db_uri=store.db_uri, session_id="tab")] == [("stop", 1)]


@pytest.mark.parametrize(("receipt", "when", "how"), [("forced", 8, "force"), ("unconfirmed", 10, "now")])
def test_prompt_racing_a_force_key_only_attributes_the_key_that_was_written(store, claude_stop_events, receipt, when, how):
    emit = claude_stop_events
    for time, outcome in ((4, "dispatched"), (5, "force_offered"), (6, "force_claimed"), (7, "force_authorized")):
        emit("stop.updated", "window", time, attempt_id="a", outcome=outcome)
    emit("turn.started", "hook", 9, turn_index=2, opened_by="user")
    emit("stop.updated", "window", when, attempt_id="a", outcome=receipt)
    assert store.rows(sql="SELECT json_extract(data, '$.how') FROM factory_events WHERE kind='stopped'") == [(how,)]
    assert store.rows(sql="SELECT json_extract(projection, '$.line_code') FROM factory_session_rows") == [("stopped_then_sent",)]


def test_an_interrupt_before_engine_cancel_transmission_remains_a_native_interrupt(store, project):
    _launch(store=store, project=project, session_id="engine", harness="codex_engine", work_item_id=None)
    scope = _envelope(project=project, session_id="engine", harness="codex_engine")
    adapter = TypeAdapter(ev.FactoryEvent)

    def emit(event_kind, source, time, **data):
        append_event(db_uri=store.db_uri, event=adapter.validate_python({
            **scope, "kind": event_kind, "source": source, "at": START + timedelta(seconds=time), "data": data,
        }))

    emit("turn.started", "engine", 1, turn_index=1, opened_by="user")
    emit("stop.requested", "window", 3, attempt_id="a")
    emit("stop.updated", "window", 4, attempt_id="a", outcome="claimed")
    emit("stop.updated", "window", 5, attempt_id="a", outcome="authorized")
    emit("turn.ended", "engine", 6, turn_index=1, reason="interrupt")
    emit("stop.updated", "window", 7, attempt_id="a", outcome="awaiting_confirmation")
    assert [(record.kind, record.at) for record in read_interventions(db_uri=store.db_uri, session_id="engine")] == [
        ("interrupt", START + timedelta(seconds=6))
    ]
    assert store.rows(sql="SELECT COUNT(*) FROM factory_events WHERE kind='stopped'") == [(0,)]


def test_an_inbox_answer_to_the_writers_page_question_writes_one_answer_for_the_writer(store, project):
    from cowork.factory import library

    _launch(store=store, project=project, session_id="writer", work_item_id=None)
    written = library.write_page(
        db_uri=store.db_uri, owner_user_id=OWNER, project_id=project, session_id="writer", flow_agent="start_work",
        harness="claude_code", work_item_id=None, kind="findings", title="Release plan",
        markdown="## Needs your word\n\n- [q1] Should part a wait?\n",
    )
    (ask_id,), = store.rows(sql="SELECT ask_id FROM asks WHERE page_id = ?", parameters=(written.page_id,))
    get_ask_broker(db_uri=store.db_uri).answer(ask_id=ask_id, body={"answers": [{"index": 0, "values": [], "text": "Yes."}]})

    assert [(i.kind, i.actor, i.ask_id) for i in read_interventions(db_uri=store.db_uri, session_id="writer")] == [
        ("answer", "user", ask_id),
    ]
    assert read_session_record(db_uri=store.db_uri, session_id="writer").interventions == {"answer": 1}
