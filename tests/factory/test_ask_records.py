from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError
from sqlmodel import col, select

from cowork.factory.ask_records import (
    Ask, AskOpenedData, AskQuestion, Grant, Proposal, ask_from_row, ask_row, harness_offers,
)
from cowork.factory.ask_broker import finish_in_transaction
from cowork.factory.event_stream import append_event
from cowork.factory.events import AskOpened, SessionLaunching, SessionLaunchingData
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import AskRow, FactoryEventRow
from cowork.factory.permission_choices import PermissionChoice
from cowork.factory.snapshot import (
    _newest_restart_withdrawals, _open_asks, _recent_restarted_asks, read_factory_state,
)
from cowork.factory.write_path import read_transaction, write_transaction


@pytest.mark.parametrize(("kind", "fields"), [
    ("permission", {"grant": {"type": "command", "command": "git status", "choices": [
        {"decision": "allow_rule", "keeps": ["git status *"], "warning": None}, {"decision": "allow_auto"}]}}),
    ("question", {"questions": [{"text": "Which files?", "options": [{"label": "main.py", "description": "The entry point"}], "multi_select": True}],
                  "files": ["main.py"], "question_id": "broker-2"}),
    ("plan_review", {"plan": "Fix the parser.", "parts": [{
        "label": "a", "behavior": "Read from stdin", "repository_ids": ["desktop"], "low_hours": 1, "high_hours": 2,
    }]}),
    ("next_agent", {"proposal": {
        "flow_agent": "build", "start_line": "Fix stdin", "harness": "codex_engine", "working_folder": "/repo",
        "repositories": [{"resource_id": "desktop", "repo": "org/desktop", "base_branch": "main",
                          "branch_created_at": "2026-12-02T12:00:00Z"}],
    }}),
    ("sign_off", {}),
    ("skill_stop", {"skill_step_id": "design", "session_id": "plan-1", "work_item_id": "feature"}),
    ("reaches_people", {"draft_message": "The tests pass."}),
    ("rule_proposal", {"messages_unchecked": True, "rules": [{
        "slot": "rules", "text": "Run parser tests", "scope": "project", "rule_kind": "always",
    }]}),
    ("work_item_change", {"changes": [{
        "action": "set_priority", "work_item_id": "item", "value": 2, "reason": "Blocks the release", "selected": True,
    }]}),
    ("memory_change", {"memory_change": {
        "slot": "profile", "scope": "global", "external_version_id": "v2", "diff": "One added line",
    }}),
    ("session_close", {"session_id": "s-1", "harness": "claude_code"}),
])
def test_each_kind_round_trips_through_the_migrated_table(factory_home, kind, fields):
    run_factory_migrations(db_uri=factory_home.db_uri)
    ask = Ask(ask_id="ask", kind=kind, summary="Needs an answer", answerable_in=["inbox"], **fields)
    with write_transaction(db_uri=factory_home.db_uri) as db:
        db.add(ask_row(ask=ask, user_id="user", project_id="project", source="sidecar"))
    with read_transaction(db_uri=factory_home.db_uri) as db:
        assert ask_from_row(row=db.get(AskRow, ask.ask_id)) == ask


def test_library_answer_round_trips_only_on_its_local_row(factory_home):
    run_factory_migrations(db_uri=factory_home.db_uri)
    values = dict(
        ask_id="question-1", kind="question", summary="Which package?", page_id="page-1", line=5, item_key="q1",
        questions=[AskQuestion(text="Which package?")], answerable_in=["inbox"], answer_text="the desktop package",
        answer_chars=19, answered_in="inbox", state="answered",
    )
    ask = Ask(**values)
    with write_transaction(db_uri=factory_home.db_uri) as db:
        db.add(ask_row(ask=ask, user_id="user", project_id="project", source="sidecar"))
    with read_transaction(db_uri=factory_home.db_uri) as db:
        assert ask_from_row(row=db.get(AskRow, ask.ask_id)) == ask
    assert "answer_text" not in AskOpenedData.model_fields
    assert read_factory_state(db_uri=factory_home.db_uri).open_asks == []
    for patch in [{"page_id": None}, {"item_key": None}, {"secret": True}, {"kind": "permission"}]:
        with pytest.raises(ValidationError, match="Library"):
            Ask(**(values | patch))


def test_snapshot_counts_recent_open_events_even_after_their_asks_closed(factory_home):
    db_uri = factory_home.db_uri
    run_factory_migrations(db_uri=db_uri)
    time = datetime.now(UTC)

    def open_one(*, number, session_id="build", kind="question"):
        ask = Ask(
            ask_id=f"ask-{number:02}", kind=kind, session_id=session_id, harness="claude_code",
            summary="Proceed?", answerable_in=["inbox", "tab"], opened_at=time + timedelta(microseconds=number),
        )
        def store_row(db, event):
            db.add(ask_row(ask=ask, user_id=event.user_id, project_id=event.project_id, source=event.source))
        append_event(
            db_uri=db_uri, event=AskOpened(
                user_id="owner", project_id="project", session_id=session_id, harness=ask.harness, source="hook",
                data=AskOpenedData(**ask.model_dump()),
            ), records=store_row,
        )
    for number in range(10):
        open_one(number=number)
    open_one(number=11, session_id="another-agent")
    assert not any(ask.repeatedly_asking for ask in read_factory_state(db_uri=db_uri).open_asks)

    with write_transaction(db_uri=db_uri) as db:
        for row in db.exec(select(AskRow).where(col(AskRow.ask_id) < "ask-08")):
            row.state = "withdrawn"
    open_one(number=10, kind="rule_proposal")

    state = read_factory_state(db_uri=db_uri, owner_user_id="owner")
    assert state.as_of_seq == 12
    assert [(ask.ask_id, ask.repeatedly_asking, ask.queue_blocked) for ask in state.open_asks] == [
        ("ask-08", True, False), ("ask-09", True, True),
        ("ask-10", True, False), ("ask-11", False, False),
    ]
    open_one(number=12)
    with read_transaction(db_uri=db_uri) as db:
        openings = db.exec(select(FactoryEventRow.received_at)
                           .where(FactoryEventRow.session_id == "build")
                           .order_by(FactoryEventRow.received_at, FactoryEventRow.seq)).all()
        deadline = openings[1] + timedelta(seconds=60)
        before = _open_asks(session=db, now=deadline - timedelta(microseconds=1))
        assert all(ask.repeatedly_asking_until == (deadline if ask.session_id == "build" else None)
                   for ask in before)
        at_deadline = _open_asks(session=db, now=deadline)
        assert all(not ask.repeatedly_asking and ask.repeatedly_asking_until is None for ask in at_deadline)


def test_snapshot_recovers_the_owners_latest_50_expired_agent_questions(factory_home):
    db_uri = factory_home.db_uri
    run_factory_migrations(db_uri=db_uri)
    now = datetime.now(UTC)
    with write_transaction(db_uri=db_uri) as db:
        def add(number, owner="owner", source="mcp", state="expired"):
            ask = Ask(
                ask_id=f"q-{number}", kind="question", session_id="build", harness="codex_engine",
                summary="Which file?", answerable_in=["inbox"], state=state,
                opened_at=now - timedelta(minutes=20), expires_at=now - timedelta(seconds=number),
                expiry_effect="no_answer",
            )
            db.add(ask_row(ask=ask, user_id=owner, project_id="project", source=source))

        for number in range(51):
            add(number)
        add(51, owner="other")
        add(52, source="hook")
        add(53, state="answered")
    snapshot = read_factory_state(db_uri=db_uri, owner_user_id="owner")
    assert [ask.ask_id for ask in snapshot.recent_expired_asks] == [f"q-{i}" for i in range(50)]
    assert snapshot.open_asks == []
    assert [ask.ask_id for ask in read_factory_state(db_uri=db_uri, owner_user_id="other").recent_expired_asks] == ["q-51"]
    assert read_factory_state(db_uri=db_uri).recent_expired_asks == []


def test_snapshot_recovers_an_expired_engine_ask_with_the_time_the_engine_expired_it(factory_home):
    """A Codex engine counts its own deadline, so its ask's row carries when the engine expired it, not its deadline."""
    db_uri = factory_home.db_uri
    run_factory_migrations(db_uri=db_uri)
    now = datetime.now(UTC)
    late = now - timedelta(minutes=1)
    with write_transaction(db_uri=db_uri) as db:
        def add(ask_id, *, kind="permission", harness="codex_engine", state="expired"):
            ask = Ask(
                ask_id=ask_id, kind=kind, session_id="build", harness=harness, summary="Run make test?",
                answerable_in=["inbox", "tab"], opened_at=now - timedelta(hours=2), expires_at=now - timedelta(hours=1),
                expiry_effect="deny" if kind == "permission" else "no_answer",
                questions=[AskQuestion(text="Which parser?")] if kind == "question" else [],
            )
            row = ask_row(ask=ask, user_id="owner", project_id="project", source="engine")
            db.add(row)
            finish_in_transaction(session=db, row=row, state=state, source="engine", at=late,
                                  reason="Hold lost" if state == "withdrawn" else "")

        add("approval")
        add("question", kind="question")
        # A close that isn't the engine's expiry, and another harness's expired approval, keep their full card.
        add("lost", state="withdrawn")
        add("other", harness="claude_code")
    expired = read_factory_state(db_uri=db_uri, owner_user_id="owner").recent_expired_asks
    assert sorted((ask.ask_id, ask.closed_at) for ask in expired) == [("approval", late), ("question", late)]


def test_snapshot_recovers_the_owners_latest_50_anton_and_engine_asks_a_restart_withdrew(factory_home):
    """A window that loads after Cowork quit and started again never saw the close's event, so the
    snapshot names each Anton and Codex engine ask the restart withdrew, when, and why."""
    db_uri = factory_home.db_uri
    run_factory_migrations(db_uri=db_uri)
    now = datetime.now(UTC)
    with write_transaction(db_uri=db_uri) as db:
        def add(ask_id, *, owner="owner", harness="anton", source="anton_stream", state="withdrawn",
                reason="Cowork restarted", closed=now):
            ask = Ask(
                ask_id=ask_id, kind="question", session_id="answer", harness=harness, summary="Which database?",
                questions=[AskQuestion(text="Which database?")], answerable_in=["inbox", "tab"],
                opened_at=now - timedelta(hours=1), expires_at=now + timedelta(minutes=5), expiry_effect="model_told",
                conversation_id="answer", question_id=f"ask:{ask_id}",
            )
            row = ask_row(ask=ask, user_id=owner, project_id="project", source=source)
            db.add(row)
            finish_in_transaction(session=db, row=row, state=state, source=source, at=closed,
                                  reason=reason if state == "withdrawn" else "")

        for number in range(51):
            add(f"restarted-{number}", closed=now - timedelta(seconds=number))
        add("theirs", owner="other")
        # Another close of an Anton ask keeps the card the window saw close.
        add("ended", reason="Agent ended")
        add("expired", state="expired")
        # A Codex engine's ask the restart closed keeps its card too; another harness's has a full card.
        add("engine", harness="codex_engine", source="engine", closed=now + timedelta(seconds=1))
        add("hook", harness="claude_code", source="hook")
    snapshot = read_factory_state(db_uri=db_uri, owner_user_id="owner")
    restarted = snapshot.recent_restarted_asks
    assert [ask.ask_id for ask in restarted] == ["engine", *(f"restarted-{number}" for number in range(49))]
    assert [ask.closed_at for ask in restarted] == [
        now + timedelta(seconds=1), *(now - timedelta(seconds=number) for number in range(49)),
    ]
    assert {(ask.state, ask.withdrawal_reason, ask.harness) for ask in restarted} == {
        ("withdrawn", "Cowork restarted", "anton"), ("withdrawn", "Cowork restarted", "codex_engine"),
    }
    assert [ask.ask_id for ask in snapshot.recent_expired_asks] == ["expired"]
    # The window reads both fields from the snapshot's JSON, and no other ask sends a withdrawal reason.
    newest = snapshot.model_dump(mode="json")["recent_restarted_asks"][1]
    assert (newest["withdrawal_reason"], datetime.fromisoformat(newest["closed_at"])) == ("Cowork restarted", now)
    assert "withdrawal_reason" not in snapshot.model_dump(mode="json")["recent_expired_asks"][0]
    theirs = read_factory_state(db_uri=db_uri, owner_user_id="other").recent_restarted_asks
    assert [ask.ask_id for ask in theirs] == ["theirs"]
    assert read_factory_state(db_uri=db_uri).recent_restarted_asks == []


def _vm_steps(*, db, read):
    """What ``read`` returns, and how many SQLite VM steps, in tens, it took on ``db``'s connection."""
    steps = 0

    def count() -> int:
        nonlocal steps
        steps += 1
        return 0

    connection = db.connection().connection.dbapi_connection
    connection.set_progress_handler(count, 10)
    try:
        return read(), steps
    finally:
        connection.set_progress_handler(None, 10)


def _restarted_asks_naming_steps(*, db_uri: str, asks: int) -> int:
    """The SQLite VM steps, in tens, the restarted asks' read spends past
    picking its 50 withdrawals, on joining each to its ask and naming its
    agent, when one agent's restarts withdrew ``asks`` asks. Every withdrawal
    is an event of that agent's session, newer than its launch, so a name
    read that walks the session's events back to the launch walks all of them."""
    run_factory_migrations(db_uri=db_uri)
    append_event(db_uri=db_uri, event=SessionLaunching(
        user_id="owner", project_id="project", session_id="agent", harness="anton", source="launcher",
        data=SessionLaunchingData(name="Answer agent", flow_agent="build", mode="manual"),
    ))
    start = datetime.now(UTC) - timedelta(days=1)
    with write_transaction(db_uri=db_uri) as db:
        for number in range(asks):
            ask = Ask(
                ask_id=f"restarted-{number}", kind="question", session_id="agent", harness="anton",
                summary="Which database?", questions=[AskQuestion(text="Which database?")],
                answerable_in=["inbox", "tab"], opened_at=start,
            )
            row = ask_row(ask=ask, user_id="owner", project_id="project", source="anton_stream")
            db.add(row)
            finish_in_transaction(session=db, row=row, state="withdrawn", source="anton_stream",
                                  at=start + timedelta(seconds=number), reason="Cowork restarted")
    with read_transaction(db_uri=db_uri) as db:
        picked, picking = _vm_steps(db=db, read=lambda: db.exec(_newest_restart_withdrawals(owner="owner")).all())
        restarted, reading = _vm_steps(db=db, read=lambda: _recent_restarted_asks(session=db, owner="owner"))
    newest = [f"restarted-{number}" for number in reversed(range(asks - 50, asks))]
    assert [row.ask_id for row in picked] == [ask.ask_id for ask in restarted] == newest
    assert {ask.agent_name for ask in restarted} == {"Answer agent"}
    return reading - picking


def test_the_restarted_asks_read_names_only_the_50_asks_it_returns_and_each_from_its_launches(tmp_path):
    """Naming the agents costs the same whether one agent's restarts withdrew
    60 asks or 240. A read that named every withdrawn ask before its limit,
    or that found an agent's launch by walking its session's events
    backwards, costs about three times as much at 240, far past the bound."""
    few = _restarted_asks_naming_steps(db_uri=f"sqlite:///{tmp_path / 'few.db'}", asks=60)
    many = _restarted_asks_naming_steps(db_uri=f"sqlite:///{tmp_path / 'many.db'}", asks=240)
    assert many < 1.25 * few, (few, many)


def test_snapshot_takes_the_agent_name_and_queue_from_the_same_project(factory_home):
    db_uri = factory_home.db_uri
    run_factory_migrations(db_uri=db_uri)
    for project, name in [("desktop", "Desktop Build"), ("backend", "Backend Build")]:
        append_event(db_uri=db_uri, event=SessionLaunching(
            user_id="user", project_id=project, session_id="build", harness="claude_code", source="launcher",
            data=SessionLaunchingData(name=name, flow_agent="build", mode="manual"),
        ))
        ask = Ask(
            ask_id=f"ask-{project}", kind="permission", session_id="build", harness="claude_code",
            summary="Run tests", answerable_in=["inbox", "tab"],
        )
        with write_transaction(db_uri=db_uri) as db:
            db.add(ask_row(ask=ask, user_id="user", project_id=project, source="hook"))

    assert [(ask.project_id, ask.agent_name, ask.queue_blocked) for ask in read_factory_state(db_uri=db_uri).open_asks] == [
        ("desktop", "Desktop Build", False), ("backend", "Backend Build", False),
    ]


@pytest.mark.parametrize(("picks", "allowed"), [
    ({"harness": "claude_code", "model": "claude-opus-5-5", "effort": "max"}, True),
    ({"harness": "codex_tab", "model": "gpt-5", "effort": "ultra"}, True),
    ({"harness": "codex_engine", "effort": "xhigh"}, True),
    # A Codex engine takes the levels its model advertises, such as none on some GPT models.
    ({"harness": "codex_engine", "model": "gpt-5", "effort": "none"}, True),
    ({"harness": "claude_code", "model": None, "effort": None}, True),
    ({"harness": "anton", "effort": None}, True),
    ({"harness": "codex_tab", "effort": "minimal"}, False),
    ({"harness": "codex_tab", "effort": "none"}, False),
    ({"harness": "claude_code", "effort": "High"}, False),
    ({"harness": "claude_code", "model": "-not-a-model"}, False),
    ({"harness": "claude_code", "effort": "ultra"}, False),
    ({"harness": "anton", "effort": "high"}, True),
], ids=[
    "claude", "codex_ultra", "codex_engine_xhigh", "codex_engine_none", "defaults", "anton_no_effort", "unknown_effort",
    "codex_tab_none", "uppercase_effort", "bad_model", "claude_ultra", "anton_high",
])
def test_a_stored_proposal_takes_the_efforts_and_models_its_picks_offer(picks, allowed):
    """The stored proposal types its picks as the start request does: an effort its own harness offers (Claude
    Code's, a Codex tab's, or any level a Codex engine's model advertises, such as none) and a model id. A proposal
    the desktop's card can't read is refused when it is stored."""
    fields = {"flow_agent": "build", "start_line": "Build.", "working_folder": "", **picks}
    if allowed:
        assert Proposal.model_validate(fields).model_dump(include=set(picks)) == picks
    else:
        with pytest.raises(ValidationError):
            Proposal.model_validate(fields)


@pytest.mark.parametrize(("harness", "effort", "offered"), [
    ("codex_engine", "none", True),
    ("codex_engine", "minimal", True),
    ("codex_engine", "High", False),
    ("codex_engine", "", False),
    ("codex_tab", "none", False),
    ("claude_code", "none", False),
    ("anton", "none", True),
])
def test_a_codex_engine_offers_any_level_of_the_reasoning_effort_shape(harness, effort, offered):
    """The Codex engine takes the levels its model advertises, which its task's creation checks; every other
    harness keeps its own set."""
    assert harness_offers(harness=harness, effort=effort) is offered


def test_a_grant_offers_each_lasting_choice_once():
    """One answer names one choice, so two rules under one choice would leave the agent's answer unclear."""
    with pytest.raises(ValidationError, match="an answer names one choice"):
        Grant(type="command", command="npm run build", choices=[
            PermissionChoice(decision="allow_rule", keeps=["npm run *"]), PermissionChoice(decision="allow_rule", keeps=["npm *"]),
        ])
