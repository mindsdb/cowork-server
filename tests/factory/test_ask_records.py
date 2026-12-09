from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError
from sqlmodel import col, select

from cowork.factory.ask_records import (
    Ask, AskOpenedData, AskQuestion, Proposal, ask_from_row, ask_row, harness_offers,
)
from cowork.factory.ask_broker import finish_in_transaction
from cowork.factory.event_stream import append_event
from cowork.factory.events import AskOpened, SessionLaunching, SessionLaunchingData
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import AskRow, FactoryEventRow
from cowork.factory.snapshot import _open_asks, read_factory_state
from cowork.factory.write_path import read_transaction, write_transaction


@pytest.mark.parametrize(("kind", "fields"), [
    ("permission", {"grant": {"type": "command", "command": "git status", "remember": "git status"}}),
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
    # Each effort fits only a harness that offers it: ultra is Codex's alone, and Anton takes none.
    ({"harness": "claude_code", "effort": "ultra"}, False),
    ({"harness": "anton", "effort": "high"}, False),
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
    ("anton", "none", False),
])
def test_a_codex_engine_offers_any_level_of_the_reasoning_effort_shape(harness, effort, offered):
    """The Codex engine takes the levels its model advertises, which its task's creation checks; every other
    harness keeps its own set."""
    assert harness_offers(harness=harness, effort=effort) is offered
