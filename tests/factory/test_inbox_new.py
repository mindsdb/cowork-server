"""The Inbox's New rule, read state and Remind me later (ENG-4763).

Each row of the New list marks its work item with its line on a fixture
event, and each quiet event marks nothing and moves no entry. Opening an entry
clears its mark; a reminder that comes due brings its work item back marked
New, and a new ask of the six kinds brings it back at once.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from cowork import app_secret
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import events as ev
from cowork.factory.ask_records import Ask, AskQuestion, Grant, Proposal
from cowork.factory.contract import FACTORY_SIGNED_IN_HEADER
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event, stream_position
from cowork.factory.inbox_new import NewLine, NewLineParams, mark, mark_read, release_due_reminders
from cowork.factory.inbox_view import in_view, report_in_view
from cowork.factory.inbox_watch import emit_idle_waits, release_due_work_items, watch_inbox
from cowork.factory.library_contracts import summary_line
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import FactoryWorkItemRow, MailMessage
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item, join_work_item, set_snooze
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.server import create_app

OWNER = "owner"


@dataclass(frozen=True)
class Store:
    db_uri: str
    project_id: str
    item_id: str

    def scope(self, *, session_id: str | None = "s-build", harness: str = "claude_code") -> dict:
        return {"user_id": OWNER, "project_id": self.project_id, "session_id": session_id, "harness": harness}

    def append(self, event: ev.FactoryEvent) -> int:
        return append_event(db_uri=self.db_uri, event=event).row.seq

    def state(self):
        return read_factory_state(db_uri=self.db_uri, owner_user_id=OWNER)

    def unread(self) -> dict[str, tuple[str, dict]]:
        return {
            entry.entry_key: (entry.unread_reason, entry.unread_params.model_dump(exclude_defaults=True))
            for entry in self.state().unread
        }

    def changed_seq(self) -> int:
        return next(item.changed_seq for item in self.state().work_items if item.id == self.item_id)

    def launch(self, *, session_id: str, flow_agent: str, harness: str = "claude_code") -> None:
        self.append(ev.SessionLaunching(
            **self.scope(session_id=session_id, harness=harness), work_item_id=self.item_id, source="launcher",
            data=ev.SessionLaunchingData(name=f"{flow_agent}-1", flow_agent=flow_agent, mode="manual",
                                         launch_mode="own_login"),
        ))
        join_work_item(db_uri=self.db_uri, owner_user_id=OWNER, work_item_id=self.item_id, session_id=session_id)

    def ask(self, *, kind: str = "permission", session_id: str = "s-build", **fields) -> int:
        values = {"ask_id": f"ask-{kind}-{stream_position(db_uri=self.db_uri).last_seq}", "kind": kind,
                  "session_id": session_id, "harness": "claude_code", "work_item_id": self.item_id,
                  "summary": "Proceed?", "answerable_in": ["inbox", "tab"]} | fields
        return self.append(ev.AskOpened(
            **self.scope(session_id=session_id), work_item_id=self.item_id, source="hook",
            data=ev.AskOpenedData(**Ask(**values).model_dump()),
        ))


@pytest.fixture
def store(factory_home, factory_work_item_project) -> Store:
    run_factory_migrations(db_uri=factory_home.db_uri)
    item = create_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=factory_work_item_project,
                            item=WorkItemCreate(title="Fix the login test"))
    store = Store(db_uri=factory_home.db_uri, project_id=factory_work_item_project, item_id=item.id)
    store.launch(session_id="s-build", flow_agent="build")
    store.launch(session_id="s-review", flow_agent="review")
    report_in_view(session_ids=[])
    return store


def _pr(store: Store, *, state: str, kind: str = "pr") -> ev.FactoryEvent:
    if kind == "pr":
        return ev.PRState(**store.scope(), work_item_id=store.item_id,
                          data=ev.PRStateData(repo="mindsdb/cowork", number=812, branch="b", linked_by="branch",
                                              state=state, ci="none"))
    return ev.CIState(**store.scope(), work_item_id=store.item_id,
                      data=ev.CIStateData(repo="mindsdb/cowork", number=812, state=state,
                                          failing_checks=["lint"] if state == "failing" else []))


def _mail(store: Store, *, reason: str, mail_id: str = "m-1", sender: str | None = "s-review") -> int:
    with write_transaction(db_uri=store.db_uri) as session:
        session.add(MailMessage(id=mail_id, user_id=OWNER, project_id=store.project_id, from_session=sender,
                                to_session="s-build", subject="s", body="b", kind="mail",
                                created_at=datetime.now(UTC)))
    return store.append(ev.MailWakeBlocked(
        **store.scope(), work_item_id=store.item_id, source="sidecar",
        source_event_id=ev.mail_blocked_source_id(mail_id, reason),
        data=ev.MailWakeBlockedData(mail_id=mail_id, to_session_id="s-build", reason=reason),
    ))


# --- Each row of the New list -----------------------------------------------------------------------------------

def test_a_permission_ask_names_its_agent_and_command(store):
    seq = store.ask(grant=Grant(type="command", command="make deploy"), tool_name="Bash")

    assert store.unread() == {store.item_id: ("ask.permission.command", {"agent": "build", "target": "make deploy"})}
    assert store.changed_seq() == seq


@pytest.mark.parametrize(("kind", "fields", "line"), [
    ("question", {"questions": [AskQuestion(text="Which suite?")]}, ("ask.question", {"agent": "build"})),
    ("plan_review", {"plan": "Retry three times"}, ("ask.plan_review", {"agent": "build"})),
    ("sign_off", {}, ("ask.sign_off", {"agent": "build"})),
    ("reaches_people", {"summary": "request reviews from Sam Lee and Priya Shah"},
     ("ask.reaches_people", {"agent": "build", "target": "request reviews from Sam Lee and Priya Shah"})),
])
def test_each_other_ask_kind_sets_its_own_line(store, kind, fields, line):
    store.ask(kind=kind, **fields)

    assert store.unread() == {store.item_id: line}


def _proposal(store: Store, flow_agent: str) -> Proposal:
    return Proposal(flow_agent=flow_agent, work_item_id=store.item_id, start_line="Go on.", harness="claude_code",
                    working_folder="/tmp/repo")


def test_a_hand_off_names_the_agent_done_and_the_next(store):
    store.ask(kind="next_agent", summary="Review", proposal=_proposal(store, "review"))

    assert store.unread() == {store.item_id: ("ask.next_agent", {"agent": "build", "other_agent": "review"})}


def test_the_start_boxs_own_proposal_marks_nothing(store):
    before = store.changed_seq()
    store.append(ev.AskOpened(
        **store.scope(session_id=None, harness=None), work_item_id=store.item_id, source="sidecar",
        data=ev.AskOpenedData(**Ask(ask_id="start-1", kind="next_agent", work_item_id=store.item_id, summary="Start work",
                                     proposal=_proposal(store, "start_work"), answerable_in=["inbox"]).model_dump()),
    ))

    assert store.unread() == {}
    assert store.changed_seq() == before


@pytest.mark.parametrize(("event", "line"), [
    (lambda s: ev.SessionTrustPending(**s.scope(), source="sidecar"), ("trust_pending", {"agent": "build"})),
    (lambda s: ev.WaitingUser(**s.scope(), source="hook", data=ev.WaitingUserData(marked_new=True)),
     ("waiting", {"agent": "build"})),
    (lambda s: ev.LimitResumeNeeded(**s.scope(), source="hook",
                                    data=ev.LimitResumeNeededData(notification_type="quota_auto_resume_stale")),
     ("resume_needed", {"agent": "build"})),
    (lambda s: ev.Failed(**s.scope(), source="hook", data=ev.FailedData(reason="crashed")),
     ("failed", {"agent": "build"})),
    (lambda s: _pr(s, state="open"), ("pr.opened", {"number": 812})),
    (lambda s: ev.PartState(**s.scope(), work_item_id=s.item_id,
                            data=ev.PartStateData(label="b", state="done")), ("part.done", {"part": "b"})),
    (lambda s: ev.PartState(**s.scope(), work_item_id=s.item_id,
                            data=ev.PartStateData(label="b", state="failed")), ("part.failed", {"part": "b"})),
])
def test_each_event_row_sets_its_line(store, event, line):
    seq = store.append(event(store))

    assert store.unread() == {store.item_id: line}
    assert store.changed_seq() == seq


def test_a_findings_page_sets_new_finding_with_its_summary_line(store):
    from cowork.factory import library

    library.write_page(
        db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id, session_id="s-build",
        flow_agent="build", harness="claude_code", work_item_id=store.item_id, kind="findings",
        title="Parser findings", markdown="# Parser findings\n\n**parser** handles empty input\n\nMore.",
    )

    assert store.unread() == {store.item_id: ("report.findings", {"agent": "build", "summary": "parser handles empty input"})}
    agent = next(row for row in store.state().sessions if row.session_id == "s-build")
    assert agent.last_finding == "parser handles empty input"


def test_a_pr_marks_on_open_merge_and_close_only(store):
    store.append(_pr(store, state="draft"))
    assert store.unread()[store.item_id][0] == "pr.opened"
    mark_read_now(store)
    store.append(_pr(store, state="open"))
    assert store.unread() == {}
    store.append(_pr(store, state="merged"))
    assert store.unread() == {store.item_id: ("pr.merged", {"number": 812})}


def test_ci_marks_on_failing_and_on_passing_again_only(store):
    store.append(_pr(store, state="pending", kind="ci"))
    store.append(_pr(store, state="passing", kind="ci"))
    assert store.unread() == {}
    store.append(_pr(store, state="failing", kind="ci"))
    assert store.unread() == {store.item_id: ("ci.failing", {"number": 812, "checks": ["lint"]})}
    mark_read_now(store)
    store.append(_pr(store, state="failing", kind="ci"))
    assert store.unread() == {}
    store.append(_pr(store, state="passing", kind="ci"))
    assert store.unread() == {store.item_id: ("ci.passing_again", {"number": 812})}


@pytest.mark.parametrize(("reason", "line"), [
    ("stopped", ("mail.stopped", {"agent": "build", "count": 1})),
    ("loop_stopped", ("mail.loop_stopped", {"agent": "build", "other_agent": "review", "count": 3})),
    ("permission_class", ("mail.permission_class", {"agent": "build", "count": 1})),
])
def test_a_blocked_wake_names_its_reason(store, reason, line):
    _mail(store, reason=reason)

    assert store.unread() == {store.item_id: line}


def test_answered_notes_mark_the_writers_work_item(store):
    store.append(ev.TraySendChanged(**store.scope(), work_item_id=store.item_id, source="sidecar",
                                    data=ev.TraySendChangedData(send_id="t", page_id="p", state="typed", note_count=1)))
    assert store.unread() == {}
    store.append(ev.TraySendChanged(**store.scope(), work_item_id=store.item_id, source="sidecar",
                                    data=ev.TraySendChangedData(send_id="t", page_id="p", state="answered", note_count=1)))
    assert store.unread() == {store.item_id: ("notes_answered", {"agent": "build"})}


def test_the_newest_event_replaces_the_line(store):
    store.ask(grant=Grant(type="command", command="make deploy"))
    store.append(ev.Failed(**store.scope(session_id="s-review"), source="hook", data=ev.FailedData(reason="x")))

    assert store.unread() == {store.item_id: ("failed", {"agent": "review"})}


# --- What marks nothing -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("event", [
    lambda s: ev.TurnStarted(**s.scope(), source="hook", data=ev.TurnStartedData(turn_index=1, opened_by="user", prompt="hi")),
    lambda s: ev.WaitingUser(**s.scope(), source="hook", data=ev.WaitingUserData(marked_new=False)),
    lambda s: ev.MailWakeBlocked(**s.scope(), source="sidecar", source_event_id="m",
                                 data=ev.MailWakeBlockedData(mail_id="m", to_session_id="s-build", reason="no_wait")),
    lambda s: ev.ReportWritten(**s.scope(), work_item_id=s.item_id, source="sidecar",
                               data=ev.ReportWrittenData(page_id="p-source", report_kind="source")),
])
def test_quiet_events_mark_nothing_and_move_nothing(store, event):
    before = store.changed_seq()
    store.append(event(store))

    assert store.unread() == {}
    assert store.changed_seq() == before


@pytest.mark.parametrize("kind", ["rule_proposal", "memory_change"])
def test_rule_and_outside_edit_cards_mark_nothing_and_move_nothing(store, kind):
    before = store.changed_seq()
    # The quiet card kinds carry fields of their own; the rule reads only the kind.
    store.append(ev.AskOpened(
        **store.scope(), work_item_id=store.item_id, source="sidecar",
        data=ev.AskOpenedData.model_construct(ask_id=f"quiet-{kind}", kind=kind, session_id="s-build",
                                              work_item_id=store.item_id, summary="card", answerable_in=["inbox"]),
    ))

    assert store.unread() == {}
    assert store.changed_seq() == before


def test_an_ask_without_a_work_item_marks_no_row(store):
    store.append(ev.AskOpened(
        **store.scope(session_id="coordinator"), source="sidecar",
        data=ev.AskOpenedData(**Ask(ask_id="change", kind="permission", session_id="coordinator", harness="claude_code",
                                     summary="Change?", grant=Grant(type="command", command="ls"),
                                     answerable_in=["inbox"]).model_dump()),
    ))

    assert store.unread() == {}


def test_an_event_from_another_owner_marks_nothing(store):
    store.append(ev.Failed(**{**store.scope(), "user_id": "someone-else"}, work_item_id=store.item_id, source="hook",
                           data=ev.FailedData(reason="x")))

    assert store.unread() == {}


def test_an_older_mark_never_replaces_a_newer_one(store):
    seq = store.ask(grant=Grant(type="command", command="make deploy"))
    with write_transaction(db_uri=store.db_uri) as session:
        mark(session=session, user_id=OWNER, work_item_id=store.item_id, seq=seq - 1,
             line=NewLine(code="failed", params=NewLineParams(agent="build")))

    assert store.unread()[store.item_id][0] == "ask.permission.command"


# --- Opening an entry -------------------------------------------------------------------------------------------

def mark_read_now(store: Store) -> None:
    with write_transaction(db_uri=store.db_uri) as session:
        mark_read(session=session, user_id=OWNER, work_item_id=store.item_id,
                  through_seq=stream_position(db_uri=store.db_uri).last_seq)


def test_opening_clears_the_mark_and_never_moves_back(store):
    seq = store.ask(grant=Grant(type="command", command="make deploy"))
    mark_read_now(store)
    with write_transaction(db_uri=store.db_uri) as session:
        state = mark_read(session=session, user_id=OWNER, work_item_id=store.item_id, through_seq=seq - 1)
        assert state.last_read_seq == seq

    assert store.unread() == {}
    # The entry keeps its place: the mark still orders it.
    assert store.changed_seq() == seq


def test_a_read_past_the_streams_end_leaves_the_next_change_new(store):
    with write_transaction(db_uri=store.db_uri) as session:
        state = mark_read(session=session, user_id=OWNER, work_item_id=store.item_id, through_seq=10_000)
        assert state.last_read_seq == stream_position(db_uri=store.db_uri).last_seq

    store.ask(grant=Grant(type="command", command="make deploy"))

    assert store.unread()[store.item_id][0] == "ask.permission.command"


# --- Remind me later ---------------------------------------------------------------------------------------------

def _snoozed_until(store: Store) -> datetime | None:
    with read_transaction(db_uri=store.db_uri) as session:
        return session.get(FactoryWorkItemRow, store.item_id).snoozed_until


def test_a_reminder_comes_due_marked_new_with_its_line(store):
    ten = datetime(2026, 12, 14, 10, tzinfo=UTC)
    set_snooze(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=store.item_id, until=ten + timedelta(hours=8))
    with write_transaction(db_uri=store.db_uri) as session:
        assert release_due_reminders(session=session, now=ten + timedelta(hours=7, minutes=59)) == []

    assert release_due_work_items(db_uri=store.db_uri, now=ten + timedelta(hours=8)) == [store.item_id]
    assert _snoozed_until(store) is None
    assert store.unread() == {store.item_id: ("reminder_due", {})}


async def test_a_reminder_that_came_due_while_cowork_was_quit_returns_at_the_next_start(store):
    # The reminder is stored; the time passes with no sidecar running.
    set_snooze(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=store.item_id,
               until=datetime.now(UTC) - timedelta(minutes=1))
    assert store.unread() == {}

    # The next start's watcher releases it on its first pass, before any wait.
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(watch_inbox(db_uri=store.db_uri), timeout=2)

    assert _snoozed_until(store) is None
    assert store.unread() == {store.item_id: ("reminder_due", {})}


def test_a_new_ask_brings_a_reminded_item_back_and_a_finding_does_not(store):
    set_snooze(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=store.item_id,
               until=datetime.now(UTC) + timedelta(hours=8))
    store.append(ev.Failed(**store.scope(), source="hook", data=ev.FailedData(reason="x")))
    assert _snoozed_until(store) is not None

    store.ask(grant=Grant(type="command", command="make deploy"))

    assert _snoozed_until(store) is None
    assert store.unread()[store.item_id][0] == "ask.permission.command"


# --- The wait of an agent with no wait hook ---------------------------------------------------------------------

def _idle(store: Store, *, seconds: int) -> None:
    from cowork.factory.models import FactorySessionRow

    with write_transaction(db_uri=store.db_uri) as session:
        row = session.get(FactorySessionRow, "s-codex")
        since = datetime.now(UTC) - timedelta(seconds=seconds)
        row.projection = {**row.projection, "state": "idle", "state_since": since.isoformat()}


def test_an_idle_codex_agent_out_of_view_waits_after_a_minute(store):
    store.launch(session_id="s-codex", flow_agent="start_work", harness="codex_tab")
    _idle(store, seconds=30)
    assert emit_idle_waits(db_uri=store.db_uri) == 0
    assert store.unread() == {}

    _idle(store, seconds=61)
    assert emit_idle_waits(db_uri=store.db_uri) == 1

    assert store.unread() == {store.item_id: ("waiting", {"agent": "start_work"})}


def test_an_idle_codex_agent_waits_once_per_idle_stretch_and_only_out_of_view(store):
    store.launch(session_id="s-codex", flow_agent="start_work", harness="codex_tab")
    _idle(store, seconds=61)

    report_in_view(session_ids=["s-codex"])
    assert in_view(session_id="s-codex")
    assert emit_idle_waits(db_uri=store.db_uri) == 1
    assert emit_idle_waits(db_uri=store.db_uri) == 0
    assert store.unread() == {}


# --- The summary line ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("markdown", "expected"), [
    ("# Title\n\n**parser** handles `empty` input\n", "parser handles empty input"),
    ("---\n## Heading\n- [see](https://x) the _log_\n", "see the log"),
    ("```\ncode\n```\n> quoted line", "quoted line"),
    ("# Only a heading\n", "The title"),
])
def test_the_summary_line_is_the_first_plain_line_or_the_title(markdown, expected):
    assert summary_line(markdown=markdown, title="The title") == expected


# --- The window's routes ------------------------------------------------------------------------------------------

HANDOFF = app_secret.LaunchHandoff(app_secret="a" * 64, auth_token="b" * 64, window_proof="c" * 64)
BEARER = {"Authorization": "Bearer " + HANDOFF.auth_token, FACTORY_SIGNED_IN_HEADER: "1"}
WINDOW = {**BEARER, app_secret.WINDOW_PROOF_HEADER: HANDOFF.window_proof}


@pytest.fixture
def sidecar(store, monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    monkeypatch.setattr(app_secret, "_handoff", HANDOFF)
    get_app_settings.cache_clear()
    return create_app()


async def test_the_routes_refuse_without_the_window_proof_and_change_nothing(sidecar, store):
    store.ask(grant=Grant(type="command", command="make deploy"))
    item = f"/api/v1/factory/work-items/{store.item_id}"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=sidecar), base_url="http://127.0.0.1:8769") as client:
        for method, path, body in (
            ("POST", f"{item}/read", {"through_seq": 10_000}),
            ("PUT", f"{item}/snooze", {"until": "2026-12-01T09:00:00-08:00"}),
            ("PUT", "/api/v1/factory/inbox/in-view", {"session_ids": ["s-build"]}),
        ):
            response = await client.request(method, path, headers=BEARER, json=body)
            assert response.status_code == 403
            assert response.headers["X-Cowork-Reason"] == "window_proof_required"

    assert store.unread()[store.item_id][0] == "ask.permission.command"
    assert _snoozed_until(store) is None
    assert not in_view(session_id="s-build")


async def test_the_routes_open_report_and_snooze_with_the_proof(sidecar, store):
    store.ask(grant=Grant(type="command", command="make deploy"))
    item = f"/api/v1/factory/work-items/{store.item_id}"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=sidecar), base_url="http://127.0.0.1:8769") as client:
        state = (await client.get("/api/v1/factory/state", headers=WINDOW)).json()
        assert [entry["unread_reason"] for entry in state["unread"]] == ["ask.permission.command"]
        assert (await client.post(f"{item}/read", headers=WINDOW, json={"through_seq": state["as_of_seq"]})).status_code == 204
        assert (await client.put("/api/v1/factory/inbox/in-view", headers=WINDOW,
                                 json={"session_ids": ["s-build"]})).status_code == 204
        snoozed = await client.put(f"{item}/snooze", headers=WINDOW, json={"until": "2026-12-01T09:00:00-08:00"})
        assert snoozed.status_code == 200
        assert datetime.fromisoformat(snoozed.json()["snoozed_until"]) == datetime(2026, 12, 1, 17, tzinfo=UTC)
        cleared = await client.put(f"{item}/snooze", headers=WINDOW, json={"until": None})
        assert cleared.json()["snoozed_until"] is None
        assert (await client.put("/api/v1/factory/work-items/unknown/snooze", headers=WINDOW,
                                 json={"until": None})).status_code == 404

    assert store.unread() == {}
    assert in_view(session_id="s-build")
