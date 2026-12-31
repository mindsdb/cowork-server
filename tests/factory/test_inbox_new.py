"""The Inbox's New rule, read state and Remind me later.

Each row of the New list marks its work item with its line on a fixture
event, and each quiet event marks nothing and moves no entry. Opening an entry
clears its mark; a reminder that comes due brings its work item back marked
New, and a new ask of the six kinds brings it back at once.
"""

from __future__ import annotations

import ast
import asyncio
import inspect
import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone

import httpx
import pytest

from cowork import app_secret
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import events as ev
from cowork.factory import inbox_new, inbox_watch
from cowork.factory.ask_broker import record_opening_in_transaction
from cowork.factory.ask_records import Ask, AskQuestion, DraftPr, Grant, Handoff, Proposal
from cowork.factory.contract import FACTORY_SIGNED_IN_HEADER, ClaudeTrustTargetKind, ClaudeTrustWaitFolder
from cowork.factory.draft_prs import DRAFT_PR_HOOK_TOOL, ask_summary
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event, stream_position
from cowork.factory.inbox_new import INBOX_NEW_KINDS, NewLine, NewLineParams, mark, mark_read, release_due_reminders
from cowork.factory.inbox_view import in_view, report_in_view
from cowork.factory.inbox_watch import emit_idle_waits, release_due_work_items, watch_inbox
from cowork.factory.library_contracts import PAGE_SUMMARY_MAX_CHARS, summary_line
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.linear_contracts import (
    LinearPart, LinearPartsCard, LinearTextChange, LinearTicketCard, LinearUpdateCard,
)
from cowork.factory.mail_wake import refresh_mail
from cowork.factory.models import (
    FactoryEventRow, FactoryInboxReadState, FactorySessionRow, FactoryWorkItemRow, MailMessage,
)
from cowork.factory.snapshot import read_factory_state
from cowork.factory.stage_steps import StageStep
from cowork.factory.work_item_contracts import SubSessionLink, WorkItemCreate
from cowork.factory.work_items import create_work_item, join_work_item, set_snooze
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.server import create_app

OWNER = "owner"
#: A draft PR ask's push and PR, and its grant, as ``pr_create_draft`` opens it.
DRAFT_PR = DraftPr(repo="acme/alpha", head="build/retry-sync", base="main", title="Retry the sync job",
                   body="Retries the sync job.", agent="build")
DRAFT_PR_GRANT = Grant(type="mcp_tool", tool_name=DRAFT_PR_HOOK_TOOL)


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

    def launch(self, *, session_id: str, flow_agent: str, harness: str = "claude_code",
               sub_session: SubSessionLink | None = None) -> None:
        self.append(ev.SessionLaunching(
            **self.scope(session_id=session_id, harness=harness), work_item_id=self.item_id, source="launcher",
            data=ev.SessionLaunchingData(name=f"{flow_agent}-1", flow_agent=flow_agent, mode="manual",
                                         launch_mode="own_login", sub_session=sub_session),
        ))
        join_work_item(db_uri=self.db_uri, owner_user_id=OWNER, work_item_id=self.item_id, session_id=session_id)

    def ask(self, *, kind: str = "permission", session_id: str = "s-build", source: str = "hook", **fields) -> int:
        values = {"ask_id": f"ask-{kind}-{stream_position(db_uri=self.db_uri).last_seq}", "kind": kind,
                  "session_id": session_id, "harness": "claude_code", "work_item_id": self.item_id,
                  "summary": "Proceed?", "answerable_in": ["inbox", "tab"]} | fields
        return self.append(ev.AskOpened(
            **self.scope(session_id=session_id), work_item_id=self.item_id, source=source,
            data=ev.AskOpenedData(**Ask(**values).model_dump()),
        ))

    def hand_off(self, *, session_id: str = "s-build", flow_agent: str = "build", harness: str = "claude_code") -> None:
        """Open a hand-off to Review the way the sidecar opens one: the ask's record and its event in one write."""
        with write_transaction(db_uri=self.db_uri) as session:
            opened, _ = record_opening_in_transaction(
                db=session, user_id=OWNER, project_id=self.project_id, source="sidecar",
                ask=Ask(ask_id=f"hand-off-{session_id}", kind="next_agent", session_id=session_id, harness=harness,
                        work_item_id=self.item_id, summary="Review", proposal=_proposal(self, "review"),
                        answerable_in=["inbox", "tab"],
                        handoff=Handoff(kind="next", flow_agent=flow_agent, report_written=True)),
            )
        assert opened is not None

    def close(self) -> None:
        with write_transaction(db_uri=self.db_uri) as session:
            session.get(FactoryWorkItemRow, self.item_id).state = "done"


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
    ("skill_stop", {"skill_step_id": "verify_design", "source": "sidecar", "answerable_in": ["inbox"]},
     ("ask.skill_stop", {"agent": "build"})),
    ("reaches_people", {"summary": "request reviews from Sam Lee and Priya Shah"},
     ("ask.reaches_people", {"agent": "build", "target": "request reviews from Sam Lee and Priya Shah"})),
    ("reaches_people", {"summary": ask_summary(draft=DRAFT_PR), "grant": DRAFT_PR_GRANT, "draft_pr": DRAFT_PR},
     ("ask.draft_pr", {"agent": "build", "target": "build/retry-sync", "repo": "acme/alpha"})),
    # A Claude Code tab's draft PR ask whose input the card can't show keeps the tool's name as its summary.
    ("reaches_people", {"summary": DRAFT_PR_HOOK_TOOL, "grant": DRAFT_PR_GRANT}, ("ask.reaches_people", {"agent": "build"})),
    ("reaches_people", {"summary": "Create the Linear ticket", "linear_write": LinearTicketCard(
        team="ENG", priority=2, title="Retry the sync job", description="Retries it.")},
     ("ask.linear_ticket", {"agent": "build"})),
    ("reaches_people", {"summary": "Create the Linear sub-issues", "linear_write": LinearPartsCard(
        team="ENG", priority=2, parent="ENG-12",
        parts=[LinearPart(label="a", title="Retry the sync job", description="Retries it.")])},
     ("ask.linear_sub_issues", {"agent": "build", "target": "ENG-12"})),
    ("reaches_people", {"summary": "Update the Linear issue", "linear_write": LinearUpdateCard(
        team="ENG", issue="ENG-13", changes=[LinearTextChange(label="status", before="Todo", after="Done")])},
     ("ask.linear_update", {"agent": "build", "target": "ENG-13"})),
])
def test_each_other_ask_kind_sets_its_own_line(store, kind, fields, line):
    store.ask(kind=kind, **fields)

    assert store.unread() == {store.item_id: line}


@pytest.mark.parametrize(("step_id", "label"), [("verify_design", "Design check"), ("due", "Due diligence")])
def test_a_declared_stops_line_names_its_label_from_the_agents_launch(store, step_id, label):
    store.append(ev.SessionLaunching(
        **store.scope(), work_item_id=store.item_id, source="launcher", data=ev.SessionLaunchingData(
            name="build-1", flow_agent="build", mode="manual", launch_mode="own_login", stage_steps=[
                StageStep(id="verify_design", label="Design check", kind="stop"), StageStep(id="code", kind="work"),
                StageStep(id="due", label="Due diligence", kind="stop"), StageStep(id="sign_off", kind="stop"),
            ],
        ),
    ))
    store.ask(kind="skill_stop", skill_step_id=step_id, source="sidecar", answerable_in=["inbox"])

    assert store.unread() == {store.item_id: ("ask.skill_stop", {"agent": "build", "step": label})}


def test_a_linear_cards_line_survives_a_description_longer_than_the_event_keeps(store):
    seq = store.ask(kind="reaches_people", summary="Create the Linear ticket", linear_write=LinearTicketCard(
        team="ENG", priority=2, title="Retry the sync job", description="Retries it. " * 5_000))

    assert store.unread() == {store.item_id: ("ask.linear_ticket", {"agent": "build"})}
    assert store.changed_seq() == seq


@pytest.mark.parametrize(("write", "line"), [
    ({"kind": "sub_issues"}, ("ask.linear_sub_issues", {"agent": "build"})),
    ({"kind": "update"}, ("ask.linear_update", {"agent": "build"})),
    # What an event's bounds leave of a card they cut whole, or cut before its kind.
    ("[truncated]", ("ask.reaches_people", {"agent": "build"})),
    ({}, ("ask.reaches_people", {"agent": "build"})),
])
def test_a_linear_card_cut_in_its_event_never_shows_the_sidecars_english_summary(store, write, line):
    with read_transaction(db_uri=store.db_uri) as session:
        shown = inbox_new.new_line(session=session, work_item_id=store.item_id, row=FactoryEventRow(
            kind="ask.opened", source="mcp", session_id="s-build", work_item_id=store.item_id,
            data={"kind": "reaches_people", "summary": "Create the Linear sub-issues", "linear_write": write}))

    assert shown is not None
    assert (shown.code, shown.params.model_dump(exclude_defaults=True)) == line


def _proposal(store: Store, flow_agent: str) -> Proposal:
    return Proposal(flow_agent=flow_agent, work_item_id=store.item_id, start_line="Go on.", harness="claude_code",
                    working_folder="/tmp/repo")


@pytest.mark.parametrize(("handoff", "next_agent", "line"), [
    (None, "review", ("ask.next_agent", {"agent": "build", "other_agent": "review"})),
    ("next", "review", ("ask.next_agent", {"agent": "build", "other_agent": "review"})),
    ("final", None, ("ask.next_agent_final", {"agent": "build"})),
    ("ended", "review", ("ask.next_agent_ended", {"agent": "build", "other_agent": "review"})),
    ("ended", None, ("ask.next_agent_ended", {"agent": "build"})),
])
def test_a_hand_off_names_the_agent_done_and_the_next(store, handoff, next_agent, line):
    store.ask(kind="next_agent", summary="Review", proposal=_proposal(store, next_agent) if next_agent else None,
              handoff=Handoff(kind=handoff, flow_agent="build", report_written=True) if handoff else None)

    assert store.unread() == {store.item_id: line}


@pytest.mark.parametrize(("kind", "handoff", "next_agent"), [("next_agent", "next", "review"), ("sign_off", "sign_off", None)])
def test_a_gate_the_user_opens_from_the_window_marks_nothing(store, kind, handoff, next_agent):
    before = store.changed_seq()
    store.ask(kind=kind, source="window", summary="", proposal=_proposal(store, next_agent) if next_agent else None,
              handoff=Handoff(kind=handoff, flow_agent="build", report_written=True))

    assert store.unread() == {}
    assert store.changed_seq() == before


@pytest.mark.parametrize("sent_back", ["starts", "waits"])
def test_a_send_backs_redo_says_the_agent_revises(store, sent_back):
    """The person's Send back opens the redo from the window, and its line names the agent that revises, never
    "Plan is done. Plan is next."."""
    store.ask(kind="next_agent", source="window", summary="", proposal=_proposal(store, "start_work"),
              handoff=Handoff(kind="next", flow_agent="start_work", report_written=True, redo_of="plan-1",
                              sent_back=sent_back))

    assert store.unread() == {store.item_id: ("ask.next_agent_sent_back", {"agent": "start_work"})}


def test_the_start_boxs_own_proposal_marks_nothing(store):
    before = store.changed_seq()
    store.append(ev.AskOpened(
        **store.scope(session_id=None, harness=None), work_item_id=store.item_id, source="sidecar",
        data=ev.AskOpenedData(**Ask(ask_id="start-1", kind="next_agent", work_item_id=store.item_id, summary="Start work",
                                     proposal=_proposal(store, "start_work"), answerable_in=["inbox"]).model_dump()),
    ))

    assert store.unread() == {}
    assert store.changed_seq() == before


_WAIT_FOLDER = ClaudeTrustWaitFolder(
    kind=ClaudeTrustTargetKind.repository, target="parser", name="parser", folder="/work/parser", working=True,
    answerable=True,
)
#: An extra folder inside a repository's checkout, which only the agent's terminal answers, as the row shows it.
_INSIDE_FOLDER = ClaudeTrustWaitFolder(
    kind=ClaudeTrustTargetKind.extra_folder, target="/code/sync-app/docs", name="docs", folder="/code/sync-app/docs",
    working=False, answerable=False, inside="/code/sync-app", inside_name="Sync app",
)


@pytest.mark.parametrize(("event", "line"), [
    (lambda s: ev.SessionTrustPending(**s.scope(), source="sidecar"), ("trust_pending", {"agent": "build"})),
    (lambda s: ev.SessionTrustPending(**s.scope(), source="agent_view",
                                      data=ev.SessionTrustPendingData(prompt="workspace_trust")),
     ("trust_pending", {"agent": "build"})),
    (lambda s: ev.SessionTrustPending(**s.scope(), source="agent_view",
                                      data=ev.SessionTrustPendingData(prompt="first_run_setup")),
     ("setup_pending", {"agent": "build"})),
    # A Claude Code agent's line names the folder it waits to trust, and how many more it asks about.
    (lambda s: ev.SessionTrustPending(**s.scope(), source="agent_view", data=ev.SessionTrustPendingData(
        trust_folder=_WAIT_FOLDER, more_folders=0,
    )), ("trust_pending", {"agent": "build", "target": "parser"})),
    (lambda s: ev.SessionTrustPending(**s.scope(), source="agent_view", data=ev.SessionTrustPendingData(
        trust_folder=_WAIT_FOLDER, more_folders=3,
    )), ("trust_pending", {"agent": "build", "target": "parser", "count": 3})),
    # A folder the Project's trust question doesn't answer goes by its path, as on the agent's row, and one inside a
    # checkout names the repository it sits in.
    (lambda s: ev.SessionTrustPending(**s.scope(), source="agent_view", data=ev.SessionTrustPendingData(
        trust_folder=_INSIDE_FOLDER, more_folders=1,
    )), ("trust_pending", {"agent": "build", "target": "docs", "count": 1, "folder": "/code/sync-app/docs",
                           "inside": "Sync app"})),
    (lambda s: ev.SessionTrustPending(**s.scope(), source="agent_view", data=ev.SessionTrustPendingData(
        trust_folder=_WAIT_FOLDER.model_copy(update={"answerable": False}),
    )), ("trust_pending", {"agent": "build", "target": "parser", "folder": "/work/parser"})),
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


def _findings_page(store: Store) -> None:
    from cowork.factory import library

    library.write_page(
        db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id, session_id="s-build",
        flow_agent="build", harness="claude_code", work_item_id=store.item_id, kind="findings",
        title="Parser findings", markdown="# Parser findings\n\n**parser** handles empty input\n\nMore.",
    )


def test_a_findings_page_sets_new_finding_with_its_summary_line(store):
    _findings_page(store)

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


@pytest.mark.parametrize(("states", "line"), [
    # A fix push shows its run pending first.
    (["failing", "pending", "passing"], ("ci.passing_again", {"number": 812})),
    (["failing", "pending", "failing"], ("ci.failing", {"number": 812, "checks": ["lint"]})),
    (["pending", "passing"], None),
    (["passing", "pending", "passing"], None),
])
def test_ci_passing_compares_with_the_last_settled_state(store, states, line):
    *earlier, last = states
    for state in earlier:
        store.append(_pr(store, state=state, kind="ci"))
    mark_read_now(store)

    store.append(_pr(store, state=last, kind="ci"))

    assert store.unread() == ({store.item_id: line} if line else {})


@pytest.mark.parametrize(("reason", "line"), [
    ("stopped", ("mail.stopped", {"agent": "build", "count": 1})),
    ("loop_stopped", ("mail.loop_stopped", {"agent": "build", "other_agent": "review", "count": 3})),
    ("permission_class", ("mail.permission_class", {"agent": "build", "count": 1})),
])
def test_a_blocked_wake_names_its_reason(store, reason, line):
    _mail(store, reason=reason)

    assert store.unread() == {store.item_id: line}


def _session_of_build(store: Store, *, number: int) -> str:
    session_id = f"s-session-{number}"
    store.launch(session_id=session_id, flow_agent="sub_session", sub_session=SubSessionLink(
        parent_session_id="s-build", root_agent="build", numbers=(number,), may_write=False,
    ))
    return session_id


def test_a_sessions_line_carries_its_number(store):
    """A work item can have several sessions, so "Session needs you" wouldn't say which."""
    _session_of_build(store, number=1)
    store.ask(kind="question", session_id=_session_of_build(store, number=2), questions=[AskQuestion(text="Which suite?")])

    assert store.unread() == {store.item_id: ("ask.question", {"agent": "sub_session", "agent_number": 2})}


def test_a_cut_message_chain_names_the_session_that_sent_the_last_one(store):
    _mail(store, reason="loop_stopped", sender=_session_of_build(store, number=3))

    assert store.unread() == {store.item_id: ("mail.loop_stopped", {
        "agent": "build", "other_agent": "sub_session", "other_agent_number": 3, "count": 3,
    })}


def test_a_stopped_agent_counts_every_message_one_refresh_holds(store):
    with write_transaction(db_uri=store.db_uri) as session:
        row = session.get(FactorySessionRow, "s-build")
        row.projection = {**row.projection, "state": "stopped"}
        for mail_id in ("m-1", "m-2"):
            session.add(MailMessage(id=mail_id, user_id=OWNER, project_id=store.project_id, from_session="s-review",
                                    to_session="s-build", subject="s", body="b", kind="mail",
                                    created_at=datetime.now(UTC)))
        session.flush()
        refresh_mail(session=session, session_id="s-build", user_id=OWNER, project_id=store.project_id)

    assert store.unread() == {store.item_id: ("mail.stopped", {"agent": "build", "count": 2})}


def test_answered_notes_mark_the_writers_work_item(store):
    store.append(ev.TraySendChanged(**store.scope(), work_item_id=store.item_id, source="sidecar",
                                    data=ev.TraySendChangedData(send_id="t", page_id="p", state="typed", note_count=1)))
    assert store.unread() == {}
    store.append(ev.TraySendChanged(**store.scope(), work_item_id=store.item_id, source="sidecar",
                                    data=ev.TraySendChangedData(send_id="t", page_id="p", state="answered", note_count=1)))
    assert store.unread() == {store.item_id: ("notes_answered", {"agent": "build"})}


def test_a_wait_after_a_hand_off_keeps_the_hand_offs_line(store):
    store.hand_off()
    line = store.unread()
    assert line == {store.item_id: ("ask.next_agent", {"agent": "build", "other_agent": "review"})}
    before = store.changed_seq()

    # Claude Code's idle_prompt about a minute later, with Build's page out of view.
    store.append(ev.WaitingUser(**store.scope(), source="hook", data=ev.WaitingUserData(marked_new=True)))

    assert store.unread() == line
    assert store.changed_seq() == before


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
    # A StopFailure that ended a turn before the running one: the agent works on.
    lambda s: ev.Failed(**s.scope(), source="hook", data=ev.FailedData(reason="crashed", historical=True)),
])
def test_quiet_events_mark_nothing_and_move_nothing(store, event):
    before = store.changed_seq()
    store.append(event(store))

    assert store.unread() == {}
    assert store.changed_seq() == before


def _quiet_card(store: Store, *, kind: str, session_id: str = "s-build") -> None:
    # The quiet card kinds carry fields of their own; the rule reads only the kind.
    store.append(ev.AskOpened(
        **store.scope(session_id=session_id), work_item_id=store.item_id, source="sidecar",
        data=ev.AskOpenedData.model_construct(ask_id=f"quiet-{kind}", kind=kind, session_id=session_id,
                                              work_item_id=store.item_id, summary="card", answerable_in=["inbox"]),
    ))


@pytest.mark.parametrize(("kind", "session_id"), [
    ("rule_proposal", "s-build"), ("memory_change", "s-build"),
    # The coordinator's change card for the work item.
    ("work_item_change", "coordinator"),
])
def test_rule_outside_edit_and_change_cards_mark_nothing_and_move_nothing(store, kind, session_id):
    before = store.changed_seq()
    _quiet_card(store, kind=kind, session_id=session_id)

    assert store.unread() == {}
    assert store.changed_seq() == before


def test_an_ask_without_a_work_item_marks_no_row(store):
    before = store.changed_seq()
    store.append(ev.AskOpened(
        **store.scope(session_id="coordinator"), source="sidecar",
        data=ev.AskOpenedData(**Ask(ask_id="change", kind="permission", session_id="coordinator", harness="claude_code",
                                     summary="Change?", grant=Grant(type="command", command="ls"),
                                     answerable_in=["inbox"]).model_dump()),
    ))

    assert store.unread() == {}
    assert store.changed_seq() == before


def test_an_event_from_another_owner_marks_nothing(store):
    before = store.changed_seq()
    store.append(ev.Failed(**{**store.scope(), "user_id": "someone-else"}, work_item_id=store.item_id, source="hook",
                           data=ev.FailedData(reason="x")))

    assert store.unread() == {}
    assert store.changed_seq() == before


def test_an_older_mark_never_replaces_a_newer_one(store):
    seq = store.ask(grant=Grant(type="command", command="make deploy"))
    with write_transaction(db_uri=store.db_uri) as session:
        mark(session=session, user_id=OWNER, work_item_id=store.item_id, seq=seq - 1,
             line=NewLine(code="failed", params=NewLineParams(agent="build")))

    assert store.unread()[store.item_id][0] == "ask.permission.command"


def test_every_kind_the_rule_matches_passes_its_gate():
    # mark_new reads an event only when its kind is in INBOX_NEW_KINDS, so an arm without its entry never marks.
    matched = {
        pattern.value.value
        for case in ast.walk(ast.parse(inspect.getsource(inbox_new._event_line))) if isinstance(case, ast.match_case)
        for pattern in ast.walk(case.pattern) if isinstance(pattern, ast.MatchValue)
    }

    assert matched == INBOX_NEW_KINDS


def test_a_stored_line_this_build_cant_read_is_left_out_and_logged(store, caplog):
    store.ask(grant=Grant(type="command", command="make deploy"))
    renamed, extra = (
        create_work_item(db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id,
                         item=WorkItemCreate(title=title)).id
        for title in ("Renamed code", "Newer value")
    )
    # Rows a newer build could write before a downgrade: a code this build lacks, and a value it lacks.
    with write_transaction(db_uri=store.db_uri) as session:
        session.add(FactoryInboxReadState(user_id=OWNER, entry_key=renamed, marked_seq=1, unread_reason="ask.renamed"))
        session.add(FactoryInboxReadState(user_id=OWNER, entry_key=extra, marked_seq=1, unread_reason="failed",
                                          unread_params={"agent": "build", "reason": "crashed"}))

    with caplog.at_level(logging.WARNING, logger=inbox_new.__name__):
        assert store.unread() == {store.item_id: ("ask.permission.command", {"agent": "build", "target": "make deploy"})}

    [record] = [record for record in caplog.records if record.name == inbox_new.__name__]
    assert record.line_codes == ["ask.renamed", "failed"]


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


def test_a_reminder_on_a_work_item_that_closed_clears_with_no_mark(store):
    ten = datetime(2026, 12, 14, 10, tzinfo=UTC)
    set_snooze(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=store.item_id, until=ten + timedelta(hours=8))
    store.close()

    assert release_due_work_items(db_uri=store.db_uri, now=ten + timedelta(hours=8)) == [store.item_id]
    assert _snoozed_until(store) is None
    assert store.unread() == {}


@pytest.mark.parametrize("quiet", [
    _findings_page,
    lambda s: _quiet_card(s, kind="rule_proposal"),
    lambda s: _quiet_card(s, kind="memory_change"),
], ids=["findings_page", "rule_card", "outside_edit_card"])
def test_a_new_ask_brings_a_reminded_item_back_and_a_finding_or_a_quiet_card_does_not(store, quiet):
    set_snooze(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=store.item_id,
               until=datetime.now(UTC) + timedelta(hours=8))
    quiet(store)
    assert _snoozed_until(store) is not None

    store.ask(grant=Grant(type="command", command="make deploy"))

    assert _snoozed_until(store) is None
    assert store.unread()[store.item_id][0] == "ask.permission.command"


# --- The wait of an agent with no wait hook ---------------------------------------------------------------------

def _idle(store: Store, *, seconds: int, state: str = "idle") -> None:
    with write_transaction(db_uri=store.db_uri) as session:
        row = session.get(FactorySessionRow, "s-codex")
        since = datetime.now(UTC) - timedelta(seconds=seconds)
        row.projection = {**row.projection, "state": state, "state_since": since.isoformat()}


#: The harnesses with no wait hook: Codex on MindsHub, Codex on the user's sign-in, and Anton.
WAIT_HARNESSES = pytest.mark.parametrize("harness", ["codex_engine", "codex_tab", "anton"])


@WAIT_HARNESSES
def test_an_idle_agent_out_of_view_waits_after_a_minute(store, harness):
    store.launch(session_id="s-codex", flow_agent="start_work", harness=harness)
    _idle(store, seconds=30)
    assert emit_idle_waits(db_uri=store.db_uri) == 0
    assert store.unread() == {}

    _idle(store, seconds=61)
    assert emit_idle_waits(db_uri=store.db_uri) == 1

    assert store.unread() == {store.item_id: ("waiting", {"agent": "start_work"})}


@WAIT_HARNESSES
def test_an_idle_agent_waits_once_per_idle_stretch_and_only_out_of_view(store, harness):
    store.launch(session_id="s-codex", flow_agent="start_work", harness=harness)
    _idle(store, seconds=61)

    report_in_view(session_ids=["s-codex"])
    assert in_view(session_id="s-codex")
    assert emit_idle_waits(db_uri=store.db_uri) == 1
    assert emit_idle_waits(db_uri=store.db_uri) == 0
    assert store.unread() == {}


@WAIT_HARNESSES
def test_an_agent_that_works_between_idle_stretches_waits_again(store, harness):
    store.launch(session_id="s-codex", flow_agent="start_work", harness=harness)
    _idle(store, seconds=120)
    assert emit_idle_waits(db_uri=store.db_uri) == 1
    mark_read_now(store)

    _idle(store, seconds=90, state="working")
    assert emit_idle_waits(db_uri=store.db_uri) == 0
    _idle(store, seconds=61)
    assert emit_idle_waits(db_uri=store.db_uri) == 1

    assert store.unread() == {store.item_id: ("waiting", {"agent": "start_work"})}


def test_a_pass_over_an_agent_still_idle_appends_nothing(store, monkeypatch):
    store.launch(session_id="s-codex", flow_agent="start_work", harness="codex_tab")
    _idle(store, seconds=61)
    assert emit_idle_waits(db_uri=store.db_uri) == 1

    def appended(**_):
        raise AssertionError("the pass opened a write for a wait it already stored")

    monkeypatch.setattr(inbox_watch, "append_event", appended)
    assert emit_idle_waits(db_uri=store.db_uri) == 0


def test_an_idle_wait_after_a_hand_off_keeps_the_hand_offs_line(store):
    store.launch(session_id="s-codex", flow_agent="start_work", harness="codex_tab")
    store.hand_off(session_id="s-codex", flow_agent="start_work", harness="codex_tab")
    line = store.unread()
    assert line == {store.item_id: ("ask.next_agent", {"agent": "start_work", "other_agent": "review"})}

    _idle(store, seconds=61)
    assert emit_idle_waits(db_uri=store.db_uri) == 1

    assert store.unread() == line


# --- The summary line ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("markdown", "expected"), [
    ("# Title\n\n**parser** handles `empty` input\n", "parser handles empty input"),
    ("---\n## Heading\n- [see](https://x) the _log_\n", "see the log"),
    ("```\ncode\n```\n> quoted line", "quoted line"),
    ("# Only a heading\n", "The title"),
    ("`parse_user_input` returns None\n", "parse_user_input returns None"),
    ("snake_case names\n", "snake_case names"),
    ("a * b\n", "a * b"),
    ("#812 fixes the retry\n", "#812 fixes the retry"),
    ("word " * 800, ("word " * 40)[:PAGE_SUMMARY_MAX_CHARS - 1] + "…"),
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


def _until(delta: timedelta) -> str:
    """A reminder time ``delta`` from now, written with the Pacific offset the window sends."""
    return (datetime.now(UTC) + delta).astimezone(timezone(timedelta(hours=-8))).replace(microsecond=0).isoformat()


async def test_the_routes_open_report_and_snooze_with_the_proof(sidecar, store):
    store.ask(grant=Grant(type="command", command="make deploy"))
    item = f"/api/v1/factory/work-items/{store.item_id}"
    until = _until(timedelta(hours=8))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=sidecar), base_url="http://127.0.0.1:8769") as client:
        state = (await client.get("/api/v1/factory/state", headers=WINDOW)).json()
        assert [entry["unread_reason"] for entry in state["unread"]] == ["ask.permission.command"]
        assert (await client.post(f"{item}/read", headers=WINDOW, json={"through_seq": state["as_of_seq"]})).status_code == 204
        assert (await client.put("/api/v1/factory/inbox/in-view", headers=WINDOW,
                                 json={"session_ids": ["s-build"]})).status_code == 204
        snoozed = await client.put(f"{item}/snooze", headers=WINDOW, json={"until": until})
        assert snoozed.status_code == 200
        assert datetime.fromisoformat(snoozed.json()["snoozed_until"]) == datetime.fromisoformat(until)
        cleared = await client.put(f"{item}/snooze", headers=WINDOW, json={"until": None})
        assert cleared.json()["snoozed_until"] is None
        assert (await client.put("/api/v1/factory/work-items/unknown/snooze", headers=WINDOW,
                                 json={"until": None})).status_code == 404

    assert store.unread() == {}
    assert in_view(session_id="s-build")


async def test_the_snooze_route_refuses_a_closed_work_item_and_a_time_out_of_range(sidecar, store):
    item = f"/api/v1/factory/work-items/{store.item_id}/snooze"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=sidecar), base_url="http://127.0.0.1:8769") as client:
        async def snooze(until: str | None, headers: dict = WINDOW) -> httpx.Response:
            return await client.put(item, headers=headers, json={"until": until})

        for until in (_until(-timedelta(minutes=2)), _until(timedelta(days=366)), "9999-12-31T23:00:00-08:00"):
            refused = await snooze(until)
            assert (refused.status_code, refused.json()["detail"]) == (422, "until_out_of_range")
        assert _snoozed_until(store) is None
        # A window clock up to a minute behind still sets the reminder, which comes back at once.
        assert (await snooze(_until(-timedelta(seconds=30)))).status_code == 200
        assert (await snooze(_until(timedelta(days=364)))).status_code == 200

        store.close()
        # The window proof answers first, whatever the body.
        refused = await snooze(_until(-timedelta(minutes=2)), headers=BEARER)
        assert (refused.status_code, refused.headers["X-Cowork-Reason"]) == (403, "window_proof_required")
        refused = await snooze(_until(timedelta(hours=8)))
        assert (refused.status_code, refused.json()["detail"]) == (409, "work_item_closed")
        assert _snoozed_until(store) is not None
        cleared = await snooze(None)
        assert (cleared.status_code, cleared.json()["snoozed_until"]) == (200, None)
