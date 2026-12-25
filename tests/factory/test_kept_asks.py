"""Kept cards: an ask that a restart, a quit or the ten-minute limit cut off comes back in the Inbox as a
``kept_ask`` card, which offers Ask again, Answer or Dismiss.

The three keep points run here against a launched Claude Code agent and the hosted tab routes: the quitting exit
receipt (``hosted_tabs._project_exit``), the restore or resume relaunch (``relaunch._relaunch_in_transaction``) and
the deadline of a tool call (``ask_broker._apply_deadline``). The send of a card's line is in
test_kept_ask_sends.py.
"""

from datetime import UTC, datetime, timedelta
from typing import get_args
from uuid import uuid4

import pytest
from sqlmodel import select

from cowork.factory import events as ev
from cowork.factory import work_item_lifecycle as lifecycle
from cowork.factory.ask_broker import (
    finish_in_transaction, get_ask_broker, queues_inbox_answers, withdraw_for_session_event,
)
from cowork.factory.ask_records import (
    NONBLOCKING_ASK_KINDS, Ask, AskKind, AskOption, AskQuestion, DraftPr, Grant, KeptAsk, KeptDraftPr, KeptDraftPrHead,
    OpenAsk,
)
from cowork.factory.contract import FACTORY_SIGNED_IN_HEADER, HOSTED_TAB_EXIT_PATH, SESSION_END_PATH, KeptOnQuit
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.kept_asks import KEEPABLE_CLOSES, kept_ask_id, keep_in_transaction
from cowork.factory.lifecycle_contracts import Confirmation
from cowork.factory.mcp_questions import retry_ask_id
from cowork.factory.linear_contracts import LinearPart, LinearPartsCard, LinearTicketCard
from cowork.factory.models import AskRow, FactoryEventRow, FactorySendRecordRow, FactorySessionRow
from cowork.factory.records import read_interventions
from cowork.factory.schemas import AnswerHistoryQuery
from cowork.factory.session_state import WAITING_ASK_KINDS, SessionProjection
from cowork.factory.snapshot import read_answer_history, read_factory_state
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.kept_cards import kept_card
from tests.factory.test_hosted_tab_relaunch import (
    PID, Agent, exited, hook_scope, launched, relaunch, restorable, seq_headers, spawned, started, stop_now, worked,
)
from tests.factory.test_launch_go import DESKTOP, OWNER, START_HEADERS, Store, _client, store  # noqa: F401

PLAN = "# Plan\n\n1. Split the parser.\n2. Keep the cookie read."
QUESTION = AskQuestion(text="Which parser?", options=[AskOption(label="streaming"), AskOption(label="batch")])
DRAFT = DraftPr(repo="acme/alpha", head="work/retry", base="main", title="Retry the sync job", body="Retries it.",
                agent="build")
TICKET = LinearTicketCard(team="ENG", priority=2, title="Retry the sync job", description="Retries it.")
SUB_ISSUES = LinearPartsCard(team="ENG", priority=2, parent="ENG-12",
                             parts=[LinearPart(label="a", title="Retry the sync job", description="Part a of ENG-12.")])
#: Every close a look-back reads that the user's own action, an agent's own close or a newer ask wrote.
UNKEPT_CLOSES = (
    "Conversation ended", "Request canceled", "Superseded by a newer request", "Agent withdrew the question",
    "Agent withdrew the request", "work item dropped", "withdrawn at close",
)


@pytest.fixture(autouse=True)
def signed_in(monkeypatch):
    """The relaunch and answer routes act for the signed-in account."""
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)


def open_ask(*, store: Store, agent: Agent, kind: AskKind, source: str, hook_match: dict | None = None,
             ask_id: str | None = None, **fields) -> str:
    """Open one ask of the agent as its producer does, and return its id."""
    if ask_id is None:
        ask_id = f"{kind}-{uuid4().hex[:8]}"
    opened = get_ask_broker(db_uri=store.db_uri).open(
        ask=Ask(ask_id=ask_id, kind=kind, session_id=agent.session_id, work_item_id=store.work_item_id,
                harness="claude_code", summary=f"The {kind} ask", answerable_in=["inbox", "tab"], **fields),
        user_id=OWNER, project_id=store.project_id, source=source, launch_seq=agent.launch_seq, hook_match=hook_match,
    )
    assert opened is not None
    return ask_id


def hook_plan(*, store: Store, agent: Agent, subagent: bool = False) -> str:
    """A Claude Code agent's own ExitPlanMode, or a subagent's, as its hook opens it."""
    return open_ask(store=store, agent=agent, kind="plan_review", source="hook", plan=PLAN,
                    hook_match={"launch": agent.launch_seq, "agent": subagent})


def ask_user(*, store: Store, agent: Agent, **fields) -> str:
    """The agent's ``ask_user`` question, which waits ten minutes on the user."""
    return open_ask(store=store, agent=agent, kind="question", source="mcp", questions=[QUESTION],
                    expiry_effect="no_answer", expires_at=datetime.now(UTC) + timedelta(minutes=10), **fields)


def draft_pr_request(*, store: Store, agent: Agent) -> str:
    return open_ask(store=store, agent=agent, kind="reaches_people", source="mcp", draft_pr=DRAFT,
                    grant=Grant(type="mcp_tool", tool_name="mcp__cowork__pr_create_draft"),
                    expiry_effect="no_answer", expires_at=datetime.now(UTC) + timedelta(minutes=10))


def linear_request(*, store: Store, agent: Agent) -> str:
    return open_ask(store=store, agent=agent, kind="reaches_people", source="mcp", linear_write=TICKET,
                    grant=Grant(type="mcp_tool", tool_name="mcp__cowork__linear_issue_create"),
                    expiry_effect="no_answer", expires_at=datetime.now(UTC) + timedelta(minutes=10))


def close(*, store: Store, ask_id: str, reason: str) -> None:
    """Withdraw the ask with ``reason``, as its closer writes it: a hook, the MCP bridge, the lifecycle or a cut."""
    with write_transaction(db_uri=store.db_uri) as db:
        finish_in_transaction(session=db, row=db.get(AskRow, ask_id), state="withdrawn", source="sidecar",
                              reason=reason)


def row_of(*, store: Store, ask_id: str) -> AskRow:
    with read_transaction(db_uri=store.db_uri) as db:
        return db.get(AskRow, ask_id)


def kept_cards(*, store: Store, session_id: str) -> list[AskRow]:
    with read_transaction(db_uri=store.db_uri) as db:
        return list(db.exec(select(AskRow).where(AskRow.session_id == session_id, AskRow.kind == "kept_ask")
                            .order_by(AskRow.opened_seq)).all())


def kept_from(*, store: Store, session_id: str) -> dict[str, str]:
    """The original of each kept card of the agent, with the cut that kept it."""
    return {card.kept_from: card.kept["cut"] for card in kept_cards(store=store, session_id=session_id)}


def withdrawal_reasons(*, store: Store, ask_id: str) -> list[str]:
    return [event.data["reason"] for event in events_after(db_uri=store.db_uri, after=0)
            if event.kind == "ask.withdrawn" and event.data.get("ask_id") == ask_id]


async def quit_receipt(*, client, agent: Agent, hung_up_at: datetime | None, seq: int | None = None) -> None:
    """Desktop main's exit receipt for a quit, with the time it hung the process up."""
    posted = await client.post(HOSTED_TAB_EXIT_PATH.format(session_id=agent.session_id),
                               headers=seq_headers(seq=seq or agent.launch_seq), json={
        "quitting": True, "exit_code": None, "pid": PID,
        "hung_up_at": None if hung_up_at is None else hung_up_at.isoformat(),
    })
    assert posted.status_code == 204, posted.text


async def restored(*, client, store: Store, agent: Agent, intent: str = "restore", seq: int | None = None) -> int:
    """Relaunch the agent from its launch ``seq``, its first by default, and register its new process; the
    relaunch's seq."""
    response = await relaunch(client=client, session_id=agent.session_id, intent=intent, seq=seq or agent.launch_seq)
    assert response.status_code == 200, response.text
    seq = response.json()["launch_seq"]
    await spawned(client=client, agent=agent, seq=seq, pid=PID + 1)
    return seq


async def answer(client, ask_id: str, body: dict, headers: dict = START_HEADERS):
    return await client.post(f"/api/v1/factory/asks/{ask_id}/answer", headers=headers, json=body)


# The kind.


def test_kept_ask_never_waits():
    assert "kept_ask" in NONBLOCKING_ASK_KINDS and "kept_ask" not in WAITING_ASK_KINDS
    assert "kept_ask" in get_args(AskKind)


def test_only_a_kept_card_carries_kept():
    card = kept_card(original_id="cut-plan")
    with pytest.raises(ValueError):
        Ask.model_validate({**card.model_dump(), "kept": None})
    with pytest.raises(ValueError):
        Ask.model_validate({**card.model_dump(), "kind": "plan_review", "plan": "# Plan"})


async def test_a_kept_card_holds_no_agent_and_never_queues_inbox_answers(store):
    async with _client() as client:
        agent = await launched(client=client, store=store)
        with read_transaction(db_uri=store.db_uri) as db:
            before = SessionProjection.model_validate(db.get(FactorySessionRow, agent.session_id).projection)
        card = get_ask_broker(db_uri=store.db_uri).open(
            ask=kept_card(original_id="cut-plan", session_id=agent.session_id, work_item_id=store.work_item_id),
            user_id=OWNER, project_id=store.project_id, source="sidecar",
        )
        assert card is not None
    with read_transaction(db_uri=store.db_uri) as db:
        after = SessionProjection.model_validate(db.get(FactorySessionRow, agent.session_id).projection)
        assert queues_inbox_answers(row=db.get(AskRow, card.ask_id)) is False
    assert (after.blocking_asks, after.state) == ({}, before.state)


@pytest.mark.parametrize("original", ["plan", "questions", "draft_pr", "linear_write"])
async def test_kept_ask_wire_shape(store, original):
    """A kept card carries ``kept`` with exactly the contract's fields, and none of the original's own fields."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        ask_id = {
            "plan": lambda: hook_plan(store=store, agent=agent),
            "questions": lambda: ask_user(store=store, agent=agent),
            "draft_pr": lambda: draft_pr_request(store=store, agent=agent),
            "linear_write": lambda: linear_request(store=store, agent=agent),
        }[original]()
        get_ask_broker(db_uri=store.db_uri).recover()
        await restored(client=client, store=store, agent=agent)
    (served,) = [ask for ask in read_factory_state(db_uri=store.db_uri, owner_user_id=OWNER).open_asks
                 if ask.kind == "kept_ask"]
    wire = served.model_dump(mode="json")
    assert wire["plan"] is None and wire["questions"] == [] and not {"draft_pr", "linear_write"} & set(wire)
    kept = wire["kept"]
    assert (kept["kept_from"], kept["cut"], kept["shown"]["shows"]) == (ask_id, "restart", original)
    assert set(kept) <= set(KeptAsk.model_fields) and "send_hold" not in kept
    shown = {
        "plan": {"shows": "plan", "plan": PLAN, "plan_truncated": False},
        "questions": {"shows": "questions", "questions": [QUESTION.model_dump(mode="json")]},
        "draft_pr": {"shows": "draft_pr", "draft_pr": {"repo": DRAFT.repo, "head": DRAFT.head, "base": DRAFT.base,
                                                        "title": DRAFT.title}},
        "linear_write": {"shows": "linear_write", "linear_kind": "ticket", "summary": "The reaches_people ask"},
    }[original]
    assert kept["shown"] == shown
    assert kept["actions"] == (["answer", "ask_again", "dismiss"] if original == "questions" else ["ask_again", "dismiss"])
    assert (kept.get("answer_max_chars") is not None) is (original == "questions")
    assert served.answerable_in == ["inbox"] and served.session_id == agent.session_id
    OpenAsk.model_validate(wire)
    # The card's own opening event carries ``kept`` too, which no send has held back yet.
    (opened,) = [event for event in events_after(db_uri=store.db_uri, after=0)
                 if event.kind == "ask.opened" and event.data.get("ask_id") == served.ask_id]
    assert opened.data["kept"]["kept_from"] == ask_id and "send_hold" not in opened.data["kept"]


# The restart's keep: a crash, then the restore or resume.


async def test_an_open_claude_code_plan_survives_a_crash_and_restore_as_an_open_kept_card(store):
    async with _client() as client:
        agent = await launched(client=client, store=store)
        plan_id = hook_plan(store=store, agent=agent)
        # Cowork crashed: its next start points the plan to the tab, and the restore withdraws it.
        get_ask_broker(db_uri=store.db_uri).recover()
        restored_ = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
        assert restored_.status_code == 200, restored_.text
    cards = kept_cards(store=store, session_id=agent.session_id)
    assert len(cards) == 1, "the restore left no kept card for the cut-off plan"
    card, = cards
    assert (card.state, card.answerable_in, card.work_item_id) == ("open", ["inbox"], store.work_item_id)
    assert card.kept["kept_from"] == plan_id
    assert (card.kept["cut"], card.kept["actions"]) == ("restart", ["ask_again", "dismiss"])
    assert card.kept["shown"] == {"shows": "plan", "plan": PLAN, "plan_truncated": False}


async def test_a_question_cowork_restarted_on_comes_back_with_answer_after_the_restore(store):
    async with _client() as client:
        agent = await launched(client=client, store=store)
        question = ask_user(store=store, agent=agent)
        get_ask_broker(db_uri=store.db_uri).recover()
        assert withdrawal_reasons(store=store, ask_id=question) == ["Cowork restarted"]
        # Before the restore, the original is closed and no card exists yet.
        assert kept_cards(store=store, session_id=agent.session_id) == []
        seq = await restored(client=client, store=store, agent=agent)
    card, = kept_cards(store=store, session_id=agent.session_id)
    assert (card.kept_from, card.kept["cut"], card.kept["answer_may_have_reached"]) == (question, "restart", False)
    assert card.kept["actions"] == ["answer", "ask_again", "dismiss"] and card.kept["answer_max_chars"] > 15_000
    # A second restore of the same agent keeps nothing twice, and leaves the card open.
    async with _client() as client:
        await restored(client=client, store=store, agent=agent, seq=seq)
    assert [card.state for card in kept_cards(store=store, session_id=agent.session_id)] == ["open"]


async def test_a_sent_but_unconfirmed_answer_is_kept_without_answer(store):
    async with _client() as client:
        agent = await launched(client=client, store=store)
        question = ask_user(store=store, agent=agent)
        # The window sent an answer, and the agent never confirmed it before Cowork crashed.
        with write_transaction(db_uri=store.db_uri) as db:
            db.get(AskRow, question).sent_at = datetime.now(UTC)
        get_ask_broker(db_uri=store.db_uri).recover()
        await restored(client=client, store=store, agent=agent)
    card, = kept_cards(store=store, session_id=agent.session_id)
    assert (card.kept["answer_may_have_reached"], card.kept["actions"]) == (True, ["ask_again", "dismiss"])
    assert card.kept.get("answer_max_chars") is None


@pytest.mark.parametrize("unconfirmed", ["Answer source unconfirmed", "Answer delivery was not confirmed"])
async def test_an_unconfirmed_answers_close_keeps_the_card_without_answer(store, unconfirmed):
    """These closes mean an answer may have reached the agent, whatever the original's own Sent mark reads."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
    question = open_ask(store=store, agent=agent, kind="question", source="hook", questions=[QUESTION],
                        hook_match={"launch": agent.launch_seq})
    close(store=store, ask_id=question, reason=unconfirmed)
    with write_transaction(db_uri=store.db_uri) as db:
        card_id = keep_in_transaction(session=db, row=db.get(AskRow, question), cut="restart", reason=unconfirmed)
    card = row_of(store=store, ask_id=card_id)
    assert (card.kept["answer_may_have_reached"], card.kept["actions"]) == (True, ["ask_again", "dismiss"])


async def test_a_subagents_dialog_a_secret_and_a_page_question_are_never_kept(store):
    async with _client() as client:
        agent = await launched(client=client, store=store)
        hook_plan(store=store, agent=agent, subagent=True)
        ask_user(store=store, agent=agent, secret=True)
        open_ask(store=store, agent=agent, kind="question", source="sidecar", questions=[QUESTION], page_id="pg_1",
                 item_key="q1")
        get_ask_broker(db_uri=store.db_uri).recover()
        await restored(client=client, store=store, agent=agent)
    assert kept_cards(store=store, session_id=agent.session_id) == []


async def test_a_resume_after_a_nonzero_exit_keeps_what_the_dying_process_closed(store):
    async with _client() as client:
        agent = await launched(client=client, store=store)
        question = ask_user(store=store, agent=agent)
        # The process crashed: its MCP bridge went first, then its exit.
        close(store=store, ask_id=question, reason="Agent disconnected")
        await exited(client=client, agent=agent, quitting=False, exit_code=1)
        assert kept_cards(store=store, session_id=agent.session_id) == []
        await restored(client=client, store=store, agent=agent, intent="resume")
    assert kept_from(store=store, session_id=agent.session_id) == {question: "restart"}


async def test_an_exit_then_reopen_keeps_nothing(store):
    """/exit ends the conversation: the SessionEnd hook closes the plan as "Agent ended", the process exits 0, and
    Reopen starts the agent again on the user's word, which keeps nothing."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        plan_id = hook_plan(store=store, agent=agent)
        append_event(db_uri=store.db_uri, event=ev.SessionEnded(
            **hook_scope(store=store, agent=agent, work_item_id=store.work_item_id),
            data=ev.ReasonData(reason="prompt_input_exit"),
        ))
        assert row_of(store=store, ask_id=plan_id).state == "withdrawn"
        await exited(client=client, agent=agent, quitting=False, exit_code=0)
        await restored(client=client, store=store, agent=agent, intent="reopen")
    assert kept_cards(store=store, session_id=agent.session_id) == []


async def test_an_exit_then_reopen_keeps_nothing_though_cowork_closed_before_the_receipt(store):
    """Reopen follows the user's own /exit, so it keeps nothing, even when Cowork closed before the exit receipt
    came."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        question = ask_user(store=store, agent=agent)
        append_event(db_uri=store.db_uri, event=ev.SessionEnded(
            **hook_scope(store=store, agent=agent, work_item_id=store.work_item_id),
            data=ev.ReasonData(reason="prompt_input_exit"),
        ))
        assert withdrawal_reasons(store=store, ask_id=question) == ["Agent ended"]
        await restored(client=client, store=store, agent=agent, intent="reopen")
    assert kept_cards(store=store, session_id=agent.session_id) == []


async def test_a_close_before_the_last_turn_is_not_kept(store):
    """The user went on to a new turn after the question's call ended, so the restore keeps only what the crash cut
    off in the newest turn."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        earlier = ask_user(store=store, agent=agent)
        close(store=store, ask_id=earlier, reason="Agent disconnected")
        append_event(db_uri=store.db_uri, event=ev.TurnStarted(
            **hook_scope(store=store, agent=agent, work_item_id=store.work_item_id),
            data=ev.TurnStartedData(turn_index=2, opened_by="user"),
        ))
        plan_id = hook_plan(store=store, agent=agent)
        get_ask_broker(db_uri=store.db_uri).recover()
        await restored(client=client, store=store, agent=agent)
    assert kept_from(store=store, session_id=agent.session_id) == {plan_id: "restart"}


def restart_retry(*, store: Store, agent: Agent, original: str) -> str:
    """The bridge's restart retry of the ``ask_user`` call whose own ask ``original`` Cowork's restart withdrew. It
    asks again in the same turn under the retry's id, as ``mcp_questions.QuestionCalls.open`` does."""
    return ask_user(store=store, agent=agent, ask_id=retry_ask_id(call_id=original))


async def test_a_quit_and_restore_keep_nothing_for_a_question_whose_restart_retry_was_answered(store):
    """The sidecar alone restarted while the tab lived on, and the user answered the question that the bridge asked
    again. The restore's look-back still reads the original's "Cowork restarted" close, and keeps nothing for it."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        original = ask_user(store=store, agent=agent)
        get_ask_broker(db_uri=store.db_uri).recover()
        assert withdrawal_reasons(store=store, ask_id=original) == ["Cowork restarted"]
        retry = restart_retry(store=store, agent=agent, original=original)
        with write_transaction(db_uri=store.db_uri) as db:
            finish_in_transaction(session=db, row=db.get(AskRow, retry), state="answered", source="window",
                                  decision="streaming")
        await quit_receipt(client=client, agent=agent, hung_up_at=datetime.now(UTC) + timedelta(seconds=3))
        await restored(client=client, store=store, agent=agent)
    assert kept_from(store=store, session_id=agent.session_id) == {}


async def test_a_quit_and_restore_keep_only_the_open_restart_retry_of_a_question(store):
    """The quit keeps the retry that still waits, and the restore keeps no second card for the original."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        original = ask_user(store=store, agent=agent)
        get_ask_broker(db_uri=store.db_uri).recover()
        retry = restart_retry(store=store, agent=agent, original=original)
        await quit_receipt(client=client, agent=agent, hung_up_at=datetime.now(UTC) + timedelta(seconds=3))
        await restored(client=client, store=store, agent=agent)
    assert kept_from(store=store, session_id=agent.session_id) == {retry: "quit"}


async def test_only_the_deadline_keeps_an_expired_ask(store):
    async with _client() as client:
        agent = await launched(client=client, store=store)
    question = ask_user(store=store, agent=agent)
    with write_transaction(db_uri=store.db_uri) as db:
        row = db.get(AskRow, question)
        finish_in_transaction(session=db, row=row, state="expired", source="sidecar")
        assert keep_in_transaction(session=db, row=row, cut="restart", reason=None) is None
        assert keep_in_transaction(session=db, row=row, cut="quit", reason="Agent ended") is None
        assert keep_in_transaction(session=db, row=row, cut="timeout", reason=None) == kept_ask_id(question)


async def test_a_stop_then_quit_then_resume_keeps_nothing(store):
    """The user's Stop answers the dialog in the tab with Esc, which no keep point reads."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        plan_id = hook_plan(store=store, agent=agent)
        await stop_now(client=client, agent=agent)
        with write_transaction(db_uri=store.db_uri) as db:
            finish_in_transaction(session=db, row=db.get(AskRow, plan_id), state="answered_in_tab", source="hook")
        await quit_receipt(client=client, agent=agent, hung_up_at=datetime.now(UTC))
        await restored(client=client, store=store, agent=agent, intent="resume")
    assert kept_cards(store=store, session_id=agent.session_id) == []


async def test_a_stop_then_exit_then_resume_keeps_nothing(store):
    """After the user's Stop, /exit ends the conversation with exit code 0, so the Resume after it keeps nothing."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        question = ask_user(store=store, agent=agent)
        await stop_now(client=client, agent=agent)
        close(store=store, ask_id=question, reason="Agent ended")
        await exited(client=client, agent=agent, quitting=False, exit_code=0)
        await restored(client=client, store=store, agent=agent, intent="resume")
    assert kept_cards(store=store, session_id=agent.session_id) == []


async def test_the_sub_issues_card_is_never_kept(store):
    """Cowork opened the sub-issues' card ahead of the agent, which works on beside it, so no cut holds it."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        parts = open_ask(store=store, agent=agent, kind="reaches_people", source="sidecar", linear_write=SUB_ISSUES,
                         grant=Grant(type="mcp_tool", tool_name="mcp__cowork__linear_issue_create"))
        hung_up_at = datetime.now(UTC)
        close(store=store, ask_id=parts, reason="Agent ended")
        await quit_receipt(client=client, agent=agent, hung_up_at=hung_up_at)
    assert kept_cards(store=store, session_id=agent.session_id) == []


async def test_a_restore_with_kept_cards_writes_no_send_record_and_starts_no_turn(store):
    async with _client() as client:
        agent = await launched(client=client, store=store)
        hook_plan(store=store, agent=agent)
        ask_user(store=store, agent=agent)
        get_ask_broker(db_uri=store.db_uri).recover()
        seq = await restored(client=client, store=store, agent=agent)
    assert len(kept_cards(store=store, session_id=agent.session_id)) == 2
    with read_transaction(db_uri=store.db_uri) as db:
        assert db.exec(select(FactorySendRecordRow)).all() == []
        assert db.exec(select(FactoryEventRow).where(
            FactoryEventRow.session_id == agent.session_id, FactoryEventRow.seq > seq,
            FactoryEventRow.kind == "turn.started",
        )).all() == []


async def test_restorable_counts_what_a_quit_keeps(store):
    async with _client() as client:
        agent = await launched(client=client, store=store)
        hook_plan(store=store, agent=agent)
        ask_user(store=store, agent=agent)
        ask_user(store=store, agent=agent, secret=True)
        open_ask(store=store, agent=agent, kind="question", source="sidecar", questions=[QUESTION], page_id="pg_1",
                 item_key="q1")
        hook_plan(store=store, agent=agent, subagent=True)
        (listed,) = await restorable(client=client)
        assert listed["kept_on_quit"] == {"plans": 1, "questions": 1, "requests": 0}
        # An open kept card of the agent stays in the Inbox too, so the count includes it.
        get_ask_broker(db_uri=store.db_uri).open(
            ask=kept_card(original_id="cut-draft", session_id=agent.session_id, work_item_id=store.work_item_id,
                          original_kind="reaches_people", shown=KeptDraftPr(draft_pr=KeptDraftPrHead(
                              repo=DRAFT.repo, head=DRAFT.head, base=DRAFT.base, title=DRAFT.title))),
            user_id=OWNER, project_id=store.project_id, source="sidecar",
        )
        (listed,) = await restorable(client=client)
    assert KeptOnQuit.model_validate(listed["kept_on_quit"]) == KeptOnQuit(plans=1, questions=1, requests=1)


# The quit's keep: the receipt and what the dying process closed after the hang-up.


@pytest.mark.parametrize("closer", ["Agent ended", "Agent disconnected", "Hold lost", None],
                         ids=["session_end_first", "bridge_first", "hold_lost_first", "receipt_first"])
async def test_quit_keeps_in_each_closer_order(store, closer):
    async with _client() as client:
        agent = await launched(client=client, store=store)
        plan_id = hook_plan(store=store, agent=agent)
        question = ask_user(store=store, agent=agent)
        hung_up_at = datetime.now(UTC)
        if closer is not None:
            # The dying process's closes reach the sidecar before the receipt.
            close(store=store, ask_id=plan_id, reason=closer)
            close(store=store, ask_id=question, reason=closer)
        await quit_receipt(client=client, agent=agent, hung_up_at=hung_up_at)
        if closer is None:
            # The receipt withdrew both itself, and the closes that come after it find them closed.
            assert withdrawal_reasons(store=store, ask_id=plan_id) == ["Agent interrupted"]
    assert kept_from(store=store, session_id=agent.session_id) == {plan_id: "quit", question: "quit"}
    # The restore after the quit keeps nothing twice.
    async with _client() as client:
        await restored(client=client, store=store, agent=agent)
    assert len(kept_cards(store=store, session_id=agent.session_id)) == 2


async def test_quit_keeps_nothing_closed_before_hang_up(store):
    """The user's Esc before the quit: the tab answered the plan, and the MCP client canceled the draft PR call."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        plan_id = hook_plan(store=store, agent=agent)
        request = draft_pr_request(store=store, agent=agent)
        with write_transaction(db_uri=store.db_uri) as db:
            finish_in_transaction(session=db, row=db.get(AskRow, plan_id), state="answered_in_tab", source="hook")
        close(store=store, ask_id=request, reason="Request canceled")
        await quit_receipt(client=client, agent=agent, hung_up_at=datetime.now(UTC) + timedelta(seconds=4.5))
        assert kept_cards(store=store, session_id=agent.session_id) == []
        await restored(client=client, store=store, agent=agent)
    assert kept_cards(store=store, session_id=agent.session_id) == []


async def test_a_keepable_close_before_the_hang_up_waits_for_the_restore(store):
    """A question whose tool call disconnected before the quit is not the quit's to keep. The restore's look-back
    keeps it, as it keeps every cut close after the agent's last turn started that the turn's own end didn't
    follow."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        question = ask_user(store=store, agent=agent)
        close(store=store, ask_id=question, reason="Agent disconnected")
        await quit_receipt(client=client, agent=agent, hung_up_at=datetime.now(UTC) + timedelta(seconds=4.5))
        assert kept_cards(store=store, session_id=agent.session_id) == []
        await restored(client=client, store=store, agent=agent)
    assert kept_from(store=store, session_id=agent.session_id) == {question: "restart"}


async def test_only_the_keepable_closes_half_a_second_before_hang_up_open_a_card(store):
    async with _client() as client:
        agent = await launched(client=client, store=store)
        by_reason = {reason: ask_user(store=store, agent=agent) for reason in (*KEEPABLE_CLOSES, *UNKEPT_CLOSES)}
        answered_in_tab = ask_user(store=store, agent=agent)
        with write_transaction(db_uri=store.db_uri) as db:
            finish_in_transaction(session=db, row=db.get(AskRow, answered_in_tab), state="answered_in_tab",
                                  source="hook")
        for reason, ask_id in by_reason.items():
            close(store=store, ask_id=ask_id, reason=reason)
        await quit_receipt(client=client, agent=agent, hung_up_at=datetime.now(UTC) + timedelta(seconds=0.5))
    kept = kept_from(store=store, session_id=agent.session_id)
    assert set(kept) == {by_reason[reason] for reason in KEEPABLE_CLOSES}
    assert set(kept.values()) == {"quit"}


async def test_a_cancelled_request_is_never_kept_and_a_lost_hold_is(store):
    """The user's Esc cancels a draft PR or Linear call ("Request canceled"), and the bridge's exit loses its hold
    ("Hold lost"): only the second is kept."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        cancelled = [draft_pr_request(store=store, agent=agent), linear_request(store=store, agent=agent)]
        lost = [draft_pr_request(store=store, agent=agent), linear_request(store=store, agent=agent)]
        hung_up_at = datetime.now(UTC)
        for ask_id in cancelled:
            close(store=store, ask_id=ask_id, reason="Request canceled")
        for ask_id in lost:
            close(store=store, ask_id=ask_id, reason="Hold lost")
        await quit_receipt(client=client, agent=agent, hung_up_at=hung_up_at)
    assert set(kept_from(store=store, session_id=agent.session_id)) == set(lost)


@pytest.mark.parametrize("hung_up", ["none", "before_the_launch", "past_the_receipt"])
async def test_a_hang_up_time_outside_the_launch_and_the_receipt_keeps_only_the_receipts_withdrawals(store, hung_up):
    async with _client() as client:
        agent = await launched(client=client, store=store)
        ended = hook_plan(store=store, agent=agent)
        question = ask_user(store=store, agent=agent)
        close(store=store, ask_id=ended, reason="Agent ended")
        hung_up_at = {
            "none": None,
            "before_the_launch": datetime.now(UTC) - timedelta(days=1),
            "past_the_receipt": datetime.now(UTC) + timedelta(minutes=10),
        }[hung_up]
        await quit_receipt(client=client, agent=agent, hung_up_at=hung_up_at)
    # The receipt keeps what it withdrew itself, and its look-back reads no other close.
    assert kept_from(store=store, session_id=agent.session_id) == {question: "quit"}


async def test_exit_without_quitting_refuses_hung_up_at(store):
    async with _client() as client:
        agent = await launched(client=client, store=store)
        posted = await client.post(HOSTED_TAB_EXIT_PATH.format(session_id=agent.session_id),
                                   headers=seq_headers(seq=agent.launch_seq), json={
            "quitting": False, "exit_code": 0, "pid": PID, "hung_up_at": datetime.now(UTC).isoformat(),
        })
        assert posted.status_code == 422


# The deadline's keep.


async def test_the_deadline_keeps_a_question_a_draft_pr_and_a_linear_request(store):
    async with _client() as client:
        agent = await launched(client=client, store=store)
    originals = {
        "questions": ask_user(store=store, agent=agent),
        "draft_pr": draft_pr_request(store=store, agent=agent),
        "linear_write": linear_request(store=store, agent=agent),
    }
    broker = get_ask_broker(db_uri=store.db_uri)
    broker.settle_deadlines(ask_ids=list(originals.values()), now=datetime.now(UTC) + timedelta(minutes=11))
    for shows, ask_id in originals.items():
        assert row_of(store=store, ask_id=ask_id).state == "expired"
        card = row_of(store=store, ask_id=kept_ask_id(ask_id))
        assert (card.state, card.kept["cut"], card.kept["shown"]["shows"]) == ("open", "timeout", shows)
    # The snapshot shows each kept card in place of its expired original.
    state = read_factory_state(db_uri=store.db_uri, owner_user_id=OWNER)
    assert state.recent_expired_asks == []
    assert {ask.kept.kept_from for ask in state.open_asks if ask.kind == "kept_ask"} == set(originals.values())


# Which closes a kept card, and which leave it.


async def restored_with_kept_plan(*, client, store: Store) -> tuple[Agent, int, str]:
    """An agent whose plan a crash cut off, restored with the plan's kept card open; its relaunch's seq and the
    card's id."""
    agent = await launched(client=client, store=store)
    hook_plan(store=store, agent=agent)
    get_ask_broker(db_uri=store.db_uri).recover()
    seq = await restored(client=client, store=store, agent=agent)
    started(store=store, agent=agent, work_item_id=store.work_item_id)
    card, = kept_cards(store=store, session_id=agent.session_id)
    return agent, seq, card.ask_id


async def test_end_agent_closes_a_kept_card(store):
    async with _client() as client:
        agent, _, card = await restored_with_kept_plan(client=client, store=store)
        ended = await client.post(SESSION_END_PATH.format(session_id=agent.session_id), headers=DESKTOP)
        assert ended.status_code == 204, ended.text
    assert (row_of(store=store, ask_id=card).state, withdrawal_reasons(store=store, ask_id=card)) == (
        "withdrawn", ["Agent ended"])


async def test_the_close_of_its_work_item_ending_the_agent_closes_a_kept_card(store):
    async with _client() as client:
        agent, _, card = await restored_with_kept_plan(client=client, store=store)
    with write_transaction(db_uri=store.db_uri) as db:
        end = ev.SessionEnded(**hook_scope(store=store, agent=agent, work_item_id=store.work_item_id) | {
            "source": "launcher"}, data=ev.ReasonData(reason=ev.CLOSE_END_REASON))
        assert card in withdraw_for_session_event(session=db, event=end)
    assert row_of(store=store, ask_id=card).state == "withdrawn"


async def test_an_exit_that_leaves_the_agent_done_closes_a_kept_card(store):
    async with _client() as client:
        agent, seq, card = await restored_with_kept_plan(client=client, store=store)
        worked(store=store, agent=agent, turns=1, work_item_id=store.work_item_id)
        await exited(client=client, agent=agent, quitting=False, exit_code=0, seq=seq, pid=PID + 1)
    assert withdrawal_reasons(store=store, ask_id=card) == ["Agent ended"]


async def test_a_nonzero_exit_keeps_a_kept_card(store):
    async with _client() as client:
        agent, seq, card = await restored_with_kept_plan(client=client, store=store)
        await exited(client=client, agent=agent, quitting=False, exit_code=1, seq=seq, pid=PID + 1)
    assert row_of(store=store, ask_id=card).state == "open"


async def test_a_trust_steps_exit_keeps_a_kept_card(store):
    """A Codex trust step's exit ends a process that ran no agent, so it leaves the agent's cards alone."""
    async with _client() as client:
        agent, _, card = await restored_with_kept_plan(client=client, store=store)
    with write_transaction(db_uri=store.db_uri) as db:
        end = ev.SessionEnded(**hook_scope(store=store, agent=agent, work_item_id=store.work_item_id) | {
            "source": "launcher"}, data=ev.ReasonData(reason="process_exit"))
        assert card not in withdraw_for_session_event(session=db, event=end, keeps_sign_off=True)
    assert row_of(store=store, ask_id=card).state == "open"


async def test_a_drop_closes_a_kept_card(store):
    async with _client() as client:
        agent, _, card = await restored_with_kept_plan(client=client, store=store)
    check = lifecycle.transition(db_uri=store.db_uri, owner=OWNER, ids=[store.work_item_id], action="drop",
                                 choice=Confirmation())
    if check.needs_confirm:
        lifecycle.transition(db_uri=store.db_uri, owner=OWNER, ids=[store.work_item_id], action="drop",
                             choice=Confirmation(confirm=True, confirmation_token=check.confirmation_token))
    assert withdrawal_reasons(store=store, ask_id=card) == ["work item dropped"]


async def test_a_new_plan_closes_an_unsent_kept_plan_and_a_new_question_leaves_a_kept_question(store):
    async with _client() as client:
        agent = await launched(client=client, store=store)
        hook_plan(store=store, agent=agent)
        ask_user(store=store, agent=agent)
        get_ask_broker(db_uri=store.db_uri).recover()
        seq = await restored(client=client, store=store, agent=agent)
    plan_card, question_card = kept_cards(store=store, session_id=agent.session_id)
    relaunched = Agent(session_id=agent.session_id, launch_seq=seq, conversation=agent.conversation)
    ask_user(store=store, agent=relaunched)
    assert row_of(store=store, ask_id=question_card.ask_id).state == "open"
    hook_plan(store=store, agent=relaunched)
    assert withdrawal_reasons(store=store, ask_id=plan_card.ask_id) == ["Superseded by a newer request"]


async def test_a_sent_kept_plan_outlives_a_new_plan(store):
    async with _client() as client:
        agent, seq, card = await restored_with_kept_plan(client=client, store=store)
    with write_transaction(db_uri=store.db_uri) as db:
        sent = db.get(AskRow, card)
        sent.sent_at, sent.decision = datetime.now(UTC), "ask_again"
    hook_plan(store=store, agent=Agent(session_id=agent.session_id, launch_seq=seq, conversation=agent.conversation))
    assert row_of(store=store, ask_id=card).state == "open"


async def restored_with_kept_draft_pr(*, client, store: Store) -> tuple[Agent, str]:
    """An agent whose draft PR request a crash cut off, relaunched with the request's kept card open. It returns the
    relaunched agent and the card's id."""
    agent = await launched(client=client, store=store)
    draft_pr_request(store=store, agent=agent)
    get_ask_broker(db_uri=store.db_uri).recover()
    seq = await restored(client=client, store=store, agent=agent)
    card, = kept_cards(store=store, session_id=agent.session_id)
    assert card.kept["shown"]["shows"] == "draft_pr"
    return Agent(session_id=agent.session_id, launch_seq=seq, conversation=agent.conversation), card.ask_id


async def test_only_a_new_draft_pr_request_closes_an_unsent_kept_draft_pr_request(store):
    async with _client() as client:
        relaunched, card = await restored_with_kept_draft_pr(client=client, store=store)
    # A Linear request is a reaches_people ask with no draft PR, and a plan replaces only a kept plan.
    linear_request(store=store, agent=relaunched)
    hook_plan(store=store, agent=relaunched)
    assert row_of(store=store, ask_id=card).state == "open"
    draft_pr_request(store=store, agent=relaunched)
    assert withdrawal_reasons(store=store, ask_id=card) == ["Superseded by a newer request"]


async def test_a_sent_kept_draft_pr_request_outlives_a_new_one(store):
    async with _client() as client:
        relaunched, card = await restored_with_kept_draft_pr(client=client, store=store)
    with write_transaction(db_uri=store.db_uri) as db:
        sent = db.get(AskRow, card)
        sent.sent_at, sent.decision = datetime.now(UTC), "ask_again"
    draft_pr_request(store=store, agent=relaunched)
    assert row_of(store=store, ask_id=card).state == "open"


# Dismiss.


async def test_kept_dismiss(store, monkeypatch):
    async with _client() as client:
        agent, _, card = await restored_with_kept_plan(client=client, store=store)
        signed_out = {key: value for key, value in START_HEADERS.items() if key != FACTORY_SIGNED_IN_HEADER}
        assert (await answer(client, card, {"decision": "dismiss"}, headers=signed_out)).status_code == 401
        monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "another-account")
        assert (await answer(client, card, {"decision": "dismiss"})).status_code == 404
        monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
        assert (await answer(client, card, {"decision": "plan_accepted"})).status_code == 422
        dismissed = await answer(client, card, {"decision": "dismiss"})
        assert (dismissed.status_code, dismissed.json()["state"]) == (200, "answered")
        again = await answer(client, card, {"decision": "dismiss"})
        assert again.status_code == 409
    row = row_of(store=store, ask_id=card)
    assert (row.state, row.decision, row.answered_in) == ("answered", "dismiss", "inbox")
    # Dismiss reaches no agent, so it is no intervention, and History lists the card with its decision.
    assert [record.kind for record in read_interventions(db_uri=store.db_uri, session_id=agent.session_id)] == []
    history = read_answer_history(db_uri=store.db_uri, owner_user_id=OWNER,
                                  query=AnswerHistoryQuery(session_id=agent.session_id))
    assert [(ask.ask_id, ask.decision) for ask in history.asks if ask.kind == "kept_ask"] == [(card, "dismiss")]
    # The original the card kept is left out of History.
    assert [ask.kind for ask in history.asks] == ["kept_ask"]


async def test_a_dismiss_after_ask_again_answers_withdrawn_through_the_route(store):
    """Ask again queued the card's line before the Dismiss, so the route closes the card withdrawn, and its receipt
    reads ``withdrawn``."""
    async with _client() as client:
        _, _, card = await restored_with_kept_plan(client=client, store=store)
        with write_transaction(db_uri=store.db_uri) as db:
            sent = db.get(AskRow, card)
            sent.sent_at, sent.decision = datetime.now(UTC), "ask_again"
        dismissed = await answer(client, card, {"decision": "dismiss"})
        assert (dismissed.status_code, dismissed.json()["state"]) == (200, "withdrawn"), dismissed.text
    assert (row_of(store=store, ask_id=card).state, withdrawal_reasons(store=store, ask_id=card)) == (
        "withdrawn", ["Dismissed"])


@pytest.mark.parametrize("body", [{"decision": "ask_again"}, {"decision": "answer"},
                                  {"answers": [{"index": 0, "values": ["streaming"]}]},
                                  {"decision": "dismiss", "by_auto": True}])
async def test_kept_answer_route_refuses_typed_decisions(store, body):
    async with _client() as client:
        _, _, card = await restored_with_kept_plan(client=client, store=store)
        refused = await answer(client, card, body)
        assert (refused.status_code, refused.json()) == (422, {"detail": "Invalid answer for this ask"})
    assert row_of(store=store, ask_id=card).state == "open"
