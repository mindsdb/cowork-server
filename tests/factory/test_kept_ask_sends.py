"""A kept card's Ask again and Answer: desktop main's ``kept_ask`` send record claims the card in its create, the
sidecar builds the line it types, and the record's moves settle the card."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from cowork.factory.ask_broker import finish_in_transaction, get_ask_broker
from cowork.factory.ask_records import Ask, AskOption, AskQuestion, KeptAsk, KeptQuestions
from cowork.factory.contract import LINEAR_CREATE_TOOL, LINEAR_UPDATE_TOOL
from cowork.factory.kept_asks import answer_max_chars, keep_in_transaction, kept_line
from cowork.factory.models import AskRow, FactorySessionRow
from cowork.factory.records import read_interventions
from cowork.factory.records_delete import delete_all_records
from cowork.factory.send_record_contracts import (
    KEPT_DRAFT_PR_ASK_AGAIN_LINE, KEPT_LINE_PREFIX, KEPT_LINEAR_ASK_AGAIN_LINE, KEPT_PLAN_ASK_AGAIN_LINE,
    KEPT_QUESTION_ANSWER_LINE, KEPT_QUESTION_ASK_AGAIN_LINE, SEND_RECORD_TEXT_MAX_CHARS, KeptAnswerLine, KeptAskAgain,
    SendRecordWrite,
)
from cowork.factory.session_state import SessionProjection
from cowork.factory.snapshot import read_factory_state
from cowork.factory.tray import queue_outcome
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.kept_cards import kept_card
from tests.factory.test_send_records import (  # noqa: F401 - store and writer are fixtures
    OTHER_RECORD,
    _closed,
    _put,
    _queued,
    _record,
    _spans,
    _start_read,
    _typed_writer,
    _written,
    store,
    writer,
)
from tests.factory.tray_setup import OWNER, PROJECT, WRITER, hook, ready_writer, recorded_writer, set_state

QUESTIONS = [
    AskQuestion(text="Which parser?", options=[AskOption(label="streaming"), AskOption(label="batch")]),
    AskQuestion(text="Which parts?", options=[AskOption(label="parser"), AskOption(label="fixture")],
                multi_select=True),
]
TYPED = "Use the batch API behind a flag."


def plan_card(*, store, user_id: str = OWNER) -> str:
    """A kept plan card of the writer, which offers Ask again and Dismiss."""
    opened = get_ask_broker(db_uri=store.db_uri).open(
        ask=kept_card(original_id=f"cut-{uuid4().hex[:8]}", session_id=WRITER, work_item_id="wi_12"),
        user_id=user_id, project_id=PROJECT, source="sidecar",
    )
    assert opened is not None
    return opened.ask_id


def question_card(*, store, seq: int, questions: list[AskQuestion] = QUESTIONS) -> str:
    """The writer's ``ask_user`` question, cut off by a restart and kept, which offers Answer too."""
    original = f"question-{uuid4().hex[:8]}"
    get_ask_broker(db_uri=store.db_uri).open(
        ask=Ask(ask_id=original, kind="question", session_id=WRITER, work_item_id="wi_12", harness="claude_code",
                summary="Which parser?", answerable_in=["inbox", "tab"], questions=questions,
                expiry_effect="no_answer", expires_at=datetime.now(UTC) + timedelta(minutes=10)),
        user_id=OWNER, project_id=PROJECT, source="mcp", launch_seq=seq,
    )
    with write_transaction(db_uri=store.db_uri) as db:
        row = db.get(AskRow, original)
        finish_in_transaction(session=db, row=row, state="withdrawn", source="sidecar", reason="Cowork restarted")
        card = keep_in_transaction(session=db, row=row, cut="restart", reason="Cowork restarted")
    assert card is not None
    return card


def kept_write(*, ask_id: str, answers: list[dict] | None = None, **fields) -> dict:
    """Desktop main's queued write of a kept card's click: Ask again, or Answer with ``answers``."""
    kept = {"decision": "ask_again"} if answers is None else {"decision": "answer", "answers": answers}
    return {"state": "queued", "session_id": WRITER, "box": "kept_ask", "ask_id": ask_id, "kept": kept, **fields}


def card(*, store, ask_id: str) -> AskRow:
    with read_transaction(db_uri=store.db_uri) as db:
        return db.get(AskRow, ask_id)


def set_projection(*, store, **fields) -> None:
    """Change fields of the writer's Agents row, as its events would."""
    with write_transaction(db_uri=store.db_uri) as db:
        row = db.get(FactorySessionRow, WRITER)
        row.projection = SessionProjection.model_validate(row.projection).model_copy(update=fields).model_dump(
            mode="json")
        db.add(row)


def dismiss(*, store, ask_id: str) -> Ask:
    return get_ask_broker(db_uri=store.db_uri).answer(ask_id=ask_id, body={"decision": "dismiss"},
                                                      owner_for_mcp=lambda: OWNER)


# The claim.


def test_kept_claim_writes_record_and_marks_sent_in_one_write(*, store, library_api, writer):
    plan = plan_card(store=store)
    sent = _put(client=library_api, body=kept_write(ask_id=plan))
    assert sent.status_code == 200, sent.text
    assert (sent.json()["delivered"], sent.json()["record"]["text"]) == ("to_type", KEPT_PLAN_ASK_AGAIN_LINE)
    record = _record(store=store)
    assert (record.box, record.ask_id, record.text) == ("kept_ask", plan, KEPT_PLAN_ASK_AGAIN_LINE)
    claimed = card(store=store, ask_id=plan)
    assert (claimed.state, claimed.decision, claimed.answer_chars) == ("open", "ask_again", None)
    assert claimed.sent_at is not None
    # A second click, on a record of its own, finds the card Sent.
    again = _put(client=library_api, body=kept_write(ask_id=plan), record_id=OTHER_RECORD)
    assert (again.status_code, again.json()["detail"]) == (409, "send_record_closed")
    assert _record(store=store, record_id=OTHER_RECORD) is None
    # A later queued write of the record names the same card.
    other = plan_card(store=store)
    moved = _put(client=library_api, body=kept_write(ask_id=other))
    assert (moved.status_code, moved.json()["detail"]) == (422, "invalid_argument")
    assert card(store=store, ask_id=other).sent_at is None


@pytest.mark.parametrize("body", [
    # The sidecar builds the line, so a kept write carries no text, and names its card and its click.
    {"text": "Show me the plan."},
    {"ask_id": None},
    {"kept": None},
    {"box": "dock", "text": "Show me the plan."},
])
def test_a_kept_write_carries_its_card_and_click_and_no_text(*, store, library_api, writer, body):
    plan = plan_card(store=store)
    refused = _put(client=library_api, body={**kept_write(ask_id=plan), **body})
    assert refused.status_code == 422
    assert _record(store=store) is None and card(store=store, ask_id=plan).sent_at is None


def test_a_kept_click_rides_only_on_a_queued_kept_write():
    for body in (
        {**_queued(box="dock"), "kept": {"decision": "ask_again"}},
        {**_written(box="kept_ask"), "kept": {"decision": "ask_again"}},
    ):
        with pytest.raises(ValueError):
            SendRecordWrite.model_validate(body)


def test_kept_claim_refuses_other_owner_and_offered_actions(*, store, library_api, writer):
    theirs = plan_card(store=store, user_id="another-account")
    refused = _put(client=library_api, body=kept_write(ask_id=theirs))
    assert (refused.status_code, refused.json()["detail"]) == (409, "send_record_closed")
    assert card(store=store, ask_id=theirs).sent_at is None
    # A plan card offers no Answer.
    plan = plan_card(store=store)
    refused = _put(client=library_api, body=kept_write(ask_id=plan, answers=[{"index": 0, "text": TYPED}]))
    assert (refused.status_code, refused.json()["detail"]) == (409, "send_record_closed")
    assert _record(store=store) is None


def test_the_claim_checks_an_answer_as_the_window_does(*, store, library_api, writer):
    """The window checks an answer against the card's questions before it sends: each row here is one the window
    refuses too, so only a bug reaches the sidecar's check."""
    closed = [AskQuestion(text="Which parser?", options=[AskOption(label="streaming"), AskOption(label="batch")],
                          is_other=False)]
    question = question_card(store=store, seq=writer, questions=[*QUESTIONS, *closed])
    room = KeptAsk.model_validate(card(store=store, ask_id=question).kept).answer_max_chars
    for answers in (
        # An index out of range, and a label not among the options.
        [{"index": 3, "values": ["streaming"]}],
        [{"index": 0, "values": ["neither"]}],
        # Both or neither of values and text.
        [{"index": 0, "values": ["streaming"], "text": TYPED}],
        [{"index": 0}],
        # A second value on a single-select question, and the same question twice.
        [{"index": 0, "values": ["streaming", "batch"]}],
        [{"index": 0, "values": ["streaming"]}, {"index": 0, "values": ["batch"]}],
        # Text on a question that takes its options only, and text one code point past the bound.
        [{"index": 2, "text": TYPED}],
        [{"index": 0, "text": "🦉" * (room + 1)}],
    ):
        refused = _put(client=library_api, body=kept_write(ask_id=question, answers=answers))
        assert (refused.status_code, refused.json()["detail"]) == (422, "invalid_argument"), answers
    assert _record(store=store) is None and card(store=store, ask_id=question).sent_at is None
    # Text at the bound, in code points, fits.
    sent = _put(client=library_api, body=kept_write(ask_id=question, answers=[{"index": 0, "text": "🦉" * room}]))
    assert sent.status_code == 200, sent.text
    assert card(store=store, ask_id=question).answer_chars == room


def test_an_answer_claims_the_card_with_its_typed_length_only(*, store, library_api, writer):
    question = question_card(store=store, seq=writer)
    answers = [{"index": 0, "text": TYPED}, {"index": 1, "values": ["parser", "fixture"]}]
    sent = _put(client=library_api, body=kept_write(ask_id=question, answers=answers))
    assert sent.status_code == 200, sent.text
    claimed = card(store=store, ask_id=question)
    original_opened_at = KeptAsk.model_validate(claimed.kept).original_opened_at.astimezone()
    clock = f"{original_opened_at.hour % 12 or 12}:{original_opened_at.minute:02d} "
    assert sent.json()["record"]["text"].startswith(f"Cowork: your question from {clock}")
    assert sent.json()["record"]["text"].endswith(
        f"was cut off. The user's answer: Question 1: {TYPED}; Question 2: parser, fixture")
    assert (claimed.decision, claimed.answer_chars) == ("answer", len(TYPED))


# The record's moves.


@pytest.mark.parametrize("path", ["live", "start_read"])
def test_kept_written_closes_card_answered_and_drops_text(*, store, library_api, path):
    capability = _typed_writer(store=store)
    question = question_card(store=store, seq=capability.scope.launch_seq, questions=QUESTIONS[:1])
    sent = _put(client=library_api, body=kept_write(ask_id=question, answers=[{"index": 0, "text": TYPED}]))
    assert sent.json()["delivered"] == "to_type"
    line = sent.json()["record"]["text"]
    entered = datetime.now(UTC)
    if path == "live":
        assert _put(client=library_api, body=_written(entered_at=entered, box="kept_ask")).status_code == 200
        hook(capability=capability, kind="UserPromptSubmit", prompt=line, prompt_id="p-1",
             received_at=entered + timedelta(seconds=1))
    else:
        # Cowork's Enter typed the line, and desktop main's written write never landed: the prompt marked it.
        hook(capability=capability, kind="UserPromptSubmit", prompt=line, prompt_id="p-1", received_at=entered)
        assert _record(store=store).typed_at == entered
        assert _start_read(client=library_api)["records"] == []
    stored = _record(store=store)
    assert (stored.state, stored.text) == ("written", None)
    answered = card(store=store, ask_id=question)
    assert (answered.state, answered.decision, answered.answered_in) == ("answered", "answer", "inbox")
    assert answered.answer_chars == len(TYPED)
    # The line is Cowork's words, so the prompt marks no typed span of the user's.
    assert _spans(store=store, prompt_id="p-1") == []


@pytest.mark.parametrize(("state", "reason"), [
    ("tab_gone", None), ("removed", "removed_by_user"), ("removed", "restarted"), ("removed", "switched_accounts"),
    ("removed", "not_delivered"),
])
def test_kept_returned_clears_sent(*, store, library_api, writer, state, reason):
    plan = plan_card(store=store)
    set_state(db_uri=store.db_uri, state="needs_you")
    assert _put(client=library_api, body=kept_write(ask_id=plan)).json()["delivered"] == "queued"
    # While the line waits, the card names the hold that keeps it back.
    (served,) = [ask for ask in read_factory_state(db_uri=store.db_uri, owner_user_id=OWNER).open_asks
                 if ask.ask_id == plan]
    assert served.kept.send_hold == "needs_you"
    assert _put(client=library_api, body=_closed(state=state, reason=reason, box="kept_ask")).status_code == 200
    returned = card(store=store, ask_id=plan)
    assert (returned.state, returned.sent_at, returned.decision) == ("open", None, None)
    assert _record(store=store).text is None
    # The card takes a new click.
    set_state(db_uri=store.db_uri, state="idle")
    again = _put(client=library_api, body=kept_write(ask_id=plan), record_id=OTHER_RECORD)
    assert again.json()["delivered"] == "to_type"


def test_a_records_delete_clears_the_cards_sent_mark(*, store, library_api, writer):
    plan = plan_card(store=store)
    set_state(db_uri=store.db_uri, state="needs_you")
    _put(client=library_api, body=kept_write(ask_id=plan))
    delete_all_records(db_uri=store.db_uri, user_id=OWNER)
    assert card(store=store, ask_id=plan).sent_at is None


@pytest.mark.parametrize("closer", ["dismiss", "drop"])
def test_a_card_closed_after_the_click_refuses_the_records_next_queued_write(*, store, library_api, writer, closer):
    """The line waits behind a hold when the card closes: its next release check closes the record, unsent."""
    plan = plan_card(store=store)
    set_state(db_uri=store.db_uri, state="interrupted")
    held = _put(client=library_api, body=kept_write(ask_id=plan))
    assert (held.json()["delivered"], held.json()["record"]["reason"]) == ("queued", "stopped")
    if closer == "dismiss":
        assert dismiss(store=store, ask_id=plan).state == "withdrawn"
    else:
        with write_transaction(db_uri=store.db_uri) as db:
            finish_in_transaction(session=db, row=db.get(AskRow, plan), state="withdrawn", source="sidecar",
                                  reason="work item dropped")
    # The release check after the restored agent's first hook.
    set_projection(store=store, seen_hook=True)
    refused = _put(client=library_api, body=kept_write(ask_id=plan))
    assert (refused.status_code, refused.json()["detail"]) == (409, "send_record_closed")
    record = _record(store=store)
    assert (record.state, record.text) == ("removed", None)
    assert card(store=store, ask_id=plan).state == "withdrawn"


def test_dismiss_before_the_click_refuses_the_click(*, store, library_api, writer):
    plan = plan_card(store=store)
    assert dismiss(store=store, ask_id=plan).state == "answered"
    refused = _put(client=library_api, body=kept_write(ask_id=plan))
    assert (refused.status_code, refused.json()["detail"]) == (409, "send_record_closed")
    assert _record(store=store) is None


def test_dismiss_while_the_line_types_leaves_the_card_dismissed(*, store, library_api, writer):
    plan = plan_card(store=store)
    assert _put(client=library_api, body=kept_write(ask_id=plan)).json()["delivered"] == "to_type"
    dismissed = dismiss(store=store, ask_id=plan)
    assert dismissed.state == "withdrawn"
    assert _put(client=library_api, body=_written(box="kept_ask")).status_code == 200
    assert (_record(store=store).state, card(store=store, ask_id=plan).state) == ("written", "withdrawn")


def test_an_asked_again_card_counts_as_an_answer_and_a_dismissed_one_does_not(*, store, library_api):
    recorded_writer(db_uri=store.db_uri)
    asked = plan_card(store=store)
    _put(client=library_api, body=kept_write(ask_id=asked))
    _put(client=library_api, body=_written(box="kept_ask"))
    dismiss(store=store, ask_id=plan_card(store=store))
    assert [record.kind for record in read_interventions(db_uri=store.db_uri, session_id=WRITER)] == ["answer"]


# The Interrupted exception.


def test_queue_outcome_kept_box_passes_interrupted_after_hook():
    typed = queue_outcome(answer="stopped", send_now=False, box="kept_ask", interrupted_after_hook=True)
    assert (typed.delivered, typed.writer_state) == ("to_type", "idle")
    for held in (
        queue_outcome(answer="stopped", send_now=False, box="dock", interrupted_after_hook=True),
        queue_outcome(answer="stopped", send_now=False, box="kept_ask", interrupted_after_hook=False),
        queue_outcome(answer="stopped", send_now=False),
    ):
        assert (held.delivered, held.reason) == ("queued", "stopped")
    # A dialog still holds it.
    assert queue_outcome(answer="needs_you", send_now=False, box="kept_ask", interrupted_after_hook=True).delivered == (
        "queued")


@pytest.mark.parametrize(("harness", "signal", "delivered"), [
    ("claude_code", {"seen_hook": True}, "to_type"),
    ("claude_code", {}, "queued"),
    # Codex reports its start through telemetry, not a hook.
    ("codex_tab", {"telemetry_started": True}, "to_type"),
    ("codex_tab", {}, "queued"),
    # A dialog of the restored agent still holds the line.
    ("claude_code", {"seen_hook": True, "blocking_asks": {1: {"ask_id": "ask-1", "from_agent_list": False}}},
     "queued"),
])
def test_a_kept_line_types_into_an_interrupted_agent_once_its_first_signal_came(
    *, store, library_api, harness, signal, delivered,
):
    ready_writer(db_uri=store.db_uri, state="interrupted", harness=harness)
    set_projection(store=store, **signal)
    plan = plan_card(store=store)
    assert _put(client=library_api, body=kept_write(ask_id=plan)).json()["delivered"] == delivered
    # No other box types into an Interrupted agent.
    assert _put(client=library_api, body=_queued(box="dock"), record_id=OTHER_RECORD).json()["delivered"] == "queued"


# The lines.


def test_kept_lines():
    assert KEPT_LINE_PREFIX == "Cowork: "
    assert KEPT_PLAN_ASK_AGAIN_LINE == (
        "Cowork: the approval of your plan was cut off, and the user asked to see it again."
        " Show your current plan for approval again."
    )
    assert KEPT_QUESTION_ASK_AGAIN_LINE == (
        "Cowork: your question from {time} was cut off before the user answered, and the user asked to see it again."
        " Ask it again."
    )
    assert KEPT_QUESTION_ANSWER_LINE == "Cowork: your question from {time} was cut off. The user's answer: {answer}"
    assert KEPT_DRAFT_PR_ASK_AGAIN_LINE == (
        "Cowork: your draft PR request from {time} was cut off before the user allowed it. If its branch and commit"
        " are still the ones to publish, call pr_create_draft again so the user can allow it."
    )
    assert KEPT_LINEAR_ASK_AGAIN_LINE == (
        "Cowork: your Linear request from {time} was cut off before the user allowed it. If it is still the one to"
        " send, call {tool} again so the user can allow it."
    )
    zone = datetime.now().astimezone().tzinfo
    now = datetime(2026, 12, 16, 15, 30, tzinfo=zone)
    questions = KeptQuestions(questions=QUESTIONS)
    room = answer_max_chars(questions=QUESTIONS)

    def kept(*, opened_at: datetime, shown=questions) -> KeptAsk:
        return KeptAsk(kept_from="q", original_kind="question", original_opened_at=opened_at, cut="restart",
                       shown=shown, actions=["answer", "ask_again", "dismiss"], answer_max_chars=room)

    today = kept(opened_at=datetime(2026, 12, 16, 9, 5, tzinfo=zone))
    earlier = kept(opened_at=datetime(2026, 12, 15, 14, 4, tzinfo=zone))
    assert kept_line(kept=today, line=KeptAskAgain(decision="ask_again"), now=now) == (
        KEPT_QUESTION_ASK_AGAIN_LINE.format(time="9:05 AM"))
    assert kept_line(kept=earlier, line=KeptAskAgain(decision="ask_again"), now=now) == (
        KEPT_QUESTION_ASK_AGAIN_LINE.format(time="Dec 15, 2:04 PM"))
    midnight = kept(opened_at=datetime(2026, 12, 16, 0, 1, tzinfo=zone))
    assert kept_line(kept=midnight, line=KeptAskAgain(decision="ask_again"), now=now).startswith(
        "Cowork: your question from 12:01 AM ")
    both = KeptAnswerLine(decision="answer", answers=[{"index": 1, "values": ["parser", "fixture"]},
                                                      {"index": 0, "values": ["batch"]}])
    assert kept_line(kept=today, line=both, now=now) == KEPT_QUESTION_ANSWER_LINE.format(
        time="9:05 AM", answer="Question 1: batch; Question 2: parser, fixture")
    # An unanswered question is left out.
    second = KeptAnswerLine(decision="answer", answers=[{"index": 1, "text": TYPED}])
    assert kept_line(kept=today, line=second, now=now).endswith(f"The user's answer: Question 2: {TYPED}")
    one = kept(opened_at=today.original_opened_at, shown=KeptQuestions(questions=QUESTIONS[:1]))
    assert kept_line(kept=one, line=KeptAnswerLine(decision="answer", answers=[{"index": 0, "text": TYPED}]),
                     now=now) == KEPT_QUESTION_ANSWER_LINE.format(time="9:05 AM", answer=TYPED)
    for line in (KEPT_PLAN_ASK_AGAIN_LINE, KEPT_QUESTION_ASK_AGAIN_LINE, KEPT_QUESTION_ANSWER_LINE,
                 KEPT_DRAFT_PR_ASK_AGAIN_LINE, KEPT_LINEAR_ASK_AGAIN_LINE):
        assert line.startswith(KEPT_LINE_PREFIX) and line[0] not in "/!"
    assert (LINEAR_CREATE_TOOL, LINEAR_UPDATE_TOOL) == ("linear_issue_create", "linear_issue_update")


def test_any_answer_within_answer_max_chars_fits_the_record():
    """The longest line any choice of options gives, with typed text at the bound, fits the record's bound, and one
    code point more is refused."""
    many = [AskQuestion(text=f"Question {n}", options=[AskOption(label=f"option {n}-{m}" * 3) for m in range(4)],
                        multi_select=True) for n in range(4)]
    room = answer_max_chars(questions=many)
    kept = KeptAsk(kept_from="q", original_kind="question", original_opened_at=datetime(2026, 9, 30, 12, 59, tzinfo=UTC),
                   cut="restart", shown=KeptQuestions(questions=many), actions=["answer", "ask_again", "dismiss"],
                   answer_max_chars=room)
    answers = [{"index": n, "values": [option.label for option in question.options]}
               for n, question in enumerate(many[:-1])]
    answers.append({"index": len(many) - 1, "text": "x" * room})
    line = kept_line(kept=kept, line=KeptAnswerLine(decision="answer", answers=answers),
                     now=datetime(2026, 12, 16, tzinfo=UTC))
    assert len(line) <= SEND_RECORD_TEXT_MAX_CHARS
    answers[-1] = {"index": len(many) - 1, "text": "x" * (room + 1)}
    from cowork.factory.kept_asks import KeptAnswerInvalid

    with pytest.raises(KeptAnswerInvalid):
        kept_line(kept=kept, line=KeptAnswerLine(decision="answer", answers=answers),
                  now=datetime(2026, 12, 16, tzinfo=UTC))
