import threading

import pytest
from pydantic import ValidationError

from cowork.coding.questions import (
    PendingQuestion,
    QuestionBroker,
    QuestionResponse,
    pending_from_engine,
    unavailable_answers,
)

from tests.support.waits import HANG_SECONDS


PARAMS = {"questions": [{"id": "layout", "header": "Layout", "question": "Which layout?", "isOther": True,
    "options": [{"label": "Compact", "description": "Keep it simple"}, {"label": "Spacious", "description": "More room"}]}]}


def start(broker, opened):
    result = []
    thread = threading.Thread(target=lambda: result.append(broker.request("task", PARAMS)))
    thread.start()
    assert opened.wait(timeout=HANG_SECONDS)
    return thread, result


def test_answer_is_explicit_validated_and_not_an_approval():
    pending, opened = [], threading.Event()
    broker = QuestionBroker(lambda _, item: (pending.append(item), opened.set()), lambda *_: None)
    thread, result = start(broker, opened)
    assert thread.is_alive()
    with pytest.raises(ValueError, match="each question"):
        broker.resolve("task", pending[0].id, QuestionResponse(answers={}))
    with pytest.raises(KeyError):
        broker.resolve("wrong-task", pending[0].id, QuestionResponse(answers={"layout": ["Compact"]}))
    broker.resolve("task", pending[0].id, QuestionResponse(answers={"layout": ["My own layout"]}))
    thread.join(1)
    assert result == [{"answers": {"layout": {"answers": ["My own layout"]}}}]
    with pytest.raises(KeyError):
        broker.resolve("task", pending[0].id, QuestionResponse(answers={"layout": ["Compact"]}))


def test_only_the_open_questions_own_id_is_waiting_until_it_closes():
    pending, opened = [], threading.Event()
    broker = QuestionBroker(lambda _, item: (pending.append(item), opened.set()), lambda *_: None)
    assert not broker.is_waiting(session_id="task", question_id="none-yet")
    thread, result = start(broker, opened)
    assert broker.is_waiting(session_id="task", question_id=pending[0].id)
    assert not broker.is_waiting(session_id="task", question_id="another-question")
    assert not broker.is_waiting(session_id="other-task", question_id=pending[0].id)
    broker.resolve("task", pending[0].id, QuestionResponse(answers={"layout": ["Compact"]}))
    thread.join(1)
    assert result == [{"answers": {"layout": {"answers": ["Compact"]}}}]
    assert not broker.is_waiting(session_id="task", question_id=pending[0].id)


@pytest.mark.parametrize("timeout", [0.01, 60])
def test_timeout_and_cancel_release_the_reader_without_an_answer(timeout):
    opened, closed = threading.Event(), []
    broker = QuestionBroker(lambda *_: opened.set(), lambda *args: closed.append(args), timeout=timeout)
    thread, result = start(broker, opened)
    if timeout == 60:
        broker.cancel_session("task")
    thread.join(1)
    assert not thread.is_alive()
    assert result == [{"answers": {}}]
    # Only the broker's own timer says the question expired.
    (_, _, response, expired), = closed
    assert (response, expired) == (None, timeout == 0.01)


def test_failed_persistence_does_not_deliver_answer():
    opened, pending = threading.Event(), []
    def fail(*_):
        raise OSError("store unavailable")
    broker = QuestionBroker(lambda _, item: (pending.append(item), opened.set()), fail)
    thread, result = start(broker, opened)
    with pytest.raises(OSError):
        broker.resolve("task", pending[0].id, QuestionResponse(answers={"layout": ["Compact"]}))
    thread.join(1)
    assert result == [{"answers": {}}]


def test_duplicate_questions_and_empty_answers_are_rejected():
    with pytest.raises(ValidationError):
        PendingQuestion(questions=PARAMS["questions"] * 2)
    with pytest.raises(ValidationError):
        QuestionResponse(answers={"layout": ["  "]})
    pending = PendingQuestion(questions=[{**PARAMS["questions"][0], "isOther": False}])
    with pytest.raises(ValueError, match="offered"):
        QuestionResponse(answers={"layout": ["Unknown"]}).validate_for(pending)


def test_concurrent_request_cannot_replace_pending_question():
    opened = threading.Event()
    broker = QuestionBroker(lambda *_: opened.set(), lambda *_: None)
    thread, result = start(broker, opened)
    assert broker.request("task", PARAMS) == {"answers": {}}
    broker.cancel_session("task")
    thread.join(1)
    assert result == [{"answers": {}}]


def test_peer_withdrawal_marks_question_unanswerable_before_cleanup():
    opened, responses = [], []
    withdrawn = threading.Event()
    broker = QuestionBroker(lambda _, item: opened.append(item), lambda _, _item, response, _expired: responses.append(response))
    handle = broker.begin_request("task", PARAMS, withdrawn=withdrawn)
    withdrawn.set()
    with pytest.raises(KeyError, match="no longer waiting"):
        broker.resolve("task", opened[0].id, QuestionResponse(answers={"layout": ["Compact"]}))
    handle.withdraw()
    assert handle.future.result(timeout=1) == {"answers": {}}
    assert responses == [None]


def test_only_the_originating_question_can_be_abandoned():
    opened, closed = [], []
    broker = QuestionBroker(lambda _, question: opened.append(question), lambda *args: closed.append(args))
    first = broker.begin_request("task", PARAMS)
    assert not first.future.done()
    first.withdraw()
    assert first.future.result(timeout=1) == {"answers": {}}
    second = broker.begin_request("task", PARAMS)
    first.abandon()
    first.withdraw()
    assert not second.future.done()
    with pytest.raises(KeyError):
        broker.resolve("task", opened[0].id, QuestionResponse(answers={"layout": ["Compact"]}))
    broker.resolve("task", opened[1].id, QuestionResponse(answers={"layout": ["Compact"]}))
    assert second.future.result(timeout=1) == {"answers": {"layout": {"answers": ["Compact"]}}}
    assert [entry[1] for entry in closed] == opened
    assert [entry[3] for entry in closed] == [False, False]


def test_secret_question_accepts_private_text_instead_of_an_offered_label():
    pending = PendingQuestion(questions=[{**PARAMS["questions"][0], "isOther": False, "isSecret": True}])
    QuestionResponse(answers={"layout": ["private response"]}).validate_for(pending)


def test_an_oversized_question_is_shown_as_far_as_it_fits():
    question = {
        "id": "layout", "header": "H" * 300, "question": "Q" * 9_000,
        "options": [{"label": f"Option {index}", "description": "D" * 5_000} for index in range(20)],
    }
    others = [{"id": f"extra-{index}", "question": "Also?"} for index in range(4)]

    pending = pending_from_engine({"questions": [question, *others]})

    assert [item.id for item in pending.questions] == ["layout", "extra-0", "extra-1"]
    first = pending.questions[0]
    assert len(first.header) == 256 and first.header.endswith("…")
    assert len(first.question) == 8_000
    assert len(first.options) == 12
    assert len(first.options[0].description) == 4_000


def test_a_question_whose_identifier_cannot_be_kept_is_refused():
    # The agent matches answers by identifier, so one is never shortened.
    with pytest.raises(ValidationError):
        pending_from_engine({"questions": [{"id": "x" * 129, "question": "Which?"}]})
    with pytest.raises(ValueError):
        pending_from_engine({"questions": "not a list"})


def test_an_oversized_question_reaches_the_person_through_the_broker():
    pending, opened = [], threading.Event()
    broker = QuestionBroker(lambda _, item: (pending.append(item), opened.set()), lambda *_: None)
    params = {"questions": [{**PARAMS["questions"][0], "question": "Q" * 9_000}] * 1}
    result = []
    thread = threading.Thread(target=lambda: result.append(broker.request("task", params)))
    thread.start()
    assert opened.wait(timeout=HANG_SECONDS)
    broker.resolve("task", pending[0].id, QuestionResponse(answers={"layout": ["Compact"]}))
    thread.join(1)
    assert result == [{"answers": {"layout": {"answers": ["Compact"]}}}]


def test_unanswerable_questions_get_a_note_for_each():
    params = {"questions": [{"id": "a"}, {"id": "b"}, "malformed"]}

    assert unavailable_answers(params, "Nobody is here") == {
        "answers": {"a": {"answers": ["Nobody is here"]}, "b": {"answers": ["Nobody is here"]}},
    }
    assert unavailable_answers(None, "x") == {"answers": {}}


def test_full_length_option_labels_are_returned_unchanged():
    labels = ["x" * 511 + suffix for suffix in ("A", "B")]
    pending = pending_from_engine({"questions": [{
        "id": "layout", "question": "Which?", "isOther": False, "options": [{"label": label} for label in labels],
    }]})
    response = QuestionResponse(answers={"layout": [labels[1]]})
    response.validate_for(pending)
    assert response.engine_payload() == {"answers": {"layout": {"answers": [labels[1]]}}}
