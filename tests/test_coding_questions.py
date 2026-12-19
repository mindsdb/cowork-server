import threading

import pytest
from pydantic import ValidationError

from cowork.coding.questions import PendingQuestion, QuestionBroker, QuestionResponse


PARAMS = {"questions": [{"id": "layout", "header": "Layout", "question": "Which layout?", "isOther": True,
    "options": [{"label": "Compact", "description": "Keep it simple"}, {"label": "Spacious", "description": "More room"}]}]}


def start(broker, opened):
    result = []
    thread = threading.Thread(target=lambda: result.append(broker.request("task", PARAMS)))
    thread.start()
    assert opened.wait(1)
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
