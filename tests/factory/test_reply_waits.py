"""An agent that ends its turn on a question in its reply waits on the person for the answer."""

from datetime import UTC, datetime, timedelta

import pytest

from cowork.coding.redaction import MAX_SANITIZED_STRING_CHARS
from cowork.factory import events
from cowork.factory.anton_capture import capture_frame
from cowork.factory.event_stream import append_event
from cowork.factory.inbox_watch import emit_idle_waits
from cowork.factory.models import FactorySendRecordRow, FactorySessionRow
from cowork.factory.reply_waits import QUESTION_MAX_CHARS, ReplyQuestion, last_question
from cowork.factory.search import _work_items
from cowork.factory.snapshot import read_factory_state
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_inbox_new as inbox
from tests.factory.test_inbox_new import OWNER

store = inbox.store
AGENT = "s-asks"
#: A Build agent's last words, as its turn ended with no ask open.
QUESTION = "Do you approve both boards, with the writing row moved under In progress? If not, tell me what to change."
REPLY = f"The boards are drawn, and both checks pass.\n\n{QUESTION}"


@pytest.mark.parametrize(("reply", "question"), [
    (REPLY, QUESTION),
    ("Which one should I build first?", "Which one should I build first?"),
    ("どちらにしますか？", "どちらにしますか？"),
    ("Should I push?\n\n```sh\ngit push\n```", "Should I push?"),
    (None, None),
    ("", None),
    ("All 42 tests pass.", None),
    ("Why did it fail? The port was taken.\n\nI fixed it.", None),
    ("The page is https://example.com/a?b=1", None),
    ("I changed it to `user?.name`.", None),
    ("Done:\n\n```ts\nconst a = b ? 1 : 2\n```", None),
    ("The ticket says:\n\n> Should it wait?", None),
])
def test_the_question_a_reply_ends_on(reply, question):
    assert last_question(reply) == (None if question is None else ReplyQuestion(text=question))


def test_a_long_question_keeps_its_end_and_says_that_it_was_cut():
    found = last_question("x" * QUESTION_MAX_CHARS + " Is that right?")
    assert found.cut and len(found.text) == QUESTION_MAX_CHARS and found.text.endswith("Is that right?")


def test_a_question_holds_no_secret():
    assert "hunter2hunter2" not in last_question("Should I keep password=hunter2hunter2 in the file?").text


def _turn(store, *, reply=REPLY, index=1, harness="claude_code", source="hook", ended=True, question=True, **data):
    fields = {"user_id": OWNER, "project_id": store.project_id, "session_id": AGENT, "work_item_id": store.item_id,
              "harness": harness, "source": source}
    append_event(db_uri=store.db_uri, event=events.TurnStarted(
        **fields, source_event_id=f"start-{index}", data=events.TurnStartedData(turn_index=index, opened_by="user")))
    if ended:
        append_event(db_uri=store.db_uri, event=events.TurnEnded(
            **fields, source_event_id=f"end-{index}", data=events.TurnEndedData(
                turn_index=index, reason="stop", reply=reply, question=last_question(reply) if question else None, **data)))


def _sat_idle(store, *, seconds=61):
    with write_transaction(db_uri=store.db_uri) as db:
        row = db.get(FactorySessionRow, AGENT)
        # As the projection stores it: the wait's id is made from this text.
        since = (datetime.now(UTC) - timedelta(seconds=seconds)).isoformat().replace("+00:00", "Z")
        row.projection = {**row.projection, "state_since": since}


def _wait(store):
    state = read_factory_state(db_uri=store.db_uri, owner_user_id=OWNER)
    return next(row for row in state.sessions if row.session_id == AGENT).reply_wait


def _searched(store):
    with read_transaction(db_uri=store.db_uri) as db:
        hits = _work_items(session=db, owner=OWNER, audience=None, needle="")
    return {hit.id: hit.needs_you for hit in hits}[store.item_id]


@pytest.mark.parametrize(("harness", "source"), [
    ("claude_code", "hook"), ("codex_tab", "hook"), ("codex_engine", "engine"), ("anton", "anton_stream"),
])
def test_an_agent_that_asks_in_its_reply_waits_after_a_minute(store, harness, source):
    store.launch(session_id=AGENT, flow_agent="build", harness=harness)
    _turn(store, harness=harness, source=source)
    _sat_idle(store, seconds=30)
    assert emit_idle_waits(db_uri=store.db_uri) == 0
    assert _wait(store) is None and not _searched(store)

    _sat_idle(store)
    assert emit_idle_waits(db_uri=store.db_uri) == 1
    wait = _wait(store)
    assert (wait.question, wait.cut, wait.turn_index) == (QUESTION, False, 1)
    assert _searched(store)
    assert emit_idle_waits(db_uri=store.db_uri) == 0

    # The reply starts the agent's next turn.
    _turn(store, harness=harness, source=source, index=2, ended=False)
    assert _wait(store) is None and not _searched(store)


def test_claude_codes_wait_from_the_watch_marks_nothing_new(store):
    store.launch(session_id=AGENT, flow_agent="build", harness="claude_code")
    _turn(store)
    _sat_idle(store)
    assert emit_idle_waits(db_uri=store.db_uri) == 1
    assert store.unread() == {}


def test_a_claude_code_agent_that_asked_nothing_gets_no_wait(store):
    store.launch(session_id=AGENT, flow_agent="build", harness="claude_code")
    _turn(store, reply="All 42 tests pass.")
    _sat_idle(store)
    assert emit_idle_waits(db_uri=store.db_uri) == 0
    assert _wait(store) is None


def _asked_and_waited(store):
    store.launch(session_id=AGENT, flow_agent="build", harness="claude_code")
    _turn(store)
    _sat_idle(store)
    assert emit_idle_waits(db_uri=store.db_uri) == 1
    assert _wait(store) is not None


def _text_on_its_way(store):
    now = datetime.now(UTC)
    with write_transaction(db_uri=store.db_uri) as db:
        db.add(FactorySendRecordRow(
            record_id="rec_reply", owner_user_id=OWNER, project_id=store.project_id, session_id=AGENT, agent_name="Build",
            harness="claude_code", box="chat_view", state="queued", text="Yes", created_at=now, updated_at=now,
            launch_seq=db.get(FactorySessionRow, AGENT).projection["launch_seq"],
        ))


def _wakeup_due(store):
    with write_transaction(db_uri=store.db_uri) as db:
        row = db.get(FactorySessionRow, AGENT)
        row.projection = {**row.projection, "pending_wakeups": 1}


@pytest.mark.parametrize("hides", [_text_on_its_way, _wakeup_due], ids=["reply_sent", "wakeup"])
def test_what_already_moves_the_agent_on_hides_the_wait(store, hides):
    _asked_and_waited(store)
    hides(store)
    assert _wait(store) is None and not _searched(store)


def test_an_open_ask_takes_the_place_of_the_wait(store):
    _asked_and_waited(store)
    store.ask(session_id=AGENT)
    assert _wait(store) is None and _searched(store)


def test_a_closed_work_item_shows_no_wait(store):
    _asked_and_waited(store)
    store.close()
    assert _wait(store) is None and not _searched(store)


def test_an_open_hand_off_takes_the_place_of_the_wait(store):
    _asked_and_waited(store)
    store.hand_off(session_id=AGENT, flow_agent="build", harness="claude_code")
    # The hand-off is the person's to answer, so the work item still needs them.
    assert _wait(store) is None and _searched(store)


def test_an_anton_reply_gives_its_question_outside_a_tray_turn_too():
    response = {"id": "r", "created_at": 0, "model": "m", "status": "completed", "output": [
        {"id": "o", "type": "message", "role": "assistant", "status": "completed",
         "content": [{"type": "output_text", "text": REPLY, "annotations": []}]}]}
    ended = capture_frame(event_type="response.completed", data={"response": response})
    assert (ended.reply, ended.question) == (None, ReplyQuestion(text=QUESTION))


def test_a_question_past_the_stored_replys_bound_is_kept():
    data = events.TurnEndedData(turn_index=1, reason="stop", reply="x" * MAX_SANITIZED_STRING_CHARS + "\n\n" + QUESTION,
                                question=last_question("x" * MAX_SANITIZED_STRING_CHARS + "\n\n" + QUESTION))
    assert data.question == ReplyQuestion(text=QUESTION)
