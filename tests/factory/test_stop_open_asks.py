"""Stop through the desktop routes, with open asks whose lifetimes can overlap."""

from datetime import UTC, datetime

import pytest

from cowork.factory import events
from cowork.factory.event_stream import append_event
from cowork.factory.kept_asks import kept_card_opened
from cowork.factory.mcp_questions import QuestionInput, QuestionRequest, question_calls
from cowork.factory.models import FactorySessionRow
from cowork.factory.session_launches import active_launch, launch_scope
from cowork.factory.write_path import write_transaction
from tests.factory.test_stop_commands import agent, desktop, observe  # noqa: F401 (fixture)
from tests.factory.test_wrap_up import _ask, _end, _phase, _ready, _row, _stop, _stopped


def _open_sign_off(*, uri: str, scope: dict) -> None:
    """The sign-off opens before the turn ends, so a second ask can still hold a tool in this turn."""
    append_event(db_uri=uri, event=events.AskOpened(**scope, source="mcp", data=events.AskOpenedData(
        ask_id="draft", kind="sign_off", summary="Ready for review?", answerable_in=["inbox", "tab"],
    )))


def _assert_stopped_once(*, uri: str) -> None:
    row = _row(uri, "writer")
    assert (row["state"], row["action_code"], row["stop_attempt"]) == ("stopped", "resume", None)
    assert (row["blocking_asks"], row["idle_under_ask"]) == ({}, False)
    assert _stopped(uri) == [("writer", "now", False)]


@pytest.mark.parametrize("harness", ["claude_code", "codex_tab"])
@pytest.mark.parametrize("cancel_first", [True, False])
def test_first_stop_interrupts_ask_user_whether_the_call_or_the_turn_ends_first(*, desktop, factory_home, harness, cancel_first):
    uri = factory_home.db_uri
    scope = agent(uri, "writer", harness=harness)
    launch = active_launch(db_uri=uri, session_id="writer")
    assert launch is not None
    calls = question_calls(db_uri=uri)
    wait = calls.open(
        session_id="writer", scope=launch_scope(db_uri=uri, launch=launch),
        request=QuestionRequest(client="1" * 32, request_id=7, retry=False),
        args=QuestionInput(question="Which branch should I use?"),
    )
    try:
        assert _row(uri, "writer")["state"] == "needs_you" and not wait.answer.done()
        command, = _stop(desktop, "writer", "now")["commands"]
        assert (command["how"], command["turn_index"], command["harness_session_id"]) == ("now", 1, "conversation")
        assert _stop(desktop, "writer", "now")["commands"] == []
        for outcome in ("authorized", "dispatched"):
            assert observe(desktop, command, outcome).status_code == 204
        if cancel_first:
            calls.cancel(call_id=wait.ask_id)
        if harness == "claude_code":
            assert observe(desktop, command, "stopped").status_code == 204
        else:
            append_event(db_uri=uri, event=events.TurnEnded(
                **scope, source="hook", harness_session_id="conversation",
                data=events.TurnEndedData(turn_index=1, reason="interrupt"),
            ))
        _assert_stopped_once(uri=uri)
    finally:
        if not wait.answer.done():
            calls.cancel(call_id=wait.ask_id)
    assert wait.answer.done() and wait.answer.result() is None
    assert not kept_card_opened(db_uri=uri, original_ask_id=wait.ask_id)
    _assert_stopped_once(uri=uri)


@pytest.mark.parametrize(("harness", "tool"), [("claude_code", "AskUserQuestion"), ("codex_tab", "request_user_input")])
def test_a_terminal_question_keeps_its_hold_even_with_a_sign_off(*, desktop, factory_home, harness, tool):
    uri = factory_home.db_uri
    scope = agent(uri, "writer", harness=harness)
    _open_sign_off(uri=uri, scope=scope)
    append_event(db_uri=uri, event=events.AskOpened(**scope, source="hook", data=events.AskOpenedData(
        ask_id="popup", kind="question", summary=tool, tool_name=tool, answerable_in=["tab"],
    )))
    assert _stop(desktop, "writer", "now")["commands"] == []
    assert _phase(uri, "writer") == "pending_ask"
    assert _ready(desktop)["commands"] == [] and _stopped(uri) == []


@pytest.mark.parametrize("finish", ["tool", "turn", "deny"])
def test_an_open_sign_off_does_not_mask_the_tool_that_holds_stop(*, desktop, factory_home, finish):
    uri = factory_home.db_uri
    scope = agent(uri, "writer")
    _open_sign_off(uri=uri, scope=scope)
    _ask(uri, scope, "permission")
    assert _stop(desktop, "writer", "now")["commands"] == []
    assert _phase(uri, "writer") == "pending_ask"
    append_event(db_uri=uri, event=events.AskAnswered(**scope, source="hook", data=events.AskAnsweredData(
        ask_id="permission", decision="deny" if finish == "deny" else "allow_once", answered_in="tab",
    )))
    if finish != "deny":
        for name, identity in [("Write", "other"), ("Read", "tool-permission")]:
            append_event(db_uri=uri, event=events.ToolUsed(**scope, source="hook", data=events.ToolUsedData(
                tool_name=name, tool_use_id=identity, success=True,
            )))
            assert _phase(uri, "writer") == "pending_tool"
            assert _ready(desktop)["commands"] == [] and _stopped(uri) == []
        if finish == "turn":
            # Some hooks report the turn end without the tool's own receipt. No key may reach the idle prompt.
            _end(uri, scope, 1)
            assert _ready(desktop)["commands"] == []
            _assert_stopped_once(uri=uri)
            return
        append_event(db_uri=uri, event=events.ToolUsed(**scope, source="hook", data=events.ToolUsedData(
            tool_name="Write", tool_use_id="tool-permission", success=False,
        )))
    command, = _ready(desktop)["commands"]
    assert (command["turn_index"], command["how"]) == (1, "now")
    for outcome in ("authorized", "dispatched", "stopped"):
        assert observe(desktop, command, outcome).status_code == 204
    _assert_stopped_once(uri=uri)


def test_a_permission_returned_to_the_terminal_under_a_sign_off_holds_stop_again(*, desktop, factory_home):
    uri = factory_home.db_uri
    scope = agent(uri, "writer")
    _ask(uri, scope, "permission")
    seq, = _row(uri, "writer")["blocking_asks"]
    _open_sign_off(uri=uri, scope=scope)
    assert _stop(desktop, "writer", "now")["commands"] == []
    append_event(db_uri=uri, event=events.AskSent(**scope, source="window", data=events.AskSentData(
        ask_id="permission", opened_seq=int(seq), decision="allow_once",
    )))
    assert _phase(uri, "writer") == "pending_tool"
    append_event(db_uri=uri, event=events.AskReturned(**scope, source="agent_view", data=events.AskReturnedData(
        ask_id="permission", opened_seq=int(seq), tool_name="Write",
    )))
    assert _phase(uri, "writer") == "pending_ask"
    assert _ready(desktop)["commands"] == []
    append_event(db_uri=uri, event=events.AskWithdrawn(**scope, source="hook", data=events.AskWithdrawnData(
        ask_id="permission", opened_seq=int(seq), reason="Prompt closed",
    )))
    command, = _ready(desktop)["commands"]
    assert command["turn_index"] == 1


@pytest.mark.parametrize("opening_available", [True, False])
def test_stop_on_an_older_row_needs_the_original_ask_to_identify_a_sign_off(*, desktop, factory_home, opening_available):
    uri = factory_home.db_uri
    scope = agent(uri, "writer")
    _open_sign_off(uri=uri, scope=scope)
    _end(uri, scope, 1)
    with write_transaction(db_uri=uri) as db:
        stored = db.get(FactorySessionRow, "writer")
        (seq, ask), = stored.projection["blocking_asks"].items()
        old = {k: v for k, v in ask.items() if k not in {"kind", "source"}}
        stored.projection = {**stored.projection, "blocking_asks": {seq if opening_available else "99999": old}}
    assert _stop(desktop, "writer", "now")["commands"] == []
    if opening_available:
        _assert_stopped_once(uri=uri)
    else:
        assert _phase(uri, "writer") == "pending_ask"
        assert _stopped(uri) == []


@pytest.mark.parametrize(("harness", "source"), [("claude_code", "agent_view"), ("codex_tab", "hook")])
def test_confirmation_at_a_sign_off_can_arrive_before_the_key_receipt(*, desktop, factory_home, harness, source):
    uri = factory_home.db_uri
    scope = agent(uri, "writer", harness=harness)
    _open_sign_off(uri=uri, scope=scope)
    command, = _stop(desktop, "writer", "now")["commands"]
    assert observe(desktop, command, "authorized").status_code == 204
    sent_at = datetime.now(UTC)
    append_event(db_uri=uri, event=events.TurnEnded(
        **scope, source=source, harness_session_id="conversation",
        data=events.TurnEndedData(turn_index=1, reason="interrupt"),
    ))
    assert _stopped(uri) == []
    assert observe(desktop, command, "dispatched", at=sent_at.isoformat()).status_code == 204
    _assert_stopped_once(uri=uri)
    assert _ready(desktop)["commands"] == []


def test_a_permission_arriving_before_authorization_holds_the_claimed_key(*, desktop, factory_home):
    uri = factory_home.db_uri
    scope = agent(uri, "writer")
    _open_sign_off(uri=uri, scope=scope)
    command, = _stop(desktop, "writer", "now")["commands"]
    _ask(uri, scope, "permission")
    assert observe(desktop, command, "authorized").status_code == 409
    assert _phase(uri, "writer") == "pending_ask"
    assert _ready(desktop)["commands"] == [] and _stopped(uri) == []


@pytest.mark.parametrize("kind", ["question", "sign_off"])
@pytest.mark.parametrize("answered", [False, True])
def test_failed_interrupt_keeps_only_unanswered_waits(*, desktop, factory_home, kind, answered):
    uri = factory_home.db_uri
    scope = agent(uri, "writer")
    append_event(db_uri=uri, event=events.AskOpened(**scope, source="mcp", data=events.AskOpenedData(
        ask_id="open", kind=kind, summary="Ready?", answerable_in=["inbox"],
    )))
    command, = _stop(desktop, "writer", "now")["commands"]
    if answered:
        append_event(db_uri=uri, event=events.AskWithdrawn(**scope, source="mcp", data=events.AskWithdrawnData(
            ask_id="open", reason="Withdrawn",
        )))
    assert observe(desktop, command, "dialog").status_code == 204
    row = _row(uri, "writer")
    assert row["stop_attempt"] is None
    assert row["state"] == ("working" if answered else "needs_you")
    assert bool(row["blocking_asks"]) != answered
    if not answered and kind == "question":
        assert _stop(desktop, "writer")["commands"] == []
        assert _row(uri, "writer")["stop_pending"] == "wrap_up"
        command, = _stop(desktop, "writer", "now")["commands"]
        assert command["turn_index"] == 1
