"""Claude Code 2.1.337's Interrupt hook, which it fires at the end of an
aborted turn: the intervention it books for the user, and the prompt hook
it fires again when the user's Esc drains a queued prompt."""

from datetime import UTC, datetime
from uuid import uuid4

import pytest

from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.factory.claude_hook_adapter import store_hook
from cowork.factory.contract import GoCheckRequest
from cowork.factory.hook_inputs import HOOK_INPUT
from cowork.factory.hooks import ReceivedHook
from cowork.factory.launches import use_go
from cowork.factory.records import read_interventions, read_session_record
from tests.factory.test_launch_go import ASK, OWNER, recorded_go, store  # noqa: F401
from tests.factory.test_tray_hooks_row import ONE, _hooks_row, _ms, _queued_send
from tests.factory.test_tray_joins import _projection, _prompt, _send, writer  # noqa: F401
from tests.factory.tray_setup import hook


@pytest.fixture
def launched(store) -> CapabilityRecord:  # noqa: F811
    """A launched Claude Code agent's hooks, whose session record the go wrote."""
    recorded_go(store)
    session_id = str(uuid4())
    go = use_go(db_uri=store.db_uri, request=GoCheckRequest(
        session_id=session_id, ask_id=ASK, telemetry="cowork", harness_version=None,
    ))
    return CapabilityRecord(purpose="hooks", session_id=session_id, scope=SessionScope(
        db_uri=store.db_uri, user_id=OWNER, project_id=store.project_id, work_item_id=store.work_item_id,
        harness="claude_code", flow_agent="start_work", launch_mode="own_login", launch_seq=go.launch_seq,
    ))


def _send_hook(capability: CapabilityRecord, kind: str, **fields) -> None:
    store_hook(ReceivedHook(
        capability=capability, received_at=datetime.now(UTC),
        payload=HOOK_INPUT.validate_python({"session_id": "conversation", "hook_event_name": kind, **fields}),
    ))


@pytest.mark.parametrize(("interrupt", "counted"), [
    ({"source": "user", "reason": "stop", "via": "terminal"}, True),
    ({"source": "user", "reason": "permission_denied", "via": "terminal"}, True),
    ({"source": "user", "reason": "stop", "via": "client"}, True),
    ({"source": "system", "reason": "other"}, False),
    ({"source": "session", "reason": "stop"}, False),
], ids=["user-esc", "user-dialog-esc", "user-client-stop", "system", "session"])
def test_only_an_interrupt_claude_code_pins_on_the_user_books_the_users_intervention(launched, interrupt, counted):
    """Claude Code names the user as the source of the user's Esc or
    Ctrl+C, the Esc that rejects a dialog, and a client's stop, which is
    the user's own stop through that client. It names the system or the
    session for an abort it pins on neither, which ends the turn and books
    nothing for the user."""
    _send_hook(launched, "SessionStart", source="startup")
    _send_hook(launched, "UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1")
    _send_hook(launched, "Interrupt", prompt_id="p-1", **interrupt)
    booked = read_interventions(db_uri=launched.scope.db_uri, session_id=launched.session_id)
    assert [(row.kind, row.actor, row.source) for row in booked] == ([("interrupt", "user", "hook")] if counted else [])
    record = read_session_record(db_uri=launched.scope.db_uri, session_id=launched.session_id)
    assert record.interventions == ({"interrupt": 1} if counted else {})


@pytest.mark.parametrize("interrupt_start", [True, False], ids=["interrupt-relay-start", "interrupt-receipt"])
def test_a_refire_whose_relay_lands_late_is_still_the_drained_turns_own_prompt(
    *, factory_home, library_api, writer, interrupt_start,
):
    """The live refire, with the refire's relay slow: the user's Esc
    interrupted the running turn at 3954 ms, which drained Cowork's queued
    message, and Claude Code fired its UserPromptSubmit again 17 ms later
    under the drained turn's new id, but the hook reached the sidecar 600 ms
    after the Interrupt's. The window counts from each hook's relay start,
    and from the Interrupt's receipt when its relay sent no start, so the
    prompt is still the drained turn's own, and the drained turn's Stop
    leaves the writer idle."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _queued_send(factory_home=factory_home, library_api=library_api, page_id=page_id, capability=capability,
                          start=start, prompt=ONE, prompt_id="0afafb9c", prompt_ms=390, entered_ms=2304,
                          relay_ms=2355)
    send_id = answer["send_id"]
    _hooks_row(library_api=library_api, send_id=send_id, result="hooks_running", at=_ms(start, 2394))
    relay = {"started_at": _ms(start, 3951)} if interrupt_start else {}
    hook(capability=capability, kind="Interrupt", reason="stop", source="user", via="terminal", prompt_id="0afafb9c",
         received_at=_ms(start, 3954), **relay)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="a79e1aa9",
         received_at=_ms(start, 4574), started_at=_ms(start, 3971))
    assert _projection(factory_home=factory_home).state == "working"
    _hooks_row(library_api=library_api, send_id=send_id, result="hooks_done", at=_ms(start, 12090))
    hook(capability=capability, kind="Stop", last_assistant_message="ok", prompt_id="a79e1aa9",
         received_at=_ms(start, 13727))
    stored = _send(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reply) == ("answered", "ok")
    assert _projection(factory_home=factory_home).state == "idle"
