"""A tray send folded into the writer's running turn, whose turn ends while
Cowork's Stop is still in flight. The turn's own Stop hook lands first, and
the sidecar holds it as the stop's natural end until the stop resolves. The
send is then read at that end and answered with the reply the hook carried,
whichever way the stop resolves."""

from datetime import UTC, datetime, timedelta

import pytest

from cowork.factory.event_stream import append_event
from cowork.factory.events import StopRequested, StopRequestedData, StopUpdated, StopUpdatedData
from tests.factory.test_tray_hooks_row import ONE, _queued_send
from tests.factory.test_tray_joins import _projection, _send, writer  # noqa: F401
from tests.factory.tray_setup import WRITER, hook

ATTEMPT = "stop-attempt-1"
REPLY = "Read your notes: the clock resets."


def _stop(*, capability, at: datetime, outcome: str | None = None) -> None:
    """Desktop main's record of Cowork's Stop: its request with no
    ``outcome``, then each outcome it observed."""
    scope = capability.scope
    envelope = dict(
        user_id=scope.user_id, project_id=scope.project_id, session_id=WRITER, harness="claude_code",
        harness_session_id="conversation", work_item_id=scope.work_item_id, source="window", at=at,
    )
    event = (
        StopRequested(**envelope, data=StopRequestedData(attempt_id=ATTEMPT)) if outcome is None
        else StopUpdated(**envelope, data=StopUpdatedData(attempt_id=ATTEMPT, outcome=outcome))
    )
    append_event(db_uri=scope.db_uri, event=event)


@pytest.mark.parametrize(("outcome", "writer_state"), [
    ("no_row", "idle"), ("unconfirmed", "idle"), ("dialog", "idle"), ("idle_observed", "stopped"),
])
def test_a_folded_send_whose_turn_ends_while_coworks_stop_is_in_flight_is_answered_with_the_held_reply(
    *, factory_home, library_api, writer, outcome, writer_state,
):
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _queued_send(factory_home=factory_home, library_api=library_api, page_id=page_id, capability=capability,
                          start=start, prompt=ONE, prompt_id="lead-1", prompt_ms=390, entered_ms=2304, relay_ms=2355)
    # The main agent's next tool step folds the queued prompt into the running turn.
    hook(capability=capability, kind="PostToolUse", tool_name="Bash", tool_input={"command": "sleep 3"},
         tool_response="done", tool_use_id="tu-1", prompt_id="lead-1", received_at=start + timedelta(seconds=3))
    _stop(capability=capability, at=start + timedelta(seconds=4))
    for seconds, step in ((4.1, "claimed"), (4.2, "authorized"), (4.3, "dispatched")):
        _stop(capability=capability, at=start + timedelta(seconds=seconds), outcome=step)
    ended = start + timedelta(seconds=5)
    hook(capability=capability, kind="Stop", last_assistant_message=REPLY, prompt_id="lead-1", received_at=ended)
    held = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (held.state, held.reply) == ("next_step", None)

    _stop(capability=capability, at=start + timedelta(seconds=7), outcome=outcome)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.read_at, stored.reply, stored.answered_at) == ("answered", ended, REPLY, ended)
    assert _projection(factory_home=factory_home).state == writer_state
