"""A subagent's or a teammate's hooks name its agent. Claude Code 2.1.337
builds a StopFailure and a UserPromptSubmit from the agent's own context,
so they carry its ``agent_id`` and the lead's prompt id. They start and end
no turn of the writer's, as desktop main's trackTurn reads them, so a tray
send queued under the lead's turn waits for the lead's own end. The agent's
own dialogs still close at its turn's end."""

from datetime import UTC, datetime, timedelta

import pytest
from sqlmodel import col, select

from cowork.factory.models import FactoryEventRow
from cowork.factory.write_path import read_transaction
from tests.factory.test_tray_hooks_row import ONE, _queued_send
from tests.factory.test_tray_joins import _hook_asks, _projection, _send, writer  # noqa: F401
from tests.factory.tray_setup import hook

AGENT = {"agent_id": "aworker2-abf942eec50562f7", "agent_type": "worker2"}


def _writer_events(*, factory_home, since: datetime) -> list[tuple[str, int | None, str | None]]:
    """Each turn start, turn end and failure the writer's hooks stored at or
    after ``since``: its kind, its turn index and its prompt."""
    with read_transaction(db_uri=factory_home.db_uri) as session:
        rows = session.exec(select(FactoryEventRow).where(
            FactoryEventRow.source == "hook", col(FactoryEventRow.at) >= since,
            col(FactoryEventRow.kind).in_(("turn.started", "turn.ended", "failed", "limit.reached")),
        ).order_by(FactoryEventRow.seq)).all()
    return [(row.kind, row.data.get("turn_index"), row.data.get("prompt")) for row in rows]


@pytest.mark.parametrize("end", [
    {"kind": "StopFailure", "error": "server_error"},
    {"kind": "StopFailure", "error": "rate_limit"},
    {"kind": "Interrupt", "reason": "stop", "source": "user", "via": "terminal"},
], ids=["failure", "limit", "interrupt"])
def test_an_agents_turn_end_under_the_leads_prompt_leaves_a_queued_send_to_the_leads_own_end(
    *, factory_home, library_api, writer, end,
):
    """A tray send waits queued under the lead's turn when an agent's turn
    ends with the lead's prompt id. The writer works on and the send stays
    next_step. The lead's own Stop then drains the queue into the turn that
    reads the notes, so the send reads and the lead's reply to its earlier
    prompt answers nothing."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _queued_send(factory_home=factory_home, library_api=library_api, page_id=page_id, capability=capability,
                          start=start, prompt=ONE, prompt_id="lead-1", prompt_ms=390, entered_ms=2304, relay_ms=2355)
    hook(capability=capability, prompt_id="lead-1", received_at=start + timedelta(seconds=4), **AGENT, **end)
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "next_step"
    assert _projection(factory_home=factory_home).state == "working"
    hook(capability=capability, kind="Stop", last_assistant_message="Lead: wrote about clouds.", prompt_id="lead-1",
         received_at=start + timedelta(seconds=8))
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reply) == ("read", None)
    assert _projection(factory_home=factory_home).state == "working"


def test_an_agents_failure_leaves_the_lead_working_and_stores_no_failure_of_the_writers(
    *, factory_home, library_api, writer,
):
    _, capability = writer
    start = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the team.", prompt_id="lead-1", received_at=start)
    hook(capability=capability, kind="StopFailure", error="server_error", prompt_id="lead-1",
         received_at=start + timedelta(seconds=4), **AGENT)
    assert _projection(factory_home=factory_home).state == "working"
    assert [kind for kind, _, _ in _writer_events(factory_home=factory_home, since=start)] == ["turn.started"]


def test_an_agents_turn_end_still_closes_the_agents_own_dialog(*, factory_home, library_api, writer):
    """The agent's dialog leaves the screen with its turn, while the lead works on."""
    _, capability = writer
    start = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the team.", prompt_id="lead-1", received_at=start)
    hook(capability=capability, kind="PermissionRequest", prompt_id="lead-1", tool_name="Bash",
         tool_input={"command": "make test"}, received_at=start + timedelta(seconds=1), **AGENT)
    assert _hook_asks(factory_home=factory_home) == [("permission", "open", None)]
    hook(capability=capability, kind="StopFailure", error="server_error", prompt_id="lead-1",
         received_at=start + timedelta(seconds=4), **AGENT)
    assert _hook_asks(factory_home=factory_home) == [("permission", "answered_in_tab", "tab")]
    assert _projection(factory_home=factory_home).state == "working"


def test_an_agents_prompt_under_the_leads_turn_opens_no_writer_turn(*, factory_home, library_api, writer):
    """An in-process teammate's turn starts with a UserPromptSubmit that
    names its agent and carries the lead's prompt id. The lead's Stop ends
    the lead's turn, so the writer reads idle, and the writer's next prompt
    takes the index after the lead's."""
    _, capability = writer
    start = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="lead-1", received_at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt="message for worker2", prompt_id="lead-1",
         received_at=start + timedelta(seconds=1), **AGENT)
    hook(capability=capability, kind="Stop", last_assistant_message="Lead done.", prompt_id="lead-1",
         received_at=start + timedelta(seconds=3))
    assert _projection(factory_home=factory_home).state == "idle"
    hook(capability=capability, kind="UserPromptSubmit", prompt="Next step.", prompt_id="lead-2",
         received_at=start + timedelta(seconds=5))
    events = _writer_events(factory_home=factory_home, since=start)
    lead = events[0][1]
    assert events == [
        ("turn.started", lead, "Run the tests."), ("turn.ended", lead, None), ("turn.started", lead + 1, "Next step."),
    ]
