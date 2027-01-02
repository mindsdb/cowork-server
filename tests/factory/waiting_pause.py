"""A Pause that lets the agent's running turn end on its own, as a work item's close and a coordinator's Replace ask for
it. The person's own Pause goes through the stop route and stops the turn first (test_wrap_up_interrupt.py)."""

from datetime import UTC, datetime

from cowork.factory.anton_wrap_up import deliver_anton_wrap_ups
from cowork.factory.engine_wrap_up import deliver_engine_wrap_ups
from cowork.factory.models import FactorySessionRow
from cowork.factory.stop_commands import StopBatch, StopRequest, claim_stop
from cowork.factory.write_path import write_transaction


def waiting_pause(*, uri: str, session_id: str, owner: str = "owner", at: datetime | None = None) -> StopBatch:
    """Ask for the Pause, and give an engine or Anton agent its text when that is ready."""
    with write_transaction(db_uri=uri) as session:
        command, _ = claim_stop(session, session.get(FactorySessionRow, session_id),
                                request=StopRequest(session_id=session_id, how="wrap_up"), ready_only=False,
                                at=at or datetime.now(UTC))
    batch = StopBatch(commands=[command] if command is not None else [], pending=True)
    batch = deliver_engine_wrap_ups(db_uri=uri, owner=owner, batch=batch)
    return deliver_anton_wrap_ups(db_uri=uri, owner=owner, batch=batch)
