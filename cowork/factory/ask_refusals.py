"""Record a refused decision without changing the ask's state or impersonating its owner."""

from datetime import UTC, datetime

from cowork.api.v1.permissions import WindowProof
from cowork.capability_tokens import CapabilityRecord
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.events import SecurityDenied, SecurityDeniedData
from cowork.factory.models import AskRow
from cowork.factory.notifier import notifier_for
from cowork.factory.write_path import write_transaction


def record_window_refusal(*, db_uri: str, route: str, ask_id: str | None, caller: CapabilityRecord | None) -> None:
    scope = caller.scope if caller is not None else None
    with write_transaction(db_uri=db_uri) as db:
        ask = db.get(AskRow, ask_id) if ask_id is not None else None
        open_ask = ask is not None and ask.state == "open"
        if scope is not None:
            user_id, project_id = scope.user_id, scope.project_id
        elif open_ask:
            user_id, project_id = ask.user_id, ask.project_id
        else:
            # A bearer without the proof identifies no session. An unknown ask supplies no project either.
            return
        if open_ask:
            ask.refused_at = datetime.now(UTC)
            db.add(ask)
        append_in_transaction(session=db, event=SecurityDenied(
            user_id=user_id, project_id=project_id, source="sidecar",
            session_id=caller.session_id if scope is not None else None,
            harness=scope.harness if scope is not None else None,
            work_item_id=scope.work_item_id if scope is not None else ask.work_item_id,
            data=SecurityDeniedData(route=route, reason=WindowProof.REFUSAL),
        ))
    notifier_for(db_uri=db_uri).publish()
