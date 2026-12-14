"""The session that reached MindsHub, and the model its Messages reply identified."""

import hashlib

from sqlmodel import Session

from cowork.coding.anthropic_proxy import response_models
from cowork.factory.measurement_contracts import ProxyMiss
from cowork.factory.models import FactoryMindshubRead, FactorySessionRecordRow
from cowork.factory.session_launches import last_launch_state_in_transaction
from cowork.factory.write_path import read_transaction, write_transaction


def saved_key_digest(credential: str) -> str | None:
    return hashlib.sha256(credential.encode("ascii")).hexdigest() if credential.startswith("mdb_") else None


def record_proxy_reach(
    *, db_uri: str, session_id: str, identity: tuple[str, str], origin: str, key_digest: str | None, launch_seq: int,
) -> bool:
    """Pin the first Messages payer for a launch; a freshly authorized relaunch may replace it."""
    def matches(mark: FactoryMindshubRead) -> bool:
        return (mark.claude_proxy_account, mark.claude_proxy_org, mark.claude_proxy_origin,
                mark.claude_proxy_key_digest) == (*identity, origin, key_digest)

    with read_transaction(db_uri=db_uri) as session:
        mark = session.get(FactoryMindshubRead, session_id)
        if mark is not None and mark.claude_proxy_launch_seq == launch_seq:
            return matches(mark)
    with write_transaction(db_uri=db_uri) as session:
        mark = session.get(FactoryMindshubRead, session_id)
        if mark is not None and mark.claude_proxy_launch_seq == launch_seq:
            return matches(mark)
        launch = last_launch_state_in_transaction(session=session, session_id=session_id)
        if launch is None or not launch[1] or launch[0].seq != launch_seq:
            return False
        if mark is None:
            if session.get(FactorySessionRecordRow, session_id) is None:
                return False
            mark = FactoryMindshubRead(session_id=session_id)
        elif not matches(mark):
            # An in-flight read of the previous payer, or of a mark that had no IDs yet, cannot settle this one.
            mark.mark_seq += 1
            mark.attempts = 0
            mark.read_activity_at = None
        mark.claude_proxy_launch_seq = launch_seq
        mark.claude_proxy_account, mark.claude_proxy_org = identity
        mark.claude_proxy_origin = origin
        mark.claude_proxy_key_digest = key_digest
        session.add(mark)
        return True


ModelObservation = tuple[str | None, str | None, ProxyMiss | None]


def observed_models(*, session: Session, db_uri: str, session_id: str,
                    request_ids: set[str | None]) -> dict[str | None, ModelObservation]:
    """Join a telemetry batch to its gateway replies with one durable receipt lookup."""
    mark = session.get(FactoryMindshubRead, session_id)
    if mark is None or mark.claude_proxy_origin is None:
        return dict.fromkeys(request_ids, (None, None, "not_proxied"))
    result: dict[str | None, ModelObservation] = {}
    for request_id in request_ids:
        models = response_models(store=db_uri, task_id=session_id, request_id=request_id) if request_id else None
        result[request_id] = (models.served, models.requested, None) if models else (None, None, "served_unknown")
    return result
