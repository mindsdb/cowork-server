"""The session that reached MindsHub, and the model its Messages reply identified."""

from uuid import uuid4

import sqlalchemy as sa
from sqlmodel import Session, col, select

from cowork.coding.anthropic_proxy import response_models
from cowork.factory.measurement_contracts import ProxyMiss
from cowork.factory.mindshub_usage import clear_incomplete_mindshub_total
from cowork.factory.models import FactoryClaudeUsagePeriod, FactoryMindshubRead, FactorySessionRecordRow, FactorySessionRow
from cowork.factory.session_launches import last_launch_state_in_transaction
from cowork.factory.write_path import read_transaction, write_transaction


def payer_periods(*, session_id: str, identity: tuple[str, str], origin: str, key_digest: str | None,
                 credential_fingerprint: str | None):
    """Find periods the mounted payer can read, including provably matching pre-upgrade receipts."""
    payer = sa.and_(~col(FactoryClaudeUsagePeriod.legacy_digest), FactoryClaudeUsagePeriod.key_digest == key_digest)
    if credential_fingerprint is not None:
        # The former writer hashed every mdb_ value, even organization turn keys.
        payer = sa.or_(payer, sa.and_(col(FactoryClaudeUsagePeriod.legacy_digest),
                                     FactoryClaudeUsagePeriod.key_digest == credential_fingerprint))
    return select(FactoryClaudeUsagePeriod).where(
        FactoryClaudeUsagePeriod.session_id == session_id, FactoryClaudeUsagePeriod.account == identity[0],
        FactoryClaudeUsagePeriod.org == identity[1], FactoryClaudeUsagePeriod.origin == origin, payer,
        sa.or_(col(FactoryClaudeUsagePeriod.covered), col(FactoryClaudeUsagePeriod.needs_read)),
    )


def record_proxy_reach(
    *, db_uri: str, session_id: str, identity: tuple[str, str], origin: str, key_digest: str | None,
    launch_seq: int, credential_fingerprint: str | None = None,
) -> str | None:
    """Pin the first Messages payer for a launch; a freshly authorized relaunch may replace it."""
    def matches(mark: FactoryMindshubRead) -> bool:
        return (mark.claude_proxy_account, mark.claude_proxy_org, mark.claude_proxy_origin,
                mark.claude_proxy_key_digest) == (*identity, origin, key_digest)

    with read_transaction(db_uri=db_uri) as session:
        mark = session.get(FactoryMindshubRead, session_id)
        if mark is not None and mark.claude_proxy_launch_seq == launch_seq and mark.claude_usage_id:
            period = session.get(FactoryClaudeUsagePeriod, mark.claude_usage_id)
            if period is not None and not period.legacy_digest:
                if not matches(mark):
                    return None
                if period.needs_read and not period.covered:
                    return period.gateway_id
    with write_transaction(db_uri=db_uri) as session:
        mark = session.get(FactoryMindshubRead, session_id)
        launch = last_launch_state_in_transaction(session=session, session_id=session_id)
        if launch is None or not launch[1] or launch[0].seq != launch_seq:
            return None
        if mark is None:
            if session.get(FactorySessionRecordRow, session_id) is None:
                return None
            mark = FactoryMindshubRead(session_id=session_id)
        elif mark.claude_proxy_launch_seq == launch_seq and not matches(mark):
            active = session.get(FactoryClaudeUsagePeriod, mark.claude_usage_id) if mark.claude_usage_id else None
            if (active is None or not active.legacy_digest
                    or (active.account, active.org, active.origin) != (*identity, origin)):
                return None
        # Returning to a payer reuses its own gateway session. An unverifiable
        # legacy digest remains independent even across the first upgraded request.
        period = session.exec(payer_periods(
            session_id=session_id, identity=identity, origin=origin, key_digest=key_digest,
            credential_fingerprint=credential_fingerprint or key_digest,
        ).order_by(col(FactoryClaudeUsagePeriod.legacy_digest),
                   (col(FactoryClaudeUsagePeriod.gateway_id) == mark.claude_usage_id).desc())).first()
        if period is None:
            previous = session.get(FactorySessionRow, session_id)
            deleted = previous is not None and (previous.projection.get("records_deleted")
                                                 or previous.projection.get("reseeded_launch_seq") is not None)
            if mark.claude_proxy_origin:
                gateway_id = str(uuid4())
                # The prior public total never covered this payer. Keep its stored
                # subtotal while the expanded whole-run estimate is unknown.
                clear_incomplete_mindshub_total(session=session, session_id=session_id)
            else:
                gateway_id = mark.claude_usage_id or (str(uuid4()) if deleted else session_id)
            period = FactoryClaudeUsagePeriod(gateway_id=gateway_id, session_id=session_id, account=identity[0],
                                              org=identity[1], origin=origin, key_digest=key_digest)
        if not matches(mark) or period.legacy_digest or period.covered or not period.needs_read:
            mark.mark_seq += 1
            mark.attempts = 0
            mark.read_activity_at = None
        period.key_digest = key_digest
        period.legacy_digest = False
        period.covered = False
        period.needs_read = True
        period.exhausted_seq = None
        session.add(period)
        mark.claude_usage_id = period.gateway_id
        mark.claude_proxy_launch_seq = launch_seq
        mark.claude_proxy_account, mark.claude_proxy_org = identity
        mark.claude_proxy_origin = origin
        mark.claude_proxy_key_digest = key_digest
        session.add(mark)
        return period.gateway_id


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
