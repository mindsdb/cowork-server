"""Normalize Claude telemetry still awaiting correlation or settlement at this revision."""

import hashlib
import json
from datetime import datetime

from sqlalchemy.engine import Connection


# Freeze the receiver's public agent types at this revision.
_BUILTIN_AGENTS = {"Explore", "Plan", "general-purpose", "claude", "statusline-setup", "claude-code-guide", "web-fetch"}
# Local downgrade marker; the receiver never accepts this key from an export.
_LEGACY_FALLBACK = "factory.fallback_request_id"


def _encoded(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _replace(db: Connection, rowid: int, session_id: str, launch_seq: int, observation: dict) -> None:
    encoded = _encoded(observation)
    digest = hashlib.sha256(encoded.encode()).hexdigest()
    duplicate = db.exec_driver_sql("""
        SELECT rowid FROM factory_pending_claude_observations
        WHERE session_id=? AND launch_seq=? AND digest=? AND rowid<>?
    """, (session_id, launch_seq, digest, rowid)).first()
    if duplicate:
        db.exec_driver_sql("DELETE FROM factory_pending_claude_observations WHERE rowid=?", (rowid,))
    else:
        db.exec_driver_sql("UPDATE factory_pending_claude_observations SET digest=?, observation=? WHERE rowid=?",
                           (digest, encoded, rowid))


def _redact_buffer(db: Connection) -> None:
    rows = db.exec_driver_sql("""
        SELECT rowid, session_id, launch_seq, observation FROM factory_pending_claude_observations
        WHERE json_extract(observation,'$.kind') IN ('api_request','api_error')
          AND (json_extract(observation,'$.attributes."agent.name"') IS NOT NULL
               OR json_extract(observation,'$.attributes."factory.fallback_request_id"')=1)
        ORDER BY rowid
    """)
    for rowid, session_id, launch_seq, raw in rows:
        observation = json.loads(raw)
        attrs = observation["attributes"]
        if attrs.pop(_LEGACY_FALLBACK, False):
            observation["fallback_request_id"] = attrs.pop("request_id")
            _replace(db, rowid, session_id, launch_seq, observation)
            continue
        if attrs.get("agent.name") in _BUILTIN_AGENTS or attrs.get("agent.name") in (None, "custom"):
            continue
        # Older receivers kept the normalized source and lost the evidence of whether
        # it equaled this name. Save their ID-less replay identity before changing it.
        if (attrs.get("event.sequence") is None and not attrs.get("request_id")
                and not attrs.get("client_request_id") and not observation.get("fallback_request_id")):
            at = datetime.fromisoformat(observation["at"]).isoformat()
            identity = [launch_seq, observation["kind"], at, None, observation.get("prompt_id"), attrs]
            observation["fallback_request_id"] = "otlp:" + hashlib.sha256(_encoded(identity).encode()).hexdigest()
        # The normal replay path resolves the scoped hook once the turn is known.
        attrs["agent.name"] = "custom"
        attrs.setdefault("query_source", "subagent" if attrs.get("agent_id") else "other")
        _replace(db, rowid, session_id, launch_seq, observation)


def downgrade_pending_claude_observations(db: Connection) -> None:
    rows = db.exec_driver_sql("""
        SELECT rowid, session_id, launch_seq, observation FROM factory_pending_claude_observations
        WHERE json_extract(observation,'$.fallback_request_id') IS NOT NULL ORDER BY rowid
    """)
    for rowid, session_id, launch_seq, raw in rows:
        observation = json.loads(raw)
        # The old reader rejects new top-level fields and recognizes a supplied
        # request ID. Tag that private digest so a later upgrade restores its origin.
        observation["attributes"]["request_id"] = observation.pop("fallback_request_id")
        observation["attributes"][_LEGACY_FALLBACK] = True
        _replace(db, rowid, session_id, launch_seq, observation)


def _confirmed_type(db: Connection, session_id: str, turn: int, conversation: str, agent_id: str) -> str | None:
    return db.exec_driver_sql("""
        WITH launches AS (
          SELECT DISTINCT (SELECT max(l.seq) FROM factory_events l WHERE l.session_id=o.session_id
            AND l.kind='session.launching' AND l.source='launcher' AND l.seq<o.seq) AS seq
          FROM factory_events o WHERE o.session_id=? AND o.kind='turn.started' AND o.harness='claude_code'
            AND json_extract(o.data,'$.turn_index')=?
        ), owner AS (SELECT min(seq) AS seq FROM launches HAVING count(*)=1)
        SELECT json_extract(h.data,'$.agent_type') FROM factory_events h JOIN owner ON h.seq>owner.seq
        WHERE h.session_id=? AND h.harness_session_id=? AND h.harness='claude_code'
          AND h.source='hook' AND h.kind='subagent.started' AND json_extract(h.data,'$.agent_id')=?
          AND NOT EXISTS (SELECT 1 FROM factory_events l WHERE l.session_id=h.session_id
            AND l.kind='session.launching' AND l.source='launcher' AND l.seq>owner.seq AND l.seq<h.seq)
        ORDER BY h.seq DESC LIMIT 1
    """, (session_id, turn, session_id, conversation, agent_id)).scalar()


def redact_pending_claude_agents(db: Connection) -> None:
    _redact_buffer(db)
    rows = db.exec_driver_sql("""
        SELECT p.rowid,p.session_id,p.turn_index,p.payload FROM factory_pending_requests p
        JOIN factory_session_records r ON r.session_id=p.session_id
        WHERE p.source='otel' AND r.agent='claude_code' ORDER BY p.rowid
    """)
    for rowid, session_id, turn, raw in rows:
        payload = json.loads(raw)
        changes = {}
        if payload.get("route") == "claude_own_sign_in" and payload.get("provider") is None:
            changes["provider"] = "anthropic"
        if payload.get("query_source") is None:
            changes["query_source"] = "subagent" if payload.get("agent_id") else "other"
        if payload.get("agent_type") is not None and payload["agent_type"] not in _BUILTIN_AGENTS:
            name = None
            if payload.get("agent_id") and payload.get("harness_session_id"):
                name = _confirmed_type(db, session_id, turn, payload["harness_session_id"], payload["agent_id"])
            if payload["agent_type"] != (name or "custom"):
                changes["agent_type"] = name or "custom"
        if changes:
            payload.update(changes)
            db.exec_driver_sql("UPDATE factory_pending_requests SET payload=? WHERE rowid=?", (json.dumps(payload), rowid))
