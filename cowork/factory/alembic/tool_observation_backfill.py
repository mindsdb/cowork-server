"""Reconcile the old per-event tool counts with Claude's selected observations."""

import json

from sqlalchemy.engine import Connection

from cowork.factory.measurement_rollups import tool_counter_name


def migrate_tool_observations(db: Connection, *, upgrade: bool) -> None:
    # The old writer only counted events delivered after an eligible turn opened.
    # Distinct events without IDs remain independent, even on the same timestamp.
    observations = db.exec_driver_sql("""
        WITH tools AS (
          SELECT e.seq, e.session_id, e.source, json_extract(e.data,'$.tool_name') AS tool,
                 nullif(json_extract(e.data,'$.tool_use_id'),'') AS id,
                 json_extract(e.data,'$.success') AS ok, json_extract(e.data,'$.measurement_source') AS chosen,
                 (SELECT c.turn_index FROM factory_turn_clocks c WHERE c.session_id=e.session_id
                  AND c.began_at<=e.at AND (c.ended_at IS NULL OR c.ended_at>=e.at)
                  AND EXISTS (SELECT 1 FROM factory_events o WHERE o.session_id=c.session_id AND o.kind='turn.started'
                   AND json_extract(o.data,'$.turn_index')=c.turn_index AND o.seq<e.seq AND o.at=c.began_at
                   AND (o.source IN ('hook','engine','anton_stream','agent_view')
                        OR (o.source='sidecar' AND json_extract(o.data,'$.opened_by')='mail')))
                  ORDER BY c.began_at DESC LIMIT 1) AS turn_index
          FROM factory_events e WHERE e.kind='tool.used' AND e.harness='claude_code'
          AND e.source IN ('hook','otel')
          AND (nullif(json_extract(e.data,'$.tool_use_id'),'') IS NOT NULL
               OR json_extract(e.data,'$.measurement_source') IS NOT NULL)
        )
        SELECT *, row_number() OVER (
          PARTITION BY session_id, turn_index, id, CASE WHEN id IS NULL THEN seq END
          ORDER BY (chosen IS NOT NULL AND chosen!=source), source='otel' DESC, seq
        ) AS preference FROM tools WHERE turn_index IS NOT NULL
    """).mappings()
    for event in observations:
        session_id, turn_index = event["session_id"], event["turn_index"]
        name, failed = tool_counter_name(event["tool"]), not event["ok"]
        if event["preference"] == 1 and event["chosen"] in (None, event["source"]):
            if upgrade and event["id"] is not None:
                db.exec_driver_sql("""
                    INSERT INTO factory_measurement_tool_observations
                        (session_id,turn_index,tool_use_id,source,name,failed) VALUES(?,?,?,?,?,?)
                """, (session_id, turn_index, event["id"], event["source"], name, failed))
            continue
        delta = -1 if upgrade else 1
        for table, where, params in (
            ("factory_turn_rollups", "session_id=? AND turn_index=?", (session_id, turn_index)),
            ("factory_run_rollups", "session_id=?", (session_id,)),
        ):
            row = db.exec_driver_sql(f"SELECT tool_calls FROM {table} WHERE {where}", params).first()
            if row is None:
                continue
            calls = json.loads(row[0])
            if upgrade and name not in calls:
                continue
            calls[name] = calls.get(name, 0) + delta
            if not calls[name]:
                del calls[name]
            db.exec_driver_sql(
                f"UPDATE {table} SET tool_calls=?, tool_failures=max(0, tool_failures+?) WHERE {where}",
                (json.dumps(calls), delta * int(failed), *params),
            )
