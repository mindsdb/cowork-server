"""Repair the first generation of Factory measurement projections during upgrade."""

import json
from collections import Counter

from sqlalchemy.engine import Connection

from cowork.factory.measurement_rollups import tool_counter_name
from cowork.factory.records import source_ref_without_title
from cowork.factory.work_item_contracts import SourceLink


def _rebuild_item_contributions(db: Connection, item_id: str) -> None:
    """Only a formerly misattributed item needs sums rebuilt. Run history stays intact.

    A records delete recounts the same totals and slices at runtime
    (``measurement_rollups.rebuild_work_item_rollup``), so a new item counter
    goes into both. This copy stays as the upgrade ran it."""
    db.exec_driver_sql(
        "DELETE FROM factory_measurement_slices WHERE scope='item' AND scope_id=?", (item_id,),
    )
    contributors = db.exec_driver_sql("""
        SELECT r.*, s.redo_of, s.started_at FROM factory_run_rollups r
        JOIN factory_session_records s ON s.session_id = r.session_id WHERE r.work_item_id = ?
    """, (item_id,)).mappings().all()
    if not contributors:
        # The only thing that created this measurement projection was the invalid
        # association. The actual work item and every session's own records remain.
        removed = db.exec_driver_sql("""
            DELETE FROM factory_work_item_rollups WHERE work_item_id=? AND COALESCE(json_array_length(prs),0)=0
            AND outcome IS NULL AND finished_at IS NULL AND first_estimate IS NULL AND took_hours IS NULL
            AND estimate_ratio IS NULL AND review_rounds=0 AND first_pass_reviews=0 AND ci_failed_runs IS NULL
            AND reverted IS NULL
        """, (item_id,))
        if not removed.rowcount:
            db.exec_driver_sql("""
                UPDATE factory_work_item_rollups SET working_seconds=0, waiting_on_person_seconds=0,
                    usd_priced=0, unpriced_requests=0, redos=0, interventions='{}', finding_reports=0, findings=NULL
                WHERE work_item_id=?
            """, (item_id,))
        return
    counts = Counter()
    findings = Counter()
    reports = 0
    for row in contributors:
        counts.update(json.loads(row.interventions))
        report = json.loads(row.findings) if row.findings else None
        if report is not None:
            reports += 1
            findings.update(report)
    db.exec_driver_sql("""
        UPDATE factory_work_item_rollups SET working_seconds=?, waiting_on_person_seconds=?,
            usd_priced=?, unpriced_requests=?, redos=?, interventions=?, started_at=?, findings=?, finding_reports=?
        WHERE work_item_id=?
    """, (
        sum(row.working_seconds for row in contributors), sum(row.waiting_on_person_seconds for row in contributors),
        sum(row.usd_priced for row in contributors), sum(row.unpriced_requests for row in contributors),
        sum(row.redo_of is not None for row in contributors), json.dumps(counts),
        min(row.started_at for row in contributors), json.dumps(findings) if reports else None, reports, item_id,
    ))
    db.exec_driver_sql("""
        INSERT INTO factory_measurement_slices
            (scope, scope_id, turn_index, maker, model, effort, requests, errors, input_uncached,
             cache_read, cache_write_5m, cache_write_1h, cache_write_unsplit, output, reasoning_output,
             usd_priced, unpriced_requests, working_seconds)
        SELECT 'item', ?, -1, p.maker, p.model, p.effort, sum(p.requests), sum(p.errors),
               sum(p.input_uncached), sum(p.cache_read), sum(p.cache_write_5m), sum(p.cache_write_1h),
               sum(p.cache_write_unsplit), sum(p.output), sum(p.reasoning_output),
               sum(p.usd_priced), sum(p.unpriced_requests), sum(p.working_seconds)
        FROM factory_measurement_slices p JOIN factory_run_rollups r ON r.session_id=p.scope_id
        WHERE p.scope='run' AND p.turn_index=-1 AND r.work_item_id=?
        GROUP BY p.maker, p.model, p.effort
    """, (item_id, item_id))


def backfill_session_rollups(db: Connection) -> None:
    """Keep the launch's membership check, the item's present kind and every source."""
    bad = db.exec_driver_sql("""
        SELECT r.session_id, r.work_item_id FROM factory_run_rollups r
        JOIN factory_session_records s ON s.session_id = r.session_id
        WHERE r.work_item_id IS NOT NULL AND NOT EXISTS (
            SELECT 1 FROM factory_work_item_members m JOIN factory_work_items w ON w.id=m.work_item_id
            WHERE m.session_id=r.session_id AND 'wi_' || w.id=r.work_item_id
            AND s.work_item_id=r.work_item_id AND w.owner_user_id=s.user_id AND w.project_id=s.project_id
        )
    """).all()
    if bad:
        db.exec_driver_sql(
            "UPDATE factory_run_rollups SET work_item_id=NULL WHERE session_id=?", [(row.session_id,) for row in bad],
        )
        for item_id in {row.work_item_id for row in bad}:
            _rebuild_item_contributions(db, item_id)
    for item_id, kind, sources in db.exec_driver_sql("""
        SELECT r.work_item_id, w.work_kind, w.sources
        FROM factory_work_item_rollups r JOIN factory_work_items w ON 'wi_' || w.id = r.work_item_id
    """).all():
        refs = [
            source_ref_without_title(source=SourceLink.model_validate(source)).model_dump()
            for source in json.loads(sources)
        ]
        db.exec_driver_sql(
            "UPDATE factory_work_item_rollups SET work_kind=?, source_refs=? WHERE work_item_id=?",
            (kind, json.dumps(refs), item_id),
        )
    # Connector-specific names could already be present in both levels of tool totals.
    for table in ("factory_run_rollups", "factory_turn_rollups"):
        rows = db.exec_driver_sql(f"SELECT rowid, tool_calls FROM {table} WHERE tool_calls != '{{}}'").all()
        for row_id, calls in rows:
            original = json.loads(calls)
            normalized = Counter()
            for name, count in original.items():
                normalized[tool_counter_name(name)] += count
            if normalized != original:
                db.exec_driver_sql(f"UPDATE {table} SET tool_calls=? WHERE rowid=?", (json.dumps(normalized), row_id))
