"""Keep lifecycle request receipts and repair measurements created before a first session."""

import json
from datetime import UTC, datetime

import sqlalchemy as sa
from alembic import op

revision = "9ab608e54f31"
down_revision = "6b35af0c1ed8"
branch_labels = None
depends_on = None


def _repair_draft_rollups() -> None:
    """Repair only the pre-session placeholder on items known to have been dropped as drafts."""
    from cowork.factory.records import source_ref_without_title
    from cowork.factory.work_item_contracts import SourceLink

    db = op.get_bind()
    candidates = db.execute(sa.text("""
        SELECT r.work_item_id, r.started_at, w.sources, r.source_refs, r.cost_line,
               (SELECT min(s.started_at) FROM factory_run_rollups AS t
                JOIN factory_session_records AS s ON s.session_id = t.session_id
                WHERE t.work_item_id = w.id) AS first_go
        FROM factory_work_item_rollups AS r JOIN factory_work_items AS w ON r.work_item_id = w.id
        WHERE r.started_at = w.created_at AND (w.dropped_from = 'draft' OR EXISTS (
            SELECT 1 FROM factory_events AS e WHERE e.work_item_id = w.id AND e.user_id = w.owner_user_id
            AND e.project_id = w.project_id AND e.kind = 'work_item.changed'
            AND json_extract(e.data, '$.state.old') = 'draft' AND json_extract(e.data, '$.state.new') = 'dropped'
        ))
    """)).all()
    for item, created, sources, previous_refs, saved, first in candidates:
        refs = json.loads(previous_refs)
        if not refs:
            refs = [source_ref_without_title(source=SourceLink.model_validate(raw)).model_dump()
                    for raw in json.loads(sources)]
        line = json.loads(saved) if saved else None
        if line is not None:
            line["tickets"] = [{"provider": ref["provider"], "ref": ref["ref"]} for ref in refs]
            if first:
                at = datetime.fromisoformat(first).replace(tzinfo=UTC)
                line["started_at"] = at.isoformat().replace("+00:00", "Z")
        db.execute(sa.text("""
            UPDATE factory_work_item_rollups SET started_at = :start, awaiting_first_session = :pending, source_refs = :refs, cost_line = :line
            WHERE work_item_id = :item
        """), {"start": first or created, "pending": first is None, "refs": json.dumps(refs), "line": json.dumps(line) if line else None, "item": item})


def upgrade() -> None:
    op.create_table(
        "factory_lifecycle_operations",
        sa.Column("owner_user_id", sa.String(), primary_key=True),
        sa.Column("operation_id", sa.String(), primary_key=True),
        sa.Column("selection", sa.String(), nullable=False),
        sa.Column("kind", sa.String(), nullable=False),
    )
    op.add_column("factory_session_records", sa.Column("verified_launch_item", sa.Boolean(), nullable=False, server_default="0"))

    # A retained reservation or its recorded cancellation must name the same hand-off.
    # A cancelled launch also needs the item facts its verified record creation copied.
    op.execute("""
        UPDATE factory_session_records AS r SET verified_launch_item = 1
        WHERE r.started_by IN ('flow_step', 'library_update')
          AND NOT EXISTS (SELECT 1 FROM factory_work_item_members AS m WHERE m.session_id = r.session_id)
          AND EXISTS (SELECT 1 FROM asks AS a
                      WHERE a.kind = 'next_agent' AND json_type(a.handoff) = 'object'
                        AND a.user_id = r.user_id AND a.project_id = r.project_id AND a.work_item_id = r.work_item_id
                        AND (a.launch_session_id = r.session_id OR (
                            (r.flow_step IS NOT NULL OR r.repo IS NOT NULL OR r.work_kind IS NOT NULL
                             OR json_type(r.source_ref) = 'object')
                            AND EXISTS (SELECT 1 FROM factory_launch_cancellations AS c
                                        WHERE c.session_id = r.session_id AND c.ask_id = a.ask_id))))
          AND EXISTS (SELECT 1 FROM factory_work_items AS w
                      WHERE w.id = r.work_item_id AND w.owner_user_id = r.user_id AND w.project_id = r.project_id)
    """)
    op.execute("""
        UPDATE factory_session_records AS s
        SET (outcome, finished_at, outcome_source, record_version) = (
            SELECT r.outcome, r.finished_at, CASE WHEN json_array_length(w.prs) > 0 THEN 'pr' ELSE 'work_item' END,
                   s.record_version + 1
            FROM factory_work_item_rollups AS r JOIN factory_work_items AS w ON w.id = r.work_item_id
            WHERE r.work_item_id = s.work_item_id
        )
        WHERE s.verified_launch_item = 1 AND EXISTS (
            SELECT 1 FROM factory_work_item_rollups AS r WHERE r.work_item_id = s.work_item_id
              AND r.outcome IN ('accepted', 'merged', 'abandoned')
        )
    """)
    # Keep Undo usable with a Drop recorded by the previous lifecycle migration.
    op.execute("""
        UPDATE factory_work_items AS w SET lifecycle_receipt = json_set(lifecycle_receipt, '$.first_start', json((
            SELECT json_object('ask_id', a.ask_id, 'opened_seq', a.opened_seq)
            FROM asks AS a JOIN factory_events AS e ON e.work_item_id = a.work_item_id
              AND e.user_id = a.user_id AND e.project_id = a.project_id AND e.kind = 'ask.withdrawn'
              AND json_extract(e.data, '$.ask_id') = a.ask_id AND json_extract(e.data, '$.opened_seq') = a.opened_seq
              AND json_extract(e.data, '$.reason') = 'work item dropped'
            WHERE a.work_item_id = w.id AND a.user_id = w.owner_user_id AND a.project_id = w.project_id
              AND a.state = 'withdrawn' AND a.start_request_digest IS NOT NULL LIMIT 1
        ))) WHERE w.state = 'dropped' AND w.lifecycle_receipt IS NOT NULL
    """)
    op.add_column("factory_work_item_rollups", sa.Column("awaiting_first_session", sa.Boolean(), nullable=False, server_default="0"))
    _repair_draft_rollups()
    op.add_column("factory_work_items", sa.Column("last_merge_prs", sa.JSON(none_as_null=True)))
    op.execute("""
        UPDATE factory_work_items AS w SET last_merge_prs = (
            SELECT json_group_array(json_array(origin, repo, number)) FROM (
                SELECT p.origin, lower(p.repo) AS repo, p.number FROM factory_pull_requests AS p
                JOIN factory_work_item_rollups AS r ON r.work_item_id = p.work_item_id
                WHERE p.work_item_id = w.id AND r.outcome = 'merged' AND p.merged_at = r.finished_at
                  AND coalesce(json_type(p.superseded_by), 'null') = 'null'
                ORDER BY p.origin, lower(p.repo), p.number
            )
        ) WHERE EXISTS (SELECT 1 FROM factory_work_item_rollups AS r
                        WHERE r.work_item_id = w.id AND r.outcome = 'merged')
    """)


def downgrade() -> None:
    op.drop_column("factory_work_item_rollups", "awaiting_first_session")
    op.drop_column("factory_work_items", "last_merge_prs")
    op.drop_column("factory_session_records", "verified_launch_item")
    op.drop_table("factory_lifecycle_operations")
