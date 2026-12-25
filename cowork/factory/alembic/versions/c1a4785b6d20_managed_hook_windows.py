"""Keep hook policy changes and confirmed poll-only windows on the launch's own clock."""

from datetime import UTC, datetime, timedelta

from alembic import op
import sqlalchemy as sa


revision = "c1a4785b6d20"
down_revision = "1fe29c6f08ab"
branch_labels = None
depends_on = None

_POLICIES = "factory_claude_hook_policies"
_WINDOWS = "factory_claude_hook_windows"
_VIEW = "factory_claude_managed_hook_gaps"
_CAUSES = {"all_hooks_off", "managed_hooks_only"}


def _stamp(value: str) -> str:
    dt = datetime.fromisoformat(value)
    if dt.tzinfo:
        dt = dt.astimezone(UTC).replace(tzinfo=None)
    return dt.isoformat(sep=" ", timespec="microseconds")


def _close_window(db, *, session_id: str, launch_seq: int | None, at: str) -> None:
    if launch_seq is not None:
        db.exec_driver_sql(f"""
            UPDATE {_WINDOWS} SET ended_at = min(coalesce(ended_at, ?), ?)
            WHERE session_id = ? AND launch_seq = ?
        """, (at, at, session_id, launch_seq))


def _infer_policy(db, *, session_id: str, launch_seq: int, at: str, cause: str | None) -> None:
    # A real snapshot, even one without its native sequence, wins over a journal inference.
    db.exec_driver_sql(f"""
        INSERT OR IGNORE INTO {_POLICIES}(session_id, launch_seq, at, event_sequence, cause)
        VALUES (?, ?, ?, -2, ?)
    """, (session_id, launch_seq, at, cause))


def _backfill_session(db, *, session_id: str) -> None:
    # Only read the fields that classify the old event. Prompts and tool output are irrelevant.
    events = db.exec_driver_sql("""
        SELECT seq, kind, source, at,
          json_extract(data, '$.reason') AS reason,
          json_extract(data, '$.gap[0]') AS gap_start, json_extract(data, '$.gap[1]') AS gap_end,
          (source = 'hook' AND NOT coalesce(json_extract(data, '$.historical'), 0)
            AND NOT coalesce(json_extract(data, '$.after_process_exit'), 0)
            AND NOT coalesce(json_extract(data, '$.after_conversation_end'), 0)
            AND NOT coalesce(json_extract(data, '$.after_turn_end'), 0)) AS current_hook
        FROM factory_events
        WHERE session_id = ? AND (kind IN ('session.launching', 'session.ended', 'adapter.degraded') OR source = 'hook')
        ORDER BY seq
    """, (session_id,))
    latest_snapshots = {
        row.launch_seq: row for row in db.exec_driver_sql(f"""
            SELECT launch_seq, at, cause FROM {_POLICIES} WHERE session_id = ?
        """, (session_id,))
    }
    gap_ends = dict(db.exec_driver_sql(
        "SELECT began_at, ended_at FROM factory_measurement_gaps WHERE session_id = ?", (session_id,),
    ).all())
    managed_starts = set()
    independent_ends = {}
    launch_seq = None
    launched_at = None
    for event in events:
        if event.kind == "session.launching" and event.source == "launcher":
            _close_window(db, session_id=session_id, launch_seq=launch_seq, at=event.at)
            launch_seq, launched_at = event.seq, event.at
            continue
        if launch_seq is None:
            continue
        if event.kind != "adapter.degraded":
            if (event.kind == "session.ended" and event.source in ("launcher", "hook")) or event.current_hook:
                _close_window(db, session_id=session_id, launch_seq=launch_seq, at=event.at)
            continue
        if event.gap_start is not None:
            start, end = _stamp(event.gap_start), _stamp(event.gap_end)
            if event.reason in _CAUSES and event.source in ("agent_view", "otel"):
                managed_starts.add(start)
                latest = latest_snapshots.get(launch_seq)
                # The old poller clamped a future-dated lock to the poll's instant.
                # Its zero-duration observation is no evidence of a separate earlier lock.
                clamped = (start == end == event.at and latest is not None
                           and latest.cause == event.reason and latest.at > start)
                if not clamped:
                    _infer_policy(db, session_id=session_id, launch_seq=launch_seq, at=start, cause=event.reason)
            else:
                independent_ends[start] = max(independent_ends.get(start, end), end)
        if event.source == "agent_view" and (event.reason == "no_hooks" or event.reason in _CAUSES):
            db.exec_driver_sql(f"""
                INSERT OR IGNORE INTO {_WINDOWS}(session_id, launch_seq, began_at, ended_at) VALUES (?, ?, ?, NULL)
            """, (session_id, launch_seq, launched_at))
            if event.reason == "no_hooks":
                # The old writer closed the managed gap one microsecond before an unlock.
                for start in managed_starts:
                    end = gap_ends.get(start)
                    if start >= launched_at and end is not None and end < event.at:
                        boundary = datetime.fromisoformat(end) + timedelta(microseconds=1)
                        _infer_policy(db, session_id=session_id, launch_seq=launch_seq,
                                      at=boundary.isoformat(sep=" ", timespec="microseconds"), cause=None)
    exited = db.exec_driver_sql(
        "SELECT launch_seq, at FROM factory_hosted_exits WHERE session_id = ?", (session_id,),
    ).first()
    if exited is not None:
        _close_window(db, session_id=session_id, launch_seq=exited.launch_seq, at=exited.at)
    # Compact emitted no journal event. Only a live full projection corroborates that receipt.
    hook = db.exec_driver_sql("""
        SELECT h.launch_seq, h.last_received_at FROM factory_claude_hook_state h
        JOIN factory_session_rows r USING(session_id)
        WHERE h.session_id = ? AND json_extract(r.projection, '$.watch_level') = 'full'
    """, (session_id,)).first()
    if hook is not None and (exited is None or exited.launch_seq != hook.launch_seq):
        _close_window(db, session_id=session_id, launch_seq=hook.launch_seq, at=hook.last_received_at)
        db.exec_driver_sql("""
            UPDATE factory_claude_hook_state SET last_accepted_at = coalesce(last_accepted_at, last_received_at)
            WHERE session_id = ?
        """, (session_id,))
    # Managed and independent outages could share a primary key. Remove only the managed component.
    for start in managed_starts:
        if start in independent_ends:
            db.exec_driver_sql("""
                UPDATE factory_measurement_gaps SET ended_at = ? WHERE session_id = ? AND began_at = ?
            """, (independent_ends[start], session_id, start))
        else:
            db.exec_driver_sql("DELETE FROM factory_measurement_gaps WHERE session_id = ? AND began_at = ?",
                               (session_id, start))


def _upgrade_history(db) -> None:
    db.exec_driver_sql(f"""
        INSERT INTO {_POLICIES}(session_id, launch_seq, at, event_sequence, cause)
        SELECT session_id, launch_seq, at, coalesce(event_sequence, -1),
          CASE WHEN NOT settings_truncated AND json_extract(settings, '$.disableAllHooks') = 1 THEN 'all_hooks_off'
               WHEN NOT settings_truncated AND json_extract(settings, '$.allowManagedHooksOnly') = 1 THEN 'managed_hooks_only' END
        FROM factory_claude_managed_settings
    """)
    db.exec_driver_sql("""
        UPDATE factory_claude_hook_state AS h SET last_accepted_at = (
          SELECT max(e.at) FROM factory_events e WHERE e.session_id = h.session_id AND e.seq > h.launch_seq
            AND e.source = 'hook' AND NOT coalesce(json_extract(e.data, '$.historical'), 0)
            AND NOT coalesce(json_extract(e.data, '$.after_process_exit'), 0)
            AND NOT coalesce(json_extract(e.data, '$.after_conversation_end'), 0)
            AND NOT coalesce(json_extract(e.data, '$.after_turn_end'), 0)
        )
    """)
    sessions = db.exec_driver_sql("""
        SELECT DISTINCT e.session_id FROM factory_events e JOIN factory_session_rows r USING(session_id)
        WHERE e.kind = 'adapter.degraded' AND e.source = 'agent_view'
    """).scalars()
    for session_id in sessions:
        _backfill_session(db, session_id=session_id)


def _turn_view(*, managed: bool) -> None:
    condition = f"""AND NOT EXISTS (SELECT 1 FROM {_VIEW} m WHERE m.session_id=f.session_id
        AND m.began_at <= f.ended_at AND m.ended_at > f.began_at AND m.began_at < m.ended_at)""" if managed else ""
    op.execute("DROP VIEW factory_turn_records")
    op.execute(f"""
        CREATE VIEW factory_turn_records AS SELECT f.session_id, f.harness_session_id, f.conversation_index,
          f.turn_index, f.schema_version, f.opened_by, f.began_at, f.ended_at,
          coalesce(max(0,c.working),f.working_seconds) AS working_seconds,
          f.waiting_on_person_seconds, coalesce(max(0,c.idle),f.idle_gap_seconds) AS idle_gap_seconds,
          f.interrupted, f.source, (f.complete AND NOT EXISTS (
            SELECT 1 FROM factory_measurement_gaps g WHERE g.session_id=f.session_id
            AND g.began_at <= f.ended_at AND g.ended_at >= f.began_at) {condition}) AS complete, f.compactions
        FROM factory_turn_record_facts f LEFT JOIN factory_turn_clocks c
          ON c.session_id=f.session_id AND c.turn_index=f.turn_index AND c.ended_at=f.ended_at
    """)


def upgrade() -> None:
    op.create_table(
        _POLICIES,
        sa.Column("session_id", sa.String(), sa.ForeignKey("factory_session_records.session_id", ondelete="CASCADE"), primary_key=True),
        sa.Column("launch_seq", sa.Integer(), primary_key=True),
        sa.Column("at", sa.DateTime(), primary_key=True),
        sa.Column("event_sequence", sa.Integer(), nullable=False),
        sa.Column("cause", sa.String()),
    )
    op.create_table(
        _WINDOWS,
        sa.Column("session_id", sa.String(), sa.ForeignKey("factory_session_rows.session_id", ondelete="CASCADE"), primary_key=True),
        sa.Column("launch_seq", sa.Integer(), primary_key=True),
        sa.Column("began_at", sa.DateTime(), primary_key=True),
        sa.Column("ended_at", sa.DateTime()),
    )
    op.add_column("factory_claude_hook_state", sa.Column("last_accepted_at", sa.DateTime()))
    _upgrade_history(op.get_bind())
    op.execute(f"""
        CREATE VIEW {_VIEW} AS SELECT w.session_id, w.launch_seq,
          max(w.began_at,p.at) AS began_at,
          min(coalesce(w.ended_at,'9999-12-31 23:59:59.999999'), coalesce(
            (SELECT min(q.at) FROM {_POLICIES} q WHERE q.session_id=p.session_id
             AND q.launch_seq=p.launch_seq AND q.at>p.at),'9999-12-31 23:59:59.999999')) AS ended_at
        FROM {_WINDOWS} w JOIN {_POLICIES} p USING(session_id,launch_seq) WHERE p.cause IS NOT NULL
    """)
    _turn_view(managed=True)


def downgrade() -> None:
    db = op.get_bind()
    # The older store uses inclusive, finite endpoints. Materialize the coverage it knows at downgrade.
    now = datetime.now(UTC).replace(tzinfo=None)
    for sid, start, end in db.exec_driver_sql(f"SELECT session_id, began_at, ended_at FROM {_VIEW} WHERE began_at<ended_at"):
        end = (min(now, datetime.fromisoformat(end)) - timedelta(microseconds=1)).isoformat(sep=" ", timespec="microseconds")
        if start <= end:
            db.exec_driver_sql("""
                INSERT INTO factory_measurement_gaps(session_id,began_at,ended_at) VALUES (?,?,?)
                ON CONFLICT(session_id,began_at) DO UPDATE SET ended_at=max(ended_at,excluded.ended_at)
            """, (sid, start, end))
    _turn_view(managed=False)
    op.execute(f"DROP VIEW {_VIEW}")
    op.drop_column("factory_claude_hook_state", "last_accepted_at")
    op.drop_table(_WINDOWS)
    op.drop_table(_POLICIES)
