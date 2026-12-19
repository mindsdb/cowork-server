"""Project Claude's hook and telemetry observations into logical tool calls."""

from sqlalchemy import Integer, cast, func
from sqlmodel import Session, col, select

from cowork.factory.claude_tool_buckets import CLAUDE_TOOL_BUCKETS
from cowork.factory.events import ToolUsed
from cowork.factory.measurement_rollups import add_tool, adjust_tool, tool_counter_name
from cowork.factory.models import ClaudeUnkeyedToolCount, MeasurementToolObservation


def _unkeyed_totals(hooks: int, hook_failures: int, reports: int, report_failures: int) -> tuple[int, int]:
    """Pair anonymous reports one-for-one with same-turn, same-name hooks, preferring matching outcomes."""
    remaining_hooks = max(0, hooks - reports)
    remaining_failures = min(remaining_hooks, max(0, hook_failures - report_failures))
    return reports + remaining_hooks, report_failures + remaining_failures


def _adjust_unpaired(session: Session, session_id: str, turn_index: int, name: str, *,
                     hook_delta: int = 0, report_delta: int = 0, failed: bool) -> None:
    bucket = name if name in CLAUDE_TOOL_BUCKETS else "other"
    group = session.get(ClaudeUnkeyedToolCount, (session_id, turn_index, bucket))
    if group is None:
        if not report_delta:
            adjust_tool(session=session, session_id=session_id, turn_index=turn_index, name=name,
                        count=hook_delta, failures=hook_delta * failed)
            return
        # Allocate fallback state only for turns that receive anonymous telemetry.
        selected = MeasurementToolObservation
        matching = selected.name == bucket if bucket != "other" else col(selected.name).not_in(CLAUDE_TOOL_BUCKETS)
        existing = session.exec(select(selected.name, func.count(), func.sum(cast(selected.failed, Integer))).where(
            selected.session_id == session_id, selected.turn_index == turn_index, matching, selected.source == "hook",
        ).group_by(selected.name)).all()
        group = ClaudeUnkeyedToolCount(session_id=session_id, turn_index=turn_index, name=bucket)
        for original, count, failures in existing:
            group.hooks += count
            group.hook_failures += failures
            if original != bucket:
                # Only anonymous results require shifting an existing hook counter into the receiver's bucket.
                adjust_tool(session=session, session_id=session_id, turn_index=turn_index,
                            name=original, count=-count, failures=None)
                adjust_tool(session=session, session_id=session_id, turn_index=turn_index,
                            name=bucket, count=count, failures=None)
        session.add(group)
    before, before_failed = _unkeyed_totals(group.hooks, group.hook_failures, group.reports, group.report_failures)
    group.hooks += hook_delta
    group.hook_failures += hook_delta * failed
    group.reports += report_delta
    group.report_failures += report_delta * failed
    after, after_failed = _unkeyed_totals(group.hooks, group.hook_failures, group.reports, group.report_failures)
    if after != before or after_failed != before_failed:
        adjust_tool(session=session, session_id=session_id, turn_index=turn_index, name=bucket,
                    count=after - before, failures=after_failed - before_failed)


def observe_tool(*, session: Session, event: ToolUsed, turn_index: int) -> None:
    session_id = event.session_id
    assert session_id is not None
    data = event.data
    name = tool_counter_name(data.tool_name)
    failed = not data.success
    if event.harness == "claude_code" and event.source in {"hook", "otel"}:
        if data.measurement_source is not None and event.source != data.measurement_source:
            return
        if not data.tool_use_id and event.source == "otel" and data.turn_index is not None and data.measurement_source is None:
            _adjust_unpaired(session, session_id, turn_index, name, report_delta=1, failed=failed)
            return
        if data.tool_use_id:
            selected = session.get(MeasurementToolObservation, (session_id, turn_index, data.tool_use_id))
            if selected is None:
                selected = MeasurementToolObservation(session_id=session_id, turn_index=turn_index,
                    tool_use_id=data.tool_use_id, source=event.source, name=name, failed=failed)
                session.add(selected)
                if event.source == "hook":
                    _adjust_unpaired(session, session_id, turn_index, name, hook_delta=1, failed=failed)
                    return
            elif selected.source == "hook" and event.source == "otel":
                _adjust_unpaired(session, session_id, turn_index, selected.name, hook_delta=-1, failed=selected.failed)
                selected.source, selected.name, selected.failed = "otel", name, failed
            else:
                return
    add_tool(session=session, session_id=session_id, turn_index=turn_index, name=name, failed=failed)
