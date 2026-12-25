"""Carry anonymous OTLP tool counts and their matching hook counts across the schema boundary."""

import json
from collections import Counter

from sqlalchemy.engine import Connection


# Keep this revision independent of future changes to the native tool allowlist.
# Only published Claude Code built-ins can become named telemetry counters.
# Task is the older name for Agent. New or custom tools share the other counter.
_NAMED_BUCKETS = frozenset({
    "mcp", "Agent", "Artifact", "AskUserQuestion", "Bash", "CronCreate", "CronDelete", "CronList", "Edit",
    "EndConversation", "EnterPlanMode", "EnterWorktree", "ExitPlanMode", "ExitWorktree", "Glob", "Grep",
    "ListAgents", "ListMcpResourcesTool", "ListPlugins", "ListSkills", "LSP", "Monitor", "NotebookEdit",
    "PowerShell", "propose_skills", "PushNotification", "Read", "ReadMcpResourceTool", "RemoteTrigger",
    "REPL", "ReportFindings", "ScheduleWakeup", "SearchPlugins", "SearchSkills", "SendFeedback", "SendMessage",
    "SendUserFile", "ShareOnboardingGuide", "Skill", "SubagentHandback", "SuggestPluginInstall", "SuggestSkills",
    "Task", "TaskCreate", "TaskGet", "TaskList", "TaskOutput", "TaskStop", "TaskUpdate", "TodoWrite", "ToolSearch",
    "WaitForMcpServers", "WebFetch", "WebSearch", "Workflow", "Write",
})


def reconcile_tool_counts(db: Connection, *, upgrade: bool) -> None:
    # Only turns with anonymous receiver events differ between the two projections.
    groups = db.exec_driver_sql("""
        SELECT r.session_id, json_extract(e.data,'$.turn_index') AS idx, json_extract(e.data,'$.tool_name') AS name,
               count(*) AS reports, sum(NOT json_extract(e.data,'$.success')) AS failures,
               sum(json_extract(e.data,'$.measurement_source') IS NOT 'hook') AS old_reports,
               sum((json_extract(e.data,'$.measurement_source') IS NOT 'hook') AND NOT json_extract(e.data,'$.success')) AS old_failures
        FROM factory_claude_tool_receipts r JOIN factory_events e ON e.seq=r.event_seq
        WHERE json_extract(e.data,'$.tool_use_id') IS NULL AND json_extract(e.data,'$.turn_index') IS NOT NULL
        GROUP BY r.session_id, idx, name
    """)
    for session_id, turn, name, reports, failures, old_reports, old_failures in groups:
        if name == "other":
            placeholders = ",".join("?" for _ in _NAMED_BUCKETS)
            condition, names = f"name NOT IN ({placeholders})", tuple(_NAMED_BUCKETS)
        else:
            condition, names = "name=?", (name,)
        existing = db.exec_driver_sql(f"""
            SELECT name, count(*), sum(failed) FROM factory_measurement_tool_observations
            WHERE session_id=? AND turn_index=? AND {condition} AND source='hook' GROUP BY name
        """, (session_id, turn, *names)).all()
        hooks = sum(count for _, count, _ in existing)
        hook_failures = sum(failed for _, _, failed in existing)
        if upgrade:
            # A hook-opened turn with only a suppressed tool can still have no rollup when we upgrade.
            db.exec_driver_sql("""INSERT INTO factory_turn_rollups(session_id,turn_index)
                                  VALUES (?,?) ON CONFLICT DO NOTHING""", (session_id, turn))
            db.exec_driver_sql("""INSERT INTO factory_claude_unkeyed_tool_counts
                (session_id,turn_index,name,hooks,hook_failures,reports,report_failures) VALUES (?,?,?,?,?,?,?)""",
                (session_id, turn, name, hooks, hook_failures, reports, failures))
        # Freeze the projection at this revision so later application changes cannot alter a migration.
        remaining_hooks = max(0, hooks - reports)
        count = reports + remaining_hooks
        failed = failures + min(remaining_hooks, max(0, hook_failures - failures))
        sign = 1 if upgrade else -1
        changes = Counter({name: count - old_reports})
        for original, n_hooks, _ in existing:
            changes[original] -= n_hooks
        failure_delta = sign * (failed - hook_failures - old_failures)
        if not any(changes.values()) and failure_delta == 0:
            continue
        for table, where, params in (
            ("factory_turn_rollups", "session_id=? AND turn_index=?", (session_id, turn)),
            ("factory_run_rollups", "session_id=?", (session_id,)),
        ):
            row = db.exec_driver_sql(f"SELECT tool_calls,tool_failures FROM {table} WHERE {where}", params).first()
            if row is None:
                continue
            calls = json.loads(row.tool_calls)
            for tool, delta in changes.items():
                if delta:
                    calls[tool] = calls.get(tool, 0) + sign * delta
                    if not calls[tool]:
                        del calls[tool]
            db.exec_driver_sql(f"UPDATE {table} SET tool_calls=?,tool_failures=? WHERE {where}",
                               (json.dumps(calls), (row.tool_failures or 0) + failure_delta, *params))
