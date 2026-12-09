"""Named tool buckets for Claude’s native telemetry and matching hook counters."""

# Only published Claude Code built-ins can become named telemetry counters.
# Task is the older name for Agent. New or custom tools share the other counter.
CLAUDE_BUILTIN_TOOLS = frozenset({
    "Agent", "Artifact", "AskUserQuestion", "Bash", "CronCreate", "CronDelete", "CronList", "Edit",
    "EndConversation", "EnterPlanMode", "EnterWorktree", "ExitPlanMode", "ExitWorktree", "Glob", "Grep",
    "ListAgents", "ListMcpResourcesTool", "ListPlugins", "ListSkills", "LSP", "Monitor", "NotebookEdit",
    "PowerShell", "propose_skills", "PushNotification", "Read", "ReadMcpResourceTool", "RemoteTrigger",
    "REPL", "ReportFindings", "ScheduleWakeup", "SearchPlugins", "SearchSkills", "SendFeedback", "SendMessage",
    "SendUserFile", "ShareOnboardingGuide", "Skill", "SubagentHandback", "SuggestPluginInstall", "SuggestSkills",
    "Task", "TaskCreate", "TaskGet", "TaskList", "TaskOutput", "TaskStop", "TaskUpdate", "TodoWrite", "ToolSearch",
    "WaitForMcpServers", "WebFetch", "WebSearch", "Workflow", "Write",
})
CLAUDE_TOOL_BUCKETS = CLAUDE_BUILTIN_TOOLS | {"mcp"}
