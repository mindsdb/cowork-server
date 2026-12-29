# Claude Code 2.1.355 recordings

TLDR; This folder holds three sets of Claude Code 2.1.355 runs: permission prompts (`bash`, `connector_read`, `connector_write`, `requires_user_interaction`), messages between sessions (`idle`, `midturn`, `dialog`, `sends`, `held_then_denied`, `teammate`, `rewritten`) and turns Claude Code opens by itself (`scheduled`, `cron_due_midturn`, `task_ends_midturn`, `autonomous_loop`). Each set's section says how it was recorded.

## Permission prompts: one per run

Claude Code 2.1.355 fires the PermissionRequest hook as a permission dialog opens and a `permission_prompt` notification about 6 seconds later, for a built-in tool, a claude.ai connector's read and write tools, and an MCP tool its server marks `requiresUserInteraction` alike.

Each run is one interactive session, in the format `test_claude_2_1_337_recordings` reads: `<run>.jsonl` holds each hook's input in order, with its time in seconds from the run's first hook. The runs hold no transcript, since the probe denied every prompt in the Terminal with Esc.

The probe started Claude Code 2.1.355 in a pty of 120 by 32 cells, outside any repository, with project hooks that logged every event and no matcher, so it ran none of the user's own hooks. Each run asked the model for one tool call.

- `bash`: a Bash `touch` of a file outside the working folder, whose request offers an `addDirectories` rule and `acceptEdits`.
- `connector_read`: the claude.ai Claude Docs connector's `guide` tool, whose `mcp_server.source` is `claudeai` and whose request offers an `addRules` rule for the tool.
- `connector_write`: the same connector's `create` tool, after a ToolSearch that loaded it, with the same kind of rule.
- `requires_user_interaction`: a fixture server's `confirm_card`, which its server marks `requiresUserInteraction`, after a ToolSearch that loaded it. Its request offers an empty `permission_suggestions` list.

The scrub maps the run's folder to `/probe/work`, the probe's folder to `/probe`, the session's scratch folder to `/probe/scratchpad` and the home folder to `/Users/probe`. Session ids, prompt ids and tool use ids stay, as in `claude_2_1_337`.

## Messages between sessions

Claude Code puts another session's message, and its own notices about one, to the agent as a prompt, and fires UserPromptSubmit for it as for a prompt the user types. A message that comes while a turn runs fires its hook at that turn's next step, under the running turn's `prompt_id`. One that comes at an idle session gets a new `prompt_id`.

Each `<run>.jsonl` holds the hook inputs of one session in the order Claude Code fired them, with each hook's time in whole seconds from the run's first prompt. Long waits between two turns are part of the times. The working folder and the scratch folder are scrubbed to `/probe/...`, the home folder to `/Users/probe`, and the sessions' names to `probe-...`.

- `idle`: a user's prompt, then a message from another session at the idle prompt.
- `midturn`: a user's prompt that runs two Bash commands, and a message that comes between them. The second command and the Stop carry the same `prompt_id` as both prompts.
- `dialog`: a message sent while a permission dialog shows. Its hook fires only after the user answered the dialog.
- `sends`: a message to a session by name, one to a name no session has, and a subscription to a session's next idle, with the idle notice that followed.
- `held_then_denied`: a message the other session held, whose user then denied it, with the notice of each.
- `teammate`: a message to the session's own teammate, whose response has a `routing` part.
- `rewritten`: a message whose recipient a PreToolUse hook changed to the session's socket, which the PostToolUse hook then reports.

## Turns Claude Code opens by itself

Claude Code submits a prompt of its own when a background task ends and when a scheduled wakeup or cron comes due, and fires UserPromptSubmit for it as for a prompt the user types. A background task's prompt starts with `<task-notification>`. A scheduled prompt is the scheduled text alone, and only the `session_crons` list of the Stop before it says that it was scheduled. Each such prompt has a new `prompt_id`, except a notice of a task that ends while a turn runs, which carries that turn's.

The probe ran each session in a pty with project hooks for SessionStart, UserPromptSubmit, PostToolUse and Stop, and typed one prompt. The files have the format and the scrub of the messages between sessions above, and the folder of the background tasks' output is scrubbed to `/probe/tmp`.

- `scheduled`: a background command, a one-shot wakeup and a cron that repeats each minute, set in the first turn. The task ends first, then the cron, the wakeup and the cron twice more come due.
- `cron_due_midturn`: a cron that comes due while the first turn runs. Its prompt follows that turn's Stop at once, and the Stop lists it.
- `task_ends_midturn`: a background command that ends between two steps of the running turn.
- `autonomous_loop`: a wakeup whose prompt is `<<autonomous-loop-dynamic>>`, set again at each firing. Claude Code puts a text of its own in its place, whose first line is `# Autonomous loop check` at the first firing and `# Autonomous loop tick (dynamic pacing)` at each later one. The files keep only that first line.
