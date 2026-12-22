# Claude Code 2.1.355: one permission prompt per run

TLDR; Claude Code 2.1.355 fires the PermissionRequest hook as a permission dialog opens and a `permission_prompt` notification about 6 seconds later, for a built-in tool, a claude.ai connector's read and write tools, and an MCP tool its server marks `requiresUserInteraction` alike.

Each run is one interactive session, in the format `test_claude_2_1_337_recordings` reads: `<run>.jsonl` holds each hook's input in order, with its time in seconds from the run's first hook. The runs hold no transcript, since the probe denied every prompt in the Terminal with Esc.

The probe started Claude Code 2.1.355 in a pty of 120 by 32 cells, outside any repository, with project hooks that logged every event and no matcher, so it ran none of the user's own hooks. Each run asked the model for one tool call.

- `bash`: a Bash `touch` of a file outside the working folder, whose request offers an `addDirectories` rule and `acceptEdits`.
- `connector_read`: the claude.ai Claude Docs connector's `guide` tool, whose `mcp_server.source` is `claudeai` and whose request offers an `addRules` rule for the tool.
- `connector_write`: the same connector's `create` tool, after a ToolSearch that loaded it, with the same kind of rule.
- `requires_user_interaction`: a fixture server's `confirm_card`, which its server marks `requiresUserInteraction`, after a ToolSearch that loaded it. Its request offers an empty `permission_suggestions` list.

The scrub maps the run's folder to `/probe/work`, the probe's folder to `/probe`, the session's scratch folder to `/probe/scratchpad` and the home folder to `/Users/probe`. Session ids, prompt ids and tool use ids stay, as in `claude_2_1_337`.
