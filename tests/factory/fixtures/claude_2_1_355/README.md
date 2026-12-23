# Claude Code 2.1.355: messages between sessions

TLDR; Claude Code puts another session's message, and its own notices about one, to the agent as a prompt, and fires UserPromptSubmit for it as for a prompt the user types. A message that comes while a turn runs fires its hook at that turn's next step, under the running turn's `prompt_id`. One that comes at an idle session gets a new `prompt_id`.

Each `<run>.jsonl` holds the hook inputs of one session in the order Claude Code fired them, with each hook's time in whole seconds from the run's first prompt. Long waits between two turns are part of the times. The working folder and the scratch folder are scrubbed to `/probe/...`, the home folder to `/Users/probe`, and the sessions' names to `probe-...`.

- `idle`: a user's prompt, then a message from another session at the idle prompt.
- `midturn`: a user's prompt that runs two Bash commands, and a message that comes between them. The second command and the Stop carry the same `prompt_id` as both prompts.
- `dialog`: a message sent while a permission dialog shows. Its hook fires only after the user answered the dialog.
- `sends`: a message to a session by name, one to a name no session has, and a subscription to a session's next idle, with the idle notice that followed.
- `held_then_denied`: a message the other session held, whose user then denied it, with the notice of each.
- `teammate`: a message to the session's own teammate, whose response has a `routing` part.
- `rewritten`: a message whose recipient a PreToolUse hook changed to the session's socket, which the PostToolUse hook then reports.
