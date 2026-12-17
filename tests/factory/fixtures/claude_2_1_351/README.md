# Claude Code 2.1.351: two parallel asks answered out of order

TLDR; Claude Code 2.1.351 runs a PermissionRequest hook for each of two parallel tool calls at once, and it applies each hook's answer to its own call in the order the answers arrive. An allow for the newer call runs that call while the older call's dialog stays on screen.

Each run is one interactive session, in the format `test_claude_2_1_337_recordings` reads. `<run>.jsonl` holds each hook's input in order, with its time in seconds from SessionStart. A PermissionRequest line also holds the decision its hook printed (`decision`), the time it printed it (`t_decided`) and the steps the holding hook logged (`hook_seen`). `<run>_transcript.jsonl` holds the transcript's `permission-mode` lines, the tool calls, their hook decisions and results, the closing reply and the turn's `turn_duration` line.

The probe started `claude --setting-sources project,local --permission-mode manual --model sonnet` in a plain terminal. The project's PermissionRequest hook held each request until the probe wrote its answer, and every answer was `{"hookSpecificOutput": {"hookEventName": "PermissionRequest", "decision": {"behavior": "allow"}}}`. Each Read named a file outside the working folder, so each call asked.

- `two_reads_newer_first`: the model read `alpha` and then `beta` in one message. The probe allowed the newer request (`beta`) at 24.48 s, and Claude Code ran `beta` at once while the `alpha` dialog stayed on screen. The probe allowed `alpha` at 51.97 s, and Claude Code ran it and ended the turn.
- `two_reads_older_first`: the same prompt, with the older request (`alpha`) allowed first. This run is the control.
- `twin_reads_newer_first`: the model read `alpha` twice in one message. Both requests arrived at once with the same `tool_input`, and the newer one was allowed first. The transcript's `hook_permission_decision` names the second tool call as the one that ran first.

A PermissionRequest input carries no `tool_use_id`. Only arrival order and the `tool_input` tie a request to its PreToolUse, and twin calls share the same `tool_input`.

The scrub maps the run's folder to `/probe/work`, the outside files to `/probe/outside`, the session's scratch folder to `/probe/scratchpad` and the home folder to `/Users/probe`. The transcripts drop the API request ids (`requestId`, `requestRef`) and the message ids. Session ids and prompt ids stay, as in `claude_2_1_337`.
