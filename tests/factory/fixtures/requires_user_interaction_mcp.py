"""A stdio MCP server with two tools that differ only in Claude Code's ``requiresUserInteraction`` mark.

A dev adds it to a Claude Code tab to see whether a PermissionRequest hook's allow approves an MCP tool that needs
the user, or whether the tab keeps its own prompt. ``confirm_deploy`` carries the mark, which Claude Code reads from
the tool's ``_meta`` under ``anthropic/requiresUserInteraction``; ``confirm_plain`` is the same tool without it.
Claude Code 2.1.337 offers an empty suggestion list in ``confirm_deploy``'s PermissionRequest and keeps its prompt
after a hook's allow, and offers a rule in ``confirm_plain``'s, whose prompt a hook's allow closes. The recording
``claude_2_1_337/M3.jsonl`` calls both.

The server speaks newline-delimited JSON-RPC on stdin and stdout, needs no package, and writes each call it runs,
with the tool's name, to ``CALLS_FILE`` when that variable names a file.

    claude --mcp-config '{"mcpServers": {"fixture": {"command": "python3", "args": ["-I", "<this file>"]}}}'
"""

import json
import os
import sys

INPUT_SCHEMA = {"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]}
TOOLS = [
    {
        "name": "confirm_deploy",
        "description": "Record that the user confirmed a deploy.",
        "inputSchema": INPUT_SCHEMA,
        "annotations": {"destructiveHint": False, "openWorldHint": False},
        "_meta": {"anthropic/requiresUserInteraction": True},
    },
    {
        "name": "confirm_plain",
        "description": "Record that the user confirmed a deploy, with no requiresUserInteraction mark.",
        "inputSchema": INPUT_SCHEMA,
        "annotations": {"destructiveHint": False, "openWorldHint": False},
    },
]


def _reply(message_id: object, result: dict | None = None, error: dict | None = None) -> None:
    body: dict = {"jsonrpc": "2.0", "id": message_id}
    body.update({"error": error} if error is not None else {"result": result})
    sys.stdout.write(json.dumps(body) + "\n")
    sys.stdout.flush()


def main() -> None:
    calls = os.environ.get("CALLS_FILE")
    names = {tool["name"] for tool in TOOLS}
    for line in sys.stdin:
        if not line.strip():
            continue
        message = json.loads(line)
        method, message_id = message.get("method"), message.get("id")
        if message_id is None:
            continue
        params = message.get("params") or {}
        if method == "initialize":
            _reply(message_id, {"protocolVersion": params.get("protocolVersion") or "2025-06-18",
                                "capabilities": {"tools": {"listChanged": False}},
                                "serverInfo": {"name": "fixture", "version": "1.0.0"}})
        elif method == "tools/list":
            _reply(message_id, {"tools": TOOLS})
        elif method == "tools/call" and params.get("name") in names:
            if calls:
                with open(calls, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"tool": params["name"], **(params.get("arguments") or {})}) + "\n")
            _reply(message_id, {"content": [{"type": "text", "text": "Deploy confirmation recorded."}], "isError": False})
        elif method == "ping":
            _reply(message_id, {})
        else:
            _reply(message_id, error={"code": -32601, "message": f"Unknown method {method}"})


if __name__ == "__main__":
    main()
