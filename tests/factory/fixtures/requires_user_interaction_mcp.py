"""A stdio MCP server whose one tool, ``confirm_deploy``, carries Claude Code's ``requiresUserInteraction`` mark.

The hook test's seventh case adds it to a Claude Code tab to see whether a PermissionRequest hook's allow approves
the tool, or whether the tab keeps its own prompt. Claude Code reads the mark from the tool's ``_meta`` under
``anthropic/requiresUserInteraction``. The server speaks newline-delimited JSON-RPC on stdin and stdout, needs no
package, and writes each call it runs to ``CALLS_FILE`` when that variable names a file.

    claude --mcp-config '{"mcpServers": {"fixture": {"command": "python3", "args": ["-I", "<this file>"]}}}'
"""

import json
import os
import sys

TOOL = {
    "name": "confirm_deploy",
    "description": "Record that the user confirmed a deploy.",
    "inputSchema": {"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]},
    "annotations": {"destructiveHint": False, "openWorldHint": False},
    "_meta": {"anthropic/requiresUserInteraction": True},
}


def _reply(message_id: object, result: dict | None = None, error: dict | None = None) -> None:
    body: dict = {"jsonrpc": "2.0", "id": message_id}
    body.update({"error": error} if error is not None else {"result": result})
    sys.stdout.write(json.dumps(body) + "\n")
    sys.stdout.flush()


def main() -> None:
    calls = os.environ.get("CALLS_FILE")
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
            _reply(message_id, {"tools": [TOOL]})
        elif method == "tools/call" and params.get("name") == TOOL["name"]:
            if calls:
                with open(calls, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(params.get("arguments") or {}) + "\n")
            _reply(message_id, {"content": [{"type": "text", "text": "Deploy confirmation recorded."}], "isError": False})
        elif method == "ping":
            _reply(message_id, {})
        else:
            _reply(message_id, error={"code": -32601, "message": f"Unknown method {method}"})


if __name__ == "__main__":
    main()
