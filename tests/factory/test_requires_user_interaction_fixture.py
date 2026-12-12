"""The hook test's seventh case runs ``fixtures/requires_user_interaction_mcp.py`` in a dev's Claude Code tab. These
checks keep the fixture speaking MCP over stdio, with the mark Claude Code reads on its one tool."""

import json
import subprocess
import sys
from pathlib import Path

FIXTURE = Path(__file__).parent / "fixtures" / "requires_user_interaction_mcp.py"


def _session(*requests: dict, calls: Path) -> list[dict]:
    lines = "".join(json.dumps(request) + "\n" for request in requests)
    done = subprocess.run(
        [sys.executable, "-I", str(FIXTURE)], input=lines, capture_output=True, text=True, timeout=30,
        env={"CALLS_FILE": str(calls)}, check=True,
    )
    return [json.loads(line) for line in done.stdout.splitlines()]


def test_the_fixture_lists_one_tool_with_the_mark_and_logs_each_call(tmp_path):
    calls = tmp_path / "calls.jsonl"
    initialize, listed, called, unknown = _session(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
         "params": {"name": "confirm_deploy", "arguments": {"target": "staging"}}},
        {"jsonrpc": "2.0", "id": 4, "method": "resources/list"},
        calls=calls,
    )
    assert initialize["result"]["protocolVersion"] == "2025-06-18"
    tool, = listed["result"]["tools"]
    assert (tool["name"], tool["_meta"]) == ("confirm_deploy", {"anthropic/requiresUserInteraction": True})
    assert "readOnlyHint" not in tool["annotations"]
    assert called["result"]["isError"] is False
    assert unknown["error"]["code"] == -32601
    assert calls.read_text().splitlines() == ['{"target": "staging"}']
