"""A dev runs ``fixtures/requires_user_interaction_mcp.py`` in a Claude Code tab to see whether a hook's allow
approves an MCP tool marked ``requiresUserInteraction``, beside the same tool unmarked. These checks keep the fixture
speaking MCP over stdio, with the mark Claude Code reads on one tool and not on the other."""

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


def test_the_fixture_lists_a_marked_and_a_plain_tool_and_logs_each_call(tmp_path):
    calls = tmp_path / "calls.jsonl"
    initialize, listed, deployed, plain, unknown = _session(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
         "params": {"name": "confirm_deploy", "arguments": {"target": "staging"}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
         "params": {"name": "confirm_plain", "arguments": {"target": "staging"}}},
        {"jsonrpc": "2.0", "id": 5, "method": "resources/list"},
        calls=calls,
    )
    assert initialize["result"]["protocolVersion"] == "2025-06-18"
    marked, unmarked = listed["result"]["tools"]
    assert (marked["name"], marked["_meta"]) == ("confirm_deploy", {"anthropic/requiresUserInteraction": True})
    assert unmarked["name"] == "confirm_plain" and "_meta" not in unmarked
    assert (unmarked["inputSchema"], unmarked["annotations"]) == (marked["inputSchema"], marked["annotations"])
    assert "readOnlyHint" not in marked["annotations"]
    assert deployed["result"]["isError"] is False and plain["result"]["isError"] is False
    assert unknown["error"]["code"] == -32601
    assert calls.read_text().splitlines() == [
        '{"tool": "confirm_deploy", "target": "staging"}', '{"tool": "confirm_plain", "target": "staging"}',
    ]
