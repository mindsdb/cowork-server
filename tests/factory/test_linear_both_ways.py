"""Replay 20 agent scenarios, and compare each with the recorded base and with what the Linear tools should do."""

import json
from pathlib import Path

import pytest

from cowork.factory.connector_reads import LINEAR_TEAM_MISSING
from tests.factory.both_ways_linear import CASES, CREATE, FREE, caller, scenario  # noqa: F401

BASE_COMMIT = "926b330d046b78484c0ac231296b3f8a83ebe531"


def recorded_cases(commit):
    path = Path(__file__).parent / "fixtures" / f"linear_writes_both_ways_{commit[:9]}.json"
    capture = json.loads(path.read_text())
    assert capture["commit"] == commit and set(capture["cases"]) == set(CASES)
    return capture["cases"]


BASE = recorded_cases(BASE_COMMIT)
TICKET = {"title": "Edited retry ticket", "description": CREATE["description"], "priority": 0, "parent": None}
PART = {"title": "Retry with backoff", "description": "Part a of ENG-12. Repositories: .", "priority": 0, "parent": "ENG-12"}
# The two native prompts previously fell back to the terminal. The third terminal case is an older version
# intentionally taking its native prompt first; letting the tool run still leaves a Cowork approval unanswered.
EXPECTED = {
    "parent_allow": (["ok"], "answered", [TICKET]),
    "parent_deny": (["ask_denied"], "answered", []),
    "update_allow": (["ok"], "answered", ["status Done"]),
    "update_deny": (["ask_denied"], "answered", []),
    "update_timeout": (["no_answer"], "expired", []),
    "auto_cannot_approve": (["auto 422", "ask_denied"], "answered", []),
    "native_allow": (["allow", "ok"], "answered", [TICKET]),
    "native_deny": (["deny"], "answered", []),
    "terminal_only": (["terminal", "no_answer"], "expired", []),
    "concurrent_create": (["not_allowed", "ok"], "answered", [TICKET]),
    "foreign_update": (["not_allowed"], None, []),
    "missing_team": ([LINEAR_TEAM_MISSING], None, []),
    "ambiguous_account": (["connection_ambiguous"], None, []),
    "split_group": (["ok"], "answered", [PART]),
    "combined_part": (["invalid_argument: part_label names no part of the approved split"], "open", []),
    "read_after_deny": (["ok", "ask_denied", "ok"], "answered", []),
}
#: The cases whose request the call's deadline keeps as a card in the Inbox: a Claude Code agent's. A Codex engine
#: agent's request (``update_timeout``) is never kept.
KEPT_AT_DEADLINE = {"terminal_only"}


@pytest.mark.parametrize("case", CASES)
async def test_each_linear_gate_and_ordinary_read(case, caller, factory_work_item_project, monkeypatch):
    before = BASE[case]
    after = await scenario(case=case, caller=caller, project=factory_work_item_project, monkeypatch=monkeypatch)
    if case in FREE and case != "read_after_deny":
        assert after == before == {"results": ["ok"], "cards": [], "writes": []}
        return
    assert "Unknown tool" in before["results"] and before["writes"] == []
    results, state, writes = EXPECTED[case]
    cards = [{"kind": "reaches_people", "state": state}] if state else []
    if case in KEPT_AT_DEADLINE:
        cards.append({"kind": "kept_ask", "state": "open"})
    assert after == {"results": results, "cards": cards, "writes": writes}
    if case == "read_after_deny":
        # Both the same reads succeed, one while the write waits and one after the user declines.
        assert before["results"].count("ok") == after["results"].count("ok") == 2
