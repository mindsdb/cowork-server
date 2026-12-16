"""The same 20 agent scenarios execute against the merge-base fixture and the current server."""

import json
from pathlib import Path

import pytest

from tests.factory.both_ways_linear import CASES, FREE, caller, scenario  # noqa: F401

BASE_COMMIT = "926b330d046b78484c0ac231296b3f8a83ebe531"
BASE = json.loads((Path(__file__).parent / "fixtures" / f"linear_writes_both_ways_{BASE_COMMIT[:9]}.json").read_text())
# The two native prompts previously fell back to the terminal. The third terminal case is an older version
# intentionally taking its native prompt first; letting the tool run still leaves a Cowork approval unanswered.
EXPECTED = {
    "parent_allow": (["ok"], "answered", ["create Edited retry ticket"]),
    "parent_deny": (["ask_denied"], "answered", []),
    "update_allow": (["ok"], "answered", ["status Done"]),
    "update_deny": (["ask_denied"], "answered", []),
    "update_timeout": (["no_answer"], "withdrawn", []),
    "auto_cannot_approve": (["auto 422", "ask_denied"], "answered", []),
    "native_allow": (["allow", "ok"], "answered", ["create Edited retry ticket"]),
    "native_deny": (["deny"], "answered", []),
    "terminal_only": (["terminal", "no_answer"], "withdrawn", []),
    "concurrent_create": (["not_allowed", "ok"], "answered", ["create Edited retry ticket"]),
    "foreign_update": (["not_allowed"], None, []),
    "missing_team": (["out_of_scope"], None, []),
    "ambiguous_account": (["connection_ambiguous"], None, []),
    "split_group": (["ok"], "answered", ["create Retry with backoff"]),
    "combined_part": (["invalid_argument"], "open", []),
    "read_after_deny": (["ok", "ask_denied", "ok"], "answered", []),
}


@pytest.mark.parametrize("case", CASES)
async def test_each_linear_gate_and_ordinary_read(case, caller, factory_work_item_project, monkeypatch):
    before = BASE["cases"][case]
    assert BASE["commit"] == BASE_COMMIT and set(BASE["cases"]) == set(CASES)
    after = await scenario(case=case, caller=caller, project=factory_work_item_project, monkeypatch=monkeypatch)
    if case in FREE and case != "read_after_deny":
        assert after == before == {"results": ["ok"], "cards": [], "writes": []}
        return
    assert "Unknown tool" in before["results"] and before["writes"] == []
    results, state, writes = EXPECTED[case]
    cards = [{"kind": "reaches_people", "state": state}] if state else []
    assert after == {"results": results, "cards": cards, "writes": writes}
    if case == "read_after_deny":
        # Both the same reads succeed, one while the write waits and one after the user declines.
        assert before["results"].count("ok") == after["results"].count("ok") == 2
