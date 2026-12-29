"""The harness calls these two entry points of anton's MCP wiring module."""
from __future__ import annotations

from anton.core.mcp import wiring


def test_antons_wiring_has_the_entry_points_the_harness_calls():
    # No other test runs the discovery call, so a rename in anton would
    # otherwise fail only at turn time.
    assert callable(wiring.discover_mcp_tools_async)
    assert callable(wiring.close_mcp_sessions)
