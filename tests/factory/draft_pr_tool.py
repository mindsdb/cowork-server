"""``pr_create_draft`` offered to Build and Debug, for the tests that offer it or take it away. The fake also offers
it on Anton, which the real tool (``mcp_tools.PR_CREATE_DRAFT``) leaves out, so the sign-off both-ways run keeps the
cells it captured."""

import pytest

from cowork.factory import mcp_tools


class DraftPrTool:
    """The draft PR tool, offered to Build and Debug on every harness, Anton included."""

    def offered_to(self, *, flow_agent, harness, work_item_id) -> bool:
        return flow_agent in ("build", "debug")

    def allows(self, scope) -> bool:
        return self.offered_to(flow_agent=scope.flow_agent, harness=scope.harness, work_item_id=scope.work_item_id)


def offer_draft_pr(monkeypatch: pytest.MonkeyPatch, *, offered: bool) -> None:
    """Offer Build and Debug the draft PR tool, or offer it to no agent."""
    if offered:
        monkeypatch.setitem(mcp_tools.TOOLS, "pr_create_draft", DraftPrTool())
    else:
        monkeypatch.delitem(mcp_tools.TOOLS, "pr_create_draft", raising=False)
