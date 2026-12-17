"""A minimal kept card, for the tests that build one ask of every kind or plant a card on an agent."""

from datetime import UTC, datetime

from cowork.factory.ask_records import Ask, AskKind, KeptAsk, KeptPlan, KeptShown
from cowork.factory.kept_asks import kept_ask_id


def kept_card(*, original_id: str, ask_id: str | None = None, work_item_id: str | None = None,
              session_id: str | None = None, summary: str = "Approve the plan", original_kind: AskKind = "plan_review",
              shown: KeptShown | None = None) -> Ask:
    """A ``kept_ask`` card that copies ``original_id``, by default a plan that a restart cut off, with Ask again and
    Dismiss."""
    return Ask(
        ask_id=ask_id or kept_ask_id(original_id), kind="kept_ask", work_item_id=work_item_id, session_id=session_id,
        harness="claude_code", summary=summary, answerable_in=["inbox"],
        kept=KeptAsk(kept_from=original_id, original_kind=original_kind, original_opened_at=datetime.now(UTC),
                     cut="restart", shown=shown or KeptPlan(plan="# Plan", plan_truncated=False),
                     actions=["ask_again", "dismiss"]),
    )
