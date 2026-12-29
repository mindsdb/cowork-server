"""What the approval cards of a Factory Anton turn share: a connector tool's (factory_tools), and a publish's and a
shared doc's edit (publish_card).

A card of more than one line is Markdown in the chat and in the Inbox. So each value the agent or an outside service
chose sits in a code fence or a code span that it can't end, and a character that would hide or reshape text shows as
its code point.
"""

from __future__ import annotations

import inspect
import json
import unicodedata
from typing import TYPE_CHECKING, Any

from anton.core.utils.scratchpad import _code_span, _fence, _inert, ask_approval_card

from cowork.common.unshown_text import UNSHOWN_CATEGORIES
from cowork.harnesses.anton_harness.confirm_card import Decision

if TYPE_CHECKING:
    from anton.core.utils.scratchpad import RefusalCause

#: The most of one text a card shows, and the longest a card gets. Anton's own cards in a Factory turn use the same two
#: values. The Inbox can't answer a longer card than ``cowork.coding.redaction.MAX_SANITIZED_STRING_CHARS``.
MAX_TEXT_CHARS = 2_000
MAX_CARD_CHARS = 8_000

#: The buttons' words, by the argument of anton's ``ask_approval_card`` that takes each. An anton that lacks an
#: argument shows its own word on that button. The answers' values are anton's, ``approve`` and ``cancel``.
_BUTTON_LABELS = {"approve_label": "Allow", "cancel_label": "Don't allow"}

_DECISIONS: dict[RefusalCause | None, Decision] = {
    None: "confirmed", "cancelled": "cancelled", "timeout": "timeout", "unanswered_earlier": "timeout",
    "unavailable": "unavailable", "error": "error",
}


def hides_text(*, text: str) -> bool:
    """Whether ``text`` holds a character that would hide or reshape text on the card."""
    return any(unicodedata.category(character) in UNSHOWN_CATEGORIES for character in text)


def as_json(*, value: Any) -> str:
    """``value`` as JSON on one line, so it can't pass for another value, with each unshown character escaped."""
    return "".join(
        json.dumps(character)[1:-1] if unicodedata.category(character) in UNSHOWN_CATEGORIES else character
        for character in json.dumps(value, ensure_ascii=False)
    )


def code_span(*, text: str) -> str:
    """``text``, one line of JSON or a part of it, in a code span. A backtick shows as JSON's escape for it: the chat's
    math pass takes a code region from one backtick to the next, however many open the span."""
    return _code_span(_inert(text.replace("`", "\\u0060")))


def fence(*, text: str) -> str:
    """``text`` in a code fence it can't end, its line breaks and tabs kept, and any other unshown character shown as
    its code point."""
    return _fence("".join(
        character if character in "\n\t" or unicodedata.category(character) not in UNSHOWN_CATEGORIES
        else f"⟦U+{ord(character):04X}⟧"
        for character in text.replace("\r\n", "\n")
    ))


async def ask_card(
    *, session: Any, prompt: str, summary: str, approve_detail: str, cancel_detail: str, log_label: str,
) -> Decision:
    """Show the card and return the person's decision. Only "confirmed" lets the write leave. The whole prompt is
    stored with the ask (``cowork.factory.anton_asks.open_anton_ask``), and ``summary`` is the ask's name there and in
    the Inbox."""
    accepted = inspect.signature(ask_approval_card).parameters
    cause = await ask_approval_card(
        session, prompt, approve_detail=approve_detail, cancel_detail=cancel_detail, log_label=log_label,
        summary=summary, **{name: label for name, label in _BUTTON_LABELS.items() if name in accepted},
    )
    return _DECISIONS.get(cause, "error")
