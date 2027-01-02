"""What the approval cards of a Factory Anton turn share: a connector tool's (factory_tools), and a publish's and a
shared doc's edit (publish_card).

A card of more than one line is Markdown in the chat and in the Inbox. So each value the agent or an outside service
chose sits in a code fence or a code span that it can't end, and a character that would hide or reshape text shows as
its code point.
"""

from __future__ import annotations

import inspect
import json
import os
import re
import unicodedata
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

from anton.core.utils.scratchpad import _code_span, _fence, _inert, ask_approval_card

from cowork.common.unshown_text import UNSHOWN_CATEGORIES
from cowork.harnesses.anton_harness.confirm_card import Decision

if TYPE_CHECKING:
    from anton.core.utils.scratchpad import RefusalCause

#: The most of one text a card shows, and the longest a card gets. Anton's own cards in a Factory turn use the same two
#: values. The Inbox can't answer a longer card than ``cowork.coding.redaction.MAX_SANITIZED_STRING_CHARS``.
MAX_TEXT_CHARS = 2_000
MAX_CARD_CHARS = 8_000
#: The longest value a card shows on a line of its own fence of values. A longer one gets a fence for itself.
MAX_SHOWN_CHARS = 200

#: An argument name a path holds as written. Any other is quoted.
_PLAIN_NAME = re.compile(r"[A-Za-z0-9_-]+")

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


class Argument(NamedTuple):
    """One value of a write and the steps to it from the write's arguments, such as ``pages``, ``[0]``, ``.content``."""

    steps: tuple[str, ...]
    value: Any

    @property
    def path(self) -> str:
        return "".join(self.steps)


@dataclass(frozen=True)
class Part:
    """One argument as a card can show it, a ``path=json`` line or a text in its own fence, or only name it."""

    argument: Argument
    shown: str
    named: str
    is_line: bool

    @property
    def shown_cost(self) -> int:
        """The most characters showing it adds to the card."""
        return _line_cost(line=self.shown) if self.is_line else len(self.shown) + 2

    @property
    def named_cost(self) -> int:
        return len(self.named) + 2


def _line_cost(*, line: str) -> int:
    """The most characters ``line`` adds to the fence it shares with the other values, which can split each of its
    tildes with one more character."""
    return len(fence(text=line)) - len(fence(text="")) + line.count("~") + 1


def named_arguments(*, steps: tuple[str, ...], value: Mapping[Any, Any]) -> list[Argument]:
    """``value``'s own values. A name that isn't plain is quoted in the path, so no name can pass for a value."""
    arguments = []
    for key, part in value.items():
        name = str(key)
        if not _PLAIN_NAME.fullmatch(name):
            name = f"[{as_json(value=name)}]"
        elif steps:
            name = f".{name}"
        arguments.append(Argument((*steps, name), part))
    return arguments


def plain_arguments(*, arguments: Sequence[Argument]) -> Iterator[Argument]:
    """Every value in ``arguments``, in their order and down to the plain ones. An empty object or list is a value of
    its own, and so is a short list of plain values."""
    waiting = list(reversed(arguments))
    while waiting:
        steps, value = waiting.pop()
        if isinstance(value, dict) and value:
            waiting.extend(reversed(named_arguments(steps=steps, value=value)))
        elif isinstance(value, list) and value and (
            any(isinstance(part, (dict, list)) for part in value) or len(as_json(value=value)) > MAX_SHOWN_CHARS
        ):
            waiting.extend(reversed([Argument((*steps, f"[{index}]"), part) for index, part in enumerate(value)]))
        else:
            yield Argument(steps, value)


def card_part(*, argument: Argument) -> Part:
    path, value = argument.path, argument.value
    text = value if isinstance(value, str) else as_json(value=value)
    named = f"{code_span(text=path)} ({len(text):,} characters)"
    if len(text) <= MAX_SHOWN_CHARS and "\n" not in text and "\r" not in text:
        line = as_json(value=value)
        if len(line) <= MAX_SHOWN_CHARS:
            return Part(argument=argument, shown=f"{path}={line}", named=named, is_line=True)
    caption = f"{code_span(text=path)}:"
    if len(text) > MAX_TEXT_CHARS:
        caption = f"The first {MAX_TEXT_CHARS:,} of {len(text):,} characters of {caption}"
    return Part(
        argument=argument, shown=f"{caption}\n\n{fence(text=text[:MAX_TEXT_CHARS])}", named=named, is_line=False,
    )


def _fitted(
    *, parts: Sequence[Part], room: int, left_out_cost: Callable[[Part], int],
) -> tuple[list[Part], list[Part]]:
    """The parts a card with ``room`` for them shows, and the ones it leaves out, each of which takes
    ``left_out_cost``. A part is shown while every later one still fits at its shorter form."""
    shown: list[Part] = []
    left_out: list[Part] = []
    later = sum(min(part.shown_cost, left_out_cost(part)) for part in parts)
    for part in parts:
        later -= min(part.shown_cost, left_out_cost(part))
        fits = part.shown_cost + later <= room
        (shown if fits else left_out).append(part)
        room -= part.shown_cost if fits else left_out_cost(part)
    return shown, left_out


def _named_left_out(*, parts: Sequence[Part]) -> str:
    return f"Not shown: {', '.join(part.named for part in parts)}." if parts else ""


def _counted_left_out(*, parts: Sequence[Part]) -> str:
    """How many values ``parts`` are, and the closest argument that holds them all when its path is short."""
    if not parts:
        return ""
    holder = code_span(text="".join(os.path.commonprefix([part.argument.steps[:-1] for part in parts])))
    values = "1 value" if len(parts) == 1 else f"{len(parts):,} values"
    return f"Not shown: {values}{f' in {holder}' if 2 < len(holder) <= MAX_SHOWN_CHARS else ''}."


def drawn_card(*, head: str, parts: Sequence[Part], known: Sequence[str] = (), tail: str = "") -> str:
    """The card of a write whose values take more than one line: ``head``, the ``known`` lines whole, each of
    ``parts`` that fits, what the card leaves out, and ``tail``. A part left out is named, and when the card has no
    room for the names it says how many there are. So only ``head``, ``known`` and ``tail`` can make it longer than a
    card can be."""

    def drawn(*, lines: Sequence[str], texts: Sequence[str], left_out: str) -> str:
        sections = [head, fence(text="\n".join(lines)) if lines else "", *texts, left_out, tail]
        return "\n\n".join(section for section in sections if section)

    def filled(*, left_out_text: Callable[..., str], reserved: str, left_out_cost: Callable[[Part], int]) -> str:
        room = (
            MAX_CARD_CHARS - len(drawn(lines=["", ""], texts=[], left_out=reserved))
            - sum(_line_cost(line=line) for line in known)
        )
        shown, left_out = _fitted(parts=parts, room=room, left_out_cost=left_out_cost)
        return drawn(
            lines=[*known, *(part.shown for part in shown if part.is_line)],
            texts=[part.shown for part in shown if not part.is_line], left_out=left_out_text(parts=left_out),
        )

    card = filled(left_out_text=_named_left_out, reserved="Not shown: .", left_out_cost=lambda part: part.named_cost)
    if len(card) <= MAX_CARD_CHARS:
        return card
    return filled(
        left_out_text=_counted_left_out, left_out_cost=lambda part: 0,
        reserved=f"Not shown: {len(parts):,} values in {'x' * MAX_SHOWN_CHARS}.",
    )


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
