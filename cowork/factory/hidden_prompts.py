"""The words a person typed to an agent, left out of a record for everyone but that person.

Everyone who sees a project reads its agents' records in org mode, and an agent's author alone reads what they typed to
it. The same words are stored in more than one place, and each has its form here:

- an event (``hide_in_event``): the prompt of ``turn.started`` with its digest and its spans, which tell its length; the
  start lines in ``work_item.created`` and ``work_item.changed``; the start line and the quoted prompts of
  ``ask.opened``; and the input and output of Cowork's own tools in ``tool.used``, which carry the person's words by
  contract, such as the quote of ``memory_propose`` and the notes ``tray_read`` returns;
- an ask as a list carries it (``hide_in_ask``): the same two, and the note typed with Send back or Keep planning.

``prompt_hidden`` marks a record that something was left out of, so a reader can say so, and is absent where nothing
was stored. ``work_item.changed`` names one work item field per key, so the two work item events carry no mark.

What an agent wrote stays, though it can quote its prompt: replies, findings, asks, and the other tools' input and
output.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import NamedTuple

from pydantic import BaseModel, JsonValue

from cowork.factory.ask_records import OpenAsk
from cowork.factory.contract import COWORK_TOOL_PREFIX

#: What each part of an ask that holds typed words reads instead.
_PROPOSAL: Mapping[str, JsonValue] = MappingProxyType({"start_line": "", "start_line_heads": None})
_HANDOFF: Mapping[str, JsonValue] = MappingProxyType({"note": None})
_RULE: Mapping[str, JsonValue] = MappingProxyType({"quote": None, "quote_turn_id": None, "quote_at": None})

_TURN_FIELDS = ("prompt", "prompt_digest", "spans")
_TOOL_FIELDS = ("input", "output")
_MARK = "prompt_hidden"


class ShownEvent(NamedTuple):
    """An event's data and the names of its cut fields, as someone other than its author reads them."""

    data: dict[str, JsonValue]
    partial_fields: list[str] | None


def hide_in_event(*, kind: str, data: Mapping[str, JsonValue], partial_fields: list[str] | None) -> ShownEvent:
    shown = dict(data)
    hidden: tuple[str, ...] = ()
    if kind == "turn.started":
        hidden = _TURN_FIELDS
        _drop(shown, fields=hidden)
    elif kind == "tool.used" and str(data.get("tool_name")).startswith(COWORK_TOOL_PREFIX):
        hidden = _TOOL_FIELDS
        _drop(shown, fields=hidden)
    elif kind == "work_item.created" and "prompts" in data:
        hidden = ("prompts",)
        shown["prompts"] = []
    elif kind == "work_item.changed" and "prompts" in data:
        hidden = ("prompts",)
        shown["prompts"] = {"old": [], "new": []}
    elif kind == "ask.opened":
        _hide_in_opening(shown)
    if partial_fields is not None:
        partial_fields = [name for name in partial_fields if name not in hidden]
    return ShownEvent(data=shown, partial_fields=partial_fields)


def hide_in_ask[A: OpenAsk](ask: A) -> A:
    parts: dict[str, object] = {
        "proposal": _blank(ask.proposal, words=_PROPOSAL), "handoff": _blank(ask.handoff, words=_HANDOFF),
        "rules": [_blank(rule, words=_RULE) for rule in ask.rules] if ask.rules else ask.rules,
    }
    hidden = any(parts[name] != getattr(ask, name) for name in parts)
    return ask.model_copy(update={**parts, _MARK: hidden})


def _drop(shown: dict[str, JsonValue], *, fields: tuple[str, ...]) -> None:
    dropped = [shown.pop(name, None) for name in fields]
    # The spans of a turn seen without its prompt are an empty list.
    if any(value not in (None, []) for value in dropped):
        shown[_MARK] = True


def _hide_in_opening(shown: dict[str, JsonValue]) -> None:
    opened = dict(shown)
    if isinstance(proposal := shown.get("proposal"), dict):
        shown["proposal"] = _blanked(proposal, words=_PROPOSAL)
    if isinstance(handoff := shown.get("handoff"), dict):
        shown["handoff"] = _blanked(handoff, words=_HANDOFF)
    if isinstance(rules := shown.get("rules"), list):
        shown["rules"] = [_blanked(rule, words=_RULE) if isinstance(rule, dict) else rule for rule in rules]
    if shown != opened:
        shown[_MARK] = True


def _blanked(part: dict[str, JsonValue], *, words: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """``part`` with each of ``words`` it names read instead; a field it leaves out stays out."""
    return {name: words.get(name, value) for name, value in part.items()}


def _blank[M: BaseModel](part: M | None, *, words: Mapping[str, JsonValue]) -> M | None:
    return None if part is None else part.model_copy(update=dict(words))
