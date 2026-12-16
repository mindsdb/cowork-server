"""Which model answered a turn on a router such as Auto (ENG-5543).

anton books ``(role, requested model, answering model)`` for each call and sends
them once before the turn ends: as ``StreamServedModels`` in process, and as a
``served_models`` line from a cloud pod. The formatter turns them into one
``response.served_models`` event, saved with the turn's other events, so the UI
can label the reply "Auto → Claude Sonnet 5.5" live and on reload.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

try:
    from anton.core.llm.provider import StreamServedModels as _AntonServedModels
except ImportError:  # an anton that predates ENG-5543 never sends it

    class _AntonServedModels:  # type: ignore[no-redef]
        """Placeholder; never instantiated."""


@dataclass(frozen=True)
class ServedModels:
    """The cloud pod's ``served_models`` line, rebuilt by the turn producer."""

    calls: tuple[tuple[str, str, str], ...]


SERVED_MODEL_EVENTS = (ServedModels, _AntonServedModels)


def calls_from_wire(raw: Any) -> tuple[tuple[str, str, str], ...]:
    """The well-formed ``[role, model, served]`` triples of a wire line; anything else is dropped."""
    calls = []
    for item in raw if isinstance(raw, list) else []:
        if isinstance(item, (list, tuple)) and len(item) == 3 and all(isinstance(part, str) and part for part in item):
            calls.append((item[0], item[1], item[2]))
    return tuple(calls)


def _bare(model: str) -> str:
    return model.removeprefix("latest:")


def served_models_payload(calls: tuple[tuple[str, str, str], ...]) -> dict[str, Any] | None:
    """The reply's model and the others its router picked, or None without a planning call.

    The reply is the last planning call's answer. ``also`` lists the other models
    that answered calls sent to the same model, in the order they last answered.
    """
    planning = [call for call in calls if call[0] == "planning"]
    if not planning:
        return None
    _, model, served = planning[-1]
    also: list[str] = []
    for _, requested, answered in calls:
        if _bare(requested) == _bare(model) and answered != served and answered not in also:
            also.append(answered)
    return {"model": _bare(model), "served": served, "also": also}
