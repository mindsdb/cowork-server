"""Server-Sent Events wire format."""
import json
from collections.abc import Container
from typing import Any, NamedTuple


def sse_frame(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


class SseFrame(NamedTuple):
    """One parsed frame: its ``event:`` type and its ``data:`` JSON object."""

    event_type: str
    data: dict[str, Any]


def parse_sse_frame(*, frame: object, event_types: Container[str]) -> SseFrame | None:
    """The ``event:`` type and ``data:`` JSON object of a frame ``sse_frame``
    built, when its type is one of ``event_types``; None for any other frame.
    The event line comes first, so a frame of another type is never parsed."""
    if not isinstance(frame, str):
        return None
    head, _, body = frame.strip().partition("\n")
    if not head.startswith("event: "):
        return None
    event_type = head[len("event: "):].strip()
    if not event_type or event_type not in event_types:
        return None
    payload = "\n".join(line[len("data:"):].strip() for line in body.split("\n") if line.startswith("data:"))
    try:
        data = json.loads(payload)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    return SseFrame(event_type=event_type, data=data)
