"""Which edit of each client a doc already holds, kept in the doc file itself.

A client numbers its edits and sends one again when its answer is lost. The
number of its last edit is written in the same file write as the edit, so a
crash, a restart or a lost Redis log can't make a resend land twice, and a
copy of an old edit held up on another replica is passed over.

Kept for the last ``KEPT_CLIENTS`` clients. ``evicted`` is the newest rev among
the ones let go: an edit made before it by a client that is not listed may or
may not be in the doc, so the server says it doesn't know.
"""

from __future__ import annotations

from typing import Any, NamedTuple

FIELD = "applied"
KEPT_CLIENTS = 50


class Last(NamedTuple):
    seq: int
    rev: int


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def clean(raw: Any) -> dict[str, Any] | None:
    """The stored field as this module writes it; None when it says nothing."""
    if not isinstance(raw, dict):
        return None
    clients = [
        [e[0], e[1], e[2], e[3]]
        for e in raw.get("clients") or []
        if isinstance(e, list) and len(e) == 4 and isinstance(e[0], str) and isinstance(e[1], str)
        and _is_int(e[2]) and _is_int(e[3])
    ] if isinstance(raw.get("clients"), list) else []
    evicted = raw["evicted"] if _is_int(raw.get("evicted")) else 0
    if not clients and not evicted:
        return None
    return {"clients": clients[-KEPT_CLIENTS:], "evicted": evicted}


def last(doc: dict[str, Any], user_id: str | None, client_id: str) -> Last | None:
    """The last edit of this client the doc holds. Keyed by person as well:
    other people see a client's id and must not be able to move its number."""
    for user, client, seq, rev in (doc.get(FIELD) or {}).get("clients", ()):
        if user == (user_id or "") and client == client_id:
            return Last(seq, rev)
    return None


def evicted_rev(doc: dict[str, Any]) -> int:
    return (doc.get(FIELD) or {}).get("evicted", 0)


def record(doc: dict[str, Any], user_id: str | None, client_id: str, *, seq: int, rev: int) -> None:
    """Note in ``doc`` that it holds edit ``seq`` of this client, written as ``rev``."""
    held = doc.get(FIELD) or {"clients": [], "evicted": 0}
    key = [user_id or "", client_id]
    clients = [e for e in held["clients"] if e[:2] != key] + [[*key, seq, rev]]
    gone, kept = clients[:-KEPT_CLIENTS], clients[-KEPT_CLIENTS:]
    doc[FIELD] = {"clients": kept, "evicted": max([held["evicted"], *(e[3] for e in gone)])}


def without_applied(doc: dict[str, Any]) -> dict[str, Any]:
    """The doc as readers get it: the field is the server's own."""
    return {k: v for k, v in doc.items() if k != FIELD} if FIELD in doc else doc
