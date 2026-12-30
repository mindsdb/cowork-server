"""Which edit of each client a doc already holds, kept in the doc file itself.

A client numbers its edits and sends one again when its answer is lost. The
number of its last edit is written in the same file write as the edit, so a
crash, a restart or a lost Redis log can't make a resend land twice, and a
copy of an old edit held up on another replica is passed over.

The doc file can be read by whoever may read the doc, so a client is kept as a
digest of its person's id and its own, never as the ids.

Kept for the last ``KEPT_CLIENTS`` clients. ``evicted`` is the newest rev among
the ones let go: an edit made before it by a client that is not listed may or
may not be in the doc, so the server says it doesn't know.
"""

from __future__ import annotations

import hashlib
from typing import Any, NamedTuple

FIELD = "applied"
KEPT_CLIENTS = 50


class Last(NamedTuple):
    seq: int
    rev: int


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_entry(entry: Any) -> bool:
    """Whether ``entry`` is (client's digest, seq, rev)."""
    if not isinstance(entry, list) or len(entry) != 3:
        return False
    client, seq, rev = entry
    return isinstance(client, str) and _is_int(seq) and _is_int(rev)


def _digest(user_id: str | None, client_id: str) -> str:
    """Keyed by person as well: other people see a client's id and must not be able
    to move its number."""
    return hashlib.sha256(f"{user_id or ''}\n{client_id}".encode()).hexdigest()[:24]


def _kept(clients: list[list[Any]], evicted: int) -> dict[str, Any]:
    """The field for ``clients``, oldest first: the newest are kept, the rest counted in ``evicted``."""
    gone = clients[:-KEPT_CLIENTS]
    return {"clients": clients[-KEPT_CLIENTS:], "evicted": max([evicted, *(e[2] for e in gone)])}


def clean(raw: Any) -> dict[str, Any] | None:
    """The stored field as this module writes it; None when it says nothing."""
    if not isinstance(raw, dict):
        return None
    stored = raw.get("clients")
    clients = [list(e) for e in stored if _is_entry(e)] if isinstance(stored, list) else []
    evicted = raw["evicted"] if _is_int(raw.get("evicted")) else 0
    if not clients and not evicted:
        return None
    return _kept(clients, evicted)


def last(doc: dict[str, Any], user_id: str | None, client_id: str) -> Last | None:
    """The last edit of this client the doc holds."""
    key = _digest(user_id, client_id)
    for client, seq, rev in (doc.get(FIELD) or {}).get("clients", ()):
        if client == key:
            return Last(seq, rev)
    return None


def evicted_rev(doc: dict[str, Any]) -> int:
    return (doc.get(FIELD) or {}).get("evicted", 0)


def record(doc: dict[str, Any], user_id: str | None, client_id: str, *, seq: int, rev: int) -> None:
    """Note in ``doc`` that it holds edit ``seq`` of this client, written as ``rev``."""
    held = doc.get(FIELD) or {"clients": [], "evicted": 0}
    key = _digest(user_id, client_id)
    clients = [e for e in held["clients"] if e[0] != key] + [[key, seq, rev]]
    doc[FIELD] = _kept(clients, held["evicted"])


def without_applied(doc: dict[str, Any]) -> dict[str, Any]:
    """The doc as readers get it: the field is the server's own."""
    return {k: v for k, v in doc.items() if k != FIELD} if FIELD in doc else doc
