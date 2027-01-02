"""What the agent's tools and the editor API share: creating a doc, the change a
set of ops makes, the doc's page, and telling the editors and chats watching.

Edits go through the doc's writer (``cowork.docs.writer``); ``apply`` is the
same change written at once, for a caller with no event loop.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

from . import doc_diff
from .applied import last, without_applied
from .changelog import Batch, ChangeLog, LogUnavailable, State, chain
from .hub import conv_topic, doc_topic, hub
from .model import Doc, DocError
from .ops import apply_ops, build_new_doc
from .rebase import Trail, check_unseen, late_ops
from .store import LOG_BUDGET_S, NewDoc, create_doc_folder, mutate_doc, read_doc, with_doc, write_html
from .undo import undo_changes, undo_ops

logger = logging.getLogger(__name__)

# A larger undo isn't answered: the edit then can't be undone, only the version brought back.
MAX_UNDO_BYTES = 256 * 1024


def render_page(folder: Path, doc: Doc) -> None:
    """Rewrite the doc's page (doc.html) from ``doc``."""
    write_html(folder, doc)


def refresh_page(folder: Path, *, give_up: Callable[[], bool] | None = None) -> str:
    """Re-render the page from the doc as it is now, and answer that doc file's digest. ``give_up`` ends the wait for
    the doc's lock file early."""

    def render(doc: Doc, state: State) -> str:
        render_page(folder, doc)
        return state.hash

    return with_doc(folder, render, give_up=give_up)


def create_doc(
    artifacts_dir: Path,
    *,
    title: str,
    markdown: str | None = None,
    tabs: list[dict[str, Any]] | None = None,
    description: str = "",
    by: str = "agent",
    turn: str | None = None,
) -> NewDoc:
    """Create the artifact folder, its doc and its page. ``turn``: the agent reply writing it."""
    if not (title or "").strip():
        raise DocError("bad_title", "give the doc a title as its reader would say it.")
    doc = build_new_doc(title, markdown=markdown, tabs=tabs, by=by)
    made = create_doc_folder(Path(artifacts_dir), title=doc["title"], description=description or "", doc=doc,
                             by=by, turn=turn)
    render_page(made.folder, made.doc)
    return made


def ops_change(
    ops: list[dict[str, Any]], *, tab: str | None = None, by: str, if_rev: int | None = None,
    base: State | None = None, user_id: str | None = None, client_id: str | None = None,
) -> Callable[[Doc, Trail], tuple[Doc, dict[str, Any]]]:
    """The change ``ops`` make, all or none. It answers what apply_ops does; the
    person's (``by="user"``) also answers ``undo``: the ops that put back what
    this one changed.

    ``base``: the doc the ops were made on. They are carried over what was applied
    since, and ``undo`` is one its client can carry over later edits itself. Without
    it the person's ops land on the doc as it is, unless ``check_unseen`` finds that
    ``client_id`` of ``user_id`` would overwrite what someone has just written.
    """

    def change(current: Doc, trail: Trail) -> tuple[Doc, dict[str, Any]]:
        fitting = ops
        if base is not None:
            fitting = late_ops(ops, trail.since(base), current, tab)
            if not fitting:
                return _nothing_left(current)
        elif by == "user":
            check_unseen(ops, trail, user_id=user_id, client_id=client_id)
        new, result = apply_ops(current, fitting, tab=tab, by=by, if_rev=if_rev)
        steps = result.pop("steps")
        if base is not None or trail.recording:
            result["changes"] = doc_diff.changes(current, new, steps)
        if by == "user":
            # Worked out here, against the doc this write replaced (undo.py).
            undo = undo_ops(current, new, result) if base is None else undo_changes(current, new, result["changes"])
            if base is None or doc_diff.size(undo) <= MAX_UNDO_BYTES:
                result["undo"] = undo
        return new, result

    return change


def _nothing_left(current: Doc) -> tuple[Doc, dict[str, Any]]:
    """Others already did what the edit asks. It still becomes a rev, so that its client
    finds it among the applied ones and sends its next."""
    new = {**current, "rev": current["rev"] + 1}
    return new, {"rev": new["rev"], "results": [], "touched": {}, "removed": {}, "unlinked": [], "undo": [],
                 "changes": {"doc": None, "tabs": {}}}


class Changes(NamedTuple):
    """The doc now, which state it is, and the batches that led to it from an older one:
    None when they can't be told, so that one is read again."""

    doc: Doc
    state: State
    batches: list[Batch] | None


def changes_since(folder: Path, base: State, log: ChangeLog) -> Changes:
    """What was applied to the doc after ``base``, and perhaps past the doc read here."""
    doc, state = read_doc(folder)
    if state == base:
        return Changes(doc, state, [])
    try:
        with log.within(LOG_BUDGET_S):
            for wait_s in (0, 0.02, 0.05):  # a batch may be on its way between the file and the log
                time.sleep(wait_s)
                batches = chain(log.after(doc_topic(folder), base.rev), base, state.hash)
                if batches is not None:
                    return Changes(doc, state, batches)
    except LogUnavailable:
        pass
    return Changes(doc, state, None)


def shown_to(batches: list[Batch], user_id: str | None, client_id: str) -> list[Batch]:
    """The log's batches as one client gets them: its own edits marked and numbered, and
    nobody else's ids."""
    def shown(edit: dict[str, Any]) -> dict[str, Any]:
        rest = {k: v for k, v in edit.items() if k not in ("userId", "clientId", "seq")}
        own = edit["clientId"] == client_id and edit["userId"] == user_id
        return {**rest, "own": True, "seq": edit["seq"]} if own else rest

    return [{**batch, "edits": [shown(e) for e in batch["edits"]]} for batch in batches]


def last_seq(doc: Doc, shown: list[Batch], user_id: str | None, client_id: str) -> int | None:
    """The number of the client's newest edit that ``doc`` or ``shown`` holds: the log may
    already be past the doc read with it."""
    held = last(doc, user_id, client_id)
    own = [e["seq"] for b in shown for e in b["edits"] if e.get("own") and e["seq"] is not None]
    return max([*own, held.seq if held is not None else 0]) or None


def apply(
    folder: Path,
    ops: list[dict[str, Any]],
    *,
    tab: str | None = None,
    by: str,
    if_rev: int | None = None,
    turn: str | None = None,
) -> tuple[Doc, dict[str, Any]]:
    """Apply ``ops`` at once and re-render the page; returns (new doc, ops_change's result).
    For tests and scripts with no event loop: the server's edits go to the doc's writer."""
    return mutate_doc(folder, ops_change(ops, tab=tab, by=by, if_rev=if_rev), by=by, turn=turn,
                      after=lambda doc: render_page(folder, doc))


# ---------------------------------------------------------------- events


def announce_doc(folder: Path, doc: Doc, *, by: str, client_id: str | None = None,
                 touched: dict[str, list[str]] | None = None, removed: dict[str, list[str]] | None = None) -> None:
    """Tell the editors that have the doc open. ``client_id``: the one client that
    made the change, which leaves its own event out."""
    try:
        hub.publish(doc_topic(folder), {
            "type": "doc.updated",
            "artifactId": doc["id"],
            "rev": doc["rev"],
            "by": by,
            "clientId": client_id,
            "touched": touched or {},
            "removed": removed or {},
            "doc": without_applied(doc),
        })
    except Exception:  # announcing is best-effort; the write already landed
        logger.warning("could not announce doc change for %s", doc["id"], exc_info=True)


def announce_in_chat(conversation_id: str, doc: Doc, *, by: str, created: bool = False,
                     card: dict[str, Any] | None = None) -> None:
    """Tell the conversation the change came from."""
    try:
        hub.publish(conv_topic(conversation_id), keep=True, event={
            "type": "doc.created" if created else "doc.updated",
            "artifactId": doc["id"],
            "conversationId": conversation_id,
            "title": doc["title"],
            "rev": doc["rev"],
            "by": by,
            "card": card,
        })
    except Exception:  # announcing is best-effort; the write already landed
        logger.warning("could not announce doc change for %s", doc["id"], exc_info=True)


__all__ = ["Changes", "announce_doc", "announce_in_chat", "apply", "changes_since", "create_doc", "last_seq",
           "ops_change", "refresh_page", "render_page", "shown_to"]
