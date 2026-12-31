"""What follows a doc's writes, for the editor's and the agent's alike.

The editors and the chats watching hear of them, and a shared page republishes a
few seconds later. At startup, shared pages catch up on what was still waiting
when the app quit.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import TYPE_CHECKING

from cowork.db.scoped import LOCAL_SCOPE, tenant_scope_required
from cowork.services import app_written
from cowork.services.projects import projects_root
from cowork.services.publish import take_doc_as_it_is

from . import republish
from .model import Doc
from .service import announce_doc, announce_in_chat
from .sharing import doc_folders, is_shared

if TYPE_CHECKING:
    from .store import Wrote
    from .writer import Edit

logger = logging.getLogger(__name__)


def _merged(batch: list[tuple[Edit, Wrote]], part: str) -> dict[str, list[str]]:
    out: dict[str, set[str]] = {}
    for _edit, wrote in batch:
        for tab, ids in ((wrote.result or {}).get(part) or {}).items():
            out.setdefault(tab, set()).update(ids)
    return {tab: sorted(ids) for tab, ids in out.items()}


def after_batch(folder: Path, doc: Doc, batch: list[tuple[Edit, Wrote]]) -> None:
    """The writer saved ``batch``, leaving ``doc``: one event for the editors, one per
    edit for the chats, and one republish."""
    # A client is a person's: two people's clients may share a name.
    clients = {(edit.scope.user_id, edit.client_id) for edit, _wrote in batch}
    by_agent = [(edit, wrote) for edit, wrote in batch if edit.by == "agent"]
    # An editor lights up the blocks the agent wrote, so an event with any of its
    # edits names those alone.
    told = by_agent or batch
    announce_doc(folder, doc, by="agent" if by_agent else "user",
                 client_id=clients.pop()[1] if len(clients) == 1 else None,
                 touched=_merged(told, "touched"), removed=_merged(told, "removed"))
    for edit, wrote in batch:
        if edit.conversation_id:
            announce_in_chat(edit.conversation_id, wrote.doc, by=edit.by)
    # An org deployment republishes only with a project, which the agent's edits may not name.
    last = next((edit for edit, _wrote in reversed(batch) if edit.project_id), batch[-1][0])
    # A person's edit republishes the doc as they shared it. A batch of only a Factory agent's edits is held to what
    # was allowed for the last of them.
    approvals = [edit.approval for edit, _wrote in batch]
    republish.schedule(folder, scope=last.scope, project_id=last.project_id, artifact_id=doc["id"],
                       approval=approvals[-1] if None not in approvals else None)


def catch_up_shared_docs() -> None:
    """Bring every shared doc's page up to date, and note which docs the person doesn't share: a sharing record that
    something else writes for one later isn't the person's."""
    try:
        folders = list(doc_folders())
    except Exception:  # noqa: BLE001
        logger.warning("could not list docs", exc_info=True)
        return
    projects = projects_root(scope=LOCAL_SCOPE)
    first = app_written.is_first_start(projects)
    for folder in folders:
        try:
            if not is_shared(folder):
                app_written.record_missing(folder, {app_written.SHARING_PART: app_written.NOT_SHARED})
                continue
            if first:
                take_doc_as_it_is(folder)
            republish.catch_up(folder, scope=LOCAL_SCOPE)
        except Exception:  # noqa: BLE001 - one doc must not keep the others behind
            logger.warning("could not bring doc %s up to date", folder, exc_info=True)
    if first:
        app_written.first_start_done(projects)


def start() -> None:
    """At startup, on a background thread so boot never waits.

    Only on a one-person desktop: a server several people share has no one set
    of projects to walk, and in org mode autopublish owns what a shared page shows.
    """
    if tenant_scope_required():
        return
    threading.Thread(target=catch_up_shared_docs, name="shared-doc-start", daemon=True).start()


def stop() -> None:
    """Shutdown: drop the follow-ups still waiting; the next start catches them up."""
    republish.stop()
