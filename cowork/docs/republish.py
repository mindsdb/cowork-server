"""A shared doc's page follows its edits, the way a shared Google Doc does.

When a doc's page (``doc.html``) is shared, this republishes it
a few seconds after the last write, keeping its URL and access. There is no
"update the shared copy" step for a person to take. Bursts (a person typing, the
agent filling sections) collapse into one republish.

On an org deployment the page goes through the Redis queue instead (cowork.docs.publish_queue).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, NamedTuple

from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import TenantScope
from cowork.services import app_written
from cowork.services.artifacts import load_published_map
from cowork.services.publish import (
    DocBeingSaved, DocChangedOutsideApp, compute_publish_md5, desktop_publish_credential, doc_changed_outside_app,
    only_owner_can_open, shared_with, update_artifact, update_ask,
)
from cowork.services.publish_approval import PublishApproval, PublishAsk
from cowork.services.published_page_ownership import publication_owner

from .debounce import Debouncer
from .service import refresh_page
from .sharing import is_shared
from .store import DOC_HTML, doc_digest

logger = logging.getLogger(__name__)

DELAY_S = 4.0

_republishes = Debouncer(DELAY_S, what="republishing a shared doc")


class Sharing(NamedTuple):
    """How a doc is shared. ``publish`` is what republishing its page would do now, None when the doc isn't shared or
    that can't be worked out, such as while the person is signed out of MindsHub."""

    shared: bool
    publish: PublishAsk | None = None
    #: Whether someone other than the person might see an edit once the page republishes.
    edit_needs_card: bool = False
    #: The page doesn't follow an edit by itself and waits for the person's next publish: the app can't tell who it
    #: would open for, or the doc, a file its page shows or its sharing record isn't the app's own last write.
    waits: bool = False

    @property
    def approval(self) -> PublishApproval:
        """What the republish that follows an edit may do once the person allowed the edit."""
        return PublishApproval(allowed=self.publish, follows_edit=True)

    def still_holds(self, *, now: Sharing) -> bool:
        """Whether an edit that was checked against this may be made while the doc is shared as ``now`` says."""
        if self.publish is None or now.publish is None:
            return now == self
        return self.approval.covers(ask=now.publish)


def sharing_now(folder: Path, *, scope: TenantScope | None) -> Sharing:
    """Read under the page's publish lock, as the republish after an edit reads it. Nothing is uploaded."""
    if not is_shared(folder):
        return Sharing(shared=False)
    try:
        ask = update_ask(str(folder / DOC_HTML), scope=scope)
    except Exception:  # noqa: BLE001 - whatever stopped the read, the caller treats the page as open to others
        if _sharing_state(folder) == "ours" and only_owner_can_open(_entry(folder), scope=scope):
            return Sharing(shared=True, waits=_edits_wait(folder))
        logger.warning("could not work out who can open shared doc %s", folder, exc_info=True)
        return Sharing(shared=True, edit_needs_card=True, waits=True)
    return Sharing(shared=True, publish=ask, edit_needs_card=ask.needs_card, waits=_edits_wait(folder))


def _edits_wait(folder: Path) -> bool:
    """Whether the republish after an edit refuses the page, as ``update_artifact`` does for the app's own writes."""
    try:
        return _sharing_state(folder) == "changed" or doc_changed_outside_app(folder)
    except Exception:  # noqa: BLE001 - a page whose files can't be read can't republish either
        logger.warning("could not compare shared doc %s with what the app wrote", folder, exc_info=True)
        return True


def schedule(
    folder: Path, *, scope: TenantScope | None = None, project_id: str | None = None,
    artifact_id: str | None = None, approval: PublishApproval | None = None,
) -> bool:
    """Publish ``folder``'s page again once the burst of writes to it settles.

    On an org deployment every doc goes through the Redis queue
    (cowork.docs.publish_queue), shared or not: an unshared doc is published
    for its owner alone. Elsewhere a shared page republishes DELAY_S after the
    last write, in this process; an unshared one's wait ends with nothing sent.

    ``approval`` comes with a Factory agent's write, which only happens on a
    desktop. A page that by then is open to anyone it doesn't cover isn't
    republished, and the page keeps its last content.

    Once a Factory agent has run here, a page whose doc, name, images or
    sharing record isn't what the app itself last wrote keeps its last
    content too, until the person publishes it again.
    """
    if get_app_settings().tenancy_mode == "org":
        return _schedule_org(folder, scope=scope, project_id=project_id, artifact_id=artifact_id)
    if scope is not None and scope.org_mode:
        return False
    page = str(folder / DOC_HTML)

    def republish() -> None:
        # Whether the page is shared is read here, on the debounce thread, not
        # in the caller: writes come from the event loop, and the read is a file.
        if not is_shared(folder):
            return
        # Asked again under the page's publish lock, which Stop sharing
        # (unpublish_artifact) holds while it takes the page down: an unshare
        # can't land between the check and the upload and see the page put back
        # up. The lock is re-entrant, so the publish inside takes it too.
        _api_key, publish_url = desktop_publish_credential()
        with publication_owner(folder / DOC_HTML, published_dir=folder, publish_url=publish_url, scope=scope):
            if not is_shared(folder):
                return
            try:
                update_artifact(page, scope=scope, approval=approval,
                                app_writes_only=approval is not None or app_written.agent_ran())
            except DocBeingSaved:
                _republishes.schedule(page, republish)
            except DocChangedOutsideApp as changed:
                logger.warning("shared doc not republished (%s)", changed, extra={"artifact_slug": folder.name})

    _republishes.schedule(page, republish)
    return True


def _schedule_org(folder: Path, *, scope: TenantScope | None, project_id: str | None,
                  artifact_id: str | None) -> bool:
    if scope is None or not scope.org_mode or not scope.org_id or not project_id or not artifact_id:
        logger.warning("doc_publish", extra={
            "event": "doc_publish", "outcome": "not_queued", "reason": "no_scope_project_or_id",
            "artifact_slug": folder.name, "project_id": project_id})
        return False
    # Org only: a desktop never loads the queue, its Redis client or the autopublish.
    from cowork.docs.publish_queue import schedule_enqueue
    from cowork.services.live_publish import DocPublishJob

    return schedule_enqueue(DocPublishJob(
        artifact_id=str(artifact_id), project_id=str(project_id), artifacts_base=str(folder.parent),
        slug=folder.name, org_id=str(scope.org_id),
    ))


def _entry(folder: Path) -> dict[str, Any]:
    return load_published_map(folder).get(DOC_HTML) or {}


def _doc_state(folder: Path) -> app_written.State:
    """How the doc's file compares with the app's own last write of it."""
    return app_written.state(folder, app_written.DOC_PART, doc_digest(folder))


def _sharing_state(folder: Path) -> app_written.State:
    """How who can open the page, by its sharing record, compares with what the app last published it for."""
    return app_written.state(folder, app_written.SHARING_PART, shared_with(_entry(folder)))


def _went_out_as_it_is(folder: Path) -> bool:
    md5 = compute_publish_md5(folder / DOC_HTML, artifacts_base=folder.parent)
    return md5 is not None and md5 == _entry(folder).get("last_md5")


def catch_up(folder: Path, *, scope: TenantScope | None = None) -> None:
    """At startup: re-render a shared doc's page, and republish it if that isn't what went out.

    An edit made just before the app quit had its republish still waiting; a
    page rendered by an older version of the app differs too. Nobody is there
    to ask, so once a Factory agent has run here, a doc or a sharing record
    the app can't tell is its own last write waits for the next publish, or
    for the next edit when the app has no digest of it.
    """
    refresh_page(folder)
    if _went_out_as_it_is(folder):
        return
    if app_written.agent_ran() and (_doc_state(folder), _sharing_state(folder)) != ("ours", "ours"):
        logger.warning("shared doc not republished at startup: its files aren't what the app last wrote",
                       extra={"artifact_slug": folder.name})
        return
    schedule(folder, scope=scope)


def stop() -> None:
    """Drop republishes still waiting (shutdown). ``catch_up`` sends them at the next start."""
    _republishes.cancel_all()


def pending() -> list[str]:
    return _republishes.pending()
