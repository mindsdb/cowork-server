"""The work item page's read of its history (``WORK_ITEM_EVENTS_PATH``).

It acts for the signed-in account (``require_factory_owner``), as the
Library's list does, and decides nothing, so it takes no window proof. In org
mode everyone who sees the work item's project reads it.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Response

from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.cloud import learn_callers_teams, run_factory_read
from cowork.factory.contract import (
    WORK_ITEM_EVENTS_DEFAULT_LIMIT,
    WORK_ITEM_EVENTS_MAX_LIMIT,
    WORK_ITEM_EVENTS_PATH,
)
from cowork.factory.environment import require_factory_owner
from cowork.factory.launch_routes import factory_route
from cowork.factory.measurement_contracts import SQLITE_MAX
from cowork.factory.schemas import WorkItemEventsPage
from cowork.factory.work_item_events import CursorStale, read_work_item_events
from cowork.factory.work_items import WorkItemNotFound

router = APIRouter()


@router.get(
    factory_route(WORK_ITEM_EVENTS_PATH),
    responses={
        200: {"model": WorkItemEventsPage},
        401: {"description": "signed_in_account_required: no signed-in account in the Factory desktop"},
        404: {"description": "work_item_not_found: the work item isn't one the signed-in account may read"},
        409: {"description": "cursor_stale: ?epoch= names another epoch, or ?after= is past the newest event"},
    },
)
async def get_work_item_events(
    *,
    work_item_id: str,
    owner: Annotated[str, Depends(require_factory_owner)],
    # SQLite can't bind a larger integer, and no seq or epoch passes it.
    after: int = Query(default=0, ge=0, le=SQLITE_MAX),
    limit: int = Query(default=WORK_ITEM_EVENTS_DEFAULT_LIMIT, ge=1, le=WORK_ITEM_EVENTS_MAX_LIMIT),
    epoch: int | None = Query(default=None, ge=0, le=SQLITE_MAX),
) -> Response:
    """One page of the work item's stored events (``WorkItemEventsPage``),
    for its page to load before it follows the stream. A page read with
    ``?epoch=`` answers **409** ``cursor_stale`` once a restore moved the
    epoch, so a consumer that pages through a restore starts again from
    ``after=0``. The page's JSON is built on a worker thread, as an agent's
    page is (``router.get_session_events``), so a page of large events never
    holds the event loop that serves the stream."""
    def page_json() -> str:
        return read_work_item_events(
            db_uri=get_app_settings().database.uri, reader=owner, work_item_id=work_item_id, after=after,
            limit=limit, epoch=epoch,
        ).model_dump_json()

    await learn_callers_teams()
    try:
        body = await run_factory_read(page_json)
    except WorkItemNotFound:
        raise HTTPException(status_code=404, detail="work_item_not_found") from None
    except CursorStale:
        raise HTTPException(status_code=409, detail="cursor_stale") from None
    return Response(body, media_type="application/json")
