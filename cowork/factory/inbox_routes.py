"""The window's Inbox writes: opening an entry, the agent pages in view, and Remind me later."""

from datetime import UTC, datetime, timedelta
from functools import partial
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, NonNegativeInt

from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.inbox_new import mark_read
from cowork.factory.inbox_view import report_in_view
from cowork.factory.notifier import notifier_for
from cowork.factory.setup_threads import off_the_shared_threads
from cowork.factory.start_routes import start_owner
from cowork.factory.work_item_contracts import WorkItem
from cowork.factory.work_items import WorkItemClosed, WorkItemNotFound, get_work_item_in_transaction, set_snooze
from cowork.factory.write_path import write_transaction

router = APIRouter(dependencies=[Depends(require(WindowProof))])
Owner = Annotated[str, Depends(start_owner)]

#: How far before now a reminder may be set, for a window clock a little behind the sidecar's; it comes back at once.
SNOOZE_PAST_SKEW = timedelta(seconds=60)
#: How far ahead a reminder may be set.
SNOOZE_MAX_AHEAD = timedelta(days=365)


class ReadRequest(BaseModel):
    """Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(extra="forbid")

    #: The seq through which the user has seen the entry: the snapshot's, or the Start receipt's ``last_seq``.
    through_seq: NonNegativeInt


class InViewReport(BaseModel):
    """Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(extra="forbid")

    #: The agent sessions whose page is in the active tab of a visible pane while Factory is picked.
    session_ids: list[str] = Field(max_length=64)


class SnoozeRequest(BaseModel):
    """Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(extra="forbid")

    #: When the work item comes back, from ``SNOOZE_PAST_SKEW`` before now to ``SNOOZE_MAX_AHEAD`` after it; None
    #: clears the reminder.
    until: AwareDatetime | None


def _read(*, owner: str, work_item_id: str, through_seq: int) -> None:
    db_uri = get_app_settings().database.uri
    with write_transaction(db_uri=db_uri) as session:
        get_work_item_in_transaction(session=session, owner_user_id=owner, work_item_id=work_item_id)
        mark_read(session=session, user_id=owner, work_item_id=work_item_id, through_seq=through_seq)
    notifier_for(db_uri=db_uri).publish_state_change()


@router.post("/work-items/{work_item_id}/read", status_code=204)
async def read_work_item(work_item_id: str, body: ReadRequest, owner: Owner) -> Response:
    try:
        await off_the_shared_threads(partial(_read, owner=owner, work_item_id=work_item_id, through_seq=body.through_seq))
    except WorkItemNotFound:
        raise HTTPException(status_code=404, detail="work_item_not_found") from None
    return Response(status_code=204)


@router.put("/inbox/in-view", status_code=204)
async def report_pages_in_view(body: InViewReport, owner: Owner) -> Response:
    del owner
    report_in_view(session_ids=body.session_ids)
    return Response(status_code=204)


@router.put("/work-items/{work_item_id}/snooze", response_model=WorkItem)
async def snooze_work_item(work_item_id: str, body: SnoozeRequest, owner: Owner) -> WorkItem:
    """Set or clear the work item's reminder. A time outside the range answers 422 ``until_out_of_range``, and a
    reminder on a done, dropped or combined work item answers 409 ``work_item_closed``; None always clears."""
    now = datetime.now(UTC)
    if body.until is not None and not now - SNOOZE_PAST_SKEW <= body.until <= now + SNOOZE_MAX_AHEAD:
        raise HTTPException(status_code=422, detail="until_out_of_range")
    try:
        return await off_the_shared_threads(partial(
            set_snooze, db_uri=get_app_settings().database.uri, owner_user_id=owner, work_item_id=work_item_id,
            until=body.until,
        ))
    except WorkItemNotFound:
        raise HTTPException(status_code=404, detail="work_item_not_found") from None
    except WorkItemClosed:
        raise HTTPException(status_code=409, detail="work_item_closed") from None
