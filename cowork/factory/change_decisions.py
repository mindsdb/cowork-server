"""Apply the user's answer to a coordinator's change card, and say which applied rows still offer Undo.

The answer ticks or unticks every row of the card. Each ticked kind or priority row runs through the work item
PATCH's own function, so it meets the PATCH's rules, and a row the PATCH refuses records the PATCH's code. A combine
or a split has no route to apply it yet, so its ticked row is refused with its own code. One refused row never stops
another. The rows, their results and the answer commit in one write, so a retried answer finds the card answered and
applies nothing twice.
"""

from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlmodel import Session, col, select

from cowork.factory.ask_answers import AskError, invalid_answer
from cowork.factory.ask_broker import settle_in_transaction
from cowork.factory.ask_records import WorkItemChange
from cowork.factory.contract import CARD_CHANGED, WorkItemChangeRefusal
from cowork.factory.library import publish_auto_log
from cowork.factory.models import AskRow, FactoryWorkItemRow
from cowork.factory.work_item_contracts import WorkItemPatch
from cowork.factory.work_items import (
    PrFixNeedsStart, WorkKindFixed, get_work_item_in_transaction, patch_work_item_in_transaction,
)
from cowork.factory.write_path import read_transaction


class ChangeChoice(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    #: The row's place on the card, from 0.
    index: int = Field(ge=0)
    apply: bool


class ChangeAnswer(BaseModel):
    """The answer to a change card: every row's index once. Dismiss sends every row with ``apply`` false."""

    model_config = ConfigDict(strict=True, extra="forbid")

    items: list[ChangeChoice] = Field(min_length=1)


def apply_changes(*, session: Session, row: AskRow, body: object) -> None:
    """Apply the ticked rows of the open change card ``row``, record each row's result and answer the card, in the
    caller's write. Raises a 422 ``AskError`` for a malformed answer and a 409 ``card_changed`` for an answer to
    the card as it was before it gained a row; both write nothing."""
    changes = [WorkItemChange.model_validate(data) for data in row.changes]
    try:
        answer = ChangeAnswer.model_validate(body)
    except ValidationError:
        raise invalid_answer() from None
    indexes = sorted(choice.index for choice in answer.items)
    if indexes == list(range(len(indexes))) and len(indexes) < len(changes):
        # The window drew the card before a later call added a row. It draws the card again for another click.
        raise AskError(status_code=409, body={"reason": CARD_CHANGED})
    if indexes != list(range(len(changes))):
        raise invalid_answer()
    ticked = {choice.index for choice in answer.items if choice.apply}
    results = [
        _applied(session=session, owner=row.user_id, change=change) if index in ticked
        else change.model_copy(update={"outcome": "skipped"})
        for index, change in enumerate(changes)
    ]
    row.changes = [result.model_dump(mode="json") for result in results]
    settle_in_transaction(session=session, row=row, decision="apply" if ticked else "dismiss", source="window",
                          answered_in="inbox")


def publish_changed_auto_logs(*, db_uri: str, ask_id: str) -> None:
    """Publish the Auto decision log of each work item whose kind the answer to the change card ``ask_id``
    applied, once that answer's write committed. A new kind opens the work item's waiting next-agent asks again,
    and a go Auto recorded among them adds a line to the log in that write (``ask_broker.reopen_launch_ask``)."""
    with read_transaction(db_uri=db_uri) as session:
        row = session.get(AskRow, ask_id)
        if row is None:
            return
        owner = row.user_id
        changes = [WorkItemChange.model_validate(data) for data in row.changes]
    for change in changes:
        if change.action == "set_kind" and change.outcome == "applied":
            publish_auto_log(db_uri=db_uri, owner_user_id=owner, work_item_id=change.work_item_id)


def _refused(*, change: WorkItemChange, refusal: WorkItemChangeRefusal) -> WorkItemChange:
    return change.model_copy(update={"outcome": "refused", "refusal": refusal})


def _applied(*, session: Session, owner: str, change: WorkItemChange) -> WorkItemChange:
    if change.action == "combine":
        return _refused(change=change, refusal="combine_unavailable")
    if change.action == "split":
        return _refused(change=change, refusal="split_unavailable")
    kind = change.action == "set_kind"
    patch = WorkItemPatch.model_validate({"work_kind" if kind else "priority": change.value})
    try:
        # A refused row's writes, if any, go with its savepoint, and the other rows still apply.
        with session.begin_nested():
            before = get_work_item_in_transaction(session=session, owner_user_id=owner, work_item_id=change.work_item_id)
            after = patch_work_item_in_transaction(
                session=session, owner_user_id=owner, work_item_id=change.work_item_id, patch=patch,
            )
    except (WorkKindFixed, PrFixNeedsStart):
        return _refused(change=change, refusal="work_kind_fixed")
    # Undo sends ``before`` back through the PATCH, which refuses a kind that is fixed, so a kind row the apply
    # fixed offers none.
    return change.model_copy(update={
        "outcome": "applied", "before": before.work_kind if kind else before.priority,
        "undo": not after.work_kind_fixed if kind else True,
    })


def undo_available(*, changes: list[WorkItemChange], current: dict[str, FactoryWorkItemRow]) -> list[int]:
    """The indexes of the applied rows that offer Undo and whose field still holds the applied value."""
    return [
        index for index, change in enumerate(changes)
        if change.outcome == "applied" and change.undo and (item := current.get(change.work_item_id)) is not None
        and (item.work_kind if change.action == "set_kind" else item.priority) == change.value
    ]


def current_work_items(*, session: Session, work_item_ids: Iterable[str]) -> dict[str, FactoryWorkItemRow]:
    """The work items the rows name, by id, as they stand now."""
    ids = set(work_item_ids)
    if not ids:
        return {}
    return {row.id: row for row in session.exec(select(FactoryWorkItemRow).where(col(FactoryWorkItemRow.id).in_(ids)))}
