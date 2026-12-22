"""Collect the work item changes a coordinator proposes and open them as one change card.

While Cowork watches the coordinator's turns in full, each ``work_item_propose`` call of one native turn joins that
turn's draft (``FactoryChangeTurn``), and the turn's end, a confirmed Stop or the coordinator's end opens the draft
as one ``work_item_change`` card, the way a turn's rule card opens (``rule_proposals``). Its kind and priority rows
start ticked. Below ``full`` no turn end may ever arrive, so the first call opens a card at once, every row unticked,
and each later call adds its row to that card until the user answers it. ``change_decisions`` applies the answer.
"""

from datetime import UTC, datetime
from typing import Literal, NamedTuple, Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import func
from sqlalchemy.sql.elements import ColumnElement
from sqlmodel import Session, col, select

from cowork.capability_tokens import SessionScope
from cowork.factory.ask_answers import prepare_opening
from cowork.factory.ask_records import Ask, AskOpenedData, WorkItemChange, WorkItemChangeAction
from cowork.factory.contract import WORK_ITEM_CHANGES_PER_CARD
from cowork.factory.dialect import json_array_length
from cowork.factory.events import AskOpened, EventSource
from cowork.factory.models import AskRow, FactoryChangeTurn, FactoryEventRow, FactorySessionRow, FactoryWorkItemRow
from cowork.factory.notifier import notifier_for
from cowork.factory.rule_proposals import completed_turns, open_native_turn
from cowork.factory.session_launches import active_launch_in_transaction
from cowork.factory.session_state import SessionProjection
from cowork.factory.work_item_contracts import WorkKind
from cowork.factory.work_items import owned_work_item_id
from cowork.factory.write_path import write_transaction, writer_lock

#: The source of a coordinator's native turn events on each harness it runs on: Claude Code's hooks, and a Codex
#: tab's hooks, which report its turns once its watch is ``full``.
TURN_SOURCES: dict[str, EventSource] = {"claude_code": "hook", "codex_tab": "hook"}
#: The ask id prefixes of a turn's card and of a card its first call opened. Only the second takes later rows.
TURN_CARD_PREFIX = "change-turn-"
CALL_CARD_PREFIX = "change-call-"
#: The rows a turn's card ticks for the user. A combine or a split has no route to apply it yet
#: (``change_decisions``), so its row starts unticked.
TICKED_ACTIONS: frozenset[WorkItemChangeAction] = frozenset({"set_kind", "set_priority"})


class ChangeRefusal(Exception):
    """A ``work_item_propose`` refusal: ``str()`` is the bare code the coordinator reads."""


class ChangeProposalInput(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    action: WorkItemChangeAction = Field(description=(
        "set_kind or set_priority changes one field of the work item; split divides it into parts, and combine"
        " moves it into target_id, which keeps its agents and its step."
    ))
    work_item_id: str = Field(min_length=1, description=(
        "The work item to change, in the project you coordinate. For combine, the work item that moves and closes."
    ))
    target_id: str | None = Field(default=None, min_length=1, description=(
        "combine only: the work item that work_item_id moves into, never work_item_id itself."
    ))
    value: int | WorkKind | None = Field(default=None, description=(
        "set_kind: the kind of work. set_priority: 0 to 4. split: the number of parts, 2 to 10. combine: omit."
    ))
    reason: str = Field(min_length=1, max_length=500, description="Why, in a sentence the user reads on the card.")

    @model_validator(mode="after")
    def _value_fits_action(self) -> Self:
        if not self.reason.strip():
            raise ValueError("reason says why, in words")
        if (self.target_id is not None) != (self.action == "combine"):
            raise ValueError("target_id names the other work item of a combine, and only of a combine")
        if self.action == "combine":
            if self.target_id == self.work_item_id:
                raise ValueError("a combine names two different work items")
            if self.value is not None:
                raise ValueError("a combine takes no value")
        elif self.action == "set_kind":
            if not isinstance(self.value, str):
                raise ValueError("set_kind takes a kind of work as value")
        else:
            low, high = (0, 4) if self.action == "set_priority" else (2, 10)
            if not isinstance(self.value, int) or not low <= self.value <= high:
                raise ValueError(f"{self.action} takes a value from {low} to {high}")
        return self


class _Joined(NamedTuple):
    ask_id: str
    #: ``held`` joined a turn's draft, which no window shows yet; ``opened`` opened a card, ``added`` added a row
    #: to an open one, and ``unchanged`` found the same change already on the card.
    effect: Literal["held", "opened", "added", "unchanged"]


def propose_change(*, scope: SessionScope, session_id: str, args: ChangeProposalInput) -> str:
    """Hold or open the coordinator's change on its card and answer the card's ask id: the same id for every call
    that joins one card. Raises ``ChangeRefusal``."""
    at = datetime.now(UTC)
    with writer_lock(db_uri=scope.db_uri):
        with write_transaction(db_uri=scope.db_uri) as db:
            launch = active_launch_in_transaction(session=db, session_id=session_id)
            if launch is None or launch.seq != scope.launch_seq:
                raise ChangeRefusal("unknown_session")
            change = _proposed_row(db=db, scope=scope, args=args)
            turn = _watched_turn(db=db, scope=scope, session_id=session_id)
            if turn is not None:
                joined = _join_turn(db=db, scope=scope, session_id=session_id, turn=turn, launch=launch,
                                    change=change, at=at)
            else:
                joined = _join_call_card(db=db, scope=scope, session_id=session_id, launch=launch, change=change,
                                         at=at)
    if joined.effect == "opened":
        notifier_for(db_uri=scope.db_uri).publish()
    elif joined.effect == "added":
        # The card's row grew without an event, so the window reads the card again.
        notifier_for(db_uri=scope.db_uri).publish_state_change()
    return joined.ask_id


def _proposed_row(*, db: Session, scope: SessionScope, args: ChangeProposalInput) -> WorkItemChange:
    """The row for ``args``, with the titles its work items have now. Both must be in the coordinator's project."""
    items: list[FactoryWorkItemRow] = []
    for work_item_id in (args.work_item_id, args.target_id):
        if work_item_id is None:
            continue
        owned = owned_work_item_id(
            session=db, owner_user_id=scope.user_id, work_item_id=work_item_id, project_id=scope.project_id,
        )
        item = db.get(FactoryWorkItemRow, owned) if owned is not None else None
        if item is None:
            raise ChangeRefusal("not_your_work_item")
        items.append(item)
    item, target = items[0], items[1] if len(items) > 1 else None
    return WorkItemChange(
        action=args.action, work_item_id=item.id, target_id=target.id if target else None, value=args.value,
        reason=args.reason, selected=False, title=item.title, target_title=target.title if target else None,
    )


def _watched_turn(*, db: Session, scope: SessionScope, session_id: str) -> FactoryEventRow | None:
    """The coordinator's open native turn while Cowork watches its turns in full, or None."""
    source = TURN_SOURCES.get(scope.harness)
    stored = db.get(FactorySessionRow, session_id)
    if source is None or stored is None or SessionProjection.model_validate(stored.projection).watch_level != "full":
        return None
    return open_native_turn(db=db, scope=scope, session_id=session_id, source=source)


def _join_turn(*, db: Session, scope: SessionScope, session_id: str, turn: FactoryEventRow, launch: FactoryEventRow,
               change: WorkItemChange, at: datetime) -> _Joined:
    draft = db.get(FactoryChangeTurn, turn.seq)
    if draft is None:
        draft = FactoryChangeTurn(turn_seq=turn.seq, ask_id=f"{TURN_CARD_PREFIX}{turn.event_id}", user_id=scope.user_id,
                                  session_id=session_id, launch_seq=scope.launch_seq, changes=[])
    held = [WorkItemChange.model_validate(data) for data in draft.changes]
    rows = _added(rows=held, change=change.model_copy(update={"selected": change.action in TICKED_ACTIONS}))
    if rows is None:
        return _Joined(draft.ask_id, "held")
    # The card the turn's end opens must hold every row.
    if _prepared(card=_card(ask_id=draft.ask_id, launch=launch, rows=rows, at=at), launch=launch) is None:
        raise ChangeRefusal("too_many_changes")
    draft.changes = [row.model_dump(mode="json") for row in rows]
    db.add(draft)
    return _Joined(draft.ask_id, "held")


def _join_call_card(*, db: Session, scope: SessionScope, session_id: str, launch: FactoryEventRow,
                    change: WorkItemChange, at: datetime) -> _Joined:
    from cowork.factory.ask_broker import record_opening_in_transaction

    open_card = db.exec(select(AskRow).where(
        AskRow.user_id == scope.user_id, AskRow.project_id == scope.project_id, AskRow.session_id == session_id,
        AskRow.kind == "work_item_change", AskRow.state == "open", col(AskRow.ask_id).startswith(CALL_CARD_PREFIX),
    ).order_by(col(AskRow.opened_seq).desc()).limit(1)).first()
    if open_card is None:
        card = _card(ask_id=f"{CALL_CARD_PREFIX}{uuid4().hex}", launch=launch, rows=[change], at=at)
        if _prepared(card=card, launch=launch) is None:
            raise ChangeRefusal("too_many_changes")
        admitted, created = record_opening_in_transaction(
            db=db, ask=card, user_id=scope.user_id, project_id=scope.project_id, source="sidecar",
            source_event_id=card.ask_id, launch_seq=scope.launch_seq,
        )
        assert admitted is not None and created
        return _Joined(card.ask_id, "opened")
    rows = _added(rows=[WorkItemChange.model_validate(data) for data in open_card.changes], change=change)
    if rows is None:
        return _Joined(open_card.ask_id, "unchanged")
    prepared = _prepared(card=_card(ask_id=open_card.ask_id, launch=launch, rows=rows, at=at), launch=launch)
    if prepared is None:
        raise ChangeRefusal("too_many_changes")
    # The opening's event keeps the rows it opened with; the row, which every snapshot reads, holds them all.
    open_card.changes = [row.model_dump(mode="json") for row in prepared.changes]
    open_card.summary = prepared.summary
    db.add(open_card)
    return _Joined(open_card.ask_id, "added")


def _acting(row: WorkItemChange) -> tuple:
    """What the row does, apart from the words that explain it."""
    return row.action, row.work_item_id, row.target_id, row.value


def _added(*, rows: list[WorkItemChange], change: WorkItemChange) -> list[WorkItemChange] | None:
    """The card's rows with ``change`` added, or None when the card already holds that change. Raises
    ``too_many_changes`` on a full card."""
    if any(_acting(row) == _acting(change) for row in rows):
        return None
    if len(rows) >= WORK_ITEM_CHANGES_PER_CARD:
        raise ChangeRefusal("too_many_changes")
    return [*rows, change]


def _card(*, ask_id: str, launch: FactoryEventRow, rows: list[WorkItemChange], at: datetime) -> Ask:
    count = f"{len(rows)} change" if len(rows) == 1 else f"{len(rows)} changes"
    return Ask(ask_id=ask_id, kind="work_item_change", session_id=launch.session_id, work_item_id=None,
               harness=launch.harness, summary=f"{launch.data['name']} proposes {count} to your work items",
               changes=rows, answerable_in=["inbox"], opened_at=at)


def _prepared(*, card: Ask, launch: FactoryEventRow) -> Ask | None:
    """The card as its opening stores it, or None when the opening's bounded event would lose a row. The redactor
    may shorten a row's words; the answer acts on what each row does, which must reach the window whole."""
    from cowork.factory.event_stream import bounded_data

    prepared = prepare_opening(ask=card)
    acting = [(_acting(row), row.selected) for row in card.changes]
    if [(_acting(row), row.selected) for row in prepared.changes] != acting or prepared.answerable_in != ["inbox"]:
        return None
    event = AskOpened(user_id=launch.user_id, project_id=launch.project_id, work_item_id=None,
                      session_id=launch.session_id, harness=launch.harness, source="sidecar",
                      data=AskOpenedData(**prepared.model_dump()))
    wire = bounded_data(event=event)
    if wire.get("changes") != [row.model_dump(mode="json") for row in prepared.changes]:
        return None
    return prepared


def open_completed_change_cards(*, session: Session, end: FactoryEventRow) -> bool:
    """Open the change cards the turns ``end`` completes, in the event's own write. True when it opened one,
    which answers the coordinator-panel sends that end settles (``send_records.settle_records_at_turn_end``)."""
    # Most ends are other agents' and hold no draft, so look for one before reading the launch.
    if end.session_id is None or session.exec(select(FactoryChangeTurn.turn_seq).where(
        FactoryChangeTurn.session_id == end.session_id, json_array_length(session, FactoryChangeTurn.changes) > 0,
    ).limit(1)).first() is None:
        return False
    completed = completed_turns(session=session, end=end, native_source=TURN_SOURCES.get(end.harness or ""))
    if completed is None:
        return False
    launch = completed.launch
    if completed.turn is None:
        # The coordinator ended, which completes every turn of its launch.
        drafts = list(session.exec(select(FactoryChangeTurn).where(
            FactoryChangeTurn.launch_seq == launch.seq, json_array_length(session, FactoryChangeTurn.changes) > 0,
        ).order_by(col(FactoryChangeTurn.turn_seq))).all())
    else:
        draft = session.get(FactoryChangeTurn, completed.turn.seq)
        drafts = [draft] if draft is not None and draft.launch_seq == launch.seq and draft.changes else []
    for draft in drafts:
        _open_draft(session=session, draft=draft, launch=launch, at=end.at)
    return bool(drafts)


def _open_draft(*, session: Session, draft: FactoryChangeTurn, launch: FactoryEventRow, at: datetime) -> None:
    from cowork.factory.ask_broker import record_opening_in_transaction

    rows = [WorkItemChange.model_validate(data) for data in draft.changes]
    card = _card(ask_id=draft.ask_id, launch=launch, rows=rows, at=at)
    record_opening_in_transaction(db=session, ask=card, user_id=launch.user_id, project_id=launch.project_id,
                                  source="sidecar", source_event_id=draft.ask_id, launch_seq=draft.launch_seq,
                                  turn_seq=draft.turn_seq)
    draft.changes = []
    session.add(draft)
