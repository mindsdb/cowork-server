"""Resolve a reviewed memory card and serve the quote's stored source."""

from datetime import UTC, datetime
from typing import Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from sqlalchemy import ColumnElement, and_, or_
from sqlmodel import Session, col, select

from cowork.factory.agent_costs import local_midnight
from cowork.factory.ask_answers import AskError
from cowork.factory.ask_records import RuleItem
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.events import MemoryDecision, MemoryOrigin, RuleDecisionData
from cowork.factory.models import AskRow, FactoryDroppedRule, FactoryEventRow, FactoryRuleTurn, MemorySlotVersion
from cowork.factory.notifier import notifier_for
from cowork.factory.rule_proposals import RuleKind, fact_drop_hash, memory_is_on, rule_text_hash, valid_rule_text
from cowork.factory.watched_files import memory_slot_key
from cowork.factory.write_path import read_transaction, write_transaction, writer_lock


class RuleChoice(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    index: int = Field(ge=0)
    decision: Literal["save", "drop"]
    text: str | None = Field(default=None, max_length=2048)
    rule_kind: RuleKind | None = None

    @field_validator("text")
    @classmethod
    def _item(cls, value: str | None) -> str | None:
        return valid_rule_text(text=value) if value is not None else None

    @model_validator(mode="after")
    def _only_edit_on_save(self) -> Self:
        if self.decision == "drop" and (self.text is not None or self.rule_kind is not None):
            raise ValueError("Drop takes no edited item")
        return self


class RuleAnswer(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    items: list[RuleChoice] = Field(min_length=1)


class RuleSource(BaseModel):
    turn_id: str
    prompt: str
    at: AwareDatetime
    quote_start: int
    quote_end: int

    @classmethod
    def from_input(cls, *, turn_id: str, prompt: str, at: datetime, spans: list[dict], quote: str) -> Self:
        from cowork.factory.rule_proposals import typed_quote_start

        start = typed_quote_start(prompt=prompt, spans=spans, quote=quote)
        if start is None:
            raise AskError(status_code=404, body={"detail": "Source turn not found"})
        return cls(turn_id=turn_id, prompt=prompt, at=at, quote_start=start, quote_end=start + len(quote))


def _owned_card(*, session: Session, owner: str, ask_id: str) -> AskRow:
    ask = session.get(AskRow, ask_id)
    if ask is None or ask.kind != "rule_proposal" or ask.user_id != owner:
        raise AskError(status_code=404, body={"detail": "Rule card not found"})
    return ask


def source(*, db_uri: str, owner: str, ask_id: str, index: int) -> RuleSource:
    with read_transaction(db_uri=db_uri) as db:
        row = _owned_card(session=db, owner=owner, ask_id=ask_id)
        if 0 <= index < len(row.rules):
            item = RuleItem.model_validate(row.rules[index])
            if item.quote_turn_id and item.quote:
                if item.quote_turn_id.startswith("steer:"):
                    from cowork.factory.prompt_origins import engine_steer_input_by_id

                    draft = db.exec(select(FactoryRuleTurn).where(FactoryRuleTurn.ask_id == ask_id)).first()
                    steer = engine_steer_input_by_id(db=db, launch_seq=draft.launch_seq,
                                                    receipt_id=item.quote_turn_id.removeprefix("steer:")) if draft else None
                    if steer is not None:
                        return RuleSource.from_input(turn_id=item.quote_turn_id, prompt=steer.prompt, at=steer.at,
                                                     spans=[span.model_dump() for span in steer.spans], quote=item.quote)
                else:
                    turn = db.exec(select(FactoryEventRow).where(
                        FactoryEventRow.event_id == item.quote_turn_id, FactoryEventRow.kind == "turn.started",
                        FactoryEventRow.user_id == owner, FactoryEventRow.project_id == row.project_id,
                        FactoryEventRow.session_id == row.session_id,
                    )).first()
                    if turn is not None and isinstance(prompt := turn.data.get("prompt"), str):
                        return RuleSource.from_input(turn_id=turn.event_id, prompt=prompt, at=turn.at,
                                                     spans=turn.data.get("spans", []), quote=item.quote)
    raise AskError(status_code=404, body={"detail": "Source turn not found"})


def _choice_items(*, row: AskRow, body: object) -> list[RuleItem]:
    invalid = AskError(status_code=422, body={"detail": "Invalid answer for this ask"})
    try:
        choices = sorted(RuleAnswer.model_validate(body).items, key=lambda choice: choice.index)
    except ValidationError:
        raise invalid from None
    if [choice.index for choice in choices] != list(range(len(row.rules))):
        raise invalid
    items = []
    for choice, data in zip(choices, row.rules, strict=True):
        item = RuleItem.model_validate(data)
        if choice.rule_kind is not None and item.slot != "rules":
            raise invalid
        text = choice.text if choice.text is not None else item.text
        kind = choice.rule_kind if choice.rule_kind is not None else item.rule_kind
        decision = "edit" if (text, kind) != (item.text, item.rule_kind) else choice.decision
        items.append(item.model_copy(update={"decision": decision, "text": text, "rule_kind": kind}))
    return items


def _decision_event(*, session: Session, row: AskRow, index: int, item: RuleItem, at: datetime,
                    decision: Literal["save", "edit", "drop", "undo"]) -> None:
    # A repository fact cites a command rather than a quote.
    if item.learned_by_anton:
        origin: MemoryOrigin = "learned_by_anton"
    elif item.scope == "repository":
        origin = "command"
    else:
        origin = "quoted"
    append_in_transaction(session=session, event=MemoryDecision(
        session_id=row.session_id, user_id=row.user_id, project_id=row.project_id,
        work_item_id=row.work_item_id, harness=row.harness, source="window", at=at, data=RuleDecisionData(
            ask_id=row.ask_id, index=index, origin=origin,
            decision=decision, waited_seconds=max(0.0, (at - row.opened_at).total_seconds()),
        ),
    ))


def _drafted_card(*, session: Session, row: AskRow, turn: FactoryRuleTurn | None) -> bool:
    """Whether the card came from an agent's drafted rule turn.

    Its rule turn says so. A records delete removes the agent's rule turns
    and keeps its asks with their ``ask.opened`` events
    (``cowork.factory.records_delete``), and the sidecar opened every drafted
    card under the card's own id (``rule_proposals._open_draft``), so the
    opening still says so once the turn is gone.
    """
    if turn is not None:
        return True
    opening = session.get(FactoryEventRow, row.opened_seq)
    return (opening is not None and opening.kind == "ask.opened" and opening.source == "sidecar"
            and opening.source_event_id == row.ask_id)


def _undo_published(ask_id: ColumnElement[str] | str) -> ColumnElement[bool]:
    """Whether an Undo of the card published, read from the card's memory versions.

    An Undo stages a restoration of each slot it saves back, and the
    publication that finishes it leaves no version of the card waiting
    (``memory_versions._publish_decision``). Memory stays through a records
    delete, so this holds for a card whose rule turn a delete removed.
    """
    restored = select(MemorySlotVersion.version).where(
        MemorySlotVersion.ask_id == ask_id, col(MemorySlotVersion.restored_from).is_not(None),
    ).exists()
    waiting = select(MemorySlotVersion.version).where(
        MemorySlotVersion.ask_id == ask_id, col(MemorySlotVersion.publish_from).is_not(None),
    ).exists()
    return and_(restored, ~waiting)


def rule_card_undone() -> ColumnElement[bool]:
    """Whether a rule card's Undo is done, for a query that outer-joins the card's ``FactoryRuleTurn`` to ``AskRow``.

    The turn's ``undone_at`` says so while the turn exists, and the card's
    memory versions do once a records delete removed it.
    """
    has_turn = col(FactoryRuleTurn.turn_seq).is_not(None)
    return or_(
        and_(has_turn, col(FactoryRuleTurn.undone_at).is_not(None)),
        and_(~has_turn, _undo_published(AskRow.ask_id)),
    )


def decide(*, session: Session, db_uri: str, row: AskRow, body: object, at: datetime) -> AskError | None:
    from cowork.factory.memory_versions import refresh_replacements, save_rule_items

    turn = session.exec(select(FactoryRuleTurn).where(FactoryRuleTurn.ask_id == row.ask_id)).first()
    if not _drafted_card(session=session, row=row, turn=turn):
        raise AskError(status_code=409, body={"reason": "proposal_unavailable"})
    if save_pending(row=row):
        if isinstance(body, dict) and body.keys() == {"retry"} and body["retry"] is True:
            return
        repeated = _choice_items(row=row, body=body)
        if all(item.text == original["text"] and item.rule_kind == original.get("rule_kind")
               and (item.decision == "drop") == (original.get("decision") == "drop")
               for item, original in zip(repeated, row.rules, strict=True)):
            return
        raise AskError(status_code=409, body={"detail": "memory_publication_pending"})
    items = _choice_items(row=row, body=body)
    selected = [item for item in items if item.decision != "drop"]
    if selected and not memory_is_on():
        raise AskError(status_code=409, body={"reason": "memory_off"})
    if any(item.slot == "lessons" and item.scope == "global" for item in selected):
        raise AskError(status_code=409, body={"detail": "read_only_scope"})
    try:
        with session.begin_nested():
            save_rule_items(session=session, db_uri=db_uri, ask=row, items=items, at=at)
    except AskError as error:
        if error.body.get("detail") != "replaced_rule_changed":
            raise
        refresh_replacements(session=session, row=row)
        return error
    row.rules = [item.model_dump(mode="json") for item in items]
    session.add(row)
    if not selected:
        finish_publication(session=session, row=row, restoring=False)


def _dropped_hash(*, row: AskRow, item: RuleItem) -> str:
    """A dropped item's ``FactoryDroppedRule`` key: a repository fact's blocks its text, however spaced, in its own
    repository only, as a Remove's does, and a rule's, profile line's or lesson's blocks its exact text everywhere."""
    from cowork.factory.repository_facts import fact_id

    if item.scope != "repository":
        return rule_text_hash(text=item.text)
    key = memory_slot_key(scope=item.scope, project_id=row.project_id, repo=item.repo)
    return fact_drop_hash(key=key, fact_id=fact_id(item.text))


def save_pending(*, row: AskRow) -> bool:
    return row.kind == "rule_proposal" and row.state == "open" and any(item.get("decision") for item in row.rules)


def finish_publication(*, session: Session, row: AskRow, restoring: bool) -> None:
    from cowork.factory.ask_broker import finish_in_transaction

    now = datetime.now(UTC)
    if restoring:
        # A records delete removes the agent's rule turns and keeps its asks,
        # so an Undo can find no turn. The undo is still recorded.
        turn = session.exec(select(FactoryRuleTurn).where(FactoryRuleTurn.ask_id == row.ask_id)).one_or_none()
        if turn is not None:
            if turn.undone_at is not None:
                return  # A decision from an older build was already recorded.
            turn.undone_at = now
            session.add(turn)
    elif not save_pending(row=row):
        return
    for index, data in enumerate(row.rules):
        item = RuleItem.model_validate(data)
        if item.decision == "drop":
            if restoring:
                continue
            session.merge(FactoryDroppedRule(user_id=row.user_id, text_hash=_dropped_hash(row=row, item=item)))
        assert item.decision is not None
        _decision_event(session=session, row=row, index=index, item=item,
                        at=now, decision="undo" if restoring else item.decision)
    if not restoring:
        finish_in_transaction(session=session, row=row, state="answered", source="window", at=now)


def undo(*, db_uri: str, owner: str, ask_id: str) -> AskRow:
    from cowork.factory.memory_versions import publish_rule_slots, undo_rule_items

    at = datetime.now(UTC)
    with writer_lock(db_uri=db_uri):
        with write_transaction(db_uri=db_uri) as db:
            row = _owned_card(session=db, owner=owner, ask_id=ask_id)
            turn = db.exec(select(FactoryRuleTurn).where(FactoryRuleTurn.ask_id == ask_id)).first()
            pending = db.exec(select(MemorySlotVersion.version).where(
                MemorySlotVersion.ask_id == ask_id, col(MemorySlotVersion.restored_from).is_not(None),
                col(MemorySlotVersion.publish_from).is_not(None),
            ).limit(1)).first() is not None
            # A records delete removes the card's rule turn; its memory versions then say whether it was undone.
            undone = turn.undone_at is not None if turn is not None else db.scalar(select(_undo_published(ask_id)))
            if (not _drafted_card(session=db, row=row, turn=turn) or undone or row.answered_at is None
                    or row.state != "answered" or (not pending and row.answered_at < local_midnight(now=at))):
                raise AskError(status_code=409, body={"reason": "undo_unavailable"})
            if not pending:
                undo_rule_items(session=db, db_uri=db_uri, ask=row, at=at)
        published = publish_rule_slots(db_uri=db_uri, ask_id=ask_id)
    notifier_for(db_uri=db_uri).publish()
    assert published is not None
    return published
