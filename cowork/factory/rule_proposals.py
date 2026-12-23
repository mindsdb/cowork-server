"""Collect verified proposals during one Factory turn and open its rule card at the end."""

from datetime import UTC, datetime
from hashlib import sha256
from typing import Literal, NamedTuple, Self, cast, get_args
from unicodedata import category
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlalchemy import func
from sqlalchemy.sql.elements import ColumnElement
from sqlmodel import Session, col, select

from cowork.capability_tokens import SessionScope
from cowork.coding.redaction import sanitize
from cowork.common.settings.user_settings import get_user_settings
from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory.ask_answers import AskError, prepare_opening
from cowork.factory.ask_records import Ask, MemorySlot, RuleItem
from cowork.factory.dialect import json_array_length, on_postgresql
from cowork.factory.events import NATIVE_SOURCES, EventSource, MemoryProposed, MemoryProposedData
from cowork.factory.measurement_boundaries import turn_opener
from cowork.factory.models import (
    AskRow, FactoryDroppedRule, FactoryEventRow, FactoryRuleTurn, FactorySessionRow, MemoryRuleQuote, MemorySlotVersion,
)
from cowork.factory.notifier import notifier_for
from cowork.factory.session_launches import active_launch_in_transaction
from cowork.factory.source_text import strip_hidden_characters
from cowork.factory.write_path import read_transaction, write_transaction, writer_lock


RuleKind = Literal["always", "never", "when"]


class RuleRefusal(Exception):
    """A code an agent can act on. ``str()`` stays the bare code; ``hint`` tells the agent what to do instead."""

    def __init__(self, code: str, *, hint: str | None = None) -> None:
        super().__init__(code)
        self.hint = hint

    def agent_text(self) -> str:
        return f"{self}: {self.hint}" if self.hint else str(self)


def valid_rule_text(*, text: str) -> str:
    if not text.strip() or len(text.splitlines()) != 1 or text != text.strip() or "\x00" in text:
        raise ValueError("A memory item must be one line of text")
    text.encode("utf-8")
    if (sanitize(text) != text or strip_hidden_characters(text=text) != text or any(category(c) == "Cf" for c in text)
            or "<!--" in text or "-->" in text):
        raise ValueError("A memory item must be safe to display in full")
    return text


class RuleProposalInput(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    slot: MemorySlot | None = Field(default=None, description="Required, except for a repository fact, which is a lesson.")
    scope: Literal["global", "project", "managed", "repository"]
    kind: RuleKind | None = None
    text: str = Field(min_length=1, max_length=2048)
    quote: str | None = Field(default=None, max_length=2048, description="The user's exact typed words. Never for a repository fact.")
    replaces: str | None = Field(default=None, min_length=1, max_length=2048, description="Exact existing rule or fact to replace in the same scope.")
    repo: str | None = Field(default=None, min_length=1, max_length=512, description=(
        "Repository scope only: one of your work item's repositories, as owner/path or host/owner/path. Optional "
        "when the work item has one repository."))
    evidence: str | None = Field(default=None, max_length=8192, description=(
        "Repository scope only: the foreground call that established the fact, a simple command or one chained only "
        "with &&: the exact command you ran, including any cd prefix. A command that only prints a file's text "
        "doesn't count, and neither does a Read or Grep call."))

    @field_validator("text", "replaces")
    @classmethod
    def _item(cls, value: str | None) -> str | None:
        return valid_rule_text(text=value) if value is not None else None

    @field_validator("quote")
    @classmethod
    def _encodable(cls, value: str | None) -> str | None:
        if value is not None:
            value.encode("utf-8")
        return value

    @model_validator(mode="after")
    def _slot_kind(self) -> Self:
        if self.scope == "repository":
            if self.slot not in (None, "lessons") or self.quote is not None:
                raise ValueError("A repository fact is a lesson that cites evidence, not a quote")
            self.slot = "lessons"
        elif self.slot is None or self.repo is not None or self.evidence is not None:
            raise ValueError("Only a repository fact names a repository and evidence")
        if self.replaces is not None and self.slot != "rules" and self.scope != "repository":
            raise ValueError("Only a changed rule or repository fact can replace another")
        if (self.slot == "rules") != (self.kind is not None):
            raise ValueError("Only a rule takes a kind")
        return self


class ProposalResult(BaseModel):
    """What memory_propose answers: the proposal's ``state``, or the ``error`` code that refused it."""

    #: ``pending`` waits on its turn's card, named by ``ask_id``; ``duplicate`` is already saved and moved ``date``;
    #: ``saved`` is in the file, saved by Autopilot with no card.
    state: Literal["pending", "duplicate", "saved"] | None = None
    error: str | None = None
    #: What the agent can do instead of the refused proposal.
    hint: str | None = None
    ask_id: str | None = None
    #: The saved item's new date, as an ISO 8601 time.
    date: str | None = None

    @model_validator(mode="after")
    def _state_or_error(self) -> Self:
        if (self.state is None) == (self.error is None):
            raise ValueError("A proposal has either a state or an error")
        return self


#: Why a new fact was refused with ``repository_facts_full``: with the facts that wait on the user's decision, it
#: would run the tier past what memory_read returns.
FACTS_FULL_HINT = (
    "this repository's facts already fill what memory_read returns; replace a fact that is no longer true by "
    "naming it in replaces"
)
#: The same refusal when the file alone already runs past what memory_read returns, which no replaces brings back.
FACTS_PAST_CAP_HINT = (
    "this repository's facts already run past what memory_read returns; ask the user to remove facts that are no "
    "longer true with Remove in Memories"
)
#: The same refusal for a fact that names the one it replaces.
REPLACEMENT_FULL_HINT = (
    "the replacement doesn't fit what memory_read returns; shorten it, or ask the user to remove a fact in Memories"
)


def rule_text_hash(*, text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def fact_drop_hash(*, key: str, fact_id: str) -> str:
    """A dropped or removed repository fact's ``FactoryDroppedRule.text_hash``: its tier's key with the fact's id, the
    hash of its normalized text. It refuses the same text, however spaced, in that repository only. Any other item's
    is the ``rule_text_hash`` of its exact text, which refuses that text everywhere."""
    return sha256(f"{key}\0{fact_id}".encode("utf-8")).hexdigest()


#: A Memory mode that saves what agents propose. Off is None.
MemoryMode = Literal["autopilot", "copilot"]
_MEMORY_MODES: frozenset[MemoryMode] = frozenset(get_args(MemoryMode))


def memory_mode() -> MemoryMode | None:
    """``autopilot`` or ``copilot``, or None when memory is off."""
    settings = get_user_settings(LOCAL_SCOPE)
    if settings.memory_enabled and settings.memory_mode in _MEMORY_MODES:
        return cast(MemoryMode, settings.memory_mode)
    return None


def memory_is_on() -> bool:
    return memory_mode() is not None


class TypedQuote(NamedTuple):
    turn_id: str
    at: datetime


def typed_quote_start(*, prompt: str, spans: list[dict], quote: str) -> int | None:
    # Conservatively discard ambiguous origins. Gaps and non-keyboard text
    # separate otherwise adjacent pieces of a user correction.
    end = start = 0
    matched = None
    for span in spans:
        left, right = span["start"], span["end"]
        if left < end or not 0 <= left <= right <= len(prompt):
            return None
        if span["origin"] != "typed":
            start = right
        elif left != end:
            start = left
        end = right
        if matched is None and span["origin"] == "typed":
            offset = prompt.find(quote, start, end)
            if offset >= 0:
                matched = offset
    return matched


def _find_quote(*, db: Session, scope: SessionScope, turn: FactoryEventRow,
                boundaries, quote: str) -> TypedQuote | None:
    if turn.data.get("engine_turn_id") and scope.harness == "codex_engine":
        from cowork.factory.prompt_origins import engine_steer_inputs

        for steer in engine_steer_inputs(db=db, launch_seq=scope.launch_seq, engine_turn_id=turn.data["engine_turn_id"]):
            if quote in steer.prompt:
                if typed_quote_start(prompt=steer.prompt, spans=[span.model_dump() for span in steer.spans], quote=quote) is not None:
                    return TypedQuote("steer:" + steer.id, steer.at)
                return None
    if on_postgresql(db) and "\x00" in quote:
        # PostgreSQL's JSONB holds no NUL character, so no stored prompt holds this quote.
        return None
    position = func.strpos if on_postgresql(db) else func.instr
    candidates = boundaries.where(
        FactoryEventRow.kind == "turn.started", position(col(FactoryEventRow.data)["prompt"].as_string(), quote) > 0,
    ).order_by(col(FactoryEventRow.seq).desc())
    # The latest matching prompt supplies the quote, including its own origins.
    row = db.exec(candidates.limit(1)).first()
    if row and row.data.get("opened_by") == "user" and typed_quote_start(
        prompt=row.data["prompt"], spans=row.data.get("spans", []), quote=quote,
    ) is not None:
        return TypedQuote(row.event_id, row.at)
    return None


def _session_events(*, scope: SessionScope, session_id: str):
    return select(FactoryEventRow).where(
        FactoryEventRow.user_id == scope.user_id, FactoryEventRow.project_id == scope.project_id,
        FactoryEventRow.session_id == session_id, FactoryEventRow.harness == scope.harness,
        FactoryEventRow.seq > scope.launch_seq,
    )


def _open_turn(*, db: Session, scope: SessionScope, session_id: str) -> FactoryEventRow | None:
    """The caller's newest native turn in this launch, unless it has already ended."""
    source = "hook" if scope.harness == "claude_code" else "engine"
    return open_native_turn(db=db, scope=scope, session_id=session_id, source=source)


def open_native_turn(*, db: Session, scope: SessionScope, session_id: str, source: EventSource) -> FactoryEventRow | None:
    """The caller's newest turn in this launch that ``source`` reported, unless it has already ended or the user's
    Stop ended it."""
    session_events = _session_events(scope=scope, session_id=session_id)
    turn = db.exec(session_events.where(FactoryEventRow.source == source, FactoryEventRow.kind == "turn.started")
                   .order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
    if turn is None:
        return None
    turn = turn_opener(db, turn, after_seq=scope.launch_seq, source=source)
    ended = session_events.where(
        FactoryEventRow.seq > turn.seq,
        col(FactoryEventRow.turn_index) == turn.data["turn_index"],
        ((FactoryEventRow.kind == "turn.ended") & (FactoryEventRow.source == source)) |
        ((FactoryEventRow.kind == "stopped") & col(FactoryEventRow.source).in_(("window", "sidecar"))),
    )
    if turn.harness_session_id:
        ended = ended.where(col(FactoryEventRow.harness_session_id).is_(None) |
                            (FactoryEventRow.harness_session_id == turn.harness_session_id))
    return turn if db.exec(ended.limit(1)).first() is None else None


def _collect(*, db: Session, scope: SessionScope, session_id: str, args: RuleProposalInput,
             at: datetime, mode: MemoryMode | None, change_id: str, launch: FactoryEventRow,
             ) -> tuple[ProposalResult, TypedQuote | None]:
    from cowork.factory.memory_versions import rule_kinds, saved_lesson_text, saved_rule_exists
    from cowork.factory.repository_facts import refresh_fact_date

    if mode is None:
        return ProposalResult(error="memory_off"), None
    autopilot = mode == "autopilot"
    if args.scope == "repository":
        return _collect_fact(db=db, scope=scope, session_id=session_id, args=args, at=at, launch=launch,
                             autopilot=autopilot, change_id=change_id), None
    if (args.scope == "managed" or (args.scope == "project" and args.slot == "profile")
            or (args.scope == "global" and args.slot == "lessons")):
        return ProposalResult(error="read_only_scope"), None
    if args.quote is None or not args.quote.strip():
        return ProposalResult(error="missing_quote"), None

    source = "hook" if scope.harness == "claude_code" else "engine"
    boundaries = _session_events(scope=scope, session_id=session_id).where(FactoryEventRow.source == source)
    turn = _open_turn(db=db, scope=scope, session_id=session_id)
    if turn is None:
        return ProposalResult(error="quote_not_typed"), None
    quoted = _find_quote(db=db, scope=scope, turn=turn, boundaries=boundaries, quote=args.quote)
    if quoted is None:
        return ProposalResult(error="quote_not_typed"), None
    # A rule's, profile line's or lesson's drop or Remove refuses its exact text everywhere.
    if db.get(FactoryDroppedRule, (scope.user_id, rule_text_hash(text=args.text))) is not None:
        return ProposalResult(error="dropped_before"), quoted
    replaces = args.replaces
    replaces_kind = None
    text = args.text
    try:
        if args.slot == "lessons":
            # A lesson matches a saved one however it is spaced, as a repository fact does.
            text = saved_lesson_text(session=db, project_id=scope.project_id, text=args.text) or args.text
        present = rule_kinds(session=db, project_id=scope.project_id, scope=args.scope, slot=args.slot, text=text)
        if replaces is None and args.slot == "rules" and present and present != {args.kind}:
            replaces = args.text
        if replaces:
            previous = present if replaces == args.text else rule_kinds(
                session=db, project_id=scope.project_id, scope=args.scope, slot=args.slot, text=replaces)
            if not previous:
                return ProposalResult(error="invalid_argument"), quoted
            if len(previous) == 1 and previous <= {"always", "never", "when"}:
                replaces_kind = next(iter(previous))
        duplicate = saved_rule_exists(session=db, db_uri=scope.db_uri, project_id=scope.project_id,
                                      scope=args.scope, slot=args.slot, text=text, at=at,
                                      kind=args.kind, replaces=replaces, present=present)
    except AskError as error:
        return ProposalResult(error=error.body["detail"]), quoted
    if duplicate is not None:
        if args.slot == "lessons":
            # A lesson Cowork saved lists its source, whose date moves forward too.
            refresh_fact_date(session=db, key=scope.project_id, text=text, at=at)
        return ProposalResult(state="duplicate", date=duplicate.isoformat()), quoted
    item = RuleItem(slot=args.slot, scope=args.scope, text=args.text, rule_kind=args.kind,
                    quote=args.quote, quote_turn_id=quoted.turn_id, quote_at=quoted.at,
                    replaces=replaces, replaces_kind=replaces_kind)
    return _settle(db=db, scope=scope, session_id=session_id, turn=turn, launch=launch, item=item, at=at,
                   autopilot=autopilot, change_id=change_id), quoted


def _collect_fact(*, db: Session, scope: SessionScope, session_id: str, args: RuleProposalInput,
                  at: datetime, launch: FactoryEventRow, autopilot: bool, change_id: str) -> ProposalResult:
    """Check a repository fact's repository and evidence, then settle it like a lesson."""
    from cowork.factory.memory_versions import entry_texts, slot_markdown
    from cowork.factory.repository_facts import (
        OPEN_TURN_HINT, EvidenceMissing, fact_id, find_evidence, normalized_fact, refresh_fact_date,
    )
    from cowork.factory.repository_memory import matching_tier, repository_hint, work_item_repository_tiers

    if args.evidence is None or not args.evidence.strip():
        return ProposalResult(error="missing_evidence")
    tiers = work_item_repository_tiers(session=db, owner_user_id=scope.user_id, project_id=scope.project_id,
                                       work_item_id=scope.work_item_id)
    tier = matching_tier(repo=args.repo, tiers=tiers)
    if tier is None:
        return ProposalResult(error="invalid_argument", hint=repository_hint(tiers=tiers))
    turn = _open_turn(db=db, scope=scope, session_id=session_id)
    if turn is None:
        return ProposalResult(error="evidence_not_found", hint=OPEN_TURN_HINT)
    found = find_evidence(db=db, harness=scope.harness, session_events=_session_events(scope=scope, session_id=session_id),
                          evidence=args.evidence)
    if isinstance(found, EvidenceMissing):
        return ProposalResult(error="evidence_not_found", hint=found.hint)
    dropped = fact_drop_hash(key=tier.key, fact_id=fact_id(args.text))
    if db.get(FactoryDroppedRule, (scope.user_id, dropped)) is not None:
        return ProposalResult(error="dropped_before")
    try:
        markdown = slot_markdown(session=db, key=tier.key, slot="lessons")
    except AskError as error:
        return ProposalResult(error=error.body["detail"])
    by_normal = {normalized_fact(text): text for text in entry_texts(markdown=markdown, slot="lessons")}
    replaces = None
    if args.replaces is not None:
        replaces = by_normal.get(normalized_fact(args.replaces))
        if replaces is None:
            return ProposalResult(error="invalid_argument")
    if normalized_fact(args.text) in by_normal and replaces in (None, by_normal[normalized_fact(args.text)]):
        refresh_fact_date(session=db, key=tier.key, text=args.text, at=at)
        return ProposalResult(state="duplicate", date=at.isoformat())
    item = RuleItem(slot="lessons", scope="repository", text=args.text, replaces=replaces, repo=tier.path,
                    repo_name=tier.name, command=found.command, evidence_seq=found.event.seq)
    waiting = _waiting_facts(db=db, owner=scope.user_id, path=tier.path)
    hint = _facts_full_hint(markdown=markdown, waiting=waiting, item=item)
    if hint is not None:
        return ProposalResult(error="repository_facts_full", hint=hint)
    return _settle(db=db, scope=scope, session_id=session_id, turn=turn, launch=launch, item=item, at=at,
                   autopilot=autopilot, change_id=change_id)


#: The most project lessons and repository facts Autopilot saves with no card in one launch. Past it, each joins
#: the turn's card, where the three-card cap applies.
AUTOMATIC_SAVES_PER_LAUNCH = 5


def _settle(*, db: Session, scope: SessionScope, session_id: str, turn: FactoryEventRow, launch: FactoryEventRow,
            item: RuleItem, at: datetime, autopilot: bool, change_id: str) -> ProposalResult:
    """Autopilot saves a project lesson or a new repository fact at once. Every rule and profile line, any item
    that replaces another, one whose file waits on a Keep or Revert card, and any past the launch's
    ``AUTOMATIC_SAVES_PER_LAUNCH`` join the turn's card."""
    if (autopilot and item.slot == "lessons" and item.replaces is None
            and not _outside_edit_waits(db=db, scope=scope, item=item)
            and _automatic_saves(db=db, scope=scope, session_id=session_id) < AUTOMATIC_SAVES_PER_LAUNCH):
        return _stage_save(db=db, scope=scope, session_id=session_id, launch=launch, item=item, at=at,
                           change_id=change_id)
    return _join_card(db=db, scope=scope, session_id=session_id, turn=turn, launch=launch, item=item, at=at)


def _outside_edit_waits(*, db: Session, scope: SessionScope, item: RuleItem) -> bool:
    """Whether an edit outside Cowork to the item's file waits on the user's Keep or Revert card. It first records
    an edit Cowork hasn't yet, which opens that card, and the card stays when the save stops. An agent's save would
    otherwise take the card back, and the outside edit would stay in the file with no review."""
    from cowork.factory.environment import factory_owner_user_id
    from cowork.factory.memory_change_asks import open_slot_card
    from cowork.factory.memory_versions import capture_slot_file
    from cowork.factory.watched_files import memory_slot_key

    key = memory_slot_key(scope=item.scope, project_id=scope.project_id, repo=item.repo)
    try:
        with db.begin_nested():
            capture_slot_file(session=db, key=key, slot=item.slot)
    except AskError:
        # A file Cowork can't record refuses the save in the same way, and that refusal answers the agent.
        pass
    return open_slot_card(session=db, owner=factory_owner_user_id(), key=key, slot=item.slot) is not None


def _automatic_saves(*, db: Session, scope: SessionScope, session_id: str) -> int:
    """How many items Autopilot saved with no card in the caller's launch, counted up to the bound."""
    saved = _session_events(scope=scope, session_id=session_id).where(
        FactoryEventRow.kind == "memory.proposed", col(FactoryEventRow.data)["result"].as_string() == "saved",
    )
    return len(db.exec(saved.limit(AUTOMATIC_SAVES_PER_LAUNCH)).all())


def _waiting_facts(*, db: Session, owner: str, path: str) -> list[RuleItem]:
    """The facts about the repository at ``path`` that the owner's cards still hold for a Save: the open cards and
    the turn cards still to open of every session, since every session's agents share a repository's facts. The
    three-card cap counts one session's cards instead (``_waiting_cards``)."""
    open_cards = db.exec(select(AskRow.rules).where(
        AskRow.user_id == owner, AskRow.kind == "rule_proposal", AskRow.state == "open",
    ).order_by(AskRow.opened_seq)).all()
    pending_cards = db.exec(select(FactoryRuleTurn.items).where(
        FactoryRuleTurn.user_id == owner, json_array_length(db, FactoryRuleTurn.items) > 0,
    ).order_by(FactoryRuleTurn.turn_seq)).all()
    items = [RuleItem.model_validate(item) for card in [*open_cards, *pending_cards] for item in card]
    return [item for item in items if item.scope == "repository" and item.repo == path and item.decision != "drop"]


def _facts_full_hint(*, markdown: str, waiting: list[RuleItem], item: RuleItem) -> str | None:
    """Why ``item`` can't join a card, or None when it can: saved into ``markdown`` after the ``waiting`` facts, it
    would run the tier past what memory_read returns, which would hide a fact from every agent."""
    from cowork.factory.memory_reads import _capped
    from cowork.factory.memory_versions import _add_line

    saved = markdown
    for fact in [*waiting, item]:
        try:
            saved = _add_line(markdown=saved, item=fact)
        except AskError:
            # The fact it replaces is gone or held twice, so a Save returns its card to review, and a Save from there
            # can add it beside the rest.
            saved = _add_line(markdown=saved, item=fact.model_copy(update={"replaces": None}))
    if not _capped(saved)[1]:
        return None
    if _capped(markdown)[1]:
        return FACTS_PAST_CAP_HINT
    return REPLACEMENT_FULL_HINT if item.replaces else FACTS_FULL_HINT


def _waiting_cards(*, db: Session, scope: SessionScope, session_id: str) -> list[list[dict]]:
    """The items of each of the session's cards that waits on the user: its open cards, then its launch's turn cards
    still to open, the current turn's included."""
    open_cards = db.exec(select(AskRow.rules).where(
        AskRow.user_id == scope.user_id, AskRow.session_id == session_id, AskRow.kind == "rule_proposal",
        AskRow.state == "open",
    ).order_by(AskRow.opened_seq)).all()
    # A later turn can start before the previous end is delivered. Its predecessor already has a promised card.
    pending_cards = db.exec(select(FactoryRuleTurn.items).where(
        FactoryRuleTurn.launch_seq == scope.launch_seq, json_array_length(db, FactoryRuleTurn.items) > 0,
    ).order_by(FactoryRuleTurn.turn_seq)).all()
    return [*open_cards, *pending_cards]


def _holds(items: list[dict], *, facts: bool) -> bool:
    """Whether a card's items hold a repository fact, or with ``facts`` false a quoted item: a rule, profile line
    or lesson."""
    return any((RuleItem.model_validate(item).scope == "repository") == facts for item in items)


def _stage_save(*, db: Session, scope: SessionScope, session_id: str, launch: FactoryEventRow, item: RuleItem,
                at: datetime, change_id: str) -> ProposalResult:
    """Stage the item as a new version of its slot under ``change_id``, with its source, for ``_publish_save``."""
    from cowork.factory.memory_versions import AgentActor, stage_agent_save
    from cowork.factory.repository_facts import save_fact_source
    from cowork.factory.watched_files import memory_slot_key

    key = memory_slot_key(scope=item.scope, project_id=scope.project_id, repo=item.repo)
    agent = AgentActor(agent=launch.data.get("name"), session_id=session_id, work_item_id=scope.work_item_id)
    try:
        with db.begin_nested():
            stage_agent_save(session=db, key=key, item=item, agent=agent, change_id=change_id, at=at)
            save_fact_source(session=db, key=key, item=item, saved_by="automatically", session_id=session_id,
                             work_item_id=scope.work_item_id, harness=scope.harness, at=at)
    except AskError as error:
        return _refused_save(error.body["detail"])
    return ProposalResult(state="saved")


#: Why an Autopilot save didn't stand: an edit outside Cowork reached its file first. That edit usually waits on
#: the user's Keep or Revert card, but not when the file is back at the bytes the save replaced, so the hint says
#: what happens in either case.
SLOT_CHANGED_HINT = (
    "the file changed outside Cowork, so nothing was saved; propose it again, and while the user's Keep or Revert "
    "card for that change is open, the proposal joins your turn's card"
)
#: Why an Autopilot save didn't stand: Cowork couldn't write its file.
PUBLICATION_FAILED_HINT = "Cowork couldn't write the file, so nothing was saved; propose it again"
#: The hint of each refusal an Autopilot save's publication answers with that tells the agent what to do.
_REFUSED_SAVE_HINTS = {"memory_slot_changed": SLOT_CHANGED_HINT, "memory_publication_failed": PUBLICATION_FAILED_HINT}


def _refused_save(code: str) -> ProposalResult:
    return ProposalResult(error=code, hint=_REFUSED_SAVE_HINTS.get(code))


def _publish_save(*, db_uri: str, change_id: str) -> ProposalResult:
    """Write a staged Autopilot save to its file, as a card's Save is written. Call it under the writer lock that
    staged the save.

    A save whose write fails or meets an edit outside Cowork is settled at once (``settle_failed_change``), so its
    file takes new changes again. It stands when its bytes already reached the file. Otherwise it never writes the
    file and keeps no source, and an outside edit keeps its bytes and opens its Keep or Revert card. A save Cowork
    can't settle, because it can't read the file, is refused too and waits for the next start, which settles it in
    the same way and never writes it (``refuse_unsettled_save``).
    """
    from cowork.factory.memory_versions import publish_rule_slots, refuse_unsettled_save, settle_failed_change

    try:
        publish_rule_slots(db_uri=db_uri, ask_id=change_id)
    except AskError as error:
        try:
            with write_transaction(db_uri=db_uri) as db:
                landed = settle_failed_change(session=db, change_id=change_id)
        except AskError as unsettled:
            with write_transaction(db_uri=db_uri) as db:
                refuse_unsettled_save(session=db, change_id=change_id)
            return _refused_save(unsettled.body["detail"])
        if not landed:
            return _refused_save(error.body["detail"])
    with read_transaction(db_uri=db_uri) as db:
        published = db.exec(select(MemorySlotVersion).where(MemorySlotVersion.ask_id == change_id)).first()
    if published is None:
        # An outside edit reached the file before the write, so Cowork took the save back (``_reconcile_files``).
        return _refused_save("memory_slot_changed")
    # No event records the new version, so open windows reload Memories on this signal.
    notifier_for(db_uri=db_uri).publish_state_change()
    return ProposalResult(state="saved")


def append_automatic_save(*, session: Session, version: MemorySlotVersion) -> None:
    """Append the ``saved`` memory.proposed of the Autopilot save ``version`` holds, as ``propose`` appends every other
    outcome. Call it in the transaction that clears the save's ``publish_from``
    (``memory_versions._record_agent_save``), so a save a start finishes records the event too, and a crash can't
    keep a save without it.

    The save's agent (``AgentActor``), its quote and the agent's session row name what the proposal named. Autopilot
    stages one quote with each save (``stage_agent_save``). A records delete that took the session's row before a
    start finished the save took the session's events too, so the save records none then, and the start goes on.
    """
    from cowork.factory.event_stream import append_in_transaction
    from cowork.factory.memory_versions import AgentActor
    from cowork.factory.session_state import SessionProjection
    from cowork.factory.watched_files import REPOSITORY_KEY_PREFIX

    agent = AgentActor.model_validate(version.actor)
    quote = session.exec(select(MemoryRuleQuote).where(
        MemoryRuleQuote.project_key == version.project_key, MemoryRuleQuote.slot == version.slot,
        MemoryRuleQuote.version == version.version,
    )).one_or_none()
    row = session.get(FactorySessionRow, agent.session_id)
    if quote is None or row is None:
        return
    scope = "repository" if version.project_key.startswith(REPOSITORY_KEY_PREFIX) else "project"
    append_in_transaction(session=session, event=MemoryProposed(
        session_id=agent.session_id, user_id=row.user_id, work_item_id=agent.work_item_id, project_id=row.project_id,
        harness=SessionProjection.model_validate(row.projection).harness, source="mcp", at=version.created_at,
        data=MemoryProposedData(
            result="saved", quote_passed=quote.turn_id is not None, quote_turn_id=quote.turn_id, slot=version.slot,
            scope=scope, origin="command" if scope == "repository" else "quoted",
        ),
    ))


def _join_card(*, db: Session, scope: SessionScope, session_id: str, turn: FactoryEventRow, launch: FactoryEventRow,
               item: RuleItem, at: datetime) -> ProposalResult:
    """Add the item to its turn's card, which opens when the turn ends."""
    draft = db.get(FactoryRuleTurn, turn.seq)
    # Quoted items and facts each have three slots, so facts never use up a rule's. A card holding both
    # counts for both, so the first item of its class on a turn's card takes one of that class's slots.
    facts = item.scope == "repository"
    if draft is None or not _holds(draft.items, facts=facts):
        cards = _waiting_cards(db=db, scope=scope, session_id=session_id)
        if sum(_holds(items, facts=facts) for items in cards) >= 3:
            return ProposalResult(error="too_many_proposals")
    if draft is None:
        draft = FactoryRuleTurn(turn_seq=turn.seq, ask_id=f"rule-{turn.event_id}", user_id=scope.user_id,
                                session_id=session_id, launch_seq=scope.launch_seq, items=[])
    data = item.model_dump(mode="json")
    if data not in draft.items:
        items = [*draft.items, data]
        # A clicked decision must refer to the entire original card. The ask broker
        # and the event stream share the redactor's bounded display representation.
        card = _card(draft=draft, launch=launch, items=items, at=at)
        if not _fits_opening(card=card, launch=launch):
            return ProposalResult(error="too_many_proposals")
        draft.items = items
        db.add(draft)
    return ProposalResult(state="pending", ask_id=draft.ask_id)


def propose(*, scope: SessionScope, session_id: str, args: RuleProposalInput) -> dict:
    from cowork.factory.event_stream import append_in_transaction
    from cowork.factory.memory_versions import AUTOMATIC_SAVE_CHANGE_PREFIX

    mode = memory_mode()
    if mode is not None and scope.harness == "codex_engine":
        from cowork.factory.engine_events import drain_engine_events

        drain_engine_events(db_uri=scope.db_uri, session_id=session_id)
    at = datetime.now(UTC)

    def proposed(result: ProposalResult, quoted: TypedQuote | None) -> MemoryProposed:
        return MemoryProposed(
            session_id=session_id, user_id=scope.user_id, work_item_id=scope.work_item_id,
            project_id=scope.project_id, harness=scope.harness, source="mcp", at=at,
            data=MemoryProposedData(result=result.state or result.error, quote_passed=quoted is not None,
                                    quote_turn_id=quoted.turn_id if quoted else None, slot=args.slot, scope=args.scope,
                                    origin="command" if args.scope == "repository" else "quoted", ask_id=result.ask_id),
        )

    change_id = f"{AUTOMATIC_SAVE_CHANGE_PREFIX}{uuid4().hex}"
    # Hold the writer from the staged save through its publication, as a card's Save does.
    with writer_lock(db_uri=scope.db_uri):
        # The user can change the Memory mode while the proposal waits on the writer; the mode in force now decides.
        mode = memory_mode()
        with write_transaction(db_uri=scope.db_uri) as db:
            launch = active_launch_in_transaction(session=db, session_id=session_id)
            if launch is None or launch.seq != scope.launch_seq:
                raise RuleRefusal("unknown_session")
            result, quoted = _collect(db=db, scope=scope, session_id=session_id, args=args, at=at, mode=mode,
                                      change_id=change_id, launch=launch)
            if result.state != "saved":
                append_in_transaction(session=db, event=proposed(result, quoted))
        if result.state == "saved":
            result = _publish_save(db_uri=scope.db_uri, change_id=change_id)
            # A save that stands appended its event with its publication (``append_automatic_save``).
            if result.state != "saved":
                with write_transaction(db_uri=scope.db_uri) as db:
                    append_in_transaction(session=db, event=proposed(result, quoted))
    notifier_for(db_uri=scope.db_uri).publish()
    if result.error is not None:
        raise RuleRefusal(result.error, hint=result.hint)
    return result.model_dump(exclude_none=True)


class CompletedTurns(NamedTuple):
    """The turns an end event completes, for the cards their drafts promised."""

    launch: FactoryEventRow
    #: The ended turn's start, or None when the agent's session ended, which completes every turn of the launch.
    turn: FactoryEventRow | None


def completed_turns(*, session: Session, end: FactoryEventRow, native_source: EventSource | None) -> CompletedTurns | None:
    """What ``end`` completes for an agent whose turns ``native_source`` reports: its native turn end, a confirmed
    Stop of that turn, or the end of its session, or None for any other event."""
    launcher_end = end.kind == "session.ended" and end.source == "launcher"
    confirmed_stop = end.kind == "stopped" and end.source in {"window", "sidecar"}
    if end.session_id is None or native_source is None or (end.source != native_source and not launcher_end and not confirmed_stop):
        return None
    launch = session.exec(select(FactoryEventRow).where(
        FactoryEventRow.session_id == end.session_id, FactoryEventRow.source == "launcher",
        FactoryEventRow.kind == "session.launching", FactoryEventRow.seq < end.seq,
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
    if launch is None or (launch.user_id, launch.project_id, launch.harness) != (end.user_id, end.project_id, end.harness):
        return None
    # A confirmed process exit or End agent can precede the final native turn-end, so it completes every turn.
    if end.kind == "session.ended":
        return CompletedTurns(launch=launch, turn=None)
    if end.data.get("turn_index") is None:
        return None
    # Turn-end delivery may lag the next start. Select the start by native turn number within this launch.
    starts = select(FactoryEventRow).where(
        FactoryEventRow.session_id == end.session_id, FactoryEventRow.user_id == end.user_id,
        FactoryEventRow.project_id == end.project_id, FactoryEventRow.harness == end.harness,
        FactoryEventRow.kind == "turn.started", FactoryEventRow.source == native_source,
        FactoryEventRow.seq > launch.seq, FactoryEventRow.seq < end.seq,
        col(FactoryEventRow.turn_index) == end.data["turn_index"],
    )
    if confirmed_stop and end.harness_session_id:
        starts = starts.where(FactoryEventRow.harness_session_id == end.harness_session_id)
    turn = session.exec(starts.order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
    if turn is not None:
        turn = turn_opener(session, turn, after_seq=launch.seq, source=native_source)
    if turn is None or (turn.prompt_id and end.prompt_id and turn.prompt_id != end.prompt_id):
        return None
    return CompletedTurns(launch=launch, turn=turn)


def open_completed_rule_cards(*, session: Session, end: FactoryEventRow) -> None:
    completed = completed_turns(session=session, end=end, native_source=NATIVE_SOURCES.get(end.harness))
    if completed is None:
        return
    launch = completed.launch
    # Deliver every card already promised by this launch in the same transaction.
    if completed.turn is None:
        drafts = session.exec(select(FactoryRuleTurn).where(
            FactoryRuleTurn.launch_seq == launch.seq, json_array_length(session, FactoryRuleTurn.items) > 0,
        ).order_by(FactoryRuleTurn.turn_seq)).all()
        for draft in drafts:
            _open_draft(session=session, draft=draft, launch=launch, at=end.at)
        return
    # Consume the ended turn's draft once.
    draft = session.get(FactoryRuleTurn, completed.turn.seq)
    if draft is not None and draft.launch_seq == launch.seq and draft.items:
        _open_draft(session=session, draft=draft, launch=launch, at=end.at)


def _counted(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _card_summary(*, agent: str, rules: list[RuleItem]) -> str:
    """The card's heading, counting rules, lessons and repository facts apart, as the desktop's rule card heading
    does: a fact is a repository item, a lesson any other item of the lessons slot, and the rest are rules."""
    facts = sum(rule.scope == "repository" for rule in rules)
    lessons = sum(rule.scope != "repository" and rule.slot == "lessons" for rule in rules)
    parts = [_counted(count, noun) for count, noun in
             ((len(rules) - facts - lessons, "rule"), (lessons, "lesson"), (facts, "fact")) if count]
    counted = parts[0] if len(parts) == 1 else (
        " and ".join(parts) if len(parts) == 2 else f"{', '.join(parts[:-1])}, and {parts[-1]}")
    return f"{agent} wants to remember {counted}"


def _card(*, draft: FactoryRuleTurn, launch: FactoryEventRow, items: list[dict], at: datetime) -> Ask:
    rules = [RuleItem.model_validate(item) for item in items]
    return Ask(ask_id=draft.ask_id, kind="rule_proposal", session_id=launch.session_id, work_item_id=launch.work_item_id,
               harness=launch.harness, summary=_card_summary(agent=launch.data["name"], rules=rules), rules=rules,
               messages_unchecked=launch.harness == "claude_code", answerable_in=["inbox"], opened_at=at)


def _fits_opening(*, card: Ask, launch: FactoryEventRow) -> bool:
    from cowork.factory.ask_records import AskOpenedData
    from cowork.factory.event_stream import bounded_data
    from cowork.factory.events import AskOpened

    prepared = prepare_opening(ask=card)
    if prepared.rules != card.rules or prepared.answerable_in != card.answerable_in:
        return False
    event = AskOpened(user_id=launch.user_id, project_id=launch.project_id, work_item_id=launch.work_item_id,
                      session_id=launch.session_id, harness=launch.harness, source="sidecar",
                      data=AskOpenedData(**prepared.model_dump()))
    wire = bounded_data(event=event)
    return wire.get("rules") == [item.model_dump(mode="json") for item in card.rules] and wire.get("answerable_in") == ["inbox"]


def _open_draft(*, session: Session, draft: FactoryRuleTurn, launch: FactoryEventRow, at: datetime) -> None:
    from cowork.factory.ask_broker import record_opening_in_transaction

    card = _card(draft=draft, launch=launch, items=draft.items, at=at)
    record_opening_in_transaction(db=session, ask=card, user_id=launch.user_id, project_id=launch.project_id,
                                  source="sidecar", source_event_id=draft.ask_id, launch_seq=draft.launch_seq,
                                  turn_seq=draft.turn_seq)
    draft.items = []
    session.add(draft)
