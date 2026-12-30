"""The store's ordered event stream: the one append call, and the reads the
stream route serves.

Every producer uses the same event writer. ``append_event`` skips a
duplicate producer event before running its record writes. When a work item
changes, ``commit_work_item_change`` builds the event from that transaction's
rows. Both paths give out the next ``seq``, bound and redact the event's data,
mark the chat fields a bound cut, and commit the records with their event
before waking any open stream.

Because every append holds the write lock from its first statement, each
``seq`` commits in order: a reader that sees ``seq`` N has seen every ``seq``
below it. That is what lets a stream resume from a cursor with no gap and no
repeat.

Like every factory write, ``append_event`` runs on a worker thread
(``asyncio.to_thread``), never on the event loop, and never inside another
``write_transaction``.
"""

import asyncio
import json
import os
import re
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Any, NamedTuple
from uuid import uuid4

from pydantic import BaseModel, Field, JsonValue
from sqlmodel import Session, col, select

from cowork.coding.redaction import (
    MAX_REDACTION_INPUT_CHARS,
    MAX_SANITIZED_ITEMS,
    MAX_SANITIZED_STRING_CHARS,
    REDACTED,
    redact_text,
    sanitize_reporting_cuts,
    sanitize_with_remaining_budget,
)
from cowork.factory.access import readable_owner, session_owner
from cowork.factory.caller import in_org_mode
from cowork.factory.contract import SESSION_EVENT_KINDS
from cowork.factory.dialect import on_postgresql
from cowork.factory.environment import factory_desktop_owner
from cowork.factory.events import (
    ENVELOPE_FIELDS, NOT_BACK_REASON, PROCESS_EXIT_REASON, FactoryEvent, MailSent, Stopped, ToolUsed, TurnEnded,
    TurnStarted, UsageRequest, WorkItemChanged, WorkItemCreated,
)
from cowork.factory.hidden_prompts import hide_in_event
from cowork.factory.inbox_new import mark_new
from cowork.factory.input_contracts import MAX_INPUT_SPANS
from cowork.factory.epoch import writable_stream
from cowork.factory.models import STREAM_ROW_ID, FactoryEventRow, FactoryStreamState
from cowork.factory.notifier import notifier_for
from cowork.factory.records import update_session_records
from cowork.factory.session_rows import project_session_event
from cowork.factory.session_state import INACTIVE_SESSION_STATES
from cowork.factory.write_path import read_transaction, write_transaction

#: A tool's output keeps its first 8 KiB of UTF-8.
TOOL_OUTPUT_BYTES = 8 * 1024

#: The fields of each chat kind's data that ``partial_fields`` names when a
#: bound cut them, in the order it lists them. Redaction alone marks none.
_CUT_FIELDS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "turn.started": ("prompt",), "turn.ended": ("reply",), "tool.used": ("input", "output"),
})

#: The work item kinds, whose ``partial_fields`` names every field a
#: preview shortened or redacted.
_WORK_ITEM_KINDS = ("work_item.created", "work_item.changed")

#: How many events one read of the stream takes.
READ_BATCH = 500

#: About how many bytes of item JSON one page of an agent's events, or of a
#: work item's, holds. The page stops before the item that would pass it,
#: keeping at least one item, and says that more follow (``page_frames``).
SESSION_EVENTS_PAGE_BYTES = 4 * 1024 * 1024

#: How long an idle stream waits before it sends a keep-alive comment.
KEEPALIVE_SECONDS = 15.0

#: The envelope fields a producer sets that are stored as they are. The
#: writer sets ``at`` itself, from ``received_at`` when the source gave none.
_ENVELOPE_COLUMNS = ENVELOPE_FIELDS - {"at"}

_MISSING = object()

#: A frame id, ``<epoch>:<seq>``, as ``Last-Event-ID`` sends it back.
_EVENT_ID = re.compile(r"(\d{1,19}):(\d{1,19})")

#: A bare ``seq``, the other form ``?after=`` takes.
_SEQ = re.compile(r"\d{1,19}")

#: The event kinds that mark a MindsHub-served agent's total due whatever the
#: session row projected: a turn end, and an end, failure or interruption.
_READ_EVENT_KINDS = frozenset({"turn.ended", "session.ended", "failed", "interrupted"})

#: What a caller writes in the event's transaction. It gets the stored row,
#: ``seq`` included, and runs only when the event is new.
RecordWrites = Callable[[Session, FactoryEventRow], None]


class AppendResult(NamedTuple):
    """The stored event, and whether this call stored it. A duplicate's
    ``row`` is the event stored before, read back from the database."""

    row: FactoryEventRow
    stored: bool


class _EventPreview(NamedTuple):
    data: dict[str, Any]
    #: A work item's fields the preview changed, or a chat kind's fields a
    #: bound cut (``_CUT_FIELDS``); None for every other kind.
    partial_fields: list[str] | None = None


class StreamPosition(NamedTuple):
    """The stream's epoch and the last ``seq`` given out, from one read."""

    epoch: int
    last_seq: int

    def serves(self, cursor: "EventCursor") -> bool:
        """Whether a stream can resume after ``cursor``: from this epoch, or
        from an ``?after=<seq>`` that names none, and never past the newest
        event."""
        return (cursor.epoch is None or cursor.epoch == self.epoch) and cursor.seq <= self.last_seq


class UnknownSession(LookupError):
    """The reader sees no Agents row with the session's id."""


class EventCursor(NamedTuple):
    """Where a stream resumes: after ``seq``, in ``epoch`` when the caller
    sent one."""

    epoch: int | None
    seq: int


def append_event(*, db_uri: str, event: FactoryEvent, records: RecordWrites | None = None) -> AppendResult:
    """Store ``event`` as the stream's next event, with ``records`` in the
    same transaction.

    A ``records`` that raises rolls the event back with it. An event whose
    ``(source, session_id, source_event_id)`` is already stored stores
    nothing and runs no ``records``.
    """
    received_at = datetime.now(UTC)
    preview = _event_preview(event=event)
    with write_transaction(db_uri=db_uri) as session:
        result = _append(session=session, event=event, records=records, received_at=received_at, preview=preview)
        if not result.stored:
            return result
        released = []
        if event.kind in {"session.ended", "interrupted", "session.launching"} or (
            event.harness == "codex_engine" and event.kind in {"turn.ended", "failed"}
        ):
            from cowork.factory.ask_broker import withdraw_for_session_event

            released = withdraw_for_session_event(session=session, event=event)
    notifier_for(db_uri=db_uri).publish()
    if released:
        from cowork.factory.ask_broker import get_ask_broker

        get_ask_broker(db_uri=db_uri).release_closed(ask_ids=released)
    return result


def append_in_transaction(
    *, session: Session, event: FactoryEvent, records: RecordWrites | None = None,
    cut_fields: frozenset[str] = frozenset(),
) -> AppendResult:
    """Append to the caller's factory write transaction. Its owner notifies after commit.

    ``cut_fields`` names the fields of ``event``'s data that its producer
    already cut before this call, as ``claude_hook_mapping.tool_used_data``
    cuts a structured tool response, which the append's own bounds can't see.
    The stored ``partial_fields`` marks them beside the append's own cuts,
    among the fields ``event``'s kind marks (``_CUT_FIELDS``).
    """
    return _append(
        session=session, event=event, records=records, received_at=datetime.now(UTC),
        preview=_event_preview(event=event, cut_fields=cut_fields),
    )


def _settles_nothing(*, row: FactoryEventRow) -> bool:
    """Whether ``row`` is the sidecar's ``historical`` restored end of a
    prompt still queued under a turn that runs on (``tray_phantoms``): no
    model ran for it, so it marks no MindsHub read due, and a read already
    due keeps its time and its attempts."""
    return (
        row.kind == "turn.ended" and row.source == "sidecar" and isinstance(row.data, dict)
        and row.data.get("historical") is True
    )


def _append(*, session: Session, event: FactoryEvent, records: RecordWrites | None,
            received_at: datetime, preview: _EventPreview) -> AppendResult:
    if isinstance(event, UsageRequest) and records is None:
        raise ValueError("usage requests must be submitted through record_request")
    duplicate = _stored_duplicate(session=session, event=event)
    if duplicate is not None:
        return AppendResult(row=duplicate, stored=False)
    if event.kind == "session.launching" and not event.data.name.strip():
        raise ValueError("a Factory launch needs an agent name")
    row = _store_event(session=session, event=event, received_at=received_at, preview=preview)
    if records is not None:
        records(session, row)
    effects = project_session_event(session=session, row=row)
    # The New rule reads the session's row as this event left it, in this same write.
    mark_new(session=session, row=row)
    if effects.entered is not None or row.kind in {"mail.sent", "mail.read", "session.launching", "session.ended"}:
        from cowork.factory.mail_wake import refresh_mail

        recipient = row.data["to_session_id"] if row.kind == "mail.sent" else row.session_id
        refresh_mail(session=session, session_id=recipient, user_id=row.user_id, project_id=row.project_id,
                     retire=effects.entered in INACTIVE_SESSION_STATES)
    if row.session_id is not None and not _settles_nothing(row=row) and (
        row.kind in _READ_EVENT_KINDS or effects.entered in INACTIVE_SESSION_STATES
    ):
        # Each turn end, stop, end, failure or interruption marks a
        # MindsHub-served agent's total due. The turn end covers an agent that
        # hands off and then sits idle without ever ending. The event kinds
        # cover a harness whose events no session row projects, such as Anton.
        from cowork.factory.mindshub_reads import mark_read_due

        mark_read_due(session=session, session_id=row.session_id)
    if effects.stopped is not None:
        append_in_transaction(session=session, event=effects.stopped)
    if effects.natural_end is not None:
        end = effects.natural_end
        # Only boundary facts are needed. The stored preview may contain a truncated reply.
        terminal = TurnEnded(
            user_id=end.user_id, project_id=end.project_id, session_id=end.session_id, harness=end.harness,
            harness_session_id=end.harness_session_id, work_item_id=end.work_item_id, source=end.source, at=end.at,
            data={key: end.data[key] for key in ("turn_index", "reason", "background_tasks", "session_crons") if key in end.data},
        )
        _project_records(session, terminal, end)
    if effects.awaiting_read:
        # Preserve the hook in the journal. Only the observation confirming
        # the desktop's Esc closes the running turn and records its time.
        return AppendResult(row=row, stored=True)
    _project_records(session, event, row)
    # Only project coordinators have lifecycle cards. Their events never name a work item.
    if (row.session_id is not None and row.work_item_id is None and not row.kind.startswith("ask.")
            and (effects.entered is not None or row.kind in {
                "compacted", "conversation.started", "stop.requested", "stop.updated", "stopped", "resumed", "resume_card.written",
            })):
        from cowork.factory.coordinator_lifecycle import observe_event

        observe_event(session=session, event=row)
    return AppendResult(row=row, stored=True)


def _project_records(session: Session, event: FactoryEvent, row: FactoryEventRow) -> None:
    from cowork.factory.measurement_writer import observe_measurement_event

    opened_change_card = False
    if event.kind in {"turn.ended", "session.ended", "stopped"}:
        from cowork.factory.change_proposals import open_completed_change_cards
        from cowork.factory.rule_proposals import open_completed_rule_cards

        open_completed_rule_cards(session=session, end=row)
        opened_change_card = open_completed_change_cards(session=session, end=row)
    update_session_records(session=session, event=event, row=row)
    observe_measurement_event(session=session, event=event, row=row)
    if isinstance(event, (TurnEnded, Stopped)) or (event.kind in {"failed", "limit.reached"} and event.source == "hook"):
        from cowork.factory.tray_joins import read_drained_sends

        read_drained_sends(session=session, end=event, row=row, opened_change_card=opened_change_card)
    if row.session_id is not None and event.kind in {"turn.started", "turn.ended", "stopped", "interrupted", "failed"}:
        from cowork.factory.linear_writes import drop_unused_hook_asks_in_transaction

        drop_unused_hook_asks_in_transaction(db=session, end=row)
    if isinstance(event, ToolUsed) and event.source == "hook":
        from cowork.factory.tray_joins import answer_sends_at_edit_step

        answer_sends_at_edit_step(session=session, step=event, row=row)
    if isinstance(event, MailSent):
        from cowork.factory.tray_joins import answer_sends_with_mail

        answer_sends_with_mail(session=session, mail=event, row=row)
    if event.kind in {"session.ended", "interrupted"} or (event.kind == "session.launching" and event.source == "launcher"):
        from cowork.factory.tray_joins import return_undrainable_sends

        return_undrainable_sends(session=session, end=event, row=row)
    if event.kind in {"session.launching", "session.ended"}:
        from cowork.factory.engine_events import record_engine_boundary

        record_engine_boundary(db=session, row=row)
    if event.kind == "session.ended":
        from cowork.factory.handoffs import agent_ended

        agent_ended(session=session, event=event, row=row)


def commit_work_item_change[T](
    *, db_uri: str, change: Callable[[Session], tuple[T, WorkItemCreated | WorkItemChanged | None]]
) -> T:
    """Build the event from the locked rows, so both its ID and its changes match the committed record.

    Work item operations enforce replay semantics from their records. Their sidecar
    events have no source dedupe key. An unchanged record returns no event.
    """
    with write_transaction(db_uri=db_uri) as session:
        result, event = change(session)
        if event is not None:
            _store_event(
                session=session, event=event, received_at=datetime.now(UTC), preview=_event_preview(event=event),
            )
    if event is not None:
        notifier_for(db_uri=db_uri).publish()
    return result


def _store_event(
    *, session: Session, event: FactoryEvent, received_at: datetime, preview: _EventPreview
) -> FactoryEventRow:
    stream = writable_stream(session=session)
    stream.last_seq += 1
    row = FactoryEventRow(
        seq=stream.last_seq,
        event_id=str(uuid4()),
        received_at=received_at,
        at=event.at or received_at,
        data=preview.data,
        turn_index=_turn_index(data=preview.data),
        partial_fields=preview.partial_fields,
        **event.model_dump(include=_ENVELOPE_COLUMNS),
    )
    session.add(stream)
    session.add(row)
    session.flush()
    return row


def _turn_index(*, data: dict[str, Any]) -> int | None:
    """The ``turn_index`` the event's data holds, for its own column; None when
    the kind carries none."""
    turn_index = data.get("turn_index")
    if isinstance(turn_index, int) and not isinstance(turn_index, bool):
        return turn_index
    return None


def _stored_duplicate(*, session: Session, event: FactoryEvent) -> FactoryEventRow | None:
    """The stored event with ``event``'s dedupe key. An event with no
    ``source_event_id`` or no session never matches, as in the unique index."""
    if event.kind == "session.ended" and event.source == "hook" and event.session_id:
        # The PTY exit can arrive before the same process's final hook. The
        # launcher already closed this session and its holds in that case.
        last = session.exec(select(FactoryEventRow).where(
            FactoryEventRow.session_id == event.session_id, FactoryEventRow.user_id == event.user_id,
            FactoryEventRow.project_id == event.project_id, FactoryEventRow.source == "launcher",
            col(FactoryEventRow.kind).in_(("session.ended", "session.launching")),
        ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
        if last is not None and last.kind == "session.ended" and last.data.get("reason") in {PROCESS_EXIT_REASON, NOT_BACK_REASON}:
            return last
    if event.source_event_id is None or event.session_id is None:
        return None
    return session.exec(
        select(FactoryEventRow).where(
            FactoryEventRow.source == event.source,
            FactoryEventRow.session_id == event.session_id,
            FactoryEventRow.source_event_id == event.source_event_id,
        )
    ).first()


def bounded_data(*, event: FactoryEvent) -> dict[str, Any]:
    """``event.data`` as the stream stores it.

    ``sanitize`` (``cowork.coding.redaction``) redacts secrets in every
    string with ``redact_text``, cuts each string at 8,192 characters, and
    replaces the value of a key whose name holds a secret word. A boolean or
    null it replaced there is put back, since neither can carry a credential;
    a number stays ``[redacted]``, unless ``sanitize`` keeps it as a token
    count. Text is stored well-formed, a tool's output keeps its first 8 KiB,
    and each of a prompt's spans keeps only the characters still as sent.
    """
    return _event_preview(event=event).data


def _event_preview(*, event: FactoryEvent, cut_fields: frozenset[str] = frozenset()) -> _EventPreview:
    """``event``'s data as the stream stores it, and its ``partial_fields``.

    A chat kind's ``partial_fields`` lists each of its ``_CUT_FIELDS`` that a
    bound cut: ``sanitize``'s, the tool output's byte cut, or a cut its
    producer made first (``cut_fields``). It is empty when nothing was cut.
    """
    plain = event.data.model_dump(mode="json")
    if isinstance(event, (WorkItemCreated, WorkItemChanged)):
        stored = _bounded_work_item_data(plain=plain)
        return _EventPreview(stored, [field for field, value in plain.items() if stored[field] != value])
    if event.kind == "ask.opened":
        # Keep the opening's identity and reopen reason ahead of large optional payloads.
        identity = {field: plain[field] for field in (
            "ask_id", "kind", "opened_at", "page_id", "launch_failure_reason", "summary",
        )}
        plain = {**identity, **plain}
    if isinstance(event, ToolUsed):
        # Keep the output and tool metadata within the shared budget before spending the rest on input.
        plain["input"] = plain.pop("input")
    sanitized = sanitize_reporting_cuts(value=plain)
    stored = _settle(plain=plain, sanitized=sanitized.value)
    cut = sanitized.cut_keys | cut_fields
    if isinstance(event, UsageRequest):
        # Only the closed, numeric counter schema can bypass secret-key redaction.
        stored["tokens"] = event.data.tokens.model_dump()
    if isinstance(event, ToolUsed) and isinstance(stored.get("output"), str):
        output = first_bytes(text=stored["output"], limit=TOOL_OUTPUT_BYTES)
        if output != stored["output"]:
            cut |= {"output"}
        stored["output"] = output
    if isinstance(event, TurnStarted) and isinstance(plain["prompt"], str):
        # These validated records contain only offsets and a closed origin enum.
        # Their contract accepts more ranges than the generic list preview.
        stored["spans"] = spans_on_unchanged_text(
            original=plain["prompt"], stored=stored["prompt"], spans=plain["spans"][:MAX_INPUT_SPANS],
        )
    marked = _CUT_FIELDS.get(event.kind)
    return _EventPreview(stored, None if marked is None else [field for field in marked if field in cut])


def _bounded_work_item_data(*, plain: dict[str, Any]) -> dict[str, Any]:
    """Fit the complete record or field deltas into the ordinary event budget.

    The generic sanitizer can stop halfway through a dictionary. A work-item
    consumer needs every field, including both sides of a change. On overflow,
    retry with smaller lists and shorter redacted strings throughout the preview.
    """
    items, chars = MAX_SANITIZED_ITEMS, MAX_SANITIZED_STRING_CHARS
    while True:
        preview = _work_item_preview(value=plain, field="", items=items, chars=chars)
        stored, remaining = sanitize_with_remaining_budget(preview)
        if remaining > 0:
            return _settle(plain=preview, sanitized=stored)
        # Even with one entry per list and 128 characters per string, the fixed
        # record has room for every key, both sides, and all its dates and enums.
        if items == 1 and chars == 128:
            raise ValueError("work item fields exceed the event budget")
        items, chars = max(1, items // 2), max(128, chars // 2)


def _work_item_preview(*, value: Any, field: str, items: int, chars: int) -> Any:
    if isinstance(value, dict):
        if field not in ("prompts", "session_ids") and set(value) == {"old", "new"}:
            old, new = value["old"], value["new"]
            if isinstance(old, list) and isinstance(new, list) and max(len(old), len(new)) > items:
                # Keep the edit visible even when both lists share a long prefix.
                first_change = next((i for i, pair in enumerate(zip(old, new)) if pair[0] != pair[1]), min(len(old), len(new)))
                start = max(0, first_change - items // 2)
                value = {side: entries[min(start, max(0, len(entries) - items)):] for side, entries in value.items()}
        return {
            key: _work_item_preview(
                value=entry, field=field if key in ("old", "new") else key, items=items, chars=chars,
            )
            for key, entry in value.items()
        }
    if isinstance(value, list):
        selected = value[-items:] if field in ("prompts", "session_ids") else value[:items]
        return [_work_item_preview(value=entry, field=field, items=items, chars=chars) for entry in selected]
    if isinstance(value, str):
        # The redactor can only inspect a bounded input. A prefix alone can
        # lose the context it needs to recognize a sensitive value.
        if len(value) > MAX_REDACTION_INPUT_CHARS:
            return REDACTED
        if chars < MAX_SANITIZED_STRING_CHARS and len(value) > chars:
            return redact_text(value)[:chars]
    return value


def spans_on_unchanged_text(*, original: str, stored: str, spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each span cut back to the start whose stored characters are the ones
    the user sent there.

    A redaction can move even text that coincidentally has the same letters
    at its old offsets. Only offsets preceding the first such edit are
    certain. UTF-8 surrogate repair preserves offsets, so spans after it
    still count and the repaired character itself is excluded.
    """
    aligned = len(os.path.commonprefix([well_formed(text=original), stored]))
    kept = []
    for span in spans:
        start, end = span["start"], min(span["end"], aligned)
        same = len(os.path.commonprefix([original[start:end], stored[start:end]]))
        if same:
            kept.append({**span, "end": start + same})
    return kept


def _settle(*, plain: Any, sanitized: Any) -> Any:
    if isinstance(sanitized, dict):
        originals = plain if isinstance(plain, dict) else {}
        return {key: _settle(plain=originals.get(key, _MISSING), sanitized=value) for key, value in sanitized.items()}
    if isinstance(sanitized, list):
        items = plain if isinstance(plain, list) else []
        return [
            _settle(plain=items[index] if index < len(items) else _MISSING, sanitized=value)
            for index, value in enumerate(sanitized)
        ]
    if sanitized == REDACTED and (plain is None or isinstance(plain, bool)):
        return plain
    if isinstance(sanitized, str):
        return well_formed(text=sanitized)
    return sanitized


def well_formed(*, text: str) -> str:
    """``text`` with each lone surrogate replaced, so it encodes as UTF-8."""
    return text.encode("utf-8", "replace").decode("utf-8")


def first_bytes(*, text: str, limit: int) -> str:
    """The longest start of ``text`` whose UTF-8 fits in ``limit`` bytes,
    cut on a character boundary."""
    encoded = text.encode("utf-8", "replace")
    if len(encoded) <= limit:
        return text
    return encoded[:limit].decode("utf-8", "ignore")


def read_stream_position(*, session: Session) -> StreamPosition:
    """The stream's position, read in ``session``'s transaction. An
    organization that has written nothing on PostgreSQL has no stream yet, and
    its position is epoch 0, which no stream ever has. So a cursor from before
    its first write is stale, and the client reads the state again."""
    stream = session.get(FactoryStreamState, STREAM_ROW_ID)
    if stream is None and on_postgresql(session):
        return StreamPosition(epoch=0, last_seq=0)
    if stream is None:
        raise RuntimeError("factory_stream has no row: the factory lineage hasn't run on this database")
    return StreamPosition(epoch=stream.epoch, last_seq=stream.last_seq)


def stream_position(*, db_uri: str) -> StreamPosition:
    with read_transaction(db_uri=db_uri) as session:
        return read_stream_position(session=session)


def events_after(*, db_uri: str, after: int, limit: int = READ_BATCH) -> list[FactoryEventRow]:
    """Up to ``limit`` events with ``seq`` above ``after``, in ``seq`` order."""
    with read_transaction(db_uri=db_uri) as session:
        return list(
            session.exec(
                select(FactoryEventRow).where(FactoryEventRow.seq > after).order_by(col(FactoryEventRow.seq)).limit(limit)
            ).all()
        )


class FactoryEventFrame(BaseModel):
    """The JSON a stream frame carries for the owner's own event, which
    ``GET SESSION_EVENTS_PATH`` and ``GET WORK_ITEM_EVENTS_PATH`` answer as an
    item too: the row's columns, in their order, and the fields a cut changed
    (``frame_body``)."""

    seq: int
    event_id: str
    schema_version: int
    kind: str
    at: datetime
    received_at: datetime
    user_id: str
    project_id: str
    session_id: str | None
    harness_session_id: str | None
    work_item_id: str | None
    harness: str | None
    source: str
    source_event_id: str | None
    prompt_id: str | None
    data: dict[str, JsonValue]
    #: A work item's fields the stream could only preview, or the fields of a
    #: chat kind's data a bound cut (``_CUT_FIELDS``). Omitted for a chat
    #: kind's row stored before its cut marks, and for every other kind.
    partial_fields: list[str] | None = Field(default=None, exclude_if=lambda value: value is None)


class SessionEventsPage(BaseModel):
    """One page of an agent's stored events, which
    ``GET /api/v1/factory/sessions/{session_id}/events``
    (``cowork.factory.contract.SESSION_EVENTS_PATH``) answers. cowork's
    src/shared/factory-contract.ts mirrors its fields; change both sides
    together.

    A consumer reads pages with ``?after=`` set to the last item's ``seq``
    while ``more`` is true, then follows the stream from
    ``<epoch>:<as_of_seq>`` of the last page. A page whose ``epoch`` differs
    from the first page's means the stream restarted, as after a restore, so
    the consumer starts again from ``after=0``.

    A chat item's ``partial_fields`` names each field a bound cut: the 8 KiB
    cut on a tool's output, ``sanitize``'s 8,192-character string cut, its
    256-character key cut, the redactor's input limit of 262,144 characters
    (``MAX_REDACTION_INPUT_CHARS``), its list and dict item caps, its depth
    and budget cuts, or the hook mapping's bound on a structured tool
    response.
    """

    #: The session's events of ``SESSION_EVENT_KINDS`` with ``seq`` above
    #: ``?after=`` and at or below ``as_of_seq``, in ``seq`` order. Each is the
    #: body the stream's frame carries for the owner's own event
    #: (``frame_body``). A page holds up to ``?limit=`` of them, and stops
    #: sooner past about ``SESSION_EVENTS_PAGE_BYTES`` of JSON.
    items: list[FactoryEventFrame]
    #: The stream's last ``seq`` when the page was read, which may name
    #: another session's event; not the last item's ``seq``.
    as_of_seq: int
    #: The stream's epoch from the same read.
    epoch: int
    #: Whether more of the session's events with ``seq`` at or below
    #: ``as_of_seq`` follow this page.
    more: bool


def read_session_events(
    *, db_uri: str, session_id: str, reader: str | None, after: int, limit: int,
) -> SessionEventsPage:
    """Up to ``limit`` of the session's events of ``SESSION_EVENT_KINDS``
    with ``seq`` above ``after``, in ``seq`` order, read with the stream's
    position in one snapshot. The page stops sooner, with at least one item,
    once its items' JSON passes ``SESSION_EVENTS_PAGE_BYTES``.

    Every row the snapshot holds has a ``seq`` at or below its ``last_seq``,
    since ``_store_event`` raises ``last_seq`` in the row's own transaction.
    The read bounds ``seq`` by ``last_seq`` too, so a page never holds an
    event past the ``as_of_seq`` it answers, even if the two reads ever stop
    sharing one snapshot.

    With a ``reader``, the session must be one of the Agents rows that person
    may read, or it raises ``UnknownSession``: on the desktop their own, and in
    org mode one of a project they see (``access.readable_owner``). Only the
    events of the agent's author count, so a stray event of another account on
    the same session never shows. With no reader, outside the Factory desktop,
    every event of the session counts, as the stream sends every event in full
    there.
    """
    with read_transaction(db_uri=db_uri) as session:
        position = read_stream_position(session=session)
        query = select(FactoryEventRow).where(
            FactoryEventRow.session_id == session_id, col(FactoryEventRow.kind).in_(SESSION_EVENT_KINDS),
            FactoryEventRow.seq > after, FactoryEventRow.seq <= position.last_seq,
        )
        if reader is not None:
            agent = readable_owner(
                session=session, owner=session_owner(session=session, session_id=session_id), reader=reader,
            )
            if agent is None:
                raise UnknownSession(session_id)
            query = query.where(FactoryEventRow.user_id == agent.author)
        # One row past the page says whether another page follows.
        rows = session.exec(query.order_by(col(FactoryEventRow.seq)).limit(limit + 1)).all()
    items = page_frames(rows=rows, limit=limit, reader=reader)
    return SessionEventsPage(
        items=items, as_of_seq=position.last_seq, epoch=position.epoch, more=len(rows) > len(items),
    )


def page_frames(*, rows: Sequence[FactoryEventRow], limit: int, reader: str | None) -> list[FactoryEventFrame]:
    """The frame bodies of the first ``limit`` of ``rows`` for ``reader``
    (``frame_body``), in order, as one page holds them: the page stops before the row whose body would take its
    items' JSON past ``SESSION_EVENTS_PAGE_BYTES``, and keeps at least one.
    A reader whose page holds fewer items than it read rows says that more
    follow."""
    items: list[FactoryEventFrame] = []
    size = 0
    for row in rows[:limit]:
        item = frame_body(row=row, reader=reader)
        size += len(item.model_dump_json().encode())
        if items and size > SESSION_EVENTS_PAGE_BYTES:
            break
        items.append(item)
    return items


def parse_event_id(*, value: str) -> EventCursor | None:
    """The cursor a ``Last-Event-ID`` of ``<epoch>:<seq>`` names, or None
    when the value has another shape."""
    match = _EVENT_ID.fullmatch(value.strip())
    if match is None:
        return None
    return EventCursor(epoch=int(match.group(1)), seq=int(match.group(2)))


def parse_after(*, value: str) -> EventCursor | None:
    """The cursor ``?after=`` names: a bare ``<seq>``, or ``<epoch>:<seq>``
    as a frame id has it, which an ``EventSource`` can send on its first
    request, when it can't yet send ``Last-Event-ID``. None for another shape."""
    if _SEQ.fullmatch(value.strip()):
        return EventCursor(epoch=None, seq=int(value.strip()))
    return parse_event_id(value=value)


def frame_body(*, row: FactoryEventRow, reader: str | None = None) -> FactoryEventFrame:
    """The body a stream frame carries for ``row``, which
    ``GET SESSION_EVENTS_PATH`` and ``GET WORK_ITEM_EVENTS_PATH`` answer as an
    item too.

    A ``reader`` other than the row's own person gets it without the words
    that person typed (``hidden_prompts.hide_in_event``). The desktop names no
    reader, since it reads its one person's rows alone. In org mode a call
    that names none raises, so no caller sends a prompt by leaving it out.

    ``partial_fields`` comes with every work item event, and with any other
    event whose row stores it, as a chat kind's row stored since its cut
    marks does. A chat kind's older row stores NULL and its body has no
    ``partial_fields`` key.
    """
    partial_fields = row.partial_fields
    if row.kind in _WORK_ITEM_KINDS and partial_fields is None:
        # Earlier rows carry no record of what the preview omitted.
        partial_fields = list(row.data)
    if reader is None and in_org_mode():
        raise ValueError("an event's body names its reader in org mode")
    data = row.data
    if reader is not None and reader != row.user_id:
        data, partial_fields = hide_in_event(kind=row.kind, data=data, partial_fields=partial_fields)
    return FactoryEventFrame(**row.model_dump(exclude={"data", "partial_fields"}), data=data, partial_fields=partial_fields)


def sse_frame(*, row: FactoryEventRow, epoch: int, desktop_owner: str | None = None) -> str:
    """One Server-Sent Events frame for ``row``. The JSON is ASCII, so the
    frame encodes whatever text the event holds."""
    memory_card = (row.kind == "ask.updated" or row.kind == "ask.opened" and row.data.get("kind") == "memory_change"
                   or row.kind in {"ask.answered", "ask.withdrawn"} and row.data.get("display_kind") == "memory_change")
    if (desktop_owner is not None or memory_card) and (not desktop_owner or desktop_owner != row.user_id):
        # Both the renderer and main's notifier persist the sequence of a normal
        # factory-event. Advance them without disclosing another owner's record.
        message = {"seq": row.seq, "kind": "stream.cursor", "project_id": "", "data": {}}
    else:
        message = frame_body(row=row).model_dump(mode="json")
    payload = json.dumps(message)
    return f"id: {epoch}:{row.seq}\nevent: factory-event\ndata: {payload}\n\n"


async def event_frames(*, db_uri: str, epoch: int, after: int) -> AsyncIterator[str]:
    """The stream's frames after ``after``, then each new event as it
    commits, until the client leaves.

    The wake is held from before the first read, so an event that commits
    while the stream starts is read, never missed.
    """
    cursor = after
    async with notifier_for(db_uri=db_uri).subscribe() as wake:
        yield "retry: 1000\n\n"
        while True:
            wake.clear()
            if wake.take_state_change():
                # This is a snapshot invalidation, including on reconnect. Without
                # an id field, EventSource keeps its last durable <epoch>:<seq>.
                yield "event: factory-state-changed\ndata: {}\n\n"
            rows = await asyncio.to_thread(events_after, db_uri=db_uri, after=cursor)
            for row in rows:
                cursor = row.seq
                yield sse_frame(row=row, epoch=epoch, desktop_owner=factory_desktop_owner())
            if len(rows) == READ_BATCH:
                continue
            if not await wake.wait(timeout=KEEPALIVE_SECONDS):
                yield ": keep-alive\n\n"
