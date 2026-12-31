from __future__ import annotations

import base64
import json
import logging
import os
import stat
from collections.abc import Collection, Iterable
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial
from pathlib import Path
from uuid import UUID

from pydantic import ValidationError
from sqlalchemy import Text, case, cast, func, or_, tuple_
from sqlalchemy import select as sa_select
from sqlalchemy.orm import Bundle, selectinload

from cowork.common.logger import log_context
from cowork.common.paths import (
    dir_lstat,
    dir_rmtree,
    dir_unlink,
    opened_subdir_nofollow,
)
from cowork.db.scoped import ScopedSelect, ScopedSession, TenantScope
from cowork.db.units import run_db
from cowork.models.conversation import Conversation
from cowork.models.conversation_folder import ConversationFolder
from cowork.models.message import Message
from cowork.models.message_event import MessageEvent
from cowork.models.project import Project
from cowork.schemas.conversations import ConversationItemsPage
from cowork.schemas.figure_sources import EarlierAnswer
from cowork.schemas.responses import Role, TurnPick
from cowork.services.channel_bindings import ChannelBindingService
from cowork.services.schedules import ScheduleService
from cowork.services.scratchpad_sessions import remove_conversation_sessions
from cowork.services.task_objects import TaskObjectService
from cowork.streaming.answer_text import coalesce_text_deltas
from cowork.streaming.turn_observers import note_conversation_deleted

# Defaults/bounds for GET /conversations/{id}/items's opt-in pagination
# (see get_messages_page). Omitting both limit and before keeps the route's
# original bare-list, unbounded response — these only apply once a caller
# opts in.
_DEFAULT_PAGE_LIMIT = 50
_MAX_PAGE_LIMIT = 200
# How many raw rows (visible + hidden tool rows) get_messages_page will scan
# past `limit` before giving up on filling a full page of visible items.
# Bounded so a pathological run of consecutive tool rows can't reintroduce
# an unbounded query; a page that hits this cap is simply reported as
# `has_more=True` so the client just asks again.
_SCAN_CAP_MULTIPLIER = 10
# Batch size for _hydrate_message_items's MessageEvent `IN (...)` query —
# comfortably under every SQLite build's bound-parameter ceiling (including
# pre-3.32 defaults of 999) while still batching hundreds of ids per round
# trip on the unbounded get_messages branch a 1,000+ message conversation
# can reach.
_EVENTS_IN_CHUNK_SIZE = 500
# The most recent answers whose figures a turn checks its own figures
# against, to mark one an earlier answer gave as repeated
# (read_earlier_answers).
MAX_EARLIER_ANSWERS = 20
# Upper bound for a decoded cursor's `seq`. Not the column's limit (`seq` is
# INTEGER, so 2**31-1 on Postgres) — this is what the drivers tolerate. sqlite3
# raises OverflowError rather than bind an int wider than 64 bits, and that
# raise escapes past this module's error mapping as a 500. psycopg does not
# raise (it promotes the value to numeric, which Postgres compares against
# int4 happily), so this guard is what makes the two backends agree.
_MAX_CURSOR_SEQ = 2**63 - 1

# The one order every read path uses: the UI list, the paginated page, the
# replayed LLM history, and delete_turn's anchor resolution.
#
# `seq` leads, and created_at is deliberately absent. created_at is written two
# different ways depending on the path — an explicit Python datetime (bound
# with microsecond precision) by save_user_message, vs `server_default=now()`
# by save_assistant_turn, which SQLite stores as a bare second-precision
# string. SQLite compares those lexicographically, not temporally, so an
# answer persisted in the same second as its question sorts BEFORE it. Leading
# on created_at therefore returns a turn back to front, and a cursor built
# from one format never satisfies `<` against rows stored in the other.
#
# `seq` is a per-conversation monotonic ordinal assigned at insert
# (max(seq)+1, see _next_seq) that records the real insert order created_at
# was only approximating. It is a TOTAL order per conversation only because
# migration 3e4b5f7586d3 backfills the pre-seq rows that all shared 0; without
# that backfill every legacy row ties here. role/id stay as a defensive
# tiebreak, not a load-bearing one.
_MESSAGE_ORDER = (
    Message.seq,
    case((Message.role == Role.user, 0), else_=1),
    Message.id,
)
# The exact reverse of _MESSAGE_ORDER, for reads that walk back from the newest
# row: id is unique, so every row has one place in either direction.
_MESSAGE_ORDER_NEWEST_FIRST = tuple(column.desc() for column in _MESSAGE_ORDER)


def _last_message_at():
    """Each conversation's newest message time, as a subquery correlated to
    the Conversation row. Without a GROUP BY, Postgres and SQLite answer each
    row with one seek on `ix_messages_conversation_created`."""
    return (
        sa_select(func.max(Message.created_at))
        .where(Message.conversation_id == Conversation.id)
        .correlate(Conversation)
        .scalar_subquery()
    )


def _message_cursor_key(message: Message) -> tuple[int, int, UUID]:
    """The runtime value of each _MESSAGE_ORDER column for one row, in the
    same order — used to build a keyset pagination cursor from it."""
    role_rank = 0 if message.role == Role.user else 1
    return (message.seq, role_rank, message.id)


def _encode_message_cursor(message: Message) -> str:
    seq, role_rank, message_id = _message_cursor_key(message)
    payload = [seq, role_rank, str(message_id)]
    return base64.urlsafe_b64encode(json.dumps(payload).encode()).decode()


@dataclass(frozen=True)
class StartLine:
    """The approved start line of a Factory agent, and the message of its chat that carries it."""

    message_id: UUID
    text: str


class FactoryConversationMove(ValueError):
    """A Factory conversation belongs to the Project that launched it."""


class InvalidPaginationParams(ValueError):
    """A malformed `before` cursor or an out-of-range `limit` on
    GET .../items — the route maps this to 400, distinct from the plain
    ValueError get_conversation raises for a missing/foreign conversation
    (mapped to 404)."""


def _decode_message_cursor(cursor: str) -> tuple[int, int, UUID]:
    try:
        raw = base64.urlsafe_b64decode(cursor.encode())
        seq, role_rank, message_id = json.loads(raw)
        seq, role_rank, message_id = int(seq), int(role_rank), UUID(message_id)
    except Exception as e:
        raise InvalidPaginationParams("Malformed pagination cursor") from e
    # Range-checked, not just shape-checked: `before` is unsigned client
    # input, and a decodable seq wider than the column overflows inside the
    # driver, past this function's own error mapping and out as a 500.
    if not 0 <= seq <= _MAX_CURSOR_SEQ or role_rank not in (0, 1):
        raise InvalidPaginationParams("Malformed pagination cursor")
    return (seq, role_rank, message_id)


@dataclass(frozen=True)
class ReplayHistory:
    """What a harness replays into a turn, read in one unit.

    ``messages`` is the history get_ordered_messages returns. ``events`` holds
    the stored events of those messages that carry one of the requested
    thought roles, in history order and each message's event order.
    """

    messages: list[Message]
    events: list[dict]


@dataclass(frozen=True)
class ConversationDeleteStage:
    """DB deletes plus the filesystem cleanup deferred until their commit."""

    conversation_id: UUID
    attachment_dirs: tuple[Path, ...]
    project_path: str | None
    #: Org mode: the record of the conversation's copy of its project's files
    #: (cowork.services.project_file_copy.stage_project_files), kept outside
    #: the project.
    copy_record: Path | None = None


def _is_tool_row(content) -> bool:
    """True for a history-only tool block-row: tool_use / tool_result blocks,
    plus the text the assistant wrote beside its tool calls. These carry prior
    tool calls for LLM-history replay and are hidden from the UI, which renders
    tool activity from message events."""
    return (
        isinstance(content, list)
        and any(isinstance(block, dict) and block.get("type") in ("tool_use", "tool_result") for block in content)
        and all(
            isinstance(block, dict) and block.get("type") in ("tool_use", "tool_result", "text")
            for block in content
        )
    )


logger = logging.getLogger(__name__)

# ENG-1992: swapped in for an image content block a provider permanently
# rejected (a schema/shape mismatch, not a moderation refusal), so it must
# read as a removal notice, not as if the user said this.
_IMAGE_PLACEHOLDER_TEXT = (
    "[An image here could not be sent to the model and was removed "
    "automatically so this conversation could continue. Re-share it if you "
    "still need it referenced.]"
)


def _strip_image_blocks(content):
    """Replace image content blocks with a text placeholder, recursing into
    tool_result blocks' own nested content (a tool can return an image, e.g.
    a screenshot).

    Returns `(content, changed)` — `content` is the exact same object when
    nothing needed stripping, so a caller can skip a write when `changed` is
    False. Used to repair a conversation whose stored history contains an
    image block a provider permanently rejected (ENG-1992's
    ContentValidationError) — once removed, replay just works again, with no
    special-casing needed on future turns.
    """
    if not isinstance(content, list):
        return content, False

    changed = False
    new_blocks = []
    for block in content:
        if not isinstance(block, dict):
            new_blocks.append(block)
            continue
        if block.get("type") == "image":
            new_blocks.append({"type": "text", "text": _IMAGE_PLACEHOLDER_TEXT})
            changed = True
            continue
        if block.get("type") == "tool_result":
            nested, nested_changed = _strip_image_blocks(block.get("content"))
            if nested_changed:
                new_blocks.append({**block, "content": nested})
                changed = True
                continue
        new_blocks.append(block)
    return (new_blocks if changed else content), changed


def _skill_created_slug(event_data) -> str | None:
    """The draft slug of a persisted `response.skill_created` event, else None."""
    if (
        not isinstance(event_data, dict)
        or event_data.get("type") != "response.skill_created"
    ):
        return None
    skill = event_data.get("skill")
    slug = skill.get("slug") if isinstance(skill, dict) else None
    return slug if isinstance(slug, str) and slug else None


def _sweep_skill_drafts(session, project_id, slugs: set[str]) -> None:
    """Remove the on-disk skill drafts for `slugs` in a project's drafts dir.

    Called when a turn holding a skill card is deleted: the card's event is gone,
    so the draft would otherwise be orphaned. Best-effort — a missing project or
    folder is a no-op. Confined to direct children of the drafts dir.
    """
    project = session.get(Project, project_id)
    if project is None or not project.path:
        return
    # `<project>/.anton/skill_drafts` sits under the agent-writable tree, so a
    # planted symlink at `.anton`, `skill_drafts`, or the slug could redirect
    # this delete into another org. Pin the dir by O_NOFOLLOW descriptor and
    # rmtree each slug relative to it, never following a link (see
    # opened_subdir_nofollow). slug comes from an event, so reject anything that
    # is not a single path component before handing it to the kernel.
    try:
        with opened_subdir_nofollow(Path(project.path), ".anton", "skill_drafts") as d:
            for slug in slugs:
                if (
                    os.sep in slug
                    or (os.altsep and os.altsep in slug)
                    or slug in {"", ".", ".."}
                ):
                    continue
                try:
                    st = dir_lstat(d, slug)
                except FileNotFoundError:
                    continue
                try:
                    if stat.S_ISLNK(st.st_mode):
                        dir_unlink(d, slug)  # drop the link only, never follow it
                    elif stat.S_ISDIR(st.st_mode):
                        dir_rmtree(d, slug)
                except OSError:
                    logger.warning(
                        "Could not sweep skill draft %r on turn delete",
                        slug,
                        exc_info=True,
                    )
    except OSError:
        # No drafts dir (or a symlink squatting `.anton`/`skill_drafts`): nothing to sweep.
        return


def _discard_conversation_streams(conversation_id) -> None:
    """Drop a conversation's stale stream buffers + handle after a turn delete.

    A turn's buffer is keyed by `turn_id = len(messages)`; truncating the history
    makes the next turn reuse a deleted turn's buffer and replay the old answer
    instead of generating. Streaming owns the buffers — we just ask it to discard.
    Best-effort: never breaks the delete.
    """
    try:
        from cowork.streaming import discard_conversation

        discard_conversation(conversation_id)
    except Exception:
        logger.warning(
            "Could not discard streams for conversation %s",
            conversation_id,
            exc_info=True,
        )


class ConversationService:
    def __init__(self, session: ScopedSession) -> None:
        self.session = session

    def _default_project_id(self) -> UUID | None:
        """The caller's default project. Imported lazily: projects imports this
        module's models, so a top-level import would cycle."""
        from cowork.services.projects import ProjectService

        return ProjectService(self.session).default_project_id()

    def _next_seq(self, conversation_id: UUID) -> int:
        """Next per-conversation ordinal: max(seq) + 1, or 0 when empty.

        Keeps `seq` monotonic across the whole conversation so message order
        never depends on created_at's second-level resolution.

        ponytail: one extra query per persist, and max+1 races only if a single
        conversation runs two concurrent turns — which it can't today (turns are
        serialized). The id tiebreak in _MESSAGE_ORDER still bounds the fallout
        if that ever changes.
        """
        # ORDER BY seq DESC LIMIT 1 (not func.max): expressible through the
        # scoped .select() API, so no escape hatch to the raw session.
        last = self.session.exec(
            self.session.select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.seq.desc())
            .limit(1)
        ).first()
        return 0 if last is None else last.seq + 1

    def save_user_message(
        self,
        conversation_id: UUID,
        content,
        created_at: datetime | None = None,
        *,
        pending: bool = False,
        origin: str | None = None,
    ) -> Message:
        """Persist a user message with the next monotonic `seq` (see _next_seq).

        `origin` is where it came from when not typed ("voice"), returned
        with it wherever messages are listed (_hydrate_message_items).

        `pending=True` marks the message in-flight (ENG-1231): the streaming path
        persists it at turn start so a mid-turn refresh shows the question, but it
        is kept out of replayed LLM history (get_ordered_messages) until the turn
        ends and finalize_pending clears the flag.
        """
        message = Message(
            conversation_id=conversation_id,
            role="user",
            content=content,
            seq=self._next_seq(conversation_id),
            created_at=created_at,
            pending=pending,
            origin=origin,
        )
        self.session.add(message)
        self.session.commit()
        self.session.refresh(message)
        return message

    def finalize_pending(
        self, conversation_id: UUID, message_id: UUID | None = None
    ) -> None:
        """Clear the in-flight flag at turn end (ENG-1231), so the finished turn
        rejoins replayed LLM history.

        Pass `message_id` to finalize only that turn's row — the streaming
        producers do this so a completing turn cannot silently absorb an unrelated
        pending row that was stranded by a hard crash (killed between the pending
        persist and finalize) on an earlier turn. Such an orphan stays pending
        (still shown in the UI, still excluded from history) instead of being
        folded into history as a question with no answer.

        With no `message_id`, clears every pending row for the conversation — a
        defensive/idempotent form for callers that just want a clean slate.

        Idempotent: a no-op when nothing matches.
        """
        if self.clear_pending(conversation_id, message_id=message_id):
            self.session.commit()

    def clear_pending(self, conversation_id: UUID, *, message_id: UUID | None = None) -> bool:
        """finalize_pending without the commit: the flags are cleared in the
        session, and the caller's next commit lands them with whatever else it
        writes. Whether any row matched."""
        stmt = (
            self.session.select(Message)
            .where(Message.conversation_id == conversation_id)
            .where(Message.pending == True)  # noqa: E712 — SQL boolean column, not Python identity
        )
        if message_id is not None:
            stmt = stmt.where(Message.id == message_id)
        pending_rows = self.session.exec(stmt).all()
        for message in pending_rows:
            message.pending = False
            self.session.add(message)
        return bool(pending_rows)

    def repair_image_content(self, conversation_id: UUID) -> list[UUID]:
        """Strip image content blocks from every stored message in a
        conversation, replacing each with a text placeholder.

        Called when a turn dies on ContentValidationError (ENG-1992): the
        provider permanently rejected some image block in history, and
        retrying identically fails identically forever, because the
        translation that produced the bad block runs fresh from this same
        stored data on every call. Fixing the DATA once, here, rather than
        special-casing replay means every future turn just works — no flag,
        no per-turn filtering to maintain.

        Scans every message (including pending/tool-only rows — a poisoned
        image could be in either) rather than trying to identify "the" one
        culprit from the provider's error: that needs mapping a request-
        relative index (e.g. Responses' "input[70]") back to a specific
        stored message, which isn't reliable across providers or dialects.
        Structurally finding every image block is deterministic and safe
        instead.

        Returns the ids of messages that were actually changed — empty if
        none needed it (e.g. the failure turned out not to be image-shaped
        after all, so there's nothing here to fix).
        """
        messages = self.get_ordered_messages(conversation_id, include_pending=True)
        repaired: list[UUID] = []
        for message in messages:
            new_content, changed = _strip_image_blocks(message.content)
            if not changed:
                continue
            message.content = new_content
            self.session.add(message)
            repaired.append(message.id)
        if repaired:
            self.session.commit()
        return repaired

    def last_message_at(self, conversation_id: UUID) -> datetime | None:
        """Timestamp of the most recent message, or None for an empty
        conversation. This is the real "last activity" — the stored
        `conversation.modified_at` only moves on rename/move, never on a turn
        (ENG-961), so it must be derived from the messages themselves. The
        `messages(conversation_id, created_at)` index makes this an index seek.
        """
        last = self.session.exec(
            self.session.select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at.desc())
            .limit(1)
        ).first()
        return last.created_at if last is not None else None

    def list_conversations(
        self,
        project_id: UUID | None = None,
        limit: int = 50,
        all_projects: bool = False,
    ) -> list[Conversation]:
        """Conversations most-recently-*active* first. Ordering by derived
        activity (not `created_at`) is what keeps the `limit` window holding
        recently-*used* tasks rather than recently-*created* ones (ENG-961).

        The order key is a correlated MAX(message.created_at) subquery rather
        than a join+group_by so the statement stays a single-entity select —
        the scoped session's org filter still applies and `exec()` returns
        clean Conversation rows. Empty conversations coalesce to their own
        `created_at` so a NULL max can't sort them to the end.
        """
        last_activity = func.coalesce(_last_message_at(), Conversation.created_at)
        stmt = self.session.select(Conversation)
        # Conversations are personal: the scoped session enforces the org, but
        # user_id has no automatic scoping (see PinService), so without this
        # every org member's tasks show in everyone's list.
        if self.session.scope.org_mode:
            stmt = stmt.where(Conversation.created_by == self.session.scope.user_id)
        if not all_projects:
            stmt = stmt.where(
                Conversation.project_id == (project_id or self._default_project_id())
            )
        else:
            # A cross-project list is what a person browses, so it leaves out
            # the model-comparison sides; their own project's list still has
            # them. autoescape: `_` is a LIKE wildcard, and the prefix starts
            # with one.
            from cowork.services.projects import COMPARISON_SANDBOX_PREFIX

            stmt = stmt.where(
                Conversation.project_id.not_in(
                    sa_select(Project.id).where(
                        Project.name.startswith(COMPARISON_SANDBOX_PREFIX, autoescape=True)
                    )
                )
            )
        if self._holds_factory_chats():
            from cowork.factory.dialect import on_postgresql
            from cowork.factory.models import FactorySessionRecordRow, FactorySessionRow

            # Factory stores UUIDs as text with hyphens. SQLite's Conversation
            # UUIDs are hex. A Factory chat moved by an older client keeps its identity.
            records = sa_select(
                func.replace(FactorySessionRecordRow.session_id, "-", ""),
            ).where(FactorySessionRecordRow.agent == "anton")
            # Delete records retains the Agents row after removing its record.
            # A launcher event with no record on an ordinary chat proves no ownership.
            deleted = sa_select(
                func.replace(FactorySessionRow.session_id, "-", ""),
            ).where(
                FactorySessionRow.projection["harness"].as_string() == "anton",
                FactorySessionRow.projection["records_deleted"].as_boolean().is_(True),
            )
            # PostgreSQL's uuid column compares to no text, so its hyphen-free text form takes the hex's place.
            conversation_id = (
                func.replace(cast(Conversation.id, Text), "-", "")
                if on_postgresql(self.session.get_bind()) else Conversation.id
            )
            stmt = stmt.where(conversation_id.not_in(records.union_all(deleted)))
        # created_at then id break ties deterministically so equal-activity rows
        # (e.g. two empty conversations) keep a stable order across polls.
        stmt = stmt.order_by(
            last_activity.desc(), Conversation.created_at.desc(), Conversation.id
        ).limit(limit)
        # Every caller shows each row's project: loaded in one query for the
        # page, not one lazy load per row.
        stmt = stmt.options(selectinload(Conversation.project))
        return list(self.session.exec(stmt).all())

    def list_conversations_with_activity(
        self,
        project_id: UUID | None = None,
        limit: int = 50,
        all_projects: bool = False,
    ) -> list[tuple[Conversation, datetime]]:
        """`list_conversations` paired with each row's last-activity timestamp
        for serialization: `last_message_at` for the whole page in one query
        (`last_messages_at`). Callers that don't need the value (e.g. search
        indexing) use `list_conversations` and skip it.
        """
        convs = self.list_conversations(
            project_id=project_id, limit=limit, all_projects=all_projects
        )
        last = self.last_messages_at([conv.id for conv in convs])
        return [(conv, last.get(conv.id) or conv.created_at) for conv in convs]

    def last_messages_at(self, conversation_ids: list[UUID]) -> dict[UUID, datetime]:
        """`last_message_at` for many conversations in one query; a
        conversation with no message has no entry.

        One row per conversation, from the same correlated MAX that
        `list_conversations` orders by. A join back to `messages` on the max
        `created_at` would return every row of a turn's commit, since a
        turn's tool rows and answer share one `created_at`
        (`save_assistant_turn`). The Bundle keeps both columns through the
        scoped select, which runs as scalars.
        """
        if not conversation_ids:
            return {}
        rows = self.session.exec(
            self.session.select(Conversation)
            .with_only_columns(
                Bundle("last", Conversation.id, _last_message_at().label("created_at"))
            )
            .where(Conversation.id.in_(conversation_ids))
        ).all()
        return {row.id: row.created_at for row in rows if row.created_at is not None}

    def _owned(self, conversation_id: UUID) -> Conversation | None:
        """Fetch a conversation only if it belongs to the caller.

        Conversations are personal. The scoped session enforces the org, but
        user_id has no automatic scoping (see PinService) and a bare
        session.get by PK bypasses even the org filter — so every by-id access
        must go through here or a member can read/rename/delete another
        member's chat by guessing its id. Local mode has one user, so no owner
        filter applies.
        """
        stmt = self.session.select(Conversation).where(
            Conversation.id == conversation_id
        )
        if self.session.scope.org_mode:
            stmt = stmt.where(Conversation.created_by == self.session.scope.user_id)
        return self.session.exec(stmt).first()

    def owned_ids(self) -> set[UUID]:
        """Every conversation the caller owns, in one query that reads only
        the ids.

        Same rule as `_owned`, batched. The artifact roots resolver reads it
        once per request, before it walks the file store, so a listing over
        every project runs one query, not one per project. The query can name
        neither the directories it will find nor their project: a task moved
        to another project keeps its workspace directory under the old one.
        """
        return set(self.session.exec(self.owned_ids_query()).all())

    def owned_ids_query(self) -> ScopedSelect:
        """The query `owned_ids` runs, for a query that filters by the
        caller's conversations in the database
        (held_artifact_roots.held_root_rows). Same rule as `_owned`: in org mode
        the conversations the scope's user created, and for a scope with no
        user the ones no member created."""
        stmt = self.session.select(Conversation).with_only_columns(Conversation.id)
        if self.session.scope.org_mode:
            stmt = stmt.where(Conversation.created_by == self.session.scope.user_id)
        return stmt

    def get_conversation(self, conversation_id: UUID) -> Conversation:
        conversation = self._owned(conversation_id)
        if conversation is None:
            raise ValueError("Conversation not found")
        return conversation

    def create_conversation(
        self,
        topic: str,
        project_id: UUID | None = None,
        conversation_id: UUID | None = None,
        harness: str | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        channel_type: str | None = None,
    ) -> Conversation:
        """`conversation_id` lets the caller adopt a client-allocated id —
        the composer allocates one up front so attachments can be uploaded
        against it before the first stream creates the conversation.
        `channel_type` is set only by the channel runtime, never from a request.

        A task is started in a project only by its owner or an editor: a
        viewer of it is refused with ProjectRoleRefused (ENG-5283)."""
        # Anchor the parent: the target project must be visible in scope —
        # otherwise org A could link a conversation to org B's project and
        # leak its name/path through serialization.
        target_project_id = project_id or self._default_project_id()
        # A project the caller can't see (ENG-4943) is not found either.
        from cowork.services.project_access import (
            VIEWER_RUN_REFUSAL,
            require_project_editor,
            visible_project_or_none,
        )

        if visible_project_or_none(self.session, target_project_id) is None:
            raise ValueError("Project not found")
        require_project_editor(self.session, target_project_id, refusal=VIEWER_RUN_REFUSAL)
        conversation = Conversation(
            topic=topic,
            project_id=target_project_id,
            harness=harness,
            model=model,
            reasoning_effort=reasoning_effort,
            channel_type=channel_type,
        )
        if conversation_id is not None:
            conversation.id = conversation_id
        self.session.add(conversation)
        self.session.commit()
        self.session.refresh(conversation)
        return conversation

    def project_by_name(self, name: str | None) -> Project | None:
        if not name:
            return None
        # Delegate so the `general` self-heal lives in one place.
        # Lazy import: projects imports this module.
        from cowork.services.projects import ProjectService

        return ProjectService(self.session).get_or_provision_by_name_or_none(name)

    def check_project_move(self, conversation: Conversation, destination: UUID) -> None:
        if conversation.project_id == destination:
            return
        if not self._holds_factory_chats():
            return
        from cowork.factory.models import FactorySessionRecordRow, FactorySessionRow
        from cowork.factory.session_state import SessionProjection

        session_id = str(conversation.id)
        record = self.session.get(FactorySessionRecordRow, session_id)
        if record is not None and record.agent == "anton":
            owner = record.project_id
        else:
            row = self.session.get(FactorySessionRow, session_id)
            projection = SessionProjection.model_validate(row.projection) if row is not None else None
            if projection is None or projection.harness != "anton" or not projection.records_deleted:
                return
            owner = row.project_id
        # Older clients may already have moved it. A move back to its owning Project repairs it.
        if owner != str(destination):
            raise FactoryConversationMove("This Factory agent stays in the Project that started it.")

    def update_conversation(
        self,
        conversation_id: UUID,
        topic: str | None = None,
        project_id: UUID | None = None,
    ) -> Conversation:
        conversation = self._owned(conversation_id)
        if conversation is None:
            raise ValueError("Conversation not found")
        if topic is not None:
            conversation.topic = topic
        # Org mode: the folder of the project the conversation leaves, which
        # holds its cloud turns' copy of that project's files.
        left_path: str | None = None
        if project_id is not None:
            # Anchor the move target: the project must be visible in scope,
            # and to the caller (ENG-4943), who must be its owner or an
            # editor to bring a task into it (ENG-5283).
            from cowork.services.project_access import (
                VIEWER_RUN_REFUSAL,
                require_project_editor,
                visible_project_or_none,
            )

            if visible_project_or_none(self.session, project_id) is None:
                raise ValueError("Project not found")
            require_project_editor(self.session, project_id, refusal=VIEWER_RUN_REFUSAL)
            self.check_project_move(conversation, project_id)
            if (
                self.session.scope.org_mode
                and conversation.project_id != project_id
                and conversation.project is not None
            ):
                left_path = conversation.project.path
            conversation.project_id = project_id
        self.session.add(conversation)
        self.session.commit()
        self.session.refresh(conversation)
        if left_path is not None:
            from cowork.services.project_file_copy import remove_project_files_copy

            # After the commit, so a move that fails keeps its copy. Its
            # turns now copy the new project's files into the new project's
            # folder, and nothing else would remove the old copy.
            remove_project_files_copy(left_path, conversation_id, scope=self.session.scope)
        return conversation

    def record_turn_picks(
        self,
        *,
        conversation: Conversation,
        model: str | None,
        reasoning_effort: str | None,
        reset: Collection[TurnPick] = (),
    ) -> None:
        """Save a turn's model and reasoning-effort picks as the conversation's
        own, so a reopened chat comes back on the latest ones.

        A pick the turn leaves out keeps the saved value. Cowork's renderer
        sends no model for a pinned model its picker no longer offers
        (`offeredModelId`, e.g. one the wallet locks), and that turn must not
        wipe the pin a top-up brings back. A pick named in `reset` that the
        turn leaves out is cleared instead: the user went back to Model Router
        or the default effort. A pick the turn sends wins over its reset.
        Commits only on a change.
        """
        picks = (
            model or (None if "model" in reset else conversation.model),
            reasoning_effort or (None if "reasoning_effort" in reset else conversation.reasoning_effort),
        )
        if picks == (conversation.model, conversation.reasoning_effort):
            return
        conversation.model, conversation.reasoning_effort = picks
        self.session.add(conversation)
        self.session.commit()
        self.session.refresh(conversation)

    def update_history_compaction(
        self,
        conversation_id: UUID,
        summary: str,
        cutoff_message_id: UUID,
    ) -> None:
        """Persist anton's latest compacted history summary + cutoff.

        Best-effort: silently no-ops if the conversation is gone (this runs
        from a turn's cleanup path, after the turn's real outcome is settled).
        """
        conversation = self._owned(conversation_id)
        if conversation is None:
            return
        conversation.history_summary = summary
        conversation.history_summary_cutoff_id = cutoff_message_id
        self.session.add(conversation)
        self.session.commit()

    def archived_messages(self, conversation_id: UUID) -> list[dict]:
        """The messages the saved summary replaced, oldest first, as plain dicts.

        These are the turns the agent no longer receives, so they are the only
        ones worth searching (ENG-735). Empty on every path where there is no
        archive to search:
        - nothing compacted yet — the whole history is already in context
        - the cutoff row is gone (deleted/truncated history), which also makes
          the saved summary stale and the replay fall back to full history
        """
        conversation = self.get_conversation(conversation_id)
        cutoff_id = conversation.history_summary_cutoff_id
        if not conversation.history_summary or cutoff_id is None:
            return []

        # Same filter the replay applies (see AntonHarness._seed_history): the
        # cutoff id refers to a position in the user/assistant stream, so a
        # thought row must not shift it.
        archived: list[dict] = []
        for message in self.get_ordered_messages(conversation_id):
            if message.role not in (Role.user, Role.assistant):
                continue
            archived.append({"role": message.role.value, "content": message.content})
            if message.id == cutoff_id:
                return archived
        return []

    def delete_conversation(self, conversation_id: UUID, *, cleanup_project_files: bool = True) -> bool:
        """Owner-scoped delete for the request path: a member can only delete
        their own conversation.

        ``cleanup_project_files=False`` deletes the rows and the attachments'
        files but leaves the conversation's folders in its project, and the
        record of its project files copy, alone, for a caller that knows none
        were made and runs off the file store's threads, such as the
        scheduler's discard of a run that never started."""
        conversation = self._owned(conversation_id)
        if conversation is None:
            return False
        return self._delete_conversation(conversation, cleanup_project_files=cleanup_project_files)

    def stage_delete_conversation_row(
        self,
        conversation: Conversation,
        *,
        include_org_attachments: bool,
    ) -> ConversationDeleteStage:
        """Stage every conversation-owned DB delete without external cleanup.

        ``include_org_attachments`` has no default because its two values are
        two different authorization decisions. True cleans every org member's
        attachment row for this conversation's purpose, which only an
        already-authorized org-wide cascade such as a project delete may do.
        False keeps the delete inside the actor's own file rows, which is what
        a direct conversation delete must ask for. A caller has to say which
        one it is rather than inherit the owner-agnostic path by omission.
        """
        conversation_id = conversation.id
        messages = self.session.exec(
            self.session.select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(*_MESSAGE_ORDER)
        ).all()
        for message in messages:
            for event in self.session.exec(
                self.session.select(MessageEvent).where(
                    MessageEvent.message_id == message.id
                )
            ).all():
                self.session.delete(event)
            self.session.delete(message)
        # Drop the conversation's object index too — otherwise the rows
        # outlive the conversation as orphans pointing at artifacts no
        # task owns anymore.
        TaskObjectService(self.session).delete_for_conversation(conversation)
        for folder in self.session.exec(
            self.session.select(ConversationFolder).where(
                ConversationFolder.conversation_id == conversation_id
            )
        ).all():
            self.session.delete(folder)
        # Drop the conversation's uploaded attachments (rows + bytes) — they're
        # keyed by conversation id and would otherwise orphan in the file store
        # forever, invisible in any UI (ENG-701). Stage the row deletes into
        # THIS transaction (single commit below, so a crash can't leave a
        # half-deleted "ghost" conversation), then unlink the bytes only after
        # the commit succeeds.
        from cowork.services.files import FileService, attachment_purpose
        from cowork.services.project_file_copy import copy_record_path

        file_service = FileService(self.session)
        purpose = attachment_purpose(str(conversation_id))
        if include_org_attachments:
            attachment_dirs = file_service.delete_by_purpose_for_parent_cascade(purpose)
        else:
            attachment_dirs = file_service.delete_by_purpose(purpose)
        # Three more tables point at this conversation, and unlike the rows above
        # they are not the conversation's own data: a schedule and its runs record
        # the conversation a run produced, and a channel binding records the one
        # its external chat is pinned to. None of their foreign keys declares
        # an `ondelete`, so the database refuses the delete below while any of
        # them still points here. Each owning service releases its own link and
        # keeps its rows, staged into this transaction.
        ScheduleService(self.session).release_conversation(conversation_id)
        ChannelBindingService(self.session).release_conversation(conversation_id)
        # anton snapshots the scratchpad namespace to
        # `<project>/.anton/scratchpad-sessions/<conversation_id>/` so variables survive
        # the pad process being replaced each turn (ENG-1124). Nothing else prunes those
        # — only a whole-project delete would — so they accumulate one directory per
        # conversation, and a namespace can hold the injected DS_* credentials (ENG-392),
        # making a stale snapshot data-at-rest rather than just disk.
        # Resolve the project path HERE, while the conversation is still attached; the
        # removal happens after the commit for the same reason as the attachment bytes.
        session_project_path = (
            conversation.project.path if conversation.project is not None else None
        )
        self.session.delete(conversation)
        return ConversationDeleteStage(
            conversation_id=conversation_id,
            attachment_dirs=tuple(attachment_dirs),
            project_path=session_project_path,
            copy_record=(
                copy_record_path(self.session.scope, conversation_id)
                if self.session.scope.org_mode else None
            ),
        )

    @staticmethod
    def finalize_staged_conversation_delete(
        stage: ConversationDeleteStage,
        *,
        cleanup_project_files: bool = True,
    ) -> None:
        """Remove external state only after the staged DB transaction commits,
        and tell the conversation deleted hooks (turn_observers)."""
        from cowork.services.files import remove_conversation_workspace_dir, unlink_file_dirs
        from cowork.services.project_file_copy import remove_copy_record

        # Before the stream discard below, whose cancelled turn ends as
        # discarded: the hooks then see the delete first, so a turn still
        # waiting on a question closes it as a deleted chat's. Before the
        # file cleanup below too, which can raise. The hooks log and swallow
        # their own failures.
        note_conversation_deleted(conversation_id=str(stage.conversation_id))
        # Its buffers and turn-index entry outlive the rows otherwise: on the
        # Redis backend /in-flight keeps naming a turn whose conversation is
        # gone, and a reused turn_id would replay a deleted turn's answer.
        _discard_conversation_streams(stage.conversation_id)
        unlink_file_dirs(list(stage.attachment_dirs))
        # Outside the project, so a project delete, which skips the
        # per-conversation cleanup below, removes it too.
        if stage.copy_record is not None:
            remove_copy_record(stage.copy_record)
        if cleanup_project_files:
            remove_conversation_sessions(stage.project_path, stage.conversation_id)
            # Also drop the per-conversation workspace (staged attachments +
            # instructions on the shared mount) so it doesn't orphan there.
            remove_conversation_workspace_dir(
                stage.project_path,
                stage.conversation_id,
            )

    def _delete_conversation(self, conversation: Conversation, *, cleanup_project_files: bool = True) -> bool:
        try:
            # A direct delete is the actor's own: never reach past their file
            # rows into a peer's attachment on the same conversation.
            stage = self.stage_delete_conversation_row(
                conversation,
                include_org_attachments=False,
            )
            if not cleanup_project_files:
                # Rows only: no turn ran, so no copy and no record were made.
                stage = replace(stage, copy_record=None)
            self.session.commit()
        except Exception:
            self.session.rollback()
            raise
        self.finalize_staged_conversation_delete(stage, cleanup_project_files=cleanup_project_files)
        return True

    def delete_turn(self, conversation_id: UUID, message_id: UUID) -> int:
        """Delete a turn and everything after it, anchored at `message_id`
        instead of a positional index — a client that has only lazily
        loaded the most recent page of a long conversation cannot compute a
        correct absolute position, and getting that wrong here would delete
        the wrong range of history.

        `message_id` must be one of:
        - a visible assistant message (role=assistant, not a hidden
          tool_use/tool_result row) — the normal case. Walks backward over
          that turn's hidden tool rows and includes the user message that
          opened it, exactly as the old index-based walk did.
        - a visible user message with no visible assistant reply before
          the next visible user message or the end of history (an orphan
          turn — stopped or failed before any answer). Cuts from that user
          message directly; there is nothing to walk back over.

        Anything else (a hidden tool row's id, an answered user message, an
        id from another conversation, or an id that doesn't exist at all)
        raises the same ValueError, mapped to the same 404 either way — a
        foreign id must not be distinguishable from a nonexistent one.

        Returns the number of messages deleted.
        """
        conversation = self.get_conversation(conversation_id)  # raises if not found
        messages = list(
            self.session.exec(
                self.session.select(Message)
                .where(Message.conversation_id == conversation_id)
                .order_by(*_MESSAGE_ORDER)
            ).all()
        )
        anchor_index = next((i for i, m in enumerate(messages) if m.id == message_id), None)
        if anchor_index is None:
            raise ValueError(f"Turn anchor {message_id} not found")
        anchor = messages[anchor_index]

        cut_from: int | None = None
        if anchor.role.value == "assistant" and not _is_tool_row(anchor.content):
            # Walk back over this turn's hidden tool rows (the
            # tool_result row is role=user, so a plain i-1 check would
            # stop on it and orphan the real user input + tool_use).
            cut_from = anchor_index
            j = anchor_index - 1
            while j >= 0 and _is_tool_row(messages[j].content):
                cut_from = j
                j -= 1
            # Include the user message that opened the turn.
            if j >= 0 and messages[j].role.value == "user":
                cut_from = j
        elif anchor.role.value == "user" and not _is_tool_row(anchor.content):
            # Orphan anchor: valid only if nothing visible answers it yet. A
            # visible assistant row with empty content is a turn that failed
            # or was stopped before producing anything — save_assistant_turn
            # still persists it when it carries events (e.g. the
            # response.failed record), but the client renders no bubble for
            # it and treats the user row as the orphan instead
            # (isSkippedFailedAssistant / isOrphanUser,
            # lib/turnVisibility.js) — the two must agree, or deleting
            # exactly the "stopped/failed before any answer" turn the ticket
            # calls out 404s here.
            answered = False
            for m in messages[anchor_index + 1 :]:
                if _is_tool_row(m.content):
                    continue
                answered = m.role.value == "assistant" and bool(m.content)
                break  # first visible row after the anchor decides it either way
            if answered:
                raise ValueError(f"Turn anchor {message_id} already has a reply")
            cut_from = anchor_index
        else:
            raise ValueError(f"Turn anchor {message_id} is not a valid turn boundary")

        to_delete = messages[cut_from:]
        swept_slugs: set[str] = set()
        for msg in to_delete:
            for event in self.session.exec(
                self.session.select(MessageEvent).where(
                    MessageEvent.message_id == msg.id
                )
            ).all():
                slug = _skill_created_slug(event.event_data)
                if slug:
                    swept_slugs.add(slug)
                self.session.delete(event)
            self.session.delete(msg)
        # Clearing the whole history (truncate from turn 0) is the UI's
        # "delete chat history". When nothing remains, the conversation no
        # longer owns anything it produced — drop its object index so a
        # cleared chat doesn't keep resurfacing old artifacts. A partial
        # truncation leaves the index alone (rows aren't turn-scoped, and
        # surviving turns may still reference the artifact).
        if cut_from == 0:
            TaskObjectService(self.session).delete_for_conversation(conversation)
        self.session.commit()
        # After the rows are gone, reap the on-disk drafts whose only card lived
        # in a deleted turn (their `skill_created` events were just removed).
        if swept_slugs:
            _sweep_skill_drafts(self.session, conversation.project_id, swept_slugs)
        # Drop stale stream buffers so a resend regenerates instead of replaying
        # a deleted turn (turn_id == message count collides after truncation).
        _discard_conversation_streams(conversation_id)
        # Rewinding history must rewind the scratchpad too. The namespace snapshot is at
        # the state the *deleted* turns left it in, so without this a resend reloads
        # variables created by a turn the user just removed — the visible history and the
        # agent's actual state would disagree. Cheapest correct answer is to drop the
        # snapshot: the agent then rebuilds from the surviving history, which is exactly
        # what the user asked for by truncating.
        project = self.session.get(Project, conversation.project_id)
        remove_conversation_sessions(project.path if project else None, conversation_id)
        return len(to_delete)

    def save_assistant_turn(
        self,
        conversation_id: UUID,
        text: str,
        events: list[dict],
        harness: str | None = None,
        tool_rows: list[dict] | None = None,
    ) -> Message | None:
        """Persist an assistant turn. Returns the created assistant Message
        (its id is what the completion SSE frames hand back to the browser),
        or None on the early-return below when nothing was
        actually persisted.

        `tool_rows` are the turn's tool block-messages ({role, content} with
        `tool_use` / `tool_result` blocks). They are written as their own rows
        AHEAD of the visible assistant message so the next turn's history
        replays a valid tool_use → tool_result → text sequence. All rows share
        one commit (hence one `created_at`); `seq` fixes their order, since the
        role tiebreak in _MESSAGE_ORDER would otherwise sort tool_result (user)
        ahead of tool_use (assistant). Hidden from the UI by `get_messages`.

        `events` are stored with each run of adjacent plain text deltas merged
        into one row (coalesce_text_deltas); the live stream stays per delta.
        """
        # Persist when there's body text OR any events — an artifact-only turn
        # (the agent writes a file and says little/nothing) carries no text but
        # emits a `response.artifact_created` event, and that event must survive
        # reload so the inline card replays identically.
        if not text and not events and not tool_rows:
            return None
        # Anchor the write to a parent loaded through THIS session's scope —
        # detached writers (producer) call this on a fresh session, and the
        # conversation may be gone or out-of-scope by now.
        self.get_conversation(conversation_id)
        assistant_msg = Message(
            conversation_id=conversation_id,
            role="assistant",
            content=text,
            harness=harness,
        )
        ordered_rows = [
            Message(
                conversation_id=conversation_id,
                role=row["role"],
                content=row["content"],
                harness=harness,
            )
            for row in (tool_rows or [])
        ]
        ordered_rows.append(assistant_msg)
        base_seq = self._next_seq(conversation_id)
        for offset, message in enumerate(ordered_rows):
            message.seq = base_seq + offset
            self.session.add(message)
        # Flush for foreign-key ordering, but commit the text and its events
        # together: a crash must not leave an answer without its failure marker.
        self.session.flush()
        for event_seq, event_data in enumerate(coalesce_text_deltas(events)):
            self.session.add(
                MessageEvent(
                    message_id=assistant_msg.id,
                    sequence_number=event_seq,
                    event_data=event_data,
                )
            )
        self.session.commit()
        self.session.refresh(assistant_msg)
        if events:
            # A skill card supersedes its earlier versions: when this turn emits a
            # `skill_created`, drop the same slug's earlier skill_created events so
            # history holds ONE card per skill (the latest). Keeps the on-disk
            # single-draft-per-slug model consistent with the transcript, and makes
            # the "latest card" durable across reload (not just a render-time dedup).
            new_slugs = {s for s in (_skill_created_slug(e) for e in events) if s}
            if new_slugs:
                self._supersede_skill_cards(
                    conversation_id, assistant_msg.id, new_slugs
                )
        return assistant_msg

    def recover_interrupted_turn(
        self, conversation_id: UUID, turn_id: int, text: str, terminal_event: dict,
    ) -> bool:
        """Recover a file-backed turn, including an older partial DB commit.

        A terminal event proves the existing reply was saved completely. A
        message row alone does not: older writers committed events separately.
        """
        conversation = self.get_conversation(conversation_id)
        messages = self.get_ordered_messages(conversation_id, include_pending=True)
        if turn_id >= len(messages):
            return False
        question = messages[turn_id]
        if question.role != Role.user or _is_tool_row(question.content):
            return False
        reply = None
        for message in messages[turn_id + 1:]:
            if _is_tool_row(message.content):
                continue
            if message.role == Role.user:
                # A later turn owns this row; do not attach this orphan's text
                # to it or append an answer in the wrong transcript position.
                return False
            if message.role == Role.assistant:
                reply = message
                break
        if reply is not None:
            events = self.session.exec(
                self.session.select(MessageEvent)
                .where(MessageEvent.message_id == reply.id)
            ).all()
            if any(
                e.event_data.get("type") in {"response.completed", "response.failed", "response.cancelled"}
                for e in events
            ):
                return False
            self.session.add(MessageEvent(
                message_id=reply.id,
                sequence_number=max((e.sequence_number for e in events), default=-1) + 1,
                event_data=terminal_event,
            ))
        question.pending = False
        self.session.add(question)
        if reply is None:
            self.save_assistant_turn(
                conversation_id, text, [terminal_event], harness=conversation.harness,
            )
        else:
            self.session.commit()
        return True

    def _supersede_skill_cards(
        self, conversation_id: UUID, keep_message_id: UUID, slugs: set[str]
    ) -> None:
        """Delete earlier `skill_created` events (for `slugs`) in this conversation,
        keeping only the one on `keep_message_id`.

        ponytail: scans the conversation's message events in Python (JSON slug
        isn't portably queryable in SQL). Bounded — runs only on a skill-emitting
        turn, which is rare; upgrade to an indexed column if skills get chatty.
        """
        msg_ids = [
            m.id
            for m in self.session.exec(
                self.session.select(Message).where(
                    Message.conversation_id == conversation_id
                )
            ).all()
        ]
        if not msg_ids:
            return
        deleted = False
        for event in self.session.exec(
            self.session.select(MessageEvent).where(
                MessageEvent.message_id.in_(msg_ids)
            )
        ).all():
            if event.message_id == keep_message_id:
                continue
            if _skill_created_slug(event.event_data) in slugs:
                self.session.delete(event)
                deleted = True
        if deleted:
            self.session.commit()

    def get_ordered_messages(
        self, conversation_id: UUID, *, include_pending: bool = False
    ) -> list[Message]:
        """All messages of a conversation in canonical order (see
        _MESSAGE_ORDER). Includes history-only tool rows — harnesses replay
        them into the LLM context; use get_messages for the UI-facing view.

        Excludes the in-flight pending user message by default (ENG-1231): this is
        the LLM-history read, and the current turn's input arrives separately, so
        replaying it here would double-feed it. Pass include_pending=True only if a
        caller genuinely needs the not-yet-finalized row."""
        stmt = self._ordered_messages(conversation_id, include_pending=include_pending)
        return list(self.session.exec(stmt).all())

    def message_count(self, conversation: Conversation) -> int:
        """How many rows the conversation stores, pending and hidden tool rows
        included: the number a new turn's stream buffer is keyed by, and the
        index boot recovery reads that turn's question at.

        Counted in SQL rather than by loading every row. Takes the
        conversation the caller already resolved through this session, as
        len(conversation.messages) did, so it adds no anchor query. Not
        max(seq) + 1: seq can repeat, and the buffer key must be the count."""
        return self.session.exec(
            self.session.select(Message)
            .with_only_columns(func.count())
            .where(Message.conversation_id == conversation.id)
        ).one()

    def get_recent_messages(
        self, conversation_id: UUID, *, roles: tuple[Role, ...], limit: int
    ) -> list[Message]:
        """The last `limit` messages with one of `roles` in the history
        get_ordered_messages returns, oldest first, read without loading the
        rest of the conversation."""
        stmt = self._ordered_messages(conversation_id, include_pending=False, newest_first=True)
        rows = self.session.exec(stmt.where(Message.role.in_(roles)).limit(limit)).all()
        return list(reversed(rows))

    def get_replay_history(
        self, conversation_id: UUID, *, event_roles: tuple[str, ...]
    ) -> ReplayHistory:
        """The history get_ordered_messages returns, with the stored events of
        those messages whose thought_role is one of `event_roles`.

        For a reader that replays the history after its session has closed, as
        the harness does with what its database unit read. The events are
        prefiltered in SQL, so a long conversation does not load every text
        delta and progress event it ever stored only to have them skipped."""
        stmt = self._ordered_messages(conversation_id, include_pending=False)
        messages = list(self.session.exec(stmt).all())
        if not messages:
            return ReplayHistory(messages=[], events=[])
        rows = self.session.exec(self._replay_events(conversation_id, event_roles=event_roles)).all()
        # A channel answer can commit between these reads. Keep its events
        # out until its message is part of the history we replay with them.
        message_ids = {message.id for message in messages}
        events = [
            row.event_data for row in rows
            if row.message_id in message_ids
            and isinstance(row.event_data, dict)
            and row.event_data.get("thought_role") in event_roles
        ]
        return ReplayHistory(messages=messages, events=events)

    def get_earlier_answers(self, conversation_id: UUID, *, answers: int) -> list[EarlierAnswer]:
        """The figures the conversation's last ``answers`` answers list in
        their saved response.figure_sources events, newest answer first.

        An answer is a visible assistant message that is not pending; one
        without the event (no figures, or a turn that stopped or failed)
        still takes one of the places. An event whose figures do not read is
        skipped with a warning. Raises ValueError, as get_conversation does,
        for a conversation the caller does not own."""
        # Anchor the parent: Message has no org_id, so tenancy comes from
        # resolving the conversation through the scoped session.
        self.get_conversation(conversation_id)
        earlier = []
        for row in self.session.exec(self._earlier_answer_events(conversation_id, answers=answers)).all():
            # The SQL filter finds the type, quotes and all, anywhere in an
            # event's text, so a text delta whose whole text is the type
            # matches too, and would read as an event with no figures.
            if not (isinstance(row.event_data, dict) and row.event_data.get("type") == "response.figure_sources"):
                continue
            # EarlierAnswer reads only the figures and ignores the steps, so a
            # step whose kind this build lacks does not skip the answer.
            try:
                answer = EarlierAnswer.model_validate(row.event_data)
            except ValidationError:
                logger.warning(
                    "Skipped an earlier answer's figure_sources event that does not read as one",
                    extra=log_context(conversation_id=conversation_id),
                )
                continue
            earlier.append(answer)
        return earlier

    def _earlier_answer_events(self, conversation_id: UUID, *, answers: int) -> ScopedSelect:
        # The last `answers` answers, read on the messages index: assistant
        # rows that are not pending and carry an event. A hidden tool row
        # carries none, so it takes no place. A plain select, since a scoped
        # one can't be passed to in_; the conversation was resolved through
        # the scoped session before this runs.
        last_answers = (
            sa_select(Message.id)
            .where(Message.conversation_id == conversation_id)
            .where(Message.role == Role.assistant)
            .where(Message.pending == False)  # noqa: E712 (a SQL boolean column, not Python identity)
            .where(sa_select(MessageEvent.message_id).where(MessageEvent.message_id == Message.id).exists())
            .order_by(*_MESSAGE_ORDER_NEWEST_FIRST)
            .limit(answers)
        )
        # The type is found in each event's stored text, for the reason
        # _replay_events gives: no JSON is parsed in SQL. autoescape keeps the
        # _ in it from matching any character.
        stored_text = cast(MessageEvent.event_data, Text)
        return (
            self.session.select(MessageEvent)
            .join(Message, Message.id == MessageEvent.message_id)
            .where(Message.conversation_id == conversation_id)
            .where(MessageEvent.message_id.in_(last_answers))
            .where(stored_text.contains('"response.figure_sources"', autoescape=True))
            .order_by(*_MESSAGE_ORDER_NEWEST_FIRST, MessageEvent.sequence_number)
        )

    def _replay_events(self, conversation_id: UUID, *, event_roles: tuple[str, ...]):
        # The relationship orders each message's events by sequence_number, so
        # history order then sequence_number is the order a per-message read
        # gives.
        #
        # The filter looks for each role in the event's stored JSON text, where
        # json.dumps writes a plain ASCII role unescaped, and get_replay_history
        # then keeps only the events whose thought_role is one of them. No JSON
        # is parsed in SQL: Postgres's ->> decodes every string escape in the
        # document and raises on a \u0000 or a lone surrogate anywhere in it,
        # both of which a json column stores as written, and SQLite before 3.42
        # rejects a bare NaN. Postgres's json::text and SQLite's TEXT both
        # return the text as stored.
        stored_text = cast(MessageEvent.event_data, Text)
        return (
            self.session.select(MessageEvent)
            .join(Message, Message.id == MessageEvent.message_id)
            .where(Message.conversation_id == conversation_id)
            .where(Message.pending == False)  # noqa: E712 — SQL boolean column, not Python identity
            .where(or_(*(stored_text.contains(role) for role in event_roles)))
            .order_by(*_MESSAGE_ORDER, MessageEvent.sequence_number)
        )

    def _ordered_messages(
        self, conversation_id: UUID, *, include_pending: bool, newest_first: bool = False
    ):
        # Anchor the parent: Message has no org_id, so tenancy comes from
        # resolving the conversation through the scoped session — a foreign
        # id must answer like a nonexistent one, not leak another org's
        # history (the remote-turn replay path passes ids from the wire).
        self.get_conversation(conversation_id)  # raises if not found
        stmt = self.session.select(Message).where(
            Message.conversation_id == conversation_id
        )
        if not include_pending:
            stmt = stmt.where(Message.pending == False)  # noqa: E712 — SQL boolean column, not Python identity
        return stmt.order_by(*(_MESSAGE_ORDER_NEWEST_FIRST if newest_first else _MESSAGE_ORDER))

    def _holds_factory_chats(self) -> bool:
        """Whether this session reads the desktop's own Factory store, which keeps its Anton agents' chats
        beside the ordinary ones. The open transaction may then read the Factory's rows."""
        from cowork.factory.anton_events import registered_anton_store
        from cowork.factory.dialect import bound_db_uri

        if registered_anton_store() != bound_db_uri(self.session.get_bind()):
            return False
        self.session.reach_factory_rows()
        return True

    def _start_line(self, conversation_id: UUID) -> StartLine | None:
        """The start line a Factory Anton agent's chat opened with, or None for any other chat. The chat's first
        question holds it among the rest of the launch's text (``anton_launch.launch_anton``)."""
        if not self._holds_factory_chats():
            return None
        from cowork.factory.models import AskRow

        go = self.session.exec(
            self.session.select(AskRow).where(AskRow.launch_session_id == str(conversation_id))
        ).first()
        if go is None or not go.go_start_line:
            return None
        first = self.session.exec(
            self.session.select(Message)
            .where(Message.conversation_id == conversation_id)
            .where(Message.role == Role.user)
            .order_by(*_MESSAGE_ORDER)
            .limit(1)
        ).first()
        if first is None or not isinstance(first.content, str) or go.go_start_line not in first.content:
            return None
        return StartLine(message_id=first.id, text=go.go_start_line)

    def _hydrate_message_items(self, messages: Iterable[Message]) -> list[dict]:
        """Turn ordered Message rows into the UI-facing item-dict shape,
        skipping hidden tool rows. Fetches every included message's events in
        one batched query per _EVENTS_IN_CHUNK_SIZE ids instead of one per
        message (the events relationship is intentionally not used here —
        this keeps the query shape explicit and ordered). Chunked rather than
        a single `IN (...)` over every id: a 1,000-message conversation (the
        ticket's own largest verification size) would otherwise bind one
        parameter per visible message, which is fine on Postgres and modern
        SQLite but exceeds older SQLite builds' bound-parameter limit."""
        visible = [m for m in messages if not _is_tool_row(m.content)]
        if not visible:
            return []
        events_by_message: dict[UUID, list] = {}
        visible_ids = [m.id for m in visible]
        for start in range(0, len(visible_ids), _EVENTS_IN_CHUNK_SIZE):
            chunk = visible_ids[start : start + _EVENTS_IN_CHUNK_SIZE]
            for event in self.session.exec(
                self.session.select(MessageEvent)
                .where(MessageEvent.message_id.in_(chunk))
                .order_by(MessageEvent.message_id, MessageEvent.sequence_number)
            ).all():
                events_by_message.setdefault(event.message_id, []).append(event.event_data)
        start = self._start_line(visible[0].conversation_id)
        result = []
        for message in visible:
            item = {
                "id": message.id,
                "role": message.role,
                "content": message.content,
                "created_at": message.created_at,
                "events": events_by_message.get(message.id, []),
            }
            if message.harness:
                item["harness"] = message.harness
            if message.origin:
                item["origin"] = message.origin
            if start is not None and message.id == start.message_id:
                item["start_line"] = start.text
            result.append(item)
        return result

    def get_messages(self, conversation_id: UUID) -> list[dict]:
        self.get_conversation(conversation_id)  # raises if not found
        messages = self.session.exec(
            self.session.select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(*_MESSAGE_ORDER)
        ).all()
        return self._hydrate_message_items(messages)

    def get_messages_page(
        self,
        conversation_id: UUID,
        *,
        limit: int = _DEFAULT_PAGE_LIMIT,
        before: str | None = None,
    ) -> ConversationItemsPage:
        """Cursor-paginated sibling of get_messages, for GET .../items when
        the caller opts in via limit/before. get_messages itself is left
        alone (still used by the route's no-params branch and by callers
        that want the whole history at once).

        Walks newest-to-oldest from `before` (or from the most recent
        message when absent), collecting up to `limit` VISIBLE (non-tool-row)
        items — `pending` rows are included, same as get_messages, since
        this is the same UI-facing view. Over-fetches raw rows (bounded by
        _SCAN_CAP_MULTIPLIER) so a run of consecutive tool rows can't come
        back as an empty page while still claiming more is available.
        """
        self.get_conversation(conversation_id)  # raises if not found
        if not (1 <= limit <= _MAX_PAGE_LIMIT):
            raise InvalidPaginationParams(f"limit must be between 1 and {_MAX_PAGE_LIMIT}")
        cursor = _decode_message_cursor(before) if before else None

        stmt = self.session.select(Message).where(Message.conversation_id == conversation_id)
        if cursor is not None:
            # Two predicates on purpose. The row-value comparison is the
            # exact one, but its middle element is a CASE expression, which
            # no index can serve as a range start-point. The plain `seq <=`
            # alongside it is sargable, so the index seeks straight to the
            # cursor instead of scanning and discarding every newer row.
            stmt = stmt.where(Message.seq <= cursor[0])
            stmt = stmt.where(tuple_(*_MESSAGE_ORDER) < tuple_(*cursor))
        # Derived, not restated: the cursor tuple and this ORDER BY have to stay
        # the same columns in the same sequence, and a hand-written copy drifts
        # silently — a fourth column added to _MESSAGE_ORDER would widen the
        # cursor while this stayed at three, and the walk would start skipping
        # rows while the unbounded read looked fine.
        stmt = stmt.order_by(*_MESSAGE_ORDER_NEWEST_FIRST)

        scan_cap = limit * _SCAN_CAP_MULTIPLIER
        raw_rows = list(self.session.exec(stmt.limit(scan_cap + 1)).all())

        visible: list[Message] = []
        consumed = 0
        for message in raw_rows:
            if consumed >= scan_cap:
                break
            consumed += 1
            if not _is_tool_row(message.content):
                visible.append(message)
                if len(visible) == limit:
                    break

        if len(visible) == limit:
            has_more = len(raw_rows) > consumed
        else:
            has_more = len(raw_rows) > scan_cap

        # Anchor the next page off the last row actually scanned, not the
        # last VISIBLE one — otherwise a page that's all tool rows (has_more
        # true, nothing visible to show) would have no cursor to continue
        # from, and the client's "load earlier" would dead-end.
        next_before = (
            _encode_message_cursor(raw_rows[consumed - 1]) if has_more and consumed else None
        )

        items = self._hydrate_message_items(list(reversed(visible)))
        return ConversationItemsPage(items=items, has_more=has_more, next_before=next_before)


def _earlier_answers(session: ScopedSession, *, conversation_id: UUID) -> list[EarlierAnswer]:
    return ConversationService(session).get_earlier_answers(conversation_id, answers=MAX_EARLIER_ANSWERS)


async def read_earlier_answers(*, conversation_id: UUID, scope: TenantScope) -> tuple[EarlierAnswer, ...]:
    """The conversation's last MAX_EARLIER_ANSWERS answers' figures
    (ConversationService.get_earlier_answers), read in a database unit of
    its own, so a failed read can't abort another unit's transaction. A
    failed read (a database error, no connection in time, or a conversation
    the caller does not own) is logged and finds none, so the turn runs on
    and marks no figure as repeated."""
    try:
        return tuple(await run_db(partial(_earlier_answers, conversation_id=conversation_id), scope=scope))
    except Exception:
        logger.warning(
            "Could not read the earlier answers; no figure is marked as repeated",
            exc_info=True,
            extra=log_context(conversation_id=conversation_id),
        )
        return ()
