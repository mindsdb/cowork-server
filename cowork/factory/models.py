"""The factory's table models.

Factory tables subclass ``FactoryModel``, which keeps its own registry and
metadata. They never enter ``SQLModel.metadata``, so the app's
``create_all`` and the app's Alembic autogenerate never see them. The factory
lineage's ``env.py`` autogenerates from ``FACTORY_METADATA``.

A factory model keeps an app table's id as a plain column, with no
``foreign_key=``. ``FACTORY_METADATA`` holds no app tables, so a
``Field(foreign_key="conversations.id")`` breaks the factory's autogenerate
and raises ``NoReferencedTableError`` at the model's first flush. When the
database should enforce that key, the revision adds it by hand with
``create_foreign_key`` inside ``op.batch_alter_table``, since SQLite can't
add a key to an existing table in place.
"""

from datetime import UTC, date, datetime
from typing import Any, Literal
from uuid import UUID

import sqlalchemy as sa
from pydantic import JsonValue
from sqlalchemy.orm import registry
from sqlmodel import Field, SQLModel

from cowork.factory.contract import LibraryFolderLimit
from cowork.factory.dialect import JSON_DOCUMENT, NULLABLE_JSON_DOCUMENT, widen_for_postgresql
from cowork.factory.work_item_contracts import new_work_item_id

FACTORY_REGISTRY = registry()


class FactoryModel(SQLModel, registry=FACTORY_REGISTRY):
    """Base for every factory table."""


FACTORY_METADATA = FactoryModel.metadata


class KindOfWorkSeedRow(FactoryModel, table=True):
    """Kept even if the owner deletes every pick. ``kinds`` names each kind whose shipped row the owner received."""

    __tablename__ = "factory_kind_of_work_seeds"

    owner_user_id: str = Field(primary_key=True)
    kinds: list[str] = Field(
        default_factory=list, sa_column=sa.Column(JSON_DOCUMENT, nullable=False, server_default=sa.text("'[]'")),
    )


class KindOfWorkRow(FactoryModel, table=True):
    __tablename__ = "factory_kind_of_work_picks"
    __table_args__ = (
        sa.UniqueConstraint("owner_user_id", "project_id", "work_kind", name="uq_factory_kind_project"),
        # SQLite's unique constraint treats each NULL as distinct.
        sa.Index("ux_factory_kind_user", "owner_user_id", "work_kind", unique=True,
                 sqlite_where=sa.text("project_id IS NULL"), postgresql_where=sa.text("project_id IS NULL")),
    )

    id: str = Field(primary_key=True)
    owner_user_id: str
    project_id: str | None = None
    work_kind: str
    harness: str
    launch_mode: str | None = None
    model: str | None = None
    effort: str | None = None
    ultracode: bool
    mode: str


class MemoryFolderRow(FactoryModel, table=True):
    """Claude Code's memory folder for an owner: the default every project uses, or one project's own."""

    __tablename__ = "factory_memory_folders"

    owner_user_id: str = Field(primary_key=True)
    #: "" for the default, else the project id whose own folder this is.
    project_key: str = Field(primary_key=True)
    path: str


class UserDefaultPickRow(FactoryModel, table=True):
    """One default per ``DefaultFamily`` across all projects. The Codex engine and the user's own Codex keep
    separate rows, since they share neither model ids nor efforts."""

    __tablename__ = "factory_user_default_picks"

    owner_user_id: str = Field(primary_key=True)
    harness: str = Field(primary_key=True)
    model: str | None = None
    effort: str | None = None
    ultracode: bool


class FactoryProjectWorktreeFolder(FactoryModel, table=True):
    """The folder a person chose for new worktrees of this Project on this computer."""

    __tablename__ = "factory_project_worktree_folders"

    owner_user_id: str = Field(primary_key=True)
    project_id: UUID = Field(primary_key=True)
    folder: str


class FactoryProjectLinearTeam(FactoryModel, table=True):
    """The team selected for the Project's Linear connection in the desktop store."""

    __tablename__ = "factory_project_linear_teams"

    project_id: UUID = Field(primary_key=True)
    connection_name: str = Field(max_length=512)
    team_key: str = Field(max_length=64)


class FactoryProjectExtraFolders(FactoryModel, table=True):
    """The folders outside the Project that its agents may read and write, as Save stored them."""

    __tablename__ = "factory_project_extra_folders"

    project_id: UUID = Field(primary_key=True)
    #: The resolved paths, in the user's order, with no two naming the same folder.
    folders: list[str] = Field(sa_column=sa.Column(JSON_DOCUMENT, nullable=False))
    updated_at: datetime = Field(sa_type=sa.DateTime(timezone=True))  # type: ignore[call-overload]


class FactoryProjectClaudeTrust(FactoryModel, table=True):
    """The person's answer to whether Claude Code agents may work in one of the Project's repositories or extra
    folders (``cowork.factory.claude_trust``). A target with no row has no answer yet."""

    __tablename__ = "factory_project_claude_trust"

    project_id: UUID = Field(primary_key=True)
    #: A ``ClaudeTrustTargetKind`` value.
    target_kind: str = Field(primary_key=True)
    #: The repository's resource id, or the extra folder's resolved path as stored.
    target: str = Field(primary_key=True)
    trusted: bool
    answered_at: datetime = Field(sa_type=sa.DateTime(timezone=True))  # type: ignore[call-overload]


class FactoryProjectSharedContext(FactoryModel, table=True):
    """Whether the Project's agents may read its pages and each other's notes and findings. A Project with no row
    never saved the setting and reads as on (``cowork.factory.shared_context``)."""

    __tablename__ = "factory_project_shared_contexts"

    project_id: UUID = Field(primary_key=True)
    enabled: bool


class FactoryProjectMessageSessions(FactoryModel, table=True):
    """The Claude Code sessions on this computer that the Project's Claude Code agents may message. A Project with no
    row lists none (``cowork.factory.message_sessions``)."""

    __tablename__ = "factory_project_message_sessions"

    project_id: UUID = Field(primary_key=True)
    #: The names as Save stored them, in the user's order. One ``MESSAGE_SESSION_WILDCARD`` in a name stands for any text.
    names: list[str] = Field(sa_column=sa.Column(sa.JSON, nullable=False))


class FactorySessionSendDecision(FactoryModel, table=True):
    """A SendMessage call to a listed Claude Code session that the send gate allowed
    (``cowork.factory.send_gate``). The hook after the call carries only the recipient as the agent wrote it, which can be
    a socket's address, so the message's record takes the session's name from here."""

    __tablename__ = "factory_session_send_decisions"

    #: The sending agent's session.
    session_id: str = Field(primary_key=True, max_length=255)
    #: Claude Code's id of the call.
    tool_use_id: str = Field(primary_key=True, max_length=255)
    #: The session's name when the gate read it, cut to the column.
    target_name: str = Field(max_length=255)
    #: The path of the session's socket. The desktop's hook can rewrite the call's recipient to its ``uds:`` address.
    target_socket: str = Field(max_length=255)


class FactoryProjectMode(FactoryModel, table=True):
    """The Mode the Start box's Mode pill last picked in the Project, which the Project's next work item and
    coordinator start in while the person's mode for new work items is Manual (``cowork.factory.project_modes``).
    A Project with no row never had a pick."""

    __tablename__ = "factory_project_modes"

    project_id: UUID = Field(primary_key=True)
    #: A ``WorkItemMode``; the revision's check holds the column to its values.
    mode: str


class FactoryLineageCommit(FactoryModel, table=True):
    """One row per start that moved either lineage: the checkout's commit and
    the head each lineage reached. A build that finds a factory revision it
    doesn't ship names the newest row's commit in its refusal."""

    __tablename__ = "factory_lineage_commits"

    id: int | None = Field(default=None, primary_key=True)
    #: ``COMMIT`` is an SQL keyword, so raw SQL quotes this column:
    #: ``SELECT "commit" FROM factory_lineage_commits``. Every build's refusal
    #: reads it by this name, so it keeps it.
    commit: str = Field(max_length=64)
    public_head: str = Field(max_length=255)
    factory_head: str = Field(max_length=255)
    recorded_at: datetime = Field(sa_type=sa.DateTime(timezone=True))  # type: ignore[call-overload]


class UTCDateTime(sa.TypeDecorator[datetime]):
    """A datetime stored in UTC and read back aware of it. SQLite keeps no
    zone, so a plain ``DateTime(timezone=True)`` reads back naive; this one
    refuses a naive value on write and marks UTC on read."""

    impl = sa.DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: sa.Dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError("a factory datetime carries its zone")
        return value.astimezone(UTC)

    def process_result_value(self, value: datetime | None, dialect: sa.Dialect) -> datetime | None:
        if value is None:
            return None
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


#: The id of ``factory_stream``'s one row.
STREAM_ROW_ID = 1


class FactoryStreamState(FactoryModel, table=True):
    """The store's one stream row: the epoch every frame id carries, and the
    last ``seq`` the writer gave out. The epoch changes only when a restore
    may have moved ``seq`` back (``cowork.factory.epoch``)."""

    __tablename__ = "factory_stream"
    __table_args__ = (sa.CheckConstraint(f"id = {STREAM_ROW_ID}", name="ck_factory_stream_one_row"),)

    id: int = Field(primary_key=True)
    epoch: int = Field(sa_type=sa.BigInteger)  # type: ignore[call-overload]
    last_seq: int
    epoch_set_at: datetime = Field(sa_type=UTCDateTime)  # type: ignore[call-overload]


class FactoryNotifierCursorRow(FactoryModel, table=True):
    """Desktop main's checkpoint for the store's one stream, written on first use."""

    __tablename__ = "factory_notifier_cursor"
    __table_args__ = (sa.CheckConstraint(f"id = {STREAM_ROW_ID}", name="ck_factory_notifier_cursor_one_row"),)

    id: int = Field(primary_key=True)
    epoch: int = Field(sa_type=sa.BigInteger)  # type: ignore[call-overload]
    last_notified_seq: int


class FactoryEventRow(FactoryModel, table=True):
    """One event of the store's stream, as ``cowork.factory.events`` types it
    and ``cowork.factory.event_stream`` stores it. ``data`` holds the kind's
    data after the append bounded and redacted it."""

    __tablename__ = "factory_events"
    __table_args__ = (
        sa.Index("ux_factory_events_user_seq", "user_id", "seq", unique=True),
        # The dedupe key. SQLite never matches NULL to NULL in a unique index,
        # so an event with no source_event_id, or no session, never collides.
        sa.Index("ux_factory_events_dedupe", "source", "session_id", "source_event_id", unique=True),
        sa.Index("ix_factory_events_measurement_time", "session_id", "at"),
        sa.Index("ix_factory_event_turn_boundary", "session_id", "kind", "turn_index", "at", "seq"),
        sa.Index("ix_factory_event_prompt_opener", "session_id", "prompt_id", "seq",
                 sqlite_where=sa.text("kind = 'turn.started' AND source = 'hook' AND prompt_id IS NOT NULL"), postgresql_where=sa.text("kind = 'turn.started' AND source = 'hook' AND prompt_id IS NOT NULL")),
        sa.Index("ix_factory_events_session_seq", "session_id", "seq"),
        # A work item's history (``cowork.factory.work_item_events``).
        sa.Index("ix_factory_events_work_item_seq", "user_id", "work_item_id", "seq"),
        sa.Index(
            "ix_factory_events_recent_asks", "received_at", "session_id",
            sqlite_where=sa.text("kind = 'ask.opened'"), postgresql_where=sa.text("kind = 'ask.opened'"),
        ),
    )

    #: SQLite's own 64-bit row id, so rows are kept in ``seq`` order. The
    #: writer gives every value; SQLite never picks one.
    seq: int = Field(primary_key=True, sa_column_kwargs={"autoincrement": False})
    event_id: str = Field(max_length=36)
    schema_version: int
    kind: str = Field(max_length=64)
    at: datetime = Field(sa_type=UTCDateTime)  # type: ignore[call-overload]
    received_at: datetime = Field(sa_type=UTCDateTime)  # type: ignore[call-overload]
    user_id: str = Field(max_length=255)
    project_id: str = Field(max_length=255)
    session_id: str | None = Field(default=None, max_length=255)
    harness_session_id: str | None = Field(default=None, max_length=255)
    work_item_id: str | None = Field(default=None, max_length=255)
    harness: str | None = Field(default=None, max_length=32)
    source: str = Field(max_length=32)
    source_event_id: str | None = Field(default=None, max_length=512)
    prompt_id: str | None = Field(default=None, max_length=255)
    data: dict[str, Any] = Field(sa_type=JSON_DOCUMENT)  # type: ignore[call-overload]
    #: ``data``'s ``turn_index`` on the kinds that carry one, kept in a column so
    #: the turn-boundary index and the turn queries read it on either database.
    turn_index: int | None = None
    #: On hosted or Anton launcher events, the digest of bundle.json, or "" for an intentional launch without
    #: project skills. Earlier events carry no receipt. This stays out of the public event data.
    skill_bundle_digest: str | None = Field(default=None, max_length=64, exclude=True)
    #: Work item fields the stream could only preview, or the fields of a ``turn.started``, ``turn.ended`` or
    #: ``tool.used`` that a bound cut (``event_stream._CUT_FIELDS``). NULL predates the marker or belongs to
    #: another kind.
    partial_fields: list[str] | None = Field(default=None, sa_column=sa.Column(NULLABLE_JSON_DOCUMENT))


class EngineAdapterWindow(FactoryModel, table=True):
    """Which Code log sequences belong to one committed Factory launch."""

    __tablename__ = "engine_adapter_windows"

    launch_seq: int = Field(primary_key=True, sa_column_kwargs={"autoincrement": False})
    session_id: str = Field(index=True)
    after_seq: int
    through_seq: int | None = None


class EngineAdapterCursor(FactoryModel, table=True):
    """Committed position in one Factory task's Code log, including ignored events."""

    __tablename__ = "engine_adapter_cursor"

    session_id: str = Field(primary_key=True)
    last_seq: int = 0
    last_at: datetime = Field(sa_type=UTCDateTime)  # type: ignore[call-overload]
    turn_index: int = 0
    turn_open: bool = False
    turn_id: str | None = None
    cancel_requested: bool = False


# The restart query uses this predicate to scan only the stopped coordinators in its partial index.
STOPPED_COORDINATOR = sa.text(
    "json_extract(projection, '$.flow_agent') = 'coordinator' AND "
    "json_extract(projection, '$.state') = 'stopped'"
)
STOPPED_COORDINATOR_POSTGRESQL = sa.text(
    "projection ->> 'flow_agent' = 'coordinator' AND projection ->> 'state' = 'stopped'"
)


class FactorySessionRow(FactoryModel, table=True):
    """The agent's current state, reduced from stored events in stream order."""

    __tablename__ = "factory_session_rows"
    __table_args__ = (
        sa.Index(
            "ix_factory_stopped_coordinators", "session_id",
            sqlite_where=STOPPED_COORDINATOR, postgresql_where=STOPPED_COORDINATOR_POSTGRESQL,
        ),
    )

    session_id: str = Field(primary_key=True, max_length=255)
    user_id: str = Field(max_length=255)
    project_id: str = Field(max_length=255)
    #: A SessionProjection, including the reducer's inputs for the next event.
    projection: dict[str, Any] = Field(sa_type=JSON_DOCUMENT)  # type: ignore[call-overload]


class ClaudeHookReceipt(FactoryModel, table=True):
    """A native source ID observed in one launch and conversation, without hook contents."""

    __tablename__ = "factory_claude_hook_receipts"

    launch_seq: int = Field(primary_key=True, foreign_key="factory_events.seq", ondelete="CASCADE")
    conversation: str = Field(primary_key=True, max_length=64)
    kind: str = Field(primary_key=True, max_length=16)
    source_id: str = Field(primary_key=True, max_length=64)


class LinearWriteReceipt(FactoryModel, table=True):
    """Reserve a logical issue or an approved update across cancellation, retry and restart."""

    __tablename__ = "factory_linear_writes"

    work_item_id: str = Field(primary_key=True)
    target: str = Field(primary_key=True)
    ask_id: str
    provider_id: str
    source: dict[str, Any] | None = Field(default=None, sa_column=sa.Column(NULLABLE_JSON_DOCUMENT))


class AskRow(FactoryModel, table=True):
    """The broker's record of one wait, scoped to its producer's store.

    A ``next_agent`` ask also carries its go (``cowork.factory.go_records``):
    the pick the user clicked Start on, the start line, who gave the go, and,
    once the go check let a launch use it, when and for which session.
    """

    __tablename__ = "asks"
    __table_args__ = (
        sa.Index("ix_asks_queue", "state", "session_id", "opened_at", "opened_seq"),
        sa.Index("ix_asks_opened_seq", "opened_seq", unique=True, sqlite_where=sa.text("opened_seq > 0"), postgresql_where=sa.text("opened_seq > 0")),
        #: A work item's History (``cowork.factory.snapshot.read_answer_history``): its own asks, and its agents'
        #: asks that name no work item.
        sa.Index("ix_asks_work_item_history", "work_item_id", "session_id", "opened_seq"),
        sa.Index(
            "ux_asks_launch_session", "launch_session_id", unique=True,
            sqlite_where=sa.text("launch_session_id IS NOT NULL"), postgresql_where=sa.text("launch_session_id IS NOT NULL"),
        ),
        #: One kept card per original ask (``cowork.factory.kept_asks``).
        sa.Index("ux_asks_kept_from", "kept_from", unique=True, sqlite_where=sa.text("kept_from IS NOT NULL"), postgresql_where=sa.text("kept_from IS NOT NULL")),
        sa.CheckConstraint(
            "answer_text IS NULL OR (kind = 'question' AND page_id IS NOT NULL "
            "AND item_key IS NOT NULL AND NOT secret)", name="ck_asks_library_answer",
        ),
    )

    ask_id: str = Field(primary_key=True)
    skill_step_id: str | None = None
    # Private hook correlation. The public Ask contains only the redacted grant.
    hook_match: dict[str, Any] | None = Field(default=None, sa_column=sa.Column(NULLABLE_JSON_DOCUMENT))
    opened_seq: int = 0
    user_id: str
    project_id: str
    source: str
    kind: str
    session_id: str | None = None
    work_item_id: str | None = None
    harness: str | None = None
    summary: str
    grant: dict[str, Any] | None = Field(default=None, sa_type=JSON_DOCUMENT)
    questions: list[dict[str, Any]] = Field(sa_type=JSON_DOCUMENT)
    plan: str | None = None
    estimate_text: str | None = None
    parts: list[dict[str, Any]] = Field(sa_type=JSON_DOCUMENT)
    draft_message: str | None = None
    secret: bool
    rules: list[dict[str, Any]] = Field(sa_type=JSON_DOCUMENT)
    messages_unchecked: bool
    memory_change: dict[str, Any] | None = Field(default=None, sa_type=JSON_DOCUMENT)
    linear_write: dict[str, Any] | None = Field(default=None, sa_column=sa.Column(NULLABLE_JSON_DOCUMENT))
    # Private binding and approved text; the event contains only the proposed public card.
    linear_binding: dict[str, Any] | None = Field(default=None, sa_column=sa.Column(NULLABLE_JSON_DOCUMENT))
    draft_pr: dict[str, Any] | None = Field(default=None, sa_column=sa.Column(NULLABLE_JSON_DOCUMENT))
    #: A running agent's ask to add one of the Project's repositories to its work item
    #: (``cowork.factory.repository_asks``), on an ask of kind ``repository_add``.
    repository_add: dict[str, Any] | None = Field(default=None, sa_column=sa.Column(NULLABLE_JSON_DOCUMENT))
    #: A ``kept_ask`` card's ``ask_records.KeptAsk``; NULL on every other ask.
    kept: dict[str, Any] | None = Field(default=None, sa_column=sa.Column(NULLABLE_JSON_DOCUMENT))
    #: The id of the ask a ``kept_ask`` card copies, the same value as ``kept["kept_from"]``; NULL on every other ask.
    kept_from: str | None = None
    proposal: dict[str, Any] | None = Field(default=None, sa_type=JSON_DOCUMENT)
    handoff: dict[str, Any] | None = Field(default=None, sa_column=sa.Column(NULLABLE_JSON_DOCUMENT))
    changes: list[dict[str, Any]] = Field(sa_type=JSON_DOCUMENT)
    files: list[str] = Field(sa_type=JSON_DOCUMENT)
    answerable_in: list[str] = Field(sa_type=JSON_DOCUMENT)
    state: str
    opened_at: datetime = Field(sa_type=UTCDateTime)
    expires_at: datetime | None = Field(default=None, sa_type=UTCDateTime)
    expiry_effect: str | None = None
    sent_at: datetime | None = Field(default=None, sa_type=UTCDateTime)
    answered_at: datetime | None = Field(default=None, sa_type=UTCDateTime)
    #: When the ask closed, answered, in its tab, withdrawn or expired (``ask_broker.finish_in_transaction``); None
    #: while it is open. The answer history orders and pages by it.
    closed_at: datetime | None = Field(default=None, sa_type=UTCDateTime)
    answered_in: str | None = None
    decision: str | None = None
    memory_level: str | None = None
    answer_chars: int | None = None
    answer_text: str | None = None
    page_id: str | None = None
    line: int | None = None
    item_key: str | None = None
    #: The Library page version that wrote this page question's Inbox answer under its item.
    answer_version: int | None = None
    waited_seconds: float | None = None
    #: Two kinds of id, told apart by the row's harness and source. On an Anton ask, Cowork's chat id, which
    #: ``question_id`` completes (``cowork.factory.anton_asks``). On a Codex tab writer's sidecar Plan ask, the
    #: Codex conversation the plan was reported in, which its approval and a restore's write access must match
    #: (``cowork.factory.handoffs.hosted_plan_approved``). NULL on every other ask, and on a Plan ask reported
    #: before the tab's conversation reached Cowork.
    conversation_id: str | None = None
    question_id: str | None = None
    refused_at: datetime | None = Field(default=None, sa_type=UTCDateTime)
    #: Digest of the original Start box request. Its owner-scoped request UUID identifies this ask.
    start_request_digest: str | None = Field(default=None, max_length=64)
    #: The first agent's displayed prefill and source for this opening.
    start_opening: dict[str, Any] | None = Field(default=None, sa_column=sa.Column(NULLABLE_JSON_DOCUMENT))
    #: The Library page this ask's agent may update: the Start box's first agent's, or
    #: a hand-off's run again of that agent (``cowork.factory.library_update``).
    update_page_id: str | None = None
    #: ``GoPick`` as JSON; NULL until a go is recorded.
    go_pick: dict[str, Any] | None = Field(default=None, sa_column=sa.Column(NULLABLE_JSON_DOCUMENT))
    #: The prior session's launch whose reviewed resume note supplies this opening.
    note_continuation: dict[str, Any] | None = Field(default=None, sa_column=sa.Column(NULLABLE_JSON_DOCUMENT))
    go_start_line: str | None = Field(default=None, sa_type=sa.Text)
    #: The go check's start line for an agent that runs without Cowork's skills
    #: (``GoCheckAnswer.start_line_without_plugin``), which a Claude Code relaunch that sends ``go_start_line``
    #: answers beside it. Set and cleared with ``go_start_line``; NULL when the go answered none.
    go_start_line_without_plugin: str | None = Field(default=None, sa_type=sa.Text)
    #: ``click`` or ``auto``.
    go_by: str | None = None
    #: When the go was recorded. On a declared stop, the person's last Continue click that made its line due again.
    go_recorded_at: datetime | None = Field(default=None, sa_type=UTCDateTime)
    #: Set by the go check's yes; cleared when that launch fails, so the go can launch once more. On a Codex writer's
    #: Plan ask, set when the go's build-turn send claims it (``cowork.factory.engine_plan_go.send_build_turn``), and
    #: cleared only when that send's mode turn raises. A plan revised after it opens a new ask without it, which keeps
    #: the writer in plan until that go. On an answered ask whose line Cowork types, set when a send claims the line,
    #: or when the line can never go and is retired with nothing sent.
    go_used_at: datetime | None = Field(default=None, sa_type=UTCDateTime)
    #: Cowork's session id of the launch that uses the go; set and cleared with ``go_used_at``.
    launch_session_id: str | None = None
    #: On a hand-off's go, the coordinator proposal whose card's Start recorded it; cleared with the go.
    go_proposal_ask_id: str | None = None


    launch_failure_reason: str | None = None
    launch_failure_folder: str | None = None


class FactoryRuleTurn(FactoryModel, table=True):
    """The proposals sharing one native turn, held until its end."""

    __tablename__ = "factory_rule_turns"

    turn_seq: int = Field(primary_key=True, foreign_key="factory_events.seq")
    ask_id: str = Field(unique=True)
    user_id: str
    session_id: str
    launch_seq: int
    items: list[dict[str, Any]] = Field(sa_type=JSON_DOCUMENT)
    undone_at: datetime | None = Field(default=None, sa_type=UTCDateTime)


class FactoryChangeTurn(FactoryModel, table=True):
    """The work item changes a coordinator proposed in one native turn, held until its end opens them as one
    change card (``cowork.factory.change_proposals``). The opening empties ``changes`` and keeps the row."""

    __tablename__ = "factory_change_turns"

    turn_seq: int = Field(primary_key=True, foreign_key="factory_events.seq")
    ask_id: str = Field(unique=True)
    user_id: str
    session_id: str
    launch_seq: int
    #: ``WorkItemChange`` rows as JSON.
    changes: list[dict[str, Any]] = Field(sa_type=JSON_DOCUMENT)


class FactoryDroppedRule(FactoryModel, table=True):
    __tablename__ = "factory_dropped_rules"

    user_id: str = Field(primary_key=True)
    text_hash: str = Field(primary_key=True, max_length=64)


class FactoryLaunchCancellation(FactoryModel, table=True):
    """A lost check or repeated failure can no longer consume this attempt's go."""
    __tablename__ = "factory_launch_cancellations"

    session_id: str = Field(primary_key=True)
    ask_id: str


class FactoryHostedExit(FactoryModel, table=True):
    """A process exit can be received before its spawn registration."""
    __tablename__ = "factory_hosted_exits"

    session_id: str = Field(primary_key=True)
    launch_seq: int | None = None
    #: A scoped receipt is final for that launch, even if an older spawn retry omits the header.
    sequence_supplied: bool = Field(default=False, sa_column_kwargs={"server_default": sa.false()})
    #: A first hook waiting for an older desktop to confirm a new PID after quit.
    pending_restore_start: dict[str, Any] | None = Field(default=None, sa_column=sa.Column(NULLABLE_JSON_DOCUMENT))
    pid: int | None = None
    quitting: bool
    exit_code: int | None = None
    at: datetime = Field(sa_type=UTCDateTime)
    #: When desktop main hung a quitting process up (``contract.HostedTabExit.hung_up_at``), as received; None
    #: without one.
    hung_up_at: datetime | None = Field(default=None, sa_type=UTCDateTime)


class FactoryHostedTab(FactoryModel, table=True):
    """One hosted agent's tab-to-session row, from its spawn until it ends.

    ``tab_id`` is Cowork's session id, the id the agent's tokens, events and
    session folder key on. The row lives while the agent runs, with or
    without an open tab; ``closed_at`` marks its end, and a restore resumes
    every row without one.
    """

    __tablename__ = "factory_hosted_tabs"

    tab_id: str = Field(primary_key=True)
    launch_seq: int | None = None
    user_id: str
    project_id: str
    #: The newest conversation's harness id, which a restore resumes.
    harness_session_id: str | None = None
    #: The process the tab's pty runs; NULL once it exits.
    pid: int | None = None
    exit_code: int | None = None
    #: ``claude_code`` or ``codex_tab``.
    harness: str
    name: str
    flow_agent: str
    work_item_id: str | None = None
    cwd: str
    #: The sidecar's worktree id of ``cwd``; NULL for a Project's own folder.
    worktree: str | None = None
    #: The other repositories' worktree paths, passed again as ``--add-dir``.
    extra_dirs: list[str] = Field(sa_column=sa.Column(JSON_DOCUMENT, nullable=False))
    #: ``own_login`` or ``mindshub``.
    launch_mode: str
    ultracode: bool
    #: The effort a resume passes; NULL when the launch passed none.
    resume_effort: str | None = None
    #: Whether this Claude launch made bypass available. NULL for older spawn receipts.
    bypass_available: bool | None = None
    #: Only the authenticated desktop spawn supplies the root for Claude's transcript.
    claude_config_dir: str | None = None
    #: The last confirmed process started without its project skills.
    project_skills_off: bool = Field(default=False, sa_column=sa.Column(sa.Boolean, nullable=False, server_default=sa.false()))
    #: The last permission mode a hook event reported.
    permission_mode: str | None = None
    #: The first permission mode a hook event reported, the mode the agent started in when the go passed no flag.
    start_permission_mode: str | None = None
    #: The ``--permission-mode`` the go picked for this agent; NULL keeps the user's own setting.
    permission_pick: str | None = None
    #: Opening of the plan whose approval a relaunch keeps: a hosted Codex writer's plan approved in the Inbox, or a
    #: Claude Code plan whose approval by the user added the writer's worktree rules or sent an agent whose go picked
    #: auto mode on in another mode (``claude_permission_asks.PlanWait.records_plan_approval``).
    approved_plan_seq: int | None = None
    #: The Codex home the tab's process runs with, as desktop main resolved it
    #: from the tab's login shell; NULL for Claude Code. The rollout reader
    #: finds a usage limit's reset time under it.
    codex_home: str | None = None
    state: str
    opened_at: datetime = Field(sa_type=UTCDateTime)
    #: When ``hosted_tabs.record_spawned`` registered this launch's process, by
    #: the sidecar's clock. A Codex tab's ten seconds to its first hook or
    #: telemetry count from it (``codex_trust``), so a worktree's setup before
    #: the spawn doesn't count. NULL on a row registered before the column
    #: existed, whose ten seconds count from ``opened_at``.
    spawned_at: datetime | None = Field(default=None, sa_type=UTCDateTime)
    #: Whether this launch's process runs Codex's trust step, as its spawn
    #: record says (``HostedTabSpawned.trust_step``). Desktop main opens the
    #: trust step in place of a resume or a Start again's start line when Codex
    #: doesn't trust Cowork's hooks, which the launch's own data doesn't say,
    #: so the trust watcher reads it here, and so do the process's exit and the
    #: owed start line (``session_launches.trust_step_in_place``). The agent's row learns it
    #: from the launcher's ``adapter.degraded`` with reason
    #: ``events.TRUST_STEP_REASON``, which the spawn's registration stores.
    trust_step: bool = Field(default=False, sa_column_kwargs={"server_default": sa.false()})
    #: The folders this launch's Claude Code process asks to trust, in Claude Code's order, each a
    #: ``contract.ClaudeTrustWaitFolder`` as its spawn record named it (``HostedTabSpawned.trust_folders``). The
    #: agent's row names the first while the agent waits on trust (``claude_agent_view``). Empty on Codex.
    trust_folders: list[dict[str, Any]] = Field(
        default_factory=list, sa_column=sa.Column(JSON_DOCUMENT, nullable=False, server_default=sa.text("'[]'")),
    )
    #: Whether an editor tab shows the agent; closing the tab changes nothing else.
    tab_open: bool
    closed_at: datetime | None = Field(default=None, sa_type=UTCDateTime)


class FactoryClaudeHookState(FactoryModel, table=True):
    """Hook receipts survive a restart, including those received before the desktop registers the tab."""

    __tablename__ = "factory_claude_hook_state"

    session_id: str = Field(primary_key=True)
    launch_seq: int
    harness_session_id: str | None = None
    turn_index: int = 0
    pending_end_reason: str | None = None
    #: A legacy respawn confirmed by desktop, still waiting for that process's first hook.
    expected_restore_id: str | None = None
    last_received_at: datetime = Field(sa_type=UTCDateTime)
    last_accepted_at: datetime | None = Field(default=None, sa_type=UTCDateTime)

    @property
    def conversation_ended(self) -> bool:
        """Clear and resume close the conversation before its next start or process exit."""
        return self.pending_end_reason in ("clear", "resume")


class CodeProjectAlias(FactoryModel, table=True):
    __tablename__ = "factory_code_project_aliases"

    legacy_id: str = Field(primary_key=True)
    legacy_uuid: UUID | None = Field(default=None, index=True)
    # The factory revision installs the cross-lineage FK to the app's projects.id.
    project_id: UUID = Field(index=True)
    # The folder can have different resource IDs in two Code Projects that joined.
    resource_ids: dict[str, str] = Field(sa_column=sa.Column(JSON_DOCUMENT, nullable=False))
    preferred: bool = Field(description="This legacy project supplied the merged Code settings")
    collision: bool = Field(description="Its UUID already identified an unrelated Project")
    imported_at: datetime = Field(sa_type=sa.DateTime(timezone=True))


class CodeProjectImportFile(FactoryModel, table=True):
    __tablename__ = "factory_code_project_import_files"

    filename: str = Field(primary_key=True)
    imported: bool = Field(description="False when an unreadable file was skipped")


class CodeProjectImportState(FactoryModel, table=True):
    __tablename__ = "factory_code_project_import_state"

    id: int = Field(primary_key=True)
    imported_count: int = Field(default=0)
    notice_claimed: bool = Field(default=False)


class FactoryPriceRow(FactoryModel, table=True):
    """One immutable catalog price. Rates in the PriceEntry JSON are decimal strings."""

    __tablename__ = "factory_price_entries"
    __table_args__ = (sa.UniqueConstraint("alias", "effective_from", name="uq_factory_price_version"),)

    id: int | None = Field(default=None, primary_key=True)
    alias: str
    effective_from: datetime = Field(sa_type=UTCDateTime)
    details: dict[str, Any] = Field(sa_column=sa.Column(JSON_DOCUMENT, nullable=False))


class FactoryPriceCatalog(FactoryModel, table=True):
    """The last accepted read and the immutable rows it currently offers."""

    __tablename__ = "factory_price_catalog"
    __table_args__ = (sa.CheckConstraint("id = 1", name="ck_factory_price_catalog_one_row"),)

    id: int = Field(default=1, primary_key=True)
    observed_at: datetime = Field(sa_type=UTCDateTime)
    # None for a bundled snapshot, zero for a live read by an older build
    # that did not record Statsig's publication time, otherwise Unix milliseconds.
    publication_time: int | None = Field(default=None, sa_type=sa.BigInteger)
    # Older parsers discarded image prices. Set once the same or a newer publication is read in full.
    image_rates_loaded: bool = Field(default=False, sa_column_kwargs={"server_default": "0"})
    active_price_ids: list[int] = Field(sa_column=sa.Column(JSON_DOCUMENT, nullable=False))
    accepted_aliases: dict[str, list[str]] = Field(
        default_factory=dict, sa_column=sa.Column(JSON_DOCUMENT, nullable=False, server_default=sa.text("'{}'")),
    )


class FactoryWorkItemRow(FactoryModel, table=True):
    """One user's work. Its ID, the primary key, is a random UUID version 4 in
    canonical lowercase form, and people read its first 8 hex characters."""

    __tablename__ = "factory_work_items"
    __table_args__ = (sa.Index(
        "ix_factory_work_items_pending_lifecycle", "owner_user_id",
        sqlite_where=sa.text("merge_check_due IS 1 OR (cleanup_consent IS NOT NULL AND pending_close IS NULL)"), postgresql_where=sa.text("merge_check_due IS TRUE OR (cleanup_consent IS NOT NULL AND pending_close IS NULL)"),
    ),)

    id: str = Field(default_factory=new_work_item_id, primary_key=True)
    owner_user_id: str
    project_id: str = Field(index=True)
    title: str
    item_type: str
    state: str
    flow_step: str | None
    agent_step: str | None
    work_kind: str | None
    mode: str
    priority: int
    due: date | None
    branch: str | None
    notes_page_id: str | None
    parts_requested: int | None
    combined_into: str | None
    closed_reason: str | None
    pending_close: str | None = None
    last_merge_prs: list[list[Any]] | None = Field(default=None, sa_column=sa.Column(NULLABLE_JSON_DOCUMENT))
    merge_check_due: bool = Field(default=False, sa_column_kwargs={"server_default": "0"})
    # Local Git grants and the previous state of a grouped Drop survive a restart.
    cleanup_consent: dict[str, Any] | None = Field(default=None, sa_column=sa.Column(NULLABLE_JSON_DOCUMENT))
    # Identify the selection that last closed this row to resume an interrupted grouped commit.
    lifecycle_receipt: dict[str, Any] | None = Field(default=None, sa_column=sa.Column(NULLABLE_JSON_DOCUMENT))
    dropped_from: str | None = None
    undo_token: str | None = Field(default=None, index=True)
    snoozed_until: datetime | None = Field(sa_type=UTCDateTime)
    created_at: datetime = Field(sa_type=UTCDateTime)
    updated_at: datetime = Field(sa_type=UTCDateTime)
    sources: list[dict[str, Any]] = Field(sa_type=JSON_DOCUMENT)
    origin: dict[str, Any] | None = Field(sa_type=JSON_DOCUMENT)
    parts: list[dict[str, Any]] = Field(sa_type=JSON_DOCUMENT)
    prs: list[dict[str, Any]] = Field(sa_type=JSON_DOCUMENT)
    combined_from: list[str] = Field(sa_type=JSON_DOCUMENT)
    #: Who the title came from (``work_items.TitleFrom``), which decides what may replace it. A row from before the
    #: column reads ``person``, so nothing renames it.
    title_from: str = Field(default="person", sa_column_kwargs={"server_default": "person"})
    # The first start fixes only a user-picked kind. Start work picks an unpicked one with its sign-off, and that
    # pick stays open to the user's Change until the agent after Start work starts.
    work_kind_fixed: bool = False
    first_session_id: str | None = None
    first_launch_id: str | None = None
    #: The cost line key a work item with no session record uses. The UUID
    #: revision sets it for work items made before it, from their old ID, so
    #: their lines keep one key; it is null for later work items.
    line_key: str | None = None


class FactoryLifecycleOperation(FactoryModel, table=True):
    """A consumed window request ID. Undo invalidates replay without erasing its identity."""

    __tablename__ = "factory_lifecycle_operations"

    owner_user_id: str = Field(primary_key=True)
    operation_id: str = Field(primary_key=True)
    selection: str
    kind: str


class FactoryWorkItemMember(FactoryModel, table=True):
    """One item per session; the primary key orders joins within each item."""

    __tablename__ = "factory_work_item_members"

    id: int | None = Field(default=None, primary_key=True)
    work_item_id: str = Field(foreign_key="factory_work_items.id", ondelete="CASCADE", index=True)
    session_id: str = Field(unique=True)
    #: Display wording for this writer's plan, kept apart from its numeric measurements.
    estimate_text: str | None = None


class FactoryWorkItemCommentRow(FactoryModel, table=True):
    """One comment the person left on a work item, kept in order of writing."""

    __tablename__ = "factory_work_item_comments"
    __table_args__ = (
        sa.CheckConstraint("length(body) BETWEEN 1 AND 10000", name="ck_factory_work_item_comment_body"),
        sa.Index("ix_factory_work_item_comments_item", "work_item_id", "owner_user_id", "created_at"),
    )

    id: str = Field(primary_key=True)
    owner_user_id: str
    work_item_id: str = Field(foreign_key="factory_work_items.id", ondelete="CASCADE")
    body: str
    created_at: datetime = Field(sa_type=UTCDateTime)


class FactoryCoordinatorSuggestionRow(FactoryModel, table=True):
    """The project coordinator's newest suggestion for a work item or a to-do: a kind of work, a model and a depth,
    each None where it equals the kind's row, with its reason. A newer suggestion replaces the row, and the row goes
    with its work item by its foreign key (``cowork.factory.coordinator_suggestions``)."""

    __tablename__ = "factory_coordinator_suggestions"
    __table_args__ = (
        sa.CheckConstraint("depth IS NULL OR depth IN ('lean', 'thorough')", name="ck_factory_coordinator_suggestion_depth"),
    )

    work_item_id: str = Field(foreign_key="factory_work_items.id", ondelete="CASCADE", primary_key=True)
    work_kind: str | None = None
    model: str | None = None
    depth: str | None = None
    reason: str
    #: The resource ids of the repositories the coordinator picked for the work item, in its order; None for no pick.
    repositories: list[str] | None = Field(default=None, sa_column=sa.Column(NULLABLE_JSON_DOCUMENT))
    #: What the pick came from (``RepositoriesFrom``); None with no pick.
    repositories_from: str | None = None
    #: What the coordinator noted for the work item's Plan, in Markdown; None for no notes.
    notes: str | None = None
    #: The coordinator session that stored it.
    session_id: str
    stored_at: datetime = Field(sa_type=UTCDateTime)


class FactoryWorkItemRepositoryRow(FactoryModel, table=True):
    """An ordered snapshot of a Project repository as selected on this work item."""

    __tablename__ = "factory_work_item_repositories"
    __table_args__ = (
        sa.UniqueConstraint("work_item_id", "resource_id"),
        sa.Index("ix_factory_work_item_repositories_repo", sa.column("repo").collate("NOCASE")).ddl_if(dialect="sqlite"),
        sa.Index("ix_factory_work_item_repositories_repo", sa.func.lower(sa.column("repo"))).ddl_if(dialect="postgresql"),
    )

    work_item_id: str = Field(foreign_key="factory_work_items.id", ondelete="CASCADE", primary_key=True)
    position: int = Field(primary_key=True)
    resource_id: str
    repo: str
    base_branch: str
    branch_created_at: datetime | None = Field(default=None, sa_type=UTCDateTime)
    branch_checkout: str | None = None
    branch_generation: str | None = None
    retired_tip: str | None = None
    retired_remote_tip: str | None = None
    retired_remote: str | None = None
    branch_ownership_intervals: dict[str, list[list[str | None]]] | None = Field(default=None, sa_column=sa.Column(NULLABLE_JSON_DOCUMENT))
    branch_retired_at: datetime | None = Field(default=None, sa_type=UTCDateTime)
    #: The facts tier the repository named when the work item selected it (``WorkItemRepository.tier_key``).
    tier_key: str | None = None


class FactoryPullRequestRow(FactoryModel, table=True):
    """One observed PR per store owner and GitHub identity, tied to its first link."""

    __tablename__ = "factory_pull_requests"
    __table_args__ = (
        sa.Index("ix_factory_pull_requests_item", "work_item_id"),
        # PostgreSQL has no NOCASE: the key's case-insensitive uniqueness is this index there.
        sa.Index(
            "ux_factory_pull_requests_repo_folded", "owner_user_id", "origin", sa.func.lower(sa.column("repo")), "number",
            unique=True,
        ).ddl_if(dialect="postgresql"),
    )

    owner_user_id: str = Field(primary_key=True)
    origin: str = Field(primary_key=True)
    repo: str = Field(sa_column=sa.Column(sa.String().with_variant(sa.String(collation="NOCASE"), "sqlite"), primary_key=True))
    number: int = Field(primary_key=True)
    work_item_id: str = Field(foreign_key="factory_work_items.id", ondelete="CASCADE")
    session_id: str
    state: str
    superseded_by: dict[str, Any] | None = Field(default=None, sa_column=sa.Column(NULLABLE_JSON_DOCUMENT))
    opened_at: datetime = Field(sa_type=UTCDateTime)
    updated_at: datetime = Field(sa_type=UTCDateTime)
    merged_at: datetime | None = Field(default=None, sa_type=UTCDateTime)
    closed_at: datetime | None = Field(default=None, sa_type=UTCDateTime)
    head_sha: str
    ci: str | None = None
    ci_updated_at: datetime | None = Field(default=None, sa_type=UTCDateTime)
    failing_checks: list[str] = Field(sa_column=sa.Column(JSON_DOCUMENT, nullable=False))


#: What a session's working folder is: a linked worktree, the Project's own
#: folder, or an empty folder Cowork made for the session.
WorktreeKind = Literal["worktree", "project_folder", "private_folder"]


class FactoryWorktreePorts(FactoryModel, table=True):
    """A Code task's ports, or a Factory opening's ports before and after its writer starts."""

    __tablename__ = "factory_worktree_ports"

    key: str = Field(primary_key=True)
    ask_id: str | None = None
    opened_seq: int | None = None
    session_id: str | None = Field(default=None, unique=True)
    ports: dict[str, int] = Field(sa_type=JSON_DOCUMENT)


class FactoryWorktree(FactoryModel, table=True):
    """One working folder a session got from the worktree routes.

    A ``worktree`` row is a linked Git worktree of ``source_path``, detached at
    ``commit`` for a reader or held on its recorded Factory branch for a
    writer. Its session key identifies the physical branch folder in that case.
    A ``private_folder`` row is an empty folder Cowork made for a
    session whose work item selects no repository. A ``project_folder`` row is
    one of the Project's own folders, a listed folder or a checkout with no
    remote named by ``resource_id``, or the Project's folder itself when
    ``resource_id`` is None. Cowork never removes one, so it has no
    ``public_id``. ``removed_at`` marks a removed folder; the row keeps its path
    and commit, so a restore brings it back where it was. ``prepared_at`` marks
    the end of the folder's ``.worktreeinclude`` copy and setup, and ``setup``
    holds that call's setup result as JSON. A coordinator works on no work
    item, so its rows name its ``project_id`` instead of a ``work_item_id``.
    """

    __tablename__ = "factory_worktrees"
    __table_args__ = (
        sa.UniqueConstraint("session_id", "position"),
        sa.CheckConstraint("(work_item_id IS NULL) <> (project_id IS NULL)", name="ck_factory_worktrees_owner"),
        {"sqlite_autoincrement": True},
    )

    id: int | None = Field(default=None, primary_key=True)
    #: ``wt_`` and a random hex, the ID the routes answer. Each organization
    #: store numbers ``id`` from 1, so ``id`` never leaves the store.
    public_id: str | None = Field(default=None, unique=True)
    owner_user_id: str
    session_id: str
    work_item_id: str | None = Field(
        default=None, foreign_key="factory_work_items.id", ondelete="CASCADE", index=True,
    )
    #: The Cowork project of a coordinator's folder; None for a work item's.
    project_id: str | None = None
    position: int
    kind: WorktreeKind = Field(sa_type=sa.String)  # type: ignore[call-overload]
    resource_id: str | None
    source_path: str | None
    path: str
    #: Older rows use the original Factory manager root under Cowork home.
    root_path: str | None = None
    commit: str | None
    base_branch: str | None = None
    created_at: datetime = Field(sa_type=UTCDateTime)  # type: ignore[call-overload]
    removed_at: datetime | None = Field(default=None, sa_type=UTCDateTime)  # type: ignore[call-overload]
    prepared_at: datetime | None = Field(default=None, sa_type=UTCDateTime)  # type: ignore[call-overload]
    setup: str | None = Field(default=None, sa_type=sa.Text)  # type: ignore[call-overload]


class FactoryBranchWorktree(FactoryModel, table=True):
    """A physical folder outlives the session that currently holds it."""

    __tablename__ = "factory_branch_worktrees"
    __table_args__ = (sa.UniqueConstraint("work_item_id", "resource_id", "branch"),)

    worktree_id: int = Field(primary_key=True, foreign_key="factory_worktrees.id", ondelete="CASCADE")
    work_item_id: str = Field(foreign_key="factory_work_items.id", ondelete="CASCADE")
    resource_id: str
    branch: str
    holder_session_id: str | None = None
    branch_generation: str | None = None
    branch_retired_at: datetime | None = Field(default=None, sa_type=UTCDateTime)


class FactoryBranchLease(FactoryModel, table=True):
    """The repositories a session prepared and their original takeover times."""

    __tablename__ = "factory_branch_leases"

    session_id: str = Field(primary_key=True)
    worktree_id: int = Field(primary_key=True, foreign_key="factory_branch_worktrees.worktree_id", ondelete="CASCADE")
    ask_id: str
    opened_seq: int
    position: int
    acquired_at: datetime = Field(sa_type=UTCDateTime)
    confirmed: bool = False


class FactoryBranchVolume(FactoryModel, table=True):
    """The cloud volume that holds every repository of one work item's branch, and the agent that has it
    (``cowork.factory.branch_volumes``). Only org mode writes one.

    It has no foreign key to its work item. A cascade would delete the only record of a volume that still exists, so
    nothing would ever delete the volume.
    """

    __tablename__ = "factory_branch_volumes"
    __table_args__ = (
        sa.UniqueConstraint("work_item_id", "branch", "generation"),
        sa.Index("ux_factory_branch_volumes_kept", "work_item_id", "branch", unique=True,
                 sqlite_where=sa.text("state = 'kept'"), postgresql_where=sa.text("state = 'kept'")),
        sa.CheckConstraint("state IN ('kept', 'deleting', 'deleted')", name="ck_factory_branch_volume_state"),
        sa.CheckConstraint(
            "(handoff_phase IS NULL AND handoff_started_at IS NULL) OR "
            "(handoff_phase IS NOT NULL AND handoff_phase IN ('stopping', 'starting') AND handoff_started_at IS NOT NULL)",
            name="ck_factory_branch_volume_handoff",
        ),
    )

    #: A UUID, which names the queue of the volume's delete jobs.
    id: str = Field(primary_key=True)
    #: The work item's author. Only this person's agents mount the volume.
    owner_user_id: str
    project_id: str
    work_item_id: str
    branch: str
    #: Counts up from 1 for one branch. It is part of ``name``, so a late delete never hits a newer volume.
    generation: int
    #: The volume's name (``branch_volumes.volume_name``), made once and never computed again.
    name: str
    #: Moves one way: ``kept``, ``deleting``, ``deleted``.
    state: str
    #: When a pod first started on the volume. Until then a start may create the volume.
    first_started_at: datetime | None = Field(default=None, sa_type=UTCDateTime)
    #: The zone the volume's disk is in, when the first start said so.
    zone: str | None = None
    #: The ids of the last pod that may mount the volume. A stop needs exactly these.
    holder_agent_id: str | None = None
    holder_organization_id: str | None = None
    holder_user_id: str | None = None
    holder_project_id: str | None = None
    #: The ids of the pod that waits for the holder's to stop.
    incoming_agent_id: str | None = None
    incoming_organization_id: str | None = None
    incoming_user_id: str | None = None
    incoming_project_id: str | None = None
    #: ``stopping`` while the holder's pod stops, then ``starting`` while the new holder's starts.
    handoff_phase: str | None = None
    #: When ``handoff_phase`` began, so a hand-off whose server died can be found.
    handoff_started_at: datetime | None = Field(default=None, sa_type=UTCDateTime)
    #: When a closed work item's volume may go.
    delete_after: datetime | None = Field(default=None, sa_type=UTCDateTime)
    created_at: datetime = Field(sa_type=UTCDateTime)
    updated_at: datetime = Field(sa_type=UTCDateTime)


class FactoryWorkItemPrompt(FactoryModel, table=True):
    """The original prompt saved by a launch, with one receipt per member and launch."""

    __tablename__ = "factory_work_item_prompts"
    __table_args__ = (sa.UniqueConstraint("member_id", "launch_id"),)

    id: int | None = Field(default=None, primary_key=True)
    member_id: int = Field(foreign_key="factory_work_item_members.id", ondelete="CASCADE")
    launch_id: str
    text: str = Field(sa_type=sa.Text)
    saved_at: datetime = Field(sa_type=UTCDateTime)


class LibraryViewRow(FactoryModel, table=True):
    __tablename__ = "factory_library_views"

    owner_user_id: str = Field(primary_key=True)
    unread_only: bool
    kind_tab: str


class LibraryWorkItemFilterRow(FactoryModel, table=True):
    __tablename__ = "factory_library_work_item_filters"

    owner_user_id: str = Field(primary_key=True)
    project_id: str = Field(primary_key=True)
    work_item_id: str


class AgentsViewRow(FactoryModel, table=True):
    """The owner's saved Agents list filters and cost toggle; None shows all."""

    __tablename__ = "factory_agents_views"

    owner_user_id: str = Field(primary_key=True)
    work_item_id: str | None = None
    harness: str | None = None
    show_cost: bool


class FactorySessionRecordRow(FactoryModel, table=True):
    """One agent Factory started: its harness, its start, its counts and its
    outcome, as ``cowork.factory.records.SessionRecord`` reads it. It holds
    no message text."""

    __tablename__ = "factory_session_records"
    # The Keep for sweep reads one user's records by their last activity.
    __table_args__ = (sa.Index("ix_factory_session_records_user_activity", "user_id", "last_activity_at"),)

    verified_launch_item: bool = Field(default=False, sa_column_kwargs={"server_default": "0"})
    anton_mindshub_used: bool = Field(default=False, sa_column_kwargs={"server_default": "0"})
    anton_partial_history: bool = Field(default=False, sa_column_kwargs={"server_default": "0"})
    anton_uncorrelated_dispatch: bool = Field(default=False, sa_column_kwargs={"server_default": "0"})
    # A live Anton chat retains its gateway ID when its Factory records are deleted.
    anton_usage_after: datetime | None = Field(default=None, sa_type=UTCDateTime)
    session_id: str = Field(primary_key=True)
    schema_version: int
    record_version: int
    started_by: str
    #: The Library page a ``library_update`` agent may update; NULL for every other agent.
    update_page_id: str | None = None
    user_id: str
    project_id: str
    work_item_id: str | None = Field(default=None, index=True)
    flow_agent: str
    work_kind: str | None = None
    flow_step: str | None = None
    agent_step: str | None = None
    source_ref: dict[str, Any] | None = Field(default=None, sa_column=sa.Column(NULLABLE_JSON_DOCUMENT))
    repo: str | None = None
    branch: str | None = None
    #: NULL predates confirmations. An empty list means no branch worktree was confirmed.
    confirmed_worktrees: list[dict[str, Any]] | None = Field(default=None, sa_column=sa.Column(NULLABLE_JSON_DOCUMENT))
    prs: list[dict[str, Any]] = Field(sa_column=sa.Column(JSON_DOCUMENT, nullable=False))
    attempt: int
    redo_of: str | None = None
    continues: str | None = None
    #: The agent a sub-session was started from; NULL for every other agent.
    parent_session_id: str | None = None
    launch: dict[str, Any] = Field(sa_column=sa.Column(JSON_DOCUMENT, nullable=False))
    agent: str
    harness_version: str | None = None
    models: list[dict[str, Any]] = Field(sa_column=sa.Column(JSON_DOCUMENT, nullable=False))
    working_seconds: float
    elapsed_seconds: float
    #: Micro-USD.
    usd_list: int | None = Field(default=None, sa_type=sa.BigInteger)  # type: ignore[call-overload]
    usd_unpriced_requests: int
    interventions: dict[str, int] = Field(sa_column=sa.Column(JSON_DOCUMENT, nullable=False))
    outcome: str
    outcome_source: str
    finished_at: datetime | None = Field(default=None, sa_type=UTCDateTime)
    findings: dict[str, Any] | None = Field(default=None, sa_column=sa.Column(NULLABLE_JSON_DOCUMENT))
    started_at: datetime = Field(sa_type=UTCDateTime)  # type: ignore[call-overload]
    ended_at: datetime | None = Field(default=None, sa_type=UTCDateTime)  # type: ignore[call-overload]
    last_activity_at: datetime = Field(sa_type=UTCDateTime)  # type: ignore[call-overload]


class FactoryConversationRecordRow(FactoryModel, table=True):
    """One conversation inside a session record: the harness's own session,
    which a ``/clear``, ``/resume`` or ``/branch`` replaces."""

    __tablename__ = "factory_conversation_records"

    session_id: str = Field(
        primary_key=True, foreign_key="factory_session_records.session_id", ondelete="CASCADE",
    )
    index: int = Field(primary_key=True)
    schema_version: int
    record_version: int
    harness_session_id: str | None = None
    opened_by: str
    previous_index: int | None = None
    started_at: datetime = Field(sa_type=UTCDateTime)  # type: ignore[call-overload]
    ended_at: datetime | None = Field(default=None, sa_type=UTCDateTime)  # type: ignore[call-overload]
    turns: int
    #: Micro-USD.
    usd_list: int | None = Field(default=None, sa_type=sa.BigInteger)  # type: ignore[call-overload]
    input_tokens: int
    usd_priced: int = Field(default=0, sa_type=sa.BigInteger, sa_column_kwargs={"server_default": "0"})
    unpriced_requests: int = Field(default=0, sa_column_kwargs={"server_default": "0"})
    unattributed_requests: int = Field(default=0, sa_column_kwargs={"server_default": "0"})
    has_codex_measurements: bool = Field(default=False, sa_column_kwargs={"server_default": "0"})
    # A native thread observed only through usage has no authority to switch the active tab.
    codex_usage_only: bool = Field(default=False, sa_column_kwargs={"server_default": "0"})


class FactoryAntonGatewayDispatch(FactoryModel, table=True):
    """A trace ID the SDK minted for a paid dispatch in the retained generation of a chat."""

    __tablename__ = "factory_anton_gateway_dispatches"
    session_id: str = Field(primary_key=True, foreign_key="factory_session_records.session_id", ondelete="CASCADE")
    trace_id: str = Field(primary_key=True)


class MeasurementClock(FactoryModel, table=True):
    """The cursor of a turn, retained after close for late model telemetry."""

    __tablename__ = "factory_turn_clocks"
    __table_args__ = (
        sa.Index("ix_factory_turn_clocks_open", "session_id", "ended_at", "turn_index"),
        sa.Index("ix_factory_turn_clocks_time", "session_id", "began_at"),
    )

    session_id: str = Field(primary_key=True, foreign_key="factory_session_records.session_id", ondelete="CASCADE")
    turn_index: int = Field(primary_key=True)
    conversation_index: int
    harness_session_id: str | None = None
    opened_by: str
    source: str
    began_at: datetime = Field(sa_type=UTCDateTime)
    observed_at: datetime = Field(sa_type=UTCDateTime)
    ended_at: datetime | None = Field(default=None, sa_type=UTCDateTime)
    working: float = 0
    waiting: float = 0
    idle: float = 0
    open_asks: list[str] = Field(default_factory=list, sa_type=JSON_DOCUMENT)
    compactions: dict[str, int] = Field(default_factory=dict, sa_type=JSON_DOCUMENT)
    background_after_end: bool = False


class PendingClaudeObservation(FactoryModel, table=True):
    """Allowlisted telemetry whose turn boundary has not arrived yet."""

    __tablename__ = "factory_pending_claude_observations"
    __table_args__ = (
        sa.Index("ix_factory_claude_pending_prompt", "session_id", "prompt_id"),
        sa.Index("ix_factory_claude_pending_time", "session_id", "at"),
        sa.Index("ix_factory_claude_pending_replay", "replay_at", sqlite_where=sa.text("replay_at IS NOT NULL"), postgresql_where=sa.text("replay_at IS NOT NULL")),
        sa.Index("ix_factory_claude_pending_expiry", "expires_at", sqlite_where=sa.text("expires_at IS NOT NULL"), postgresql_where=sa.text("expires_at IS NOT NULL")),
    )

    session_id: str = Field(primary_key=True, foreign_key="factory_session_records.session_id", ondelete="CASCADE")
    launch_seq: int = Field(primary_key=True)
    digest: str = Field(primary_key=True, max_length=64)
    prompt_id: str | None = None
    at: datetime = Field(sa_type=UTCDateTime)
    observation: dict[str, Any] = Field(sa_type=JSON_DOCUMENT)
    replay_at: datetime | None = Field(default=None, sa_type=UTCDateTime)
    expires_at: datetime | None = Field(default=None, sa_type=UTCDateTime)


class ClaudeManagedSettings(FactoryModel, table=True):
    """The most recent allowlisted switches reported by each Claude launch, and the managed sources they came from."""

    __tablename__ = "factory_claude_managed_settings"
    __table_args__ = (sa.Index("ix_factory_claude_settings_receipt_order", "receipt_order", unique=True),)

    session_id: str = Field(primary_key=True, foreign_key="factory_session_records.session_id", ondelete="CASCADE")
    launch_seq: int = Field(primary_key=True)
    at: datetime = Field(sa_type=UTCDateTime)
    settings: dict[str, JsonValue] = Field(sa_type=JSON_DOCUMENT)
    event_sequence: int | None = None
    settings_truncated: bool = Field(default=False, sa_column_kwargs={"server_default": "0"})
    # Older snapshots have a Claude timestamp but no record of their arrival order.
    receipt_order: int | None = None


class ClaudeHookPolicy(FactoryModel, table=True):
    """Effective managed-hook cause at a Claude timestamp. Other settings stay in the latest snapshot."""

    __tablename__ = "factory_claude_hook_policies"

    session_id: str = Field(primary_key=True, foreign_key="factory_session_records.session_id", ondelete="CASCADE")
    launch_seq: int = Field(primary_key=True)
    at: datetime = Field(primary_key=True, sa_type=UTCDateTime)
    event_sequence: int
    cause: str | None = None


class ClaudeHookWindow(FactoryModel, table=True):
    """A launch interval followed by polling, ending just before its first accepted hook or process boundary."""

    __tablename__ = "factory_claude_hook_windows"

    session_id: str = Field(primary_key=True, foreign_key="factory_session_rows.session_id", ondelete="CASCADE")
    launch_seq: int = Field(primary_key=True)
    began_at: datetime = Field(primary_key=True, sa_type=UTCDateTime)
    ended_at: datetime | None = Field(default=None, sa_type=UTCDateTime)


class ClaudeToolReceipt(FactoryModel, table=True):
    """Private replay identity for a journaled telemetry tool event."""

    __tablename__ = "factory_claude_tool_receipts"

    session_id: str = Field(primary_key=True, foreign_key="factory_session_records.session_id", ondelete="CASCADE")
    receipt_key: str = Field(primary_key=True)
    event_seq: int = Field(foreign_key="factory_events.seq", ondelete="CASCADE")


class ClaudeUnkeyedToolCount(FactoryModel, table=True):
    """Counts used to reconcile anonymous telemetry with hooks still lacking a keyed telemetry match."""

    __tablename__ = "factory_claude_unkeyed_tool_counts"

    session_id: str = Field(primary_key=True, foreign_key="factory_session_records.session_id", ondelete="CASCADE")
    turn_index: int = Field(primary_key=True)
    name: str = Field(primary_key=True)
    hooks: int = 0
    hook_failures: int = 0
    reports: int = 0
    report_failures: int = 0



class FactoryCodexTelemetryGap(FactoryModel, table=True):
    """The first outstanding deadline for a Codex tab, or its visible warning after expiry."""

    __tablename__ = "factory_codex_telemetry_gaps"
    __table_args__ = (
        sa.Index("ix_factory_codex_gap_due", "due_at", sqlite_where=sa.text("fired = 0"), postgresql_where=sa.text("fired IS FALSE")),
    )

    session_id: str = Field(primary_key=True, foreign_key="factory_session_records.session_id", ondelete="CASCADE")
    launch_seq: int
    #: When the launch's first request with no telemetry runs out of time. It stays once the timer fires, as the
    #: moment the warning began, so a read at an earlier moment (``codex_health.gap_expired``) finds no warning.
    due_at: datetime = Field(sa_type=UTCDateTime)
    #: Whether the timer fired. A healthy match removes the row.
    fired: bool = Field(default=False, sa_column_kwargs={"server_default": sa.false()})


class FactoryCodexObservation(FactoryModel, table=True):
    """A private, replayable projection of one Codex measurement, scoped to its authenticated launch."""

    __tablename__ = "factory_codex_observations"
    __table_args__ = (
        sa.Index("ix_factory_codex_pair", "session_id", "launch_seq", "thread_id", "counts_key",
                 "source", "matched", "at"),
        sa.Index("ix_factory_codex_due", "due_at", sqlite_where=sa.text("due_at IS NOT NULL"), postgresql_where=sa.text("due_at IS NOT NULL")),
    )

    session_id: str = Field(primary_key=True, foreign_key="factory_session_records.session_id", ondelete="CASCADE")
    launch_seq: int = Field(primary_key=True)
    observation_id: str = Field(primary_key=True)
    source: str
    thread_id: str
    counts_key: str | None = None
    at: datetime = Field(sa_type=UTCDateTime)
    # Earliest possible completion of a model hook with a proven turn or request-start boundary in that turn.
    match_from: datetime | None = Field(default=None, sa_type=UTCDateTime)
    due_at: datetime | None = Field(default=None, sa_type=UTCDateTime)
    matched: bool = False
    payload: dict[str, Any] = Field(sa_type=JSON_DOCUMENT)


class PendingMeasurement(FactoryModel, table=True):
    """A received call awaiting the next start from its agent or its turn deadline."""

    __tablename__ = "factory_pending_requests"
    __table_args__ = (
        sa.Index("ix_factory_pending_agent", "session_id", "agent_key", "priority", "began_at",
                 sqlite_where=sa.text("claim_until IS NULL"), postgresql_where=sa.text("claim_until IS NULL")),
        sa.Index("ix_factory_pending_turn", "session_id", "turn_index", "began_at"),
        sa.Index("ix_factory_pending_deadline", "due_at", "priority", "began_at"),
        sa.Index("ix_factory_pending_turn_priority", "session_id", "turn_index", "priority", "began_at"),
        sa.Index("ux_factory_pending_event", "session_id", "source", "source_event_id", unique=True),
    )

    session_id: str = Field(primary_key=True, foreign_key="factory_session_records.session_id", ondelete="CASCADE")
    request_id: str = Field(primary_key=True)
    attempt_key: int = Field(primary_key=True)
    turn_index: int
    agent_key: str
    source: str
    source_event_id: str | None = None
    began_at: datetime = Field(sa_type=UTCDateTime)
    due_at: datetime | None = Field(default=None, sa_type=UTCDateTime)
    priority: int = Field(default=0, sa_column_kwargs={"server_default": "0"})
    retry_at: datetime | None = Field(default=None, sa_type=UTCDateTime)
    claim_until: datetime | None = Field(default=None, sa_type=UTCDateTime)
    reserved_seconds: float | None = None
    payload: dict[str, Any] = Field(sa_type=JSON_DOCUMENT)


class FactoryInboxReadState(FactoryModel, table=True):
    """One user's read state for one Inbox entry, a work item: whether it is New, and its one line.

    ``cowork.factory.inbox_new`` marks an entry when an event on its list
    changes what the user must do or know, and the window's open moves
    ``last_read_seq`` past the mark. The entry is New while ``marked_seq`` is
    above ``last_read_seq``.
    """

    __tablename__ = "factory_inbox_read_state"

    user_id: str = Field(primary_key=True)
    #: The work item's ID; the coordinator's own cards keep no read state.
    entry_key: str = Field(primary_key=True, foreign_key="factory_work_items.id", ondelete="CASCADE")
    #: The stream seq through which the user last opened the entry.
    last_read_seq: int = 0
    #: The seq of the newest event that marked the entry New; it also orders In progress.
    marked_seq: int = 0
    #: The New line's code, such as ``ask.permission.command``, which the window renders with its values.
    unread_reason: str | None = None
    #: The New line's values, such as the agent and the command (``inbox_new.NewLineParams``).
    unread_params: dict[str, Any] | None = Field(default=None, sa_column=sa.Column(NULLABLE_JSON_DOCUMENT))


class FactoryMindshubRead(FactoryModel, table=True):
    """When an agent's MindsHub total is next read, and what its last read covered.

    ``cowork.factory.mindshub_reads`` marks a session due at each of its
    triggers, and its worker clears the mark once a read completes. The row
    outlives a sidecar restart, so a read that was due when Cowork quit still
    runs at the next start.
    """

    __tablename__ = "factory_mindshub_reads"
    __table_args__ = (sa.Index("ix_factory_mindshub_reads_due", "due_at", sqlite_where=sa.text("due_at IS NOT NULL"), postgresql_where=sa.text("due_at IS NOT NULL")),)

    session_id: str = Field(primary_key=True, foreign_key="factory_session_records.session_id", ondelete="CASCADE")
    #: The first authenticated Claude Messages request through the local proxy pins its billing identity.
    claude_proxy_launch_seq: int | None = None
    claude_proxy_account: str | None = None
    claude_proxy_org: str | None = None
    claude_proxy_origin: str | None = None
    #: Saved keys may bill a different organization than the sign-in. Turn keys rotate, so keep no digest for them.
    claude_proxy_key_digest: str | None = None
    #: Gateway session for the active payer. A records deletion reserves a fresh ID for the next call.
    claude_usage_id: str | None = None
    #: When the next read may run; NULL while no read waits.
    due_at: datetime | None = Field(default=None, sa_type=UTCDateTime)
    #: Grows with each mark, so a read that a later mark overtook stores nothing
    #: and leaves the session due. A records delete that reseeds the session
    #: record numbers its new row past the deleted one, so no number repeats
    #: across it (``cowork.factory.mindshub_reads.number_past_deleted_mark``).
    mark_seq: int = 0
    #: Tries since the last mark: failed reads, reads that left requests
    #: unpriced, and reads that kept a priced total.
    attempts: int = 0
    #: The session record's ``last_activity_at`` as the last completed read saw
    #: it; NULL before the first, and after a failed read runs out of tries.
    read_activity_at: datetime | None = Field(default=None, sa_type=UTCDateTime)


class FactoryClaudeUsagePeriod(FactoryModel, table=True):
    """Usage for one payer within the lifetime of the retained records."""

    __tablename__ = "factory_claude_usage_periods"
    gateway_id: str = Field(primary_key=True)
    session_id: str = Field(index=True, foreign_key="factory_session_records.session_id", ondelete="CASCADE")
    account: str
    org: str
    origin: str
    key_digest: str | None = None
    legacy_digest: bool = False
    #: Both flags false marks an unmeasurable pre-upgrade lifetime that crosses a records delete.
    needs_read: bool = True
    covered: bool = False
    exhausted_seq: int | None = None
    usd_micros: int | None = None
    unpriced_requests: int | None = None
    truncated: bool | None = None


class UnclaimedWork(FactoryModel, table=True):
    """Unassigned wall-clock intervals, including the waits and idle gaps a request cannot claim."""

    __tablename__ = "factory_unclaimed_work"
    __table_args__ = (
        sa.Index("ix_factory_unclaimed_end", "session_id", "turn_index", "ended_at"),
        sa.Index("ix_factory_unclaimed_idle_expiry", "idle_expires_at", sqlite_where=sa.text("idle_expires_at IS NOT NULL"), postgresql_where=sa.text("idle_expires_at IS NOT NULL")),
    )

    session_id: str = Field(primary_key=True, foreign_key="factory_session_records.session_id", ondelete="CASCADE")
    turn_index: int = Field(primary_key=True)
    began_at: datetime = Field(primary_key=True, sa_type=UTCDateTime)
    ended_at: datetime = Field(sa_type=UTCDateTime)
    idle: bool = False
    waiting: bool = False
    claimed: bool = Field(default=False, sa_column_kwargs={"server_default": "0"})
    idle_expires_at: datetime | None = Field(default=None, sa_type=UTCDateTime)


class MeasurementAskWindow(FactoryModel, table=True):
    """Blocking asks may open and resolve in either delivery order."""

    __tablename__ = "factory_measurement_ask_windows"
    __table_args__ = (sa.Index("ix_factory_measurement_asks_resolved", "session_id", "resolved_at"),)

    session_id: str = Field(primary_key=True, foreign_key="factory_session_records.session_id", ondelete="CASCADE")
    ask_id: str = Field(primary_key=True)
    began_at: datetime | None = Field(default=None, sa_type=UTCDateTime)
    resolved_at: datetime | None = Field(default=None, sa_type=UTCDateTime)


class MeasurementGap(FactoryModel, table=True):
    """A source's reported loss interval, used when a turn closes across it."""

    __tablename__ = "factory_measurement_gaps"
    __table_args__ = (sa.Index("ix_factory_measurement_gaps_end", "session_id", "ended_at"),)

    session_id: str = Field(primary_key=True, foreign_key="factory_session_records.session_id", ondelete="CASCADE")
    began_at: datetime = Field(primary_key=True, sa_type=UTCDateTime)
    ended_at: datetime = Field(sa_type=UTCDateTime)


class FactoryInterventionRecordRow(FactoryModel, table=True):
    """One thing a person, a coordinator or Auto did to a running session,
    inserted once."""

    __tablename__ = "factory_intervention_records"
    __table_args__ = ({"sqlite_autoincrement": True},)

    id: int | None = Field(default=None, primary_key=True)
    session_id: str = Field(foreign_key="factory_session_records.session_id", ondelete="CASCADE", index=True)
    schema_version: int
    record_version: int
    conversation_index: int | None = None
    harness_session_id: str | None = None
    turn_index: int | None = None
    kind: str
    actor: str
    at: datetime = Field(sa_type=UTCDateTime)  # type: ignore[call-overload]
    waited_seconds: float | None = None
    ask_id: str | None = None
    source: str


class FactoryProjectLibraryFolder(FactoryModel, table=True):
    """The folder a Project names as its Library folder, such as a git
    repository of notes the user keeps. Each of the project's pages has its
    file at its own path in that folder (``cowork.factory.library.library_roots``).
    A project with no row keeps its pages in the store's Library folder."""

    __tablename__ = "factory_project_library_folders"

    project_id: UUID = Field(primary_key=True)
    owner_user_id: str
    #: The folder's absolute path.
    folder: str = Field(max_length=4096)
    saved_at: datetime = Field(sa_type=UTCDateTime)  # type: ignore[call-overload]
    #: When a listing last found the folder over a limit; None while under both.
    over_limit_at: datetime | None = Field(default=None, sa_type=UTCDateTime)  # type: ignore[call-overload]
    #: The limit that listing found the folder over, set and cleared with ``over_limit_at``.
    over_limit: LibraryFolderLimit | None = Field(default=None, sa_type=sa.String)  # type: ignore[call-overload]
    #: When a listing of the folder last ended.
    listed_at: datetime | None = Field(default=None, sa_type=UTCDateTime)  # type: ignore[call-overload]
    #: Whether the folder's volume opens a name in another case as the same
    #: file, as the Save found it (``cowork.factory.library_contracts.NameFolding``).
    #: No default, so a writer that never measured the volume fails rather than claim a rule.
    folds_case: bool
    #: Whether the folder's volume opens a name in NFC and in NFD as the same file, as the Save found it.
    folds_normalization: bool


#: Where a page's file came from. ``cowork``: Cowork wrote it. ``folder``: the
#: file is the person's, and Cowork never deletes or moves it: a listing found
#: it in the project's own Library folder
#: (``cowork.factory.library.list_folder_file_in_transaction``), or the
#: folder's Save found a file at the path of a page Cowork made before, which
#: it may have brought up to the page's head
#: (``cowork.factory.library.copy_pages_into_folder_in_transaction``).
PageFileOrigin = Literal["cowork", "folder"]


class LibraryPageRow(FactoryModel, table=True):
    __tablename__ = "library_pages"
    __table_args__ = (
        sa.Index("ix_library_project_updated", "owner_user_id", "project_id", "updated_at"),
        sa.Index("ix_library_writer_match", "writer_session_id", "project_id", "work_item_id", "title"),
        sa.Index("ix_library_work_item", "work_item_id"),
        sa.Index("ix_library_trashed", "trashed_at"),
        sa.Index("ix_library_reminder_due", sa.text("json_extract(remind_later, '$.until')"),
                 sqlite_where=sa.text("remind_later IS NOT NULL AND trashed_at IS NULL")).ddl_if(dialect="sqlite"),
        sa.Index("ix_library_reminder_due", sa.text("(remind_later ->> 'until')"),
                 postgresql_where=sa.text("remind_later IS NOT NULL AND trashed_at IS NULL")).ddl_if(dialect="postgresql"),
        # Not partial: an archived page keeps its key, so the file it leaves behind never lists again.
        sa.Index("ux_library_pages_project_path_key", "project_id", "path_key", unique=True),
    )

    page_id: str = Field(primary_key=True)
    owner_user_id: str
    project_id: str
    kind: str
    title: str
    #: The file's path in the project's Library folder, in the spelling the file has on disk.
    path: str
    #: ``path`` under the rule of the project's Library folder's volume
    #: (``cowork.factory.library_contracts.NameFolding.key``): where the
    #: volume folds normalization, each character composed in place with the
    #: one before it wherever Unicode 3.2 composes the two, so a name in NFC
    #: and in NFD share a key in any script; where it folds case, each ASCII
    #: letter and each Latin-1 letter from À to Þ, but ×, of that in
    #: lowercase. So two files never share a key. One file can answer to two
    #: keys, as on APFS to marks in another order, to Č and č, or to the
    #: Kelvin sign and K, so a rename between them outside Cowork lists the
    #: file again as a new page.
    path_key: str
    file_origin: PageFileOrigin = Field(  # type: ignore[call-overload]
        default="cowork", sa_type=sa.String, sa_column_kwargs={"server_default": "cowork"},
    )
    writer_session_id: str | None
    writer_flow_agent: str | None
    work_item_id: str | None
    head_version: int
    pending_version: int | None
    open_asks: int = 0
    asked: str | None = None
    read_at: datetime | None = Field(default=None, sa_type=UTCDateTime)
    remind_later: dict | None = Field(default=None, sa_type=NULLABLE_JSON_DOCUMENT)
    #: Identifies the last change even when two different actions chose the same time.
    reminder_action_id: str | None = None
    docs_artifact_id: str | None = None
    created_at: datetime = Field(sa_type=UTCDateTime)
    updated_at: datetime = Field(sa_type=UTCDateTime)
    #: When the user archived the page; None while it is listed.
    trashed_at: datetime | None = Field(default=None, sa_type=UTCDateTime)
    #: Where the delete moves the page's file while it checks it
    #: (``cowork.factory.library_purge``): the project's own Library folder
    #: the delete moves it in, absolute, as the project's folder row gave it.
    #: Set with ``set_aside_path`` in a write committed before the move and
    #: cleared with it in the write that settles the file, so a file left
    #: there always has a row that records it; None otherwise.
    set_aside_root: str | None = None
    #: The hidden file's path in ``set_aside_root``, ``/``-separated, ending
    #: in the hidden name; None with ``set_aside_root``.
    set_aside_path: str | None = None
    #: The page file's stamp, the watcher's ``FileStamp``
    #: (``cowork.factory.watch_inventory``), field by field: for a page whose
    #: text Cowork has read, the file as it was when a read proved it holds
    #: the head, byte for byte; for a page whose text Cowork hasn't read yet
    #: (``head_version`` 0), the file as its listing or the watcher last saw
    #: it. All seven are None while no stamp is kept, as after each new head.
    #: Only ``cowork.factory.library.store_file_stamp`` writes them. The
    #: device and inode are text, since a volume may number either past what
    #: a signed 64-bit column holds.
    file_device: str | None = None
    file_inode: str | None = None
    file_links: int | None = None
    file_mode: int | None = None
    file_size: int | None = Field(default=None, sa_type=sa.BigInteger)  # type: ignore[call-overload]
    file_mtime_ns: int | None = Field(default=None, sa_type=sa.BigInteger)  # type: ignore[call-overload]
    file_ctime_ns: int | None = Field(default=None, sa_type=sa.BigInteger)  # type: ignore[call-overload]


class LibraryUnlistedFile(FactoryModel, table=True):
    """A file in a project's own Library folder whose listed page was deleted.
    The file stays where it is, and the listing never lists it again."""

    __tablename__ = "library_unlisted_files"

    project_id: str = Field(primary_key=True)
    #: The key the page had: ``path`` under its Library folder's rule (``NameFolding.key``).
    path_key: str = Field(primary_key=True)
    path: str
    unlisted_at: datetime = Field(sa_type=UTCDateTime)  # type: ignore[call-overload]


class LibraryActionKey(FactoryModel, table=True):
    """A consumed request ID whose per-page Undo data has expired."""

    __tablename__ = "library_action_keys"

    owner_user_id: str = Field(primary_key=True)
    request_id: str = Field(primary_key=True)
    project_id: str


class LibraryActionReceipt(FactoryModel, table=True):
    """The committed selection and its Undo, scoped to the window's owner."""

    __tablename__ = "library_action_receipts"
    __table_args__ = (sa.Index("ix_library_action_created", "created_at"),)

    owner_user_id: str = Field(primary_key=True)
    request_id: str = Field(primary_key=True)
    project_id: str
    action: str
    fingerprint: str
    created_at: datetime = Field(sa_type=UTCDateTime)
    changes: list[dict] = Field(sa_type=JSON_DOCUMENT)
    undone_page_ids: list[str] | None = Field(default=None, sa_type=NULLABLE_JSON_DOCUMENT)


class LibrarySourceRequestRow(FactoryModel, table=True):
    """One window submission. An attachment's stage survives until its page commits."""

    __tablename__ = "library_source_requests"

    owner_user_id: str = Field(primary_key=True)
    request_id: str = Field(primary_key=True)
    fingerprint: str
    project_id: str
    title: str
    work_item_id: str | None = None
    page_id: str | None = Field(default=None, foreign_key="library_pages.page_id", unique=True, ondelete="CASCADE")
    file_name: str | None = None
    file_sha256: str | None = None
    stage_name: str | None = None
    directory_path: str | None = None
    directory_device: str | None = None
    directory_inode: str | None = None
    attachment: dict | None = Field(default=None, sa_type=NULLABLE_JSON_DOCUMENT)


class PageBlobRow(FactoryModel, table=True):
    __tablename__ = "page_blobs"
    __table_args__ = (sa.CheckConstraint("length(body) <= 2097152", name="ck_page_blob_size"),)

    sha256: str = Field(primary_key=True)
    body: bytes = Field(sa_type=sa.LargeBinary)


class FactoryFindingsHandoff(FactoryModel, table=True):
    """An accepted plan or hand-off already written to a findings document, or, on a work item's User story, that the
    work item's pages have their present form (``library.USER_STORY_CONVERTED``)."""

    __tablename__ = "factory_findings_handoffs"

    page_id: str = Field(foreign_key="library_pages.page_id", ondelete="CASCADE", primary_key=True)
    handoff_id: str = Field(primary_key=True)
    #: The version of the page whose Signed plan section holds a signed plan's quote exactly as a sign-off wrote it.
    #: Only a sign-off of an earlier build set it.
    signed_plan_version: int | None = None


class PageVersionRow(FactoryModel, table=True):
    __tablename__ = "page_versions"
    __table_args__ = (
        sa.CheckConstraint("version >= 1", name="ck_page_version_positive"),
        sa.Index(
            "ux_page_versions_save_id", "page_id", "save_id", unique=True, sqlite_where=sa.text("save_id IS NOT NULL"), postgresql_where=sa.text("save_id IS NOT NULL"),
        ),
    )

    page_id: str = Field(foreign_key="library_pages.page_id", primary_key=True)
    version: int = Field(primary_key=True)
    sha256: str = Field(foreign_key="page_blobs.sha256")
    base_version: int | None
    actor: dict = Field(sa_type=JSON_DOCUMENT)
    summary: str | None = None
    restored_from: int | None = None
    created_at: datetime = Field(sa_type=UTCDateTime)
    #: The id of the person's own word on the page's text in the window: the
    #: id the window gave a save from its editor or a restore, so the same
    #: save or restore sent again answers with this version
    #: (``save_page_version``, ``restore_page_version``); the Start's request
    #: id for a User story its Start box edited, or that the person started
    #: from as the box showed it; and a new id for a resume confirm's edit of
    #: a resume card, or for its confirm over the card as the window showed
    #: it (``_save_as_user`` and ``confirm_shown_text_in_transaction`` in
    #: ``cowork/factory/library.py``). On a work item's User story it is also
    #: the id of the ask whose answer saved the text: the Plan sign-off of the
    #: plan the version holds (``save_signed_user_story``, or
    #: ``cowork.factory.user_story_conversion`` for a plan an earlier build
    #: signed), which finds the signed version
    #: (``cowork.factory.user_story``), or the Linear ticket's card whose
    #: description the person edited. None for every version Cowork
    #: or an outside writer wrote on its own, an Inbox answer included, so a version
    #: with one holds the person's own word on its text
    #: (``outside_edit_in_own_folder``).
    save_id: str | None = None
    #: How many lines of a User story's State section are the agent's own in this version, counted from the section's
    #: first line of text (``cowork.factory.user_story_text.state_lines``). Set only on a version in which an agent
    #: wrote State: an update of State, and a signed plan, whose whole State it counts. The lines below them, and each
    #: line a version without it adds, are the user's (``cowork.factory.user_story.agent_state_version``).
    agent_state_lines: int | None = None


#: The FTS5 table that holds the words of each page ``LibraryPageTextRow``
#: indexes, under the row's ``id`` as its rowid: contentless, so it keeps no
#: copy of the text, tokenized by ``unicode61`` with diacritics folded. Its
#: revision makes it, and a trigger that deletes a row's words when the row
#: goes, by hand, since no model holds a virtual table.
LIBRARY_TEXT_INDEX_TABLE = "library_page_text_index"

#: The word index and the shadow tables FTS5 keeps beside it, which the
#: app's Alembic autogenerate leaves alone (``cowork.factory.autogenerate``).
#: A contentless table has no ``_content`` table; it is named in case a
#: later revision gives it one.
LIBRARY_TEXT_INDEX_TABLES = frozenset({
    LIBRARY_TEXT_INDEX_TABLE,
    *(f"{LIBRARY_TEXT_INDEX_TABLE}_{shadow}" for shadow in ("data", "idx", "docsize", "config", "content")),
})


class LibraryPageTextRow(FactoryModel, table=True):
    """A page whose current text the word index holds: its head version's,
    or, for a page whose text Cowork hasn't read yet (``head_version`` 0),
    its file's as the stamp the page keeps names it. Each new head replaces
    the row, and a new stamp on an unread page deletes it, so the
    background pass (``cowork.factory.library_text_index``) indexes the file
    again. The words go with the row, by the revision's trigger, and the row
    goes with its page."""

    __tablename__ = "library_page_texts"

    #: The rowid of the page's words in ``LIBRARY_TEXT_INDEX_TABLE``.
    id: int | None = Field(default=None, primary_key=True)
    page_id: str = Field(foreign_key="library_pages.page_id", unique=True, ondelete="CASCADE")


class LibraryTrayNoteRow(FactoryModel, table=True):
    """One note in a page's tray: an anchored passage and the user's words
    about it. A note stays in the tray until a send that isn't returned
    carries it."""

    __tablename__ = "library_tray_notes"
    __table_args__ = (
        # Not unique: a request id makes a new note once its note left the tray.
        sa.Index("ix_library_tray_notes_request", "owner_user_id", "request_id"),
        sa.Index("ix_library_tray_notes_page", "page_id", "created_at"),
    )

    note_id: str = Field(primary_key=True)
    owner_user_id: str
    project_id: str
    page_id: str = Field(foreign_key="library_pages.page_id", ondelete="CASCADE")
    request_id: str
    #: A ``library_contracts.Anchor``.
    anchor: dict[str, Any] = Field(sa_type=JSON_DOCUMENT)  # type: ignore[call-overload]
    note: str | None = None
    created_at: datetime = Field(sa_type=UTCDateTime)  # type: ignore[call-overload]


class LibraryTraySendRow(FactoryModel, table=True):
    """One send of a page's notes to the page's writer, and what became of it."""

    __tablename__ = "library_tray_sends"
    __table_args__ = (
        sa.Index("ix_library_tray_sends_page", "page_id", "created_at"),
        sa.Index("ix_library_tray_sends_recipient", "session_id", "state"),
        # A work item's sends across its pages (``tray.list_work_item_sends``).
        sa.Index("ix_library_tray_sends_work_item", "owner_user_id", "work_item_id", "created_at"),
    )

    send_id: str = Field(primary_key=True)
    owner_user_id: str
    project_id: str
    page_id: str = Field(foreign_key="library_pages.page_id", ondelete="CASCADE")
    #: Legacy sends carried the writer's passages for discussion.
    recipient_kind: str = Field(default="writer", sa_column_kwargs={"server_default": "writer"})
    recipient_reason: str = Field(default="wrote_page", sa_column_kwargs={"server_default": "wrote_page"})
    intent: str = Field(default="discuss", sa_column_kwargs={"server_default": "discuss"})
    summary: str | None = None
    writer_context: str | None = None
    engine_instruction_id: str | None = None
    transfer_attempt_id: str | None = None
    #: The ``writer_reopen`` ask of a send made to an ended writer: the go
    #: that reopens that writer with the send's notes (``tray_reopen``).
    reopen_ask_id: str | None = None
    #: When desktop main's check at a Reopen found the ended writer's
    #: conversation file gone while this send waited on its reopen
    #: (``tray_reopen.mark_reopens_transcript_missing_in_transaction``), or
    #: when the send went to a writer whose row already said so. It turns the
    #: send's Reopen off, and the send's next go clears it.
    reopen_transcript_missing_at: datetime | None = Field(default=None, sa_type=UTCDateTime)  # type: ignore[call-overload]
    #: The current recipient authorized to read the carried notes.
    session_id: str
    agent_name: str
    harness: str
    work_item_id: str | None = None
    state: str
    reason: str | None = None
    #: ``idle`` or ``working`` on a send that answered ``to_type``.
    writer_state: str | None = None
    #: Main's current handoff attempt. It can recover an unread hosted reply or
    #: queue release until a later attempt or delivery supersedes it.
    release_attempt_id: str | None = None
    inline: bool
    #: The notes the send carried when it was made. A note the user removes
    #: from the tray later takes its ``library_tray_send_notes`` row with it,
    #: so this count, not those rows, says how many notes the send carried.
    note_count: int
    #: Each part of the typed message: its kind, its text and its code-point offset.
    parts: list[dict[str, Any]] = Field(sa_type=JSON_DOCUMENT)  # type: ignore[call-overload]
    #: The message's span labels, in code points from the message's start.
    spans: list[dict[str, Any]] = Field(sa_type=JSON_DOCUMENT)  # type: ignore[call-overload]
    delivery_result: str | None = None
    delivery_reason: str | None = None
    read_at: datetime | None = Field(default=None, sa_type=UTCDateTime)  # type: ignore[call-overload]
    reading_turn_index: int | None = None
    reading_prompt_id: str | None = None
    answered_at: datetime | None = Field(default=None, sa_type=UTCDateTime)  # type: ignore[call-overload]
    reply: str | None = None
    #: Time of the agent's words, which can follow a page save that already answered the send.
    reply_at: datetime | None = Field(default=None, sa_type=UTCDateTime)  # type: ignore[call-overload]
    answered_version: int | None = None
    resolved_at: datetime | None = Field(default=None, sa_type=UTCDateTime)  # type: ignore[call-overload]
    #: When the user's latest take-back key reached desktop main. A prompt
    #: stamped before it never reads the send again.
    taken_back_at: datetime | None = Field(default=None, sa_type=UTCDateTime)  # type: ignore[call-overload]
    #: What the writer's screen showed at the key that returned the send
    #: (``TrayTakeBackEvidence``); None for a return the sidecar's time rules
    #: made. ``fresh`` and ``restored`` say the key put Cowork's prompt back
    #: in the input, so that prompt never runs.
    taken_back_evidence: str | None = None
    #: When desktop main pressed Cowork's Enter on the message, from its
    #: ``written`` report (``TrayDelivery.entered_at``). A return clears it:
    #: the prompt that reads the send after that is the user's own.
    entered_at: datetime | None = Field(default=None, sa_type=UTCDateTime)  # type: ignore[call-overload]
    #: When the sidecar answered the hook of the first prompt that read the
    #: send. A key from ``entered_at`` until then put that prompt back in the input.
    relayed_at: datetime | None = Field(default=None, sa_type=UTCDateTime)  # type: ignore[call-overload]
    #: When desktop main's mirror drew Claude Code's "running UserPromptSubmit
    #: hooks" row after Cowork's Enter, and when that row cleared, from its
    #: ``hooks_running`` and ``hooks_done`` reports. While the row shows, a
    #: tool step folds no prompt that holds the send (``tray_turns``). A
    #: return clears both: the prompt that reads the send after that is the
    #: user's own.
    hooks_running_at: datetime | None = Field(default=None, sa_type=UTCDateTime)  # type: ignore[call-overload]
    hooks_done_at: datetime | None = Field(default=None, sa_type=UTCDateTime)  # type: ignore[call-overload]
    #: When the sidecar closed a send that a key or a restore returned for
    #: good, though the writer's launch that returned it still runs: a newer
    #: send to the same writer carried one of its notes, the writer held
    #: more than ``TRAY_REOPENABLE_KEPT`` such sends, or a records delete of
    #: the writer removed the turns it waits on (``tray_joins``).
    closed_at: datetime | None = Field(default=None, sa_type=UTCDateTime)  # type: ignore[call-overload]
    #: When the sidecar's check of the send is next due: a ``typed`` or
    #: ``next_step`` send's submit check (``TRAY_SUBMIT_CHECK_SECONDS``), or
    #: a ``queued`` one's (``TRAY_QUEUED_CHECK_SECONDS``). None while no
    #: check waits, as for a ``next_step`` send whose turn still runs or a
    #: send whose writer's hooks can't confirm a prompt.
    check_due_at: datetime | None = Field(default=None, sa_type=UTCDateTime)  # type: ignore[call-overload]
    created_at: datetime = Field(sa_type=UTCDateTime)  # type: ignore[call-overload]
    updated_at: datetime = Field(sa_type=UTCDateTime)  # type: ignore[call-overload]


class LibraryTraySendNoteRow(FactoryModel, table=True):
    """One note a send carries, as the reader resolved it on the page's head."""

    __tablename__ = "library_tray_send_notes"
    __table_args__ = (sa.Index("ix_library_tray_send_notes_note", "note_id"),)

    send_id: str = Field(primary_key=True, foreign_key="library_tray_sends.send_id", ondelete="CASCADE")
    note_id: str = Field(primary_key=True, foreign_key="library_tray_notes.note_id", ondelete="CASCADE")
    position: int
    resolved_version: int
    line: int
    #: The note's number in the tray as the user saw it at Send.
    number: int | None = None
    #: The user's words this send carries for the note, None for a highlight.
    #: The tray's row holds the note's current words, which a later send's
    #: Edit of the same note changes while that send is ``queued``; this
    #: keeps what this send carried.
    note: str | None = None


class LibraryThreadRow(FactoryModel, table=True):
    """A page's own margin conversation. A tray send uses its send id as its thread id.
    Its row is needed only when the conversation changes independently of the send."""

    __tablename__ = "library_threads"
    __table_args__ = (
        sa.Index("ix_library_threads_page", "page_id", "created_at"),
        sa.UniqueConstraint("owner_user_id", "request_id", name="uq_library_thread_request"),
        sa.CheckConstraint("state IN ('open', 'orphaned', 'resolved')", name="ck_library_thread_state"),
    )

    thread_id: str = Field(primary_key=True)
    page_id: str = Field(foreign_key="library_pages.page_id", ondelete="CASCADE")
    owner_user_id: str
    anchor: dict[str, Any] = Field(sa_type=JSON_DOCUMENT)  # type: ignore[call-overload]
    state: str
    revision: int
    #: An explicit Reopen leaves old deliveries resolved. A later resolution in Sent may close the thread again.
    resolved_at_reopen: int = 0
    created_at: datetime = Field(sa_type=UTCDateTime)
    matched_version: int | None = None
    matched_line: int | None = None
    #: The opening message of a send-origin conversation stays after the tray note is removed.
    opening_text: str | None = None
    #: Only standalone comments have these fields. Keep creation idempotent across a later re-anchor.
    comment: str | None = None
    request_id: str | None = None
    original_anchor: dict[str, Any] | None = Field(default=None, sa_type=NULLABLE_JSON_DOCUMENT)


class LibraryThreadReplyRow(FactoryModel, table=True):
    """One Reply click. The linked send owns delivery, its current recipient and the agent's answer."""

    __tablename__ = "library_thread_replies"
    __table_args__ = (
        sa.UniqueConstraint("owner_user_id", "request_id", name="uq_library_thread_reply_request"),
        sa.UniqueConstraint("thread_id", "revision", name="uq_library_thread_reply_revision"),
    )

    send_id: str = Field(primary_key=True, foreign_key="library_tray_sends.send_id", ondelete="CASCADE")
    thread_id: str = Field(foreign_key="library_threads.thread_id", ondelete="CASCADE")
    owner_user_id: str
    request_id: str
    #: What this click sent, before a possible queue edit or a transfer to the coordinator.
    text: str
    recipient: str
    to_explicit: bool | None = None
    revision: int
    version: int


class FactorySendRecordRow(FactoryModel, table=True):
    """One text send, the user's text from Chat or the coordinator's panel
    that desktop main keeps in a hosted tab's queue, and what became of it
    (``send_records``). A records delete of the session deletes its rows,
    except a ``queued`` one while the session's launch is open, which it
    closes with ``records_deleted_at``."""

    __tablename__ = "factory_send_records"
    __table_args__ = (
        sa.Index("ix_factory_send_records_owner", "owner_user_id", "state", "created_at"),
        sa.Index("ix_factory_send_records_session", "session_id", "state"),
    )

    #: Desktop main's id, ``SEND_RECORD_ID_PATTERN``.
    record_id: str = Field(primary_key=True)
    #: The kept card a ``kept_ask`` record's line answers, and the sign-off a ``sign_off_delivery`` record's line
    #: follows; NULL on every other box.
    ask_id: str | None = None
    #: Rule-held messages this manual mail command claimed. NULL predates exact claims or belongs to another box.
    mail_ids: list[str] | None = Field(default=None, sa_column=sa.Column(NULLABLE_JSON_DOCUMENT))
    owner_user_id: str
    project_id: str
    session_id: str
    agent_name: str
    harness: str
    box: str
    state: str
    reason: str | None = None
    #: The text, kept while the record is ``queued`` and, on a record that
    #: closed ``tab_gone`` or ``removed``, until a box takes the words back
    #: (``taken_at``).
    text: str | None = None
    #: The lowercase hex SHA-256 of the UTF-8 of the text's comparison form
    #: (``send_records._comparison_form``) and that form's length in code
    #: points, kept from the move to ``written`` for the typed mark.
    text_sha256: str | None = None
    text_length: int | None = None
    #: ``idle`` or ``working`` from the latest ``to_type`` answer, which a
    #: written record keeps unless its ``written`` write says ``working``;
    #: None while the writer's state holds the record.
    writer_state: str | None = None
    #: The seq of the session's launch the latest answer read, or that was
    #: newest when the record moved to ``written``.
    launch_seq: int
    #: When a turn's prompt took the text as typed; a record marks one turn at most.
    typed_at: datetime | None = Field(default=None, sa_type=UTCDateTime)  # type: ignore[call-overload]
    #: When a box took back the words of a record that closed unsent, which
    #: drops its text, so no later start read returns them again.
    taken_at: datetime | None = Field(default=None, sa_type=UTCDateTime)  # type: ignore[call-overload]
    created_at: datetime = Field(sa_type=UTCDateTime)  # type: ignore[call-overload]
    updated_at: datetime = Field(sa_type=UTCDateTime)  # type: ignore[call-overload]
    #: When desktop main pressed Cowork's Enter on the text.
    written_at: datetime | None = Field(default=None, sa_type=UTCDateTime)  # type: ignore[call-overload]
    #: When a records delete closed the record while it was ``queued`` and
    #: the session's launch was open. The record stays ``removed``, with no
    #: text, digest or writer state, so desktop main's next write of it gets
    #: ``send_record_closed`` rather than making it again
    #: (``send_records.close_send_records_at_records_delete``).
    records_deleted_at: datetime | None = Field(default=None, sa_type=UTCDateTime)  # type: ignore[call-overload]
    #: When the record's next check is due: a ``written`` record's submit
    #: check, or a ``queued`` one's. None while no check waits, as for a
    #: ``written`` record whose writer's hooks can't confirm a prompt.
    check_due_at: datetime | None = Field(default=None, sa_type=UTCDateTime)  # type: ignore[call-overload]
    #: The writer's turn whose prompt held the record's text.
    reading_turn_index: int | None = None
    read_at: datetime | None = Field(default=None, sa_type=UTCDateTime)  # type: ignore[call-overload]
    answered_at: datetime | None = Field(default=None, sa_type=UTCDateTime)  # type: ignore[call-overload]
    resolved_at: datetime | None = Field(default=None, sa_type=UTCDateTime)  # type: ignore[call-overload]


class MemorySlotVersion(FactoryModel, table=True):
    """The bytes of one version of a memory slot or a standard. ``project_key`` names its tier: the global tier
    (empty), a project (its id), the operator's (``MANAGED_PROJECT_KEY``), the standards (``STANDARDS_KEY``) or a
    repository's (``REPOSITORY_KEY_PREFIX`` and its host and path)."""

    __tablename__ = "factory_memory_slot_versions"

    project_key: str = Field(primary_key=True)
    slot: str = Field(primary_key=True)
    version: int = Field(primary_key=True)
    sha256: str = Field(foreign_key="page_blobs.sha256")
    base_version: int | None
    actor: dict = Field(sa_type=JSON_DOCUMENT)
    created_at: datetime = Field(sa_type=UTCDateTime)
    restored_from: int | None = None
    ask_id: str | None = Field(default=None, index=True)
    summary: str | None = None
    # The disk hash to replace once the DB commit succeeds. An empty string
    # denotes a missing file, and NULL means publication is complete.
    publish_from: str | None = None
    #: A standard's save from Cowork: the imported file's name, or the empty string
    #: (``standards.EDITED_SOURCE_NAME``) for text typed or cleared in Cowork. A Revert copies the source of the
    #: version it restores. None for an edit made outside Cowork, a Keep of one, and every memory slot's version.
    source_name: str | None = None


class MemoryRuleQuote(FactoryModel, table=True):
    """Keep the original turn and quote with the version that accepted them."""

    __tablename__ = "factory_memory_rule_quotes"

    project_key: str = Field(primary_key=True)
    slot: str = Field(primary_key=True)
    text_hash: str = Field(primary_key=True)
    version: int = Field(primary_key=True)
    quote: str | None
    turn_id: str | None
    session_id: str | None
    updated_at: datetime = Field(sa_type=UTCDateTime)


#: ``card``: the user saved it from a rule card. ``automatically``: Autopilot saved it with no card.
FactSavedBy = Literal["card", "automatically"]


class MemorySource(FactoryModel, table=True):
    """Where each repository fact and each project lesson Cowork saved came from, on a card or by Autopilot, keyed
    by its tier (the repository's key or the project's id) and the hash of its normalized text.

    It copies a fact's command and its ``tool.used`` event's data without the
    output, so a delete of the agent's events leaves the source intact. A card
    keeps the command and the agent's row keeps its name, so a delete before the
    Save loses none of what Memories shows, only ``tool_use_id`` and
    ``evidence``, which the event alone held.
    """

    __tablename__ = "factory_memory_sources"

    project_key: str = Field(primary_key=True)
    text_hash: str = Field(primary_key=True)
    saved_by: FactSavedBy = Field(sa_type=sa.String)  # type: ignore[call-overload]
    #: The agent's launch name, when its session row has one.
    agent: str | None = None
    work_item_id: str | None = None
    session_id: str | None = None
    #: When it was saved; a duplicate proposal moves it forward.
    at: datetime = Field(sa_type=UTCDateTime)
    command: str | None = None
    tool_use_id: str | None = None
    #: The evidence event's source: ``hook`` for Claude Code, ``engine`` for Codex.
    source: str | None = None
    evidence: dict | None = Field(default=None, sa_type=JSON_DOCUMENT)


class FactoryRequestRecordRow(FactoryModel, table=True):
    __tablename__ = "factory_request_records"
    __table_args__ = (
        sa.Index("ix_factory_request_turn_time", "session_id", "turn_index", "began_at"),
        # Today's totals read each of the owner's agents' requests from local midnight on.
        sa.Index("ix_factory_request_session_time", "session_id", "began_at"),
        # Only a failover enters this index, so the snapshot's "served by" reads those rows alone.
        sa.Index("ix_factory_request_served_model", "session_id", "served_model", "began_at",
                 sqlite_where=sa.text("served_model IS NOT NULL"), postgresql_where=sa.text("served_model IS NOT NULL")),
    )

    session_id: str = Field(primary_key=True, foreign_key="factory_session_records.session_id", ondelete="CASCADE")
    harness_session_id: str | None = Field(default=None)
    conversation_index: int
    turn_index: int | None
    schema_version: int
    request_id: str = Field(primary_key=True)
    kind: str | None = None
    attempt_key: int = Field(primary_key=True)
    maker: str
    agent_id: str | None = Field(default=None)
    parent_agent_id: str | None = Field(default=None)
    agent_type: str | None = Field(default=None)
    workflow_run_id: str | None = Field(default=None)
    query_source: str | None = Field(default=None)
    skill: str | None = Field(default=None)
    model: str
    requested_model: str | None = Field(default=None)
    provider: str | None = Field(default=None)
    payer: str | None = None
    anton_role: str | None = None
    gateway_session_id: str | None = None
    usage_known: bool = Field(default=True, sa_column_kwargs={"server_default": "1"})
    effort: str | None = Field(default=None)
    speed: str | None = Field(default=None)
    began_at: datetime = Field(sa_type=UTCDateTime)
    latency_ms: int | None = Field(default=None)
    status: str
    status_code: int | None = Field(default=None)
    attempt: int | None = Field(default=None)
    tokens: dict[str, int] = Field(sa_column=sa.Column(JSON_DOCUMENT, nullable=False))
    search_calls: int
    source: str
    working_seconds: float
    usd_list: int | None = Field(default=None, sa_type=sa.BigInteger)
    price_source: str
    price_source_url: str | None = None
    price_effective_from: date | None = None
    unpriced_reason: str | None = Field(default=None)
    #: The model that answered a MindsHub request in place of the model its
    #: requested alias named in the price catalog when the request settled (a
    #: failover), as ``prices.failover_model`` decides it once; None for every
    #: other request, and always for a request on the user's own Claude sign-in.
    served_model: str | None = Field(default=None)


class _TurnRecordFields(SQLModel):
    session_id: str = Field(primary_key=True)
    harness_session_id: str | None = Field(default=None)
    conversation_index: int
    turn_index: int = Field(primary_key=True)
    schema_version: int
    opened_by: str
    began_at: datetime = Field(sa_type=UTCDateTime)
    ended_at: datetime = Field(sa_type=UTCDateTime)
    working_seconds: float
    waiting_on_person_seconds: float
    idle_gap_seconds: float
    interrupted: bool
    source: str
    complete: bool
    compactions: dict[str, int] = Field(sa_type=JSON_DOCUMENT)


class FactoryTurnRecordDataRow(FactoryModel, _TurnRecordFields, table=True):
    __tablename__ = "factory_turn_record_facts"

    session_id: str = Field(primary_key=True, foreign_key="factory_session_records.session_id", ondelete="CASCADE")


class _ReadModel(SQLModel, registry=registry()):
    """Views have a separate registry so schema creation only sees writable tables."""


class FactoryTurnRecordRow(_ReadModel, _TurnRecordFields, table=True):
    """Closed turn facts with completeness evaluated against all reported gaps."""

    __tablename__ = "factory_turn_records"


class MeasurementToolObservation(FactoryModel, table=True):
    """The tool observation currently contributing to the two Claude Code counters."""

    __tablename__ = "factory_measurement_tool_observations"

    session_id: str = Field(primary_key=True, foreign_key="factory_session_records.session_id", ondelete="CASCADE")
    turn_index: int = Field(primary_key=True)
    tool_use_id: str = Field(primary_key=True)
    source: str
    name: str
    failed: bool


#: ``mail`` is an agent's message, ``notice`` one of Cowork's own status lines,
#: and ``peer_message`` a message between an agent and a Claude Code session
#: Cowork doesn't host: one the Cowork mod held, or one the agent sent.
MailKind = Literal["mail", "notice", "peer_message"]
#: What Claude Code last said of a message to a session Cowork doesn't host: sent, held for that session's user, or
#: not delivered.
MailDelivery = Literal["sent", "held", "not_delivered"]

# Use the same literal predicate in the desktop history query so SQLite can
# use these partial indexes even with bound session and cursor values.
PEER_HISTORY_FILTER = "kind IN ('mail', 'peer_message') AND to_session <> 'user'"


class MailMessage(FactoryModel, table=True):
    """One message to one of a user's agents in one Cowork project. The log is
    append-only: read and done are marks on the row, never deletions, and a
    message stays in this database, which never uploads."""

    __tablename__ = "factory_mail"
    __table_args__ = (
        sa.CheckConstraint("kind IN ('mail', 'notice', 'peer_message')", name="ck_factory_mail_kind"),
        sa.Index("ix_factory_mail_inbox", "to_session", "read_at", "created_at"),
        sa.Index("ix_factory_mail_sent", "from_session", "to_session", "created_at"),
        sa.Index("ix_factory_mail_chain", "chain_id", "to_session"),
        sa.Index("ix_factory_mail_history_incoming", "user_id", "project_id", "to_session", "created_at", "id",
                 sqlite_where=sa.text(PEER_HISTORY_FILTER), postgresql_where=sa.text(PEER_HISTORY_FILTER)),
        sa.Index("ix_factory_mail_history_original", "user_id", "project_id", "original_to_session", "created_at", "id",
                 sqlite_where=sa.text(PEER_HISTORY_FILTER + " AND original_to_session IS NOT NULL"), postgresql_where=sa.text(PEER_HISTORY_FILTER + " AND original_to_session IS NOT NULL")),
        sa.Index("ix_factory_mail_history_outgoing", "user_id", "project_id", "from_session", "created_at", "id",
                 sqlite_where=sa.text(PEER_HISTORY_FILTER), postgresql_where=sa.text(PEER_HISTORY_FILTER)),
    )

    id: str = Field(primary_key=True, max_length=64)
    user_id: str = Field(max_length=255)
    project_id: str = Field(max_length=255)
    #: The sending agent's session; None for a notice, and for a held peer
    #: message from a Claude Code session Cowork doesn't host.
    from_session: str | None = Field(default=None, max_length=255)
    #: A session ID, ``user`` for a message to the user, or ``claude_session:`` and the name of a Claude Code session
    #: Cowork doesn't host (``mail.outside_recipient``).
    to_session: str = Field(max_length=255)
    #: Immutable first recipient once an unread peer message follows a coordinator replacement.
    original_to_session: str | None = Field(default=None, max_length=255)
    #: A wake that happened before forwarding belongs to the session it actually woke.
    prior_wake_session: str | None = Field(default=None, max_length=255)
    subject: str
    body: str
    in_reply_to: str | None = Field(default=None, max_length=64)
    kind: MailKind = Field(sa_type=sa.String(16))  # type: ignore[call-overload]
    #: Set by the server from the sending turn; None for a notice or a peer message.
    chain_id: str | None = Field(default=None, max_length=64)
    created_at: datetime = Field(sa_type=UTCDateTime)  # type: ignore[call-overload]
    #: Set when a wait announced this message to its receiver, which wakes once per message.
    announced_at: datetime | None = Field(default=None, sa_type=UTCDateTime)  # type: ignore[call-overload]
    #: Set once when a manual delivery command covering this message reached the terminal.
    manually_delivered_at: datetime | None = Field(default=None, sa_type=UTCDateTime)  # type: ignore[call-overload]
    read_at: datetime | None = Field(default=None, sa_type=UTCDateTime)  # type: ignore[call-overload]
    done_at: datetime | None = Field(default=None, sa_type=UTCDateTime)  # type: ignore[call-overload]
    #: Claude Code's own id of a message to a session Cowork doesn't host, which its delivery notices name.
    peer_msg_id: str | None = Field(default=None, max_length=255)
    #: Whether that session got the message; None for every message Cowork delivers itself.
    delivery: MailDelivery | None = Field(default=None, sa_type=sa.String(16))  # type: ignore[call-overload]


# Register the normalized rollup dimensions on the same isolated Factory metadata.
from cowork.factory import measurement_rollup_tables as _measurement_rollup_tables  # noqa: E402,F401


class FactoryPromptSubmission(FactoryModel, table=True):
    """Window input joined to its launch and native turn. A terminal receipt keeps only a digest."""

    __tablename__ = "factory_prompt_submissions"
    __table_args__ = (sa.Index("ix_factory_prompt_native_turn", "launch_seq", "kind", "native_turn"),)

    launch_seq: int = Field(primary_key=True, foreign_key="factory_events.seq", ondelete="CASCADE")
    id: str = Field(primary_key=True)
    kind: str
    native_turn: str
    at: datetime = Field(sa_type=UTCDateTime)
    prompt: str
    spans: list[dict] = Field(sa_type=JSON_DOCUMENT)


class FactoryHookTimingRow(FactoryModel, table=True):
    """How long the sidecar took over one hook it handled
    (``cowork.factory.hook_timings``). A row names the hook's owner, its
    harness and its event, and none of its session or text. The owner's
    Delete all records removes the owner's rows
    (``records_delete._delete_owner_sessions``)."""

    __tablename__ = "factory_hook_timings"
    __table_args__ = (
        sa.CheckConstraint("handling_ms >= 0", name="ck_factory_hook_timings_handling_ms"),
        # ``contract.HostedHarness``: the harnesses whose hooks reach the hook endpoint.
        sa.CheckConstraint("harness IN ('claude_code', 'codex_tab')", name="ck_factory_hook_timings_harness"),
        # The usage summary reads one owner's rows, and a records delete removes them.
        sa.Index("ix_factory_hook_timings_user_received_at", "user_id", "received_at"),
    )

    id: int | None = Field(default=None, primary_key=True)
    received_at: datetime = Field(sa_type=UTCDateTime)
    #: The hook's owner, its capability's ``SessionScope.user_id``: an id, never text.
    user_id: str
    #: ``claude_code`` or ``codex_tab``, the harness whose hook input the body was read as.
    harness: str
    #: The hook's event name, such as ``PostToolUse``.
    kind: str
    #: From the hook's receipt to its stored commit, including its wait behind
    #: the session's earlier hooks and the store's lock, and before any wait for
    #: a person. A Codex SessionStart's time also holds the build of its memory.
    handling_ms: float


class FindingsSyncRow(FactoryModel, table=True):
    """The person's consent and the last common version for a page and its Linear document.

    Keep the reserved remote id when sync stops, so connecting the same issue again
    can use its document, including after a create whose response never arrived.
    """

    __tablename__ = "factory_findings_sync"

    page_id: str = Field(primary_key=True, foreign_key="library_pages.page_id", ondelete="CASCADE")
    # The selected container UUID, an issue or a project. Existing issue bindings retain their key.
    issue_id: str = Field(primary_key=True)
    document_id: str
    destination: dict = Field(sa_type=sa.JSON)
    enabled: bool = False
    common_version: int | None = None
    remote_digest: str | None = None
    last_synced_at: datetime | None = Field(default=None, sa_type=UTCDateTime)
    pending_version: int | None = None
    conflict_base_version: int | None = None
    conflict_version: int | None = None
    document_url: str | None = None
    last_error: str | None = None
    # What the person approved for an ordinary page's first transfer, an ``ApprovedUpload``.
    first_upload: dict | None = Field(default=None, sa_type=sa.JSON)
    # The Linear address of each image file sent, by the digest of its bytes and its Library path.
    image_receipts: dict[str, str] | None = Field(default=None, sa_type=sa.JSON)
    # The digest of each image file Linear shows, by Library path, or null for one it shows by name alone.
    sent_images: dict[str, str | None] | None = Field(default=None, sa_type=sa.JSON)
    # The image ``last_error`` names.
    error_image: str | None = None


# Give each integer and string column SQLite's range on PostgreSQL. The rollup
# tables' module calls it too (cowork/factory/measurement_rollup_tables.py).
widen_for_postgresql(FACTORY_METADATA)
