"""Delete agents' Factory records: one agent's from its row in Agents, or all
of one person's from Settings.

A records delete removes what Factory recorded about an agent: its session
record with its conversations, interventions, requests and turns, its
measurement rows and rollups, its rule turns, the prompts the window
submitted to it, the records of the text sends desktop main queued for it,
the user's text from Chat or the coordinator's panel (``send_records``), its
allowed sends to the Claude Code sessions its Project lists (``send_gate``),
and its events. It keeps the event kinds that belong to
records it keeps (every ``ask.*`` kind and ``KEPT_EVENT_KINDS``), and the
tables ``KEPT_TABLES`` names, each for its reason: the agent's Agents row,
its asks, memory, mail, pull requests, Library pages, the Library tray's
sends to it and its work item, the work item's record of the agent's start
line included. The tray's sends to the agent that may still change close for
good (``tray_joins.close_sends_at_records_delete``), since the prompts and
turns they wait on go: an answered one is resolved, and every other one
returns its notes to the tray. It recounts each
work item's rollup once, from the runs the item still has. Settings'
Delete all also removes the person's hook times (``factory_hook_timings``),
which name the person and no agent. A Codex ·
MindsHub agent's Code task goes too: its Codex thread, which Codex deletes
itself, its folder, its control-plane records and its rollout files, and
Codex's stores are rewritten without the freed bytes.

An agent whose launch is still open, a Stopped row whose process still runs
included, keeps its launch event and the bookkeeping ``LAUNCH_TABLES`` names,
and gets an empty session record and run rollup from it in the same
transaction, so it records again from its next turn. Each of its ``queued``
text sends stays as a record closed for good, with no text, so desktop
main's next write of it gets ``send_record_closed`` and drops the item
rather than type it (``send_records.close_send_records_at_records_delete``);
the delete that finds the launch closed removes those records too. Claude Code keeps its
conversation through a delete, so a Claude Code agent's empty record opens on
the newest one while it holds history, and a relaunch resumes it
(``records.reseed_session_record``). Its MindsHub read mark
comes back with no read due, numbered past the deleted one, so a read on the
wire stores nothing (``mindshub_reads.number_past_deleted_mark``). Its row
drops its turn index and a Working row goes idle (``session_state.without_deleted_turns``),
since the launch's start and turn events are gone, and a row in a turn keeps
that turn's index for a Stop, since the agent may still run it, with whether
its start let it run at an effort level of its own
(``resume_effort.may_run_at_its_own_level``). A running engine
agent's Code task waits: End agent removes it (``remove_pending_engine_files``),
and so does the next start once the agent stopped (``remove_ended_engine_files``).
A stopped or ended engine agent's Code task, and every one in a store no
process serves again (``OtherStore.never_served``), goes right after the
commit. An engine agent whose row says its records were deleted can't
continue its thread (``refuse_deleted_engine_thread``).
An agent with no open launch loses its launch event
and that bookkeeping too, and the hosted tokens of its closed launch are
revoked. Resume and reopen relaunch from that launch, so its row offers no
Resume, and a relaunch of the agent answers the intent's own 409
(``relaunch._owned_newest_launch``).
Either way, the deleted session record's branch facts stay in the
agent's Agents row, so a pull request it opened that no poll saw yet still
finds it, also once the agent has a reseeded record or a new launch's
(``pr_attribution.KeptBranchOwner``).

``delete_session_records`` deletes one session's records inside the
caller's ``delete_transaction``. These entry points use it:
``delete_agent_records`` (the row's Delete records), ``delete_all_records``
(Settings' Delete all), and the marker desktop main leaves for a store that
wasn't serving at a Delete all, which a start applies to its own store
(``apply_pending_records_delete``) and to each of the account's other stores
(``_apply_store_marker``). Each
appends one line per session it deleted from to ``DELETIONS_LOG`` beside the
store's ``cowork.db`` inside the delete's transaction, and logs one WARNING
line per such session after the commit. A delete that committed and whose
scrub or a step after the commit failed raises ``RecordsDeleteCleanupFailed``,
which the routes answer with 500 ``RECORDS_DELETE_CLEANUP_FAILED``. Every one
of them blocks: call it from a worker thread.
"""

from __future__ import annotations

import errno
import logging
import os
import re
import sqlite3
import stat
import threading
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, suppress
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import Literal, NamedTuple

import sqlalchemy as sa
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError
from sqlmodel import Session, col, select

from cowork import capability_tokens
from cowork.coding.control_errors import EngineRecordsDeleted
from cowork.coding.control_store import ControlPlaneStore, LocalControlPlaneStore
from cowork.coding.engines import codex_threads
from cowork.coding.engines.codex_config import persistent_home
from cowork.coding.service import (
    CodingService,
    desktop_coding_root,
    running_coding_service,
)
from cowork.coding.skill_runtime import remove_skill_snapshot
from cowork.coding.store import CodingStore
from cowork.common.paths import (
    O_NOFOLLOW,
    O_NONBLOCK,
    PinnedDir,
    cowork_home,
    dir_exists,
    dir_replace,
    open_fd,
    pinned_dir,
    retry_while_file_is_held,
)
from cowork.common.record_files import RecordFileError, read_record_bytes
from cowork.db.migration_backup import migration_backup_names, remove_backup_after_delete
from cowork.db.session import sqlite_database_file
from cowork.factory import measurement_rollup_tables as rollups
from cowork.factory.backup import backup_path, backup_temp_path, flush_file, write_snapshot
from cowork.factory.contract import (
    HOSTED_HARNESSES,
    ORGS_FOLDER,
    PENDING_RECORDS_DELETE_MARKER,
    QUARANTINE_PREFIX,
    RESTORE_TEMP_SUFFIX,
    SET_ASIDE_SUFFIX,
    SQLITE_COMPANION_SUFFIXES,
    STORE_CODING_FOLDER,
    STORE_DATABASE,
    PendingRecordsDelete,
    RecordsDeleteRefusal,
)
from cowork.factory.ask_broker import finish_in_transaction
from cowork.factory.ask_records import Harness
from cowork.factory.environment import process_quarantine_bucket
from cowork.factory.measurement_rollups import (
    ensure_session_rollups,
    measurement_work_item_id,
    rebuild_work_item_rollup,
)
from cowork.factory.migrated_copy import (
    MIGRATED_COPY_SET_ASIDE_SUFFIX,
    MIGRATED_COPY_SUFFIX,
    flush_folder,
    remove_cut_off_copy,
)
from cowork.factory.mindshub_reads import number_past_deleted_mark
from cowork.factory.models import (
    FACTORY_METADATA,
    AskRow,
    ClaudeHookReceipt,
    ClaudeHookWindow,
    FactoryChangeTurn,
    FactoryEventRow,
    FactoryHookTimingRow,
    FactoryMindshubRead,
    FactoryPromptSubmission,
    FactoryRuleTurn,
    FactorySessionRecordRow,
    FactorySessionRow,
    FactoryWorkItemMember,
)
from cowork.factory.notifier import notifier_for
from cowork.factory.pr_attribution import KeptBranchOwner, RecordBranchFacts
from cowork.factory.records import kept_conversation_in_transaction, reseed_session_record
from cowork.factory.resume_effort import may_run_at_its_own_level
from cowork.factory.session_launches import last_launch_state_in_transaction
from cowork.factory.session_state import INACTIVE_SESSION_STATES, SessionProjection, without_deleted_turns
from cowork.factory.start import (
    LineageScripts,
    lineage_scripts,
    migrate_unserved_store,
    roll_back_hot_journal,
    store_schema,
)
from cowork.factory.send_records import close_send_records_at_records_delete
from cowork.factory.store_folders import store_folders
from cowork.factory.sub_sessions import forget_passage
from cowork.factory.worktrees import forget_kept_work
from cowork.factory.tray_joins import close_sends_at_records_delete
from cowork.factory.write_path import (
    ScrubFailed,
    checkpoint_truncate,
    delete_transaction,
    dispose_engines_for,
    read_transaction,
    write_transaction,
)

logger = logging.getLogger(__name__)

RecordsOperation = Literal["row", "all", "marker"]

#: The file beside each store's ``cowork.db`` that keeps one JSON line per
#: session a records delete removed records from. The server's own log
#: rotates at each start, and this file doesn't.
DELETIONS_LOG = "records-deletions.jsonl"

#: Per store and account, the time through which this process's newest
#: Settings' Delete all removed the account's hook times. The hook timing
#: writer drops a queued sample received by then
#: (``hook_timings.write_hook_timings``), so a hook received before the delete
#: never lands after it. It lives in memory, as the writer's queue does.
_hook_times_deleted: dict[tuple[str, str], datetime] = {}
_hook_times_deleted_lock = threading.Lock()

#: The most a ``PENDING_RECORDS_DELETE_MARKER`` body is read up to; desktop
#: main writes about a hundred bytes.
MARKER_MAX_BYTES = 4096

#: The copy of a quarantine bucket's database that a start brings to this
#: build's heads and applies the bucket's marker on, beside the database,
#: before it renames the copy over it (``_delete_on_a_migrated_copy``). Each
#: of SQLite's companions of the database goes aside first, to its own name
#: plus ``MIGRATED_COPY_SET_ASIDE_SUFFIX`` (``cowork.factory.migrated_copy``).
MIGRATED_COPY = STORE_DATABASE + MIGRATED_COPY_SUFFIX

#: The agent's event kinds a delete keeps, beside every ``ask.*`` kind: they
#: belong to the pull requests, Library reports, resume cards and Library tray
#: sends that stay. A tray send's change event holds its ids, state and note
#: count, and the window reloads the page's tray on it, so the change events
#: of the sends the delete itself closes stay too, and a delete applied again
#: finds nothing of the agent's left.
KEPT_EVENT_KINDS = frozenset({"pr.state", "ci.state", "report.written", "resume_card.written", "tray_send.changed"})

#: The tables with a ``session_id`` column whose rows for the agent go, apart
#: from the four ``delete_session_records`` treats on their own:
#: ``factory_events`` (filtered by kind), ``factory_rule_turns`` and
#: ``factory_change_turns`` (whose foreign keys to the events have no ON
#: DELETE, so they go first) and ``factory_session_records``. The record's children come before it although
#: their foreign keys cascade, so the delete never depends on that rule being on.
#: While the agent's launch is open, ``factory_send_records`` keeps the
#: records an earlier delete closed while they were queued
#: (``records_deleted_at``), and this delete closes its queued ones the same
#: way rather than delete them.
_SESSION_TABLES: tuple[str, ...] = (
    "factory_conversation_records",
    "factory_intervention_records",
    "factory_request_records",
    "factory_turn_record_facts",
    "factory_turn_clocks",
    "factory_pending_requests",
    "factory_anton_gateway_dispatches",
    "factory_unclaimed_work",
    "factory_measurement_ask_windows",
    "factory_measurement_gaps",
    "factory_pending_claude_observations",
    "factory_codex_observations",
    "factory_codex_telemetry_gaps",
    "factory_claude_managed_settings",
    "factory_claude_hook_policies",
    "factory_claude_tool_receipts",
    "factory_claude_unkeyed_tool_counts",
    "factory_measurement_tool_observations",
    "factory_turn_rollups",
    "factory_plan_estimates",
    "factory_run_rollups",
    "factory_model_first_use",
    "factory_subagent_rollups",
    "factory_subagent_ids",
    "factory_mindshub_reads",
    "factory_claude_usage_periods",
    "factory_send_records",
    "factory_session_send_decisions",
)

#: The tables a delete seeds rows in for an open launch beside its empty
#: record: its run rollup, its MindsHub read mark, numbered past the deleted
#: one (``mindshub_reads.number_past_deleted_mark``), and the conversation
#: Claude Code keeps (``records.reseed_session_record``). A mark that a later
#: trigger sets there is no record of the agent's either, and a later turn or
#: conversation in the record leaves events or raises its ``record_version``.
_SEEDED_TABLES = frozenset({"factory_run_rollups", "factory_mindshub_reads", "factory_conversation_records"})

#: Every table with a column that holds an agent's session id whose rows for
#: the agent a delete removes. tests/factory/test_records_delete.py walks the
#: schema: a new table with such a column, or with a foreign key to a work
#: item member's row, goes here, in ``LAUNCH_TABLES`` or in ``KEPT_TABLES``.
DELETED_TABLES = frozenset({
    *_SESSION_TABLES, "factory_rule_turns", "factory_change_turns", "factory_session_records", "factory_events",
})


class LaunchTable(NamedTuple):
    """A table of a launch's bookkeeping: the column that holds the session id, and why an open launch keeps it."""

    key: str
    reason: str


#: The launch's bookkeeping: a delete keeps the agent's rows while its launch
#: is open, for the reason given, and removes them with the rest once the
#: launch is closed, since every reader of them starts from that launch. A
#: Resume or a reopen relaunches from the closed launch too, so the delete
#: takes the row's Resume with it (``delete_session_records``).
LAUNCH_TABLES: Mapping[str, LaunchTable] = MappingProxyType({
    "factory_hosted_tabs": LaunchTable("tab_id", "the hosted tab a running agent's process, exit and restore use"),
    "factory_hosted_exits": LaunchTable("session_id", "the process exit a running hosted agent's restore reads"),
    "factory_claude_hook_state": LaunchTable(
        "session_id", "the conversation and turn a running Claude Code agent's hooks continue from",
    ),
    "factory_claude_hook_windows": LaunchTable(
        "session_id", "the polling interval a running Claude Code agent's launch is watched in until its first hook",
    ),
    "engine_adapter_cursor": LaunchTable(
        "session_id", "the Code log position a running Codex · MindsHub agent continues from, so no event is read twice",
    ),
    "engine_adapter_windows": LaunchTable(
        "session_id", "which Code log sequences belong to a running agent's launch, so no launch reads another's",
    ),
})

#: Every table with a column that holds an agent's session id, or that hangs
#: off a work item member's row, whose rows a delete keeps, running or ended,
#: with why. The agent's start line, its first prompt, stays as the work
#: item's record: in ``factory_work_item_prompts``, in the ``work_item.changed``
#: events that carry the work item's prompts and no session id, and in its
#: go's ask (``go_start_line`` and ``go_start_line_without_plugin``, and the
#: proposal's ``start_line`` with its ``ask.opened`` events). A delete never
#: removes a secret typed into a start line, so such a secret is rotated
#: instead. Only the text a sub-session quotes from its parent goes from each of
#: them (``sub_sessions.forget_passage``).
KEPT_TABLES: Mapping[str, str] = MappingProxyType({
    "factory_session_rows": (
        "the agent's row in Agents, which shows that its records were deleted and keeps the branch facts its "
        "pull requests are found by"
    ),
    "factory_launch_cancellations": "the go a cancelled launch can no longer use, which the work item's flow reads",
    "asks": "the person's asks and answers stay, hand-off asks included",
    "factory_memory_rule_quotes": "memory stays, with the turns its rules quote",
    "factory_memory_sources": (
        "memory stays, with the command each repository fact cites and the agent behind each lesson Cowork saved, "
        "on a card or by Autopilot"
    ),
    "factory_mail": "mail stays, with the agents that sent and received it",
    "library_pages": "Library pages stay, with the agent that wrote them",
    "library_tray_sends": (
        "the person's sends of Library tray notes to the agent stay, so a note a send carried never comes back to "
        "the tray, and the page's Sent tab still says what became of it; the delete closes each open one for good, "
        "and an answered send keeps the writer's redacted reply"
    ),
    "factory_work_items": "the work item stays, with the agent that started it",
    "factory_work_item_members": "the work item keeps its agents, whose pending plan wording goes with their records",
    "factory_work_item_prompts": "the work item's record of each start line",
    "factory_coordinator_suggestions": (
        "the coordinator's suggestion belongs to its work item or to-do, which it goes with, and names the "
        "coordinator only by its session"
    ),
    "factory_pull_requests": "pull requests stay and keep updating",
    "factory_worktrees": "working folders, which hold the work rather than records of it",
    "factory_worktree_ports": "the ports the agent's working folder serves on, numbers that hold no record of its work",
    "factory_branch_leases": (
        "the branches the agent holds as their writer until End agent releases them, which hold no record of its work"
    ),
    "factory_branch_worktrees": (
        "the branch folders the agent holds as their writer until its exit or End agent releases them, which hold "
        "no record of its work"
    ),
    "factory_branch_volumes": (
        "the cloud volumes of the work item's branches, with the ids that stop the pod a volume is mounted in, which "
        "hold no record of the agent's work"
    ),
})

#: A Codex thread id names its rollout file. Anything else is never put in a glob.
_THREAD_ID = re.compile(r"[A-Za-z0-9-]{1,128}")

#: The mark in a Code root's Codex thread index (``persistent_home``) that a
#: scrub of Codex's stores is owed. It is written before Codex deletes a
#: thread and removed once a scrub comes out clean, so a scrub that found a
#: store busy runs again at the next start, before any Codex process starts
#: (``remove_ended_engine_files``).
SCRUB_PENDING = ".scrub-pending"


class CodeRoot(NamedTuple):
    """A store's Code root, and the coding service this process runs on it.

    Only the served store can have a service. Another store of the account
    has its Code tasks as files only.
    """

    root: Path
    service: CodingService | None


class OtherStore(NamedTuple):
    """Another store of the account, whose marker the start of the served
    store applies (``_apply_store_marker``).

    No process runs on that store now, although an engine agent nobody ended
    still has an open launch, since a quit closes none. The store's Code
    tasks are files in ``coding_root``, on which no coding service runs. An
    organization's store and the account root serve again, and their engine
    agents with it, so a marked engine agent there keeps its Code task until
    it stops, as in the served store. In a store no process serves again
    (``never_served``), every marked engine agent's Code task goes, whatever
    its state and launch.
    """

    #: The store's folder, which holds its database.
    folder: Path
    #: Whether the folder is the account root, which ``COWORK_HOME`` names and
    #: which may be a link. A store under ``ORGS_FOLDER`` is never reached
    #: through one (``_account_stores``), so its folder opens without following one.
    account_root: bool = False
    #: No process serves the store again: a quarantine bucket other than the
    #: one the spawning desktop process can serve (``process_quarantine_bucket``),
    #: or a store under ``ORGS_FOLDER`` whose marker says so
    #: (``PendingRecordsDelete.served_again``), never the account root.
    never_served: bool = False
    #: The quarantine bucket the spawning desktop process makes, which that
    #: process can serve again, so its marker's ``served_again`` never makes
    #: it ``never_served``.
    process_bucket: bool = False

    @property
    def coding_root(self) -> Path:
        return self.folder / STORE_CODING_FOLDER

    @property
    def store_folder(self) -> str:
        """How a log line names the store: its folder from the account root."""
        return _store_folder(folder=self.folder, account_root=self.account_root)

    def pinned(self) -> AbstractContextManager[PinnedDir]:
        """The store's folder, opened as a pinned directory."""
        return pinned_dir(self.folder, nofollow_base=not self.account_root)


def _store_folder(*, folder: Path, account_root: bool) -> str:
    """A store's folder from the account root, as the marker's log lines name it: ``.`` for the account root
    itself, and ``orgs/<name>`` for a store in its ``ORGS_FOLDER``. An organization id or a bucket's random
    name, never a secret."""
    return "." if account_root else f"{ORGS_FOLDER}/{folder.name}"


class RecordsDeleteRefused(Exception):
    """The row route refused: the reason is its 404 or 409 detail."""

    def __init__(self, reason: RecordsDeleteRefusal) -> None:
        super().__init__(reason)
        self.reason: RecordsDeleteRefusal = reason


class RecordsDeleteCleanupFailed(Exception):
    """A records delete committed, and its scrub or a step after the commit failed.

    The records are gone. ``__cause__`` holds the first failure, and the
    failed steps are logged one by one (``_after_delete``). Both routes answer
    it with 500 ``RECORDS_DELETE_CLEANUP_FAILED``, so desktop main knows the
    delete happened, and a retry of the delete runs the scrub and the steps
    again. A failure before or during the commit raises as it is, and the
    route answers an ordinary 500.
    """

    def __init__(self, *, scrubbed: bool) -> None:
        super().__init__("a records delete committed, and its scrub or a step after the commit failed")
        #: The scrub after the commit came out clean, so only a step after it failed.
        self.scrubbed = scrubbed


def _error_class(error: BaseException) -> str:
    """The class a log line names for ``error``: for a delete that committed, the class of the failure after
    the commit, which says what went wrong."""
    if isinstance(error, RecordsDeleteCleanupFailed) and error.__cause__ is not None:
        return type(error.__cause__).__name__
    return type(error).__name__


class SessionDeletion(BaseModel):
    """What one session's delete removed, for its log line and the steps after the commit."""

    model_config = ConfigDict(frozen=True)

    session_id: str
    user_id: str
    work_item_id: str | None
    #: The harness the agent's row or record names; None when it has neither.
    harness: Harness | None
    #: Its launch was open, so it kept the launch and got an empty record.
    live: bool
    #: Its row is stopped or ended (``INACTIVE_SESSION_STATES``), whatever its launch.
    inactive: bool = False
    #: An earlier delete already removed the engine agent's Code task, and
    #: the agent recorded nothing since, so this delete marks nothing again.
    engine_files_gone: bool = False
    #: The closed launch the delete removed, whose hosted tokens are revoked after the commit.
    closed_launch_seq: int | None = None
    #: Rows removed from every table apart from the event stream.
    deleted_rows: int
    deleted_events: int
    #: The work items whose rollups the caller recounts once, after every
    #: session of its delete (``_delete_sessions``).
    work_item_ids: frozenset[str] = frozenset()
    #: Only the run's attributed item can lose part of its Close snapshot.
    deleted_run_item_id: str | None = None
    #: It is a sub-session that no relaunch can bring back, so the Git references that keep its commits and files go
    #: after the commit (``worktrees.forget_kept_work``).
    drops_kept_work: bool = False

    @property
    def deleted_anything(self) -> bool:
        return bool(self.deleted_rows or self.deleted_events)

    def skill_snapshot_now(self, *, other_store: OtherStore | None) -> bool:
        """Release a hosted or Anton snapshot when its launch is gone or its store is permanently offline."""
        never_served = other_store is not None and other_store.never_served
        return (self.harness in HOSTED_HARNESSES or self.harness == "anton") and (not self.live or never_served)

    def engine_files_now(self, *, other_store: OtherStore | None) -> bool:
        """A Codex · MindsHub agent loses its Code task after the commit when nothing uses it: when it is
        stopped or ended, open launch or not, when it has no open launch, and in a store no process serves
        again in any state (``OtherStore.never_served``). One whose task an earlier delete removed is left."""
        never_served = other_store is not None and other_store.never_served
        return (
            self.harness == "codex_engine" and not self.engine_files_gone
            and (self.inactive or not self.live or never_served)
        )


def refuse_deleted_engine_thread(*, db_uri: str, session_id: str) -> None:
    """Raise ``EngineRecordsDeleted`` when the session is a Codex · MindsHub
    agent whose records were deleted, so nothing continues its thread.

    A delete removes a stopped engine agent's Code task and Codex thread with
    its records, and the agent's row says ``records_deleted`` until a new
    launch. A removal that failed keeps the task and its mark until a later
    End or start retries it, and the agent can't continue meanwhile, since
    the retry deletes whatever it records. Code calls this before it admits a
    turn (``CodingService._submit_turn``) and before it opens or forks a
    task's runtime (``RuntimeManager.open_locked`` and ``fork_thread``), the
    only ways to continue a thread. A session with no Agents row, as any Code
    task outside the Factory, passes.
    """
    with read_transaction(db_uri=db_uri) as session:
        stored = session.get(FactorySessionRow, session_id)
        row = SessionProjection.model_validate(stored.projection) if stored is not None else None
    if row is not None and row.engine_thread_deleted:
        raise EngineRecordsDeleted()


class DeletionLine(BaseModel):
    """One line of ``DELETIONS_LOG``: ids, the operation and the time, never a value."""

    model_config = ConfigDict(frozen=True)

    operation: RecordsOperation
    session_id: str
    work_item_id: str | None
    user_id: str
    at: AwareDatetime


def delete_session_records(*, session: Session, session_id: str, user_id: str) -> SessionDeletion | None:
    """Delete one session's records inside the caller's ``delete_transaction``.

    The caller checks that ``user_id`` owns the session, and recounts the
    work items the deletion names (``SessionDeletion.work_item_ids``) once
    its sessions are done (``_delete_sessions``). Only that user's events of
    the session go. Sets ``records_deleted`` on the agent's row when the row
    is stopped or ended, and never on a running row. Marks every Codex ·
    MindsHub agent's row for the removal of its engine files, which clears
    the mark once they are gone and sets ``records_deleted`` then
    (``_engine_files_removed``): after the commit for a stopped or ended
    agent, one with no open launch, and every one in a store no process
    serves again (``OtherStore.never_served``), whatever its state, and once
    it stops for a running one. Adds the deleted record's branch facts to the
    agent's row, reseeded or not, since a reseeded record starts at the
    launch. For an open launch, it drops the row's turn index, keeps the
    index of a turn the agent may still run for a Stop, and moves a Working
    row to idle (``without_deleted_turns``). Closes for good each of the
    Library tray's sends to the agent that may still change
    (``tray_joins.close_sends_at_records_delete``), and, for an open launch,
    each of the agent's queued text sends, whose closed records stay
    (``send_records.close_send_records_at_records_delete``).

    Called again for an agent that recorded nothing since, it deletes
    nothing more. An agent with no open launch has nothing left, and an
    engine agent whose Code task an earlier delete removed isn't marked
    again (``SessionDeletion.engine_files_gone``). An agent whose launch is
    still open gets None and no change: it keeps the empty record, run rollup,
    MindsHub read mark and conversation the earlier delete seeded, and the
    text-send records it closed, so a second Delete all, or a marker
    applied again before its store served, neither deletes nor logs that
    agent again (``_only_the_seed_left``). Whatever an agent recorded since
    the earlier call goes, so a marker goes once its delete committed
    (``apply_pending_records_delete``).
    """
    stored = session.get(FactorySessionRow, session_id)
    if stored is not None and stored.user_id != user_id:
        stored = None
    row = SessionProjection.model_validate(stored.projection) if stored is not None else None
    record_row = FactorySessionRecordRow
    record = session.exec(select(
        record_row.work_item_id, record_row.agent, record_row.user_id, record_row.project_id, record_row.started_at,
        record_row.repo, record_row.branch, record_row.confirmed_worktrees, record_row.record_version,
        record_row.anton_mindshub_used,
    ).where(record_row.session_id == session_id)).first()
    harness = row.harness if row is not None else record.agent if record is not None else None
    branch_facts = kept_owner = None
    if record is not None:
        branch_facts = RecordBranchFacts(
            repo=record.repo, branch=record.branch, confirmed_worktrees=record.confirmed_worktrees,
        )
    if record is not None and record.work_item_id is not None and record.user_id == user_id:
        kept_owner = KeptBranchOwner(
            session_id=session_id, user_id=record.user_id, project_id=record.project_id,
            work_item_id=record.work_item_id, started_at=record.started_at, repo=record.repo, branch=record.branch,
            confirmed_worktrees=record.confirmed_worktrees,
        )
    deleted_run_item_id = measurement_work_item_id(session=session, session_id=session_id)
    work_item_ids = {deleted_run_item_id}
    if record is not None:
        work_item_ids.add(record.work_item_id)
    launch_state = last_launch_state_in_transaction(session=session, session_id=session_id)
    launch_open = launch_state is not None and launch_state[1]
    kept_launch = closed_launch = None
    if launch_state is not None and launch_state[0].user_id == user_id:
        if launch_state[1]:
            kept_launch = launch_state[0]
        else:
            closed_launch = launch_state[0]

    agent_events = sa.and_(
        FactoryEventRow.session_id == session_id, FactoryEventRow.user_id == user_id,
        col(FactoryEventRow.kind).not_like("ask.%"), col(FactoryEventRow.kind).not_in(KEPT_EVENT_KINDS),
    )
    if kept_launch is not None:
        agent_events = sa.and_(agent_events, FactoryEventRow.seq != kept_launch.seq)
    doomed_seqs = select(FactoryEventRow.seq).where(agent_events)

    rule_turns, change_turns = FactoryRuleTurn.__table__, FactoryChangeTurn.__table__
    submissions = FactoryPromptSubmission.__table__
    receipts, windows, slices = ClaudeHookReceipt.__table__, ClaudeHookWindow.__table__, rollups.slices
    # The window's submitted prompts hang off a launch. A kept launch keeps
    # its other bookkeeping, but its prompts are the agent's records.
    submitted_to = submissions.c.launch_seq.in_(doomed_seqs)
    if kept_launch is not None:
        submitted_to = sa.or_(submitted_to, submissions.c.launch_seq == kept_launch.seq)
    # The rule and change turns go before the events their foreign keys name.
    doomed = [
        *(_SessionRows(table=turns, where=sa.or_(turns.c.session_id == session_id, turns.c.turn_seq.in_(doomed_seqs)))
          for turns in (rule_turns, change_turns)),
        _SessionRows(table=submissions, where=submitted_to),
        _SessionRows(table=receipts, where=receipts.c.launch_seq.in_(doomed_seqs)),
        # A kept launch keeps its own polling intervals; an earlier launch's go with that launch.
        _SessionRows(
            table=windows, where=sa.and_(windows.c.session_id == session_id, windows.c.launch_seq.in_(doomed_seqs)),
        ),
    ]
    for name in _SESSION_TABLES:
        table = FACTORY_METADATA.tables[name]
        where = table.c.session_id == session_id
        if name == "factory_send_records" and launch_open:
            # Desktop main may still hold the text sends an earlier delete closed in its queue.
            where = sa.and_(where, table.c.records_deleted_at.is_(None))
        doomed.append(_SessionRows(table=table, where=where))
    if not launch_open:
        # Every reader of a launch's bookkeeping starts from the launch, which goes below.
        for name, launch_table in LAUNCH_TABLES.items():
            table = FACTORY_METADATA.tables[name]
            doomed.append(_SessionRows(table=table, where=table.c[launch_table.key] == session_id))
    doomed.append(_SessionRows(
        table=slices, where=sa.and_(slices.c.scope.in_(("turn", "run")), slices.c.scope_id == session_id),
    ))

    # A live writer can submit a new estimate after a reseed, before it opens another ask or emits an event.
    # Past asks retain their own wording. A future plan must use an estimate from the new record.
    cleared_estimate = _execute(session=session, statement=sa.update(FactoryWorkItemMember).where(
        FactoryWorkItemMember.session_id == session_id, col(FactoryWorkItemMember.estimate_text).is_not(None),
    ).values(estimate_text=None))
    if not cleared_estimate and kept_launch is not None and _only_the_seed_left(
        session=session, row=row, record_version=record.record_version if record is not None else None,
        anton_mindshub_used=record is not None and record.anton_mindshub_used,
        launch_seq=kept_launch.seq, agent_events=agent_events, doomed=doomed,
    ):
        return None

    deleted_mark_seq = session.exec(
        select(FactoryMindshubRead.mark_seq).where(FactoryMindshubRead.session_id == session_id)
    ).first()
    # Claude Code keeps the conversation the deleted record counted, so the reseeded record opens on it. The Stop
    # of a turn whose start goes reads from the row whether the turn may run at an effort level of its own.
    kept_conversation, turn_at_own_level = None, True
    if kept_launch is not None and kept_launch.harness == "claude_code":
        kept_conversation = kept_conversation_in_transaction(session=session, session_id=session_id)
        if row is not None and row.stop_turn_index is not None:
            turn_at_own_level = may_run_at_its_own_level(
                db=session, session_id=session_id, launch_seq=kept_launch.seq, turn_index=row.stop_turn_index,
            )
    forget_passage(session=session, session_id=session_id, user_id=user_id)
    # The tray's open sends to the agent would wait for prompts and turns that go below.
    close_sends_at_records_delete(session=session, session_id=session_id, user_id=user_id)
    # Desktop main may still type a queued text send, so its record stays, closed and without its text.
    closed_records = (
        close_send_records_at_records_delete(session=session, session_id=session_id) if launch_open else 0
    )
    deleted = closed_records + sum(
        _execute(session=session, statement=sa.delete(rows.table).where(rows.where)) for rows in doomed
    )
    # The ORM form of these two deletes drops any loaded row from the session,
    # so the reseed below can add the record again under the same key.
    deleted += _execute(session=session, statement=sa.delete(FactorySessionRecordRow).where(
        FactorySessionRecordRow.session_id == session_id,
    ))
    deleted_events = _execute(session=session, statement=sa.delete(FactoryEventRow).where(agent_events))

    reseeded = kept_launch is not None and reseed_session_record(
        session=session, launch=kept_launch, branch_facts=branch_facts, conversation=kept_conversation,
    )
    if reseeded:
        ensure_session_rollups(session=session, session_id=session_id)
        work_item_ids.add(measurement_work_item_id(session=session, session_id=session_id))
        if kept_launch.harness == "anton":
            # The chat retains its gateway ID. A new observer records unique dispatch traces for this generation.
            session.get(FactorySessionRecordRow, session_id).anton_usage_after = datetime.now(UTC)
        if deleted_mark_seq is not None:
            number_past_deleted_mark(session=session, session_id=session_id, deleted_mark_seq=deleted_mark_seq)

    inactive = row is not None and row.state in INACTIVE_SESSION_STATES
    engine_files_gone = (
        row is not None and row.harness == "codex_engine" and row.records_deleted and not row.engine_files_pending
        and not deleted and not deleted_events
    )
    if stored is not None and row is not None:
        # The record is gone, and a reseeded one starts at the launch, so the deleted record's branch facts and
        # its own start stay where the pull request reads find them.
        kept_owners = row.kept_branch_owners
        if kept_owner is not None and kept_owner not in kept_owners:
            kept_owners = [*kept_owners, kept_owner]
        # Validated, so a value of the wrong type fails the delete rather than reaching the stored projection.
        updated = SessionProjection.model_validate({
            **row.model_dump(exclude_computed_fields=True),
            "records_deleted": row.records_deleted or inactive,
            # A running engine agent's files wait until it stops, and the others' go after the commit. The mark
            # stays until they are gone, so a start removes them after a removal that failed, even when a retry
            # of the delete no longer finds the agent.
            "engine_files_pending": row.engine_files_pending or (row.harness == "codex_engine" and not engine_files_gone),
            "kept_branch_owners": kept_owners,
            "reseeded_launch_seq": kept_launch.seq if reseeded else row.reseeded_launch_seq,
            # A Resume relaunches the agent's launch, and an agent with no open launch keeps none.
            "action_code": None if kept_launch is None and row.action_code == "resume" else row.action_code,
            # Read for the row's ``stop_turn_index``, the only turn ``without_deleted_turns`` keeps as
            # ``deleted_turn_index``.
            "deleted_turn_at_own_level": turn_at_own_level,
        })
        if kept_launch is not None:
            updated = without_deleted_turns(updated, at=datetime.now(UTC))
        if updated != row:
            stored.projection = updated.model_dump(mode="json", exclude_computed_fields=True)
            session.add(stored)

    return SessionDeletion(
        session_id=session_id, user_id=user_id,
        work_item_id=record.work_item_id if record is not None else row.work_item_id if row is not None else None,
        harness=harness, live=kept_launch is not None, inactive=inactive, engine_files_gone=engine_files_gone,
        deleted_rows=deleted, deleted_events=deleted_events,
        closed_launch_seq=closed_launch.seq if closed_launch is not None else None,
        work_item_ids=frozenset(work_item_ids - {None}),
        deleted_run_item_id=deleted_run_item_id,
        drops_kept_work=inactive and kept_launch is None and row is not None and row.sub_session is not None,
    )


class _SessionRows(NamedTuple):
    """One table's rows of a session that a delete removes."""

    table: sa.Table
    where: sa.ColumnElement[bool]


def _only_the_seed_left(
    *, session: Session, row: SessionProjection | None, record_version: int | None, launch_seq: int,
    agent_events: sa.ColumnElement[bool], doomed: Sequence[_SessionRows], anton_mindshub_used: bool,
) -> bool:
    """Whether an earlier delete seeded the empty session record and run rollup of the open launch
    ``launch_seq`` (``SessionProjection.reseeded_launch_seq``), and the agent recorded nothing since.

    A seeded record starts at ``record_version`` 1, and each later write to
    it raises the version. Nothing else of the agent's is left to delete: no
    event apart from its launch and the kinds a delete keeps, and no row in a
    table the delete removes from, apart from the run rollup, the MindsHub
    read mark and the conversation the seed made (``_SEEDED_TABLES``).
    """
    if row is None or row.reseeded_launch_seq != launch_seq or record_version != 1 or anton_mindshub_used:
        return False
    checks = [select(FactoryEventRow.seq).where(agent_events)]
    for rows in doomed:
        where = rows.where
        if rows.table.name == "factory_mindshub_reads":
            # A reseeded mark is empty. A new Claude proxy visit records its billing identity there.
            where = sa.and_(where, rows.table.c.claude_proxy_origin.is_not(None))
        elif rows.table.name == "factory_run_rollups":
            # A Close after a live reseed may have frozen a new contribution, even zero.
            where = sa.and_(where, rows.table.c.work_item_close_seconds.is_not(None))
        elif rows.table.name in _SEEDED_TABLES:
            continue
        checks.append(sa.select(sa.literal(1)).select_from(rows.table).where(where))
    return not any(session.execute(check.limit(1)).first() is not None for check in checks)


def _execute(*, session: Session, statement: sa.Executable) -> int:
    return session.execute(statement).rowcount


def delete_agent_records(*, db_uri: str, user_id: str, session_id: str) -> None:
    """The row's Delete records: one stopped or ended agent's records.

    Raises ``RecordsDeleteRefused("unknown_agent")`` for a session with no
    Agents row of ``user_id``'s, checked first, and ``"agent_running"`` for a
    row that isn't stopped or ended, with nothing deleted.
    """

    def delete(session: Session) -> list[SessionDeletion]:
        stored = session.get(FactorySessionRow, session_id)
        if stored is None or stored.user_id != user_id:
            raise RecordsDeleteRefused("unknown_agent")
        if SessionProjection.model_validate(stored.projection).state not in INACTIVE_SESSION_STATES:
            raise RecordsDeleteRefused("agent_running")
        return _delete_sessions(session=session, user_id=user_id, session_ids=[session_id])

    _delete_and_clean_up(db_uri=db_uri, operation="row", served=True, other_store=None, delete=delete)


def delete_all_records(*, db_uri: str, user_id: str) -> None:
    """Settings' Delete all: every one of ``user_id``'s agents' records in this store.

    Running agents keep running, take the live path, and their rows get no flag.
    """
    _delete_all(db_uri=db_uri, user_id=user_id, operation="all", served=True)


def apply_pending_records_delete(*, db_uri: str) -> bool:
    """Apply the served store's ``PENDING_RECORDS_DELETE_MARKER``, and remove
    it once its delete committed and the scrub after the commit came out clean.

    It deletes the records of the sessions the store had when the person
    asked (``requested_at``), so a session that started later, as after a
    marker that failed at an earlier start, keeps its records. Returns False
    when the store has no marker. Raises when the marker can't be read or the
    delete fails. The marker stays only when the delete's transaction or its
    scrub failed, so the next start applies it again. A step after the
    commit that fails, such as an engine agent's Code task a held file keeps,
    still removes the marker: the store serves next, and the same sessions'
    later records would go if the marker applied again. That step is retried
    without the marker, since the agent's row keeps ``engine_files_pending``
    for every start's ``remove_ended_engine_files``. The start's own backups
    stay, since a later failure in that start restores from them. Another
    store's marker goes through ``_apply_store_marker``.
    """
    database = sqlite_database_file(db_uri=db_uri)
    if database is None:
        return False
    with pinned_dir(database.parent) as folder:
        pending = _pending_records_delete(folder=folder)
    if pending is None:
        return False
    marker = database.with_name(PENDING_RECORDS_DELETE_MARKER)
    try:
        _delete_all(
            db_uri=db_uri, user_id=pending.user_id, operation="marker", served=False,
            existing_at=pending.requested_at,
        )
    except RecordsDeleteCleanupFailed as failure:
        if failure.scrubbed:
            _remove_marker(marker=marker)
        raise
    _remove_marker(marker=marker)
    return True


def _pending_records_delete(*, folder: PinnedDir) -> PendingRecordsDelete | None:
    """The body of the marker in a store's ``folder``, or None when the store has no marker.

    Raises when it can't be read or parsed. The read follows no link and
    reads only a regular file, with an open that never waits
    (``read_record_bytes``), so a FIFO at the marker's name fails that store's
    marker instead of holding the start before the port binds.
    """
    try:
        body = read_record_bytes(directory=folder, name=PENDING_RECORDS_DELETE_MARKER, limit=MARKER_MAX_BYTES)
    except FileNotFoundError:
        return None
    return PendingRecordsDelete.model_validate_json(body)


def _remove_marker(*, marker: Path) -> None:
    """Remove a store's marker, trying again while a Windows scanner holds the file for a moment."""
    retry_while_file_is_held(operation=partial(marker.unlink, missing_ok=True))


def apply_pending_records_delete_at_start(*, db_uri: str) -> None:
    """At a start, before the server serves: apply this store's pending
    marker and the account's other stores' markers, truncate the WAL once, and
    remove the files ended engine agents still wait on.

    Each step runs on its own, and one that fails logs its error's class
    while the start goes on to serve. A marker whose delete or scrub fails stays for the next start. The
    checkpoint copies the WAL into the database and empties it, so nothing an
    earlier process deleted stays in the WAL file; one that fails is left for
    the next start's.
    """
    try:
        apply_pending_records_delete(db_uri=db_uri)
    except Exception as error:
        logger.error(
            "This store's pending records delete failed",
            extra={"event": "factory_records_marker_failed", "error_class": _error_class(error)},
        )
    # This store's own marker goes first: it is the store the person is about
    # to use, so no other store's failure or wait holds its delete back. The
    # account's other stores come next. Each is its own database with its own
    # Code root, so none of them writes this store's WAL or touches its Code
    # tasks, and this store's checkpoint and engine sweep still run last, after
    # every write this start makes to this store.
    try:
        _apply_account_markers(db_uri=db_uri)
    except Exception as error:
        logger.error(
            "The account's other stores could not be found; their markers stay for a later start",
            extra={"event": "factory_records_marker_failed", "error_class": type(error).__name__},
        )
    try:
        checkpoint_truncate(db_uri=db_uri)
    except Exception as error:
        logger.error(
            "The start's WAL checkpoint failed; the next start tries again",
            extra={"event": "factory_start_checkpoint_failed", "error_class": type(error).__name__},
        )
    try:
        remove_ended_engine_files(db_uri=db_uri)
    except Exception as error:
        logger.error(
            "The ended engine agents' files could not be read; the next start tries again",
            extra={"event": "factory_engine_files_sweep_failed", "error_class": type(error).__name__},
        )


def _apply_account_markers(*, db_uri: str) -> None:
    """Apply the marker of each of the account's other stores (``_account_stores``).

    Desktop main leaves a marker beside each of the account's stores that
    wasn't serving at a Delete all. A quarantine bucket, or an organization
    the person left (``PendingRecordsDelete.served_again``), is never served
    again, so its marker applies only here (``OtherStore.never_served``).
    The one exception is the bucket that the desktop process which spawned
    this sidecar makes (``process_quarantine_bucket``): that process can
    serve it again, so it counts as an organization's store, not as a
    bucket, whatever its marker says (``OtherStore.process_bucket``). Each
    store runs on its own, from the look for its marker to
    ``_apply_store_marker``: one that fails, such as a folder this process
    can't read, logs its error's class and its folder and keeps its marker,
    and the start goes on to the next store. A folder that can't be listed
    skips only the stores in it (``_account_stores``). Both lineages'
    revision scripts are read once, for the first marked store, and serve
    every store's look.
    """
    database = sqlite_database_file(db_uri=db_uri)
    if database is None:
        return
    served = database.parent.resolve()
    root = cowork_home()
    live_bucket = process_quarantine_bucket()
    scripts: LineageScripts | None = None
    for store in _account_stores(root=root):
        try:
            if store.resolve() == served or not (store / PENDING_RECORDS_DELETE_MARKER).exists():
                continue
            in_orgs = store != root
            process_bucket = in_orgs and store.name == live_bucket
            bucket = in_orgs and store.name.startswith(QUARANTINE_PREFIX) and not process_bucket
            scripts = scripts or lineage_scripts(db_uri=db_uri)
            _apply_store_marker(
                other_store=OtherStore(
                    folder=store, account_root=not in_orgs, never_served=bucket, process_bucket=process_bucket,
                ),
                scripts=scripts,
            )
        except Exception as error:
            logger.error(
                "Another store's pending records delete failed",
                extra={"event": "factory_records_marker_failed", "error_class": _error_class(error),
                       "store_folder": _store_folder(folder=store, account_root=store == root)},
            )


def _account_stores(*, root: Path) -> list[Path]:
    """The account root and each folder in its ``ORGS_FOLDER``, as desktop main lists them.

    The account root may be a link, since ``COWORK_HOME`` names it
    (``OtherStore.account_root``). A link, or a junction on Windows, in its
    ``ORGS_FOLDER`` is never followed, nor that folder itself if it is one: a
    store there is a real folder of the account (``store_folders``, which the
    overlap checks' listing of the other stores shares). An ``ORGS_FOLDER``
    that can't be listed skips only the stores in it, and an entry that can't
    be checked skips only that entry. Each logs ``factory_records_marker_failed``
    with its error's class, and the account root's own store is always listed.
    """

    def unlisted(error: OSError, folder: Path) -> None:
        logger.error(
            "An account folder could not be listed; the markers of the stores it holds stay for a later start",
            extra={"event": "factory_records_marker_failed", "error_class": type(error).__name__,
                   "store_folder": folder.relative_to(root).as_posix()},
        )

    return [root, *store_folders(folder=root / ORGS_FOLDER, unlisted=unlisted)]


def _apply_store_marker(*, other_store: OtherStore, scripts: LineageScripts | None = None) -> None:
    """Apply another store's marker on that store's database and Code root,
    then remove the Code tasks its marked engine agents still have.

    No coding service runs on that store's Code root, so a marked engine
    agent's thread goes through a short-lived app-server. Its Code task goes
    once it is stopped or ended, and in a store no process serves again
    (``OtherStore.never_served``, which the marker's ``served_again`` can
    also set, apart from the bucket the spawning process makes) whatever its
    state and launch. The marker stays until no engine agent of the store
    waits on that removal and Codex's stores of the store's Code root owe no
    scrub (``SCRUB_PENDING``), so a later start tries a removal or a scrub
    that failed again: nothing else revisits a store that is never served
    again. No process serves the store between two of these starts, so a
    marker applied again finds nothing its sessions recorded since; the
    store's own start applies it before it serves, and removes it once its
    delete committed (``apply_pending_records_delete``). Once the delete
    committed, the copies of the store's database that hold the deleted
    records go as a step after the delete (``_remove_store_copies`` in
    ``_after_delete``), whatever the other steps do. A store that desktop
    main still owes a restore (``_restore_owed``) keeps its marker for a
    start after that restore. A store the factory lineage has never run on
    holds no factory record, so its copies and its marker go. A store that no
    process serves again whose lineages have revisions to apply has its
    marker applied on a copy brought to this build's heads
    (``_delete_on_a_migrated_copy``), after SQLite rolls back a journal a
    build without the connection rules left there, since nothing else does.
    Any other store whose lineages aren't both at this build's heads keeps
    its marker for a start of its own, and so does a store a newer build
    migrated or that the app's chain has never run on (``store_schema``,
    which reads ``scripts`` when the caller has them): an organization's
    store, the account root or the bucket the spawning process can still
    serve, migrated here, could stand newer than a build the updater rolls
    back to. Each logs the deferral with the store's folder. What an earlier
    start's copy left goes first (``remove_cut_off_copy``). The store's
    connections close afterwards, so no file of it stays open.
    """
    store = other_store.folder
    database = store / STORE_DATABASE
    if database.is_symlink() or not database.is_file():
        return
    with other_store.pinned() as folder:
        remove_cut_off_copy(folder=folder, database_name=STORE_DATABASE)
        owed = _restore_owed(database=database, folder=folder)
    if owed:
        logger.warning(
            "Another store's pending records delete waits for the restore desktop main owes that store",
            extra={"event": "factory_records_marker_deferred", "store_folder": other_store.store_folder},
        )
        return
    with other_store.pinned() as folder:
        pending = _pending_records_delete(folder=folder)
    if pending is None:
        return
    marker = database.with_name(PENDING_RECORDS_DELETE_MARKER)
    # Desktop main writes served_again false only for a store under ORGS_FOLDER, and the account root serves again.
    if not pending.served_again and not other_store.process_bucket and not other_store.account_root:
        other_store = other_store._replace(never_served=True)
    if other_store.never_served:
        roll_back_hot_journal(database=database)
    db_uri = f"sqlite:///{database}"
    schema = store_schema(database=database, db_uri=db_uri, scripts=scripts)
    if schema == "no_factory_lineage":
        _remove_store_copies(other_store=other_store)
        _remove_marker(marker=marker)
        logger.warning(
            "Another store's pending records delete found no factory records there; its marker goes",
            extra={"event": "factory_records_marker_cleared", "store_folder": other_store.store_folder},
        )
        return
    on_a_copy = other_store.never_served and schema == "behind"
    if schema != "at_heads" and not on_a_copy:
        logger.warning(
            "Another store's pending records delete waits for a start that migrates that store",
            extra={"event": "factory_records_marker_deferred", "store_folder": other_store.store_folder},
        )
        return
    try:
        if on_a_copy:
            deletions = _delete_on_a_migrated_copy(store=store, pending=pending)
            _after_delete(db_uri=db_uri, operation="marker", deletions=deletions, served=False, other_store=other_store)
        else:
            _delete_all(
                db_uri=db_uri, user_id=pending.user_id, operation="marker", served=False,
                existing_at=pending.requested_at, other_store=other_store,
            )
        remove_ended_engine_files(db_uri=db_uri, other_store=other_store)
        if _waiting_engine_agents(db_uri=db_uri, other_store=other_store) or _scrub_owed(
            code_root=_code_root(other_store=other_store),
        ):
            logger.warning(
                "Another store's engine agents still have Code tasks or Codex stores to scrub; its marker stays "
                "for a later start",
                extra={"event": "factory_records_marker_kept", "store_folder": other_store.store_folder},
            )
            return
        _remove_marker(marker=marker)
    finally:
        dispose_engines_for(db_uri=db_uri)


def _remove_store_copies(*, other_store: OtherStore) -> None:
    """Remove the copies of another store's database that still hold the records its marker deleted.

    The factory's backup and the app's migration copy go through
    ``_remove_backup_copies``, which keeps the app's copy while its restore
    intent exists. The factory's restore copy goes when no companion is set
    aside, and each set-aside companion goes when that copy is gone. Neither
    is a copy a restore can still put back, since ``_restore_owed`` found
    none owed, and desktop main restores only a backup its current start of
    that store wrote (``backupFromThisStart`` in its restore-guard.ts, and
    ``copyAtSpawn`` in its migration-backup.ts). What a start that applied a
    bucket's marker on a migrated copy left goes too
    (``remove_cut_off_copy``). Each removal runs whatever another does, and
    the first that raised raises once all ran, so the marker stays and a
    later start tries again.
    """
    database = other_store.folder / STORE_DATABASE
    restore_copy = database.with_name(database.name + RESTORE_TEMP_SUFFIX)
    set_aside = [database.with_name(database.name + suffix + SET_ASIDE_SUFFIX) for suffix in SQLITE_COMPANION_SUFFIXES]

    def remove_cut_off_copy_of_store() -> None:
        with other_store.pinned() as folder:
            remove_cut_off_copy(folder=folder, database_name=STORE_DATABASE)

    def remove_restore_copy() -> None:
        if not any(path.exists(follow_symlinks=False) for path in set_aside):
            restore_copy.unlink(missing_ok=True)

    def remove_set_aside() -> None:
        if not restore_copy.exists(follow_symlinks=False):
            _run_each(removals=[partial(path.unlink, missing_ok=True) for path in set_aside])

    _run_each(removals=[
        remove_cut_off_copy_of_store, partial(_remove_backup_copies, db_uri=f"sqlite:///{database}"),
        remove_restore_copy, remove_set_aside,
    ])


def _run_each(*, removals: Sequence[Callable[[], object]]) -> None:
    """Run every removal whatever another does, and raise the first failure once all ran."""
    failure: Exception | None = None
    for removal in removals:
        try:
            removal()
        except Exception as error:
            failure = failure or error
    if failure is not None:
        raise failure


def _delete_on_a_migrated_copy(*, store: Path, pending: PendingRecordsDelete) -> list[SessionDeletion]:
    """Apply a quarantine bucket's marker on a copy of its database, and
    rename the copy over the database. The caller runs the steps after the
    delete (``_after_delete``) on the database that is then in place.

    The copy (``MIGRATED_COPY``) is one consistent snapshot of the database,
    its WAL's committed pages included, read on a read-only connection, so
    the bucket's own files stay as they are. This build's migration steps
    bring it to both lineages' heads (``migrate_unserved_store``). The
    marker's delete runs on it in one ``delete_transaction``, which appends
    its lines to the bucket's ``DELETIONS_LOG`` before it commits and runs
    ``VACUUM`` and a truncating checkpoint after, and the copy then leaves
    WAL mode, so every page it holds is in the file itself. It is flushed to
    disk, each of
    SQLite's companions of the database goes aside, so none can be played
    onto the copy, and the copy is renamed over the database
    (``_rename_copy_over_database``). A failure before that rename puts the
    companions back and removes the copy, so the bucket's files stay as they
    were, and raises. After the rename, the set-aside companions hold the old
    database's pages, and the caller's step that removes the store's copies
    (``_remove_store_copies``) removes them in the same start, whatever the
    other steps after the delete do. A log line appended before a failure
    names a delete that didn't happen, and the next start's appends another,
    which leaves the log naming every delete that did.
    """
    copy = store / MIGRATED_COPY
    copy_uri = f"sqlite:///{copy}"
    with pinned_dir(store, nofollow_base=True) as folder:
        try:
            write_snapshot(database=store / STORE_DATABASE, folder=folder, name=MIGRATED_COPY)
            migrate_unserved_store(db_uri=copy_uri)
            with delete_transaction(db_uri=copy_uri) as session:
                deletions = _delete_owner_sessions(
                    session=session, db_uri=copy_uri, user_id=pending.user_id, existing_at=pending.requested_at,
                )
                _append_deletions_log(database=store / STORE_DATABASE, operation="marker", deletions=deletions)
            dispose_engines_for(db_uri=copy_uri)
            _leave_wal_mode(database=copy)
            flush_file(folder=folder, name=MIGRATED_COPY)
            _rename_copy_over_database(folder=folder)
        except BaseException:
            dispose_engines_for(db_uri=copy_uri)
            remove_cut_off_copy(folder=folder, database_name=STORE_DATABASE)
            raise
    return deletions


def _leave_wal_mode(*, database: Path) -> None:
    """Fold the WAL into ``database`` and leave WAL mode, so the file alone holds every committed page.

    The next connection with the factory's rules turns WAL on again. Raises
    when another connection keeps the WAL in use.
    """
    connection = sqlite3.connect(database, autocommit=True)
    try:
        (mode,) = connection.execute("PRAGMA journal_mode=DELETE").fetchone()
    finally:
        connection.close()
    if mode != "delete":
        raise sqlite3.OperationalError("the copy's WAL is still in use")


def _rename_copy_over_database(*, folder: PinnedDir) -> None:
    """Rename ``MIGRATED_COPY`` over the store's database.

    Each of SQLite's companions of the database goes aside first, to its name
    plus ``MIGRATED_COPY_SET_ASIDE_SUFFIX``, so none can be played onto the
    copy. While the copy is there, ``remove_cut_off_copy`` puts them back;
    once it is gone, it removes them.
    """
    for suffix in SQLITE_COMPANION_SUFFIXES:
        name = STORE_DATABASE + suffix
        if dir_exists(folder, name):
            dir_replace(folder, name, name + MIGRATED_COPY_SET_ASIDE_SUFFIX)
    flush_folder(folder=folder)
    retry_while_file_is_held(operation=partial(dir_replace, folder, MIGRATED_COPY, STORE_DATABASE))
    flush_folder(folder=folder)


def _restore_owed(*, database: Path, folder: PinnedDir) -> bool:
    """Whether a restore of ``database`` is still open at desktop main, so a marker applied now could be undone
    or could turn that restore into a refusal.

    A start that took a copy, applied the marker and then failed leaves the
    copy, which still holds the records, for desktop main to put back, and
    desktop main writes the marker again first. A marker applied before that
    restore would go, and the restore would bring the records back with no
    marker left. This answers True while the app's restore intent and its copy
    are both there, while the intent names the database as it stands, or while
    the factory's restore copy is there with a companion set aside, whether or
    not desktop main can finish that restore at the store's next spawn
    (``finishOwedRestore`` in its update-logic.ts refuses some of them).

    The app's migration restore renames its copy over the database, and its
    restore intent (``migration_backup_names``) stays until the rename is
    done. An intent with no copy names the copy's identity (``_RestoreIntent``):
    when the database still has that identity, the rename happened, and
    desktop main drops the intent at that store's next spawn. A marker
    applied first would change the database's identity, and desktop main
    would then refuse that store's spawn as ``backup-missing`` for good, so
    the marker waits. When the database's identity differs, or the intent
    can't be read, desktop main refuses the restore whatever happens here,
    and the intent holds no marker back.

    The factory's restore renames ``RESTORE_TEMP_SUFFIX`` over the database
    after it moves SQLite's companions aside (``SET_ASIDE_SUFFIX`` over
    ``SQLITE_COMPANION_SUFFIXES``), so a set-aside file means the swap began.
    Desktop main finishes the swap only while that copy and a set-aside file
    are both there: with no set-aside file it drops the copy, and with no copy
    only deletes are left. The restore marker (``RESTORE_MARKER_SUFFIX``) says
    nothing here, since it stays after a finished or abandoned swap until that
    store's own next start.

    A link at any of these names counts as there. An error other than a
    missing file raises, so a store whose folder can't be read keeps its
    marker.
    """

    def present(name: str) -> bool:
        return database.with_name(name).exists(follow_symlinks=False)

    names = migration_backup_names(database_file=database)
    migration_owed = present(names.restoring) and (
        present(names.backup) or _intent_names_the_database(database=database, folder=folder, intent=names.restoring)
    )
    swap_owed = present(database.name + RESTORE_TEMP_SUFFIX) and any(
        present(database.name + suffix + SET_ASIDE_SUFFIX) for suffix in SQLITE_COMPANION_SUFFIXES
    )
    return migration_owed or swap_owed


#: A value of the restore intent as desktop main reads it (``decimal`` in its migration-backup.ts).
_INTENT_DECIMAL = r"^-?[0-9]{1,20}$"


class _RestoreIntent(BaseModel):
    """The identity of the app's migration copy that desktop main records in its restore intent, each value
    a decimal string (``writeRestoreIntent`` in its migration-backup.ts). A JSON number is refused, as
    desktop main refuses it."""

    model_config = ConfigDict(frozen=True)

    ino: str = Field(pattern=_INTENT_DECIMAL)
    size: str = Field(pattern=_INTENT_DECIMAL)
    mtime_ns: str = Field(alias="mtimeNs", pattern=_INTENT_DECIMAL)


#: The most a restore intent is read up to, desktop main's own limit (``RESTORE_INTENT_MAX_BYTES``).
_RESTORE_INTENT_MAX_BYTES = 4096


def _intent_names_the_database(*, database: Path, folder: PinnedDir, intent: str) -> bool:
    """Whether the app's restore intent ``intent`` names the identity ``database`` has now, as desktop main
    compares them: inode, size and modification time in nanoseconds.

    An intent desktop main can't read names nothing: a link, anything other
    than one regular file, or a body that isn't its JSON. An intent gone
    since the caller looked names nothing either. Any other read error raises.
    """
    try:
        body = read_record_bytes(directory=folder, name=intent, limit=_RESTORE_INTENT_MAX_BYTES)
    except (FileNotFoundError, RecordFileError):
        return False
    except OSError as error:
        if error.errno == errno.ELOOP:
            return False
        raise
    try:
        recorded = _RestoreIntent.model_validate_json(body)
    except ValidationError:
        return False
    found = database.stat(follow_symlinks=False)
    return (found.st_ino, found.st_size, found.st_mtime_ns) == (
        int(recorded.ino), int(recorded.size), int(recorded.mtime_ns),
    )


def _delete_all(
    *, db_uri: str, user_id: str, operation: RecordsOperation, served: bool, existing_at: datetime | None = None,
    other_store: OtherStore | None = None,
) -> None:
    def delete(session: Session) -> list[SessionDeletion]:
        return _delete_owner_sessions(session=session, db_uri=db_uri, user_id=user_id, existing_at=existing_at)

    _delete_and_clean_up(db_uri=db_uri, operation=operation, served=served, other_store=other_store, delete=delete)


def _delete_owner_sessions(
    *, session: Session, db_uri: str, user_id: str, existing_at: datetime | None,
) -> list[SessionDeletion]:
    """Delete the records of each of ``user_id``'s sessions (``_owner_sessions``), and ``user_id``'s hook times,
    inside the caller's transaction on ``db_uri``. With ``existing_at``, only the hook times the sidecar received at
    or before that time go, as only the sessions the store had then do. Without it, as at Settings' Delete all, a
    hook time the timing writer still holds goes too, at its write (``hook_times_deleted_through``)."""
    hook_times = sa.delete(FactoryHookTimingRow).where(col(FactoryHookTimingRow.user_id) == user_id)
    if existing_at is not None:
        hook_times = hook_times.where(col(FactoryHookTimingRow.received_at) <= existing_at)
    else:
        _drop_held_hook_times(session=session, db_uri=db_uri, user_id=user_id, through=datetime.now(UTC))
    session.execute(hook_times)
    return _delete_sessions(
        session=session, user_id=user_id,
        session_ids=_owner_sessions(session=session, user_id=user_id, existing_at=existing_at),
    )


def _drop_held_hook_times(*, session: Session, db_uri: str, user_id: str, through: datetime) -> None:
    """Once the caller's delete commits, have the timing writer drop ``user_id``'s samples received by ``through``.

    The writer reads the time inside its own write, and the store's one writer runs that write before the delete,
    which then removes its rows, or after this commit, so no sample received by then lands after the delete. A
    delete that rolls back drops none."""

    def deleted(_: Session) -> None:
        with _hook_times_deleted_lock:
            _hook_times_deleted[(db_uri, user_id)] = through

    sa.event.listen(session, "after_commit", deleted, once=True)


def hook_times_deleted_through(*, db_uri: str, user_id: str) -> datetime | None:
    """The time through which this process's newest Settings' Delete all of ``user_id``'s records in
    ``db_uri`` removed their hook times, or None when none committed."""
    with _hook_times_deleted_lock:
        return _hook_times_deleted.get((db_uri, user_id))


def _delete_sessions(*, session: Session, user_id: str, session_ids: Sequence[str]) -> list[SessionDeletion]:
    """Delete each session's records (``delete_session_records``) inside the caller's transaction, then
    recount each work item they touched once, from the runs it still has (``rebuild_work_item_rollup``).

    A work item with many agents is recounted once for the whole delete, not
    once per agent, and after the last reseed made its run rollup.
    """
    deletions = []
    for session_id in session_ids:
        deletion = delete_session_records(session=session, session_id=session_id, user_id=user_id)
        if deletion is not None:
            deletions.append(deletion)
    deleted_run_items = {deletion.deleted_run_item_id for deletion in deletions}
    for work_item_id in sorted(set().union(*(deletion.work_item_ids for deletion in deletions))):
        rebuild_work_item_rollup(session=session, work_item_id=work_item_id, deleted_run=work_item_id in deleted_run_items)
    return deletions


def _delete_and_clean_up(
    *, db_uri: str, operation: RecordsOperation, served: bool, other_store: OtherStore | None,
    delete: Callable[[Session], list[SessionDeletion]],
) -> None:
    """Run ``delete`` in one ``delete_transaction``, then the steps after its commit.

    The sessions it deleted from get their lines in ``DELETIONS_LOG`` inside
    the transaction, so an append that fails rolls the delete back, and the
    retry deletes and logs them; a commit that fails after the append leaves
    a line for a delete that didn't happen, the safer error for that log. The
    transaction runs ``VACUUM`` after its commit, which drops every free
    page, also those an older build freed while ``secure_delete`` was off,
    such as a consumed prompt submission's, which can hold the agent's text,
    and then the truncating checkpoint. The steps after the commit also run
    when that scrub failed, since the rows are gone by then. A scrub or a
    step that failed raises ``RecordsDeleteCleanupFailed`` once they ran, so
    the caller knows the delete committed, and a retry runs the scrub and the
    steps again. The scrub's failure is logged with its cause's class.
    """
    scrubbed = True
    first_failure: Exception | None = None
    try:
        with delete_transaction(db_uri=db_uri) as session:
            deletions = delete(session)
            database = sqlite_database_file(db_uri=db_uri)
            if database is not None:
                _append_deletions_log(database=database, operation=operation, deletions=deletions)
    except ScrubFailed as failure:
        logger.error(
            "A records delete committed, and the scrub after it failed",
            extra={"event": "factory_records_scrub_failed", "operation": operation,
                   "error_class": type(failure.__cause__).__name__},
        )
        scrubbed, first_failure = False, failure
    try:
        _after_delete(db_uri=db_uri, operation=operation, deletions=deletions, served=served, other_store=other_store)
    except Exception as error:
        first_failure = first_failure or error
    if first_failure is not None:
        raise RecordsDeleteCleanupFailed(scrubbed=scrubbed) from first_failure


def _owner_sessions(*, session: Session, user_id: str, existing_at: datetime | None = None) -> list[str]:
    """Every session of ``user_id``'s that has a record, an Agents row or a launcher launch.

    With ``existing_at``, only the sessions the store received an event of at
    or before that time.
    """
    record, row, event = FactorySessionRecordRow, FactorySessionRow, FactoryEventRow
    sessions = sa.union(
        select(record.session_id).where(record.user_id == user_id),
        select(row.session_id).where(row.user_id == user_id),
        select(event.session_id).where(
            event.user_id == user_id, event.kind == "session.launching", event.source == "launcher",
            col(event.session_id).is_not(None),
        ),
    )
    owned = set(session.execute(sessions).scalars())
    if existing_at is not None:
        owned &= set(session.exec(select(event.session_id).where(
            event.user_id == user_id, event.received_at <= existing_at, col(event.session_id).is_not(None),
        ).distinct()))
    return sorted(owned)


def _after_delete(
    *, db_uri: str, operation: RecordsOperation, deletions: Sequence[SessionDeletion], served: bool,
    other_store: OtherStore | None,
) -> None:
    """The steps after a delete's commit: the WARNING lines, the closed
    launches' tokens, the skill snapshots no relaunch can use, the engine
    files, the copies of the database and the clients.

    The copies are the served store's backups after a delete it served
    (``_remove_backup_copies``), and another store's copies that still hold
    its deleted rows (``_remove_store_copies``). With no engine agent to
    remove, Codex's stores are scrubbed again when an earlier scrub left
    them unclean (``_scrub_owed_codex_stores``). The served store's own
    marker at a start keeps them, since a later failure in that start
    restores from them. Each step runs on its own: one that raises is logged
    with its class, and the others still run, so no agent's files and no copy
    wait on another step. The first failure raises once every step ran, and
    a retry of the delete runs the file steps again.
    """
    _warn_deletions(operation=operation, deletions=deletions)
    engine_agents = [
        deletion.session_id for deletion in deletions if deletion.engine_files_now(other_store=other_store)
    ]
    # A token delete desktop main sends for a closed launch now finds no launch, so the delete revokes them itself.
    steps = [
        _Step(session_id=deletion.session_id, run=partial(
            capability_tokens.revoke_session, session_id=deletion.session_id, db_uri=db_uri,
            launch_seq=deletion.closed_launch_seq,
        ))
        for deletion in deletions if deletion.closed_launch_seq is not None
    ]
    # A hosted launch resolves its skills under the desktop Code store's folder
    # (``cowork.factory.launches.hosted_skill_runtime``), whatever coding service runs.
    hosted_root = other_store.coding_root if other_store is not None else desktop_coding_root()
    steps.extend(
        _Step(session_id=deletion.session_id, run=partial(
            remove_skill_snapshot, coding_root=hosted_root, session_id=deletion.session_id,
        ))
        for deletion in deletions if deletion.skill_snapshot_now(other_store=other_store)
    )
    steps.extend(
        _Step(session_id=deletion.session_id, run=partial(
            forget_kept_work, db_uri=db_uri, owner_user_id=deletion.user_id, session_id=deletion.session_id,
        ))
        for deletion in deletions if deletion.drops_kept_work
    )
    if engine_agents:
        # One step for every engine agent of the store, so Codex starts once for all their threads and its
        # stores are scrubbed once. It logs each agent's failure with its session id.
        steps.append(_Step(session_id=None, run=partial(
            _remove_marked_engine_files, db_uri=db_uri, session_ids=engine_agents,
            code_root=_code_root(other_store=other_store), other_store=other_store,
        )))
    else:
        # An earlier delete's scrub that came out unclean, so a retry of that delete, which finds the agent with
        # nothing left to delete, still scrubs again.
        steps.append(_Step(session_id=None, run=partial(_scrub_owed_codex_stores, other_store=other_store)))
    if served:
        steps.append(_Step(session_id=None, run=partial(_remove_backup_copies, db_uri=db_uri)))
    if other_store is not None:
        steps.append(_Step(session_id=None, run=partial(_remove_store_copies, other_store=other_store)))
    first_failure: Exception | None = None
    try:
        for step in steps:
            try:
                step.run()
            except Exception as error:
                logger.error(
                    "A records delete committed, and a step after it failed",
                    extra={"event": "factory_records_delete_cleanup_failed", "operation": operation,
                           "session_id": step.session_id, "error_class": type(error).__name__},
                )
                first_failure = first_failure or error
    finally:
        notifier_for(db_uri=db_uri).publish_state_change()
    if first_failure is not None:
        raise first_failure


class _Step(NamedTuple):
    """One step after a delete's commit (``_after_delete``)."""

    #: The agent the step is for, which its failure's log line names; None for a step of the whole store.
    session_id: str | None
    run: Callable[[], object]


def _warn_deletions(*, operation: RecordsOperation, deletions: Sequence[SessionDeletion]) -> None:
    """One WARNING line per session the delete removed records of, with ids and counts only."""
    for deletion in deletions:
        if not deletion.deleted_anything:
            continue
        logger.warning(
            "Deleted an agent's Factory records",
            extra={
                "event": "factory_records_deleted", "operation": operation, "session_id": deletion.session_id,
                "work_item_id": deletion.work_item_id, "user_id": deletion.user_id,
                "deleted_rows": deletion.deleted_rows, "deleted_events": deletion.deleted_events,
            },
        )


def _append_deletions_log(
    *, database: Path, operation: RecordsOperation, deletions: Sequence[SessionDeletion],
) -> None:
    """Append one ``DELETIONS_LOG`` line per session the delete removed records of, beside ``database``.

    The caller runs it inside the delete's transaction, so a failed append
    rolls the delete back. The open follows no link and never waits, so a
    link or a FIFO at the log's name fails the append instead of writing
    through the link or holding the delete, and anything but a regular file
    is refused. Every byte is written, or the append raises.
    """
    lines = "".join(
        DeletionLine(
            operation=operation, session_id=deletion.session_id, work_item_id=deletion.work_item_id,
            user_id=deletion.user_id, at=datetime.now(UTC),
        ).model_dump_json() + "\n"
        for deletion in deletions if deletion.deleted_anything
    )
    if not lines:
        return
    descriptor = open_fd(
        database.with_name(DELETIONS_LOG), os.O_WRONLY | os.O_CREAT | os.O_APPEND | O_NOFOLLOW | O_NONBLOCK, 0o600,
    )
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise OSError(errno.EINVAL, "the deletions log is not a regular file")
        remaining = memoryview(lines.encode())
        while remaining:
            written = os.write(descriptor, remaining)
            if written == 0:
                raise OSError(errno.EIO, "the deletions log's write made no progress")
            remaining = remaining[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _remove_backup_copies(*, db_uri: str) -> None:
    """Remove the store's backup copies, which hold the rows a delete just removed.

    The factory's ``.factory-backup`` and its partial, and the app's
    migration copy and temp, which stay while the desktop app's restore
    intent exists. Each removal runs whatever another does, and the first
    failure raises once all ran.
    """
    database = sqlite_database_file(db_uri=db_uri)
    if database is None:
        return
    _run_each(removals=[
        partial(backup_temp_path(database=database).unlink, missing_ok=True),
        partial(backup_path(database=database).unlink, missing_ok=True),
        partial(remove_backup_after_delete, database_file=database),
    ])


def _code_root(*, other_store: OtherStore | None) -> CodeRoot:
    """Another store's Code root, which no coding service runs on, or with
    None the served store's: the running coding service's, else the desktop's
    own folder."""
    if other_store is not None:
        return CodeRoot(root=other_store.coding_root, service=None)
    service = running_coding_service()
    return CodeRoot(root=service.store.root if service is not None else desktop_coding_root(), service=service)


def _coding_store(*, code_root: CodeRoot) -> CodingStore:
    return code_root.service.store if code_root.service is not None else CodingStore(code_root.root)


class _TaskThread(BaseModel):
    """The one field of a Code task's ``session.json`` a records delete needs, read when this build can't
    read the whole file, as one a newer build wrote."""

    engine_session_id: str | None = None


class CodexThreadsKept(Exception):
    """Codex can't be shown to have deleted an engine agent's thread, so its Code task and mark stay for a retry."""


class CodexThreadUnknown(Exception):
    """An engine agent's task file names no thread this build can read, and Codex's index shows none in the
    task's folder, so its Code task and mark stay for a build that can read the file."""


class CodexStoresUnclean(Exception):
    """A store of Codex's thread index came out of the scrub still holding what a deleted thread freed, as when
    another Codex process keeps it busy, so ``SCRUB_PENDING`` stays and a retry of the delete scrubs again."""


def _remove_marked_engine_files(
    *, db_uri: str, session_ids: Sequence[str], code_root: CodeRoot, other_store: OtherStore | None,
) -> None:
    """Remove the Code tasks of marked Codex · MindsHub agents in one Code root, then clear each one's mark.

    The agent's Factory session id is its Code task's id and its
    control-plane task's id (``CodingSessionFactory`` creates both under it).
    First the ``SCRUB_PENDING`` mark goes into the root's Codex thread index.
    Then every agent's Codex threads are read (``_task_threads``) and Codex
    deletes them (``_delete_engine_threads``), before any folder goes, since
    Codex finds a thread's rollout through the task's profile in it. Each
    agent whose threads Codex deleted then loses their rollout files, its
    control-plane records and its folder (``_remove_engine_files``), and its
    mark clears (``_engine_files_removed``). The task's workspaces stay, since
    they hold the work rather than records of it. Codex's stores are scrubbed
    once at the end, whatever happened before (``_scrub_codex_stores``).

    Each agent's removal runs whatever another's does. One that fails, a
    thread Codex didn't delete included, keeps its task and its mark and logs
    ``factory_engine_files_removal_failed`` with its session id, and the
    first failure raises once all ran, so the next End or start tries again.
    With no such failure, a scrub that came out unclean raises
    ``CodexStoresUnclean``, so a delete answers its cleanup failure and a
    retry of it scrubs again (``_scrub_owed_codex_stores``).
    """
    failures: dict[str, Exception] = {}
    clean = False
    try:
        _mark_scrub_owed(code_root=code_root)
        store = _coding_store(code_root=code_root)
        families: dict[str, list[str]] = {}
        for session_id in session_ids:
            try:
                families[session_id] = _task_threads(store=store, session_id=session_id)
            except Exception as error:
                failures[session_id] = error
        kept = _delete_engine_threads(families=families, code_root=code_root)
        for session_id, threads in families.items():
            try:
                _remove_engine_files(session_id=session_id, code_root=code_root, threads=threads, kept=kept)
                _engine_files_removed(db_uri=db_uri, session_id=session_id, other_store=other_store)
            except Exception as error:
                failures[session_id] = error
    except Exception as error:
        # It failed before any agent's files went, so every agent not already failed keeps its task.
        for session_id in session_ids:
            failures.setdefault(session_id, error)
    finally:
        clean = _scrub_codex_stores(code_root=code_root)
    for session_id, error in failures.items():
        logger.warning(
            "A deleted engine agent's Code task could not be removed; the next end or start tries again",
            extra={"event": "factory_engine_files_removal_failed", "session_id": session_id,
                   "error_class": type(error).__name__},
        )
    if failures:
        raise next(iter(failures.values()))
    if not clean:
        raise CodexStoresUnclean("a store of Codex's thread index came out of the scrub unclean")


def _task_threads(*, store: CodingStore, session_id: str) -> list[str]:
    """The Codex threads of an engine agent's Code task, each after the threads it spawned
    (``codex_threads.thread_family``).

    The task's ``session.json`` names its thread. A file this build can't
    validate, such as one a newer build wrote, still names it through
    ``_TaskThread``. One that isn't a JSON object, such as ``null``, names
    none, and the task's threads are then those Codex's index shows in the
    task's folder. When that finds none either, ``CodexThreadUnknown``
    raises, so the task and its mark stay for a build that can read the
    file. A task with no ``session.json`` names none.
    """
    readable = True
    try:
        thread_id = store.load_session(session_id).engine_session_id
    except FileNotFoundError:
        thread_id = None
    except (ValueError, TypeError, AttributeError):
        # ``load_session`` reads any JSON value, and one that isn't an object fails on its first field.
        try:
            thread_id = _TaskThread.model_validate_json(store.load_session_file(session_id)).engine_session_id
        except ValidationError:
            thread_id, readable = None, False
    threads = [thread_id] if thread_id is not None and _THREAD_ID.fullmatch(thread_id) else []
    family = [
        thread for thread in codex_threads.thread_family(
            cowork_root=store.root, thread_ids=threads, task_folder=store.session_folder(session_id),
        )
        if _THREAD_ID.fullmatch(thread)
    ]
    if not readable and not family:
        raise CodexThreadUnknown("the task file names no thread this build can read")
    return family


def _delete_engine_threads(*, families: Mapping[str, Sequence[str]], code_root: CodeRoot) -> frozenset[str]:
    """Have Codex delete each engine agent's threads, and return those it can't be shown to have deleted.

    An agent whose task runtime is open deletes its threads through it, and
    every agent's open runtime then closes, since nothing writes a task's
    folder once it is closed. The threads left go through one short-lived
    app-server for the whole Code root (``codex_threads.delete_threads``), as
    for an agent that ended before the delete or a task in another store's
    Code root.
    """
    coding = code_root.service
    left: list[str] = []
    for session_id, threads in families.items():
        deleted = False
        if coding is not None:
            try:
                if threads:
                    deleted = coding.runtimes.delete_threads_and_close(session_id, threads)
            except Exception as error:
                logger.warning(
                    "Codex didn't delete a deleted agent's thread through its runtime",
                    extra={"event": "factory_engine_thread_delete_failed", "session_id": session_id,
                           "error_class": type(error).__name__},
                )
            finally:
                coding.runtimes.close_session(session_id)
        if not deleted:
            left += threads
    return frozenset(codex_threads.delete_threads(cowork_root=code_root.root, thread_ids=left))


def _remove_engine_files(
    *, session_id: str, code_root: CodeRoot, threads: Sequence[str], kept: frozenset[str],
) -> None:
    """Remove an engine agent's Code task once Codex deleted its threads: their rollout files, its
    control-plane records, its folder and its skill snapshot.

    Raises ``CodexThreadsKept`` before anything goes when Codex can't be
    shown to have deleted one of its threads (``kept``), so the folder, whose
    ``session.json`` names the thread, stays for the retry. The rollouts go by
    name for a thread Codex found nothing of, as after an earlier removal.
    """
    if any(thread in kept for thread in threads):
        raise CodexThreadsKept("Codex can't be shown to have deleted the agent's thread")
    store = _coding_store(code_root=code_root)
    home = persistent_home(store.root)
    for thread_id in threads:
        _remove_rollouts(home=home, thread_id=thread_id)
    control = _control_store(code_root=code_root)
    if control is not None:
        control.delete_task(session_id)
    store.delete_session(session_id, missing_ok=True)
    # The task's skill snapshot sits beside its folder, outside what the store removes.
    remove_skill_snapshot(coding_root=code_root.root, session_id=session_id)


def _engine_files_due(*, stored: FactorySessionRow, other_store: OtherStore | None) -> bool:
    """The row holds the mark, and nothing uses its Code task: the agent is stopped or ended, its launch open
    or not, or its store is one no process serves again (``OtherStore.never_served``)."""
    row = SessionProjection.model_validate(stored.projection)
    never_served = other_store is not None and other_store.never_served
    return row.engine_files_pending and (never_served or row.state in INACTIVE_SESSION_STATES)


def _engine_files_removed(*, db_uri: str, session_id: str, other_store: OtherStore | None) -> None:
    """Clear the row's mark once its Code task is gone, and set ``records_deleted``.

    The agent's chat view went with its task, so its row says its records
    were deleted, although the time and cost it recorded after the delete
    stay in its work item. The row is stopped or ended by then
    (``_engine_files_due``), and a row that started again in the meantime
    keeps the mark until it stops. In a store no process serves again the
    row may still hold the running state of an agent nobody ended, and it
    gets the flag all the same: with its task gone, the agent can't run
    another turn. End agent and Stop keep the flag: only a new launch, or a
    turn the user opens or resumes, clears it (``session_state.reduce_session``),
    and Code refuses such a turn (``refuse_deleted_engine_thread``).
    """
    with write_transaction(db_uri=db_uri) as session:
        stored = session.get(FactorySessionRow, session_id)
        if stored is None or not _engine_files_due(stored=stored, other_store=other_store):
            return
        row = SessionProjection.model_validate(stored.projection)
        # No answer can reach the agent any more, so its kept cards go with its task.
        cards = session.exec(select(AskRow).where(
            AskRow.session_id == session_id, AskRow.kind == "kept_ask", AskRow.state == "open",
        )).all()
        for card in cards:
            finish_in_transaction(session=session, row=card, state="withdrawn", source="sidecar", reason="Records deleted")
        # With its task gone the agent runs no turn, so a Stop stops its row at once.
        stored.projection = row.model_copy(update={
            "engine_files_pending": False, "records_deleted": True, "deleted_turn_index": None,
        }).model_dump(mode="json", exclude_computed_fields=True)
        session.add(stored)
    if cards and other_store is None:
        notifier_for(db_uri=db_uri).publish()


def _control_store(*, code_root: CodeRoot) -> ControlPlaneStore | None:
    """The control-plane store of the Code root: the running service's, else the root's own files.

    None when the root has no control folder, since no task was ever made there.
    """
    if code_root.service is not None:
        return code_root.service.control.store
    try:
        (code_root.root / "control").lstat()
    except FileNotFoundError:
        return None
    return LocalControlPlaneStore(code_root.root)


def _scrub_mark(*, code_root: CodeRoot) -> Path:
    return persistent_home(code_root.root) / SCRUB_PENDING


def _mark_scrub_owed(*, code_root: CodeRoot) -> None:
    """Write ``SCRUB_PENDING`` before Codex deletes a thread. Raises when it can't, and nothing is deleted.

    A Codex home that is a link gets no mark through it, and so no thread
    is deleted that the scrub can't reach (``codex_threads.refuse_linked_home``).
    """
    index = persistent_home(code_root.root)
    codex_threads.refuse_linked_home(index)
    index.mkdir(mode=0o700, parents=True, exist_ok=True)
    # O_NOFOLLOW: a link planted at the mark's name is refused, never written through.
    os.close(open_fd(index / SCRUB_PENDING, os.O_WRONLY | os.O_CREAT | O_NOFOLLOW, 0o600))


def _scrub_owed(*, code_root: CodeRoot) -> bool:
    return _scrub_mark(code_root=code_root).exists(follow_symlinks=False)


def _scrub_codex_stores(*, code_root: CodeRoot) -> bool:
    """Rewrite Codex's stores without the bytes of the threads it deleted (``codex_threads.scrub_stores``),
    remove the ``SCRUB_PENDING`` mark once every store came out clean, and return whether they did. A store
    left unclean keeps the mark, so the next start, or a retry of the delete, scrubs again. Never raises."""
    if not codex_threads.scrub_stores(cowork_root=code_root.root):
        return False
    try:
        _scrub_mark(code_root=code_root).unlink(missing_ok=True)
    except OSError as error:
        logger.warning(
            "Codex's stores came out clean, and the mark that owed their scrub stays; the next start scrubs again",
            extra={"event": "factory_engine_scrub_mark_kept", "error_class": type(error).__name__},
        )
    return True


def _scrub_owed_codex_stores(*, other_store: OtherStore | None) -> None:
    """Scrub Codex's stores of the store's Code root again when an earlier scrub left ``SCRUB_PENDING``
    (``_scrub_codex_stores``), and raise ``CodexStoresUnclean`` when one still comes out unclean."""
    code_root = _code_root(other_store=other_store)
    if _scrub_owed(code_root=code_root) and not _scrub_codex_stores(code_root=code_root):
        raise CodexStoresUnclean("a store of Codex's thread index came out of the scrub unclean")


def _remove_rollouts(*, home: Path, thread_id: str) -> None:
    """Remove the thread's rollout files under the Codex home, archived ones included.

    Codex names each ``rollout-<time>-<thread id>.jsonl``, compressed or not,
    in dated folders. The Factory's own Codex home links these two folders
    to this one.
    """
    for folder in ("sessions", "archived_sessions"):
        for path in (home / folder).glob(f"**/rollout-*-{thread_id}.jsonl*"):
            path.unlink(missing_ok=True)


def remove_pending_engine_files(*, db_uri: str, session_id: str, other_store: OtherStore | None = None) -> None:
    """Remove the Code task a records delete marked once nothing uses it.

    It does nothing unless the agent's row holds the mark and is stopped or
    ended, or its store is one no process serves again
    (``OtherStore.never_served``), so a running agent keeps its task. End
    agent calls it before it closes the agent's runtime, so Codex deletes the
    thread itself (``session_end._stop_engine_session``). A row that stopped
    another way, or whose removal after the delete failed, waits for the
    next start, which calls ``remove_ended_engine_files``. A removal that
    fails is logged and keeps the mark, so the next End or start tries
    again. Once the task is gone the mark clears and the row gets
    ``records_deleted`` (``_engine_files_removed``). ``other_store`` is
    another store of the account, as ``_apply_store_marker`` passes it; None
    is the served store. Call it from a worker thread.
    """
    with read_transaction(db_uri=db_uri) as session:
        stored = session.get(FactorySessionRow, session_id)
        if stored is None or not _engine_files_due(stored=stored, other_store=other_store):
            return
    code_root = _code_root(other_store=other_store)
    # A failure is logged with the session id, and the mark stays for the next End or start.
    with suppress(Exception):
        _remove_marked_engine_files(db_uri=db_uri, session_ids=[session_id], code_root=code_root, other_store=other_store)


def remove_ended_engine_files(*, db_uri: str, other_store: OtherStore | None = None) -> None:
    """Remove the Code tasks of the marked engine agents that nothing uses, as after a quit or a failed
    removal, with one app-server and one scrub for all of them (``_waiting_engine_agents``).

    With no such agent, Codex's stores are scrubbed when an earlier scrub
    left ``SCRUB_PENDING``. A start calls this before any Codex process
    starts, so nothing holds the stores then. A removal that fails is logged
    with its session id and keeps its mark for the next End or start.
    """
    code_root = _code_root(other_store=other_store)
    waiting = _waiting_engine_agents(db_uri=db_uri, other_store=other_store)
    if waiting:
        # Each failure is logged with its session id, and its mark stays for the next End or start.
        with suppress(Exception):
            _remove_marked_engine_files(db_uri=db_uri, session_ids=waiting, code_root=code_root, other_store=other_store)
    elif _scrub_owed(code_root=code_root):
        _scrub_codex_stores(code_root=code_root)


def _waiting_engine_agents(*, db_uri: str, other_store: OtherStore | None) -> list[str]:
    """The marked rows whose Code tasks nothing uses (``_engine_files_due``): each stopped or ended one, and
    every one in a store no process serves again."""
    projection = col(FactorySessionRow.projection)
    waiting = select(FactorySessionRow.session_id).where(projection["engine_files_pending"].as_boolean().is_(True))
    if other_store is None or not other_store.never_served:
        waiting = waiting.where(projection["state"].as_string().in_(sorted(INACTIVE_SESSION_STATES)))
    with read_transaction(db_uri=db_uri) as session:
        return list(session.exec(waiting).all())
