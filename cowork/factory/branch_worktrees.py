"""Checkout and transfer the worktrees that belong to a work item's branches."""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import weakref
from collections.abc import Iterable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, BaseModel, Field
from sqlmodel import Session, col, select

from cowork.coding.control_errors import EngineRecordsDeleted, StateConflict
from cowork.coding.git_transport import is_valid_branch_name
from cowork.coding.project_models import RepositoryResource
from cowork.coding.workspace import WorkspaceError, WorkspaceManager
from cowork.factory import worktrees as wt
from cowork.factory.ask_records import Handoff, Proposal
from cowork.factory.branch_names import is_factory_branch_key
from cowork.factory.branch_ownership import branch_generation, record_lifetime
from cowork.factory.git_worktree_list import checked_out_branches
from cowork.desktop_sandbox import desktop_sandbox_on
from cowork.factory.go_records import GoPick
from cowork.factory.engine_branch_use import engine_branch_busy, engine_transfer, park_idle_engine
from cowork.factory.models import (
    AskRow, FactoryBranchLease, FactoryBranchWorktree, FactoryLaunchCancellation, FactorySessionRecordRow, FactorySessionRow,
    FactoryWorkItemRepositoryRow, FactoryWorktree, FactoryWorktreePorts,
)
from cowork.factory.notifier import notifier_for
from cowork.factory.records import confirm_session_worktrees
from cowork.factory.session_state import SessionProjection
from cowork.factory.stop_commands import StopRequest, claim_stop
from cowork.factory.work_item_contracts import (
    CODE_FIRST_AGENTS, WRITERS, ConfirmedWorktree, FlowAgent, WorkItem, WorkItemRepository,
)
from cowork.factory.work_items import get_work_item_in_transaction, proposal_matches_checkouts, record_part_branch, retired_branch_tips
from cowork.factory.worktree_ports import (
    AntonPortNameUnsupported, acquire_ports, preview_ports, release_ports, saved_preview_ports, session_ports,
    validate_anton_ports,
)
from cowork.factory.write_path import read_transaction, write_transaction

logger = logging.getLogger(__name__)

#: A holder in one of these states is between turns, so Start can stop it and take its folder.
_TRANSFERABLE = frozenset({"idle", "stopped", "interrupted", "failed"})
#: With ``take_background``, the person's Start also takes the folder from an agent that left a task running.
_TRANSFERABLE_WITH_TASKS = _TRANSFERABLE | {"waiting_outside"}
#: The most changed files the Start box lists for one repository.
UNCOMMITTED_LIMIT = 20

#: Why a branch's folder is unavailable. ``worktree_held`` names the agents that hold it, or the one to start when it is
#: in a turn itself. Mirrored in cowork's src/shared/factory-worktree.ts, which can't read any other code.
HeldCode = Literal["worktree_held", "holder_changed", "opening_changed", "worktree_not_acquired", "worktree_not_available"]
#: Why a cloud branch's volume is unavailable (``branch_hand_off``): it names the agent whose pod is starting or stopping
#: with the volume, or the one to start while it is on its way to another branch. No route answers it, so the desktop
#: doesn't know it. The first route that does adds it to ``HeldCode`` and to cowork's list.
HandOffCode = Literal["hand_off_under_way"]
#: Why a busy holder never turns idle on its own. ``holder_codex_terminal``: the one holder is a Codex tab whose
#: turns Cowork can't see, so it reads busy until the user ends it. Mirrored in cowork's src/shared/factory-worktree.ts.
HolderReason = Literal["holder_codex_terminal"]


class Holder(BaseModel):
    #: The holding agents' names, never a session ID or a code.
    held_by: str | None = None
    holder_session_id: str | None = None
    holder_busy: bool = False
    #: Set only beside ``holder_busy``, when Start waits on the user's End agent rather than on the holder.
    holder_reason: HolderReason | None = None
    #: The holder is idle but runs background tasks, which Start freezes with it.
    holder_background: bool = False
    #: When the only holder entered its current state.
    holder_state_since: AwareDatetime | None = None


class WorktreeHeld(Exception):
    def __init__(self, code: HeldCode | HandOffCode, holder: Holder | None = None):
        super().__init__(code)
        self.code = code
        self.holder = holder or Holder()


def _held(holder: Holder, fallback: HeldCode) -> WorktreeHeld:
    """Name the holder when there is one, else say why the folder is unavailable."""
    return WorktreeHeld("worktree_held" if holder.held_by or holder.holder_session_id else fallback, holder)


class UncommittedFiles(BaseModel):
    repo: str
    paths: list[str]
    #: How many changed files the list leaves out.
    more: int = 0


class WorktreePreview(Holder):
    uncommitted: list[UncommittedFiles] = Field(default_factory=list)
    ports: dict[str, int] = Field(default_factory=dict)


class Authority(Holder):
    authorized: bool


@dataclass
class Checkout:
    manager: WorkspaceManager
    resource: RepositoryResource
    repository: WorkItemRepository
    row: FactoryWorktree
    branch: str
    source_dirty: bool = False
    new_folder: bool = False
    new_branch_commit: str | None = None
    generation: str | None = None


_locks_guard = threading.Lock()
_locks: weakref.WeakValueDictionary[tuple[str, str], threading.RLock] = weakref.WeakValueDictionary()


@contextmanager
def branch_operation_lock(*, db_uri: str, work_item_id: str) -> Iterator[None]:
    """Serialize a handover with new work on its predecessor, outside SQLite writes."""
    with _locks_guard:
        lock = _locks.setdefault((db_uri, work_item_id), threading.RLock())
    with lock:
        yield


class BranchLease(BaseModel):
    """One of a session's branch folders: the session's lease, the branch's tree and the folder."""

    lease: FactoryBranchLease
    tree: FactoryBranchWorktree
    folder: FactoryWorktree


def branch_leases(*, session: Session, session_id: str) -> list[BranchLease]:
    return [BranchLease(lease=lease, tree=tree, folder=folder) for lease, tree, folder in session.exec(
        select(FactoryBranchLease, FactoryBranchWorktree, FactoryWorktree)
        .join(FactoryBranchWorktree, FactoryBranchLease.worktree_id == FactoryBranchWorktree.worktree_id)
        .join(FactoryWorktree, FactoryBranchWorktree.worktree_id == FactoryWorktree.id)
        .where(FactoryBranchLease.session_id == session_id)
        .order_by(FactoryBranchLease.position)
    ).all()]


def _authorized(*, session: Session, session_id: str, leases: list[BranchLease]) -> bool:
    if leases:
        return all(entry.tree.holder_session_id == session_id and entry.folder.removed_at is None for entry in leases)
    record = session.get(FactorySessionRecordRow, session_id)
    return record is None or record.flow_agent not in WRITERS


def has_branch_authority(*, session: Session, session_id: str) -> bool:
    return _authorized(session=session, session_id=session_id, leases=branch_leases(session=session, session_id=session_id))


class ReleasedBranch(BaseModel):
    """Why a session can't take back the branch folders it released: one of them was removed, or another agent
    holds them, whose name or names ``held_by`` gives when its row has one."""

    off: Literal["branch_held", "branch_folder_removed"]
    held_by: str | None = None


def released_branch_block(*, session: Session, session_id: str) -> ReleasedBranch | None:
    """What keeps the session from taking back the branch folders it leases and no longer holds, as Resume's and a
    reopen's reacquire refuses it, or None while it holds them, leases none, or may take them back."""
    leases = branch_leases(session=session, session_id=session_id)
    if not leases or _authorized(session=session, session_id=session_id, leases=leases):
        return None
    if any(entry.folder.removed_at for entry in leases):
        return ReleasedBranch(off="branch_folder_removed")
    holder = _holder(session=session, db_uri=None, trees=[entry.tree for entry in leases], incoming=session_id)
    if holder.held_by or holder.holder_session_id or holder.holder_busy:
        return ReleasedBranch(off="branch_held", held_by=holder.held_by)
    return None


def approved_writer(*, session: Session, session_id: str, flow_agent: str) -> bool:
    """Whether the session is a code-writing agent that a go approved, which
    starts only in the branch folders it holds."""
    return flow_agent in WRITERS and session.exec(
        select(AskRow.ask_id).where(AskRow.launch_session_id == session_id).limit(1)
    ).first() is not None


def _projection(session: Session, session_id: str) -> SessionProjection | None:
    row = session.get(FactorySessionRow, session_id)
    return SessionProjection.model_validate(row.projection) if row is not None else None


def _holder(*, session: Session, db_uri: str | None, trees: Sequence[FactoryBranchWorktree],
            incoming: str | None, continues: str | None = None, take_background: bool = False) -> Holder:
    """Who holds these trees besides ``incoming``. Without ``db_uri`` only the names are right: an engine's
    running operation can't be seen, so ``holder_busy`` is only what the projection says."""
    ids = sorted({t.holder_session_id for t in trees if t.holder_session_id and t.holder_session_id != incoming})
    if not ids:
        return Holder()
    preparing = session.exec(select(FactoryBranchLease.session_id).where(
        col(FactoryBranchLease.session_id).in_(ids),
        col(FactoryBranchLease.confirmed).is_(False),
        col(FactoryBranchLease.worktree_id).in_([tree.worktree_id for tree in trees]),
    ).limit(1)).first()
    return agents_as_holder(session=session, db_uri=db_uri, ids=ids, preparing=preparing is not None, continues=continues,
                            transferable=_TRANSFERABLE_WITH_TASKS if take_background else _TRANSFERABLE)


def agents_as_holder(*, session: Session, db_uri: str | None, ids: Sequence[str], preparing: bool = False,
                     continues: str | None = None, transferable: frozenset[str] = _TRANSFERABLE) -> Holder:
    """The agents ``ids`` as one holder, which is busy while any of them isn't in a ``transferable`` state, is unknown
    or is still ``preparing``, or when there are several."""
    if not ids:
        return Holder()
    projections = [_projection(session, key) for key in ids]
    known = [projection for projection in projections if projection is not None]
    busy = preparing or len(ids) > 1 or len(known) < len(ids) or any(
        (projection.state not in transferable and not (
            projection.session_id == continues and projection.state == "done" and projection.line_code == "transcript_missing"
        ))
        or (db_uri is not None and projection.harness in ("codex_engine", "anton")
            and engine_branch_busy(db_uri=db_uri, session_id=projection.session_id))
        for projection in known
    )
    # A Codex tab with no hooks reaching Cowork never reads idle, so only its End agent frees the folder.
    codex_terminal = busy and not preparing and len(ids) == len(known) == 1 and (
        known[0].harness == "codex_tab" and known[0].watch_level != "full" and known[0].state != "done"
    )
    return Holder(
        held_by=", ".join(projection.name for projection in known) or None,
        holder_session_id=ids[0] if len(ids) == 1 else None,
        holder_busy=busy,
        holder_reason="holder_codex_terminal" if codex_terminal else None,
        holder_background=any(projection.background_tasks > 0 for projection in known),
        holder_state_since=known[0].state_since if len(ids) == 1 and known else None,
    )


def _park_engine(*, db_uri: str, holder: Holder, expected: str | None) -> None:
    if not holder.holder_session_id or holder.holder_session_id != expected or holder.holder_busy:
        return
    with read_transaction(db_uri=db_uri) as session:
        projection = _projection(session, expected)
    if projection is not None and projection.harness in ("codex_engine", "anton"):
        try:
            park_idle_engine(db_uri=db_uri, session_id=expected)
        except StateConflict as exc:
            raise _held(holder, "holder_changed") from exc


@contextmanager
def _handover(*, db_uri: str, holder: Holder, expected: str | None) -> Iterator[None]:
    """Close the expected holder's idle engine and keep it from starting work until the transfer commits."""
    stack = ExitStack()
    try:
        stack.enter_context(engine_transfer(db_uri=db_uri, session_id=expected))
    except StateConflict as exc:
        raise _held(holder, "holder_changed") from exc
    with stack:
        _park_engine(db_uri=db_uri, holder=holder, expected=expected)
        yield


def _stop_and_transfer(*, session: Session, db_uri: str, trees: Sequence[FactoryBranchWorktree], incoming: str,
                       expected: str | None, continues: str | None = None, take_background: bool = False) -> None:
    holder = _holder(session=session, db_uri=db_uri, trees=trees, incoming=incoming, continues=continues,
                     take_background=take_background)
    if holder.holder_busy or expected != holder.holder_session_id:
        # Repeated prepare of the same session retains the original hand-off.
        if all(tree.holder_session_id == incoming for tree in trees) and trees:
            return
        raise _held(holder, "holder_changed")
    stop_idle_holder(session=session, holder=holder, with_tasks=take_background)
    for tree in trees:
        tree.holder_session_id = incoming


def stop_idle_holder(*, session: Session, holder: Holder, with_tasks: bool = False) -> None:
    """Record the Stop of an idle holder whose branch another agent takes, so it accepts no more work. ``with_tasks``
    also stops one that left a task running (``_TRANSFERABLE_WITH_TASKS``)."""
    if not holder.holder_session_id:
        return
    current = session.get(FactorySessionRow, holder.holder_session_id)
    if current and current.projection["state"] in ({"idle", "waiting_outside"} if with_tasks else {"idle"}):
        # The incoming agent's go takes the folders, so the sidecar asks for this Stop, not the user.
        claim_stop(session, current, request=StopRequest(session_id=current.session_id), ready_only=False,
                   at=datetime.now(UTC), requested_by="sidecar")
        if current.projection["state"] != "stopped":
            raise _held(holder, "holder_changed")


def authority(*, session: Session, db_uri: str, owner: str, session_id: str) -> Authority:
    leases = branch_leases(session=session, session_id=session_id)
    record = session.get(FactorySessionRow, session_id)
    if (not record or record.user_id != owner) and (not leases or leases[0].folder.owner_user_id != owner):
        raise wt.SessionNotFound
    holder = _holder(session=session, db_uri=db_uri, trees=[entry.tree for entry in leases], incoming=session_id)
    return Authority(**holder.model_dump(), authorized=_authorized(session=session, session_id=session_id, leases=leases))


def check_branch_input(*, db_uri: str, session_id: str) -> None:
    """Refuse work from a session that no longer holds its branch's folders.

    This takes no lock: a hand-off and this check meet in ``engine_branch_use``.
    """
    with read_transaction(db_uri=db_uri) as session:
        leases = branch_leases(session=session, session_id=session_id)
        if leases:
            projection = _projection(session, session_id)
            if projection is not None and projection.state == "done":
                raise WorktreeHeld("worktree_not_available")
        if not _authorized(session=session, session_id=session_id, leases=leases):
            raise WorktreeHeld("worktree_not_acquired")


def reacquire(*, db_uri: str, owner: str, session_id: str, expected: str | None,
              reopen_send_id: str | None = None) -> None:
    """Give the session its branch folders back, from ``expected``, the agent that holds them now, or from none.
    ``reopen_send_id`` names the Proposed tray send that reopens an ended writer, whose End agent released them:
    the reopen takes them back only while that send's go is recorded and unused (``tray_reopen.reopen_go_recorded``)."""
    with read_transaction(db_uri=db_uri) as session:
        leases = branch_leases(session=session, session_id=session_id)
        if not leases or leases[0].folder.owner_user_id != owner:
            raise wt.SessionNotFound
        item = leases[0].tree.work_item_id
    with branch_operation_lock(db_uri=db_uri, work_item_id=item):
        with read_transaction(db_uri=db_uri) as reader:
            row, leases = _resumable_leases(session=reader, session_id=session_id, owner=owner,
                                            reopen_send_id=reopen_send_id)
            projection = SessionProjection.model_validate(row.projection)
            confined_project = None
            if projection.harness == "anton":
                project = wt._project(reader, project_id=row.project_id)
                _check_anton_ports(session_ports(session=reader, session_id=session_id) or project.code.environment.port_names)
                if projection.flow_agent in WRITERS and desktop_sandbox_on():
                    confined_project = Path(project.folder)
            prior = authority(session=reader, db_uri=db_uri, owner=owner, session_id=session_id)
            reader.expunge_all()
        if prior.holder_busy or (not prior.authorized and prior.holder_session_id != expected):
            raise _held(prior, "holder_changed")
        for entry in leases:
            verify_folder(manager=wt._manager(wt._row_root(entry.folder)), row=entry.folder, branch=entry.tree.branch,
                          confined_project=confined_project)
        with _handover(db_uri=db_uri, holder=prior, expected=expected):
            with write_transaction(db_uri=db_uri) as session:
                _reacquire_in_transaction(session=session, db_uri=db_uri, session_id=session_id, owner=owner,
                                          expected=expected, reopen_send_id=reopen_send_id)
        notifier_for(db_uri=db_uri).publish()


def _resumable_leases(*, session: Session, session_id: str, owner: str,
                      reopen_send_id: str | None = None) -> tuple[FactorySessionRow, list[BranchLease]]:
    from cowork.factory.tray_reopen import reopen_go_recorded

    leases = branch_leases(session=session, session_id=session_id)
    row = session.get(FactorySessionRow, session_id)
    if (not leases or not row or row.user_id != owner
            or any(not entry.lease.confirmed or entry.folder.removed_at for entry in leases)):
        raise WorktreeHeld("worktree_not_available")
    projection = SessionProjection.model_validate(row.projection)
    if projection.state not in {"stopped", "idle", "interrupted"} and not (
        reopen_send_id is not None and projection.state == "done"
        and reopen_go_recorded(session=session, owner=owner, session_id=session_id, send_id=reopen_send_id)
    ):
        raise WorktreeHeld("worktree_not_available")
    if projection.engine_thread_deleted:
        # Code refuses every turn of the agent, so it takes no branch back, and the agent that holds it now keeps
        # it and is never stopped for it.
        raise EngineRecordsDeleted()
    item = get_work_item_in_transaction(session=session, owner_user_id=owner,
                                        work_item_id=leases[0].tree.work_item_id)
    if item.state not in {"draft", "in_progress"}:
        raise WorktreeHeld("worktree_not_available")
    return row, leases


def _reacquire_in_transaction(*, session: Session, db_uri: str, session_id: str, owner: str, expected: str | None,
                              reopen_send_id: str | None = None) -> None:
    row, leases = _resumable_leases(session=session, session_id=session_id, owner=owner, reopen_send_id=reopen_send_id)
    already_held = _authorized(session=session, session_id=session_id, leases=leases)
    _stop_and_transfer(session=session, db_uri=db_uri, trees=[entry.tree for entry in leases], incoming=session_id,
                       expected=expected)
    if not already_held:
        saved_ports = session.exec(select(FactoryWorktreePorts.key).where(
            FactoryWorktreePorts.session_id == session_id,
        )).first()
        if saved_ports is None:
            acquire_ports(session=session, code=wt._project(session, project_id=row.project_id).code,
                          session_id=session_id, ask_id=None, opened_seq=None)
        confirm(session=session, session_id=session_id, owner=owner, project_id=row.project_id,
                work_item_id=leases[0].tree.work_item_id, reacquired=True)


def confirm(*, session: Session, session_id: str, owner: str, project_id: str, work_item_id: str,
            reacquired: bool = False) -> None:
    leases = branch_leases(session=session, session_id=session_id)
    if not leases or (not reacquired and all(entry.lease.confirmed for entry in leases)):
        return
    if not _authorized(session=session, session_id=session_id, leases=leases):
        raise WorktreeHeld("worktree_not_acquired")
    item = get_work_item_in_transaction(session=session, owner_user_id=owner, work_item_id=work_item_id)
    repos = {repo.resource_id: repo.repo for repo in item.repositories}
    reacquired_at = datetime.now(UTC) if reacquired else None
    confirm_session_worktrees(
        session=session, owner_user_id=owner, session_id=session_id, project_id=project_id, work_item_id=item.id,
        assignments=[ConfirmedWorktree(repo=repos[entry.tree.resource_id], branch=entry.tree.branch,
                                       confirmed_at=reacquired_at or entry.lease.acquired_at)
                     for entry in leases], reacquired=reacquired,
    )
    for entry in leases:
        entry.lease.confirmed = True


def _continues(ask: AskRow) -> str | None:
    """The session a reviewed-note continuation picks up from, or None."""
    return (ask.note_continuation or {}).get("target_session_id")


def _opening(*, session: Session, item: WorkItem, flow_agent: FlowAgent, ask_id: str, opened_seq: int,
             preparing: bool, part_label: str | None, session_id: str | None = None) -> AskRow:
    """Validate the opening and return its ask. A preview also takes an open sign-off whose Sign off opens
    ``flow_agent``'s ask (``SignOffThen.next_agent``), whose picks menu shows that agent's ports before the click.
    Only a next-agent ask's go prepares a worktree."""
    ask = session.get(AskRow, ask_id)
    if (ask is None or ask.user_id != item.owner_user_id or ask.project_id != item.project_id or ask.work_item_id != item.id
            or ask.opened_seq != opened_seq or item.state not in {"draft", "in_progress"}):
        raise WorktreeHeld("opening_changed")
    if ask.kind == "sign_off" and not preparing:
        then = Handoff.model_validate(ask.handoff).then if ask.handoff is not None else None
        if ask.state != "open" or part_label is not None or then is None or then.next_agent != flow_agent:
            raise WorktreeHeld("opening_changed")
        return ask
    if ask.kind != "next_agent" or not ask.proposal:
        raise WorktreeHeld("opening_changed")
    proposal = Proposal.model_validate(ask.proposal)
    continues = _continues(ask)
    if proposal.flow_agent != flow_agent or proposal.part_label != part_label:
        raise WorktreeHeld("opening_changed")
    if preparing:
        if ask.handoff is not None:
            from cowork.factory.handoffs import current_flow_session
            if (not proposal_matches_checkouts(proposal, item)
                    or (ask.go_used_at is None and current_flow_session(session=session, item=item) != ask.session_id)):
                raise WorktreeHeld("opening_changed")
        record = session.get(FactorySessionRecordRow, session_id)
        if continues and (ask.launch_session_id != session_id or record is None or record.continues != continues
                          or not proposal_matches_checkouts(proposal, item)):
            raise WorktreeHeld("opening_changed")
        if (session.get(FactoryLaunchCancellation, session_id) is not None or
                (record and (ask.launch_session_id != session_id or record.user_id != item.owner_user_id
                             or record.project_id != item.project_id or record.work_item_id != item.id
                             or record.flow_agent != flow_agent))):
            raise WorktreeHeld("opening_changed")
        if (ask.state != "answered" or ask.decision != "start" or ask.launch_session_id not in {None, session_id}
                or not ask.go_pick or GoPick.model_validate(ask.go_pick).flow_agent != flow_agent):
            raise WorktreeHeld("opening_changed")
    elif ask.state not in {"open", "answered"} or (ask.state == "answered" and ask.decision != "start"):
        raise WorktreeHeld("opening_changed")
    return ask


def _selection(*, item: WorkItem, flow_agent: FlowAgent, part_label: str | None) -> tuple[str | None, list[WorkItemRepository]]:
    if flow_agent not in WRITERS:
        raise wt.WorktreeRefused("checkout_failed", "This agent uses a detached worktree")
    if part_label is None:
        return item.branch, item.repositories
    part = next((entry for entry in item.parts if entry.label == part_label), None)
    if (flow_agent != "build" or part is None or not part.repository_ids
            or (item.repositories and not set(part.repository_ids).issubset(repo.resource_id for repo in item.repositories))):
        raise wt.WorktreeRefused("checkout_failed", "Build's part must name repositories selected for the work item")
    branch = f"{item.branch}-{part_label}" if item.branch else None
    if (branch and not is_valid_branch_name(branch)) or part.branch not in (None, branch):
        raise wt.WorktreeRefused("branch_taken", "The part does not match its work item's branch")
    return branch, [repo for repo in item.repositories if repo.resource_id in part.repository_ids]


def _local_branch(branch: str) -> str:
    """The full name of the checkout's own branch ``branch``. A writer's new folder checks out that branch, and a
    Build part's new branch starts at the work item's branch."""
    return f"refs/heads/{branch}"


class WriterStart(BaseModel):
    """Where a writer starts in its first repository: the branch's folder when it is there, or else a new
    worktree of the repository's checkout made at ``ref``."""

    repository: WorkItemRepository
    #: The branch's folder as it is now, uncommitted files included, which the writer inherits.
    folder: str | None = None
    #: The ref the new worktree starts at: the full name of the checkout's own branch that ``prepare`` checks out
    #: or starts a part's branch at, or, before the branch step, the base branch's name, which resolves as
    #: ``WorkspaceManager.branch_revision`` resolves it.
    ref: str | None = None


def writer_start(*, session: Session, item: WorkItem, flow_agent: FlowAgent, part_label: str | None) -> WriterStart | None:
    """Where ``prepare`` would put a writer in its first repository if it ran after the writer's Start, read from
    the database alone, with no Git and no lock. ``item`` is the work item as Start's branch step leaves it, so a
    work item with no repository passes the ones its branch step takes.

    Before Build's or Debug's branch step makes the work item's branch in that repository, the ref is the
    repository's base branch, where the branch step makes it. With a remote, the branch step starts at the base
    branch as it fetches it from that remote then, which can be ahead of the checkout's own base branch. None
    when ``prepare`` would refuse for want of a repository or of the work item's branch.
    """
    try:
        branch, repos = _selection(item=item, flow_agent=flow_agent, part_label=part_label)
    except wt.WorktreeRefused:
        return None
    if not repos:
        return None
    first = repos[0]
    retired = retired_branch_tips(session=session, work_item_id=item.id)
    if first.resource_id in retired:
        return WriterStart(repository=first, ref=retired[first.resource_id] or first.base_branch)
    pair = _trees(session=session, item=item, branch=branch, repos=[first]).get(first.resource_id) if branch else None
    if pair is not None and pair[1].removed_at is None:
        return WriterStart(repository=first, folder=pair[1].path)
    if pair is not None:
        # Prepare adds a removed folder back on the branch it held.
        return WriterStart(repository=first, ref=_local_branch(branch))
    if flow_agent not in CODE_FIRST_AGENTS:
        # Review runs no branch step, so prepare checks out the work item's branch, and refuses with none.
        return WriterStart(repository=first, ref=_local_branch(branch)) if branch else None
    if item.branch is None or first.branch_created_at is None:
        return WriterStart(repository=first, ref=first.base_branch)
    # Build's or Debug's folder checks out the work item's branch, and a Build part's new branch starts there.
    return WriterStart(repository=first, ref=_local_branch(item.branch))


def _trees(*, session: Session, item: WorkItem, branch: str | None, repos: list[WorkItemRepository]):
    pairs = session.exec(
        select(FactoryBranchWorktree, FactoryWorktree)
        .join(FactoryWorktree, FactoryBranchWorktree.worktree_id == FactoryWorktree.id)
        .where(FactoryBranchWorktree.work_item_id == item.id, FactoryBranchWorktree.branch == branch,
               col(FactoryBranchWorktree.resource_id).in_([repo.resource_id for repo in repos]))
    ).all()
    return {tree.resource_id: (tree, row) for tree, row in pairs}


def _registered_paths(*, manager: WorkspaceManager, source: Path, branch: str) -> set[Path]:
    listing = manager.git.run(source, "worktree", "list", "--porcelain", "-z").stdout
    return set(checked_out_branches(listing).get(branch, []))


class AntonGitSourceUnwritable(wt.WorktreeRefused):
    def __init__(self) -> None:
        super().__init__("anton_git_source_unwritable", "Anton cannot stage changes with this Git source outside the Project. "
                         "Open the source repository as the Project, or select a repository stored inside the Project, "
                         "then start the agent again.")


def _check_anton_ports(names: Iterable[str]) -> None:
    try:
        validate_anton_ports(names)
    except AntonPortNameUnsupported as error:
        raise wt.WorktreeRefused("anton_port_name_not_supported", error.name) from error


def _inside_project(path: Path, project: Path) -> bool:
    real = path.resolve()
    granted = project.expanduser().resolve()
    # Git and the picker can use different casing on a case-insensitive macOS volume.
    # Compare the actual ancestor rather than folding names on case-sensitive volumes.
    parts = len(granted.parts)
    if len(real.parts) < parts:
        return False
    try:
        return Path(*real.parts[:parts]).samefile(granted)
    except OSError:
        return False


def _check_git_storage(common: str, project: Path) -> None:
    # Git writes both the linked index and objects inside the common directory.
    root = Path(common)
    if not all(_inside_project(path, project) for path in (root, root / "objects", root / "worktrees")):
        raise AntonGitSourceUnwritable()


def verify_folder(*, manager: WorkspaceManager, row: FactoryWorktree, branch: str, confined_project: Path | None = None) -> Path:
    if not row.resource_id or not row.source_path:
        raise wt.WorktreeRefused("checkout_failed", "Incomplete branch worktree")
    wt.verify_session_parent(manager.root, row.session_id)
    expected = wt._workspaces_root(manager.root) / row.session_id / row.resource_id
    actual = Path(row.path)
    if actual.resolve() != expected or not actual.is_dir() or row.removed_at:
        raise wt.WorktreeRefused("checkout_failed", "The branch's working folder is unavailable")
    # A checkout replaced by another repository must not grant access to that repository's files.
    source = Path(row.source_path)
    common = manager.git.run(source, "rev-parse", "--path-format=absolute", "--git-common-dir").stdout.strip()
    if confined_project is not None:
        _check_git_storage(common, confined_project)
        index = manager.git.run(actual, "rev-parse", "--path-format=absolute", "--git-path", "index").stdout.strip()
        if not _inside_project(Path(index), confined_project):
            raise AntonGitSourceUnwritable()
    root = manager.git.run(actual, "rev-parse", "--path-format=absolute", "--show-toplevel", "--git-common-dir",
                           check=False)
    current = manager.git.run(actual, "symbolic-ref", "--quiet", "HEAD", check=False)
    if (root.returncode or list(map(Path, root.stdout.splitlines())) != [expected, Path(common)]
            or current.stdout.strip() != f"refs/heads/{branch}"):
        raise wt.WorktreeRefused("checkout_failed", "The working folder no longer holds its recorded branch")
    if expected not in _registered_paths(manager=manager, source=source, branch=branch):
        raise wt.WorktreeRefused("checkout_failed", "The working folder no longer holds its recorded branch")
    return actual


def _paths(*, manager: WorkspaceManager, row: FactoryWorktree, branch: str, confined_project: Path | None = None) -> list[str]:
    folder = verify_folder(manager=manager, row=row, branch=branch, confined_project=confined_project)
    return manager.source_change_paths(folder)


def _opening_holder(*, session: Session, db_uri: str | None, trees: Sequence[FactoryBranchWorktree], ask: AskRow,
                    take_background: bool = False) -> Holder:
    """Who holds ``trees`` for the agent ``ask`` opens, leaving out that opening's own unconfirmed reservation."""
    # An unlaunched prepare can be retried after a crash or lost response.
    # A different session still encounters its exclusive lease at prepare.
    own_reservation = session.exec(
        select(FactoryBranchLease.session_id).join(
            FactoryBranchWorktree, FactoryBranchWorktree.worktree_id == FactoryBranchLease.worktree_id,
        ).where(FactoryBranchLease.ask_id == ask.ask_id, FactoryBranchLease.opened_seq == ask.opened_seq,
                FactoryBranchWorktree.holder_session_id == FactoryBranchLease.session_id,
                col(FactoryBranchLease.confirmed).is_(False)).limit(1)
    ).first()
    return _holder(session=session, db_uri=db_uri, trees=trees, incoming=own_reservation, continues=_continues(ask),
                   take_background=take_background)


def opening_holder(*, session: Session, db_uri: str | None, item: WorkItem, ask: AskRow) -> Holder:
    """Who holds the folders of the writer that the next-agent ``ask`` opens on ``item``, as its preview says, with no
    Git. Raises ``WorktreeRefused`` for an agent that takes no branch folder."""
    proposal = Proposal.model_validate(ask.proposal)
    branch, repos = _selection(item=item, flow_agent=proposal.flow_agent, part_label=proposal.part_label)
    pairs = _trees(session=session, item=item, branch=branch, repos=repos)
    return _opening_holder(session=session, db_uri=db_uri, trees=[tree for tree, _ in pairs.values()], ask=ask)


def preview(*, db_uri: str, owner: str, work_item_id: str, ask_id: str, opened_seq: int,
            flow_agent: FlowAgent, part_label: str | None, take_background: bool = False) -> WorktreePreview:
    """What Start would take over. The Start box asks often, so this holds no branch lock, writes only to
    save new port numbers, and runs Git outside every transaction. ``take_background`` reads the folder for a Start
    that ends the tasks its holder left running."""
    with read_transaction(db_uri=db_uri) as session:
        item = get_work_item_in_transaction(session=session, owner_user_id=owner, work_item_id=work_item_id)
        ask = _opening(session=session, item=item, flow_agent=flow_agent, ask_id=ask_id, opened_seq=opened_seq,
                       preparing=False, part_label=part_label)
        branch, repos = _selection(item=item, flow_agent=flow_agent, part_label=part_label)
        pairs = _trees(session=session, item=item, branch=branch, repos=repos)
        holder = _opening_holder(session=session, db_uri=db_uri, trees=[tree for tree, _ in pairs.values()], ask=ask,
                                 take_background=take_background)
        code = wt._project(session, project_id=item.project_id).code
        if ask.go_pick and GoPick.model_validate(ask.go_pick).harness == "anton":
            _check_anton_ports(code.environment.port_names)
        ports = saved_preview_ports(session=session, code=code, ask_id=ask_id, opened_seq=opened_seq, part_label=part_label)
        folders = [(repo.repo, pairs[repo.resource_id][1]) for repo in repos
                   if repo.resource_id in pairs and pairs[repo.resource_id][1].removed_at is None]
        session.expunge_all()
    if ports is None:
        with write_transaction(db_uri=db_uri) as session:
            item = get_work_item_in_transaction(session=session, owner_user_id=owner, work_item_id=work_item_id)
            _opening(session=session, item=item, flow_agent=flow_agent, ask_id=ask_id, opened_seq=opened_seq,
                     preparing=False, part_label=part_label)
            ports = preview_ports(session=session, code=code, ask_id=ask_id, opened_seq=opened_seq, part_label=part_label)
    uncommitted = []
    for repo, folder in folders:
        if paths := _paths(manager=wt._manager(wt._row_root(folder)), row=folder, branch=branch):
            uncommitted.append(UncommittedFiles(repo=repo, paths=paths[:UNCOMMITTED_LIMIT],
                                                more=max(0, len(paths) - UNCOMMITTED_LIMIT)))
    return WorktreePreview(**holder.model_dump(), uncommitted=uncommitted, ports=ports)


def _checkout(*, manager: WorkspaceManager, db_uri: str, item: WorkItem, repository: WorkItemRepository,
              resource: RepositoryResource, branch: str, part: bool, position: int, removed: FactoryWorktree | None = None,
              retired: bool = False) -> Checkout:
    problem = wt.checkout_problem(resource)
    if problem:
        raise wt.WorktreeRefused("checkout_failed", problem)
    if resource.local_path is None or not item.branch:
        raise wt.WorktreeRefused("checkout_failed", "The work item's branch or repository folder is missing")
    info = manager.inspect(resource.local_path)
    if not info.repository_root:
        raise wt.WorktreeRefused("checkout_failed", "The selected Project folder is not a Git checkout")
    source = Path(info.repository_root)
    root = wt._workspaces_root(manager.root)
    if removed is None:
        # This private identity is stable even if the sidecar exits after git worktree add
        # but before its row commits. A retry verifies and adopts only that exact checkout.
        key = "bw_" + hashlib.sha256("\0".join((db_uri, item.owner_user_id, item.id, resource.id, branch)).encode()).hexdigest()
    else:
        # A removed folder comes back under the key and path its row recorded, never
        # a new hash, so a folder made before its work item's ID changed comes back
        # where it was.
        key = removed.session_id
        if not is_factory_branch_key(key) or Path(removed.path) != root / key / resource.id:
            raise wt.WorktreeRefused("checkout_failed", "The branch's recorded checkout has moved")
    wt._private_folders(manager.root, "workspaces", key)
    folder = root / key / resource.id
    if not wt.is_child_name(resource.id) or folder.parent.resolve() != root / key:
        raise wt.WorktreeRefused("checkout_failed", "The branch's working folder is unavailable")
    revision = manager.git.run(source, "rev-parse", "--verify", f"refs/heads/{item.branch}^{{commit}}", check=False)
    if revision.returncode:
        raise wt.WorktreeRefused("base_branch_missing", wt.git_failure(revision))
    row = FactoryWorktree(public_id=wt._new_public_id(), owner_user_id=item.owner_user_id, session_id=key,
                          work_item_id=item.id, position=position, kind="worktree", resource_id=resource.id,
                          source_path=str(source), path=str(folder), root_path=str(manager.root), commit=revision.stdout.strip(),
                          base_branch=repository.base_branch, created_at=datetime.now(UTC))
    if removed is not None:
        if row.source_path != removed.source_path:
            raise wt.WorktreeRefused("checkout_failed", "The branch's recorded checkout has moved")
        row.public_id, row.id = removed.public_id, removed.id
    result = Checkout(manager=manager, resource=resource, repository=repository, row=row, branch=branch, source_dirty=info.dirty)
    if os.path.lexists(folder):
        if retired:
            raise wt.WorktreeRefused("branch_taken", "A different folder now occupies the retired worktree's path")
        _paths(manager=manager, row=row, branch=branch)
        row.commit = manager.git.run(folder, "rev-parse", "--verify", "HEAD").stdout.strip()
        return result
    create_part = part and (removed is None or retired)
    if create_part:
        existing = manager.git.run(source, "show-ref", "--verify", "--quiet", f"refs/heads/{branch}", check=False)
        if existing.returncode == 0:
            raise wt.WorktreeRefused("branch_taken", f"Branch {branch} already exists outside this part's worktree")
        from cowork.factory.work_item_branch import GitFailed, create_part_ref

        try:
            made = create_part_ref(repository, source, branch, row.commit)
        except GitFailed as exc:
            raise wt.WorktreeRefused("branch_taken", str(exc)) from exc
        result.generation = made.generation
        result.new_branch_commit = made.commit
    added = manager.git.run(source, "worktree", "add", "--", str(folder), branch, check=False)
    if added.returncode:
        registered = _registered_paths(manager=manager, source=source, branch=branch)
        other = registered - {folder}
        # A failed checkout hook can leave its new folder/branch registered.
        owned_branch = folder in registered
        if os.path.lexists(folder) or owned_branch:
            wt._discard(manager, session_id=key, name=resource.id, source_path=str(source), path=str(folder))
        if create_part and not other:
            _remove_part_ref(result)
        raise wt.WorktreeRefused("branch_taken" if other else "checkout_failed", wt.git_failure(added))
    result.new_folder = True
    try:
        wt._private_folders(manager.root, "workspaces", key, resource.id)
        row.commit = manager.git.run(folder, "rev-parse", "--verify", "HEAD").stdout.strip()
    except Exception:
        _compensate(made=[result])
        raise
    return result


def _remove_part_ref(checkout: Checkout) -> None:
    source = Path(checkout.row.source_path)
    common = checkout.manager.git.run(source, "rev-parse", "--path-format=absolute", "--git-common-dir").stdout.strip()
    if checkout.generation and branch_generation(Path(common), checkout.branch) == checkout.generation:
        checkout.manager.git.run(source, "update-ref", "--no-deref", "-d", f"refs/heads/{checkout.branch}",
                                 checkout.new_branch_commit, check=False)


def _compensate(*, made: list[Checkout]) -> None:
    for checkout in reversed(made):
        if not checkout.new_folder:
            continue
        row = checkout.row
        manager = checkout.manager
        wt._undo(manager, session_id=row.session_id, made=[
            wt._MadeFolder(name=checkout.resource.id, checkout=row.source_path, path=row.path),
        ])
        if checkout.new_branch_commit:
            source = Path(row.source_path)
            try:
                if not _registered_paths(manager=manager, source=source, branch=checkout.branch):
                    _remove_part_ref(checkout)
            except (WorkspaceError, OSError):
                logger.warning("Could not remove the unassigned part branch", extra={"branch": checkout.branch}, exc_info=True)


def prepare(*, db_uri: str, owner: str, session_id: str, work_item_id: str, flow_agent: FlowAgent, part_label: str | None,
            ask_id: str, opened_seq: int, expected: str | None, environment: dict[str, str], retry_setup: bool,
            take_background: bool = False) -> wt.PreparedFolders:
    deadline = wt._setup_deadline()
    with wt.session_worktree_lock(session_id), ExitStack() as preparation:
        with branch_operation_lock(db_uri=db_uri, work_item_id=work_item_id):
            with read_transaction(db_uri=db_uri) as session:
                item = get_work_item_in_transaction(session=session, owner_user_id=owner, work_item_id=work_item_id)
                ask = _opening(session=session, item=item, flow_agent=flow_agent, ask_id=ask_id, opened_seq=opened_seq,
                               preparing=True, part_label=part_label, session_id=session_id)
                continues = _continues(ask)
                branch, repos = _selection(item=item, flow_agent=flow_agent, part_label=part_label)
                project = wt._project(session, project_id=item.project_id)
                if not repos:
                    # Since a work item can run in a Project's plain folders, name why a writer can't.
                    remote = item.repositories or project.remote_repositories()
                    raise wt.WorktreeRefused("no_repository_selected" if remote else "no_remote_repository", None)
                if not branch or not item.branch or not is_valid_branch_name(branch):
                    raise wt.WorktreeRefused("base_branch_missing", "The work item's branch is missing")
                retired = retired_branch_tips(session=session, work_item_id=item.id)
                pairs = _trees(session=session, item=item, branch=branch, repos=repos)
                code = project.code
                anton = GoPick.model_validate(ask.go_pick).harness == "anton"
                if anton:
                    _check_anton_ports(code.environment.port_names)
                confined_project = None
                if anton and flow_agent in WRITERS and desktop_sandbox_on():
                    confined_project = Path(project.folder)
                leases = branch_leases(session=session, session_id=session_id)
                if wt._session_rows(session, owner_user_id=owner, session_id=session_id):
                    raise wt.WorktreeRefused("checkout_failed", "The session already uses a detached workspace")
                if leases and (len(leases) != len(repos) or any(
                    entry.lease.ask_id != ask_id or entry.lease.opened_seq != opened_seq or entry.tree.branch != branch
                    or entry.folder.work_item_id != item.id or entry.folder.resource_id != repo.resource_id
                    for entry, repo in zip(leases, repos, strict=True)
                )):
                    raise wt.WorktreeRefused("checkout_failed", "The session's workspace selection has changed")
                held = _holder(session=session, db_uri=db_uri, trees=[tree for tree, _ in pairs.values()],
                               incoming=session_id, continues=continues, take_background=take_background)
                if leases and any(entry.lease.confirmed and entry.tree.holder_session_id != session_id for entry in leases):
                    raise _held(held, "worktree_not_acquired")
                if held.holder_busy or (held.holder_session_id != expected and not leases):
                    raise _held(held, "holder_changed")
                session.expunge_all()
            if to_restore := [repo for repo in repos if repo.resource_id in retired]:
                from cowork.factory.work_item_branch import BranchBlocked, GitFailed, create_repository_branches

                try:
                    create_repository_branches(db_uri=db_uri, item=item, branch=item.branch, repositories=to_restore,
                                               environment=environment)
                except BranchBlocked as exc:
                    raise wt.WorktreeRefused("branch_taken", "A different branch already uses this work item's name.") from exc
                except (GitFailed, WorkspaceError) as exc:
                    raise wt.WorktreeRefused("checkout_failed", "The work item's retired branch could not be restored.") from exc
            root = preparation.enter_context(wt.folder_at_start(db_uri=db_uri, owner=owner, project_id=item.project_id))
            resources = wt._repositories(code)
            made: list[Checkout] = []
            ordered: list[Checkout] = []
            dirty: dict[str, list[str]] = {}
            try:
                for position, repo in enumerate(repos):
                    resource = resources.get(repo.resource_id)
                    if resource is None:
                        raise wt.WorktreeRefused("checkout_failed", "The work item's repository is no longer in the Project")
                    pair = pairs.get(repo.resource_id)
                    manager = wt._manager(wt._row_root(pair[1]) if pair else root)
                    if pair and pair[1].removed_at is None:
                        _, row = pair
                        dirty[repo.resource_id] = _paths(manager=manager, row=row, branch=branch,
                                                         confined_project=confined_project)
                        checkout = Checkout(manager=manager, resource=resource, repository=repo, row=row, branch=branch,
                                            source_dirty=wt._source_dirty(manager, row.source_path))
                    else:
                        if confined_project is not None and resource.local_path:
                            common = manager.git.run(Path(resource.local_path).expanduser(), "rev-parse",
                                                     "--path-format=absolute", "--git-common-dir").stdout.strip()
                            _check_git_storage(common, confined_project)
                        checkout = _checkout(manager=manager, db_uri=db_uri, item=item, repository=repo, resource=resource,
                                             branch=branch, part=part_label is not None, position=position,
                                             removed=pair[1] if pair else None, retired=bool(pair and pair[0].branch_retired_at))
                        made.append(checkout)
                        if confined_project is not None:
                            verify_folder(manager=manager, row=checkout.row, branch=branch, confined_project=confined_project)
                    ordered.append(checkout)
                with _handover(db_uri=db_uri, holder=held, expected=expected), write_transaction(db_uri=db_uri) as session:
                    item = get_work_item_in_transaction(session=session, owner_user_id=owner, work_item_id=work_item_id)
                    continues = _continues(_opening(session=session, item=item, flow_agent=flow_agent, ask_id=ask_id,
                                                    opened_seq=opened_seq, preparing=True, part_label=part_label,
                                                    session_id=session_id))
                    if _selection(item=item, flow_agent=flow_agent, part_label=part_label) != (branch, repos):
                        raise WorktreeHeld("opening_changed")
                    pairs = _trees(session=session, item=item, branch=branch, repos=repos)
                    trees = [tree for tree, _ in pairs.values()]
                    _stop_and_transfer(session=session, db_uri=db_uri, trees=trees, incoming=session_id,
                                       expected=expected, continues=continues, take_background=take_background)
                    ports = acquire_ports(session=session, code=code, session_id=session_id, ask_id=ask_id,
                                          opened_seq=opened_seq, part_label=part_label)
                    if part_label is not None:
                        record_part_branch(session=session, item=item, label=part_label, branch=branch)
                    now = datetime.now(UTC)
                    for pos, checkout in enumerate(ordered):
                        row = checkout.row
                        if row.id is None:
                            session.add(row)
                            session.flush()
                            session.add(FactoryBranchWorktree(worktree_id=row.id, work_item_id=item.id,
                                                             resource_id=checkout.resource.id, branch=branch,
                                                             holder_session_id=session_id,
                                                             branch_generation=checkout.generation))
                            session.flush()
                        elif pairs[checkout.resource.id][1].removed_at is not None:
                            stored = pairs[checkout.resource.id][1]
                            stored.removed_at, stored.prepared_at, stored.setup = None, None, None
                            stored.commit = row.commit
                            pairs[checkout.resource.id][0].branch_retired_at = None
                            if checkout.new_branch_commit:
                                pairs[checkout.resource.id][0].branch_generation = checkout.generation
                        if checkout.new_branch_commit:
                            repository_row = session.exec(select(FactoryWorkItemRepositoryRow).where(
                                FactoryWorkItemRepositoryRow.work_item_id == item.id,
                                FactoryWorkItemRepositoryRow.resource_id == checkout.resource.id,
                            )).one()
                            record_lifetime(repository_row, branch, now, retiring=False)
                        if session.get(FactoryBranchLease, (session_id, row.id)) is None:
                            session.add(FactoryBranchLease(session_id=session_id, worktree_id=row.id, position=pos,
                                                          ask_id=ask_id, opened_seq=opened_seq, acquired_at=now))
            except BaseException:
                # The opening keeps its previewed ports, so Retry offers the numbers the user saw.
                _compensate(made=made)
                raise
        notifier_for(db_uri=db_uri).publish()
        targets = [wt._Target(row=c.row, resource=c.resource) for c in ordered
                   if c.row.prepared_at is None or (retry_setup and c.row.setup and not wt.SetupResult.model_validate_json(c.row.setup).ok)]
        if targets:
            try:
                setup = wt._prepare(db_uri=db_uri, code=code, targets=targets, environment=environment,
                                    deadline=deadline, ports=ports)
            except Exception:
                with write_transaction(db_uri=db_uri) as session:
                    release_in_transaction(session=session, session_id=session_id, owner=owner)
                raise
        else:
            # The same reservation keeps its failed setup until the user chooses Start anyway or Retry.
            setup = wt._last_setup([c.row for c in ordered])
            if setup and setup.ok and not leases:
                setup = None
        return wt.PreparedFolders(ports=ports, setup=setup, worktrees=[
            wt.WorktreeEntry(worktree_id=c.row.public_id, path=c.row.path, resource_id=c.resource.id,
                             commit=c.row.commit, source_dirty=c.source_dirty, reused=c.resource.id in dirty,
                             uncommitted=dirty.get(c.resource.id, [])) for c in ordered
        ])


def add_branch_folder(*, db_uri: str, owner: str, session_id: str, work_item_id: str, resource_id: str) -> wt.AddedFolder:
    """Give a running writer the work item's branch's folder in a repository that its ``repository_add`` added to the
    work item, beside the folders its go gave it, and hold it as it holds those: a lease under the same opening, after
    theirs. The writer's restore then brings it back, ``pr_create_draft`` pushes from it, and the writer's release
    hands it on with the others. The branch must already be made in that repository
    (``work_item_branch.create_repository_branches``). A Build part works only in its part's repositories, so it gets
    none. The folder gets its ``.worktreeinclude`` copy and setup at the next prepare that takes it, since both run
    in desktop main's environment."""
    with wt.session_worktree_lock(session_id), ExitStack() as preparation:
        with branch_operation_lock(db_uri=db_uri, work_item_id=work_item_id):
            with read_transaction(db_uri=db_uri) as session:
                item = get_work_item_in_transaction(session=session, owner_user_id=owner, work_item_id=work_item_id)
                leases = branch_leases(session=session, session_id=session_id)
                if not leases or not _authorized(session=session, session_id=session_id, leases=leases):
                    raise WorktreeHeld("worktree_not_acquired")
                branch = item.branch
                if not branch or any(entry.tree.work_item_id != item.id or entry.tree.branch != branch
                                     for entry in leases):
                    raise wt.WorktreeRefused(
                        "checkout_failed", "Only a writer on the work item's own branch gets a folder in another repository",
                    )
                repository = next((repo for repo in item.repositories if repo.resource_id == resource_id), None)
                if repository is None or repository.branch_created_at is None:
                    raise wt.WorktreeRefused("base_branch_missing", "The work item's branch isn't made in this repository")
                if _trees(session=session, item=item, branch=branch, repos=[repository]):
                    raise wt.WorktreeRefused("checkout_failed", "The work item's branch already has a folder in this repository")
                project = wt._project(session, project_id=item.project_id)
                opening = leases[0].lease
                session.expunge_all()
            resource = wt._repositories(project.code).get(resource_id)
            if resource is None:
                raise wt.WorktreeRefused("checkout_failed", "The work item's repository is no longer in the Project")
            root = preparation.enter_context(wt.folder_at_start(db_uri=db_uri, owner=owner, project_id=item.project_id))
            manager = wt._manager(root)
            checkout = _checkout(manager=manager, db_uri=db_uri, item=item, repository=repository, resource=resource,
                                 branch=branch, part=False, position=item.repositories.index(repository))
            try:
                with write_transaction(db_uri=db_uri) as session:
                    current = branch_leases(session=session, session_id=session_id)
                    if ([entry.lease.worktree_id for entry in current] != [entry.lease.worktree_id for entry in leases]
                            or not _authorized(session=session, session_id=session_id, leases=current)):
                        raise WorktreeHeld("worktree_not_acquired")
                    row = checkout.row
                    session.add(row)
                    session.flush()
                    session.add(FactoryBranchWorktree(worktree_id=row.id, work_item_id=item.id, resource_id=resource.id,
                                                     branch=branch, holder_session_id=session_id))
                    session.flush()
                    now = datetime.now(UTC)
                    confirmed = all(entry.lease.confirmed for entry in current)
                    session.add(FactoryBranchLease(
                        session_id=session_id, worktree_id=row.id, position=max(entry.lease.position for entry in current) + 1,
                        ask_id=opening.ask_id, opened_seq=opening.opened_seq, acquired_at=now, confirmed=confirmed,
                    ))
                    if confirmed:
                        # An unconfirmed lease gets its record when the launch confirms them all (``confirm``).
                        confirm_session_worktrees(
                            session=session, owner_user_id=owner, session_id=session_id, project_id=item.project_id,
                            work_item_id=item.id,
                            assignments=[ConfirmedWorktree(repo=repository.repo, branch=branch, confirmed_at=now)],
                        )
            except BaseException:
                _compensate(made=[checkout])
                raise
        notifier_for(db_uri=db_uri).publish()
    return wt.AddedFolder(ref=branch, worktree=wt.WorktreeEntry(
        worktree_id=row.public_id, path=row.path, resource_id=resource.id, commit=row.commit,
        source_dirty=checkout.source_dirty, reused=False,
    ))


def release_in_transaction(*, session: Session, session_id: str, owner: str,
                           unconfirmed_opening: tuple[str, int] | None = None) -> bool:
    leases = branch_leases(session=session, session_id=session_id)
    if not leases or any(entry.folder.owner_user_id != owner for entry in leases):
        return False
    if unconfirmed_opening is not None and any(
        entry.lease.confirmed or (entry.lease.ask_id, entry.lease.opened_seq) != unconfirmed_opening for entry in leases
    ):
        return False
    for entry in leases:
        if entry.tree.holder_session_id == session_id:
            entry.tree.holder_session_id = None
            from cowork.factory.lifecycle_wake import notify_folder_release
            notify_folder_release(session)
    release_ports(session=session, session_id=session_id, opening=unconfirmed_opening)
    return True


def session_folders(*, session: Session, session_id: str, owner: str) -> list[BranchLease]:
    leases = branch_leases(session=session, session_id=session_id)
    if any(entry.folder.owner_user_id != owner for entry in leases):
        raise wt.SessionNotFound
    if leases and not _authorized(session=session, session_id=session_id, leases=leases):
        held = _holder(session=session, db_uri=None, trees=[entry.tree for entry in leases], incoming=session_id)
        raise _held(held, "worktree_not_acquired")
    return leases


def restored_folders(*, db_uri: str, owner: str, session_id: str) -> wt.PreparedFolders | None:
    with read_transaction(db_uri=db_uri) as session:
        folders = session_folders(session=session, session_id=session_id, owner=owner)
        if not folders:
            return None
        ports = session_ports(session=session, session_id=session_id)
        session.expunge_all()
    entries = []
    for entry in folders:
        row = entry.folder
        manager = wt._manager(wt._row_root(row))
        entries.append(wt.WorktreeEntry(
            worktree_id=row.public_id, path=row.path, resource_id=row.resource_id,
            commit=row.commit, reused=True, source_dirty=wt._source_dirty(manager, row.source_path),
            uncommitted=_paths(manager=manager, row=row, branch=entry.tree.branch),
        ))
    return wt.PreparedFolders(ports=ports, setup=None, worktrees=entries)


def remove_branch_folder(*, db_uri: str, owner: str, worktree_id: str, item_id: str) -> bool:
    with branch_operation_lock(db_uri=db_uri, work_item_id=item_id):
        with read_transaction(db_uri=db_uri) as session:
            row = session.exec(select(FactoryWorktree).where(FactoryWorktree.public_id == worktree_id)).one_or_none()
            if not row or row.owner_user_id != owner or row.work_item_id != item_id:
                raise wt.WorktreeNotFound
            tree = session.get(FactoryBranchWorktree, row.id)
            if tree is None or tree.work_item_id != item_id:
                raise wt.WorktreeNotFound
            if tree.holder_session_id:
                raise _held(_holder(session=session, db_uri=None, trees=[tree], incoming=None), "worktree_held")
            if row.removed_at:
                return True
            session.expunge(row)
        wt._remove(wt._manager(wt._row_root(row)), row)
        assert row.id is not None
        wt._mark_removed(db_uri=db_uri, row_id=row.id, owner_user_id=owner, work_item_id=item_id)
        return True
