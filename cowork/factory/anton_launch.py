"""Bind a Factory Anton chat to its approved work and dispatch its first interactive turn."""

from __future__ import annotations

import inspect
import logging
import os
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

from sqlmodel import Session, col, select

from cowork.coding.control_errors import StateConflict
from cowork.coding.skill_layers import (
    EXHAUSTED_ERRNOS, SkillUnavailable, log_skill_unavailable, pinned_manifest,
)
from cowork.coding.workspace import WorkspaceError
from cowork.desktop_sandbox import desktop_sandbox_on
from cowork.common.paths import dir_open, opened_subdir_nofollow
from cowork.common.settings.app_settings import TurnQueueSettings
from cowork.factory.stage_steps import stage_steps_instruction
from cowork.factory.anton_events import read_anton_launch
from cowork.factory.ask_broker import reopen_launch_ask
from cowork.factory.ask_records import proposal_of
from cowork.factory.branch_worktrees import (
    AntonGitSourceUnwritable, WorktreeHeld, confirm, has_branch_authority, release_in_transaction, session_folders,
)
from cowork.factory.contract import GoCheckAnswer, GoCheckRequest, GoRefusal
from cowork.factory.engine_branch_use import branch_workspace_use, engine_branch_busy
from cowork.factory.environment import factory_owner_user_id
from cowork.factory.go_records import GO_DECISION, GoPick
from cowork.factory.launch_frame import factory_frame, names_split_part, with_frame
from cowork.factory.launches import (
    ApprovedLaunch, GoRefused, TeamSourcesUnreadable, approved_launch, check_skill_warnings, checked_skill_graph, dependency_layers, fail_launch,
    hosted_skill_runtime, skill_refusal_headers, use_go_in_transaction,
)
from cowork.factory.library import agent_images_folder, publish_pending_page
from cowork.factory.models import AskRow, FactoryEventRow, FactoryLaunchCancellation, FactorySessionRecordRow, FactorySessionRow, FactoryWorktree
from cowork.factory.notifier import notifier_for
from cowork.factory.session_launches import last_launch_state_in_transaction
from cowork.factory.session_state import SessionProjection
from cowork.factory.shared_context import shared_context_instruction
from cowork.factory.standards import (
    STANDARDS_BEFORE_MEMORY_PRECEDENCE, TEAM_BEFORE_MEMORY_PRECEDENCE, launch_standards, with_standards,
)
from cowork.factory.start_box import go_item_closed
from cowork.factory.starter_skills import launch_skills_instruction
from cowork.factory.team_guidance import read_team_guidance, team_bindings
from cowork.factory.work_item_contracts import WRITERS, FlowAgent, WorkItem
from cowork.factory.work_items import get_work_item_in_transaction, restore_failed_handoff
from cowork.factory.worktree_ports import AntonPortNameUnsupported, session_ports, validate_anton_ports
from cowork.factory.worktrees import (
    ReaderMoved, WorktreeRefused, checkout_gone, engine_workspaces, git_deadline, reader_left_revision,
    release_worktrees, session_worktree_lock,
)
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.harnesses.anton_harness.settings import asks_before_outside_writes
from cowork.models.conversation import Conversation
from cowork.models.message import Message
from cowork.schemas.responses import ResponsesRequest

logger = logging.getLogger(__name__)

#: The first anton version after the 2.26.12.10.1rc4 release, which every Factory source build is at or above.
#: hatch-vcs numbers a source build by its commit distance from that tag, which a squash merge changes, so the
#: worktree support check in ``installed_anton_version`` tells a build that can run a Factory agent from one that
#: can't.
ANTON_REQUIRED_VERSION = "2.26.12.10.1rc5.dev0"
#: The headers of the ``anton_too_old`` refusal, which the go check and an Anton opening's worktree prepare answer.
#: The required version comes always, the installed one unless no anton-agent package is installed, and the
#: problem names an ``AntonProblem``. Mirrored in cowork's src/shared/factory-contract.ts.
ANTON_INSTALLED_HEADER = "X-Cowork-Anton-Installed"
ANTON_REQUIRED_HEADER = "X-Cowork-Anton-Required"
ANTON_PROBLEM_HEADER = "X-Cowork-Anton-Problem"
#: What keeps this sidecar's Anton from running a Factory agent: no anton-agent package, a version below
#: ``ANTON_REQUIRED_VERSION``, or, for ``missing_support``, a version at or above it that can't ask before its writes
#: outside Cowork, or that lacks the worktree or provider support. The person must update an Anton with
#: ``missing_support``, and ``ANTON_REQUIRED_VERSION`` is no version to install for it, since the installed one is
#: already at or above it. Mirrored in cowork's src/shared/factory-contract.ts.
AntonProblem = Literal["not_installed", "too_old", "missing_support"]
#: The refusals of an Anton go that the same go meets again until the person updates Anton or changes the Project. The
#: worktree prepare and the go check that refuse one reopen the go's ask with it as the ask's ``launch_failure_reason``
#: (``reopen_refused_anton_go``), so the person can start the agent on another harness. Mirrored in cowork's
#: src/shared/factory-contract.ts.
AntonReopenReason = Literal["anton_too_old", "anton_git_source_unwritable", "anton_port_name_not_supported"]
#: The ``detail`` of the go check's 503 once an Anton go committed and a later step failed with an error that isn't
#: a refusal, so the sidecar can't say whether the first turn started. Retry reads the same opening. Mirrored in
#: cowork's src/shared/factory-contract.ts.
ANTON_START_UNCONFIRMED = "anton_start_unconfirmed"
#: The go check's own refusals that an Anton go answers with the contract's code, which desktop main acts on: the
#: work item is gone, and the chat already launched.
_ANTON_GO_REFUSALS: dict[str, GoRefusal] = {"work_item_not_found": "go_work_item_closed", "session_launched": "go_used"}
#: What a send to a Factory Anton agent answers once its checkout can't take another turn.
CHECKOUT_MOVED = "This agent's checkout moved off its revision. End the agent and start a new one."
BRANCH_LOST = "This agent no longer holds its branch. End the agent and start a new one."
CHECKOUT_GONE = "This agent's checkout is gone. End the agent and start a new one."


class AntonPortRefused(GoRefused):
    def __init__(self, name: str):
        super().__init__(status_code=409, detail="anton_port_name_not_supported")
        self.port_name = name


class AntonTooOld(GoRefused):
    def __init__(self, *, problem: AntonProblem, installed: str | None):
        headers = {ANTON_REQUIRED_HEADER: ANTON_REQUIRED_VERSION, ANTON_PROBLEM_HEADER: problem}
        if installed is not None:
            headers[ANTON_INSTALLED_HEADER] = installed
        super().__init__(status_code=409, detail="anton_too_old", headers=headers)
        self.problem = problem
        self.installed = installed


def anton_package_version() -> str:
    """The installed anton-agent's version, when it is at or above ``ANTON_REQUIRED_VERSION``. Raises ``AntonTooOld``
    with ``not_installed`` or ``too_old`` otherwise. It reads the package's metadata alone, so the go check refuses a
    missing or old Anton before it waits for the agent runtime's warm-up, which imports anton. A version Python's
    packaging can't read is never below the floor, so the capability check decides it."""
    try:
        installed = version("anton-agent")
    except PackageNotFoundError:
        raise AntonTooOld(problem="not_installed", installed=None) from None
    # Read here, past the package check: anton-agent depends on packaging, so it is installed wherever anton is.
    from packaging.version import InvalidVersion, Version

    try:
        below_floor = Version(installed) < Version(ANTON_REQUIRED_VERSION)
    except InvalidVersion:
        below_floor = False
    if below_floor:
        raise AntonTooOld(problem="too_old", installed=installed)
    return installed


def installed_anton_version() -> str:
    """The installed anton-agent's version, when it can run a Factory agent: at or above the floor
    (``anton_package_version``), with the worktree, usage and failover controls, and able to ask before its writes
    outside Cowork (``asks_before_outside_writes``). Raises ``AntonTooOld`` otherwise, with ``missing_support`` for an
    Anton at or above the floor, which the person must update."""
    installed = anton_package_version()
    try:
        from anton.core.llm.provider import ProviderUsageRecord, observe_usage
        from anton.core.session import ChatSession, ChatSessionConfig
        parameters = inspect.signature(observe_usage).parameters
    except (ImportError, TypeError, ValueError):
        raise AntonTooOld(problem="missing_support", installed=installed) from None
    if (not {"cell_working_directory", "worktree_dirs"}.issubset(ChatSessionConfig.__dataclass_fields__)
            or not callable(getattr(ChatSession, "close_worktree_backends", None))
            or not {"disable_model_failover", "on_gateway_request", "on_gateway_attempt"}.issubset(parameters)
            or not {"attempt_id", "agent_id"}.issubset(getattr(ProviderUsageRecord, "model_fields", {}))
            or not asks_before_outside_writes()):
        raise AntonTooOld(problem="missing_support", installed=installed)
    return installed


def refuse_an_old_anton_opening(*, db_uri: str, owner: str, ask_id: str, opened_seq: int) -> None:
    """Raise ``AntonTooOld`` for an opening whose recorded go picked Anton when this sidecar's Anton can't run a
    Factory agent, so the worktree prepare refuses before it makes a worktree or runs setup. Any other opening,
    a changed one included, is the prepare's own to check."""
    with read_transaction(db_uri=db_uri) as db:
        ask = db.get(AskRow, ask_id)
        anton = (ask is not None and ask.user_id == owner and ask.opened_seq == opened_seq
                 and ask.go_pick is not None and GoPick.model_validate(ask.go_pick).harness == "anton")
    if anton:
        installed_anton_version()


def reopen_refused_anton_go(*, db_uri: str, owner: str | None, ask_id: str, opened_seq: int | None,
                            reason: AntonReopenReason) -> None:
    """Give an unused Anton go that this sidecar refused with ``reason`` a fresh card, so the person's next click can
    pick another harness, as ``launches.reopen_changed_permission`` does for a changed permission mode. The same go
    would meet the same refusal until the person updates Anton or changes the Project. A go of another opening than
    ``opened_seq`` names, a go that was used, and a go whose work item is gone or closed stay as they are. A go Auto
    recorded adds to its work item's Auto decision log that the agent did not start, and why, and the log's page is
    published once the write commits."""
    with write_transaction(db_uri=db_uri) as db:
        row = db.get(AskRow, ask_id)
        if (row is None or row.user_id != owner or (opened_seq is not None and row.opened_seq != opened_seq)
                or row.state != "answered" or row.decision != GO_DECISION or row.go_pick is None
                or GoPick.model_validate(row.go_pick).harness != "anton"
                or row.go_used_at is not None or row.launch_session_id is not None
                or go_item_closed(session=db, row=row)):
            return
        auto_log_page_id = reopen_launch_ask(session=db, row=row, reason=reason)
    notifier_for(db_uri=db_uri).publish()
    if auto_log_page_id is not None:
        publish_pending_page(db_uri=db_uri, page_id=auto_log_page_id)


@dataclass(frozen=True)
class AntonTurnWorkspace:
    folders: tuple[Path, ...]
    ports: dict[str, int]
    flow_agent: FlowAgent | None = None
    #: The user's standards that ``flow_agent`` takes and the team's files the project switches on, under their
    #: headings (``with_standards``), or "" for none. The harness puts them in the turn's system prompt, as a Codex
    #: engine agent gets them in its instructions. Anton reads the user's memory itself, so the standards come without
    #: ``FactoryLaunchMemory``'s copy of it.
    standards: str = ""
    pinned_skills: tuple[tuple[str, Path], ...] | None = None
    #: The folders the agent reads and never writes: its project's Library ``images/``
    #: (``library.agent_images_folder``), whatever Shared context says. The harness gives them to the turn's sandbox
    #: as read-only and names them in the agent's file-access rules.
    read_folders: tuple[Path, ...] = ()


class AntonWorkspaceUnavailable(ValueError):
    """This Factory chat cannot use its former checkout or revert to the Project."""


#: What a Factory Anton turn writes to the ``.anton/.gitignore`` of the Project and of each of the agent's working
#: folders: Git then ignores the whole folder, which Anton fills with its memory, artifacts, output and scratchpad
#: environments, so ``git status`` stays clean and the agent's ``git add -A`` commits none of it. The turn writes it
#: to the Project's conversation folder too (``ignore_conversation_folder``).
ANTON_FOLDER_IGNORE = "*\n"


def _ignore_folder(*, root: Path, names: tuple[str, ...]) -> None:
    """Write ``<root>/<names...>/.gitignore`` holding ``*`` when no such file exists. An existing file stays as it is,
    and the repository's ``.git/info/exclude`` is never touched. A folder that can't be written only logs, so the
    turn still runs.

    The folders are made and opened without following a link (``opened_subdir_nofollow``, as the harness makes its
    own ``.anton`` folders under the code sandbox), and the file is created only where nothing stands. Git reads no
    ignore file through a linked folder, so a write through one would only land outside ``root``."""
    try:
        with opened_subdir_nofollow(root, *names, create=True) as folder:
            descriptor = dir_open(folder, ".gitignore", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
            with os.fdopen(descriptor, "wb") as ignore:
                ignore.write(ANTON_FOLDER_IGNORE.encode())
    except FileExistsError:
        return
    except OSError:
        logger.warning("Factory couldn't write %s/.gitignore", "/".join(names), extra={"folder_path": str(root)},
                       exc_info=True)


def ignore_anton_folder(*, root: Path) -> None:
    """Write ``<root>/.anton/.gitignore`` holding ``*`` (``_ignore_folder``), where ``root`` is the Project or one of
    the agent's working folders."""
    _ignore_folder(root=root, names=(".anton",))


def _conversation_folder_names(conversation_id: UUID) -> tuple[str, str]:
    """The folders from the Project down to the one where every local Anton turn copies its conversation's
    attachments (``cowork.services.files.staged_attachment_path``) and their web copies
    (``FileService.stage_web_images``)."""
    return ("conversations", str(conversation_id))


def conversation_folder(*, root: Path, conversation_id: UUID) -> Path:
    """The folder in the Project ``root`` that holds the copies of the conversation's attachments."""
    return root.joinpath(*_conversation_folder_names(conversation_id))


def ignore_conversation_folder(*, root: Path, conversation_id: UUID) -> None:
    """Write ``.gitignore`` holding ``*`` into the Project's ``conversation_folder`` (``_ignore_folder``). For a
    Factory agent the Project is the user's own checkout, so the copies of the chat's attachments stay out of its git
    status, as the turn's .anton folder does. Only this conversation's folder is ignored, never the Project's own
    ``conversations`` folder, which may hold the user's files."""
    _ignore_folder(root=root, names=_conversation_folder_names(conversation_id))


def _workspace(*, session: Session, owner: str, session_id: str, item: WorkItem, flow_agent: FlowAgent, allow_failed_setup: bool,
               opening: tuple[str, int] | None, resumed: bool = False) -> AntonTurnWorkspace:
    folders = engine_workspaces(session=session, owner=owner, session_id=session_id, item=item,
                                flow_agent=flow_agent, allow_failed_setup=allow_failed_setup, opening=opening, resumed_reader=resumed,
                                confined_anton_writer=flow_agent in WRITERS and desktop_sandbox_on())
    if not folders:
        raise AntonWorkspaceUnavailable("This Factory agent has no prepared working folder.")
    ports = session_ports(session=session, session_id=session_id)
    validate_anton_ports(ports)
    return AntonTurnWorkspace(tuple(Path(folder.workspace_path) for folder in folders), ports, flow_agent)


def verified_anton_skills(conversation_id: str, digest: str | None) -> tuple[tuple[str, Path], ...] | None:
    """Native skill roots for a confirmed chat, read from the manifest its launch recorded."""
    if digest is None:
        return None
    snapshot = hosted_skill_runtime().snapshots / str(UUID(conversation_id))
    try:
        manifest, _ = pinned_manifest(snapshot, digest, verify_files=True)
    except (ValueError, OSError) as error:
        if isinstance(error, OSError) and error.errno in EXHAUSTED_ERRNOS:
            raise
        raise AntonWorkspaceUnavailable("skill_unavailable") from error
    return tuple((skill.name, snapshot / skill.name) for skill in manifest.skills)


def requires_anton_turn(*, session: Session, conversation_id: str, project_id: str | None) -> bool:
    if not _factory_chat_ready(session=session, conversation_id=conversation_id, project_id=project_id):
        return False
    # An existing agent can outlive the sidecar or Anton build that launched it.
    installed_anton_version()
    state = last_launch_state_in_transaction(session=session, session_id=conversation_id)
    if state is not None:
        verified_anton_skills(conversation_id, state[0].skill_bundle_digest)
    return True


def _factory_chat_ready(*, session: Session, conversation_id: str, project_id: str | None) -> bool:
    """Recognize Factory-owned chats, and refuse a send before routing or saving its turn to an agent that has
    closed, to a writer that no longer holds its branch, to a reader whose checkout moved off its revision, and to an
    agent whose checkout is gone from disk."""
    row = session.get(FactorySessionRow, conversation_id)
    if row is None:
        return False
    projection = SessionProjection.model_validate(row.projection)
    if projection.harness != "anton":
        return False
    record = session.get(FactorySessionRecordRow, conversation_id)
    if not projection.records_deleted and (record is None or record.agent != "anton"):
        return False
    if (row.project_id != project_id or row.user_id != factory_owner_user_id() or record is None
            or projection.state == "done" or TurnQueueSettings().is_remote):
        raise AntonWorkspaceUnavailable("This Factory agent cannot start another turn here.")
    if record.flow_agent in WRITERS:
        if not has_branch_authority(session=session, session_id=conversation_id):
            raise AntonWorkspaceUnavailable(BRANCH_LOST)
    elif reader_left_revision(session=session, owner=row.user_id, session_id=conversation_id):
        raise AntonWorkspaceUnavailable(CHECKOUT_MOVED)
    if checkout_gone(session=session, owner=row.user_id, session_id=conversation_id):
        raise AntonWorkspaceUnavailable(CHECKOUT_GONE)
    return True


@contextmanager
def anton_turn_workspace(*, db_uri: str | None, conversation_id: str, project_id: str) -> Iterator[AntonTurnWorkspace | None]:
    """Keep an agent's branch from transferring during this turn. Ordinary chats have no claim.

    The first lookup includes ended agents and rows retained after Delete records. Only a
    conversation that was never an Anton agent falls back to ordinary Project settings.
    """
    if db_uri is None:
        yield None
        return
    with read_transaction(db_uri=db_uri) as db:
        factory_agent = _factory_chat_ready(session=db, conversation_id=conversation_id, project_id=project_id)
    if not factory_agent:
        yield None
        return

    with ExitStack() as use:
        try:
            use.enter_context(branch_workspace_use(db_uri=db_uri, session_id=conversation_id))
            with read_transaction(db_uri=db_uri) as db:
                launch = read_anton_launch(db=db, db_uri=db_uri, session_id=conversation_id)
                if (launch is None or launch.scope.project_id != project_id or not launch.scope.work_item_id
                        or launch.scope.user_id != factory_owner_user_id()):
                    raise AntonWorkspaceUnavailable("This Factory agent no longer has an active launch.")
                item = get_work_item_in_transaction(session=db, owner_user_id=launch.scope.user_id,
                                                    work_item_id=launch.scope.work_item_id)
                row = db.get(FactorySessionRow, conversation_id)
                if row is None or SessionProjection.model_validate(row.projection).state == "done":
                    raise AntonWorkspaceUnavailable("This Factory agent has ended.")
                record = db.get(FactorySessionRecordRow, conversation_id)
                assert record is not None  # read_anton_launch checked this record in the same transaction.
                workspace = _workspace(session=db, owner=launch.scope.user_id, session_id=conversation_id,
                                       item=item, flow_agent=record.flow_agent, allow_failed_setup=True,
                                       opening=None, resumed=True)
                workspace = replace(
                    workspace, pinned_skills=verified_anton_skills(conversation_id, launch.skill_bundle_digest),
                )
                flow_agent = record.flow_agent
                standards = launch_standards(session=db)
                bindings = team_bindings(session=db, project_id=project_id)
        except ReaderMoved as error:
            raise AntonWorkspaceUnavailable(CHECKOUT_MOVED) from error
        except (StateConflict, WorktreeHeld, WorktreeRefused, WorkspaceError, OSError) as error:
            raise AntonWorkspaceUnavailable("This Factory agent no longer holds its working folders.") from error
        # Read once the transaction has closed, since the team's files come from git.
        workspace = replace(workspace, standards=with_standards(
            memory_md="", standards=standards, flow_agent=flow_agent, precedence=STANDARDS_BEFORE_MEMORY_PRECEDENCE,
            team=read_team_guidance(bindings=bindings), team_precedence=TEAM_BEFORE_MEMORY_PRECEDENCE,
        ))
        images = agent_images_folder(db_uri=db_uri, project_id=project_id)
        if images is not None:
            workspace = replace(workspace, read_folders=(images,))
        try:
            yield workspace
        finally:
            use.close()
            release_ended_anton(db_uri=db_uri, session_id=conversation_id)


def release_ended_anton(*, db_uri: str, session_id: str) -> None:
    """Return writer ports after the ended turn has drained; End agent and turn exit may arrive in either order."""
    if engine_branch_busy(db_uri=db_uri, session_id=session_id):
        return
    with read_transaction(db_uri=db_uri) as db:
        row = db.get(FactorySessionRow, session_id)
        projection = SessionProjection.model_validate(row.projection) if row is not None else None
        if projection is None or projection.harness != "anton":
            return
        launch = last_launch_state_in_transaction(session=db, session_id=session_id)
        if launch is None or launch[1]:
            return
        if projection.state != "done" and db.get(FactoryLaunchCancellation, session_id) is None:
            return
        owner = row.user_id
        detached = db.exec(select(FactoryWorktree.id).where(
            FactoryWorktree.session_id == session_id, FactoryWorktree.owner_user_id == owner,
            FactoryWorktree.kind != "project_folder", col(FactoryWorktree.removed_at).is_(None),
        ).limit(1)).first()
    if launch[0].skill_bundle_digest is not None:
        hosted_skill_runtime().cleanup(str(UUID(session_id)))
    if detached is not None:
        release_worktrees(db_uri=db_uri, owner_user_id=owner, session_id=session_id, expected_seq=launch[0].seq)
    else:
        with write_transaction(db_uri=db_uri) as db:
            release_in_transaction(session=db, session_id=session_id, owner=owner)


def discard_empty_anton_chat(*, session: Session, session_id: str) -> bool:
    """Discard a chat that never saved a message, in its launch's failure or End transaction."""
    chat_id = UUID(session_id)
    if session.exec(select(Message.id).where(Message.conversation_id == chat_id).limit(1)).first() is not None:
        return False
    chat = session.get(Conversation, chat_id)
    if chat is not None:
        session.delete(chat)
    return True


def end_pending_anton_start(*, session: Session, ask: AskRow, session_id: str, reason: str) -> None:
    """End can race the first save. A saved question keeps its chat, while an empty launch can be retried, unless
    its work item is gone or closed (``go_item_closed``): no go on that item can start, so its ask stays answered,
    as ``launches.fail_launch`` leaves it."""
    if not discard_empty_anton_chat(session=session, session_id=session_id):
        ask.go_used_at = datetime.now(UTC)
        return
    if ask.handoff is not None:
        launch = last_launch_state_in_transaction(session=session, session_id=session_id)
        if launch is not None:
            restore_failed_handoff(session=session, owner=ask.user_id, item_id=ask.work_item_id,
                                   launch_seq=launch[0].seq, session_id=session_id)
    session.add(FactoryLaunchCancellation(session_id=session_id, ask_id=ask.ask_id))
    if not go_item_closed(session=session, row=ask):
        reopen_launch_ask(session=session, row=ask, reason=reason)


def fail_anton_start(*, db_uri: str, session_id: str, ask_id: str) -> None:
    """Keep the failed launch in Factory history and discard a newly created, empty chat."""
    fail_launch(db_uri=db_uri, session_id=session_id, ask_id=ask_id, reason="spawn_failed", harnesses=("anton",))


def confirm_anton_first_turn(*, db_uri: str, session_id: str, ask_id: str) -> None:
    """Publish this committed launch to reconnecting windows after the producer saved its first question."""
    with write_transaction(db_uri=db_uri) as db:
        ask = db.get(AskRow, ask_id)
        if ask is None or ask.launch_session_id != session_id:
            raise GoRefused(status_code=409, detail="go_cancelled")
        if ask.go_used_at is None:
            ask.go_used_at = datetime.now(UTC)
    notifier_for(db_uri=db_uri).publish()


@dataclass(frozen=True)
class _ReservedFolder:
    """A branch folder a writer's go check found reserved for it, which its commit finds unchanged."""
    worktree_id: int
    acquired_at: datetime
    branch: str
    path: str


def _reserved_folders(*, session: Session, session_id: str, owner: str) -> tuple[_ReservedFolder, ...]:
    return tuple(_ReservedFolder(worktree_id=entry.lease.worktree_id, acquired_at=entry.lease.acquired_at,
                                 branch=entry.tree.branch, path=entry.folder.path)
                 for entry in session_folders(session=session, session_id=session_id, owner=owner))


def _approved_anton_launch(*, session: Session, request: GoCheckRequest) -> ApprovedLaunch:
    """The go check's reads, with the refusals desktop main acts on. A work item that is gone, or isn't this
    owner's, reads as closed, and a chat that already launched reads as a used go, whose start desktop main
    recovers."""
    try:
        launch = approved_launch(session=session, request=request)
    except GoRefused as refusal:
        if refusal.detail in _ANTON_GO_REFUSALS:
            raise GoRefused(status_code=409, detail=_ANTON_GO_REFUSALS[refusal.detail]) from None
        raise
    if launch.item is None or launch.row.user_id != factory_owner_user_id():
        raise GoRefused(status_code=409, detail="go_work_item_closed")
    return launch


def _release_skill_refusal(*, db_uri: str, session_id: str, owner: str, opening: tuple[str, int]) -> None:
    with write_transaction(db_uri=db_uri) as db:
        release_in_transaction(session=db, session_id=session_id, owner=owner, unconfirmed_opening=opening)


def _launch_facts(item: WorkItem) -> dict[str, Any]:
    """What a launch depends on. A source's title can land between the check and the write, and the write reads the
    title again for the frame, so a new title refuses no Start."""
    return item.model_dump(exclude={"title", "updated_at"})


def launch_anton(*, db_uri: str, request: GoCheckRequest, start_turn: Callable[[ResponsesRequest], None],
                 deadline: float) -> GoCheckAnswer:
    """Create the conversation and consume the go atomically before any observer sees a turn. Once the go commits,
    an error that isn't a refusal answers ``ANTON_START_UNCONFIRMED``: the first turn may have started."""
    chat_id = UUID(request.session_id)
    session_id = str(chat_id)

    with session_worktree_lock(session_id), ExitStack() as rollback, ExitStack() as graph_read:
        with read_transaction(db_uri=db_uri) as db:
            row, checked_pick, checked_item = _approved_anton_launch(session=db, request=request)
            if TurnQueueSettings().is_remote:
                raise GoRefused(status_code=409, detail="go_unsupported")
            installed = installed_anton_version()
            checked_proposal = proposal_of(row=row)
            try:
                reservation = _reserved_folders(session=db, session_id=session_id, owner=row.user_id)
                with git_deadline(deadline):
                    workspace = _workspace(session=db, owner=row.user_id, session_id=session_id, item=checked_item,
                                           flow_agent=checked_pick.flow_agent, allow_failed_setup=request.allow_failed_setup,
                                           opening=(row.ask_id, row.opened_seq))
            except AntonGitSourceUnwritable:
                raise GoRefused(status_code=409, detail="anton_git_source_unwritable") from None
            except AntonPortNameUnsupported as error:
                raise AntonPortRefused(error.name) from None
            except (WorktreeHeld, WorktreeRefused, AntonWorkspaceUnavailable, WorkspaceError, OSError):
                if time.monotonic() >= deadline:
                    raise GoRefused(status_code=503, detail="go_check_late") from None
                raise GoRefused(status_code=409, detail="anton_worktree_not_ready") from None

        with write_transaction(db_uri=db_uri) as db:
            row, pick, item = _approved_anton_launch(session=db, request=request)
            if (_launch_facts(item) != _launch_facts(checked_item) or pick != checked_pick
                    or proposal_of(row=row) != checked_proposal):
                raise GoRefused(status_code=409, detail="go_changed")
            if db.get(Conversation, chat_id) is not None:
                raise GoRefused(status_code=409, detail="go_used")
            # The session lock protects detached checkouts. Writers can transfer
            # to another session, so recheck their ownership in the commit.
            try:
                held = _reserved_folders(session=db, session_id=session_id, owner=row.user_id)
            except WorktreeHeld:
                raise GoRefused(status_code=409, detail="anton_worktree_not_ready") from None
            if held != reservation or (pick.flow_agent in WRITERS and not held):
                raise GoRefused(status_code=409, detail="anton_worktree_not_ready")
            runtime = hosted_skill_runtime()
            graph_read.callback(_release_skill_refusal, db_uri=db_uri, session_id=session_id, owner=row.user_id,
                                opening=(row.ask_id, row.opened_seq))
            try:
                graph = checked_skill_graph(work_kind=item.work_kind, flow_agent=pick.flow_agent, harness="anton",
                                            layers=dependency_layers(session=db, project_id=item.project_id))
                check_skill_warnings(graph, request.skill_warning_revision)
                runtime.resolve(session_id, None, factory_graph=graph)
                rollback.callback(runtime.cleanup, session_id)
                manifest, digest = pinned_manifest(runtime.snapshots / session_id)
            except SkillUnavailable as error:
                log_skill_unavailable(error=error, session_id=session_id)
                raise GoRefused(status_code=409, detail="skill_unavailable", headers=skill_refusal_headers(error=error)) from error
            except TeamSourcesUnreadable as error:
                raise GoRefused(status_code=409, detail="team_sources_unreadable") from error
            graph_read.pop_all()
            names = {skill.name for skill in manifest.skills}
            steps = None if names_split_part(session=db, item=item, proposal=checked_proposal) else graph.stage_steps
            frame = factory_frame(item=item, flow_agent=pick.flow_agent, harness="anton", skill_slug=graph.agent_skill,
                                skill_available=graph.agent_skill in names, stage_steps=steps,
                                part_label=checked_proposal.part_label if checked_proposal else None)
            frame = with_frame(frame, stage_steps_instruction(steps))
            shared = shared_context_instruction(session=db, project_id=item.project_id, flow_agent=pick.flow_agent)
            line = launch_skills_instruction(line=row.go_start_line, role=graph.agent_skill, work_kind=item.work_kind,
                                             flow_agent=pick.flow_agent, harness="anton", available_names=names)
            # The agent runs in this sidecar with its own environment, as a Codex engine session does, so its go
            # answers no Library folders for desktop main to compare with a tab's config folders.
            issued = use_go_in_transaction(session=db, request=request.model_copy(update={"harness_version": installed}),
                                           memory_md="", extra_folders=[], library_folders=[], engine_start_line=line,
                                           engine_stage_steps=steps)
            if isinstance(issued, GoCheckAnswer):
                db.get_one(FactoryEventRow, issued.launch_seq).skill_bundle_digest = digest
                # launch_session_id spends this click immediately. The opening becomes
                # recoverable only after the registry confirms its first user question.
                row.go_used_at = None
                db.add(Conversation(id=chat_id, project_id=UUID(item.project_id), topic=issued.name,
                                    harness="anton", model=issued.model, reasoning_effort=issued.effort))
                confirm(session=db, session_id=session_id, owner=row.user_id,
                        project_id=item.project_id, work_item_id=item.id)
            if time.monotonic() >= deadline:
                raise GoRefused(status_code=503, detail="go_check_late")

        if isinstance(issued, GoCheckAnswer):
            rollback.pop_all()

    if not isinstance(issued, GoCheckAnswer):
        notifier_for(db_uri=db_uri).publish()
        raise GoRefused(status_code=409, detail=issued)
    try:
        notifier_for(db_uri=db_uri).publish()
        prompt = with_frame(frame, shared, issued.start_line)
        if len(workspace.folders) > 1:
            extra_folders = "\n".join(str(path) for path in workspace.folders[1:])
            prompt += f"\n\nAdditional repository worktrees:\n{extra_folders}"
        try:
            start_turn(ResponsesRequest(conversation=issued.session_id, model=issued.model,
                                        reasoning_effort=issued.effort, harness="anton", input=prompt, stream=True))
        except Exception as error:
            fail_anton_start(db_uri=db_uri, session_id=session_id, ask_id=request.ask_id)
            logger.warning("Factory Anton first turn failed for %s (%s)", session_id, type(error).__name__)
            raise GoRefused(status_code=409, detail="anton_start_failed") from None
        confirm_anton_first_turn(db_uri=db_uri, session_id=session_id, ask_id=request.ask_id)
    except GoRefused:
        raise
    except Exception:
        logger.exception("Factory Anton start for %s is unconfirmed after its go committed", session_id)
        raise GoRefused(status_code=503, detail=ANTON_START_UNCONFIRMED) from None
    return issued
