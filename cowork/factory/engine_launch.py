"""Consume a recorded go and attach a Codex task to its prepared Factory work item."""

import logging
import os
import time
from contextlib import ExitStack
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from typing import Protocol
from uuid import UUID

from sqlmodel import select

from cowork.coding.skill_layers import SkillUnavailable, log_skill_unavailable
from cowork.coding.contracts import CodingSession, SessionCreateRequest, TaskMode, WorkspaceMode
from cowork.coding.service_turns import FolderBusy
from cowork.coding.session_factory import FactoryTaskWorkspace
from cowork.coding.workspace import WorkspaceError
from cowork.factory.ask_records import proposal_of
from cowork.factory.branch_worktrees import WorktreeHeld, release_in_transaction
from cowork.factory.contract import GoCheckAnswer, GoCheckRequest
from cowork.factory.go_records import GoPick, engine_go_holds, engine_task_mode
from cowork.factory.permission_setting import project_permission_mode
from cowork.factory.launches import (
    GoRefused, PermissionChanged, TeamSourcesUnreadable, approved_launch, check_skill_warnings, checked_skill_graph, dependency_layers, fail_launch,
    reinstall_mcp_shim_if_missing, skill_refusal_headers, use_go_in_transaction,
)
from cowork.factory.models import AskRow, FactoryEventRow, FactoryLaunchCancellation, FactoryWorktree
from cowork.factory.notifier import notifier_for
from cowork.factory.project_extra_folders import go_extra_folders
from cowork.factory.session_launches import LaunchSequenceError, last_launch_state_in_transaction
from cowork.factory.starter_skills import launch_skills_instruction
from cowork.factory.work_item_contracts import DETACHED_AGENTS, NO_CODE_AGENTS, FlowAgent
from cowork.factory.worktrees import SessionNotFound, WorktreeRefused, engine_workspaces, release_worktrees, session_worktree_lock
from cowork.factory.write_path import read_transaction, write_transaction, writer_lock

logger = logging.getLogger(__name__)


class EngineTaskCreator(Protocol):
    def __call__(self, *, body: SessionCreateRequest, factory_workspace: FactoryTaskWorkspace) -> CodingSession: ...


def _release_preparation(*, db_uri: str, session_id: str, owner: str, opening: tuple[str, int]) -> None:
    with write_transaction(db_uri=db_uri) as session:
        release_in_transaction(session=session, session_id=session_id, owner=owner, unconfirmed_opening=opening)


def launch_engine(*, db_uri: str, request: GoCheckRequest, create_task: EngineTaskCreator, deadline: float) -> GoCheckAnswer:
    # The lock, the prepared worktrees and the snapshot must all use the exact same UUIDv4.
    try:
        identity = UUID(os.path.basename(request.session_id))
    except ValueError:
        raise GoRefused(status_code=404, detail="go_not_found") from None
    session_id, ask_id = str(identity), os.path.basename(request.ask_id)
    if identity.version != 4 or (session_id, ask_id) != (request.session_id, request.ask_id):
        raise GoRefused(status_code=404, detail="go_not_found")
    request = request.model_copy(update={"session_id": session_id, "ask_id": ask_id})

    def check_deadline() -> None:
        if time.monotonic() >= deadline:
            raise GoRefused(status_code=503, detail="go_check_late")

    check_deadline()
    try:
        reinstall_mcp_shim_if_missing()
    except OSError:
        raise GoRefused(status_code=409, detail="mcp_shim_unavailable") from None
    # The engine's runtime reads the Project's extra folders itself when it
    # opens. Checking them here refuses a go whose folder is unavailable
    # before any write, as a Claude Code go's check does.
    go_extra_folders(db_uri=db_uri, ask_id=ask_id)
    try:
        harness_version = version("openai-codex-cli-bin")
    except PackageNotFoundError:
        harness_version = None
    answer = None

    def bind(bundle_digest: str | None) -> None:
        nonlocal answer
        # The coding store already holds the first prompt. The background engine
        # starts only after this callback returns, and its adapter waits for the writer.
        with write_transaction(db_uri=db_uri) as session:
            issued = use_go_in_transaction(
                session=session, request=request.model_copy(update={"harness_version": harness_version}), memory_md="",
                extra_folders=[], library_folders=[], engine_start_line=start_line, engine_stage_steps=graph.stage_steps,
            )
            if isinstance(issued, GoCheckAnswer):
                if bundle_digest is None:
                    raise GoRefused(status_code=409, detail="skill_unavailable")
                session.get_one(FactoryEventRow, issued.launch_seq).skill_bundle_digest = bundle_digest
            check_deadline()
        if not isinstance(issued, GoCheckAnswer):
            # A first agent's refusal committed its write above: its ask closed,
            # or the Start box's card reopened for a changed kind.
            notifier_for(db_uri=db_uri).publish()
            raise GoRefused(status_code=409, detail=issued)
        answer = issued

    def start_failed() -> None:
        nonlocal answer
        if answer is not None:
            fail_launch(db_uri=db_uri, session_id=session_id, reason="spawn_failed",
                        ask_id=ask_id, harnesses=("codex_engine",))
            answer = None

    with session_worktree_lock(session_id), writer_lock(db_uri=db_uri), ExitStack() as graph_read:
        check_deadline()
        with read_transaction(db_uri=db_uri) as session:
            row, pick, item = approved_launch(session=session, request=request)
            # Only the coordinator launches on no work item, and it runs in a hosted tab.
            assert item is not None
            proposal = proposal_of(row=row)
            sub_session = proposal.sub_session.link if proposal is not None and proposal.sub_session is not None else None
            opening = (ask_id, row.opened_seq)
            release_preparation = partial(
                _release_preparation, db_uri=db_uri, session_id=session_id, owner=row.user_id, opening=opening,
            )
            graph_read.callback(release_preparation)
            try:
                skill_layers = dependency_layers(session=session, project_id=item.project_id)
                graph = checked_skill_graph(work_kind=item.work_kind, flow_agent=pick.flow_agent,
                                            layers=skill_layers, harness="codex_engine")
                check_skill_warnings(graph, request.skill_warning_revision)
            except SkillUnavailable as error:
                log_skill_unavailable(error=error, session_id=session_id)
                raise GoRefused(status_code=409, detail="skill_unavailable", headers=skill_refusal_headers(error=error)) from error
            except TeamSourcesUnreadable as error:
                # The task's preparation reads the same catalog, so it would fail the start after the yes.
                raise GoRefused(status_code=409, detail="team_sources_unreadable") from error
            graph_read.pop_all()
            try:
                folders = engine_workspaces(
                    session=session, owner=row.user_id, session_id=session_id, item=item, opening=opening,
                    flow_agent=pick.flow_agent, allow_failed_setup=request.allow_failed_setup,
                )
            except (WorktreeRefused, WorktreeHeld):
                raise GoRefused(status_code=409, detail="engine_worktree_not_ready") from None
            names = tuple(node.name for node in graph.preview.skills)
            start_line = launch_skills_instruction(
                line=row.go_start_line, role=graph.agent_skill, work_kind=item.work_kind, flow_agent=pick.flow_agent,
                harness="codex_engine", available_names=names,
            )
            body = SessionCreateRequest(
                project_id=item.project_id, prompt=start_line, engine_id="codex", model=pick.model,
                task_mode=codex_task_mode(pick.flow_agent), workspace_mode=WorkspaceMode.in_place,
                permission_mode=engine_task_mode(
                    pick=pick, project_mode=project_permission_mode(session=session, project_id=item.project_id),
                    may_write=sub_session is None or sub_session.may_write,
                ),
                reasoning_effort=pick.effort,
                # Code turns web search on for new tasks; a Factory agent starts with its network off
                # (session_factory._network_access), so its search stays off too.
                web_search=False,
            )
        try:
            create_task(
                body=body, factory_workspace=FactoryTaskWorkspace(
                    session_id=session_id, folders=folders, skill_names=names,
                    skill_layers=skill_layers, skill_graph=graph, skill_snapshot_failed=release_preparation,
                    db_uri=db_uri, before_start=bind, start_failed=start_failed,
                    permission_mode=body.permission_mode,
                    writes_code=sub_session.may_write if sub_session is not None else pick.flow_agent not in NO_CODE_AGENTS,
                    plans_first=sub_session is None,
                ),
            )
        except GoRefused:
            raise
        except SkillUnavailable as error:
            log_skill_unavailable(error=error, session_id=session_id)
            raise GoRefused(status_code=409, detail="skill_unavailable", headers=skill_refusal_headers(error=error)) from error
        except FolderBusy:
            # Code runs one in-place task per folder: another agent is working in one of these.
            start_failed()
            raise GoRefused(status_code=409, detail="folder_busy") from None
        except Exception as error:
            bound = answer is not None
            # Thread start itself can fail after the go commits. End that launch
            # and reopen the ask before the caller receives a retryable refusal.
            start_failed()
            # Code mode checks the Project's mode again before the go binds. A
            # Project turned to or from Read only since the read above refuses
            # the go, as the go check does, so the card opens again on it.
            if not bound and not _go_still_holds(db_uri=db_uri, row=row, pick=pick):
                raise PermissionChanged(row.opened_seq) from None
            logger.warning("Failed to start Factory engine task %s (%s)", session_id, type(error).__name__)
            raise GoRefused(status_code=409, detail="engine_start_failed") from None
    assert answer is not None
    notifier_for(db_uri=db_uri).publish()
    return answer


def codex_task_mode(flow_agent: FlowAgent) -> TaskMode:
    """The Codex task mode an engine agent starts in.

    Codex's plan collaboration mode keeps the model from calling Cowork's tools,
    so an agent that writes no code runs in build mode, held to reading by its
    Read only sandbox and a permission setting nobody can change. An agent that
    writes code plans first. A sub-session starts in build mode too: one that may
    write works under the plan its parent's go approved.
    """
    return "build" if flow_agent in DETACHED_AGENTS else "plan"


def _go_still_holds(*, db_uri: str, row: AskRow, pick: GoPick) -> bool:
    with read_transaction(db_uri=db_uri) as session:
        return engine_go_holds(session=session, project_id=row.project_id, pick=pick)


def recover_unprepared_engine_launch(*, db_uri: str, session_id: str, pending: bool) -> bool:
    """Undo a start that failed or was interrupted before its Code task could run."""
    with writer_lock(db_uri=db_uri):
        with read_transaction(db_uri=db_uri) as db:
            state = last_launch_state_in_transaction(session=db, session_id=session_id)
            if state is None:
                # An unused go retries with the same task ID and folders. Older
                # Code runs lack a pending marker, so verify their reservation.
                return pending or db.exec(select(FactoryWorktree.id).where(
                    FactoryWorktree.session_id == session_id,
                ).limit(1)).first() is not None
            launch, active = state
            if launch.harness != "codex_engine":
                return False
            ask_id = db.exec(select(AskRow.ask_id).where(AskRow.launch_session_id == session_id)).first()
            cancelled = db.get(FactoryLaunchCancellation, session_id) is not None
        if active and ask_id is not None:
            fail_launch(db_uri=db_uri, session_id=session_id, reason="spawn_failed", ask_id=ask_id, harnesses=("codex_engine",))
        elif not cancelled:
            return False
    # A reopened ask gets a fresh session ID. Release the old folders after
    # giving up the writer, in the same lock order as ordinary preparation.
    try:
        release_worktrees(db_uri=db_uri, owner_user_id=launch.user_id, session_id=session_id, expected_seq=launch.seq)
    except LaunchSequenceError:
        # A replacement launch now owns the reservation.
        return False
    except SessionNotFound:
        pass
    except (OSError, WorkspaceError, WorktreeRefused):
        # The ask is already reopened. Keep its unstarted Code claim so the
        # next startup retries cleanup even for an already cancelled launch.
        logger.warning("Deferred Factory workspace cleanup for session %s", session_id, exc_info=True)
        return False
    return True
