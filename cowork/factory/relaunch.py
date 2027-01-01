"""Bring a hosted agent back in a new process: the list desktop main restores
at its start, and the relaunch itself. A hosted agent runs Claude Code or
Codex (``codex_tab``) in its tab.

A relaunch starts the agent's process again on its recorded conversation
(``claude --resume``, or ``codex resume``, which opens Codex's own picker in
the tab's folder while no conversation id reached Cowork, and which a reopen
then refuses with ``conversation_unknown``), under the same
Cowork session id, as a new launch: one
launcher ``session.launching`` that keeps the agent's stable name, its role,
its start's picks, its attempt and the Library page an update agent may save
(``cowork.factory.library_update``), and takes the agent's current model,
effort and mode from its row. It joins no work item, claims no go and opens
no hand-off, since the session already did all three at its first launch.

Four intents reach it. ``restore`` is desktop main's start, for an agent
whose process ended with Cowork: a quit, a crash or a power loss leaves its
newest launch open. ``resume`` is the user's Resume after the process exited
while Cowork ran, for a Stopped agent, whose process a quit, a crash or a
power loss ended, and for a relaunch whose process never registered.
``reopen`` brings back an agent whose launch ended, End agent's included.
``start_again`` starts the agent with its go's start line, as its first
launch would have, on a new conversation. It follows a Codex tab's trust step,
which opened Codex with Cowork's hook definitions and no start line, and a
Claude Code process that never reached Claude Code, as one desktop main
stopped at its folder-trust prompt, keeping its folders, once the person
answered the Project's trust question: Claude Code runs the start line it got
as its launch prompt only once that prompt clears. A live Claude Code process
that registered and left no exit receipt may still reach Claude Code, so
Start again waits until its row reads ``waiting_on_trust``. A Claude Code
agent's answer then has ``conversation_empty`` and the start line, beside the
go's line for an agent without Cowork's skills, so desktop main starts a
fresh session. A Claude Code restore or Resume answers the same lines, with
``conversation_empty``, while no process since the go or the newest Start
again reached Claude Code (``session_launches.claude_line_unrun``) and no held
plan's go rides along: after desktop main's kept stop at the prompt, and after
a process that exited there, whose Failed row only Resume brings back.
After a trust step desktop main opened in place of a restore's, Resume's or
Reopen's ``codex resume`` (``session_launches.trust_step_in_place``), or once
any process of a Claude Code agent reached Claude Code, no start line is
owed, so desktop main's Start again sends ``resume`` instead, with or without
a tab of the agent: the process's own exit, or desktop main's stop, leaves
its receipt, which ``resume`` takes.

A relaunch reads the session's own folders (``worktrees.session_folder_rows``),
so a worktree the go's spawn left off, or one ``repository_add`` gave the
agent during its run, comes back. A Claude Code relaunch leaves off its
``--add-dir`` list each worktree whose repository the Project's trust answers
now decline, as the go's spawn does, but never the working folder, and names
each folder's repository (``_relaunch_folders``).

Desktop main sends the session's newest launch in ``X-Cowork-Launch-Seq``,
so two relaunches of one session never both write. A relaunch whose process
then fails to start is ended by desktop main's sequenced exit for the new
launch (``hosted_tabs.record_exit``), which appends ``failed`` and
``session.ended``; a later ``resume`` brings it back. A Start again whose
process never registered, or whose process ran the trust step in its place
while Codex didn't trust Cowork's hooks, or whose Claude Code process never
reached Claude Code and didn't exit on its own, still owes the agent its
start line (``session_launches.owes_start_line``): the next Start again sends
it, and a Codex tab's restore, Resume or reopen opens the trust step again. A
reopen with a tray send's notes is refused there with ``conversation_unknown``
instead, since the trust step would take its notes to no conversation. The
agent's row in the state snapshot says so (``SnapshotSessionRow.owes_start_line``),
so desktop main can offer Start again on it after a restart.

A relaunch whose answer desktop main lost leaves its new launch open with no
process, as a crash leaves a launch. The next relaunch names the older
launch and gets 412, whose ``NEWEST_LAUNCH_SEQ_HEADER`` names the new one,
so desktop main retries on it. A relaunch past ``GO_CHECK_BUDGET_SECONDS``
writes nothing and answers 503, as the go check does, so desktop main's
timeout never follows a committed launch.
"""

import logging
import time
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal, NamedTuple

from pydantic import TypeAdapter, ValidationError
from sqlalchemy.orm import aliased
from sqlmodel import Session, col, select

from cowork.coding.skill_layers import SkillUnavailable, log_skill_unavailable
from cowork.factory import branch_worktrees, handoffs
from cowork.factory import worktrees as wt
from cowork.factory.ask_broker import (
    RELAUNCH_WITHDRAW_REASON, finish_in_transaction, get_ask_broker, withdraw_for_session_event,
)
from cowork.factory.ask_records import Handoff, HookMatch
from cowork.factory.contract import (
    GO_CHECK_BUDGET_SECONDS,
    HOSTED_HARNESSES,
    ClaudeRelaunchAnswer,
    ClaudeTrust,
    ClaudeStartEffort,
    CodexConversationIdText,
    CodexEffort,
    CodexRelaunchAnswer,
    ModelId,
    PermissionModeFlag,
    RelaunchAnswer,
    RelaunchAnswerFields,
    RelaunchIntent,
    RelaunchRefusal,
    RelaunchRequest,
    RestorableTab,
    RestorableTabs,
    SessionIdText,
    WorktreeResource,
    claude_model_version,
)
from cowork.factory.coordinator import coordinator_project
from cowork.factory.deleted_projects import stored_projects
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.events import SessionLaunching, SessionLaunchingData
from cowork.factory.go_records import codex_asks_first, go_asked_first, launch_go, recorded_pick
from cowork.factory.launch_frame import launch_part_label
from cowork.factory.launch_memory import FactoryLaunchMemory, memory_project_path
from cowork.factory.repository_memory import work_item_repository_tiers
from cowork.factory.launches import (
    GoRefused, TeamSourcesUnreadable, check_skill_delivery, hosted_prompt_memory, hosted_skill_names, hosted_skill_runtime,
    launch_read_folders, part_takes_worktree_rules, reinstall_mcp_shim_if_missing, relaunch_plugin_skills,
    skill_refusal_headers, unique_launch_name,
)
from cowork.factory.library import AfterResponse, create_project_pages_in_transaction, publish_new_pages_after
from cowork.factory.kept_asks import (
    keep_relaunch_closes_in_transaction, keep_withdrawn_in_transaction, kept_on_quit, relaunch_keeps,
)
from cowork.factory.models import (
    AskRow, FactoryEventRow, FactoryHostedExit, FactoryHostedTab, FactoryLaunchCancellation, FactorySessionRow,
)
from cowork.factory.notifier import notifier_for
from cowork.factory.other_stores import other_stores_library_folders
from cowork.factory.otlp_store import skill_switches
from cowork.factory.claude_permission_asks import go_mode, id_digest
from cowork.factory.plan_picks import held_plan_go
from cowork.factory.claude_trust import declined_worktrees, launch_claude_trust
from cowork.factory.project_extra_folders import launch_extra_folders
from cowork.factory.records import (
    has_recorded_conversation_in_transaction, latest_conversation_empty_in_transaction, latest_conversation_reseeded_in_transaction,
)
from cowork.factory.session_launches import (
    LaunchSequenceError,
    claude_line_unrun,
    continued_predecessors,
    ended_by_user_in_transaction,
    hosted_launch_mode,
    last_launch_state_in_transaction,
    launch_for_sequence,
    launch_name_held_in_transaction,
    open_hosted_launches_in_transaction,
    owes_start_line,
    registered_on,
    stored_projection,
)
from cowork.factory.session_state import SessionProjection
from cowork.factory.standards import desktop_library_folders, effective_memory_folder
from cowork.factory.starter_skills import AGENT_SKILLS
from cowork.factory.sub_sessions import sub_session_launch, sub_session_name, sub_session_start_of
from cowork.factory.team_guidance import TeamGuidance, read_team_guidance, team_bindings
from cowork.factory.tray import (
    TrayError, TrayStale, check_reopen_in_transaction, check_reopen_send, reopen_send_in_transaction,
)
from cowork.factory.tray_contracts import TrayReopenAnswer, TrayReopenRequest, TraySendAnswer
from cowork.factory.tray_reopen import (
    ReopenRefused, claim_reopen_go, closed_writer_followup, give_branch_back, retain_followup_skills, take_branch_back,
)
from cowork.factory.work_item_close_ends import owed_end
from cowork.factory.work_item_contracts import WorkItem
from cowork.factory.work_item_repositories import WorkItemProjectNotFound
from cowork.factory.work_items import WorkItemNotFound, get_work_item_in_transaction
from cowork.factory.worktree_ports import session_ports
from cowork.factory.write_path import read_transaction, write_transaction, writer_lock

logger = logging.getLogger(__name__)

_REFUSED_INTENT: dict[RelaunchIntent, RelaunchRefusal] = {
    "restore": "not_restorable", "resume": "not_resumable", "reopen": "not_reopenable",
    "start_again": "not_startable_again",
}

_CLAUDE_EFFORT = TypeAdapter(ClaudeStartEffort)
_CODEX_EFFORT = TypeAdapter(CodexEffort)
_CODEX_CONVERSATION = TypeAdapter(CodexConversationIdText)
_MODEL_ID = TypeAdapter(ModelId)
_PERMISSION_FLAG = TypeAdapter(PermissionModeFlag)
_SESSION_ID = TypeAdapter(SessionIdText)

#: The sources of a model change the agent's pick takes, as ``session_state`` reads them.
_MODEL_CHANGE_SOURCES = ("hook", "window")


class RelaunchRefused(Exception):
    """The relaunch recorded no launch. A stale send has returned to the tray. ``detail`` is the contract's
    ``RelaunchRefusal``, or ``relaunch_late`` when the write ran past the go
    check's budget. ``headers`` go on the answer, as the go check's
    ``skill_refusal_headers`` for ``skill_unavailable``."""

    def __init__(
        self, *, status_code: int, detail: RelaunchRefusal | Literal["relaunch_late"],
        headers: dict[str, str] | None = None, notes: list[str] | None = None,
    ) -> None:
        super().__init__(detail)
        self.notes = notes
        self.status_code = status_code
        self.detail = detail
        self.headers = headers


class StaleRelaunch(LaunchSequenceError):
    """The relaunch named a launch other than the session's newest, which
    ``newest_seq`` names for the 412's ``NEWEST_LAUNCH_SEQ_HEADER``."""

    def __init__(self, *, status_code: int, detail: str, newest_seq: int) -> None:
        super().__init__(status_code=status_code, detail=detail)
        self.newest_seq = newest_seq


@dataclass(frozen=True)
class _NewestLaunch:
    """The session's newest launcher launch and what its relaunch checks read."""

    launch: FactoryEventRow
    #: The launch's data, which names a relaunch's intent.
    data: SessionLaunchingData
    #: No later launch or process end, and no closed tab row on this launch.
    active: bool
    #: The session's one tab row, which may still be on an earlier launch
    #: when this launch's process never registered.
    tab: FactoryHostedTab | None
    #: The exit receipt of this launch's process; None when none came, as after a crash.
    receipt: FactoryHostedExit | None
    projection: SessionProjection | None
    ended_by_user: bool
    #: False for a writer that a go approved and that no longer holds its
    #: branch folders, as when another agent's Start took them.
    holds_branch: bool
    #: A later agent's launch continues this one from its resume card
    #: (``session_launches.continued_predecessors``), so it is never reopened.
    continued: bool
    #: No process received the go's start line on this launch
    #: (``session_launches.owes_start_line``): a Codex tab's trust step, or a
    #: Start again that no process registered on or whose process ran the
    #: trust step in its place, and a Claude Code launch no ``session.ended``
    #: follows whose chain's process never reached Claude Code, as at its
    #: folder-trust prompt. Start again reads it. A relaunch of a Codex one
    #: opens the trust step again, and a restore or Resume of a Claude Code one
    #: sends the go's line again, so the owed line carries over a chain of them.
    owes_start_line: bool

    @property
    def unregistered_relaunch(self) -> bool:
        """This launch is a relaunch whose process never registered a tab row
        on it: desktop main lost the relaunch's answer and started nothing, or
        Cowork closed before the process registered."""
        return self.data.relaunch is not None and not registered_on(launch=self.launch, tab=self.tab)


def _newest_launch(*, session: Session, launch: FactoryEventRow, active: bool) -> _NewestLaunch:
    """Raises ``ValidationError`` when the launch's data or the agent's row no longer reads."""
    receipt = session.get(FactoryHostedExit, launch.session_id)
    data = SessionLaunchingData.model_validate(launch.data)
    tab = session.get(FactoryHostedTab, launch.session_id)
    projection = stored_projection(session=session, session_id=launch.session_id)
    return _NewestLaunch(
        launch=launch, data=data, active=active, tab=tab,
        receipt=receipt if receipt is not None and receipt.launch_seq == launch.seq else None,
        projection=projection,
        ended_by_user=ended_by_user_in_transaction(session=session, launch=launch),
        holds_branch=_holds_branch(session=session, launch=launch, data=data),
        continued=bool(continued_predecessors(
            session=session, candidates=[(launch.user_id, launch.project_id, launch.session_id)],
        )),
        owes_start_line=owes_start_line(session=session, launch=launch, tab=tab, projection=projection),
    )


def _holds_branch(*, session: Session, launch: FactoryEventRow, data: SessionLaunchingData) -> bool:
    """The spawn's check (``hosted_tabs.record_spawned``): an approved writer
    starts only in the branch folders it holds."""
    if not branch_worktrees.approved_writer(session=session, session_id=launch.session_id, flow_agent=data.flow_agent):
        return True
    return branch_worktrees.has_branch_authority(session=session, session_id=launch.session_id)


def _refusal(*, intent: RelaunchIntent, newest: _NewestLaunch, closed_followup: bool = False) -> RelaunchRefusal | None:
    """Why ``intent`` may not relaunch the session, or None when it may.
    The intent's own refusal answers a session with no tab row or agent row,
    and one whose state the intent doesn't relaunch. A session the intent
    would relaunch still needs, for a writer a go approved, the branch folders
    it holds (``branch_not_held``), and a conversation the tab row recorded
    that its harness's resume takes (``conversation_unknown``): a session id
    for ``claude --resume``, and for a Codex tab an id ``codex resume``
    takes, or none for any intent but a reopen."""
    if newest.tab is None or newest.projection is None:
        return _REFUSED_INTENT[intent]
    match intent:
        case "restore":
            # The process ended with Cowork: a quit's receipt, or none after a
            # crash. A Stopped agent stays Stopped until the user resumes it.
            allowed = (newest.active and not newest.ended_by_user and newest.projection.state != "stopped"
                       and (newest.receipt is None or newest.receipt.quitting))
        case "resume":
            # The process exited and left its receipt. A crash leaves none, so
            # Resume also brings back two open launches with no receipt: a
            # Stopped agent's, and a relaunch's that no process registered on.
            allowed = not newest.ended_by_user and (
                newest.receipt is not None
                or (newest.active and (newest.projection.state == "stopped" or newest.unregistered_relaunch))
            )
        case "reopen":
            # After End agent the launch is closed. A reopen whose answer was
            # lost leaves its own launch open with no process on it, and the
            # retry naming that launch reopens it. An agent a later one
            # continues is never reopened, as its resume preview refuses it.
            allowed = ((not newest.active or (closed_followup and newest.receipt is not None)
                        or (newest.unregistered_relaunch and newest.data.relaunch == "reopen"))
                       and not newest.continued)
        case "start_again":
            # Whatever ended the process that never ran the start line: the
            # user quitting Codex's trust step, desktop main stopping a process
            # at its trust prompt, or a crash that left no receipt. A Start
            # again that no process registered on, or whose process stopped at
            # Claude Code's trust prompt, may run again. A Claude Code process
            # that registered on the launch and left no exit still runs, and
            # may yet reach Claude Code with the line, so only one that waits
            # on its trust prompt, which desktop main stops first, starts again.
            live = (newest.launch.harness == "claude_code" and newest.receipt is None
                    and registered_on(launch=newest.launch, tab=newest.tab) and newest.tab.pid is not None)
            allowed = (newest.owes_start_line and not newest.ended_by_user
                       and not (live and newest.projection.state != "waiting_on_trust"))
    if not allowed:
        return _REFUSED_INTENT[intent]
    if not newest.holds_branch:
        return "branch_not_held"
    if intent == "start_again":
        # Start again opens a new conversation, so no recorded one need fit.
        return None
    conversation = newest.tab.harness_session_id
    if newest.launch.harness == "codex_tab":
        # A reopen's notes ride ``codex resume`` as its prompt, which needs the conversation.
        known = ((conversation is None and intent != "reopen")
                 or _known(adapter=_CODEX_CONVERSATION, value=conversation) is not None)
    else:
        known = _known(adapter=_SESSION_ID, value=conversation) is not None
    if not known:
        return "conversation_unknown"
    return None


def _known[T](*, adapter: TypeAdapter[T], value: str | None) -> T | None:
    """``value`` as the contract's literal, or None when it is not one of its values."""
    if value is None:
        return None
    try:
        return adapter.validate_python(value)
    except ValidationError:
        return None


def _model_picked_since_turn(
    *, session: Session, session_id: str, harness_session_id: str, model: str | None,
) -> str | None:
    """``model`` when the user's newest model change set it and no turn has
    replied on it in ``harness_session_id``, the conversation ``--resume``
    reopens, so that conversation's last reply still names the older model;
    None otherwise. A change the agent's pick did not take is never passed.

    A turn replied on the change when it started after the change and its own
    Stop ended it. A turn that started before the change keeps the older model
    even when its Stop arrives after a ``/model``, an Esc before any reply ends
    a turn with no Stop, and another conversation's turns, as before a
    ``/resume``, are not the one the resume reopens. The agent's composer
    saves a pick (``cowork.factory.session_picks``) without changing the
    running process's model, so a turn replied on that pick only when it
    started after a later launch began, one that started the process again
    with ``--model``.

    A records delete removes the model changes and turns that say whether
    the conversation's last reply carries the pick, and opens the agent's
    reseeded record on the conversation Claude Code keeps. Until a turn runs
    in that conversation, this answers the pick, so ``--resume`` keeps a
    ``/model`` the user picked before the delete."""
    if model is not None and latest_conversation_reseeded_in_transaction(session=session, session_id=session_id):
        return model
    changed = session.exec(select(FactoryEventRow).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.kind == "model.changed",
        col(FactoryEventRow.source).in_(_MODEL_CHANGE_SOURCES),
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
    if model is None or changed is None:
        return None
    requested = changed.data.get("to_model")
    if requested != model:
        # The process may have reported the release for a saved family before it gave its first reply.
        version = claude_model_version(model=model)
        if changed.source != "window" or version is None or requested != version.family:
            return None
        model = version.family
    since = changed.seq
    if changed.source == "window":
        relaunched = session.exec(select(FactoryEventRow.seq).where(
            FactoryEventRow.session_id == session_id, FactoryEventRow.source == "launcher",
            FactoryEventRow.kind == "session.launching", FactoryEventRow.seq > changed.seq,
        ).order_by(col(FactoryEventRow.seq)).limit(1)).first()
        if relaunched is None:
            return model
        since = relaunched
    started = aliased(FactoryEventRow)
    ended = aliased(FactoryEventRow)
    replied = select(ended.seq).where(
        ended.session_id == session_id, ended.kind == "turn.ended", ended.seq > started.seq,
        ended.turn_index == started.turn_index,
        col(ended.data)["reason"].as_string() == "stop",
    ).exists()
    turn_since = session.exec(select(started.seq).where(
        started.session_id == session_id, started.kind == "turn.started", started.seq > since,
        started.harness_session_id == harness_session_id, replied,
    ).limit(1)).first()
    return model if turn_since is None else None


def restorable_tabs(*, db_uri: str, owner: str, include_stopped: bool = False) -> RestorableTabs:
    """The owner's hosted agents, on Claude Code or Codex, that a restore relaunches, oldest launch first.

    A restore needs an open newest launch, so one query narrows the owner's
    agents to the open ones, and only those get the per-agent checks: the
    rows of every agent that ever exited or ended stay out of the loop. An
    agent whose launch or row no longer reads is logged and left out, so the
    others still come back.
    """
    listed: list[RestorableTab] = []
    with read_transaction(db_uri=db_uri) as db:
        projects = stored_projects(session=db)
        for launch in open_hosted_launches_in_transaction(session=db, user_id=owner, harnesses=HOSTED_HARNESSES):
            if db.get(FactoryLaunchCancellation, launch.session_id) is not None:
                continue
            try:
                newest = _newest_launch(session=db, launch=launch, active=True)
            except ValidationError:
                logger.warning(
                    "factory restorable list skipped an agent whose launch or row does not read",
                    extra={"event": "restorable_agent_unreadable", "session_id": launch.session_id, "seq": launch.seq},
                )
                continue
            tab, projection = newest.tab, newest.projection
            if tab is None or projection is None:
                continue
            owed = owed_end(session=db, owner=owner, work_item_id=launch.work_item_id, session_id=launch.session_id,
                            launch_seq=launch.seq)
            if owed is not None and owed.due_at is not None:
                # Its work item's close ends it (``work_item_close_ends``), so a quit before the end brings it
                # back no more. One the user kept running comes back as any other.
                continue
            if newest.data.flow_agent == "coordinator" and projects.deleted(launch.project_id):
                # The Stop batch asks for its end (``stop_commands.StopBatch.ending_coordinators``).
                continue
            inspect_only = include_stopped and projection.state == "stopped"
            if _refusal(intent="resume" if inspect_only else "restore", newest=newest) is not None:
                continue
            empty = not has_recorded_conversation_in_transaction(
                session=db, session_id=tab.tab_id, conversation=tab.harness_session_id,
            )
            if inspect_only and launch.harness == "claude_code" and (empty or tab.launch_seq != launch.seq):
                continue
            flow_agent = newest.data.flow_agent
            item = _work_item(session=db, owner=owner, work_item_id=launch.work_item_id)
            listed.append(RestorableTab(
                session_id=tab.tab_id, launch_seq=launch.seq, name=projection.name, flow_agent=flow_agent,
                work_item_id=launch.work_item_id,
                work_item_title=item.title if item is not None else None,
                project_label=(
                    _project_label(session=db, project_id=launch.project_id) if flow_agent == "coordinator" else None
                ),
                state=projection.state, interrupted_step=projection.interrupted_on_restore, tab_open=tab.tab_open, pid=tab.pid,
                project_id=launch.project_id, launch_mode=tab.launch_mode if launch.harness == "claude_code" else None,
                conversation_empty=empty, inspect_only=inspect_only, cwd=tab.cwd, worktree=tab.worktree,
                claude_config_dir=tab.claude_config_dir if launch.harness == "claude_code" and tab.launch_seq == launch.seq else None,
                harness_session_id=tab.harness_session_id, harness=launch.harness,
                kept_on_quit=kept_on_quit(open_asks=db.exec(select(AskRow).where(
                    AskRow.user_id == owner, AskRow.session_id == tab.tab_id, AskRow.state == "open",
                )).all()),
            ))
    return RestorableTabs(tabs=listed)


def _work_item(*, session: Session, owner: str, work_item_id: str | None) -> WorkItem | None:
    if work_item_id is None:
        return None
    try:
        return get_work_item_in_transaction(session=session, owner_user_id=owner, work_item_id=work_item_id)
    except WorkItemNotFound:
        return None


def _project_label(*, session: Session, project_id: str) -> str | None:
    try:
        return coordinator_project(session=session, project_id=project_id).label
    except WorkItemProjectNotFound:
        return None


def _owned_newest_launch(
    *, session: Session, owner: str, session_id: str, intent: RelaunchIntent, expected_seq: int | None,
) -> tuple[FactoryEventRow, bool]:
    """The session's newest launcher launch and whether it is open, once the
    caller named it. Refuses a session the owner never launched with 404, a
    missing ``X-Cowork-Launch-Seq`` with 428 and another launch's with 412,
    which names the newest launch. An agent of the owner's that kept its
    Agents row when a records delete removed its closed launch
    (``records_delete.delete_session_records``) gets the intent's own 409."""
    latest = last_launch_state_in_transaction(session=session, session_id=session_id)
    stored = session.get(FactorySessionRow, session_id) if latest is None else None
    if stored is not None and stored.user_id == owner:
        raise RelaunchRefused(status_code=409, detail=_REFUSED_INTENT[intent])
    if latest is None or latest[0].user_id != owner:
        raise RelaunchRefused(status_code=404, detail="session_not_found")
    if expected_seq is None:
        raise LaunchSequenceError(status_code=428, detail="X-Cowork-Launch-Seq is required for a relaunch")
    try:
        launch_for_sequence(session=session, session_id=session_id, expected_seq=expected_seq)
    except LaunchSequenceError as stale:
        raise StaleRelaunch(status_code=stale.status_code, detail=str(stale), newest_seq=latest[0].seq) from None
    return latest


def _withdraw_ended_recovery(*, session: Session, launch: FactoryEventRow) -> list[str]:
    """Withdraw the agent's open "ended without a hand-off" ask, which
    ``handoffs.agent_ended`` opened when its process exited."""
    withdrawn = []
    for row in session.exec(select(AskRow).where(
        AskRow.user_id == launch.user_id, AskRow.project_id == launch.project_id,
        AskRow.work_item_id == launch.work_item_id, AskRow.session_id == launch.session_id,
        AskRow.kind == "next_agent", AskRow.state == "open", col(AskRow.handoff)["kind"].as_string() == "ended",
    )).all():
        finish_in_transaction(
            session=session, row=row, state="withdrawn", source="sidecar", reason=RELAUNCH_WITHDRAW_REASON,
        )
        withdrawn.append(row.ask_id)
    return withdrawn


class _Relaunched(NamedTuple):
    """The relaunch's write: its answer, the asks it withdrew, whether it resolved the agent's skills into a
    snapshot of its own (``launches.RelaunchSkills``), the project pages a coordinator's relaunch created,
    which ``relaunch`` publishes once the write commits, and a reopen's tray send (``reopen``)."""

    answer: RelaunchAnswer
    withdrawn: list[str]
    created_page_ids: list[str]
    reopened: TraySendAnswer | None = None


def _relaunch_in_transaction(
    *, session: Session, owner: str, session_id: str, request: RelaunchRequest, expected_seq: int | None,
    memory_md: str, team: TeamGuidance, extra_folders: list[str], library_folders: list[str],
    auto_memory_directory: str | None, read_folders: list[str], rollback: ExitStack, reopen_send_id: str | None = None,
) -> _Relaunched | TrayStale:
    """The relaunch's write. ``auto_memory_directory`` is the Claude Code memory folder ``relaunch`` read and
    checked before the write, ``library_folders`` every saved Library folder of this build's stores, and
    ``read_folders`` the folders the tab reads and never writes (``launches.launch_read_folders``), which it read
    then too, as it did ``team``, the team's files. ``reopen_send_id`` names the Proposed tray send whose recorded go
    this reopen uses (``tray_reopen.claim_reopen_go``)."""
    launch, active = _owned_newest_launch(
        session=session, owner=owner, session_id=session_id, intent=request.intent, expected_seq=expected_seq,
    )
    if launch.harness not in HOSTED_HARNESSES:
        raise RelaunchRefused(status_code=409, detail="relaunch_unsupported")
    if session.get(FactoryLaunchCancellation, session_id) is not None:
        # Every hosted-tab write for the session refuses it (hosted_tabs._launch).
        raise RelaunchRefused(status_code=409, detail="launch_cancelled")
    newest = _newest_launch(session=session, launch=launch, active=active)
    reopened = None
    if reopen_send_id is not None:
        # A page can change during take-back. Return it in this write, before spending the go.
        stale = check_reopen_in_transaction(
            session=session, owner=owner, session_id=session_id, send_id=reopen_send_id,
        )
        if stale:
            return stale
        # The go's own refusals come first, so a reopen with no go names it rather than the folders it would
        # take back. Any refusal below rolls the claim back with the rest of the write. A retry of a reopen whose
        # answer desktop main lost runs on that reopen's own launch, whose go is used.
        replay = (newest.active and newest.unregistered_relaunch and newest.data.relaunch == "reopen"
                  and newest.data.reopen_send_id == reopen_send_id)
        try:
            send = claim_reopen_go(session=session, owner=owner, send_id=reopen_send_id, session_id=session_id,
                                   replay=replay)
        except ReopenRefused as refused:
            raise RelaunchRefused(status_code=409, detail=refused.code) from None
        reopened = reopen_send_in_transaction(session=session, send=send, replay=replay)
    closed_followup = (reopen_send_id is not None
                       and closed_writer_followup(session=session, launch=launch, projection=newest.projection))
    refusal = _refusal(intent=request.intent, newest=newest, closed_followup=closed_followup)
    if (refusal is None and request.intent != "restore" and newest.data.flow_agent == "coordinator"
            and stored_projects(session=session).deleted(launch.project_id)):
        # Its end is owed. A restore desktop main asked for before the delete still answers, and the end follows it.
        refusal = _REFUSED_INTENT[request.intent]
    if refusal is not None:
        raise RelaunchRefused(status_code=409, detail=refusal)
    tab, projection = newest.tab, newest.projection
    assert tab is not None and projection is not None
    codex = launch.harness == "codex_tab"
    started = newest.data
    # Only a registered process completed the switch. A failed transcript import
    # leaves that conversation in its previous configuration and on its original payer.
    launch_mode = hosted_launch_mode(launch=launch, tab=tab)
    if request.launch_mode is not None:
        if codex or request.intent == "start_again" or tab.launch_mode != "mindshub":
            raise RelaunchRefused(status_code=409, detail="relaunch_unsupported")
        launch_mode = request.launch_mode
    # A Claude Code tab keeps the go's Ask in the Inbox setting. Its start line rides Start again,
    # and a restore or Resume whose chain's start line no process ran (``unrun_go``).
    go = launch_go(session=session, session_id=session_id)
    # On a Codex restore, omitting the sandbox lets the stored conversation
    # keep folders the user removed. Use the current settings even for a
    # missing or older go. Only this conversation's approved plan can
    # restore write access (hosted_plan_approved below).
    ask_first = codex or go_asked_first(go=go)
    go_pick = recorded_pick(go=go)
    # No process since the go or the newest Start again reached Claude Code, which runs the start line it got as its
    # launch prompt only once its folder-trust prompt clears, so a restore or Resume sends the go's line again. That
    # holds after a process that exited at the prompt too, which owes nothing (``owes_start_line``) but whose Failed
    # row Resume brings back. The answer sends it only with no held plan's go, on a fresh conversation.
    unrun_go = (go if not codex and request.intent in ("restore", "resume")
                and claude_line_unrun(session=session, launch=launch, projection=projection) else None)
    if not codex and request.intent != "start_again":
        go = None
    start_line = None
    start_line_without_plugin = None
    if request.intent == "start_again":
        if go is None or not go.go_start_line:
            raise RelaunchRefused(status_code=409, detail="not_startable_again")
        start_line = go.go_start_line
        start_line_without_plugin = None if codex else go.go_start_line_without_plugin
    if codex and request.intent in ("start_again", "reopen") and go is not None and go_pick is not None:
        # No process ran an agent that starts again, and the person reopens an ended one, so either starts as a new go
        # does. Update the go for clients that still read its original Ask in the Inbox setting.
        go_pick = codex_asks_first(pick=go_pick)
        go.go_pick = go_pick.model_dump(mode="json")
    # A Codex tab's restore, Resume or reopen of the trust step, or of a Start again no process registered on,
    # opens the trust step again, and Start again leaves it. A reopen with a tray send's notes is refused there
    # instead: the trust step runs in place of ``codex resume``, so the notes would reach no conversation. Claude Code
    # has no trust step.
    trust_step = codex and newest.owes_start_line and start_line is None
    if reopen_send_id is not None and trust_step:
        raise RelaunchRefused(status_code=409, detail="conversation_unknown")
    item = _work_item(session=session, owner=owner, work_item_id=launch.work_item_id)
    plan_approved = False
    claude_plan_check = False
    part_label = None if codex else launch_part_label(session=session, session_id=session_id)
    if (request.intent in ("restore", "resume", "start_again") and not trust_step and tab.harness_session_id
            and item is not None and item.flow_step == started.flow_agent and item.flow_step in handoffs.PLAN_STEPS):
        if part_label is not None:
            # A Build part never plans: the user's approval of the split plan that started it stands for its own,
            # under either Mode's pick (``launches.part_takes_worktree_rules``), and Start again starts the part as
            # its go did.
            plan_approved = (go_pick is not None and part_takes_worktree_rules(pick=go_pick)
                             and handoffs.current_flow_session(
                                 session=session, item=item, same_part_as=session_id,
                             ) == session_id
                             and handoffs.split_plan_approved_by_user(session=session, item=item))
        elif (request.intent != "start_again"
              and handoffs.current_flow_session(session=session, item=item) == session_id):
            if codex:
                plan = handoffs.latest_writer_plan(session=session, item=item, session_id=session_id)
                plan_approved = (ask_first and plan is not None
                                 and Handoff.model_validate(plan.handoff).flow_agent == started.flow_agent
                                 and handoffs.hosted_plan_approved(session=session, tab=tab, plan=plan))
            else:
                claude_plan_check = True
    pick = projection.pick
    resume_model = None
    if not codex:
        assert tab.harness_session_id is not None
        resume_model = _known(adapter=_MODEL_ID, value=_model_picked_since_turn(
            session=session, session_id=session_id, harness_session_id=tab.harness_session_id, model=pick.model,
        ))
        # Until a reply carries the saved family, every resume passes the alias again. The launch must
        # name that alias so SessionStart can report a newer release without changing an explicit pin.
        if launch_mode == "own_login" and resume_model and resume_model != pick.model:
            pick = pick.model_copy(update={"model": resume_model})
    name = projection.name
    if item is not None and launch_name_held_in_transaction(
        session=session, user_id=launch.user_id, project_id=launch.project_id, name=name, session_id=session_id,
    ):
        # Another agent started while this one's launch was closed took its
        # name. Tools address an agent by name, so the relaunch takes a fresh one.
        name = unique_launch_name(
            session=session, user_id=launch.user_id, project_id=launch.project_id, flow_agent=started.flow_agent,
            work_item_id=item.id,
        ) if started.sub_session is None else sub_session_name(
            session=session, user_id=launch.user_id, project_id=launch.project_id, work_item_id=item.id,
            link=started.sub_session,
        )
    launch_pick = started.launch
    if launch_pick is not None and (request.launch_mode is not None or launch_pick.launched.launch_mode != launch_mode):
        selected = launch_pick.launched.model_copy(update={"launch_mode": launch_mode, "mode": pick.mode})
        launch_pick = launch_pick.model_copy(update={"launched": selected, "took": "own_pick"})
    event = SessionLaunching(
        user_id=launch.user_id, project_id=launch.project_id, session_id=session_id,
        work_item_id=launch.work_item_id, harness=launch.harness, source="launcher",
        data=SessionLaunchingData(
            name=name, flow_agent=started.flow_agent, launch_mode=launch_mode, model=pick.model,
            # The effort the user's shell exports overrides a Claude Code pick, as at the go.
            effort=(None if codex else request.shell_effort_override) or pick.effort, ultracode=pick.ultracode,
            mode=pick.mode,
            # An agent started to update a Library page keeps that page, as a run again of it does.
            launch=launch_pick, started_by=started.started_by, update_page_id=started.update_page_id,
            harness_version=request.harness_version,
            attempt=started.attempt, redo_of=started.redo_of, continues=started.continues, stage_steps=started.stage_steps,
            sub_session=started.sub_session,
            telemetry=request.telemetry, relaunch=request.intent, trust_step=trust_step, reopen_send_id=reopen_send_id,
            first_run_setup=request.first_run_setup and not codex,
            prompt_follows=request.prompt_follows and not codex,
            for_picks=request.for_picks and not codex,
            replaces=started.replaces if go is not None and go.go_used_at is None else None,
        ),
    )
    launched = append_in_transaction(session=session, event=event)
    if closed_followup:
        retain_followup_skills(session=session, launch=launched.row)
    withdrawn = withdraw_for_session_event(session=session, event=event)
    if relaunch_keeps(intent=request.intent, previous=launch, receipt=newest.receipt):
        # What a crash or a quit cut off stays in the Inbox as kept cards: what this relaunch withdraws, and what
        # the previous launch's process and Cowork's next start closed.
        keep_withdrawn_in_transaction(session=session, ask_ids=withdrawn, cut="restart",
                                      reason=RELAUNCH_WITHDRAW_REASON)
        keep_relaunch_closes_in_transaction(session=session, previous=launch, relaunch_seq=launched.row.seq)
    withdrawn += _withdraw_ended_recovery(session=session, launch=launch)
    left_auto = False
    if not codex:
        # Under a go that picked auto mode, the tab records the user's approval of a plan only when it sent the agent
        # on in another mode (``claude_permission_asks.PlanWait.records_plan_approval``), and keeps the record across
        # restores and resumes alone (``hosted_tabs._record_spawned``). A newer plan the agent opened in that process
        # leaves it in that mode. So the agent comes back as a Manual agent does: in ``default``, with Ask in the
        # Inbox, and a writer with its rules while that plan is the newest. Desktop main registers the pick this
        # answer sends, so a pick of ``default`` under such a go marks an earlier relaunch that sent the agent on that
        # way, and every later one keeps it.
        left_auto = go_pick is not None and go_pick.permission_mode == "auto" and (
            tab.approved_plan_seq is not None or tab.permission_pick == "default"
        )
        ask_first = ask_first or left_auto
    if claude_plan_check and ask_first:
        # Read after this relaunch's withdrawals: an approval whose PostToolUse never confirmed it before the process
        # ended is withdrawn with the plan, so it grants nothing, while a held approval the relaunch carries out stays.
        plan_approved = _claude_plan_approved(session=session, tab=tab)
    created_page_ids: list[str] = []
    if started.flow_agent == "coordinator" and launch.work_item_id is None:
        # A coordinator whose go came before Cowork made the project's pages gets them now, as a go would.
        label = _project_label(session=session, project_id=launch.project_id)
        if label is not None:
            created_page_ids = create_project_pages_in_transaction(
                session=session, owner_user_id=launch.user_id, project_id=launch.project_id, project_label=label,
                at=datetime.now(UTC),
            )
    locked, plugin_enabled, hooks_locked = skill_switches(
        session=session, user_id=launch.user_id, launch_mode=launch_mode,
    )
    files = []
    next_offset = None
    role = AGENT_SKILLS[started.flow_agent]
    role_available = False
    # Current go receipts describe what this agent actually launched with. A tab's working
    # directory alone cannot tell whether a historical Codex launch installed any skills.
    expected_digest = launch.skill_bundle_digest
    launched.row.skill_bundle_digest = ""
    if expected_digest or (expected_digest is None and (not codex or tab.worktree is not None)):
        try:
            # The files the agent launched with, though its skills changed since.
            skills = relaunch_plugin_skills(
                session=session, session_id=session_id, project_id=launch.project_id,
                work_kind=item.work_kind if item is not None else None, flow_agent=started.flow_agent,
                harness=launch.harness, namespace_requires=not codex and not locked,
                expected_digest=expected_digest, reopen_ended=request.intent == "reopen" and (newest.ended_by_user or closed_followup),
            )
        except GoRefused as error:
            raise RelaunchRefused(status_code=error.status_code, detail=error.detail, headers=error.headers) from error
        except SkillUnavailable as error:
            # Raised inside the write, so the relaunch records nothing.
            log_skill_unavailable(error=error, session_id=session_id)
            raise RelaunchRefused(
                status_code=409, detail="skill_unavailable", headers=skill_refusal_headers(error=error),
            ) from error
        except TeamSourcesUnreadable as error:
            raise RelaunchRefused(status_code=409, detail="team_sources_unreadable") from error
        if skills is not None:
            if skills.resolved_afresh:
                rollback.callback(hosted_skill_runtime().cleanup, session_id)
            launched.row.skill_bundle_digest = skills.digest
            role = skills.bundle.agent_skill or role
            role_available = role in hosted_skill_names(skills.bundle, harness=launch.harness, plugin_enabled=plugin_enabled)
            files = skills.skills
            try:
                next_offset = check_skill_delivery(skills.bundle, harness=launch.harness, paging=request.skill_paging)
            except GoRefused as error:
                raise RelaunchRefused(status_code=error.status_code, detail=error.detail, headers=error.headers) from error
    answer_memory, memory_without_plugin = hosted_prompt_memory(
        session=session, project_id=launch.project_id, memory=memory_md, harness=launch.harness, item=item, flow_agent=started.flow_agent,
        role=role, role_available=role_available, locked=locked, team=team, stage_steps=started.stage_steps,
        part_label=launch_part_label(session=session, session_id=session_id) if not codex else None,
    )
    claude_trust = ClaudeTrust() if codex else launch_claude_trust(session=session, project_id=launch.project_id)
    folders = _relaunch_folders(session=session, launch=launch, tab=tab, trust=claude_trust, codex=codex)
    conversation_empty = latest_conversation_empty_in_transaction(session=session, session_id=session_id)
    held = None
    if not codex:
        assert tab.harness_session_id is not None
        # The conversation this start resumes, as the plan ask's mark names its own.
        held = held_plan_go(
            session=session, session_id=session_id, conversation=id_digest(tab.harness_session_id),
            flow_agent=started.flow_agent,
            go_mode=go_mode(db=session, session_id=session_id, flow_agent=started.flow_agent),
        )
        if unrun_go is not None and unrun_go.go_start_line and held is None:
            start_line = unrun_go.go_start_line
            start_line_without_plugin = unrun_go.go_start_line_without_plugin
        if start_line is not None:
            # Start again, a restore and a Resume send the line only while no process since the go or the newest
            # Start again reached Claude Code (``owes_start_line``, ``claude_line_unrun``), so no conversation of
            # this chain holds a turn, though the session's record may be missing.
            conversation_empty = True
    if started.sub_session is not None and (start := sub_session_start_of(session=session, session_id=session_id)) is not None:
        read_folders = [*read_folders, *start.read_folders]
    shared = RelaunchAnswerFields(
        session_id=session_id, launch_seq=launched.row.seq, name=name, flow_agent=started.flow_agent,
        sub_session=sub_session_launch(
            session=session, owner=launch.user_id, session_id=session_id, link=started.sub_session,
        ) if started.sub_session is not None else None,
        work_item_id=launch.work_item_id, cwd=tab.cwd, worktree=tab.worktree, extra_dirs=folders.extra_dirs,
        model=_known(adapter=_MODEL_ID, value=pick.model),
        conversation_empty=conversation_empty,
        memory_md=answer_memory, memory_without_plugin=memory_without_plugin,
        # Only Claude Code has a memory folder setting, as at the go.
        auto_memory_directory=None if codex else auto_memory_directory,
        extra_folders=extra_folders,
        claude_trust=claude_trust,
        library_folders=library_folders,
        read_folders=read_folders,
        plugin_skills=files, plugin_skills_next=next_offset,
        tab_open=tab.tab_open, ports=session_ports(session=session, session_id=session_id),
        sideload_locked=locked, hooks_locked=hooks_locked and not codex,
        factory_plugin_enabled=plugin_enabled if not codex else None,
    )
    if codex:
        conversation = None if start_line is not None else tab.harness_session_id
        # ``codex resume`` with no id opens Codex's picker, which shows each conversation by its first message,
        # so the go's start line tells the user which one is this agent's, or that its start line never ran.
        opens_the_picker = conversation is None and start_line is None and not trust_step
        pick_hint = (go.go_start_line or None) if opens_the_picker and go is not None else None
        # ``model`` is the agent's current model, which ``/model`` in the tab moves.
        answer: RelaunchAnswer = CodexRelaunchAnswer(
            **dict(shared), harness="codex_tab", harness_session_id=conversation,
            effort=_known(adapter=_CODEX_EFFORT, value=pick.effort),
            resume_effort=_known(adapter=_CODEX_EFFORT, value=tab.resume_effort),
            start_line=start_line, trust_step=trust_step, ask_first=ask_first, plan_approved=plan_approved, pick_hint=pick_hint,
        )
    else:
        assert tab.harness_session_id is not None
        answer = ClaudeRelaunchAnswer(
            **dict(shared), harness="claude_code",
            harness_session_id=tab.harness_session_id, launch_mode=launch_mode,
            claude_config_dir=tab.claude_config_dir if tab.launch_mode == launch_mode == "own_login" else None,
            project_id=launch.project_id if "mindshub" in (launch_mode, tab.launch_mode) else None,
            effort=_known(adapter=_CLAUDE_EFFORT, value=pick.effort), ultracode=pick.ultracode,
            resume_effort=_known(adapter=_CLAUDE_EFFORT, value=tab.resume_effort),
            resume_model=resume_model,
            permission_pick="default" if left_auto else _known(adapter=_PERMISSION_FLAG, value=tab.permission_pick),
            permission_pick_holds=left_auto,
            ask_first=ask_first, plan_approved=plan_approved,
            permission_mode=_known(adapter=_PERMISSION_FLAG, value=tab.permission_mode),
            held_plan_go=held, start_line=start_line, start_line_without_plugin=start_line_without_plugin,
            worktree_resources=folders.worktree_resources,
        )
    return _Relaunched(
        answer=answer, withdrawn=withdrawn, created_page_ids=created_page_ids, reopened=reopened,
    )


class _RelaunchFolders(NamedTuple):
    """The folders a relaunch answers beside the tab's working folder ``cwd``: the worktrees it passes as
    ``--add-dir``, and on Claude Code each of ``cwd`` and those that is a worktree of one of the Project's
    repositories, with its resource id."""

    extra_dirs: list[str]
    worktree_resources: list[WorktreeResource]


def _relaunch_folders(
    *, session: Session, launch: FactoryEventRow, tab: FactoryHostedTab, trust: ClaudeTrust, codex: bool,
) -> _RelaunchFolders:
    """The relaunch's folders, from the session's own (``worktrees.session_folder_rows``), in their order: a writer's
    branch folders, the first its working folder, which an approved writer's spawn must name
    (``hosted_tabs.record_spawned``), or the folders Cowork made for any other agent. A folder ``repository_add``
    gave the agent during its run is among them, though no spawn named it yet, and so is a folder End agent's
    release removed, since desktop main's restore route brings it back before the spawn. A session with no folder
    of Cowork's keeps the folders its tab's spawn named.

    A Claude Code relaunch leaves off each worktree whose repository the Project declines now
    (``claude_trust.declined_worktrees``), as the go's spawn does, but never the working folder, so a repository the
    Project trusts again comes back."""
    folders = wt.session_folder_rows(session=session, owner=launch.user_id, session_id=launch.session_id)
    if not folders:
        return _RelaunchFolders(extra_dirs=list(tab.extra_dirs), worktree_resources=[])
    dropped = set() if codex else declined_worktrees(trust=trust, cwd=tab.cwd, folders=folders)
    extra_dirs = [row.path for row in folders if row.path != tab.cwd and row.path not in dropped]
    if codex:
        return _RelaunchFolders(extra_dirs=extra_dirs, worktree_resources=[])
    resources = {row.path: row.resource_id for row in folders if row.resource_id is not None}
    return _RelaunchFolders(extra_dirs=extra_dirs, worktree_resources=[
        WorktreeResource(path=path, resource_id=resources[path]) for path in (tab.cwd, *extra_dirs) if path in resources
    ])


def _claude_plan_approved(*, session: Session, tab: FactoryHostedTab) -> bool:
    """Whether a Claude Code writer's relaunch keeps the worktree edit rules the user's approval of its plan added.
    The broker records that approval on the tab (``AskHold.records_plan_approval``) as it records an approved Codex
    plan. The record must name the newest plan the agent itself opened, in the conversation the tab runs now, and
    the tab has only been restored or resumed since."""
    if tab.approved_plan_seq is None or not tab.harness_session_id:
        return False
    plans = session.exec(select(AskRow).where(
        AskRow.session_id == tab.tab_id, AskRow.kind == "plan_review", col(AskRow.hook_match).is_not(None),
    ).order_by(col(AskRow.opened_seq).desc())).all()
    plan = next((row for row in plans if not HookMatch.model_validate(row.hook_match).agent), None)
    # The approval's hook answer leaves the ask open until a later hook confirms it reached the agent, so the
    # record and the decision decide, not the state.
    return (plan is not None and plan.opened_seq == tab.approved_plan_seq and plan.decision == "plan_accepted"
            and HookMatch.model_validate(plan.hook_match).conversation == id_digest(tab.harness_session_id)
            and handoffs.only_resumed_since(session=session, tab=tab, seq=plan.opened_seq))


def relaunch(
    *, db_uri: str, owner: str, session_id: str, request: RelaunchRequest, expected_seq: int | None,
    after_response: AfterResponse | None = None,
) -> RelaunchAnswer:
    """Record a new launch of the session for ``request.intent`` and answer what desktop main needs to start it
    (``_relaunch``)."""
    return _relaunch(db_uri=db_uri, owner=owner, session_id=session_id, request=request, expected_seq=expected_seq,
                     after_response=after_response).answer


def _tray_refusal(error: TrayError) -> RelaunchRefused:
    if isinstance(error, TrayStale):
        return RelaunchRefused(status_code=409, detail="stale_passage", notes=error.note_ids)
    if error.code in ("branch_not_held", "page_check_failed", "checkout_unavailable"):
        return RelaunchRefused(status_code=409, detail=error.code)
    # A missing send and invalid note ids must not expose another writer's state.
    return RelaunchRefused(status_code=409, detail="reopen_unavailable")


def reopen(
    *, db_uri: str, owner: str, session_id: str, request: TrayReopenRequest, expected_seq: int | None,
    after_response: AfterResponse | None = None, skill_paging: bool = False,
) -> TrayReopenAnswer:
    """Reopen the ended hosted writer ``session_id`` with the Proposed tray send ``request.send_id``, on the go the
    user's Reopen recorded: the relaunch with intent ``reopen``, which uses that go in its write. A code-writing
    writer whose End agent released its branch folders takes them back first, as Resume's reacquire does, while
    no other agent holds them and they are still on disk; otherwise the reopen answers ``branch_not_held``. A send
    whose Reopen turned off once its go was recorded is refused as ``tray_reopen.reopen_off_refusal`` names it, and
    a Codex tab writer with no conversation recorded, or whose reopen would run Codex's trust step, with
    ``conversation_unknown``. Every refusal leaves the go unused, and gives back the branch folders the reopen took
    back (``tray_reopen.give_branch_back``). The relaunch's budget, ``GO_CHECK_BUDGET_SECONDS``, counts from
    before the take-back, so a slow take-back answers ``relaunch_late`` with the go unused rather than commit a
    launch after desktop main stopped waiting for it."""
    started = time.monotonic()
    try:
        writer_id = check_reopen_send(
            db_uri=db_uri, owner_user_id=owner, session_id=session_id, send_id=request.send_id, notes=request.notes,
        )
        took = take_branch_back(db_uri=db_uri, owner=owner, session_id=writer_id, send_id=request.send_id)
    except TrayError as error:
        raise _tray_refusal(error) from None
    except ReopenRefused as refused:
        raise RelaunchRefused(status_code=409, detail=refused.code) from None
    try:
        relaunched = _relaunch(
            db_uri=db_uri, owner=owner, session_id=writer_id, expected_seq=expected_seq, after_response=after_response,
            request=RelaunchRequest(
                intent="reopen", harness_version=request.harness_version, telemetry=request.telemetry,
                shell_effort_override=request.shell_effort_override, skill_paging=skill_paging,
                first_run_setup=request.first_run_setup,
            ),
            reopen_send_id=request.send_id, started=started,
        )
    except BaseException as error:
        if took:
            # A refusal records no launch, so it gives back the folders the take-back took. A relaunch that
            # recorded its launch keeps them, and its answer never waits on the branch's lock to check.
            give_branch_back(db_uri=db_uri, owner=owner, session_id=writer_id)
        if isinstance(error, TrayError):
            raise _tray_refusal(error) from None
        raise
    assert relaunched.reopened is not None
    return TrayReopenAnswer(launch=relaunched.answer, send=relaunched.reopened)


def _relaunch(
    *, db_uri: str, owner: str, session_id: str, request: RelaunchRequest, expected_seq: int | None,
    after_response: AfterResponse | None = None, reopen_send_id: str | None = None, started: float | None = None,
) -> _Relaunched:
    """Record a new launch of the session for ``request.intent``, and with
    ``reopen_send_id`` use that tray send's go, and answer what desktop main
    needs to start it. A refusal raises ``RelaunchRefused``
    or ``LaunchSequenceError`` and writes nothing. ``started`` is the
    ``time.monotonic()`` the budget counts from, now when None.

    The shim, the memory, the team's files, Claude Code's memory folder, the
    Project's extra folders and every saved Library folder of this build's
    stores are prepared before the writer lock, as the go check prepares them,
    since the folders' checks read the disk and the team's files come from git. One read
    of the other stores' Library folders serves the memory folder's check, the
    extra folders' check and the answer. The memory, the team's files, the
    memory folder and the extra folders come from the launch's project, since
    End agent can clear the go's ``launch_session_id``. The extra folders are
    the list as it stands now, minus the tab's own folders, and one that fails its check
    raises ``ExtraFolderUnavailable`` before any write. A memory folder
    Cowork now refuses answers None (``effective_memory_folder``). A write
    that ends past ``GO_CHECK_BUDGET_SECONDS`` rolls back and answers 503,
    as the go check's. A write that rolls back after it resolved the agent's
    skills afresh removes that snapshot, as the go check's does, so the next
    relaunch resolves them again rather than read back files no launch ran
    with.
    """
    started = time.monotonic() if started is None else started
    with read_transaction(db_uri=db_uri) as db:
        launch, _ = _owned_newest_launch(
            session=db, owner=owner, session_id=session_id, intent=request.intent, expected_seq=expected_seq,
        )
        project_path = memory_project_path(session=db, project_id=launch.project_id)
        tiers = work_item_repository_tiers(
            session=db, owner_user_id=launch.user_id, project_id=launch.project_id, work_item_id=launch.work_item_id,
        )
        bindings = team_bindings(session=db, project_id=launch.project_id)
        tab = db.get(FactoryHostedTab, session_id)
        own_folders = [tab.cwd, *tab.extra_dirs] if tab is not None else []
    try:
        reinstall_mcp_shim_if_missing(helper="cowork-mcp" if launch.harness == "codex_tab" else None)
    except OSError:
        # A failed repair, as on a full disk, is the sidecar's own failure, as
        # ``launch_routes.repair_mcp_shim`` answers it.
        raise RelaunchRefused(status_code=503, detail="mcp_shim_unavailable") from None
    memory_md = FactoryLaunchMemory().compose(project_path=project_path, repositories=tiers)
    team = read_team_guidance(bindings=bindings)
    # One read of the other stores' Library folders serves the memory folder's check, the extra folders' check and the
    # answer, as at the go.
    others = other_stores_library_folders(db_uri=db_uri)
    library_folders = desktop_library_folders(db_uri=db_uri, others=others)
    # Only Claude Code has a memory folder setting, as at the go.
    auto_memory_directory = (
        effective_memory_folder(
            db_uri=db_uri, owner=launch.user_id, project_id=launch.project_id, library_folders=library_folders,
        )
        if launch.harness == "claude_code" else None
    )
    extra_folders = launch_extra_folders(
        db_uri=db_uri, project_id=launch.project_id, besides=own_folders, others=others,
        claude_code=launch.harness == "claude_code",
    )
    read_folders = launch_read_folders(db_uri=db_uri, project_id=launch.project_id)
    with writer_lock(db_uri=db_uri), ExitStack() as rollback:
        with write_transaction(db_uri=db_uri) as db:
            relaunched = _relaunch_in_transaction(
                session=db, owner=owner, session_id=session_id, request=request, expected_seq=expected_seq,
                memory_md=memory_md, team=team, extra_folders=extra_folders,
                library_folders=[str(folder) for folder in library_folders],
                auto_memory_directory=auto_memory_directory, read_folders=read_folders, rollback=rollback,
                reopen_send_id=reopen_send_id,
            )
            if time.monotonic() - started > GO_CHECK_BUDGET_SECONDS:
                raise RelaunchRefused(status_code=503, detail="relaunch_late")
        rollback.pop_all()
    notifier_for(db_uri=db_uri).publish()
    if isinstance(relaunched, TrayStale):
        raise relaunched
    publish_new_pages_after(db_uri=db_uri, page_ids=relaunched.created_page_ids, after_response=after_response)
    if relaunched.withdrawn:
        get_ask_broker(db_uri=db_uri).release_closed(ask_ids=relaunched.withdrawn)
    return relaunched
