"""Persist the lifecycle of the desktop process separately from its terminal's visibility."""

import logging
import re
from collections.abc import Sequence
from datetime import UTC, datetime

from sqlmodel import Session, col, select

from cowork.coding.skill_runtime import remove_skill_snapshot
from cowork.common.paths import desktop_coding_root
from cowork.factory import branch_worktrees
from cowork.factory.ask_broker import AGENT_INTERRUPTED, get_ask_broker, withdraw_for_session_event
from cowork.factory.contract import (
    HOSTED_HARNESSES, SESSION_ID_PATTERN, ClaudeTrustTargetKind, ClaudeTrustWaitFolder, HostedTabExit, HostedTabSpawned,
    session_key,
)
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.kept_asks import keep_quit_closes_in_transaction, keep_withdrawn_in_transaction
from cowork.factory.events import (
    NOT_BACK_REASON, PROCESS_EXIT_REASON, TRUST_STEP_REASON, AdapterDegraded, AdapterDegradedData, Failed, FailedData,
    Interrupted, InterruptedData, ReasonData, SessionEnded, SessionLaunchingData, SessionStarted,
)
from cowork.factory.models import (
    AskRow, FactoryClaudeHookState, FactoryEventRow, FactoryHostedExit, FactoryHostedTab, FactoryLaunchCancellation,
    FactorySessionRow,
)
from cowork.factory.notifier import notifier_for
from cowork.factory.session_launches import (
    after_launch, ended_by_user_in_transaction, launch_for_sequence, never_came_back, reached_harness, registered_on,
    runs_the_trust_step, session_boundary, stored_projection, trust_step_in_place,
)
from cowork.factory.session_rows import finish_managed_hook_gap
from cowork.factory.session_state import SessionProjection
from cowork.factory.start_box import notify_proposer_in_transaction
from cowork.factory.tray_joins import return_sends_at_quit, return_unwritten_sends_at_quit
from cowork.factory.write_path import write_transaction
from cowork.factory.work_items import get_work_item_in_transaction, launch_work_item_in_transaction

logger = logging.getLogger(__name__)


class HostedTabNotFound(LookupError):
    """No hosted launch or tab exists for this session in this store."""


class LaunchEnded(HostedTabNotFound):
    """The session ended or this replacement can no longer take ownership."""


class SessionIdMissing(ValueError):
    """A Claude Code spawn named no v4 session id: a restore resumes it with ``--resume``, so its row needs one.
    Only a Codex tab registers with no id, before its first one reaches Cowork, or with a Codex conversation id."""


def _launch(*, db: Session, session_id: str, expected_seq: int | None) -> FactoryEventRow:
    launch = launch_for_sequence(session=db, session_id=session_id, expected_seq=expected_seq)
    if launch is None or launch.harness not in HOSTED_HARNESSES or db.get(FactoryLaunchCancellation, session_id):
        raise HostedTabNotFound(session_id)
    return launch


def record_spawned(*, db_uri: str, session_id: str, spawned: HostedTabSpawned, expected_seq: int | None = None,
                   known_exit: HostedTabExit | None = None, project_skills_off: bool = False) -> str | None:
    """Retire the replaced coordinator's pin only after its successor's spawn commits."""
    replaced = _record_spawned(db_uri=db_uri, session_id=session_id, spawned=spawned, expected_seq=expected_seq,
                               known_exit=known_exit, project_skills_off=project_skills_off)
    if (key := session_key(replaced)) is not None:
        remove_skill_snapshot(coding_root=desktop_coding_root(), session_id=key)
    return replaced


def _launch_folder(*, folder: ClaudeTrustWaitFolder, spawned: HostedTabSpawned) -> bool:
    """Whether ``folder``, one the spawn receipt says Claude Code asks to trust, is one of the spawn's own: only the
    working folder ``cwd`` may be ``working``, and a repository's folder is ``cwd`` or one of ``extra_dirs``. A
    Project's extra folder follows those on the ``--add-dir`` line and is in neither (``HostedTabSpawned.extra_dirs``),
    so only its ``working`` is checked."""
    if folder.working and folder.folder != spawned.cwd:
        return False
    return folder.kind != ClaudeTrustTargetKind.repository or folder.folder in (spawned.cwd, *spawned.extra_dirs)


def _kept_in_order(*, kept: Sequence[str], leased: Sequence[str]) -> bool:
    """Whether ``kept`` is ``leased`` with some folders left out: each one once, in the leased order."""
    rest = iter(leased)
    return all(path in rest for path in kept)


def _record_spawned(*, db_uri: str, session_id: str, spawned: HostedTabSpawned, expected_seq: int | None,
                   known_exit: HostedTabExit | None = None, project_skills_off: bool = False) -> str | None:
    """Register a spawn once. A delayed PUT cannot reset an exited process or a hidden terminal.

    Only the session's first registration, which creates its row, leaves the
    proposing coordinator its "<name> started" notice. A launch that fails
    before its process runs leaves none, and a later restore or relaunch under
    the same session id leaves no second one.

    A launch the user ended raises ``LaunchEnded``, even for a repeat of a
    spawn already registered, so desktop main learns that it must not run
    or show the agent.

    A spawn whose launch gave the agent none of Cowork's tools
    (``cowork_tools`` ``none``) appends the launcher's ``adapter.degraded``
    with reason ``sideload_flags`` once per launch, which names the cause on
    the agent's row (``session_state.ToolsCause``). The tab row keeps no
    ``cowork_tools``.

    A Codex tab's spawn that runs Codex's trust step in place of the process
    its launch asked for (``session_launches.trust_step_in_place``)
    appends the launcher's ``adapter.degraded`` with reason
    ``events.TRUST_STEP_REASON`` once per launch, so the agent's row, which
    the reducer derives from events alone, knows that the process runs no
    agent (``session_state.SessionRow.trust_step``).
    """
    if known_exit is not None and not spawned.trust_step:
        # A replay can carry both observations. The exit wins only while the
        # successor is unpublished; a committed switch still owes its acknowledgement.
        if known_exit.pid not in (None, spawned.pid):
            raise HostedTabNotFound(session_id)
        if record_exit(db_uri=db_uri, session_id=session_id, exited=known_exit,
                       expected_seq=expected_seq, pending_replacement_only=True):
            raise LaunchEnded(session_id)
    tab_fields = spawned.model_dump(exclude={"cowork_tools"})
    tab_fields["project_skills_off"] = project_skills_off
    published_start = False
    released: list[str] = []
    with write_transaction(db_uri=db_uri) as db:
        launch = _launch(db=db, session_id=session_id, expected_seq=expected_seq)
        if launch.harness == "claude_code" and (
            spawned.harness_session_id is None or not re.fullmatch(SESSION_ID_PATTERN, spawned.harness_session_id)
        ):
            raise SessionIdMissing(session_id)
        if launch.harness != "claude_code":
            tab_fields["claude_config_dir"] = None
            tab_fields["trust_folders"] = []
        else:
            # The row and the trust question read these folders, so the row keeps only the spawn's own. A folder
            # that isn't is logged and left out, and the spawn still registers.
            kept = [_launch_folder(folder=folder, spawned=spawned) for folder in spawned.trust_folders]
            tab_fields["trust_folders"] = [dumped for dumped, keep in zip(tab_fields["trust_folders"], kept) if keep]
            if not all(kept):
                logger.warning(
                    "A Claude Code spawn named folders to trust that it doesn't start in, so its row leaves them out",
                    extra={"event": "factory_spawn_trust_folders_dropped", "session_id": session_id,
                           "launch_seq": launch.seq,
                           "folders": [folder.name for folder, keep in zip(spawned.trust_folders, kept) if not keep]},
                )
        if ended_by_user_in_transaction(session=db, launch=launch):
            raise LaunchEnded(session_id)
        receipt = db.get(FactoryHostedExit, session_id)
        if receipt is not None and receipt.launch_seq != launch.seq:
            receipt = None
        # Older desktops restored an unambiguous first launch after quit with a new PID
        # and no new launch event. A sequenced spawn or exit always names exactly one process.
        legacy_restore = (receipt is not None and receipt.quitting and not receipt.sequence_supplied and receipt.pid is not None
                          and expected_seq is None and receipt.pid != spawned.pid)
        if receipt is not None and receipt.pid is not None and receipt.pid != spawned.pid and not legacy_restore:
            return
        replaced = None
        if launch.data.get("replaces") and not (launch.harness == "codex_tab" and (
            spawned.trust_step or launch.data.get("trust_step")
        )):
            from cowork.factory.coordinator_successors import ReplacementChanged, confirm_replacement_spawn

            try:
                replaced, released = confirm_replacement_spawn(
                    session=db, launch=launch, agent_spawned=not spawned.trust_step and receipt is None,
                )
            except ReplacementChanged:
                raise LaunchEnded(session_id) from None
            published_start = True
        go = db.exec(select(AskRow).where(
            AskRow.launch_session_id == session_id, col(AskRow.handoff).is_not(None), col(AskRow.go_used_at).is_(None),
        )).first()
        if go is not None:
            from cowork.factory.handoffs import agent_ended, current_flow_session

            item = get_work_item_in_transaction(session=db, owner_user_id=go.user_id, work_item_id=go.work_item_id)
            if item.state != "in_progress" or current_flow_session(session=db, item=item) != go.session_id:
                raise LaunchEnded(session_id)
            go.go_used_at = datetime.now(UTC)
            db.add(go)
            launch_work_item_in_transaction(
                session=db, owner_user_id=go.user_id, work_item_id=item.id, session_id=session_id,
                flow_step=go.go_pick["flow_agent"], launch_id=go.ask_id, start_line=go.go_start_line,
                advance=True,
            )
            # The exit can arrive before the spawn receipt. Its projection ran
            # while the predecessor still owned the item; now it can open recovery.
            ended = db.exec(after_launch(launch=launch).where(
                FactoryEventRow.kind == "session.ended", session_boundary(FactoryEventRow),
            ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
            if ended is not None:
                agent_ended(session=db, event=SessionEnded.model_validate(ended, from_attributes=True), row=ended)
            published_start = True
        row = db.get(FactoryHostedTab, session_id)
        initial_registration = row is None or row.launch_seq != launch.seq
        restoring = not initial_registration and row.closed_at is None and row.pid is None
        if (initial_registration or restoring) and branch_worktrees.approved_writer(
            session=db, session_id=session_id, flow_agent=launch.data["flow_agent"],
        ):
            try:
                folders = branch_worktrees.session_folders(session=db, session_id=session_id, owner=launch.user_id)
                paths = [entry.folder.path for entry in folders]
                if launch.harness == "claude_code":
                    # Claude Code goes without each worktree whose repository the Project declined, by the answers
                    # desktop main read for this launch, and a decline or a trust saved since can differ from them.
                    # So its spawn may leave out any leased worktree but the working one, and names no other folder.
                    fits = bool(paths) and spawned.cwd == paths[0] and _kept_in_order(
                        kept=spawned.extra_dirs, leased=paths[1:],
                    )
                else:
                    fits = bool(paths) and [spawned.cwd, *spawned.extra_dirs] == paths
                if not fits or spawned.worktree != folders[0].folder.public_id:
                    raise LaunchEnded(session_id)
                branch_worktrees.confirm(session=db, session_id=session_id, owner=launch.user_id,
                                         project_id=launch.project_id, work_item_id=launch.work_item_id)
            except branch_worktrees.WorktreeHeld as exc:
                raise LaunchEnded(session_id) from exc
        if row is not None and row.launch_seq == launch.seq:
            # An explicit restore after quit gets a new process. Day-one registrations and
            # retries, including a delayed duplicate after exit, never reopen a closed row.
            if row.closed_at is not None or row.pid is not None:
                return replaced
            if receipt is not None and not legacy_restore:
                return
            # An open row from a build before exit receipts has no PID after quit.
            # A restore may fill that row while preserving its persisted visibility.
            for field, value in tab_fields.items():
                setattr(row, field, value)
            row.exit_code = None
            row.spawned_at = datetime.now(UTC)
        else:
            first_registration = row is None
            picks = SessionLaunchingData.model_validate(launch.data)
            projection = db.get(FactorySessionRow, session_id)
            state = "starting"
            if projection is not None and (receipt is not None or projection.projection["state"] == "stopped"):
                state = projection.projection["state"]
            row = db.merge(FactoryHostedTab(
                tab_id=session_id, launch_seq=launch.seq, user_id=launch.user_id, project_id=launch.project_id, harness=launch.harness,
                name=picks.name, flow_agent=picks.flow_agent, work_item_id=launch.work_item_id,
                launch_mode=picks.launch_mode if launch.harness == "claude_code" else "own_login",
                ultracode=picks.ultracode, opened_at=launch.at, spawned_at=datetime.now(UTC), state=state,
                approved_plan_seq=row.approved_plan_seq if row and picks.relaunch in ("restore", "resume") else None,
                tab_open=row.tab_open if row else True,
                # A relaunch's new process keeps the mode the last hook reported until its own hooks report one,
                # and the mode the agent started in, which Approve plan reads (claude_permission_asks.go_mode).
                closed_at=None, exit_code=None, permission_mode=row.permission_mode if row else None,
                start_permission_mode=row.start_permission_mode if row else None,
                **tab_fields,
            ))
            if receipt is not None and not legacy_restore:
                _apply_exit(row, receipt)
                _release_after_exit(db=db, launch=launch, receipt=receipt)
            if first_registration:
                go = db.exec(select(AskRow).where(AskRow.launch_session_id == session_id)).first()
                # A hand-off's go that a coordinator proposal's card recorded tells that proposal's coordinator.
                proposed = db.get(AskRow, go.go_proposal_ask_id) if go is not None and go.go_proposal_ask_id else go
                if proposed is not None:
                    notify_proposer_in_transaction(session=db, row=proposed, started=picks.name)
        from cowork.factory.mail_wake import notify_mail_permission_change

        notify_mail_permission_change(db, session_id=session_id)
        if spawned.cowork_tools == "none":
            published_start = append_in_transaction(session=db, event=AdapterDegraded(
                user_id=launch.user_id, project_id=launch.project_id, session_id=session_id,
                work_item_id=launch.work_item_id, harness=launch.harness, source="launcher",
                source_event_id=f"sideload_flags:{launch.seq}", data=AdapterDegradedData(reason="sideload_flags"),
            )).stored or published_start
        if trust_step_in_place(launch=launch, tab=row):
            published_start = append_in_transaction(session=db, event=AdapterDegraded(
                user_id=launch.user_id, project_id=launch.project_id, session_id=session_id,
                work_item_id=launch.work_item_id, harness=launch.harness, source="launcher",
                source_event_id=f"{TRUST_STEP_REASON}:{launch.seq}", data=AdapterDegradedData(reason=TRUST_STEP_REASON),
            )).stored or published_start
        # A hook can reach the socket before the desktop confirms the spawn, even after a /clear.
        hook_state = db.get(FactoryClaudeHookState, session_id)
        if legacy_restore:
            assert receipt is not None
            pending = receipt.pending_restore_start
            db.delete(receipt)
            row.permission_mode = None
            if hook_state is not None and hook_state.launch_seq == launch.seq:
                hook_state.pending_end_reason = None
                hook_state.harness_session_id = None
                hook_state.expected_restore_id = spawned.harness_session_id
                if pending and pending["harness_session_id"] == spawned.harness_session_id:
                    start = SessionStarted(
                        user_id=launch.user_id, project_id=launch.project_id, work_item_id=launch.work_item_id,
                        session_id=session_id, harness=launch.harness, source="hook", at=pending["at"],
                        harness_session_id=spawned.harness_session_id, prompt_id=pending["prompt_id"],
                        data={**pending["data"], "cwd": pending["data"]["cwd"] or spawned.cwd},
                    )
                    hook_state.harness_session_id = spawned.harness_session_id
                    hook_state.expected_restore_id = None
                    row.permission_mode = start.data.permission_mode
                    published_start = append_in_transaction(session=db, event=start).stored or published_start
        elif hook_state is not None and hook_state.launch_seq == launch.seq and hook_state.harness_session_id is not None:
            row.harness_session_id = hook_state.harness_session_id
    if released:
        get_ask_broker(db_uri=db_uri).release_closed(ask_ids=released)
    if published_start:
        notifier_for(db_uri=db_uri).publish()
    elif launch.harness == "codex_tab" and initial_registration:
        notifier_for(db_uri=db_uri).publish_deadline()
    return replaced


def _release_after_exit(*, db: Session, launch: FactoryEventRow, receipt: FactoryHostedExit) -> None:
    if _releases(db=db, launch=launch, receipt=receipt):
        if launch.harness == "codex_tab":
            from cowork.factory.work_item_cleanup import remove_tab_skill_copies
            remove_tab_skill_copies(session=db, session_id=launch.session_id, owner=launch.user_id)
        branch_worktrees.release_in_transaction(session=db, session_id=launch.session_id, owner=launch.user_id)


def _releases(*, db: Session, launch: FactoryEventRow, receipt: FactoryHostedExit) -> bool:
    """Whether this exit ends the session's hold on its branch folders and its ports.

    End agent is the agent's end, even when its exit posts while Cowork
    quits. Otherwise a quit keeps them for the restore. A hosted process,
    Claude Code's or Codex's, that ends alone with a code other than 0, or
    with none, keeps them for Resume, as the desktop's page offers it, and
    so does one that exits 0 before it reached its harness, which reads
    Failed (``session_launches.reached_harness``). Any other exit 0 is the agent's end,
    except a Codex trust step's (``session_launches.runs_the_trust_step``).
    """
    if ended_by_user_in_transaction(session=db, launch=launch):
        return True
    if receipt.quitting:
        return False
    if launch.harness not in HOSTED_HARNESSES:
        return True
    if runs_the_trust_step(launch=launch, tab=db.get(FactoryHostedTab, launch.session_id)):
        # The user's Start again after Codex's trust step runs the agent on them.
        return False
    return receipt.exit_code == 0 and reached_harness(
        session=db, launch=launch, projection=stored_projection(session=db, session_id=launch.session_id),
    )


def _apply_exit(row: FactoryHostedTab, receipt: FactoryHostedExit) -> None:
    row.pid = None
    row.exit_code = receipt.exit_code
    if not receipt.quitting:
        row.closed_at = receipt.at


def _project_exit(
    *, db: Session, launch: FactoryEventRow, receipt: FactoryHostedExit, relaunching: bool = False,
) -> list[str]:
    """Confirm a pending hook end only on process exit. A quit leaves the session restorable, a quit of Codex's
    trust step included (``session_launches.runs_the_trust_step``), so the next start's restore relaunches it."""
    scope = dict(user_id=launch.user_id, project_id=launch.project_id, session_id=launch.session_id,
                 work_item_id=launch.work_item_id, harness=launch.harness, source="launcher", at=receipt.at)
    events = after_launch(launch=launch)
    last_end = db.exec(events.where(FactoryEventRow.kind == "session.ended",
                                    col(FactoryEventRow.source).in_(("hook", "launcher")))
                       .order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
    state = db.get(FactoryClaudeHookState, receipt.session_id)
    hook_end = None
    if state is not None and state.launch_seq == launch.seq and state.pending_end_reason is not None:
        if not receipt.quitting and not state.conversation_ended:
            hook_end = SessionEnded(**(scope | {"source": "hook"}), harness_session_id=state.harness_session_id,
                                    data=ReasonData(reason=state.pending_end_reason))
        state.pending_end_reason = None
    # End agent already ended the agent, and this exit is the stop that end
    # asked for, even when a hook's own end landed between the two.
    if ended_by_user_in_transaction(session=db, launch=launch):
        return []
    tab = db.get(FactoryHostedTab, launch.session_id)
    stored = db.get(FactorySessionRow, launch.session_id)
    row = SessionProjection.model_validate(stored.projection) if stored is not None else None
    if tab is None or tab.launch_seq != launch.seq:
        # Quit can beat the initial spawn receipt. The stop is already durable.
        stopped = row is not None and row.state == "stopped"
    else:
        stopped = tab.state == "stopped"
    if receipt.quitting:
        # The sends in desktop main's queue keep waiting where it brings the agent back: it says so for a relaunch,
        # and it stops Codex's trust step as at a quit for its Start or Resume. After a real quit there, its next
        # start returns them (``QueuedSends``).
        keep_queued = relaunching or runs_the_trust_step(launch=launch, tab=tab)
        if stopped:
            # Desktop main types and reports nothing more after a quit, so its queued and sending sends come back.
            return_unwritten_sends_at_quit(session=db, launch=launch, at=receipt.at, keep_queued=keep_queued)
            return []
        if row is not None and row.held_stop is not None:
            # The quit came at the start prompt of a confirmed Resume. The row goes back to its stop, so no restore
            # starts the agent and Resume is offered again.
            return_unwritten_sends_at_quit(session=db, launch=launch, at=receipt.at, keep_queued=keep_queued)
            append_in_transaction(session=db, event=Interrupted(**scope, data=InterruptedData(exit_code=receipt.exit_code)))
            return []
        # What the dying process closed after desktop main hung it up stays in the Inbox as kept cards.
        keep_quit_closes_in_transaction(session=db, launch=launch, receipt=receipt)
        # A delayed Stop for a superseded prompt does not close the newest
        # prompt. Every source's end counts, the agent list's and the
        # sidecar's included, but for an end stored historical, which leaves
        # a drained turn running. A late hook end of a turn the agent list
        # ended is stored historical only beside the list's end.
        opener = db.exec(events.where(FactoryEventRow.kind == "turn.started")
                         .order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
        open_turn = opener is not None and db.exec(events.where(
            FactoryEventRow.seq > opener.seq, col(FactoryEventRow.data)["historical"].as_boolean().is_not(True),
            col(FactoryEventRow.kind).in_(("failed", "interrupted"))
            | ((FactoryEventRow.kind == "turn.ended")
               & (col(FactoryEventRow.turn_index) >= opener.data["turn_index"])),
        ).limit(1)).first() is None
        # The agent may still run a turn whose opener a records delete removed.
        open_turn = open_turn or (row is not None and row.in_a_deleted_turn(launch_seq=launch.seq))
        open_ask = db.exec(select(AskRow.ask_id).where(
            AskRow.session_id == launch.session_id, AskRow.state == "open",
            col(AskRow.kind).in_(("permission", "question", "plan_review")),
        ).limit(1)).first()
        if (row is not None and row.state == "limit_reached") or not (open_ask or open_turn):
            # The writer's input and queue still go with its process.
            return_sends_at_quit(session=db, launch=launch, at=receipt.at, keep_queued=keep_queued)
            return []
        return_unwritten_sends_at_quit(session=db, launch=launch, at=receipt.at, keep_queued=keep_queued)
        interrupted = Interrupted(**scope, data=InterruptedData(exit_code=receipt.exit_code))
        append_in_transaction(session=db, event=interrupted)
        # The next start brings the agent back, and Sign off needs no process, so a submitted sign-off stays open.
        withdrawn = withdraw_for_session_event(session=db, event=interrupted, keeps_sign_off=True)
        # What the quit itself withdraws stays in the Inbox as kept cards too.
        keep_withdrawn_in_transaction(session=db, ask_ids=withdrawn, cut="quit", reason=AGENT_INTERRUPTED)
        return withdrawn
    else:
        trust_step = runs_the_trust_step(launch=launch, tab=tab)
        # A Stop that ended the process asked for this exit.
        not_back = (not trust_step and last_end is None and not (stopped and registered_on(launch=launch, tab=tab))
                    and never_came_back(session=db, launch=launch, exit_code=receipt.exit_code, projection=row))
        # The trust step's exit, whatever its code, leaves the agent Stopped for Start again.
        failed = receipt.exit_code != 0 or (
            last_end is None and hook_end is None and not reached_harness(session=db, launch=launch, projection=row)
        )
        if failed and not trust_step and not not_back:
            append_in_transaction(session=db, event=Failed(**scope, data=FailedData(
                reason=PROCESS_EXIT_REASON, exit_code=receipt.exit_code,
            )))
        if last_end is not None and not stopped:
            return []
        # A stopped session ignores its ambiguous SessionEnd hook. Its process exit
        # must come from the launcher so replay also distinguishes it from app quit.
        if hook_end is not None and not stopped:
            event = hook_end
        else:
            event = SessionEnded(**scope, data=ReasonData(reason=NOT_BACK_REASON if not_back else PROCESS_EXIT_REASON))
    append_in_transaction(session=db, event=event)
    # Neither process ran the agent, which still waits at its sign-off.
    return withdraw_for_session_event(session=db, event=event, keeps_sign_off=trust_step or not_back)


def record_exit(*, db_uri: str, session_id: str, exited: HostedTabExit, expected_seq: int | None = None,
                pending_replacement_only: bool = False) -> bool:
    """Record the exit once. Return whether this exit cancelled an unpublished replacement."""
    from cowork.factory.coordinator_successors import pending_replacement

    with write_transaction(db_uri=db_uri) as db:
        launch = launch_for_sequence(session=db, session_id=session_id, expected_seq=expected_seq)
        if launch is None or launch.harness not in HOSTED_HARNESSES:
            raise HostedTabNotFound(session_id)
        cancelled = db.get(FactoryLaunchCancellation, session_id)
        if cancelled is not None:
            prior_exit = db.get(FactoryHostedExit, session_id)
            if prior_exit is not None and prior_exit.launch_seq == launch.seq:
                # Recovery can replay both the registration and the standalone exit.
                return True
            if pending_replacement_only:
                original = db.get(AskRow, cancelled.ask_id)
                if original is not None and (original.note_continuation or {}).get("replacement_ask_id"):
                    return True
            raise HostedTabNotFound(session_id)
        row = db.get(FactoryHostedTab, session_id)
        if row is not None and row.launch_seq != launch.seq:
            row = None
        claim = None
        if row is None and launch.data.get("replaces") and not launch.data.get("trust_step"):
            claim = db.exec(pending_replacement(owner=launch.user_id, project_id=launch.project_id).where(
                AskRow.launch_session_id == session_id,
            )).first()
        if pending_replacement_only and claim is None:
            return False
        previous = db.get(FactoryHostedExit, session_id)
        if previous is not None and previous.launch_seq == launch.seq:
            return False
        if row is not None and exited.pid is not None and row.pid != exited.pid:
            return False
        receipt = db.merge(FactoryHostedExit(
            session_id=session_id, launch_seq=launch.seq, sequence_supplied=expected_seq is not None,
            pid=exited.pid or (row.pid if row else None),
            quitting=exited.quitting, exit_code=exited.exit_code, at=datetime.now(UTC), hung_up_at=exited.hung_up_at,
        ))
        if row is not None:
            _apply_exit(row, receipt)
            db.add(row)
            _release_after_exit(db=db, launch=launch, receipt=receipt)
        finish_managed_hook_gap(session=db, session_id=session_id, until=receipt.at)
        released = _project_exit(db=db, launch=launch, receipt=receipt, relaunching=exited.relaunching)
        snapshot_key = None
        if claim is not None:
            from cowork.factory.ask_broker import reopen_launch_ask

            db.add(FactoryLaunchCancellation(session_id=session_id, ask_id=claim.ask_id))
            reopen_launch_ask(session=db, row=claim, reason="spawn_failed")
            snapshot_key = session_key(launch.session_id)
    notifier_for(db_uri=db_uri).publish()
    if released:
        get_ask_broker(db_uri=db_uri).release_closed(ask_ids=released)
    if snapshot_key is not None:
        remove_skill_snapshot(coding_root=desktop_coding_root(), session_id=snapshot_key)
    return claim is not None


def set_visibility(*, db_uri: str, session_id: str, tab_open: bool, expected_seq: int | None = None) -> None:
    with write_transaction(db_uri=db_uri) as db:
        launch = _launch(db=db, session_id=session_id, expected_seq=expected_seq)
        row = db.get(FactoryHostedTab, session_id)
        if row is None or row.launch_seq != launch.seq:
            raise HostedTabNotFound(session_id)
        row.tab_open = tab_open
        db.add(row)
