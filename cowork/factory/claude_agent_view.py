"""Follow a hosted Claude Code tab from Claude Code's agent list when its hooks don't arrive.

Desktop main polls ``claude agents --json`` and posts each running Claude Code
process it launched to ``AGENT_VIEW_PATH`` (``AgentViewPoll``), with the
process's row, or None when the list has no row for its pid. A session counts
only when it names its live hosted tab: the latest launch, the same pid, and
no exit. One poll commits in one write transaction under the writer lock, and
between polls the adapter keeps each session's last observation in memory.

The 10 seconds below count from the spawn desktop main reports, or from the
launch when that comes later.

- No hook and no row 10 seconds after the spawn: Claude Code shows its
  folder-trust prompt, which keeps the process off the list, or its first-run
  setup before that prompt when desktop main said the launch's config folder
  hadn't finished it.
- No hook 10 seconds after the spawn, and a row on two polls in a row: the
  hooks never arrived. The list then opens a turn on busy and ends it on idle.
- A hooked session whose last hook came before this sidecar process started
  follows the list's turns the same way from its second listed poll, until
  its next hook.
- A hooked session that the list shows idle on two polls in a row, with its
  turn open and no hook since the first of them or for 2 seconds: the user
  pressed Esc, which sends no Stop hook. A turn of the launch that a later
  turn followed with no end of its own, as after an Esc and a quick prompt,
  ends on the next listed poll.
- A waiting row opens a Terminal-only ask when no open ask can be the dialog on
  screen, and a row that moves on, or waits for something else, closes the ask
  as answered in the Terminal. Only Claude Code's own dialogs show on screen: an
  ask a hook opened whose answer Claude Code can't have taken yet and whose tool
  hasn't reported, the list's own card, or a sent allow whose prompt may still
  show (``_on_screen``).
  A submitted sign-off, a Cowork tool call's card, or an answer Claude Code
  already took shows nothing there.
- A dialog that blocks the agent on the tab's screen, as desktop main reads it
  (``AgentViewScreen``), opens the same Terminal-only ask when it shows on two
  polls in a row and no open ask can be it, whatever the row says, so a hook's
  own ask comes first. A permission dialog's ask names its tool, and so does a
  card Claude Code's reminder opened for it. A screen desktop main could not
  read reads as no dialog too, so the screen counts as changed only once a new
  reading shows on two polls in a row (``_Step.held_screen``). The list's card,
  and a card only a reminder opened, stays while the screen holds a dialog, and
  closes as answered in the Terminal once the screen holds that dialog no
  longer, unless a waiting row says the agent still waits.
- A permission prompt that still shows 5 seconds after the window's allow of
  the oldest open wait, the one on screen, with no hook since but Claude
  Code's reminder of that prompt, sends that ask back to the Terminal, once.
  Claude Code keeps a newer dialog waiting behind the one on screen, so an
  allow of a newer wait never goes back. Nor does the oldest wait's allow
  while a newer wait has no answer sent, since that wait's prompt shows once
  Claude Code applied the allow. Claude Code 2.1.348 waits
  for every PermissionRequest hook before it applies an answer, so another hook
  of the user's can hold the prompt after the allow. Claude Code 2.1.350
  applies the first answer at once. The ask keeps the answer and
  its hold, and a row that then works or waits for something else reads the
  prompt as gone: the ask is sent again, and Claude Code's record says whose
  answer ran. An idle row, as after an Esc or a No in the Terminal, leaves the
  ask to the turn's Interrupt or Stop. The tool's later asks keep the Inbox.

A row that disappears never ends or fails a session. Agent-list events carry
the source ``agent_view``. A repeated poll adds no new event.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from threading import Lock
from uuid import uuid4

import sqlalchemy as sa
from sqlmodel import Session, col, select

from cowork.factory.ask_broker import (
    awaits_draft_pr_call, finish_in_transaction, get_ask_broker, prompt_gone_in_transaction, record_opening_in_transaction,
    return_to_tab_in_transaction,
)
from cowork.factory.ask_records import Ask, AskKind, HookMatch, opened_ahead
from cowork.factory.claude_hook_watch import open_window, policy_at
from cowork.factory.claude_trust import named_wait_folders, wait_folders
from cowork.factory.contract import (
    AgentViewAnswer, AgentViewPoll, AgentViewScreen, AgentViewSession, AgentViewStatus, AgentViewTurn,
)
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.events import (
    AdapterDegraded, AdapterDegradedData, SessionTrustPending, SessionTrustPendingData, TurnEnded, TurnEndedData,
    TurnStarted, TurnStartedData,
)
from cowork.factory.library_contracts import one_line_summary
from cowork.factory.linear_permission_hooks import shows_linear_prompt
from cowork.factory.measurement_boundaries import last_turn_index, open_turns_below, recorded_boundary, recorded_stop
from cowork.factory.models import (
    AskRow, ClaudeHookPolicy, ClaudeHookWindow, FactoryClaudeHookState, FactoryEventRow, FactoryHostedExit, FactoryHostedTab,
    FactorySessionRow,
)
from cowork.factory.notifier import notifier_for
from cowork.factory.permission_choices import ALLOWS
from cowork.factory.session_launches import last_launch_state_in_transaction
from cowork.factory.session_state import WAITING_ASK_KINDS, SessionProjection
from cowork.factory.tray_phantoms import end_phantom_turn
from cowork.factory.write_path import write_transaction, writer_lock

#: How long a process runs after its spawn with no hook before the agent list speaks for it.
HOOK_TIMEOUT = timedelta(seconds=10)
#: How long a hooked session stays quiet before an idle row ends its open turn.
ESC_QUIET = timedelta(seconds=2)
#: How long after the window's allow a permission prompt may still show.
ALLOW_SETTLE = timedelta(seconds=5)
#: How long after the window sends an answer Claude Code may not have applied it yet, so its dialog may still show.
ANSWER_GRACE = timedelta(seconds=1)
#: How long the tracker keeps a session that no poll reported, counted back from the newest poll.
SEEN_TTL = timedelta(minutes=10)
#: The ``waiting_for`` of Claude Code's own permission dialog.
PERMISSION_PROMPT = "permission prompt"


@dataclass(frozen=True)
class _Seen:
    """What the newest poll showed for one launch of a session."""

    launch_seq: int
    polled_at: datetime
    #: None while the list had no row for the process.
    status: AgentViewStatus | None
    #: What a waiting row waited for, as one line; None unless it waited.
    waiting_for: str | None
    #: Consecutive polls that showed the agent waiting, this one included.
    waiting_polls: int
    #: Whether any poll of this launch listed the process.
    listed: bool
    #: The open asks a waiting poll showed since each opened.
    waited_asks: frozenset[str]
    #: The dialog the newest poll read off the tab's screen; None when it read none.
    screen: AgentViewScreen | None = None
    #: The reading the screen showed on two polls in a row, kept until another one does (``_Step.held_screen``).
    held_screen: AgentViewScreen | None = None


class AgentViewTracker:
    """One store's memory between polls. Change it only under the store's writer lock."""

    def __init__(self, *, started_at: datetime) -> None:
        #: When this sidecar process started following the store.
        self.started_at = started_at
        #: Keys the gap each sidecar start stores once per open session.
        self.start_id = uuid4().hex
        self.seen: dict[str, _Seen] = {}


_trackers: dict[str, AgentViewTracker] = {}
_trackers_lock = Lock()


def agent_view_tracker(*, db_uri: str) -> AgentViewTracker:
    """The store's tracker. The lifespan makes it at start through ``record_sidecar_restart``."""
    with _trackers_lock:
        if db_uri not in _trackers:
            _trackers[db_uri] = AgentViewTracker(started_at=datetime.now(UTC))
        return _trackers[db_uri]


@dataclass
class _Changes:
    """What one write changed, published once its transaction commits."""

    stored: bool = False
    state_changed: bool = False
    #: Asks that closed, whose adapter holds are released.
    released: list[str] = field(default_factory=list)

    def after_commit(self, *, db_uri: str) -> None:
        """Release holds under the writer lock, then wake the streams."""
        if self.released:
            get_ask_broker(db_uri=db_uri).release_closed(ask_ids=self.released)
        if self.state_changed:
            notifier_for(db_uri=db_uri).publish_state_change()
        elif self.stored or self.released:
            notifier_for(db_uri=db_uri).publish()


def _live_launch(*, db: Session, tab: FactoryHostedTab) -> FactoryEventRow | None:
    """The tab's launch when its process belongs to its session's latest, open launch."""
    if tab.pid is None or tab.closed_at is not None:
        return None
    latest = last_launch_state_in_transaction(session=db, session_id=tab.tab_id)
    if latest is None:
        return None
    launch, active = latest
    exit_receipt = db.get(FactoryHostedExit, tab.tab_id)
    if not active or launch.seq != tab.launch_seq or (exit_receipt is not None and exit_receipt.launch_seq == launch.seq):
        return None
    return launch


def _hook_state(*, db: Session, session_id: str, launch_seq: int) -> FactoryClaudeHookState | None:
    """The launch's hook receipts; None when no hook came since the launch."""
    state = db.get(FactoryClaudeHookState, session_id)
    return state if state is not None and state.launch_seq == launch_seq else None


def _stored_since_launch(*, db: Session, launch: FactoryEventRow, kind: str) -> bool:
    return db.exec(select(FactoryEventRow.seq).where(
        FactoryEventRow.session_id == launch.session_id, FactoryEventRow.seq > launch.seq,
        FactoryEventRow.kind == kind, FactoryEventRow.source == "agent_view",
    ).limit(1)).first() is not None


def _record_hookless_watch(*, session: Session, launch: FactoryEventRow, window: ClaudeHookWindow,
                           policy: ClaudeHookPolicy | None, at: datetime) -> bool:
    record = session.get(FactorySessionRow, launch.session_id)
    reason = policy.cause if policy and policy.cause else "no_hooks"
    if record is None or record.projection.get("watch_cause") == reason:
        return False
    checked = record.projection.get("watch_checked_at")
    if checked and at < datetime.fromisoformat(checked):
        return False
    gap = (max(window.began_at, policy.at), at) if policy and policy.cause else None
    return append_in_transaction(session=session, event=AdapterDegraded(
        user_id=launch.user_id, project_id=launch.project_id, session_id=launch.session_id,
        work_item_id=launch.work_item_id, harness="claude_code", source="agent_view", at=at,
        data=AdapterDegradedData(reason=reason, watch_level="agent_list", gap=gap),
    )).stored


def reconcile_managed_hook_settings(*, session: Session, launch: FactoryEventRow,
                                    changed: set[datetime], received_at: datetime) -> None:
    """Name newly identified coverage gaps. Closed windows never change the current Agents row."""
    windows = session.exec(select(ClaudeHookWindow).where(
        ClaudeHookWindow.session_id == launch.session_id, ClaudeHookWindow.launch_seq == launch.seq,
    ).order_by(ClaudeHookWindow.began_at)).all()
    if not windows:
        return
    current = policy_at(session=session, launch=launch, at=received_at)
    for window in windows:
        if window.ended_at is None:
            _record_hookless_watch(session=session, launch=launch, window=window, policy=current, at=received_at)
    # A delayed export may describe an earlier interval, even after accepted hooks or exit.
    for stamp in sorted(changed):
        policy = policy_at(session=session, launch=launch, at=stamp)
        if policy is None or policy.cause is None:
            continue
        following = session.exec(select(ClaudeHookPolicy.at).where(
            ClaudeHookPolicy.session_id == launch.session_id, ClaudeHookPolicy.launch_seq == launch.seq,
            ClaudeHookPolicy.at > stamp,
        ).order_by(ClaudeHookPolicy.at).limit(1)).first()
        for window in windows:
            if window.ended_at is None and current is not None and policy.at == current.at:
                continue
            start = max(stamp, window.began_at)
            until = min(window.ended_at or received_at, following or received_at)
            if start >= until:
                continue
            append_in_transaction(session=session, event=AdapterDegraded(
                user_id=launch.user_id, project_id=launch.project_id, session_id=launch.session_id,
                work_item_id=launch.work_item_id, harness="claude_code", source="otel", at=until,
                source_event_id=f"managed_hook_gap:{launch.seq}:{window.began_at.isoformat()}:{stamp.isoformat()}:{policy.cause}",
                data=AdapterDegradedData(reason=policy.cause, watch_level="agent_list", historical=True,
                                         gap=(start, until - timedelta(microseconds=1))),
            ))


def _turn_open(*, db: Session, launch: FactoryEventRow, turn_index: int) -> bool:
    """Whether this launch opened the turn and nothing stored its end."""
    assert launch.session_id is not None
    started = recorded_boundary(db, launch.session_id, turn_index, "turn.started", after_seq=launch.seq)
    return started is not None and recorded_stop(db, launch.session_id, turn_index) is None


def _open_waits(*, db: Session, session_id: str) -> list[AskRow]:
    """The session's open asks that hold the agent, oldest first. The sub-issues' card holds nothing, so a dialog on
    the agent's screen while it is open still gets its own card."""
    rows = db.exec(select(AskRow).where(
        AskRow.session_id == session_id, AskRow.state == "open", col(AskRow.kind).in_(WAITING_ASK_KINDS),
        col(AskRow.page_id).is_(None),
    ).order_by(AskRow.opened_at, AskRow.opened_seq, AskRow.ask_id)).all()
    return [row for row in rows if not opened_ahead(kind=row.kind, source=row.source)]


def _reported(wait: AskRow) -> bool:
    """Whether the wait's tool already ran and reported, so its dialog is gone (``claude_permission_asks._settle``)."""
    return wait.hook_match is not None and HookMatch.model_validate(wait.hook_match).reported_tool_id is not None


def hook_ask_shows(wait: AskRow, *, at: datetime) -> bool:
    """Whether an open ask a hook opened can still be its dialog on the agent's screen at ``at``.

    Its tool hasn't reported (``_reported``), and its answer wasn't sent, or was sent within ``ANSWER_GRACE``, before
    Claude Code can have applied it. A sent allow can still show while another hook holds its prompt: for
    ``ALLOW_SETTLE`` after the send, and then only once ``_still_asks`` sent it back to the Terminal."""
    mark = HookMatch.model_validate(wait.hook_match)
    if mark.reported_tool_id is not None:
        return False
    if wait.sent_at is None or mark.terminal_reason == "still_asks" or at - wait.sent_at < ANSWER_GRACE:
        return True
    return wait.decision in ALLOWS and at - wait.sent_at < ALLOW_SETTLE


def _tab_card(wait: AskRow) -> bool:
    """Whether the open wait is a Terminal card that no hook holds and no tool report settles: the list's own, or one
    only Claude Code's reminder of a dialog opened (origin ``permission_prompt``), which a PermissionRequest that takes
    it over gives its own origin. The screen settles it."""
    if wait.source == "agent_view":
        return True
    return wait.source == "hook" and HookMatch.model_validate(wait.hook_match).origin == "permission_prompt"


@dataclass
class _Step:
    """One matched session in one poll."""

    db: Session
    db_uri: str
    tracker: AgentViewTracker
    changes: _Changes
    observed: AgentViewSession
    launch: FactoryEventRow
    #: The session's tab row, on ``launch`` (``_live_launch``).
    tab: FactoryHostedTab
    #: This launch's hook receipts; None when no hook came.
    hook: FactoryClaudeHookState | None
    previous: _Seen | None
    polled_at: datetime
    received_at: datetime

    @property
    def session_id(self) -> str:
        return self.observed.session_id

    @property
    def held_screen(self) -> AgentViewScreen | None:
        """The reading the screen showed on this poll and the one before, or else the one it held before. A screen
        desktop main could not read reads as no dialog, so one failed read changes nothing."""
        previous = self.previous
        if previous is None:
            return None
        return self.observed.screen if previous.screen == self.observed.screen else previous.held_screen

    @property
    def overdue(self) -> bool:
        since = max(self.launch.at, min(self.observed.spawned_at, self.polled_at))
        return self.polled_at - since >= HOOK_TIMEOUT

    def _append(self, *, event: SessionTrustPending | AdapterDegraded | TurnStarted | TurnEnded) -> None:
        if append_in_transaction(session=self.db, event=event).stored:
            self.changes.stored = True

    def _trust_pending(self) -> None:
        """A process kept off the list with no hook since its launch shows its folder-trust prompt, or Claude Code's
        first-run setup when its launch said that setup was unfinished (``SessionLaunchingData.first_run_setup``).
        The launch stores the event once, so a poll after it builds nothing."""
        listed_before = (self.previous is not None and self.previous.listed) or _stored_since_launch(
            db=self.db, launch=self.launch, kind="adapter.degraded",
        )
        if self.hook is not None or listed_before or not self.overdue:
            return
        if _stored_since_launch(db=self.db, launch=self.launch, kind="session.trust_pending"):
            return
        setup = self.launch.data.get("first_run_setup") is True
        data = SessionTrustPendingData(prompt="first_run_setup") if setup else self._workspace_trust()
        self._append(event=SessionTrustPending(
            user_id=self.launch.user_id, project_id=self.launch.project_id, session_id=self.session_id,
            work_item_id=self.launch.work_item_id, harness="claude_code", source="agent_view", at=self.polled_at,
            source_event_id=f"session.trust_pending:{self.launch.seq}", data=data,
        ))

    def _workspace_trust(self) -> SessionTrustPendingData:
        """The folder-trust prompt's data: the first folder this launch's process asks to trust, how many more it asks
        about, and whether the Project's trust question answers any of them, from the folders its spawn record named
        (``claude_trust.wait_folders``) as the question shows them now (``named_wait_folders``). A process whose spawn
        named none names no folder."""
        if not self.tab.trust_folders:
            return SessionTrustPendingData(prompt="workspace_trust")
        folders = named_wait_folders(session=self.db, project_id=self.launch.project_id, folders=wait_folders(self.tab))
        first, *rest = folders
        return SessionTrustPendingData(
            prompt="workspace_trust", trust_folder=first, more_folders=len(rest),
            answerable_any=any(folder.answerable for folder in folders),
        )

    def _listed_turn(self, *, status: AgentViewStatus) -> None:
        """Open the session's turn on busy and end it on idle, while no hook speaks for it. Waiting keeps it open.

        The idle end also ends the tray's drained turn or orphan that no hook confirmed (``tray_phantoms``), as
        ``_escape``'s does, since the list's end places no turn of the writer's hooks."""
        last = last_turn_index(db=self.db, session_id=self.session_id) or 0
        open_turn = _turn_open(db=self.db, launch=self.launch, turn_index=last)
        harness_session_id = self.hook.harness_session_id if self.hook is not None else None
        if status == "busy" and not open_turn:
            self._append(event=TurnStarted(
                user_id=self.launch.user_id, project_id=self.launch.project_id, session_id=self.session_id,
                work_item_id=self.launch.work_item_id, harness="claude_code", harness_session_id=harness_session_id,
                source="agent_view", at=self.polled_at, source_event_id=f"turn.started:{last + 1}",
                data=TurnStartedData(turn_index=last + 1, opened_by="user"),
            ))
        elif status == "idle" and open_turn:
            self._end_turn(turn_index=last, harness_session_id=harness_session_id)
            if end_phantom_turn(session=self.db, launch=self.launch, at=self.polled_at):
                self.changes.stored = True
        elif status == "idle" and (deleted := self._deleted_turn()) is not None:
            # No stored start shows the turn a records delete removed, so the idle row ends it on the row's word.
            self._end_turn(turn_index=deleted, harness_session_id=harness_session_id)

    def _skipped_turns(self) -> None:
        """End each turn of this launch that a later turn followed with no end of its own, as after an Esc and a
        quick prompt."""
        hook = self.hook
        assert hook is not None
        newest = last_turn_index(db=self.db, session_id=self.session_id) or 0
        for turn_index in open_turns_below(self.db, self.session_id, after_seq=self.launch.seq, below=newest):
            self._end_turn(turn_index=turn_index, harness_session_id=hook.harness_session_id)

    def _escape(self) -> None:
        """A second idle row in a row ends a hooked turn whose Stop never came, as after an Esc, which sends none.

        No hook may have come since the first idle row, nor for ``ESC_QUIET``.
        A turn whose start a records delete removed counts as open while the
        agent may still run it (``SessionProjection.in_a_deleted_turn``). The same rows end the tray's
        drained turn or orphan that no hook confirmed (``tray_phantoms``), since the list's end places no turn
        of the writer's hooks."""
        hook = self.hook
        previous = self.previous
        assert hook is not None
        if (previous is not None and previous.status == "idle" and hook.last_received_at <= previous.polled_at
                and self.polled_at - hook.last_received_at >= ESC_QUIET
                and (_turn_open(db=self.db, launch=self.launch, turn_index=hook.turn_index)
                     or self._in_a_deleted_turn())):
            self._end_turn(turn_index=hook.turn_index, harness_session_id=hook.harness_session_id)
            if end_phantom_turn(session=self.db, launch=self.launch, at=self.polled_at):
                self.changes.stored = True

    def _stored_row(self) -> SessionProjection | None:
        stored = self.db.get(FactorySessionRow, self.session_id)
        return SessionProjection.model_validate(stored.projection) if stored is not None else None

    def _in_a_deleted_turn(self) -> bool:
        row = self._stored_row()
        return row is not None and row.in_a_deleted_turn(launch_seq=self.launch.seq)

    def _deleted_turn(self) -> int | None:
        """The index of the turn whose start a records delete removed, while the agent may still run it."""
        row = self._stored_row()
        return row.deleted_turn_index if row is not None else None

    def _end_turn(self, *, turn_index: int, harness_session_id: str | None) -> None:
        self._append(event=TurnEnded(
            user_id=self.launch.user_id, project_id=self.launch.project_id, session_id=self.session_id,
            work_item_id=self.launch.work_item_id, harness="claude_code", harness_session_id=harness_session_id,
            source="agent_view", at=self.polled_at, source_event_id=f"turn.ended:{turn_index}",
            data=TurnEndedData(turn_index=turn_index, reason="unknown"),
        ))

    def _still_asks(self, *, waits: list[AskRow]) -> None:
        """An Inbox allow that left the permission prompt showing sends its ask back to the Terminal, once.

        Claude Code shows the oldest dialog still open and keeps one that
        arrives while another is on screen waiting behind it, so only the
        oldest open wait can be the prompt that shows. An allow of a newer
        wait, which the Inbox answers while the older one shows, leaves the
        prompt showing and stays with the Inbox. Once Claude Code applies the
        oldest wait's allow, its tool runs and the next dialog shows, so while a
        newer wait has no answer sent, the prompt that shows may be that one's,
        and the allow stays with the Inbox too. A hook since the allow, such as
        another tool's request, means the agent moved on. Claude Code's reminder
        of the prompt on screen is a hook too, which can come after a quick
        allow, so a reminder the ask recorded (``reminded_at``) doesn't count as
        one. The ask keeps its answer and its hold: Claude Code applies the
        allow once its other hooks let go, which a held hook makes late, and its
        record then settles the ask as the Inbox's answer. A wait whose tool
        already reported (``reported_tool_id``) has no dialog left, and stays
        open only until Claude Code's record settles it, so it never counts as
        the prompt that shows. An allowed tool that runs and hasn't reported yet
        can't be told from a dialog that still shows, so its wait still counts."""
        on_screen = [wait for wait in waits if not _reported(wait)]
        if not on_screen or any(wait.sent_at is None for wait in on_screen[1:]):
            return
        row = on_screen[0]
        mark = HookMatch.model_validate(row.hook_match) if row.hook_match is not None else None
        if (mark is not None and mark.terminal_reason is None and mark.launch == self.launch.seq and row.source == "hook"
                and row.kind == "permission" and row.sent_at is not None and row.decision in ALLOWS
                and self.polled_at - row.sent_at >= ALLOW_SETTLE
                and (self.hook is None or self.hook.last_received_at <= max(row.sent_at, mark.reminded_at or row.sent_at))):
            row.hook_match = mark.model_copy(update={"terminal_reason": "still_asks"}).model_dump(mode="json")
            return_to_tab_in_transaction(session=self.db, row=row, at=self.polled_at, keep_answer=True)
            self.changes.state_changed = True

    def _moved_on(self, *, waits: list[AskRow], idle: bool) -> None:
        """A row that no longer waits, or waits for something else, answered in the Terminal each Claude Code ask
        that a waiting row showed.

        An ask opened before this sidecar process started had no poll to show it waiting.
        A held Inbox ask closes the same way, and its hook gets no decision: Claude Code's
        list shows a session waiting for as long as its PermissionRequest hook holds the
        dialog, so moving on means the Terminal answered. An Inbox answer stores
        ``sent_at`` under the writer lock before the hook gets it (``AskBroker.answer``),
        so a row that moved on because of that answer is skipped here. A sent allow
        whose prompt kept showing (``_still_asks``) stays open too. A row that works or
        waits for something else says the tool ran, so the Inbox shows the ask as sent
        again until Claude Code's record says whose answer ran. An idle row says only
        that the turn ended, as after an Esc or a No in the Terminal, which runs no tool,
        so that ask waits for the Interrupt or the Stop to settle it (``claude_permission_asks``)."""
        waited = self.previous.waited_asks if self.previous is not None else frozenset()
        for row in waits:
            if row.harness != "claude_code" or row.source not in ("hook", "agent_view"):
                continue
            if _tab_card(row) and self.held_screen is not None:
                # The screen still holds a dialog, which the card stands for whatever the row says.
                continue
            if row.sent_at is not None:
                if (not idle and row.hook_match is not None
                        and HookMatch.model_validate(row.hook_match).terminal_reason == "still_asks"):
                    prompt_gone_in_transaction(session=self.db, row=row, at=self.polled_at, source="agent_view")
                    self.changes.state_changed = True
                continue
            if awaits_draft_pr_call(row=row):
                # An answer at the Terminal's prompt never counts as the user's: the call takes the ask over.
                continue
            if row.ask_id in waited or row.opened_at < self.tracker.started_at:
                finish_in_transaction(
                    session=self.db, row=row, state="answered_in_tab", source="agent_view", at=self.polled_at,
                )
                self.changes.released.append(row.ask_id)
                self.changes.stored = True

    def _on_screen(self, *, wait: AskRow) -> bool:
        """Whether an open wait can be the dialog on the agent's screen now, so no other card opens for it.

        Only Claude Code's own dialogs show there: the list's own card, or an ask a hook opened that can still show
        (``hook_ask_shows``), since Claude Code takes a hook's answer at once. A submitted sign-off, a Cowork tool
        call's card and a Linear card (``shows_linear_prompt``) hold no dialog on this screen."""
        if wait.source == "agent_view":
            return True
        return wait.source == "hook" and hook_ask_shows(wait, at=self.polled_at)

    def _screen_moved(self, *, waits: list[AskRow], waiting: bool) -> list[AskRow]:
        """Close each Terminal card no hook holds (``_tab_card``) as answered in the Terminal once the screen that held
        a dialog holds another one, or none while no waiting row says the agent still waits (``held_screen``). Returns
        the waits still open.

        A screen desktop main could not read shows none too, so one such read leaves the card open, and only a
        reading on two polls in a row closes it."""
        previous = self.previous
        before = previous.held_screen if previous is not None else None
        held = self.held_screen
        if before is None or before == held or (waiting and held is None):
            return waits
        for row in waits:
            if _tab_card(row):
                finish_in_transaction(
                    session=self.db, row=row, state="answered_in_tab", source="agent_view", at=self.polled_at,
                )
                self.changes.released.append(row.ask_id)
                self.changes.stored = True
        return [wait for wait in waits if wait.state == "open"]

    def _name_screens_tool(self, *, waits: list[AskRow]) -> None:
        """Name the tool of the permission dialog the screen showed on this poll and the one before on each Terminal
        card that stands for it with no tool named (``_tab_card``), as one Claude Code's reminder opened, or one a
        waiting row opened before the screen showed the dialog."""
        screen = self.observed.screen
        previous = self.previous
        if (screen is None or screen.dialog != "permission" or not screen.tool or previous is None
                or previous.screen != screen):
            return
        for card in waits:
            if _tab_card(card) and card.summary == "Permission":
                card.summary = one_line_summary(text=f"Permission: {screen.tool}") or card.summary
                self.changes.state_changed = True

    def _open_wait(self, *, waiting_for: str | None, screen: AgentViewScreen | None) -> str | None:
        """Open a Terminal-only ask for a wait no hook reported, named after the tool a permission dialog on screen
        shows. Returns its id when it is open."""
        shown = screen.tool if screen is not None and screen.dialog == "permission" else None
        permission = waiting_for == PERMISSION_PROMPT or (screen is not None and screen.dialog == "permission")
        kind: AskKind = "permission" if permission else "question"
        if kind == "permission":
            summary = (one_line_summary(text=f"Permission: {shown}") if shown else None) or "Permission"
        else:
            summary = one_line_summary(text=waiting_for) or "Question"
        ask = Ask(
            ask_id=str(uuid4()), kind=kind, summary=summary, session_id=self.session_id,
            work_item_id=self.launch.work_item_id, harness="claude_code", opened_at=self.polled_at,
            answerable_in=["tab"],
        )
        admitted, opened = record_opening_in_transaction(
            db=self.db, ask=ask, user_id=self.launch.user_id, project_id=self.launch.project_id, source="agent_view",
            source_event_id=f"ask.opened:{self.launch.seq}:{self.polled_at.isoformat()}", launch_seq=self.launch.seq,
        )
        self.changes.stored |= opened
        return admitted.ask_id if admitted is not None and admitted.state == "open" else None

    def _open_unshown(self, *, waits: list[AskRow], waits_now: bool, waiting_for: str | None) -> str | None:
        """Open the list's card for a wait the row shows (``waits_now``), or for a dialog the screen showed on this poll
        and the one before, when no open ask can be the dialog on screen. Returns the card's id when it opened.

        A process that sent no hook and that the list never showed shows its folder-trust prompt or Claude Code's
        first-run setup, which ``session.trust_pending`` speaks for, so its screen opens nothing. Nor does the screen
        while a Linear write's prompt shows, which its own card stands for."""
        screen = self.observed.screen
        previous = self.previous
        screen_waits = (screen is not None and previous is not None and previous.screen == screen
                        and (self.hook is not None or previous.listed))
        if not (waits_now or screen_waits) or any(self._on_screen(wait=wait) for wait in waits):
            return None
        if shows_linear_prompt(db=self.db, db_uri=self.db_uri, session_id=self.session_id):
            return None
        return self._open_wait(waiting_for=waiting_for, screen=screen)

    def run(self) -> _Seen:
        row = self.observed.row
        previous = self.previous
        waited = previous.waited_asks if previous is not None else frozenset()
        screen = self.observed.screen
        if row is None:
            self._trust_pending()
            waits = self._screen_moved(waits=_open_waits(db=self.db, session_id=self.session_id), waiting=False)
            self._name_screens_tool(waits=waits)
            self._open_unshown(waits=waits, waits_now=False, waiting_for=None)
            return _Seen(
                launch_seq=self.launch.seq, polled_at=self.polled_at, status=None, waiting_for=None, waiting_polls=0,
                listed=previous is not None and previous.listed, waited_asks=waited, screen=screen,
                held_screen=self.held_screen,
            )
        last_hook = self.hook.last_accepted_at if self.hook is not None else None
        hookless = last_hook is None
        # The first hook can trail the first listing by a moment, as right after
        # the trust prompt, so only a second listed poll counts.
        listed_before = previous is not None and previous.status is not None
        window = open_window(session=self.db, session_id=self.session_id)
        policy = policy_at(session=self.db, launch=self.launch, at=self.polled_at)
        # Busy polling during a healthy hook-opened turn is expected. A later lock
        # needs a new piece of work that no turn hook reported before polling takes over.
        missed_work = (
            last_hook is not None and policy is not None and policy.cause is not None and policy.at > last_hook
            and listed_before and previous.polled_at >= policy.at and row.status in {"busy", "waiting"}
            and not _turn_open(db=self.db, launch=self.launch, turn_index=self.hook.turn_index)
        )
        hooks_missing = listed_before and self.overdue and (hookless or window is not None or missed_work)
        # No hook since this sidecar process started: a turn that began while no
        # sidecar listened lost its hooks, so the list speaks for it until the next hook.
        unheard = self.hook is not None and self.hook.last_received_at < self.tracker.started_at and listed_before
        if hooks_missing:
            if window is None:
                window = ClaudeHookWindow(
                    session_id=self.session_id, launch_seq=self.launch.seq,
                    began_at=max(self.launch.at, policy.at) if missed_work else self.launch.at,
                )
                self.db.add(window)
            # The sampled policy decides when this turn was covered. The row shows
            # the effective policy now, including one received while this poll was in flight.
            live_policy = policy_at(session=self.db, launch=self.launch, at=self.received_at)
            self.changes.stored |= _record_hookless_watch(
                session=self.db, launch=self.launch, window=window, policy=live_policy,
                at=max(self.polled_at, live_policy.at) if live_policy else self.polled_at,
            )
        waiting_for = one_line_summary(text=row.waiting_for) if row.status == "waiting" else None
        switched = row.status == "waiting" and previous is not None and previous.status == "waiting" and (
            previous.waiting_for != waiting_for
        )
        waits = _open_waits(db=self.db, session_id=self.session_id)
        if row.status != "waiting" or switched:
            self._moved_on(waits=waits, idle=row.status == "idle")
            waits = [wait for wait in waits if wait.state == "open"]
        if row.status == "waiting" and row.waiting_for == PERMISSION_PROMPT:
            self._still_asks(waits=waits)
        waits = self._screen_moved(waits=waits, waiting=row.status == "waiting")
        self._name_screens_tool(waits=waits)
        if not hookless:
            self._skipped_turns()
        if hooks_missing or unheard:
            self._listed_turn(status=row.status)
        elif not hookless and row.status == "idle":
            self._escape()
        waiting_polls = 0
        if row.status == "waiting":
            # A new wait starts its own count, so a hooked session waits a poll for its hook again.
            waiting_polls = 1 if switched or previous is None else previous.waiting_polls + 1
        # A hook reports its own ask, so a hooked session waits one more poll for it.
        follows_waits = hooks_missing if hookless else waiting_polls >= 2
        opened = self._open_unshown(
            waits=waits, waits_now=row.status == "waiting" and follows_waits,
            waiting_for=row.waiting_for if row.status == "waiting" else None,
        )
        waited = waited & {wait.ask_id for wait in waits}
        if row.status == "waiting":
            waited |= {wait.ask_id for wait in waits if wait.opened_at <= self.polled_at}
            if opened is not None:
                waited |= {opened}
        return _Seen(
            launch_seq=self.launch.seq, polled_at=self.polled_at, status=row.status, waiting_for=waiting_for,
            waiting_polls=waiting_polls, listed=True, waited_asks=frozenset(waited), screen=screen,
            held_screen=self.held_screen,
        )


def _current_turn(*, db: Session, session_id: str) -> AgentViewTurn:
    """The session's turn as its Agents row holds it, which desktop main's Stop binds its key to
    (``SessionProjection.stop_turn_index``)."""
    record = db.get(FactorySessionRow, session_id)
    projection = SessionProjection.model_validate(record.projection) if record is not None else None
    return AgentViewTurn(
        session_id=session_id,
        turn_index=projection.stop_turn_index if projection is not None else None,
        harness_session_id=projection.harness_session_id if projection is not None else None,
    )


def observe_agent_view(*, db_uri: str, poll: AgentViewPoll, now: datetime) -> AgentViewAnswer:
    """Apply one poll in one write, then release closed holds and wake the streams.

    A session that names no live hosted Claude Code tab of its latest launch,
    with the same pid, changes nothing and gets no answer. A poll older than the
    session's last one changes nothing for it. A time ahead of ``now`` counts as now."""
    polled_at = min(poll.polled_at, now)
    tracker = agent_view_tracker(db_uri=db_uri)
    changes = _Changes()
    answers: list[AgentViewTurn] = []
    with writer_lock(db_uri=db_uri):
        seen: dict[str, _Seen] = {}
        with write_transaction(db_uri=db_uri) as db:
            for observed in poll.sessions:
                tab = db.get(FactoryHostedTab, observed.session_id)
                launch = _live_launch(db=db, tab=tab) if tab is not None and tab.harness == "claude_code" else None
                if launch is None or launch.seq != observed.launch_seq or tab.pid != observed.pid:
                    continue
                previous = tracker.seen.get(observed.session_id)
                if previous is not None and previous.launch_seq != launch.seq:
                    previous = None
                if previous is None or polled_at > previous.polled_at:
                    seen[observed.session_id] = _Step(
                        db=db, db_uri=db_uri, tracker=tracker, changes=changes, observed=observed, launch=launch, tab=tab,
                        hook=_hook_state(db=db, session_id=observed.session_id, launch_seq=launch.seq),
                        previous=previous, polled_at=polled_at, received_at=now,
                    ).run()
                if observed.row is not None:
                    answers.append(_current_turn(db=db, session_id=observed.session_id))
        tracker.seen.update(seen)
        newest = max([polled_at, *(entry.polled_at for entry in tracker.seen.values())])
        tracker.seen = {key: entry for key, entry in tracker.seen.items() if newest - entry.polled_at <= SEEN_TTL}
        changes.after_commit(db_uri=db_uri)
    return AgentViewAnswer(sessions=answers)


def open_agent_list_ask_in_transaction(*, db: Session, session_id: str) -> AskRow | None:
    """The session's open card that the agent list opened for a wait no hook reported, which a hook's later report
    of that wait takes over (``claude_permission_asks._agent_list_card``). The list opens one only while no open ask
    can be the dialog on screen (``_Step._on_screen``)."""
    return db.exec(select(AskRow).where(
        AskRow.session_id == session_id, AskRow.source == "agent_view", AskRow.state == "open",
    ).order_by(AskRow.opened_seq).limit(1)).first()


def record_sidecar_restart(*, db_uri: str, now: datetime) -> None:
    """Start following the store, and mark the time no sidecar watched each running hosted tab.

    Each open tab of a latest launch with a pid and no exit gets one
    ``adapter.degraded`` whose gap runs to ``now`` from the last thing the
    sidecar received for it: the newest event it stored after the launch, or
    its last hook, or else the launch. Nothing fills the gap."""
    tracker = AgentViewTracker(started_at=now)
    with _trackers_lock:
        _trackers[db_uri] = tracker
    changes = _Changes()
    with writer_lock(db_uri=db_uri):
        with write_transaction(db_uri=db_uri) as db:
            tabs = db.exec(select(FactoryHostedTab).where(
                col(FactoryHostedTab.harness).in_(("claude_code", "codex_tab")), col(FactoryHostedTab.pid).is_not(None),
                col(FactoryHostedTab.closed_at).is_(None),
            ).order_by(FactoryHostedTab.tab_id)).all()
            for tab in tabs:
                launch = _live_launch(db=db, tab=tab)
                if launch is None:
                    continue
                hook = _hook_state(db=db, session_id=tab.tab_id, launch_seq=launch.seq)
                received = db.exec(select(sa.func.max(FactoryEventRow.received_at)).where(
                    FactoryEventRow.session_id == tab.tab_id, FactoryEventRow.seq > launch.seq,
                )).one()
                since = received or launch.at
                if hook is not None:
                    since = max(since, hook.last_received_at)
                event = AdapterDegraded(
                    user_id=launch.user_id, project_id=launch.project_id, session_id=tab.tab_id,
                    work_item_id=launch.work_item_id, harness=launch.harness, source="sidecar", at=now,
                    source_event_id=f"sidecar_restarted:{tracker.start_id}",
                    data=AdapterDegradedData(
                        reason="sidecar_restarted", watch_level="agent_list" if tab.harness == "claude_code" else "none",
                        gap=(min(since, now), now),
                    ),
                )
                changes.stored |= append_in_transaction(session=db, event=event).stored
        changes.after_commit(db_uri=db_uri)
