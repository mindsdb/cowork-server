"""Bind one Claude tab's native permission dialogs to its Factory asks."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
from abc import abstractmethod
from collections import Counter
from concurrent.futures import Future
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from threading import Event, Lock
from typing import TYPE_CHECKING, Literal, NamedTuple
from urllib.parse import urlsplit
from uuid import uuid4

from pydantic import JsonValue, TypeAdapter, ValidationError
from sqlalchemy import or_
from sqlmodel import Session, col, select

from cowork.coding.redaction import sanitize
from cowork.factory.ask_answers import (
    PermissionAnswer, PlanAnswer, QuestionAnswer, ReachesPeopleAnswer, WindowAnswer, invalid_answer, prepare_opening,
)
from cowork.factory.ask_broker import (
    AGENT_INTERRUPTED, DENIED_BY_ANOTHER_HOOK, AskBroker, AskHold, HoldLost, awaits_draft_pr_call, finish_in_transaction,
    get_ask_broker, prompt_gone_in_transaction, record_opening_in_transaction,
)
from cowork.factory.ask_records import Ask, AskKind, AskQuestion, DraftPr, Grant, HookMatch, TerminalReason
from cowork.factory.claude_agent_view import (
    AskDialog, ScreenSeen, call_files, call_waits_since, hook_ask_shows, hooks_hold_answers, label_can_be,
    moved_past_dialog, note_transcript, open_agent_list_ask_in_transaction, screen_seen,
)
from cowork.factory.claude_hook_decisions import (
    DIALOG_TOOLS, QUESTION_TOOL, GoMode, HookAnswer, StopAnswer, ask_questions, plan_decision, plan_text, question_decision,
    question_display, question_fits, restart_stop,
)
from cowork.factory.claude_permission_choices import OfferedChoice, hook_decision, offered_choices
from cowork.factory.claude_permission_grants import permission_grant
from cowork.factory.claude_transcript import (
    TranscriptCalls, TranscriptUnreadable, read_transcript_calls, subagent_transcript, transcript_conversation,
)
from cowork.factory.contract import (
    CLAUDE_CODE_INBOX_ANSWERS_VERSION, DIALOG_PROMPT_GRACE_SECONDS, AgentViewScreen, PermissionModeFlag, parse_release,
)
from cowork.factory.dialect import json_seq
from cowork.factory.draft_prs import DRAFT_PR_HOOK_TOOL, ask_summary, hook_draft_pr
from cowork.factory.draft_prs import hook_decision as draft_pr_hook_decision
from cowork.factory.go_records import GoPick, launch_go, recorded_pick
from cowork.factory.hook_inputs import (
    ClaudeHook, Elicitation, Interrupt, Notification, PermissionRequest, PostToolUse, PostToolUseFailure,
    SessionEnd, Stop, StopFailure, SubagentStop, ToolHook, UserPromptSubmit, tool_key,
)
from cowork.factory.models import AskRow, ClaudeHookReceipt, FactoryEventRow, FactoryHostedTab
from cowork.factory.library_contracts import one_line_summary
from cowork.factory.linear_permission_hooks import LINEAR_HOOK_TOOLS, LinearHookWait, shows_linear_prompt
from cowork.factory.notifier import notifier_for
from cowork.factory.plan_estimates import plan_estimate_text
from cowork.factory.plan_picks import plan_go_held
from cowork.factory.work_item_contracts import NO_CODE_AGENTS, WRITERS, FlowAgent
from cowork.factory.work_items import WorkItemNotFound, get_work_item_in_transaction
from cowork.factory.worktree_edit_rules import (
    NO_EDIT_RULES, WorktreeEditRules, auto_mode_edit_asks, worktree_edit_rules, writer_worktrees,
)
from cowork.factory.worktrees import session_folder_rows
from cowork.factory.write_path import read_transaction

if TYPE_CHECKING:
    from sqlmodel.sql.expression import SelectOfScalar

    from cowork.factory.hooks import ReceivedHook

logger = logging.getLogger(__name__)

_ELICITATION_NOTICES = {"elicitation_dialog", "elicitation_url_dialog"}
# A teammate that runs in its own pane opens its permission dialog in the
# lead's tab with this notification. No PermissionRequest of the tab's own
# describes it, so its ask stays apart. A teammate that runs in the lead's
# process sends a PermissionRequest that names its agent and carries the
# lead's prompt ID.
_WORKER_NOTICE = "worker_permission_prompt"
_DIALOG_NOTIFICATIONS = {"permission_prompt", _WORKER_NOTICE, *_ELICITATION_NOTICES}
_ELICITATION_ORIGINS = {"Elicitation", *_ELICITATION_NOTICES}
# Claude Code's idle reminder, which it sends only while no dialog is on screen.
_IDLE_NOTICE = "idle_prompt"
_PROMPT_GRACE = timedelta(seconds=DIALOG_PROMPT_GRACE_SECONDS)
_PERMISSION_FLAG = TypeAdapter(PermissionModeFlag)
# How long before Claude Code's ``permission_prompt`` reminder its dialog surely shows: Claude Code 2.1.355 sends the
# reminder about 6 s after the dialog opens (fixtures/claude_2_1_355), so a screen reading a poll took within this
# time before the reminder's shim started is of the reminder's dialog.
_REMINDED_DIALOG_READ = timedelta(seconds=5)
# How long after the first read that follows a view over a dialog (``ScreenSeen.uncovered_at``) the reminder Claude Code
# plausibly sends again for that dialog can come: the dialog drew again by that read, and Claude Code 2.1.355 sends a
# dialog's reminder 6.0 s after it draws (6.0 +/- 0.01 s in fixtures/claude_2_1_355), with half a second for the read's
# own lag. A reminder after it is of a dialog that drew after that read.
_RESENT_REMINDER_WITHIN = timedelta(seconds=6.5)


def switch_asks(*, hook: ReceivedHook) -> tuple[str, ...] | None:
    """The ask rules "Switch to auto mode" adds from ``hook``'s card (``worktree_edit_rules.auto_mode_edit_asks``), on
    the folders the agent's spawn named and the session's own, which hold one ``repository_add`` gave it since.

    None for any request but Bash's, whose prompt alone offers the switch, and until the agent's process registers its
    tab: with no row, or an earlier launch's, its folders aren't known, so the card leaves the choice out. It runs
    before the writer, since it reads each folder's real path from the disk."""
    scope = hook.capability.scope
    if scope is None or not isinstance(hook.payload, PermissionRequest) or hook.payload.tool_name != "Bash":
        return None
    session_id = hook.capability.session_id
    with read_transaction(db_uri=scope.db_uri) as db:
        tab = db.get(FactoryHostedTab, session_id)
        if tab is None or tab.launch_seq != scope.launch_seq:
            return None
        rows = session_folder_rows(session=db, owner=scope.user_id, session_id=session_id)
        folders = [tab.cwd, *tab.extra_dirs, *(row.path for row in rows)]
        in_place = tab.worktree is None
    return auto_mode_edit_asks(folders=folders, in_place=in_place)


class ClaudePermissions:
    """One socket's observer. A sent answer stays indexed until the broker releases its hold.

    While it does, every hook of its conversation reaches ``_settle``, which reads the
    transcript again until Claude Code has written which answer it applied."""

    def __init__(self, db_uri: str):
        self.db_uri = db_uri
        #: The asks whose answer was sent and whose hold the broker hasn't released, per conversation.
        #: A subagent's asks share the main thread's conversation, so several can wait at once.
        self._sent: dict[tuple[int, str], set[str]] = {}
        self._lock = Lock()

    def sent_answer(self, key: tuple[int, str], ask_id: str) -> None:
        with self._lock:
            self._sent.setdefault(key, set()).add(ask_id)

    def clear_sent(self, key: tuple[int, str], ask_id: str) -> None:
        with self._lock:
            waiting = self._sent.get(key)
            if waiting is not None:
                waiting.discard(ask_id)
                if not waiting:
                    del self._sent[key]

    def observe(
        self, db: Session, hook: ReceivedHook, launch: FactoryEventRow, changes: PermissionChanges,
        *, exact_prompt_only: bool = False,
    ) -> None:
        scope = hook.capability.scope
        # The coordinator joins no work item, and its dialogs open asks as any agent's do, with no work item.
        if (scope is None or scope.db_uri != self.db_uri or scope.launch_seq != launch.seq
                or (launch.user_id, launch.project_id, launch.harness, launch.work_item_id) != (
                    scope.user_id, scope.project_id, scope.harness, scope.work_item_id)):
            reason = "scope_mismatch"
        elif not (scope.work_item_id or scope.flow_agent == "coordinator"):
            reason = "no_work_item"
        else:
            reason = None
        if reason is not None:
            if opens_dialog(hook.payload):
                logger.warning("A Claude Code dialog opened no ask", extra={
                    "event": "claude_dialog_dropped", "session_id": hook.capability.session_id,
                    "hook_event_name": hook.payload.hook_event_name, "reason": reason,
                })
            return
        if hook.payload.agent_id is None:
            note_transcript(db_uri=self.db_uri, session_id=hook.capability.session_id, launch_seq=launch.seq,
                            path=hook.payload.transcript_path)
        if not _changes_asks(hook.payload):
            with self._lock:
                if (launch.seq, hook.payload.session_id) not in self._sent:
                    return
        _observe_hook(db, self, hook, launch, changes, exact_prompt_only=exact_prompt_only)


@dataclass
class PermissionChanges:
    closed: list[str] = field(default_factory=list)
    opened: bool = False
    enriched: bool = False
    #: An open ask changed where it is answered, as when the prompt an Inbox allow left showing is gone.
    state_changed: bool = False
    wait: HookWait | LinearHookWait | None = None
    #: The hook's answer when it needs no ask.
    settled: SettledHook | None = None

    def after_commit(self, db_uri: str, *, observed: bool) -> None:
        """Publish only changes that survived the transaction, under the writer lock."""
        if self.closed:
            get_ask_broker(db_uri=db_uri).release_closed(ask_ids=self.closed)
        if isinstance(self.wait, HookWait):
            self.wait.broker.attach_hold(self.wait.ask_id, self.wait)
        if self.enriched or self.state_changed:
            notifier_for(db_uri=db_uri).publish_state_change()
        elif observed or self.opened or self.closed:
            notifier_for(db_uri=db_uri).publish()


def inbox_answers(harness_version: str | None) -> bool:
    """Whether the Inbox answers this Claude Code release's permission asks.

    The desktop records the bare release, such as "2.1.337". A missing or other
    reading keeps the ask in the terminal."""
    release, floor = parse_release(harness_version), parse_release(CLAUDE_CODE_INBOX_ANSWERS_VERSION)
    return release is not None and floor is not None and release >= floor


def opens_dialog(payload: ClaudeHook) -> bool:
    """Whether the hook reports a dialog that opens an ask: a PermissionRequest, an Elicitation, or Claude Code's
    reminder of a dialog on screen."""
    if isinstance(payload, Notification):
        return payload.notification_type in _DIALOG_NOTIFICATIONS
    return isinstance(payload, (PermissionRequest, Elicitation))


def _changes_asks(payload: ClaudeHook) -> bool:
    if isinstance(payload, Notification):
        return payload.notification_type in {*_DIALOG_NOTIFICATIONS, "elicitation_response", _IDLE_NOTICE}
    return isinstance(payload, (
        PermissionRequest, Elicitation, PostToolUse, PostToolUseFailure, Stop, StopFailure, Interrupt, SubagentStop,
        SessionEnd, UserPromptSubmit,
    ))


class HookWait(AskHold):
    """One held PermissionRequest. The broker delivers or releases on a worker. Only the original HTTP call
    awaits this future."""

    def __init__(self, broker: AskBroker, ask_id: str, observer: ClaudePermissions, key: tuple[int, str]):
        self.observer = observer
        self.key = key
        self.broker = broker
        self.ask_id = ask_id
        self.released = Event()
        #: The hook's answer, or None, which leaves the dialog to the terminal (``cowork.factory.hooks``).
        self.response: Future[HookAnswer | None] = Future()

    @abstractmethod
    def _decide(self, answer: WindowAnswer) -> HookAnswer | None:
        """The hook's answer for ``answer``, or None to leave the dialog to the terminal. Raises ``HoldLost``
        for an answer this hold can't send."""

    def deliver(self, *, answer: WindowAnswer) -> None:
        if self.response.done():
            raise HoldLost
        decided = self._decide(answer)
        self.observer.sent_answer(self.key, self.ask_id)
        self.response.set_result(decided)

    def release(self) -> None:
        self.observer.clear_sent(self.key, self.ask_id)
        self.released.set()
        if not self.response.done():
            self.response.set_result(None)

    async def wait(self) -> HookAnswer | None:
        decision = await asyncio.shield(asyncio.wrap_future(self.response))
        return None if self.released.is_set() else decision

    async def disconnect(self) -> None:
        await asyncio.to_thread(self.broker.release, ask_id=self.ask_id, hold=self)


class SettledHook:
    """A hook that Cowork answers at once, with no ask for the user: a PermissionRequest's decision, or the stop a
    held plan approval's PostToolUse gets (``_restart_stop``)."""

    def __init__(self, *, answer: HookAnswer | StopAnswer) -> None:
        self.answer = answer

    async def wait(self) -> HookAnswer | StopAnswer:
        return self.answer

    async def disconnect(self) -> None:
        """Nothing is held, so there is nothing to release."""


#: What the hook's HTTP call waits on for the JSON it prints.
HookReply = HookWait | LinearHookWait | SettledHook


class PermissionWait(HookWait):
    """A tool's permission dialog, answered with Allow once, Deny or a choice its card offered."""

    def __init__(self, broker: AskBroker, ask_id: str, offered: list[OfferedChoice], *, from_subagent: bool,
                 observer: ClaudePermissions, key: tuple[int, str]):
        super().__init__(broker, ask_id, observer, key)
        self.offered = offered
        self.from_subagent = from_subagent

    def _decide(self, answer: WindowAnswer) -> HookAnswer | None:
        if not isinstance(answer, PermissionAnswer):
            raise HoldLost
        return hook_decision(answer=answer, offered=self.offered, from_subagent=self.from_subagent)


class DraftPrWait(HookWait):
    """A draft PR ask's held hook: Allow once lets the call reach ``pr_create_draft``, which reads the same answer
    and pushes, and Deny names ``ask_denied`` to the agent."""

    def _decide(self, answer: WindowAnswer) -> HookAnswer:
        if not isinstance(answer, ReachesPeopleAnswer):
            raise HoldLost
        return draft_pr_hook_decision(answer=answer)


class QuestionWait(HookWait):
    """An AskUserQuestion dialog: the allow carries the original input with the answers."""

    def __init__(self, broker: AskBroker, ask_id: str, tool_input: dict[str, JsonValue],
                 observer: ClaudePermissions, key: tuple[int, str]):
        super().__init__(broker, ask_id, observer, key)
        self.tool_input = tool_input

    def check(self, *, answer: WindowAnswer) -> None:
        """Refuse, before the broker reserves it, an answer that doesn't fit the questions the hook showed."""
        if not isinstance(answer, QuestionAnswer) or not question_fits(tool_input=self.tool_input, answer=answer):
            raise invalid_answer()

    def _decide(self, answer: WindowAnswer) -> HookAnswer:
        if not isinstance(answer, QuestionAnswer):
            raise HoldLost
        # ``check`` refused any answer that doesn't fit before the broker reserved this one.
        return question_decision(tool_input=self.tool_input, answer=answer)


class PlanApproval(NamedTuple):
    """What Approve plan sends an agent (``plan_approval``)."""

    #: The mode the agent goes on in (``go_mode``).
    go_mode: GoMode
    #: The worktree rules the user's approval adds (``approval_edit_rules``).
    edit_rules: WorktreeEditRules
    #: Whether the agent's go picked auto mode and the approval sends it on in another mode (``_left_auto``).
    left_auto: bool


class PlanWait(HookWait):
    """An ExitPlanMode dialog: Approve plan ends plan mode in ``plan_approval``'s mode and, from the user, adds its
    rules. Keep planning denies with the person's input.

    The mode and the rules are read once per answer, as the answer arrives, so a switch of the work item's Mode
    while the card is open reaches the approval. The broker asks ``records_plan_approval`` inside the answer's
    write and then delivers the same answer, and both use that one read."""

    def __init__(self, broker: AskBroker, ask_id: str, tool_input: dict[str, JsonValue], observer: ClaudePermissions,
                 key: tuple[int, str], *, session_id: str, flow_agent: FlowAgent, from_subagent: bool):
        super().__init__(broker, ask_id, observer, key)
        self.tool_input = tool_input
        self.session_id = session_id
        self.flow_agent = flow_agent
        self.from_subagent = from_subagent
        #: The answer the last read served, and what it read.
        self._read: tuple[PlanAnswer, PlanApproval] | None = None

    def _approval(self, answer: PlanAnswer) -> PlanApproval:
        if self._read is None or self._read[0] is not answer:
            with read_transaction(db_uri=self.observer.db_uri) as db:
                read = plan_approval(db=db, session_id=self.session_id, flow_agent=self.flow_agent,
                                     from_subagent=self.from_subagent)
            self._read = (answer, read)
        return self._read[1]

    def records_plan_approval(self, *, answer: WindowAnswer) -> bool:
        """The user's approval that adds the writer's worktree rules, or that sends an agent whose go picked auto
        mode on in another mode, which a relaunch keeps (``relaunch``). Auto's approval grants nothing, so it records
        nothing."""
        if not (isinstance(answer, PlanAnswer) and answer.decision == "plan_accepted" and not answer.by_auto):
            return False
        approval = self._approval(answer)
        return bool(approval.edit_rules.allow) or approval.left_auto

    def _decide(self, answer: WindowAnswer) -> HookAnswer:
        if not isinstance(answer, PlanAnswer):
            raise HoldLost
        approval = self._approval(answer)
        return plan_decision(tool_input=self.tool_input, answer=answer, go_mode=approval.go_mode,
                             edit_rules=approval.edit_rules)


def _started(tab: FactoryHostedTab | None) -> PermissionModeFlag | None:
    """The flag the go passed, or with none the user's own setting, as the agent's first hook reported it. A mode
    this build doesn't know reads as None."""
    started = (tab.permission_pick or tab.start_permission_mode) if tab is not None else None
    if started is None:
        return None
    try:
        return _PERMISSION_FLAG.validate_python(started)
    except ValidationError:
        return None


def _launch_pick(*, db: Session, session_id: str) -> GoPick | None:
    """The pick of the go that launched the session, which every relaunch of it keeps (``go_records.launch_go``)."""
    return recorded_pick(go=launch_go(session=db, session_id=session_id))


def _keeps_auto(*, db: Session, tab: FactoryHostedTab | None) -> bool:
    """Whether Approve plan sends the agent back to auto mode: it started there, as its first hook reported, and its
    work item holds Auto as the answer arrives, after any switch on its page, or it has no work item. A settings
    file that turns auto mode off starts an agent the go picked ``auto`` for in ``default``, and its first hook
    reports that, so it doesn't keep auto."""
    if tab is None or _started(tab) != "auto" or tab.start_permission_mode not in (None, "auto"):
        return False
    if tab.work_item_id is None:
        return True
    try:
        item = get_work_item_in_transaction(session=db, owner_user_id=tab.user_id, work_item_id=tab.work_item_id)
    except WorkItemNotFound:
        return True
    return item.mode == "auto"


def _left_auto(*, db: Session, tab: FactoryHostedTab, pick: GoPick) -> bool:
    """Whether the go picked auto mode for the agent and Approve plan doesn't keep it there (``_keeps_auto``): its
    work item is in Manual as the answer arrives, auto mode never turned on, or a relaunch after such an approval
    started the agent in ``default`` (``relaunch``). It goes on as a Manual agent does."""
    return pick.permission_mode == "auto" and not _keeps_auto(db=db, tab=tab)


def go_mode(*, db: Session, session_id: str, flow_agent: FlowAgent) -> GoMode:
    """The mode Approve plan sets. An agent that started in ``auto`` goes back to it, as a work item in Auto starts
    each Claude Code agent (``first_start.claude_permission``), so the work item's mode holds past the plan. Once its
    work item is in Manual again, from the switch on the work item's page, it goes on as a Manual agent does, since
    the approval is where Claude Code takes a new mode. An agent whose settings turned auto mode off started in
    ``default`` whatever the go picked, and goes on as a Manual agent does. Any other agent that writes no code goes
    on in ``default``, where each edit and command still asks. A writer, or a
    sub-session, which starts in ``acceptEdits`` only when it may change files, goes on in the mode it started in,
    when that was ``acceptEdits``: ``plan`` would keep it planning, Claude Code ignores ``bypassPermissions`` unless the launch allowed it, and an unknown mode reads as ``default``. A go that
    picked Ask in the Inbox, as Manual's does, starts the agent with ``--permission-mode default`` (``GoPick``),
    which the tab keeps as its ``permission_pick`` at the first spawn and at each relaunch
    (``hosted_tabs.record_spawned``), so that agent goes on in ``default``."""
    tab = db.get(FactoryHostedTab, session_id)
    started = _started(tab)
    if _keeps_auto(db=db, tab=tab):
        return "auto"
    if flow_agent in NO_CODE_AGENTS:
        return "default"
    return "acceptEdits" if started == "acceptEdits" else "default"


def approval_edit_rules(*, db: Session, session_id: str, flow_agent: FlowAgent) -> WorktreeEditRules:
    """The rules the user's approval of this agent's plan adds: a Claude Code writer's worktree rules when its go
    picked Ask in the Inbox, as Manual's does, or when its go picked auto mode and the approval doesn't keep it there
    (``_left_auto``), so it goes on as a Manual writer does. Any other agent gets none and keeps asking for each edit as before."""
    tab = db.get(FactoryHostedTab, session_id)
    if flow_agent not in WRITERS or tab is None or tab.harness != "claude_code":
        return NO_EDIT_RULES
    pick = _launch_pick(db=db, session_id=session_id)
    if pick is None or not (pick.ask_first or _left_auto(db=db, tab=tab, pick=pick)):
        return NO_EDIT_RULES
    return worktree_edit_rules(folders=writer_worktrees(tab=tab))


def plan_approval(*, db: Session, session_id: str, flow_agent: FlowAgent, from_subagent: bool) -> PlanApproval:
    """What Approve plan sends the agent as the answer arrives: the mode it goes on in (``go_mode``), the worktree
    rules the user's approval adds (``approval_edit_rules``), and whether the go picked auto mode and the approval
    sends the agent on in another mode (``_left_auto``). A subagent's plan grants no rule, since the rules would
    reach the whole session; its approval still sets the session's mode. The approval's record on the tab, which a
    relaunch reads (``relaunch``), comes from the same read (``PlanWait``)."""
    tab = db.get(FactoryHostedTab, session_id)
    pick = _launch_pick(db=db, session_id=session_id)
    return PlanApproval(
        go_mode=go_mode(db=db, session_id=session_id, flow_agent=flow_agent),
        edit_rules=NO_EDIT_RULES if from_subagent else approval_edit_rules(
            db=db, session_id=session_id, flow_agent=flow_agent,
        ),
        left_auto=tab is not None and pick is not None and _left_auto(db=db, tab=tab, pick=pick),
    )


def id_digest(value: str | None) -> str | None:
    """The SHA-256 of a harness's id, as a hook mark keeps it, or None for no id."""
    return hashlib.sha256(value.encode("utf-8", "surrogatepass")).hexdigest() if value is not None else None


def _input_key(payload: ToolHook) -> str:
    return tool_key(payload.tool_name, payload.tool_input)


def _elicitation_summary(payload: Elicitation) -> str:
    details = []
    if payload.mode:
        details.append(payload.mode)
    if payload.url:
        try:
            host = urlsplit(payload.url).hostname
        except ValueError:
            host = None
        if host:
            details.append(host)
    properties = (payload.requested_schema or {}).get("properties")
    if isinstance(properties, dict):
        details.extend(field["title"] for field in properties.values()
                       if isinstance(field, dict) and isinstance(field.get("title"), str))
    return " · ".join([payload.mcp_server_name, *details])


def _dialog_match(row: AskRow, payload: ClaudeHook) -> bool:
    mark = row.hook_match
    prompt = id_digest(payload.prompt_id)
    if prompt is not None and mark["prompt"] is not None and prompt != mark["prompt"]:
        return False
    form = id_digest(getattr(payload, "elicitation_id", None))
    return form is None or mark.get("form") is None or form == mark["form"]


def _response_target(rows: list[AskRow], payload: Notification) -> AskRow | None:
    forms = [row for row in rows if row.hook_match["origin"] in _ELICITATION_ORIGINS]
    form_id, prompt = id_digest(payload.elicitation_id), id_digest(payload.prompt_id)
    if form_id is not None:
        exact = [row for row in forms if row.hook_match.get("form") == form_id]
        if exact:
            compatible = [row for row in exact if prompt is None or row.hook_match["prompt"] in (None, prompt)]
            return compatible[0] if len(compatible) == 1 else None
        # Some openings omit the form ID which appears on the response.
        # A known prompt can identify one such opening, never a conflicting form.
        if prompt is None:
            return None
        forms = [row for row in forms if row.hook_match.get("form") is None]
    if prompt is not None:
        forms = [row for row in forms if row.hook_match["prompt"] == prompt]
    return forms[0] if len(forms) == 1 else None


def _placeholder(rows: list[AskRow], payload: PermissionRequest | Elicitation, screen: ScreenSeen | None) -> AskRow | None:
    """The card Claude Code's reminder opened for the hook's dialog, which the hook's ask takes over. A reminder card
    the tab's screen shows to be another dialog (``_screen_rules_out``) stays as it is."""
    origins = _ELICITATION_NOTICES if isinstance(payload, Elicitation) else {"permission_prompt"}
    candidates = [row for row in rows if row.hook_match["origin"] in origins and _dialog_match(row, payload)
                  and not _screen_rules_out(card=row, payload=payload, screen=screen)]
    return candidates[0] if len(candidates) == 1 else None


def _screen_rules_out(*, card: AskRow, payload: PermissionRequest | Elicitation, screen: ScreenSeen | None) -> bool:
    """Whether the newest reading a poll took of the tab's screen once ``card`` opened names a tool the hook's dialog
    clearly can't be (``AskDialog.ruled_out``), so the card stands for another dialog than the hook's, as for the
    writer's dialog that a subagent's request waits behind. Only a reading taken once the card opened speaks for it
    (``ScreenSeen.since``)."""
    return screen is not None and _hook_dialog(payload).ruled_out(screen.since(card.opened_at))


def _agent_list_card(
    *, db: Session, session_id: str, payload: ClaudeHook, began: datetime, changes: PermissionChanges,
    screen: ScreenSeen | None,
) -> AskRow | None:
    """The agent list's open card that this hook's ask takes over, when the list showed the hook's wait first.

    A PermissionRequest or an Elicitation fires as its dialog opens, so the list's card for that dialog opened
    after the hook's shim started (``began``), or the hook's shim started late. A card that opened before then takes
    the hook over too while the tab's screen showed a dialog the hook's can be since the card opened
    (``ScreenSeen.shows``), as when the screen opened the card before a slow shim started. Any other card that opened
    before then showed an earlier wait that no hook reported, such as a sandbox network prompt, and Claude Code has
    moved on from it. That card closes as answered in the Terminal, and the hook opens its own ask, whose transcript
    match and wait count from its own opening. A notification reminds the user of a dialog about 6 s after it
    opens, so the list's card for that dialog can come first. A card the tab's screen shows to be another dialog
    (``_screen_rules_out``) stays open for that dialog, and the hook opens its own ask."""
    card = open_agent_list_ask_in_transaction(db=db, session_id=session_id)
    if card is None or not isinstance(payload, (PermissionRequest, Elicitation)):
        return card
    if _screen_rules_out(card=card, payload=payload, screen=screen):
        return None
    if card.opened_at > began:
        return card
    if screen is not None and screen.shows(_hook_dialog(payload), since=card.opened_at):
        return card
    finish_in_transaction(session=db, row=card, state="answered_in_tab", source="hook", at=began)
    changes.closed.append(card.ask_id)
    return None


def _hook_dialog(payload: PermissionRequest | Elicitation) -> AskDialog:
    """The dialog the hook reports, as the tab's screen can show it (``AskDialog``)."""
    if isinstance(payload, Elicitation):
        return AskDialog(tool=None, unreadable=True)
    return AskDialog(tool=payload.tool_name, unreadable=payload.tool_name in DIALOG_TOOLS)


def _close_earlier_plans(*, db: Session, rows: list[AskRow], at: datetime) -> list[str]:
    """Close the main thread's open plans that no answer was sent to, as answered in the Terminal, before its next
    plan opens an ask. Claude Code shows one plan dialog at a time, so an earlier one is gone, as after the
    Terminal's "Tell Claude what to change", which sends no hook. A plan whose answer was sent settles on Claude
    Code's record of which answer it applied (``_settle``), and a subagent's or a teammate's plan stays open."""
    closed: list[str] = []
    for row in rows:
        if row.state == "open" and row.kind == "plan_review" and row.sent_at is None and _writers_own(row):
            finish_in_transaction(session=db, row=row, state="answered_in_tab", source="hook", at=at)
            closed.append(row.ask_id)
    return closed


def _writers_own(row: AskRow) -> bool:
    """Whether the writer's own turn opened the dialog. A teammate's or a
    subagent's dialog comes with a ``worker_permission_prompt`` notification
    or with a hook that names its agent."""
    mark = HookMatch.model_validate(row.hook_match)
    return mark.origin != _WORKER_NOTICE and not mark.agent


def _owners(row: AskRow, payload: ClaudeHook) -> bool:
    """Whether ``payload`` is a hook of the agent whose dialog ``row`` is:
    the writer's own for a hook that names no agent, and otherwise the
    subagent's or the in-process teammate's that it names."""
    if payload.agent_id is None:
        return _writers_own(row)
    return HookMatch.model_validate(row.hook_match).agent_id == id_digest(payload.agent_id)


def _question(row: AskRow) -> bool:
    """Whether ``row`` is an AskUserQuestion or ExitPlanMode dialog, whose
    PermissionRequest comes about 2.6 s before Claude Code 2.1.337 draws it,
    so a prompt the user submits in that time comes before the dialog."""
    return row.hook_match["origin"] == "PermissionRequest" and row.kind in ("question", "plan_review")


def _ends_with_turn(row: AskRow, payload: Stop | StopFailure | Interrupt | SubagentStop) -> bool:
    """Whether the end of ``payload``'s turn takes ``row``'s dialog with it.
    An in-process teammate's PermissionRequest carries the lead's prompt ID,
    and its dialog stays on screen while the lead's turns end, so only the
    teammate's own hooks close it."""
    if not _owners(row, payload):
        return False
    return payload.agent_id is not None or payload.prompt_id is None or row.hook_match["prompt"] in (
        None, id_digest(payload.prompt_id),
    )


def _interrupted(row: AskRow) -> None:
    """Mark ``row``'s dialog as one the user's Esc or Ctrl+C rejected or
    whose turn it stopped, so no key in the tab answered it."""
    row.hook_match = HookMatch.model_validate(row.hook_match).model_copy(
        update={"interrupted": True},
    ).model_dump(mode="json")


def _interrupt_list_closed(db: Session, owned: SelectOfScalar[AskRow], payload: Interrupt) -> None:
    """Mark the dialogs of the Interrupt's turn that the agent list closed
    in the tab as ones no key answered. The list reads a row that stopped
    waiting as an answer and can't tell it from the user's Esc, whose
    Interrupt can land after the list's next poll. A dialog the user did
    answer with a key then reads as interrupted, which only makes the tray
    read a lone digit typed after it as a draft (``tray``)."""
    rows = db.exec(owned.where(AskRow.state == "answered_in_tab", AskRow.answered_in == "tab")).all()
    for row in rows:
        if HookMatch.model_validate(row.hook_match).interrupted or not _ends_with_turn(row, payload):
            continue
        closed_by_list = db.exec(select(FactoryEventRow.seq).where(
            FactoryEventRow.kind == "ask.answered", FactoryEventRow.source == "agent_view",
            FactoryEventRow.session_id == row.session_id, col(FactoryEventRow.data)["ask_id"].as_string() == row.ask_id,
        ).limit(1)).first()
        if closed_by_list is not None:
            _interrupted(row)
            db.add(row)


Verdict = Literal["applied", "terminal", "pending", "unknown"]


def _sent_behavior(row: AskRow) -> Literal["allow", "deny"] | None:
    """What the hold sent Claude Code for the window's answer, or None before an answer was sent. A question's
    answer is always an allow, whether it picked options or typed text. Keep planning is a deny. An approval is an
    allow, also one whose rows restart the agent (``plan_picks.plan_go_held``)."""
    if row.sent_at is None:
        return None
    if row.kind == "question":
        return "allow"
    if row.decision is None:
        return None
    return "deny" if row.decision in ("deny", "send_back") else "allow"


def _restarts(row: AskRow, mark: HookMatch) -> bool:
    """Whether ``row`` is the writer's own plan whose approval changed its Effort or Ultracode row, so the call's
    PostToolUse stops the agent for the window's start again (``plan_picks.hold_plan_go_in_transaction``)."""
    return plan_go_held(row=row) and mark.held_restart is not None and not mark.agent


def _restart_stop(
    *, rows: list[AskRow], closed: list[str], payload: PostToolUse, flow_agent: FlowAgent,
) -> SettledHook | None:
    """The stop that answers ``payload``, the PostToolUse of a held plan approval's own ExitPlanMode call, or None
    for every other report, which gets today's empty answer. Only the ask this report just closed as answered
    (``_settle``) takes it, so a replayed report, which its receipt drops, or another call's report stops nothing."""
    if payload.tool_name != "ExitPlanMode":
        return None
    report = id_digest(payload.tool_use_id)
    for row in rows:
        mark = HookMatch.model_validate(row.hook_match)
        if (row.ask_id in closed and row.state == "answered" and mark.reported_tool_id == report
                and _restarts(row, mark)):
            assert mark.held_restart is not None
            return SettledHook(answer=restart_stop(flow_agent=flow_agent, restart=mark.held_restart))
    return None


class _Transcript:
    """The hook's transcript, and the file of the subagent that sent the hook, each read at most once per hook and
    only when a sent ask needs it."""

    def __init__(self, path: str | None, *, agent: str | None = None):
        self.path = path
        #: The subagent that sent the hook, whose own file holds its calls.
        self.agent = agent
        self._read: dict[str, TranscriptCalls | None | TranscriptUnreadable] = {}

    def calls(self, conversation: str | None, *, agent: str | None = None) -> TranscriptCalls | None:
        """The conversation's calls, or a subagent's by its digest, or None when the hook names no transcript of
        them: a subagent's file is found only from its own hook's ``agent_id``.

        Raises ``TranscriptUnreadable`` when the file exists but can't be read now."""
        named = transcript_conversation(self.path)
        if self.path is None or named is None or id_digest(named) != conversation:
            return None
        path = self.path
        if agent is not None:
            if self.agent is None or id_digest(self.agent) != agent:
                return None
            path = subagent_transcript(self.path, self.agent)
            if path is None:
                return None
        if path not in self._read:
            try:
                self._read[path] = read_transcript_calls(path, subagent=agent is not None)
            except TranscriptUnreadable as error:
                # The error's text names the file, whose folder holds the user's working directory.
                logger.warning("Claude Code's transcript could not be read now: %s", error.reason)
                self._read[path] = error
        read = self._read[path]
        if isinstance(read, TranscriptUnreadable):
            raise read
        return read


def _stopped_by_sent_deny(row: AskRow, mark: HookMatch, payload: ClaudeHook) -> bool:
    """Whether ``payload`` is the Interrupt that the window's own Deny caused. A Deny with no note stops the agent
    (``claude_permission_choices.hook_decision``), and Claude Code then writes the same transcript lines as for its
    own No, with no ``hook_permission_decision``. Only the Interrupt tells them apart: Claude Code 2.1.348 pins a
    hook's deny on ``system``, and a key in the tab on ``user``."""
    return (isinstance(payload, Interrupt) and payload.reason == "permission_denied" and payload.source == "system"
            and row.kind == "permission" and row.decision == "deny" and row.answer_chars is None and not mark.agent)


def _no_transcript(transcript: _Transcript, mark: HookMatch) -> bool:
    """Whether the hook names no transcript of the ask's conversation. One that can't be read now still counts."""
    try:
        return transcript.calls(mark.conversation) is None
    except TranscriptUnreadable:
        return False


def _to_ms(at: datetime) -> datetime:
    """Claude Code stamps its lines in milliseconds, so a moment compares with them truncated."""
    return at.replace(microsecond=at.microsecond // 1000 * 1000)


def _settled_calls(row: AskRow, mark: HookMatch, calls: TranscriptCalls, *, twins: bool) -> list[str]:
    """The settled calls in ``calls`` that ``row``'s dialog can be, by Claude Code's tool_use id. One id means the
    ask's own call settled, none that it hasn't yet, and more that nothing tells which one it is."""
    if mark.reported_tool_id is not None and not twins:
        return [tool_id for tool_id in calls.results if id_digest(tool_id) == mark.reported_tool_id]
    # A denied tool never runs, so no report names its call, and a twin ask's report can name the other
    # ask's call. Find the call by its input in the ask's prompt, among the calls this ask's dialog can
    # belong to: made before the ask opened, and settled after. The same command's earlier run settled
    # before the dialog opened, and a later run was made after it. The ask's own call always qualifies,
    # so a second one leaves the ask unknown.
    opened = _to_ms(row.opened_at)
    # A subagent's file holds only its own calls.
    return [tool_id for tool_id, result in calls.results.items()
            if (calls.subagent or id_digest(result.prompt_id) == mark.prompt)
            and (use := calls.uses.get(tool_id)) is not None
            and tool_key(use.name, use.input) == mark.input and use.at <= row.opened_at and result.at >= opened]


def _denied_by_another_hook(row: AskRow, mark: HookMatch, transcript: _Transcript, *, twins: bool) -> bool:
    """Whether Claude Code rejected this unanswered ask's call on another PermissionRequest hook's deny.

    A plugin can add such a hook: GitKraken CLI 3.1.82's blocking hook denies the older of two requests in one
    session as soon as the newer one arrives. Claude Code applies that deny at once, reports it to no hook and
    leaves this ask's own hook holding, so only the transcript tells that the card has nothing left to answer
    (``fixtures/claude_2_1_351/two_reads_other_hook_denies_older.jsonl``). The window's answer always comes with
    ``sent_at``, and Cowork's own decisions at once open no ask, so a hook's deny on an unanswered ask is another
    hook's."""
    if mark.origin != "PermissionRequest" or mark.input is None or (mark.agent and mark.agent_id is None):
        return False
    try:
        calls = transcript.calls(mark.conversation, agent=mark.agent_id if mark.agent else None)
    except TranscriptUnreadable:
        return False
    if calls is None:
        return False
    ids = _settled_calls(row, mark, calls, twins=twins)
    if len(ids) != 1:
        return False
    permission, decided = calls.results[ids[0]].permission, calls.hook_decisions.get(ids[0])
    return (decided is not None and decided.decision == "deny" and permission is not None
            and permission.source == "hook" and permission.decision == "reject")


def _verdict(row: AskRow, mark: HookMatch, transcript: _Transcript, *, twins: bool) -> Verdict:
    """Which answer Claude Code applied to this sent ask, as its transcript records it.

    "applied": the hook's decision won, and it is the one the window sent after it was sent.
    "terminal": the person answered Claude Code's own dialog. "pending": the tool's result
    isn't written yet. "unknown": nothing will tell, so the card must not claim either."""
    behavior = _sent_behavior(row)
    if mark.input is None or behavior is None or row.sent_at is None or (mark.agent and mark.agent_id is None):
        return "unknown"
    try:
        calls = transcript.calls(mark.conversation, agent=mark.agent_id if mark.agent else None)
    except TranscriptUnreadable:
        return "pending"
    if calls is None:
        return "unknown"
    ids = _settled_calls(row, mark, calls, twins=twins)
    if not ids:
        return "pending"
    if len(ids) > 1:
        return "unknown"
    result, decided = calls.results[ids[0]], calls.hook_decisions.get(ids[0])
    permission = result.permission
    denied = behavior == "deny"
    if (decided is not None and permission is not None and permission.source == "hook"
            and decided.decision == ("deny" if denied else "allow")
            and permission.decision == ("reject" if denied else "accept")
            # Claude Code stamps the decision when it reads the hook's answer. An earlier one came
            # from some other hook, before the window's answer existed.
            and decided.at >= _to_ms(row.sent_at)):
        return "applied"
    if (permission is not None and permission.source.startswith("user_")) or result.denial_kind == "user-rejected":
        return "terminal"
    return "unknown"


def _settle(db: Session, rows: list[AskRow], hook: ReceivedHook, changes: PermissionChanges) -> list[str]:
    """Settle only correlated dialogs, and return the closed asks. The source ID and the resulting receipts commit
    together.

    A sent answer settles as the user's only when the transcript shows Claude Code applied it.
    The terminal's dialog stays open beside the held hook, and its answer looks the same in every
    hook input, so a report alone can't say whose answer ran (cowork.factory.claude_transcript)."""
    payload = hook.payload
    marks = {row.ask_id: HookMatch.model_validate(row.hook_match) for row in rows}
    transcript = _Transcript(payload.transcript_path, agent=payload.agent_id)
    # A hook received before the reservation cannot confirm the window's answer.
    sent = {row.ask_id: row.sent_at is not None and row.sent_at <= hook.received_at for row in rows}
    matched = None
    report_id = None
    if isinstance(payload, (PostToolUse, PostToolUseFailure)):
        report_id = id_digest(payload.tool_use_id)
        if rows and payload.prompt_id:
            key = _input_key(payload)
            prompt = id_digest(payload.prompt_id)
            # A teammate's later tool report carries the lead's prompt ID of its own time, which may differ
            # from its request's. A row already bound to its call keeps it: a rule's later run of the same command
            # reports too. The denied call never runs, so a report of the same command after a sent denial is
            # either that call run on the terminal's answer or another run. The transcript tells them apart. With
            # no transcript, the report is the only witness, and it reads as the terminal's answer.
            matched = next((row for row in rows if (mark := marks[row.ask_id]).input == key
                            and (mark.prompt == prompt or (payload.agent_id is not None and _owners(row, payload)))
                            and mark.agent == (payload.agent_id is not None)
                            and mark.reported_tool_id in (None, report_id)
                            and not (sent[row.ask_id] and _sent_behavior(row) == "deny"
                                     and not _no_transcript(transcript, mark))),
                           None)
    elif isinstance(payload, Notification) and payload.notification_type == "elicitation_response":
        matched = _response_target(rows, payload)

    # The grace counts from when the hook's shim started, which Claude Code
    # runs as it fires the hook, a prompt's at its Enter, so a hook the relay
    # delivered late still reads as fired before a dialog it raced.
    began = hook.relay_started_at() or hook.received_at
    calls = Counter((mark.prompt, mark.input) for mark in marks.values())
    ends_turn = isinstance(payload, (Stop, StopFailure, Interrupt, SubagentStop))
    # The window's own Deny stopped the turn, as Esc does, so Claude Code rejected every other call whose dialog the
    # turn showed. No one answered those (``fixtures/claude_2_1_351/two_reads_deny_newer_first.jsonl``).
    denied_here = ends_turn and any(
        sent[row.ask_id] and _ends_with_turn(row, payload) and _stopped_by_sent_deny(row, marks[row.ask_id], payload)
        for row in rows)
    hook_prompt = id_digest(payload.prompt_id)
    closed = []
    for row in rows:
        mark = marks[row.ask_id]
        twins = calls[(mark.prompt, mark.input)] > 1
        same_prompt = hook_prompt is None or mark.prompt in (None, hook_prompt)
        # The main thread moved to another prompt, so Claude Code has written every result of this one. A teammate's
        # dialog outlives the lead's turns, so only its own hooks settle it.
        later_prompt = not same_prompt and payload.agent_id is None and _writers_own(row)
        verdict: Verdict | Literal["ended", "interrupted", "other_hook"]
        if isinstance(payload, SessionEnd):
            if not sent[row.ask_id]:
                verdict = "ended"
            else:
                # No later hook will read the file, so a sent answer it doesn't settle stays unconfirmed.
                verdict = _verdict(row, mark, transcript, twins=twins)
                if verdict == "pending":
                    verdict = "unknown"
        elif row is matched:
            if report_id is not None:
                mark = mark.model_copy(update={"reported_tool_id": report_id})
                row.hook_match = mark.model_dump(mode="json")
            if not sent[row.ask_id] or _sent_behavior(row) == "deny":
                # The tool ran before the window answered or, with no transcript to tell, despite its denial.
                verdict = "terminal"
            else:
                # Claude Code writes the tool's result after this hook returns. A later hook reads it.
                verdict = _verdict(row, mark, transcript, twins=twins)
                if verdict == "pending" and isinstance(payload, PostToolUse) and _restarts(row, mark):
                    # A held approval's own call ran, so Claude Code approved the plan after the window sent its
                    # approval. This report's answer stops the agent (``_restart_stop``), so no later hook comes
                    # before the window ends the process, and the report settles the ask as the window's.
                    verdict = "applied"
                if verdict == "pending":
                    if mark.terminal_reason == "still_asks":
                        # The tool ran, so the prompt the allow left showing is gone.
                        prompt_gone_in_transaction(session=db, row=row, at=hook.received_at, source="hook")
                        changes.state_changed = True
                    continue
        elif sent[row.ask_id] and (_sent_behavior(row) == "deny" or mark.reported_tool_id is not None):
            turn_ended = ends_turn and _ends_with_turn(row, payload)
            if turn_ended and isinstance(payload, Interrupt):
                _interrupted(row)
            if turn_ended and _stopped_by_sent_deny(row, mark, payload):
                verdict = "applied"
            else:
                verdict = _verdict(row, mark, transcript, twins=twins)
                if verdict == "pending" and not (turn_ended or later_prompt):
                    continue
        elif not sent[row.ask_id] and _owners(row, payload) and _denied_by_another_hook(row, mark, transcript,
                                                                                         twins=twins):
            # Only the ask's own agent's hooks look, such as the reminder of its next dialog. They come only around
            # that agent's own calls and dialogs, so a busy subagent or teammate reads no transcript for this ask.
            verdict = "other_hook"
        elif ends_turn and _ends_with_turn(row, payload):
            # The turn ended, so the dialogs of its own agent are gone. An
            # Interrupt whose reason is permission_denied is the user's Esc on
            # the dialog.
            if isinstance(payload, Interrupt):
                _interrupted(row)
            if sent[row.ask_id]:
                verdict = _verdict(row, mark, transcript, twins=twins)
            else:
                verdict = "interrupted" if denied_here else "terminal"
        elif sent[row.ask_id] and later_prompt:
            verdict = _verdict(row, mark, transcript, twins=twins)
        elif (isinstance(payload, UserPromptSubmit) and payload.agent_id is None and _writers_own(row)
              and not _question(row) and not awaits_draft_pr_call(row=row) and row.opened_at <= began - _PROMPT_GRACE):
            # The user can't submit a prompt while a dialog has focus, so a
            # dialog of the writer's own opened well before the prompt is
            # closed. A prompt the user queued while the dialog's own hook was
            # in flight says nothing about the dialog, and a question's or a
            # plan's dialog draws after its hook (``_question``). Claude Code
            # 2.1.337 fires a task notification's UserPromptSubmit, whose prompt
            # starts with ``<task-notification>``, only when its queue drains
            # after the writer's dialog closed, so that prompt comes after the
            # dialog too. A teammate's own dialog can still be on screen when
            # the writer's turn starts, so a teammate's dialog stays open. A
            # prompt that names an agent starts that agent's turn, which a
            # teammate's message can start while the writer's dialog is on
            # screen, so it closes none, as desktop main's closesDialog reads
            # it. A prompt typed while the turn runs carries the turn's prompt
            # ID, and the tool a sent allow let run may still be running, so
            # its result settles the card at a later hook.
            if not sent[row.ask_id]:
                verdict = "terminal"
            else:
                verdict = _verdict(row, mark, transcript, twins=twins)
                if verdict == "pending":
                    continue
        elif (isinstance(payload, Notification) and payload.notification_type == _IDLE_NOTICE
              and row.hook_match["origin"] == _WORKER_NOTICE and row.opened_at <= began - _PROMPT_GRACE):
            # Claude Code sends its idle reminder only while no dialog is on
            # screen. A teammate in its own pane asks through its
            # notification and sends no hook of its own that closes the
            # dialog, so the reminder closes it, as desktop main does. A
            # reminder sent just before the dialog opened can land after the
            # dialog's hook, so only a dialog opened at least the grace before
            # the reminder closes. An in-process teammate's dialog closes at
            # its own hooks.
            verdict = "unknown" if sent[row.ask_id] else "terminal"
        else:
            continue
        if verdict == "applied":
            # The person answered when the window sent it, which can be a turn before this hook.
            finish_in_transaction(session=db, row=row, state="answered", source="hook", at=row.sent_at)
        elif verdict == "terminal":
            finish_in_transaction(session=db, row=row, state="answered_in_tab", source="hook")
        elif verdict == "ended":
            finish_in_transaction(session=db, row=row, state="withdrawn", source="hook",
                                  reason="Conversation ended" if payload.reason in ("clear", "resume") else "Agent ended")
        elif verdict == "interrupted":
            finish_in_transaction(session=db, row=row, state="withdrawn", source="hook", reason=AGENT_INTERRUPTED)
        elif verdict == "other_hook":
            finish_in_transaction(session=db, row=row, state="withdrawn", source="hook", reason=DENIED_BY_ANOTHER_HOOK)
        else:
            finish_in_transaction(session=db, row=row, state="withdrawn", source="hook", reason="Answer source unconfirmed")
        closed.append(row.ask_id)
    return closed


def _remind_sent_allow(*, rows: list[AskRow], payload: Notification, began: datetime, at: datetime) -> bool:
    """Record on a sent allow that Claude Code reminded the user of its prompt after the allow, at ``at``. Returns
    whether it did.

    The reminder names no tool, so it counts only when the allow's prompt is the one it can mean: the writer's own,
    of the same prompt, and the conversation's only open ask, since a subagent's or a teammate's dialog, a parallel
    prompt or an unanswered request would each be on screen too. A reminder whose shim started before the send says
    nothing of the prompt after it, and one after the allowed tool reported is of another dialog."""
    if payload.notification_type != "permission_prompt" or payload.agent_id is not None or len(rows) != 1:
        return False
    row, = rows
    if (row.kind != "permission" or _sent_behavior(row) != "allow" or row.sent_at is None or began < row.sent_at
            or not _writers_own(row) or not _dialog_match(row, payload)
            or HookMatch.model_validate(row.hook_match).reported_tool_id is not None):
        return False
    row.hook_match = HookMatch.model_validate(row.hook_match).model_copy(update={"reminded_at": at}).model_dump(mode="json")
    return True


def _of_new_dialog(*, db: Session, cards: list[AskRow], payload: Notification, began: datetime,
                   screen: ScreenSeen | None, launch_seq: int) -> bool:
    """Whether a ``permission_prompt`` reminder whose shim started at ``began`` is of a new dialog, though it found
    ``cards`` open for the dialog it can be. Claude Code sends one such reminder per dialog, about 6 s after the dialog
    opens (fixtures/claude_2_1_355), so a card that a reminder already opened or took over
    (``HookMatch.reminder_began``) stood for an earlier dialog when the new reminder names another agent than the
    card's: Claude Code shows one dialog at a time and reminds only of the one on screen. A named agent alone is no
    proof, though, since a later release may send a dialog's reminder again under another id: while the screen held
    the one dialog unbroken since the card's reminder (``ScreenSeen.holds_since``), the reminder joins the card when
    the named agent's own file shows it waiting on no call of a tool the screen's label allows (``_agent_call_waits``)
    and nothing says the card's dialog went. A file that says nothing, as one that can't be read, parts the dialogs.
    No reminder recorded on Claude Code 2.1.355 names an agent (r04, r05, r06, r09 and m3), so that rule waits for a
    release whose reminders carry ``agent_id``, and no recording queues two dialogs with two reminders to back it. A
    card of the same agent stood for an earlier dialog once something says that dialog went since its reminder (``_dialog_went``). Those
    cards close as answered in the Terminal. The agent list's card and a hook's ask have had no reminder yet, so a
    reminder takes them over or counts as theirs. A reminder whose shim started no later than the card's own reminder
    is that reminder relayed again. With nothing that says the card's dialog went, the reminder joins the card: no
    recorded reminder of Claude Code 2.1.355 carries an ``agent_id``, a teammate's included (r09, m3), so a reminder
    that names no agent can be the card's agent's."""
    if not cards:
        return False
    for card in cards:
        mark = HookMatch.model_validate(card.hook_match)
        if mark.origin != "permission_prompt" or mark.reminder_began is None or began <= mark.reminder_began:
            return False
        if payload.agent_id is not None and not _owners(card, payload):
            # The reminder names its agent, and the card's dialog is another agent's or the writer's. While the screen
            # holds one dialog all along since the card's reminder, the reminder is that dialog's sent again when the
            # named agent's own file shows it waiting on no call of its own, and nothing says the card's dialog went.
            if (screen is not None and screen.holds_since(mark.reminder_began)
                    and _agent_call_waits(payload, label=_label_of(screen.held)) is False
                    and not _dialog_went(db=db, card=card, since=mark.reminder_began, began=began, screen=screen,
                                         launch_seq=launch_seq, transcript=payload.transcript_path)):
                return False
            continue
        if not _owners(card, payload) or not _dialog_went(db=db, card=card, since=mark.reminder_began, began=began,
                                                          screen=screen, launch_seq=launch_seq,
                                                          transcript=payload.transcript_path):
            return False
    return True


def _label_of(reading: AgentViewScreen | None) -> str | None:
    """The tool label of a permission reading; None for any other reading."""
    return reading.tool if reading is not None and reading.dialog == "permission" else None


def _agent_call_waits(payload: Notification, *, label: str | None) -> bool | None:
    """Whether the file of the subagent a reminder names (``subagent_transcript``) holds a call with no result of a
    tool the screen's label allows (``label_can_be``), so that agent waits on a dialog of its own. Claude Code writes
    each subagent's call to its own file in the conversation's subagents folder before it asks about it, and its result
    once the call ran, so with that folder there and no file for the agent, the agent made no call. None when the file
    says nothing: the id isn't a plain name, the file can't be read now, or no subagents folder is there, as when a
    release keeps the files elsewhere."""
    path = subagent_transcript(payload.transcript_path, payload.agent_id) if (
        payload.transcript_path is not None and payload.agent_id is not None) else None
    if path is None:
        return None
    try:
        calls = read_transcript_calls(path, subagent=True)
    except TranscriptUnreadable:
        return None
    if calls is None:
        return False if Path(path).parent.is_dir() and not os.path.lexists(path) else None
    return any(use_id not in calls.results and (label is None or label_can_be(label, use.name))
               for use_id, use in calls.uses.items())


def _dialog_went(*, db: Session, card: AskRow, since: datetime, began: datetime, screen: ScreenSeen | None,
                 launch_seq: int, transcript: str | None) -> bool:
    """Whether something says the dialog of a reminder's card, whose reminder's shim started at ``since``, went since
    then, or since the card last opened when the screen's readings opened it again (``_Step._reopen_cleared``), since
    the readings of no dialog before then were a view over its dialog: a poll read the screen and found no dialog while
    no row said the agent waits (``ScreenSeen.unwaited_cleared_at``), read another dialog, or saw the row move on from
    the wait (``ScreenSeen.parted_at``), or a turn end or a tool report from the dialog's agent says the agent moved
    past it (``claude_agent_view.moved_past_dialog``). A read of no dialog under a waiting row is a view over the
    dialog, since the agent still waits on one.

    A row that waits for nothing while a reminder's card is open is upstream's sign that the Terminal answered the
    dialog (``_Step._reminded_dialog_gone``), so after one a reminder of the same tool and agent is of the next dialog
    (``ScreenSeen.unwaited_at``), unless a view may have covered the dialog since (``ScreenSeen.covered_at``). Claude
    Code plausibly sends a dialog's reminder again once it draws the dialog after a view, and a row that lags says the
    agent waits for nothing all the while. The dialog drew again by the first read after the covered reads
    (``ScreenSeen.uncovered_at``), so the re-send's reminder, whose shim starts at ``began``, comes within
    ``_RESENT_REMINDER_WITHIN`` of that read, and a row that waits for nothing still says nothing of the dialog then,
    unless the file of the agent whose dialog the screen reads holds a call of the label's tool that has no result yet,
    made after the view's last covered poll and at least ``_REMINDED_DIALOG_READ`` before the reminder
    (``claude_agent_view.call_waits_since``): that call waits on a dialog that opened after the view and showed for the
    reminder's 6 s, so the reminder is the next dialog's, and the row that waits for nothing says the view's dialog
    went. The screen's header picks the file (``claude_agent_view.call_files``): the writer's session file for a header
    that showed with no name, the subagents' own files for one that names an agent, and both for a header off the
    screen or cut. So a background subagent's command that still runs parts nothing from the writer's dialog, and a
    call made in the seconds before the reminder is no dialog it reminds of. A reminder that comes later is of a dialog
    that drew after that read, so a row that waits for nothing after the read says the dialog went, as with no view at
    all, and the next dialog's reminder parts. Readings of no dialog before a
    poll that read the writer's dialog shown again (``ScreenSeen.reshown_at``) were a view over it, so only readings of
    no dialog after it count. A failed read, an unknown screen and a lost one say nothing, so a missed read never parts
    one dialog in two. Two dialogs of the same tool and agent back to back, with no poll in the gap
    between them, no row and no tool report, read as one, so the second one's reminder joins the first one's card,
    which then stands for both. ``transcript`` is the writer's session file the reminder names."""
    opened = db.get(FactoryEventRow, card.opened_seq)
    if opened is not None and opened.at > since:
        since = opened.at
    if screen is not None:
        signals = [screen.parted_at]
        if screen.reshown_at is None or (screen.unwaited_cleared_at is not None
                                         and screen.unwaited_cleared_at > screen.reshown_at):
            signals.append(screen.unwaited_cleared_at)
        covered = screen.covered_at is not None and screen.covered_at >= since
        # A reminder past the window after the read that followed the view is of a dialog that drew after that read, so
        # a row that waits for nothing after that read says the view's dialog went.
        drawn_after_view = (screen.uncovered_at is not None and began > screen.uncovered_at + _RESENT_REMINDER_WITHIN
                            and screen.unwaited_at is not None and screen.unwaited_at > screen.uncovered_at)
        if not covered or drawn_after_view:
            signals.append(screen.unwaited_at)
        elif (screen.unwaited_at is not None and screen.unwaited_at >= since and screen.covered_at is not None
              and call_waits_since(transcript, since=screen.covered_at, until=began - _REMINDED_DIALOG_READ,
                                   label=_label_of(screen.last_drawn), files=call_files(screen.last_drawn))):
            # Inside the window, a call that waits and that the dialog's agent made after the view's last covered poll,
            # and before the reminder's dialog surely showed, is of a dialog that opened after the view, so the
            # reminder is that dialog's, not the view's dialog's sent again.
            signals.append(screen.unwaited_at)
        if any(at is not None and at >= since for at in signals):
            return True
    reading = (screen.held or screen.latest or screen.went) if screen is not None else None
    return moved_past_dialog(db, session_id=card.session_id, launch_seq=launch_seq, after=since, reading=reading,
                             agent=HookMatch.model_validate(card.hook_match).agent, transcript=transcript)


def _reminded_summary(*, screen: ScreenSeen | None, began: datetime) -> str:
    """The summary of a card a new dialog's reminder opens: "Permission", with the tool the tab's screen names when a
    poll read the screen within ``_REMINDED_DIALOG_READ`` before the reminder's shim started (``began``), once the
    reminder's dialog showed."""
    reading = screen.since(began - _REMINDED_DIALOG_READ) if screen is not None else None
    tool = reading.tool if reading is not None and reading.dialog == "permission" else None
    return (one_line_summary(text=f"Permission: {tool}") if tool else None) or "Permission"


def _reminds_of(*, row: AskRow, payload: Notification, began: datetime, screen: ScreenSeen | None,
                holds_answers: bool) -> bool:
    """Whether a reminder whose shim started at ``began`` can be of ``row``'s dialog, which still showed then
    (``claude_agent_view.hook_ask_shows``). Claude Code takes a hook's answer once the hook's response reaches it and
    closes the dialog, so an answer sent well before the reminder fired left no dialog to remind of, unless the
    launch's release lets another hook hold the answer (``holds_answers``) and the tab's screen still shows the
    dialog. A reminder that names an agent is of that agent's dialog, so it can't be another agent's answered one. A
    dialog whose tool the screen's label clearly is not (``AskDialog.ruled_out``) waits behind the one on screen,
    which the reminder is of. Only a reading a poll took once the ask opened speaks for it (``ScreenSeen.since``)."""
    if row.sent_at is not None and payload.agent_id is not None and not _owners(row, payload):
        return False
    if screen is not None and AskDialog.of(row).ruled_out(screen.since(row.opened_at)):
        return False
    return hook_ask_shows(row, at=began, held_on=screen if holds_answers else None)


def _requires_user_interaction(payload: PermissionRequest) -> bool:
    """Whether the tool is an MCP tool whose server marks it ``requiresUserInteraction``, which a hook's allow never
    approves: Claude Code 2.1.337 keeps its prompt on screen. The mark reaches neither the hook nor the transcript,
    and only such a tool's request offers an empty list of suggestions, where an unmarked MCP tool's offers a rule."""
    return payload.tool_name.startswith("mcp__") and payload.permission_suggestions == []


def _receipt_key(payload: ClaudeHook) -> tuple[str, str] | None:
    if isinstance(payload, (PostToolUse, PostToolUseFailure)):
        return "tool", payload.tool_use_id
    if isinstance(payload, Elicitation) and payload.elicitation_id:
        return "elicitation", payload.elicitation_id
    if isinstance(payload, Notification) and payload.notification_type == "elicitation_response":
        if payload.elicitation_id:
            return "form_response", payload.elicitation_id
        # A later unkeyed response in the same prompt is indistinguishable from
        # this notification being replayed. Leave later forms for a keyed report or Stop.
        return "form_no_id", json.dumps(payload.prompt_id)
    return None


def _observe_hook(
    db: Session, observer: ClaudePermissions, hook: ReceivedHook, launch: FactoryEventRow, changes: PermissionChanges,
    *, exact_prompt_only: bool,
) -> None:
    scope = hook.capability.scope
    payload = hook.payload
    session_id = hook.capability.session_id
    broker = get_ask_broker(db_uri=observer.db_uri)
    receipt = None
    owned = select(AskRow).where(
        AskRow.session_id == session_id, AskRow.user_id == scope.user_id,
        AskRow.project_id == scope.project_id, AskRow.work_item_id == scope.work_item_id,
        AskRow.source == "hook",
        json_seq(col(AskRow.hook_match)["launch"]) == scope.launch_seq,
    )
    # Clear and resume end only the previous native conversation.
    # A real session exit releases every hold in this launch.
    if not isinstance(payload, SessionEnd) or payload.reason in ("clear", "resume"):
        owned = owned.where(col(AskRow.hook_match)["conversation"].as_string() == id_digest(payload.session_id))
    if exact_prompt_only:
        same_prompt = col(AskRow.hook_match)["prompt"].as_string() == id_digest(payload.prompt_id)
        if payload.agent_id is not None:
            # An agent's late tool report carries the lead's prompt ID of its own time.
            same_prompt = or_(same_prompt, col(AskRow.hook_match)["agent_id"].as_string() == id_digest(payload.agent_id))
        owned = owned.where(same_prompt)
    if key := _receipt_key(payload):
        receipt_kind, event_id = key
        identity = (scope.launch_seq, id_digest(payload.session_id), receipt_kind, id_digest(event_id))
        if db.get(ClaudeHookReceipt, identity) is not None:
            return
        receipt = ClaudeHookReceipt(launch_seq=identity[0], conversation=identity[1],
                                    kind=receipt_kind, source_id=identity[3])
        if receipt_kind != "elicitation":
            db.add(receipt)
        elif db.exec(select(FactoryEventRow.seq).where(
            FactoryEventRow.source == "hook", FactoryEventRow.session_id == session_id,
            FactoryEventRow.source_event_id == event_id,
        )).first() is not None:
            # Ordinary elicitations carry their stable ID on ask.opened.
            return
    rows = list(db.exec(owned.where(AskRow.state == "open").order_by(AskRow.opened_seq)).all())
    changes.closed = _settle(db, rows, hook, changes)
    if isinstance(payload, PostToolUse):
        changes.settled = _restart_stop(rows=rows, closed=changes.closed, payload=payload, flow_agent=scope.flow_agent)
    if isinstance(payload, Interrupt):
        _interrupt_list_closed(db, owned, payload)
    # A generic notification that opened its card before a detailed report took
    # the card over (``permission_notice``) might have come from a separate
    # sandbox network dialog in the same turn, which no hook reports. One
    # Terminal card must survive the detailed tool's completion. An ask the
    # window answered leaves none: Claude Code sends that notification for the
    # dialog an Inbox answer waits on, and the agent list opens a card for any
    # dialog that still waits (cowork.factory.claude_agent_view).
    unresolved_notice = any(row.state != "open" and row.hook_match.get("permission_notice") and row.sent_at is None
                            for row in rows)
    rows = [row for row in rows if row.state == "open"]
    kind: AskKind = "permission"
    grant = None
    draft_pr: DraftPr | None = None
    actionable = False
    tool = None
    questions: list[AskQuestion] = []
    offered: list[OfferedChoice] = []
    plan = None
    terminal_reason: TerminalReason | None = None
    origin = payload.hook_event_name
    if isinstance(payload, PermissionRequest):
        name = payload.tool_name
        tool = name if name.isprintable() and name == sanitize(name) else None
        summary = tool or "Permission"
        # A question or a plan is answered in the Inbox only when every answer can key on what the hook
        # showed, and only the writer's own turn's: a subagent's or a teammate's report never settles it.
        dialog_answers = (payload.agent_id is None and bool(payload.prompt_id)
                          and inbox_answers(launch.data.get("harness_version")))
        if tool == QUESTION_TOOL:
            kind = "question"
            # The card shows every question, and only one the Inbox can answer takes its answer there; the tab answers
            # the rest.
            questions = question_display(tool_input=payload.tool_input)
            actionable = dialog_answers and ask_questions(payload.tool_input) is not None
        elif tool == "ExitPlanMode":
            kind = "plan_review"
            plan = plan_text(payload.tool_input)
            actionable = dialog_answers and plan is not None
        elif tool in LINEAR_HOOK_TOOLS:
            if not dialog_answers:
                # Older or unbound hooks defer to the tab. A native allow only lets the call reach its tool.
                return
            screen = screen_seen(db_uri=scope.db_uri, session_id=session_id, launch_seq=scope.launch_seq)
            placeholder = _placeholder(rows, payload, screen) or _agent_list_card(
                db=db, session_id=session_id, payload=payload, began=hook.relay_started_at() or hook.received_at,
                changes=changes, screen=screen,
            )
            if placeholder is not None:
                finish_in_transaction(session=db, row=placeholder, state="withdrawn", source="sidecar",
                                      reason="The Linear approval shows this request")
                changes.closed.append(placeholder.ask_id)
            changes.wait = LinearHookWait(scope=scope, session_id=session_id, tool_name=LINEAR_HOOK_TOOLS[tool],
                                          arguments=payload.tool_input, request_id=str(uuid4()))
            return
        elif tool == DRAFT_PR_HOOK_TOOL:
            # The draft PR ask in place of a permission card. The call reuses it, and the tool runs its own checks.
            kind = "reaches_people"
            grant = Grant(type="mcp_tool", tool_name=tool)
            draft_pr = hook_draft_pr(fields=payload.tool_input, agent=scope.flow_agent,
                                     open_pr=hook.draft_check.open_pr if hook.draft_check is not None else None)
            if draft_pr is not None:
                summary = ask_summary(draft=draft_pr)
            actionable = bool(payload.prompt_id) and inbox_answers(launch.data.get("harness_version"))
            if hook.draft_check is None:
                return
            if hook.draft_check.refused is not None and (actionable or draft_pr is not None):
                if actionable:
                    changes.settled = SettledHook(answer=hook.draft_check.refused)
                return
        else:
            grant = permission_grant(payload)
            offered = offered_choices(payload, auto_mode_asks=hook.auto_mode_asks)
            if grant is not None:
                grant.choices = [item.choice for item in offered]
            if tool is not None and _requires_user_interaction(payload):
                # An Inbox allow would leave the prompt showing. An allow that another hook holds sends only its own
                # prompt back to the Terminal (cowork.factory.claude_agent_view), never the tool's later requests.
                terminal_reason = "still_asks"
            actionable = (tool is not None and grant is not None and bool(payload.prompt_id) and terminal_reason is None
                          and inbox_answers(launch.data.get("harness_version")))
    elif isinstance(payload, Elicitation):
        kind = "question"
        summary = _elicitation_summary(payload)
    elif isinstance(payload, Notification) and payload.notification_type in _DIALOG_NOTIFICATIONS:
        origin = payload.notification_type
        if origin in _ELICITATION_NOTICES:
            origins = _ELICITATION_ORIGINS
        elif origin == _WORKER_NOTICE:
            origins = {_WORKER_NOTICE}
        else:
            origins = {"permission_prompt", "PermissionRequest"}
        began = hook.relay_started_at() or hook.received_at
        holds_answers = hooks_hold_answers(launch.data.get("harness_version"))
        # It comes only while a dialog shows, so after an Inbox allow that another hook can hold it says the allow's
        # prompt still shows, when nothing else can. A release that applies the allow at once shows a new dialog.
        if holds_answers and _remind_sent_allow(rows=rows, payload=payload, began=began, at=hook.received_at):
            return
        screen = screen_seen(db_uri=scope.db_uri, session_id=session_id, launch_seq=scope.launch_seq)
        matching = [row for row in rows if row.hook_match["origin"] in origins and _dialog_match(row, payload)
                    and _reminds_of(row=row, payload=payload, began=began, screen=screen, holds_answers=holds_answers)]
        if not matching and origin == "permission_prompt" and payload.agent_id is None:
            # Claude can send a reminder while its Linear hook waits. The Linear card is already the prompt.
            if shows_linear_prompt(db=db, db_uri=scope.db_uri, session_id=session_id):
                return
            # Claude Code reminds the user of an in-process teammate's dialog
            # about 6 s after it opens, with no agent ID and the lead's prompt
            # ID of the reminder's own time. Desktop main reads a reminder
            # while any dialog is open as that dialog's, a pane teammate's too.
            matching = [
                row for row in rows if row.hook_match["origin"] in ("PermissionRequest", _WORKER_NOTICE)
                and not _writers_own(row)
                and _reminds_of(row=row, payload=payload, began=began, screen=screen, holds_answers=holds_answers)
            ]
        new_dialog = origin == "permission_prompt" and _of_new_dialog(
            db=db, cards=matching, payload=payload, began=began, screen=screen, launch_seq=scope.launch_seq,
        )
        if matching and not new_dialog:
            # Claude Code reminds the user of the dialog on screen about 6 s
            # after it opens, so a notification that finds a dialog's card open
            # is that dialog's reminder, as desktop main reads it, and changes
            # no card: the dialog's own hooks close it. A card whose answer
            # Claude Code took before the reminder fired has no dialog left
            # (``_reminds_of``), so the reminder is of one no hook reported,
            # which gets its own card.
            return
        if new_dialog:
            # The cards' dialog got its one reminder already, so the Terminal answered it before this new dialog
            # opened, though the screen may not have shown the change (``_of_new_dialog``).
            for card in matching:
                finish_in_transaction(session=db, row=card, state="answered_in_tab", source="hook", at=began)
                changes.closed.append(card.ask_id)
        kind = "question" if origin in _ELICITATION_NOTICES else "permission"
        summary = _reminded_summary(screen=screen, began=began) if new_dialog else (
            "Permission" if kind == "permission" else "MCP")
    elif isinstance(payload, (PostToolUse, PostToolUseFailure)) and unresolved_notice:
        origin, summary = "permission_prompt", "Permission"
        if any(row.hook_match["origin"] == origin and _dialog_match(row, payload) for row in rows):
            return
    else:
        return
    # When the hook's shim started, which Claude Code runs as it fires the hook. A relay that sent no start leaves
    # its receipt, the latest time the shim can have started.
    began = hook.relay_started_at() or hook.received_at
    estimate_text = None
    if kind == "plan_review" and payload.agent_id is None:
        estimate_text = plan_estimate_text(session=db, session_id=session_id, scope=scope)
        changes.closed += _close_earlier_plans(db=db, rows=rows, at=began)
    screen = screen_seen(db_uri=scope.db_uri, session_id=session_id, launch_seq=scope.launch_seq)
    placeholder = _placeholder(rows, payload, screen) if isinstance(payload, (PermissionRequest, Elicitation)) else None
    if placeholder is None:
        placeholder = _agent_list_card(
            db=db, session_id=session_id, payload=payload, began=began, changes=changes, screen=screen,
        )
    ask = Ask(
        ask_id=placeholder.ask_id if placeholder else str(uuid4()), kind=kind, summary=summary, grant=grant, session_id=session_id,
        work_item_id=scope.work_item_id, harness=scope.harness, opened_at=hook.received_at, draft_pr=draft_pr,
        questions=questions, plan=plan, estimate_text=estimate_text, answerable_in=["inbox", "tab"] if actionable else ["tab"],
    )
    hold = None
    if actionable and isinstance(payload, PermissionRequest):
        key = (scope.launch_seq, payload.session_id)
        if kind == "reaches_people":
            hold = DraftPrWait(broker, ask.ask_id, observer, key)
        elif grant is not None:
            hold = PermissionWait(broker, ask.ask_id, offered, from_subagent=payload.agent_id is not None,
                                  observer=observer, key=key)
        elif kind == "question":
            hold = QuestionWait(broker, ask.ask_id, payload.tool_input, observer, key)
        elif kind == "plan_review":
            hold = PlanWait(broker, ask.ask_id, payload.tool_input, observer, key, session_id=session_id,
                            flow_agent=scope.flow_agent, from_subagent=payload.agent_id is not None)
    mark = HookMatch(
        launch=scope.launch_seq, conversation=id_digest(payload.session_id), prompt=id_digest(payload.prompt_id),
        form=id_digest(getattr(payload, "elicitation_id", None)),
        input=_input_key(payload) if isinstance(payload, PermissionRequest) else None, origin=origin, tool=tool,
        terminal_reason=terminal_reason, agent=payload.agent_id is not None, agent_id=id_digest(payload.agent_id),
        reminder_began=began if isinstance(payload, Notification) and origin == "permission_prompt" else None,
    )
    if draft_pr is not None and hook.draft_check is not None:
        mark = mark.model_copy(update={"draft_revision": hook.draft_check.revision})
    if placeholder is not None:
        if placeholder.hook_match is not None:
            # Preserve any identifying information that only the notification supplied.
            first = HookMatch.model_validate(placeholder.hook_match)
            mark = mark.model_copy(update={
                "prompt": mark.prompt or first.prompt, "form": mark.form or first.form,
                "agent": mark.agent or first.agent, "agent_id": mark.agent_id or first.agent_id,
                "permission_notice": first.origin == "permission_prompt",
            })
        prepared = prepare_opening(ask=ask, tool_name=tool)
        # A reminder names no tool, so the list's card keeps the tool the screen named.
        named = (isinstance(payload, Notification) and placeholder.source == "agent_view"
                 and placeholder.kind == prepared.kind)
        # An agent list's card becomes this hook's card, which later hooks settle.
        placeholder.source = "hook"
        placeholder.kind = prepared.kind
        placeholder.summary = placeholder.summary if named else prepared.summary
        placeholder.grant = prepared.grant.model_dump(mode="json") if prepared.grant else None
        placeholder.draft_pr = prepared.draft_pr.model_dump(mode="json") if prepared.draft_pr else None
        placeholder.questions = [question.model_dump(mode="json") for question in prepared.questions]
        placeholder.plan = prepared.plan
        placeholder.estimate_text = prepared.estimate_text
        placeholder.answerable_in = prepared.answerable_in
        placeholder.hook_match = mark.model_copy(update={"enriched": True}).model_dump(mode="json")
        if receipt is not None:
            db.add(receipt)
        changes.enriched = True
        if "inbox" in prepared.answerable_in:
            changes.wait = hold
        return
    admitted, changes.opened = record_opening_in_transaction(
        db=db, ask=ask, user_id=scope.user_id, project_id=scope.project_id, source="hook", tool_name=tool,
        launch_seq=scope.launch_seq, source_event_id=payload.elicitation_id if isinstance(payload, Elicitation) else None,
        hook_match=mark.model_dump(mode="json"),
    )
    if changes.opened and admitted is not None and "inbox" in admitted.answerable_in:
        changes.wait = hold
