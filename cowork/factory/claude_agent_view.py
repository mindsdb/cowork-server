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
  as answered in the Terminal. A card that only Claude Code's reminder of a
  dialog opened closes on the next row that waits for nothing, though no poll
  saw its dialog, unless the screen showed a dialog while the card was open.
  Only Claude Code's own
  dialogs show on screen: an
  ask a hook opened whose answer Claude Code can't have taken yet and whose tool
  hasn't reported, the list's own card, or a sent answer whose prompt may still
  show (``_on_screen``). A sent answer still shows for 1 second after the
  send, and an allow for 5. A release before Claude Code 2.1.350 waits for
  every PermissionRequest hook before it applies an answer
  (``hooks_hold_answers``), so another hook can hold the prompt for as long as
  it runs, and on such a release a sent answer also shows while the newest
  reading, taken after the send, shows a dialog the ask can be and no read
  since the send found none (``ScreenSeen.holds_answer``). An ask whose tool
  the screen's label clearly is not (``AskDialog.ruled_out``) shows nothing
  there either, as a subagent's request that Claude Code queues behind the
  writer's dialog. Only a reading a poll took once the ask opened speaks for
  it, since one kept through failed reads can be of the dialog before.
  A submitted sign-off, a Cowork tool call's card, or an answer Claude Code
  already took shows nothing there.
- A dialog that blocks the agent on the tab's screen, as desktop main reads it
  (``AgentViewScreen``), opens the same Terminal-only ask when it shows on two
  polls in a row and no open ask can be it, so a hook's own ask comes first. A
  permission dialog opens it whatever the row says, and an ``unreadable`` one
  only while the row waits for something other than a slash command's panel
  (``SLASH_PANEL``). A permission dialog's ask names its tool, and so does a
  card Claude Code's reminder opened for it. A poll whose screen read failed
  leaves the key out and keeps the last reading, and so does a poll whose
  screen shows a view desktop main recognizes over the dialog, such as Claude
  Code's transcript view; after two such polls in a row the screen counts as
  unknown, so the row decides alone again (``SCREEN_MISSES_UNKNOWN``). A poll
  whose tab has no screen to read (no
  mirror, a dropped mirror or a host that is gone) posts a null screen with
  ``screen_lost``, and the screen counts as unknown at once; any other null
  screen is a read that found no dialog. Two readings show the same dialog
  unless they name two different tools, where neither label is the other cut
  short with Claude Code's "…", or one shows none, or the later permission
  reading's header names another agent (``AgentViewScreen.agent``): a name
  before or after a reading whose header showed none, which is the writer's
  own dialog, as a teammate's dialog of the same tool after the writer's or the
  writer's after a teammate's, or two names that differ once blanks are
  dropped, where neither is the other cut short with "…" (``same_agent``). A
  reading whose header was off the top of the screen, or whose name didn't read
  (``AgentViewScreen.header_shown``), names no agent and says nothing, so it
  parts nothing from a name, and the held reading keeps the name
  (``same_dialog``, ``_fuller``); but when a name after headless readings
  differs from the agent of the readings before them, the new dialog showed
  from the first headless reading (``ScreenSeen.headless_from``). A read of no
  dialog ends a headless run, so a name after it parts from the headless
  dialog. So a
  redraw that reads ``unreadable`` or a label the window cut changes nothing,
  and the screen counts as changed only once a new dialog, or none, shows on
  two polls in a row (``_Step.held_screen``). A reading of no dialog, or a
  failed read, under a row that works or idles, after a waiting row, needs no
  second poll: the row says the dialog it waited on is gone, and a row that
  waits again waits on a new one (``_Step.released``). A permission reading and
  an ``unreadable`` one show two dialogs, though, once the row's wait says so:
  an ``unreadable`` reading while the row waits for something other than
  "permission prompt", or a permission reading after rows that did, or an
  ``unreadable`` reading once the turn ended (``_Step.new_kind``). The list's
  card, and a card only a reminder opened, stays while the screen holds a
  dialog, and closes as answered in the Terminal once the screen holds another
  dialog, or holds none by a row that moved on or by readings of no dialog,
  unless a waiting row says the agent still waits. Two readings of no dialog in
  a row close a card a waiting row showed. The list's own card, and a
  reminder's card under a row that waits for nothing, need
  ``SCREEN_CLEARS_GONE`` when no waiting row showed them, since a view desktop
  main doesn't recognize can hide the dialog from two reads; a reminder's card
  with no row needs ``SCREEN_CLEARS_FOR_GOOD``, more than a view usually hides.
  A card those readings alone closed, after either count, opens again, the
  same card with its first opened_at, once the same dialog shows again within
  ``SCREEN_REOPEN_POLLS`` polls, and so does a card the base's rules closed
  while the screen was lost once the screen is back. Either reopens only for
  a permission dialog that names no agent and draws its header as it did
  before it hid (``ScreenSeen.drawn``): a header that showed then and is off
  the screen or cut now, or the reverse, is another agent's dialog, as a
  subagent's tall one after the writer's, whose call never reaches the
  writer's session file. That file, noted from any writer hook, must hold no
  call of the label's tool made since the dialog hid, or for a lost screen
  since the last read before the loss, and must still hold the dialog's own
  call with no result, since Claude Code writes the rejection of a No at once;
  a dialog with no header reopens only while no subagent's own file holds a
  call of the label's tool made since with no result (``_Step._shows_again``);
  and nothing may have moved past the dialog: a
  report, a turn end, an idle row, another dialog or a newer card
  (``_Step._reopen_cleared``). A session file that isn't known, or a new call
  in it, can't tell the dialog from the next one, as the agent's own retry after
  a No, so the close stands and the next dialog gets its own card. A reading of
  the dialog shown again also marks the screen (``ScreenSeen.reshown_at``), so
  the readings of no dialog before it no longer say the dialog went. A
  screen that lost its held dialog only by turning unknown or lost
  (``ScreenSeen.went_unread``) says nothing of the dialog, so it closes a card
  no waiting row showed only once a tool its dialog's label allows reported
  from the dialog's agent, or the turn ended, as a Stop or the Interrupt of an
  Esc on the dialog says (``_Step._moved_past``). While desktop main says the
  screen is lost, the card follows the base's rules: a reminder's card closes
  at a row that waits for nothing (``_Step._screen_saw_dialog``), and a card
  only the screen opened, which those rules never open, expires unless a
  waiting row showed it (``_Step._drop_unbacked``). Keeping that card until the
  turn's end would leave it open for good after a command that never ends. No
  time closes a card. The
  dialog is another agent's
  when its card's hook named one or a permission reading's header names one,
  and otherwise the writer's, so only that agent's reports count; a report's
  ``agent_type`` must match the header's name (``moved_past_dialog``). A
  writer's report doesn't count while the writer's session file still holds an
  earlier call of the label's tool with no result, which the dialog can still
  ask about (``_writer_call_waits``). A hook's ask takes over
  neither card while the screen's label rules the hook's tool out: the card
  stays the dialog's on screen, and the hook opens its own ask
  (``claude_permission_asks._screen_rules_out``). Claude Code sends one
  ``permission_prompt`` reminder per dialog, and only of the dialog on screen,
  so a reminder that names another agent than a card an earlier reminder
  opened or took over is of a new dialog, unless the screen held one dialog
  all along and the named agent's own file shows it made no call, and one
  that finds open only cards of its own agent is of a new dialog once
  something says the card's dialog went since its reminder, or since the
  screen's readings opened the card again: a read of no dialog, a reading of
  another dialog, a row that moved on (``ScreenSeen.parted_at``), a row that
  waits for nothing while no view may have covered the dialog, or after the
  read that followed the view for a reminder too late to be the dialog's sent
  again, or for one that the file of the agent whose dialog the screen reads
  shows waits on a call made after the view's last covered poll and before the
  reminder's dialog surely showed (``claude_permission_asks._call_files``,
  ``ScreenSeen.unwaited_at``, ``ScreenSeen.covered_at``,
  ``ScreenSeen.uncovered_at``), or a report or turn end that moved past it. Those
  cards close as answered in the Terminal, and the reminder opens its own card,
  named after the tool a screen reading taken just before it shows
  (``claude_permission_asks._of_new_dialog``). A failed read, an unknown screen
  and a lost one say nothing, so with nothing else the reminder joins the card:
  no reminder Claude Code 2.1.355 sends names its agent, a teammate's or a
  subagent's included, and Claude Code plausibly reminds of a dialog again once
  it draws the dialog after a view (``claude_permission_asks._dialog_went``).
- On a release before Claude Code 2.1.350, a permission prompt that still
  shows 5 seconds after the window's allow of the oldest open wait, the one on
  screen, with no hook since but Claude Code's reminder of that prompt, sends
  that ask back to the Terminal, once. A later release applies the allow at
  once, so a prompt that shows after it is a new dialog with its own card.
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

import os
import re
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from functools import cached_property
from pathlib import Path
from threading import Lock
from typing import NamedTuple
from uuid import uuid4

import sqlalchemy as sa
from sqlmodel import Session, col, select

from cowork.factory.ask_broker import (
    awaits_draft_pr_call, finish_in_transaction, get_ask_broker, open_waits, prompt_gone_in_transaction,
    record_opening_in_transaction, reopen_tab_card_in_transaction, return_to_tab_in_transaction,
)
from cowork.factory.ask_records import Ask, AskKind, HookMatch
from cowork.factory.claude_hook_watch import open_window, policy_at
from cowork.factory.claude_tool_buckets import CLAUDE_BUILTIN_TOOLS
from cowork.factory.claude_transcript import TranscriptUnreadable, read_transcript_calls, transcript_conversation
from cowork.factory.claude_trust import named_wait_folders, wait_folders
from cowork.factory.contract import (
    AgentViewAnswer, AgentViewPoll, AgentViewRow, AgentViewScreen, AgentViewSession, AgentViewStatus, AgentViewTurn,
    parse_release,
)
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.events import (
    AdapterDegraded, AdapterDegradedData, SessionTrustPending, SessionTrustPendingData, TurnEnded, TurnEndedData,
    ToolUsedData, TurnStarted, TurnStartedData,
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
from cowork.factory.session_state import SessionProjection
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
#: How many polls in a row may leave the screen out before the screen counts as unknown, as from a desktop that posts
#: no screen, so the agent list's row decides alone again.
SCREEN_MISSES_UNKNOWN = 2
#: How many polls in a row must read no dialog before the readings alone close a card no waiting row showed. Two polls
#: already say the held dialog went, but a view over the dialog that desktop main doesn't recognize can hide it for
#: two polls while it still waits, and a row that lags or a list that failed says nothing then. They close the list's
#: own card and a reminder's card under a row that waits for nothing; a reminder's card with no row waits for
#: ``SCREEN_CLEARS_FOR_GOOD``. A card these readings closed opens again when its dialog shows again before anything moved
#: past it (``_Step._reopen_cleared``).
SCREEN_CLEARS_GONE = 3
#: How many polls after readings of no dialog alone closed a card (``SCREEN_CLEARS_GONE``, or ``SCREEN_CLEARS_FOR_GOOD``
#: for a reminder's card with no row) its dialog may show again and open the same card again (``_Step._reopen_cleared``).
#: A view over the dialog that hides it from four reads, the longest the grid holds, leaves one more read of no dialog
#: after the close, and the dialog shows on the poll after it. A dialog of the same tool that shows later is the next one, as the agent's own retry after a No in the
#: Terminal, or the writer's after a teammate's.
SCREEN_REOPEN_POLLS = 2
#: How many readings of no dialog in a row say the dialog went for good: more than a view over it hides
#: (``SCREEN_REOPEN_POLLS``). They close a reminder's card that no row speaks for, which the base's rules leave open for
#: good when no Stop comes, as after a command the Terminal let through that never ends. A card they close opens again
#: when its dialog shows again within ``SCREEN_REOPEN_POLLS`` polls, as after a view that hid it from five or six reads.
SCREEN_CLEARS_FOR_GOOD = SCREEN_CLEARS_GONE + SCREEN_REOPEN_POLLS
#: The ``waiting_for`` of Claude Code's own permission dialog.
PERMISSION_PROMPT = "permission prompt"
#: The ``waiting_for`` Claude Code 2.1.355 gives only while a panel the user's own slash command opened shows, which
#: blocks no turn and asks nothing of the user.
SLASH_PANEL = "dialog open"
#: The first Claude Code release that applies the first answer to a permission prompt at once. An earlier release
#: waits for every PermissionRequest hook before it applies an answer, so another hook of the user's can hold an
#: answered prompt on screen.
CLAUDE_CODE_FIRST_ANSWER_VERSION = "2.1.350"
#: What sets a connector's name off from its tool's title in an MCP tool's label.
_MCP_LABEL_MARK = " — "
#: What ends a label the window's width cut short.
_CUT_MARK = "…"


def hooks_hold_answers(harness_version: str | None) -> bool:
    """Whether a launch of this Claude Code release waits for every PermissionRequest hook before it applies an
    answer, so another hook of the user's can hold an answered prompt on screen. A missing or other reading counts as
    a current release, which applies the first answer at once."""
    release, first = parse_release(harness_version), parse_release(CLAUDE_CODE_FIRST_ANSWER_VERSION)
    return release is not None and first is not None and release < first


def _raw_label(screen: AgentViewScreen | None) -> str | None:
    """The tool label of a permission reading as desktop main posted it; None for any other reading."""
    if screen is None or screen.dialog != "permission" or not screen.tool:
        return None
    return screen.tool


def _label(screen: AgentViewScreen | None) -> str | None:
    """The tool label of a permission reading, without the mark of a cut; None for any other reading."""
    raw = _raw_label(screen)
    if raw is None:
        return None
    return raw.removesuffix(_CUT_MARK) or None


def _cut_from(short: str, long: str) -> bool:
    """Whether the label ``short`` is ``long`` cut short. Claude Code ends a label the window cuts with ``_CUT_MARK``.
    A label that only starts another, as "Linear — Create issue" starts "Linear — Create issue comment", names another
    tool. Desktop main cuts a label at ``AGENT_VIEW_SCREEN_TOOL_MAX_CHARS`` characters with no mark, which no reading
    can be longer than, so two readings it cut are equal."""
    return short.endswith(_CUT_MARK) and long.removesuffix(_CUT_MARK).startswith(short.removesuffix(_CUT_MARK))


def _agent_key(name: str) -> str:
    """An agent's name as a header draws it, with no blanks and no mark of a cut: desktop main joins the words of a
    name the header wraps with a blank, as "general- purpose" or "general-purpo se" for a name Claude Code breaks
    mid-word."""
    return "".join(name.split()).removesuffix(_CUT_MARK)


def same_agent(one: str, other: str) -> bool:
    """Whether two agent names, as a header draws them or as a hook's ``agent_type`` gives them, can name the same
    agent: they are equal once blanks are dropped (``_agent_key``), or one is cut short with Claude Code's "…" and
    starts the other, as "general-pur…" starts "general-purpose". A name that only starts another, as "worker1"
    starts "worker10", names another agent."""
    first, second = _agent_key(one), _agent_key(other)
    if first == second:
        return True
    (short, short_key), (_, long_key) = sorted(((one, first), (other, second)), key=lambda pair: len(pair[1]))
    return short.rstrip().endswith(_CUT_MARK) and long_key.startswith(short_key)


def _new_agent(earlier: AgentViewScreen, later: AgentViewScreen) -> bool:
    """Whether the permission reading ``later`` names another agent than the permission reading ``earlier`` of the
    same tool (``AgentViewScreen.agent``). A writer's dialog draws no name under a header that shows, so a reading
    whose header showed with no name is the writer's, and a name before or after it is a teammate's or a subagent's
    dialog. A reading whose header was off the top of the screen, or whose name couldn't be read
    (``AgentViewScreen.header_shown``), says nothing of the agent, so it parts nothing from a name. Two names differ
    only when neither can be the other (``same_agent``)."""
    if earlier.dialog != "permission" or later.dialog != "permission":
        return False
    if earlier.agent is not None and later.agent is not None:
        return not same_agent(earlier.agent, later.agent)
    unnamed, named = (earlier, later) if earlier.agent is None else (later, earlier)
    return named.agent is not None and unnamed.header_shown


def same_dialog(earlier: AgentViewScreen, later: AgentViewScreen) -> bool:
    """Whether the reading ``later`` can show the same dialog as the reading ``earlier``, each showing one. A redraw
    can read a dialog as ``unreadable``, a read can miss the label, and a narrow window cuts it (``_cut_from``), so
    only two labels where neither is the other cut short say the dialog changed, or a later permission reading whose
    header names another agent (``_new_agent``), as a teammate's dialog of the same tool after the writer's."""
    if _new_agent(earlier, later):
        return False
    first, second = _raw_label(earlier), _raw_label(later)
    if first is None or second is None or first == second:
        return True
    return _cut_from(first, second) or _cut_from(second, first)


def _same_reading(earlier: AgentViewScreen | None, later: AgentViewScreen | None) -> bool:
    """Whether two readings show the same dialog (``same_dialog``), or both show none."""
    if earlier is None or later is None:
        return earlier is None and later is None
    return same_dialog(earlier, later)


def _fuller(held: AgentViewScreen, new: AgentViewScreen) -> AgentViewScreen:
    """Of two readings of the same dialog, the one that says more: a longer label, or a permission dialog over an
    unreadable one, with the longer agent's name either reading drew (``_agent_key``), and the header shown when
    either reading showed it (``AgentViewScreen.header_shown``), so a dialog keeps its agent, or that it is the
    writer's, while its header is off the screen."""
    held_label, new_label = _label(held), _label(new)
    longer = new_label is not None and (held_label is None or len(new_label) > len(held_label))
    if longer or (held.dialog == "unreadable" and new.dialog == "permission"):
        fuller, other = new, held
    else:
        fuller, other = held, new
    if fuller.dialog != "permission":
        return fuller
    names = [reading.agent for reading in (fuller, other) if reading.dialog == "permission" and reading.agent]
    agent = max(names, key=lambda name: len(_agent_key(name))) if names else None
    shown = fuller.header_shown or (other.dialog == "permission" and other.header_shown)
    if (agent, shown) == (fuller.agent, fuller.header_shown):
        return fuller
    return fuller.model_copy(update={"agent": agent, "header_shown": shown})


def label_can_be(label: str, tool: str) -> bool:
    """Whether a permission dialog whose screen label is ``label`` can be the dialog of the tool a hook names. Desktop
    main labels a built-in tool's dialog with the tool's own name (``CLAUDE_BUILTIN_TOOLS``), such as ``Bash`` under
    "Bash command", and an MCP tool's with its connector's name and its tool's title joined by ``_MCP_LABEL_MARK``.
    Two different built-in names clearly differ, and so do a built-in name and an MCP tool. Claude Code 2.1.355 draws a
    Write over an existing file under "Overwrite file" with "Do you want to overwrite …?", which desktop main labels
    ``Write``, so an ``Edit`` label rules out a Write and the reverse. A connector's title can't be matched to its
    tool's name reliably, but its name can (``_connector_can_be``), so an MCP label can be any tool of its
    connector. A label the window cut short with "…" can be only a tool whose label it starts: a built-in tool's
    own name (``_cut_from``), or a connector's name for a label cut before ``_MCP_LABEL_MARK``, as "Linear Workspa…"
    can be only a tool of a connector whose name starts so. A built-in tool's title can draw its name in words, as
    "Web Search" for ``WebSearch``, so a cut built-in label is matched with its blanks dropped."""
    builtin_label = label in CLAUDE_BUILTIN_TOOLS
    if tool.startswith("mcp__"):
        return not builtin_label and _connector_can_be(label, tool)
    if builtin_label:
        return label == tool
    if label.endswith(_CUT_MARK) and _MCP_LABEL_MARK not in label:
        return _cut_from("".join(label.split()), tool)
    return _MCP_LABEL_MARK not in label


def _name_key(name: str) -> str:
    """A connector's name as Claude Code puts it in its tools' names, lower-cased: each character other than a
    letter, a digit, ``_`` or ``-`` becomes ``_``, and a run of ``_`` becomes one."""
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9_-]", "_", name.casefold())).strip("_")


def _connector_can_be(label: str, tool: str) -> bool:
    """Whether an MCP dialog's label can name a tool of the connector in the MCP tool name ``tool``. Claude Code names
    an MCP tool ``mcp__<server>__<tool>``, with the server's name made safe, as "claude.ai Linear" becomes
    ``claude_ai_Linear``, and labels its dialog with the server's name, less the "claude.ai " of a claude.ai
    connector, before ``_MCP_LABEL_MARK``. A label the window cut before the mark, as "Linear Workspa…", names the
    start of the connector's name, so its start, made safe, has to start a part of the tool's name. Any other label
    with no mark names no connector, so it can be any. The test is loose on purpose: the label's connector, made safe,
    only has to be a whole part of the tool's name, so a connector that the name's rules change in some other way
    never rules out its own tool."""
    connector, mark, _ = label.partition(_MCP_LABEL_MARK)
    tool_key = f"_{_name_key(tool.removeprefix('mcp__'))}_"
    if not mark and connector.endswith(_CUT_MARK):
        start = _name_key(connector.removesuffix(_CUT_MARK))
        return not start or f"_{start}" in tool_key
    key = _name_key(connector)
    if not mark or not key:
        return True
    return f"_{key}_" in tool_key


@dataclass(frozen=True)
class AskDialog:
    """The dialog a hook's ask stands for, as the screen can show it: the tool its hook named, and whether desktop main
    reads that dialog as ``unreadable``, as for an elicitation, AskUserQuestion and ExitPlanMode."""

    tool: str | None
    unreadable: bool

    @classmethod
    def of(cls, wait: AskRow) -> AskDialog:
        """The dialog of an open ask a hook opened."""
        return cls(tool=HookMatch.model_validate(wait.hook_match).tool, unreadable=wait.kind in ("question", "plan_review"))

    def ruled_out(self, screen: AgentViewScreen | None) -> bool:
        """Whether the screen names a tool this dialog clearly can't be (``label_can_be``). An elicitation names no
        tool, and its dialog never shows a permission label."""
        label = _raw_label(screen)
        if label is None:
            return False
        if self.tool is None:
            return self.unreadable
        return not label_can_be(label, self.tool)

    def held_by(self, screen: AgentViewScreen | None) -> bool:
        """Whether the screen shows a dialog this can be: a permission dialog that doesn't rule it out, or an
        unreadable one for a dialog desktop main reads so."""
        if screen is None or self.ruled_out(screen):
            return False
        return screen.dialog == "permission" or self.unreadable


@dataclass(frozen=True)
class ScreenSeen:
    """What the newest polls of a launch read off its tab's screen."""

    #: The newest reading; a poll whose read failed keeps the one before.
    latest: AgentViewScreen | None = None
    #: The dialog the screen showed on two polls in a row, kept until another one, or none, does
    #: (``_Step.held_screen``). A read of no dialog after a held dialog whose header never showed marks the held
    #: reading's header shown, so it takes no name after that read (``_new_agent``).
    held: AgentViewScreen | None = None
    #: When a poll last read the screen and found no dialog; None when none did.
    cleared_at: datetime | None = None
    #: When the newest reading started to show a dialog other than the reading before it, or none; None before any
    #: reading.
    changed_at: datetime | None = None
    #: When a poll took the newest reading; None before any reading.
    read_at: datetime | None = None
    #: How many polls in a row left the screen out, as when desktop main's read timed out. From
    #: ``SCREEN_MISSES_UNKNOWN`` on, the screen counts as unknown: no reading, held or newest, speaks for it.
    missed: int = 0
    #: The dialog the screen held last, while it holds none, as the readings of no dialog, a release
    #: (``_Step.released``) or the screen turning unknown left it: the dialog the screen holds next counts as a change
    #: from it (``_Step._screen_moved``), and only a report of a tool its label allows moves the agent past it
    #: (``_Step._moved_past``).
    went: AgentViewScreen | None = None
    #: When the screen last stopped holding a dialog: the poll of the first of the readings of no dialog that took its
    #: place, the poll whose row released it (``_Step.released``), or the poll from which the screen counts as
    #: unknown or lost; None while no held dialog went. A card that opened before then stood for that dialog.
    gone_at: datetime | None = None
    #: Whether the held dialog went at ``gone_at`` only because the screen turned unknown or lost, which says nothing
    #: of the dialog, rather than by readings of no dialog or a row that moved on. Readings of no dialog later settle
    #: it (``clears``).
    went_unread: bool = False
    #: Whether the newest poll said the tab had no screen to read (``AgentViewSession.screen_lost``).
    lost: bool = False
    #: When a poll last said the dialog on screen went: a reading of another dialog than the one the screen showed
    #: last (``same_dialog``) or of a new kind (``_Step.new_kind``), or a row that moved on from a wait or waits for
    #: something else. A failed read, an unknown screen and a lost one say nothing, and a reading of no dialog is
    #: ``cleared_at``.
    parted_at: datetime | None = None
    #: When a poll last read the screen and found no dialog while no listed row said the agent waits. A read of no
    #: dialog under a waiting row is a view over the dialog, since the agent still waits on one.
    unwaited_cleared_at: datetime | None = None
    #: When a poll last listed a row that waits for nothing, which upstream's rule reads as the Terminal's answer of a
    #: dialog only a reminder reported (``_Step._reminded_dialog_gone``).
    unwaited_at: datetime | None = None
    #: When a poll last left the screen out, as desktop main does under Claude Code's transcript view (Ctrl+O), or
    #: read again the dialog that readings of no dialog hid (``reshown_at``): a view may have covered the dialog then,
    #: and Claude Code plausibly reminds of a dialog again once it draws again.
    covered_at: datetime | None = None
    #: When the first poll after ``covered_at`` read the screen; None while no poll did since the newest cover. The
    #: dialog drew again by that read, so a row that waits for nothing after it speaks for the dialog again, for a
    #: reminder too late to be the dialog's sent again after the view (``claude_permission_asks._dialog_went``).
    uncovered_at: datetime | None = None
    #: When a poll last read again the writer's dialog that the readings of no dialog before it hid, with nothing that
    #: moved past it (``_Step._shows_again``): those readings were a view over the dialog, so they say nothing of it.
    reshown_at: datetime | None = None
    #: How many polls in a row read the screen and found no dialog, a failed read between them aside. A card no
    #: waiting row showed closes on readings alone only from ``SCREEN_CLEARS_GONE`` of them (``_Step._screen_moved``).
    clears: int = 0
    #: When the newest reading's run of permission readings of one dialog with its header off the screen
    #: (``AgentViewScreen.header_shown``) began; None when the newest reading showed its header or no permission
    #: dialog. Such a reading can't tell another agent's dialog from the one before it, so when a reading that shows
    #: the header names another agent, its dialog showed from the run's first reading (``changed_at``).
    headless_from: datetime | None = None
    #: Whether the held reading's header, or while none is held that of the dialog that went (``went``), shows only
    #: because a read of no dialog ended its run of headless readings and marked it shown (``held``), with no reading
    #: since that drew it. Claude Code drew no header for that dialog (``drawn``).
    header_marked: bool = False

    def drawn(self, reading: AgentViewScreen) -> AgentViewScreen:
        """The held reading, or the dialog that went (``went``), with its header as Claude Code drew it: not shown when
        only a read of no dialog marked it shown (``header_marked``)."""
        if not self.header_marked or reading.dialog != "permission" or not reading.header_shown:
            return reading
        return reading.model_copy(update={"header_shown": False})

    @property
    def last_drawn(self) -> AgentViewScreen | None:
        """The dialog the screen holds, else the newest reading, else the dialog it held last (``went``), with its
        header as Claude Code drew it (``drawn``); None when the screen showed no dialog yet."""
        if self.held is None and self.latest is not None:
            return self.latest
        reading = self.held or self.went
        return None if reading is None else self.drawn(reading)

    @property
    def shown(self) -> AgentViewScreen | None:
        """The newest reading, with the label and the agent the held reading of the same dialog adds (``_fuller``);
        None when the newest reading shows no dialog."""
        if self.latest is None or self.held is None or not same_dialog(self.held, self.latest):
            return self.latest
        return _fuller(self.held, self.latest)

    def holds_since(self, at: datetime) -> bool:
        """Whether the screen held one dialog all along since ``at``: it holds a dialog now (``held``), which showed
        from ``at`` or before, and no read since found no dialog or another one (``cleared_at``, ``parted_at``)."""
        return (self.held is not None and self.changed_at is not None and self.changed_at <= at
                and (self.cleared_at is None or self.cleared_at < at)
                and (self.parted_at is None or self.parted_at < at))

    def since(self, at: datetime) -> AgentViewScreen | None:
        """The newest reading when a poll took it at ``at`` or later; None when no poll read the screen since then, as
        when the reads after it failed, or when the reading shows no dialog."""
        return self.latest if self.read_at is not None and self.read_at >= at else None

    def shows(self, dialog: AskDialog, *, since: datetime) -> bool:
        """Whether the screen showed a dialog ``dialog`` can be all along since ``since``: no read since then found
        none, neither the newest reading nor the held one rules it out, and one of them shows a dialog it can be
        (``AskDialog.held_by``)."""
        if self.cleared_at is not None and self.cleared_at >= since:
            return False
        if dialog.ruled_out(self.latest) or dialog.ruled_out(self.held):
            return False
        return dialog.held_by(self.latest) or dialog.held_by(self.held)

    def holds_answer(self, dialog: AskDialog, *, sent_at: datetime) -> bool:
        """Whether the screen still shows the dialog of an answer sent at ``sent_at``: no read since the send found no
        dialog, and the newest reading, which a poll took after the send, shows a dialog the ask can be
        (``AskDialog.held_by``). The held reading doesn't count, since the dialog that follows the answer, which can
        read ``unreadable``, keeps it."""
        if self.cleared_at is not None and self.cleared_at >= sent_at:
            return False
        return dialog.held_by(self.since(sent_at))


@dataclass(frozen=True)
class _ClearedCards:
    """The Terminal cards that closed while their dialog may still show: readings of no dialog alone closed them
    (``SCREEN_CLEARS_GONE``), which a view over the dialog can't be told from, or they closed while desktop main had
    lost the screen (``lost``), by the base's rules (``_Step._drop_unbacked``, ``_Step._moved_on``). It holds the cards,
    the dialog they stood for, from when a new call or a report says the next dialog came, and when they closed."""

    ask_ids: frozenset[str]
    #: The dialog, with its header as Claude Code drew it (``ScreenSeen.drawn``).
    dialog: AgentViewScreen
    #: From when a new call of the label's tool, or anything that moved past the dialog, says the dialog that shows
    #: again is the next one (``_Step._shows_again``): the first of the readings of no dialog that closed the cards
    #: (``ScreenSeen.gone_at``), or, for cards that closed while desktop main had lost the screen, the last poll that
    #: read the screen before then (``ScreenSeen.read_at``). A call between that read and the poll that lost the
    #: screen, as the agent's own retry after a No, opens a dialog no read saw.
    since: datetime
    closed_at: datetime
    #: Whether a hook named a subagent or a teammate as the cards' dialog's agent (``_tab_card_agent``).
    agent: bool
    #: Whether the cards closed while desktop main had lost the screen, rather than by readings of no dialog.
    lost: bool = False
    #: How many polls came since the poll that closed the cards.
    polls: int = 0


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
    #: What the polls of this launch read off the tab's screen so far.
    screen: ScreenSeen = ScreenSeen()
    #: What the newest waiting row of this launch waited for, as one line; None before any row waited.
    last_waiting_for: str | None = None
    #: The cards readings of no dialog alone closed last, until their dialog shows again or something moved past it.
    cleared: _ClearedCards | None = None


class AgentViewTracker:
    """One store's memory between polls. Change it only under the store's writer lock."""

    def __init__(self, *, started_at: datetime) -> None:
        #: When this sidecar process started following the store.
        self.started_at = started_at
        #: Keys the gap each sidecar start stores once per open session.
        self.start_id = uuid4().hex
        self.seen: dict[str, _Seen] = {}
        #: The writer's session file of each session, with the launch whose newest hook named it (``note_transcript``).
        self.transcripts: dict[str, tuple[int, str]] = {}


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
                                    changed: set[datetime], received_at: datetime) -> bool:
    """Name newly identified coverage gaps, and return whether the launch had any window to correct. Closed windows
    never change the current Agents row."""
    windows = session.exec(select(ClaudeHookWindow).where(
        ClaudeHookWindow.session_id == launch.session_id, ClaudeHookWindow.launch_seq == launch.seq,
    ).order_by(ClaudeHookWindow.began_at)).all()
    if not windows:
        return False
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
    return True


def note_transcript(*, db_uri: str, session_id: str, launch_seq: int, path: str | None) -> None:
    """Keep the writer's session file that a hook of the session's launch named (``transcript_path``), which
    ``moved_past_dialog`` reads for the polls. Call it under the store's writer lock, with the writer's own hooks
    only."""
    if path is not None and transcript_conversation(path) is not None:
        agent_view_tracker(db_uri=db_uri).transcripts[session_id] = (launch_seq, path)


def _writer_transcript(*, db_uri: str, session_id: str, launch_seq: int) -> str | None:
    """The writer's session file a hook of this launch named; None when no hook of it did since this sidecar process
    started."""
    noted = agent_view_tracker(db_uri=db_uri).transcripts.get(session_id)
    return noted[1] if noted is not None and noted[0] == launch_seq else None


def _writer_call_waits(path: str, *, made_by: datetime, label: str | None, reported: str | None) -> bool:
    """Whether the writer's session file at ``path`` holds a call made at ``made_by`` or before, of a tool the dialog's
    label allows (``label_can_be``), other than the ``reported`` one, that has no result yet. Claude Code writes the
    model's call before it asks about it and its result only once the call ran, so such a call can be the one the
    writer's dialog still asks about, while a parallel call of the same tool runs beside the dialog and reports. A
    file that is missing, can't be read now or isn't a Claude Code session file says nothing."""
    if transcript_conversation(path) is None:
        return False
    try:
        calls = read_transcript_calls(path)
    except TranscriptUnreadable:
        return False
    if calls is None:
        return False
    return any(use_id != reported and use_id not in calls.results and use.at <= made_by
               and (label is None or label_can_be(label, use.name)) for use_id, use in calls.uses.items())


def _writer_called_since(path: str, *, since: datetime, label: str | None) -> bool | None:
    """Whether the writer's session file at ``path`` holds a call made after ``since`` of a tool the dialog's label
    allows (``label_can_be``). Claude Code writes the model's call before it asks about it, so such a call is a dialog
    that opened after ``since``. None when the file is missing, can't be read now or isn't a Claude Code session file,
    which says nothing."""
    if transcript_conversation(path) is None:
        return None
    try:
        calls = read_transcript_calls(path)
    except TranscriptUnreadable:
        return None
    if calls is None:
        return None
    return any(use.at > since and (label is None or label_can_be(label, use.name)) for use in calls.uses.values())


class CallFiles(NamedTuple):
    """Which files can hold the model's call of the dialog a screen reads: the writer's session file, and the subagents'
    own files in the conversation's subagents folder (``claude_transcript.subagent_transcript``)."""

    writer: bool
    subagents: bool


def call_files(reading: AgentViewScreen | None) -> CallFiles:
    """Which files can hold the call of the dialog ``reading`` shows, its header as Claude Code drew it
    (``ScreenSeen.last_drawn``). A header that names an agent is a subagent's or a teammate's dialog, whose call never
    reaches the writer's file, and a header that showed and names none is the writer's, whose call no subagent's file
    holds. A header off the screen or cut before " · from", or any other reading, says nothing of whose dialog it
    is."""
    if reading is None or reading.dialog != "permission":
        return CallFiles(writer=True, subagents=True)
    if reading.agent is not None:
        return CallFiles(writer=False, subagents=True)
    return CallFiles(writer=True, subagents=not reading.header_shown)


def call_waits_since(transcript: str | None, *, since: datetime, until: datetime, label: str | None,
                     files: CallFiles) -> bool:
    """Whether the writer's session file at ``transcript``, or a subagent's own file in the conversation's subagents
    folder beside it (``claude_transcript.subagent_transcript``), as ``files`` lets them, holds a call made after
    ``since`` and by ``until`` of a tool the label allows (``label_can_be``) that has no result yet. Claude Code writes
    each call before it asks about it and its result only once the call ran, so such a call waits on a dialog that
    opened after ``since``, or still runs. A file that is missing or can't be read now, and a folder that can't be
    listed, say nothing."""
    if transcript is None or transcript_conversation(transcript) is None:
        return False
    paths = [(transcript, False)] if files.writer else []
    if files.subagents:
        try:
            with os.scandir(Path(transcript).with_suffix("") / "subagents") as entries:
                paths += [(entry.path, True) for entry in entries
                          if entry.name.startswith("agent-") and entry.name.endswith(".jsonl")]
        except OSError:
            pass
    for path, subagent in paths:
        try:
            calls = read_transcript_calls(path, subagent=subagent)
        except TranscriptUnreadable:
            continue
        if calls is not None and any(
                since < use.at <= until and use_id not in calls.results
                and (label is None or label_can_be(label, use.name)) for use_id, use in calls.uses.items()):
            return True
    return False


def _turn_open(*, db: Session, launch: FactoryEventRow, turn_index: int) -> bool:
    """Whether this launch opened the turn and nothing stored its end."""
    assert launch.session_id is not None
    started = recorded_boundary(db, launch.session_id, turn_index, "turn.started", after_seq=launch.seq)
    return started is not None and recorded_stop(db, launch.session_id, turn_index) is None


def _reported(wait: AskRow) -> bool:
    """Whether the wait's tool already ran and reported, so its dialog is gone (``claude_permission_asks._settle``)."""
    return wait.hook_match is not None and HookMatch.model_validate(wait.hook_match).reported_tool_id is not None


def moved_past_dialog(db: Session, *, session_id: str, launch_seq: int, after: datetime,
                      reading: AgentViewScreen | None, agent: bool, transcript: str | None = None) -> bool:
    """Whether a turn end or a tool report the launch ``launch_seq`` stored after ``after`` says the agent moved past
    the dialog the screen read as ``reading``, whose label (``_label``) can be None. ``agent`` says a hook named a
    subagent or a teammate as the dialog's agent (``_tab_card_agent``).

    The dialog is another agent's when the hook said so, or when a permission reading's header names a teammate or a
    subagent (``AgentViewScreen.agent``). Otherwise it is the writer's: a writer's dialog draws no name, and neither
    does a tall dialog whose header is off the top of the screen, so a reading that names none leaves the hook's word
    standing. A stored turn end, such as a Stop or the Interrupt Claude Code fires for an Esc on the dialog
    (``permission_denied``), is the writer's, so it moves past the writer's dialog only. A tool report moves past the
    dialog when the dialog's label allows its tool (``label_can_be``), as the answered tool's does, and it comes from
    the dialog's agent: the writer's report for the writer's dialog, and another agent's for another agent's. Claude
    Code 2.1.355's header draws the name the agent's hooks give as ``agent_type`` (recordings r03, r09 and m3), so
    when both name one, they must match (``same_agent``); a report stored before ``ToolUsedData.agent_type`` names
    none, and any other agent's report counts for it. Another tool of the same agent's parallel calls, or another
    agent's tool, runs beside the dialog and moves past nothing.

    ``transcript`` is the writer's session file, when a hook named it. A writer's report doesn't count while that file
    holds another call made by ``after`` of a tool the label allows that hasn't run (``_writer_call_waits``): the
    writer's dialog can still ask about it, as when a read-only call beside it reports first."""
    label = _raw_label(reading)
    name = reading.agent if reading is not None and reading.dialog == "permission" else None
    named = agent or name is not None
    reports = db.exec(select(FactoryEventRow).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.seq > launch_seq,
        col(FactoryEventRow.kind).in_(("tool.used", "turn.ended")), FactoryEventRow.at > after,
    )).all()
    for report in reports:
        if report.kind == "turn.ended":
            if not named:
                return True
            continue
        used = ToolUsedData.model_validate(report.data)
        if (label is not None and not label_can_be(label, used.tool_name)) or used.from_agent != named:
            continue
        if name is not None and used.agent_type is not None and not same_agent(name, used.agent_type):
            continue
        if not used.from_agent and transcript is not None and _writer_call_waits(
                transcript, made_by=after, label=label, reported=used.tool_use_id):
            continue
        return True
    return False


def hook_ask_shows(wait: AskRow, *, at: datetime, held_on: ScreenSeen | None) -> bool:
    """Whether an open ask a hook opened can still be its dialog on the agent's screen at ``at``.

    Its tool hasn't reported (``_reported``), and its answer wasn't sent, or was sent within ``ANSWER_GRACE``, before
    Claude Code can have applied it. ``held_on`` is the tab's screen when its Claude Code release lets another hook
    hold an answered prompt there (``hooks_hold_answers``), and None otherwise. On such a release a sent answer, an
    allow or a deny, still shows while the screen shows its dialog (``ScreenSeen.holds_answer``). Otherwise a sent
    allow still shows for ``ALLOW_SETTLE`` after the send, and then only once ``_still_asks`` sent it back to the
    Terminal."""
    mark = HookMatch.model_validate(wait.hook_match)
    if mark.reported_tool_id is not None:
        return False
    if wait.sent_at is None or mark.terminal_reason == "still_asks" or at - wait.sent_at < ANSWER_GRACE:
        return True
    if held_on is not None and held_on.holds_answer(AskDialog.of(wait), sent_at=wait.sent_at):
        return True
    return wait.decision in ALLOWS and at - wait.sent_at < ALLOW_SETTLE


def _tab_card(wait: AskRow) -> bool:
    """Whether the open wait is a Terminal card that no hook holds and no tool report settles: the list's own, or one
    only Claude Code's reminder of a dialog opened (origin ``permission_prompt``), which a PermissionRequest that takes
    it over gives its own origin. The screen settles it."""
    if wait.source == "agent_view":
        return True
    return wait.source == "hook" and HookMatch.model_validate(wait.hook_match).origin == "permission_prompt"


def _tab_card_agent(card: AskRow) -> bool:
    """Whether a Terminal card (``_tab_card``) stands for a subagent's or a teammate's dialog: a card Claude Code's
    reminder opened, whose hook named that agent. The list's own card stands for the writer's dialog."""
    return card.source == "hook" and HookMatch.model_validate(card.hook_match).agent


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
    #: The cards readings of no dialog alone closed at this poll (``_screen_moved``).
    cleared: list[str] = field(default_factory=list)
    #: The cards the base's rules closed at this poll while desktop main had lost the screen (``_drop_unbacked``,
    #: ``_moved_on``).
    lost_closed: list[str] = field(default_factory=list)

    @property
    def session_id(self) -> str:
        return self.observed.session_id

    @property
    def read(self) -> bool:
        """Whether this poll read the tab's screen. Desktop main leaves ``screen`` out when the read failed, and an
        older desktop never posts it."""
        return "screen" in self.observed.model_fields_set

    @property
    def lost(self) -> bool:
        """Whether this poll said the tab had no screen to read (``AgentViewSession.screen_lost``), so its null screen
        says nothing of the dialog."""
        return self.read and self.observed.screen_lost

    @cached_property
    def row_moved(self) -> bool:
        """Whether this poll's row moved on from the wait the poll before showed: it works or idles after a waiting
        row, or waits for something else."""
        row, previous = self.observed.row, self.previous
        if row is None or previous is None or previous.status != "waiting":
            return False
        return row.status != "waiting" or previous.waiting_for != self.waiting_for

    @cached_property
    def screen(self) -> ScreenSeen:
        """What the polls of this launch read off the tab's screen, this one included. A poll whose read failed keeps
        the last reading.

        The held dialog stays while each new reading can show it (``same_dialog``), taking the reading that says
        more. A new dialog, or none, replaces it once it shows on this poll and the one before, so one stray reading
        changes nothing. A reading of no dialog, or a failed read, under a row that no longer waits, after a waiting
        row, releases the held dialog at once (``released``). Once ``SCREEN_MISSES_UNKNOWN`` polls in a row left the
        screen out, or at once when desktop main says the tab has no screen to read (``lost``), the screen counts as
        unknown and holds no reading, so the row decides alone, as before desktop main posted a screen; the time of
        the last reading stays, so the screen still settles the cards it opened (``_screen_moved``). The held dialog
        then went unread (``ScreenSeen.went_unread``) until two readings of no dialog in a row, or a row that moves
        on, say it went, and ``ScreenSeen.clears`` counts the readings of no dialog in a row."""
        before = self.previous.screen if self.previous is not None else ScreenSeen()
        row = self.observed.row
        parted_at = self.polled_at if self.row_moved else before.parted_at
        unwaited_at = self.polled_at if row is not None and row.status != "waiting" else before.unwaited_at
        covered_at = before.covered_at if self.read else self.polled_at
        uncovered_at = None if not self.read else before.uncovered_at
        if self.read and not self.lost and uncovered_at is None and before.covered_at is not None:
            uncovered_at = self.polled_at
        read_none = self.read and not self.lost and self.observed.screen is None
        unwaited_clear = read_none and (row is None or row.status != "waiting")
        signals = {"parted_at": parted_at, "unwaited_at": unwaited_at, "covered_at": covered_at,
                   "uncovered_at": uncovered_at, "reshown_at": before.reshown_at,
                   "unwaited_cleared_at": self.polled_at if unwaited_clear else before.unwaited_cleared_at}
        went_unread = True if before.held is not None else before.went_unread
        if self.released:
            cleared = self.read and not self.lost
            return ScreenSeen(
                cleared_at=self.polled_at if cleared else before.cleared_at, changed_at=self.polled_at,
                read_at=self.polled_at if cleared else before.read_at, missed=0 if self.read else before.missed + 1,
                went=before.held or before.went, gone_at=self.polled_at if before.held is not None else before.gone_at,
                lost=self.lost, clears=before.clears + 1 if cleared else 0, header_marked=before.header_marked,
                **signals,
            )
        if not self.read:
            missed = before.missed + 1
            if missed < SCREEN_MISSES_UNKNOWN:
                return replace(before, missed=missed, lost=False, **signals)
            return ScreenSeen(cleared_at=before.cleared_at, read_at=before.read_at, missed=missed,
                              went=before.held or before.went, went_unread=went_unread,
                              gone_at=self.polled_at if before.held is not None else before.gone_at,
                              header_marked=before.header_marked, **signals)
        if self.lost:
            return ScreenSeen(cleared_at=before.cleared_at, read_at=before.read_at, lost=True,
                              changed_at=self.polled_at if before.latest is not None else before.changed_at,
                              went=before.held or before.went, went_unread=went_unread,
                              gone_at=self.polled_at if before.held is not None else before.gone_at,
                              header_marked=before.header_marked, **signals)
        now = self.observed.screen
        if self.new_kind:
            # The row's wait says the dialog changed, which no two polls need to confirm.
            return ScreenSeen(latest=now, cleared_at=before.cleared_at, changed_at=self.polled_at,
                              read_at=self.polled_at, gone_at=before.gone_at,
                              **{**signals, "parted_at": self.polled_at})
        held, header_marked = before.held, before.header_marked
        same = self.previous is not None and _same_reading(before.shown, now)
        if held is not None and now is not None and same_dialog(held, now):
            held = _fuller(held, now)
            header_marked = header_marked and not (now.dialog == "permission" and now.header_shown)
        elif same:
            held = None if now is None else _fuller(before.latest, now)
            header_marked = header_marked if held is None else False
        elif (now is None and held is not None and held.dialog == "permission" and held.agent is None
              and not held.header_shown):
            # A read of no dialog ends a run of headless readings: a name after it is another agent's dialog, so the
            # held dialog takes no name from then on, as a writer's whose header showed.
            held, header_marked = held.model_copy(update={"header_shown": True}), True
        # A reading that names another agent than the dialog before, after readings of its dialog with the header off
        # the screen, shows a dialog that showed from the first of those readings.
        unheaded = (before.headless_from is not None and before.latest is not None and now is not None
                    and same_dialog(before.latest, now))
        if same and before.changed_at is not None:
            changed_at = before.changed_at
        else:
            changed_at = before.headless_from if unheaded else self.polled_at
        headless_from = None
        if now is not None and now.dialog == "permission" and not now.header_shown:
            headless_from = before.headless_from if unheaded else self.polled_at
        shown = before.held or before.latest or before.went
        if now is not None and shown is not None and not same_dialog(shown, now):
            signals["parted_at"] = self.polled_at
        # Readings, a new held dialog or two of no dialog in a row, say how the dialog before went.
        read_out = held is not None or before.held is not None or (now is None and same)
        return ScreenSeen(
            latest=now, held=held, cleared_at=self.polled_at if now is None else before.cleared_at,
            changed_at=changed_at, read_at=self.polled_at,
            went=None if held is not None else before.held or before.went,
            gone_at=changed_at if before.held is not None and held is None else before.gone_at,
            went_unread=False if read_out else before.went_unread,
            clears=before.clears + 1 if now is None else 0, headless_from=headless_from, header_marked=header_marked,
            **signals,
        )

    @cached_property
    def waiting_for(self) -> str | None:
        """What this poll's waiting row waits for, as one line; None unless the row waits."""
        row = self.observed.row
        return one_line_summary(text=row.waiting_for) if row is not None and row.status == "waiting" else None

    @cached_property
    def new_kind(self) -> bool:
        """Whether this poll reads another kind of dialog than the held one, or than the last reading when none is
        held, ``permission`` against ``unreadable``, while the row's wait says the dialog changed. ``same_dialog``
        takes the two kinds for one dialog, since a redraw can read a permission dialog as ``unreadable``, but the row
        waits for "permission prompt" (the ``waiting_for`` of every permission dialog and of a plan's) all the while.
        So an ``unreadable`` reading while the row waits for something else, as "input needed" for a form, is a new
        dialog, and so is a permission reading after rows that waited for something else. A permission dialog blocks
        the turn, so an ``unreadable`` reading after one once the turn ended (``_turn_over``) is a panel over the idle
        agent, a new dialog too."""
        previous, now, wait = self.previous, self.observed.screen, self.waiting_for
        if not self.read or previous is None or now is None:
            return False
        held = previous.screen.held if previous.screen.held is not None else previous.screen.latest
        if held is None or held.dialog == now.dialog:
            return False
        if now.dialog == "unreadable":
            return self._turn_over if wait is None else wait != PERMISSION_PROMPT
        return wait is not None and previous.last_waiting_for not in (None, PERMISSION_PROMPT)

    @property
    def _turn_over(self) -> bool:
        """Whether the agent's turn ended, so no dialog that blocks it can show: the row reads idle, or with no row,
        the launch's hooks stored the end of their newest turn."""
        row = self.observed.row
        if row is not None:
            return row.status == "idle"
        return self.hook is not None and not _turn_open(db=self.db, launch=self.launch, turn_index=self.hook.turn_index)

    @cached_property
    def released(self) -> bool:
        """Whether this poll read no dialog, or left the screen out as when the read timed out, under a listed row
        that works or idles, after a poll whose row waited. The row says the dialog it waited on is gone, so the
        screen holds it no longer, with no second poll to confirm it, and a row that waits again waits on a new
        dialog. A reading of no dialog while the row still waits can be a mirror desktop main lost, so it changes
        nothing held until it shows twice."""
        row, previous = self.observed.row, self.previous
        return ((not self.read or self.observed.screen is None) and row is not None and row.status != "waiting"
                and previous is not None and previous.status == "waiting")

    @property
    def held_screen(self) -> AgentViewScreen | None:
        """The dialog the screen showed on two polls in a row, kept until another one, or none, does."""
        return self.screen.held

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
        can't be told from a dialog that still shows, so its wait still counts.

        Only a release that waits for every PermissionRequest hook before it applies an answer
        (``hooks_hold_answers``) can leave an allowed prompt showing. A later release applies the allow at once, so a
        prompt that still shows after it is a new dialog, which gets its own card, and the allow stays with the
        Inbox."""
        if not hooks_hold_answers(self.launch.data.get("harness_version")):
            return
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

        An ask opened before this sidecar process started had no poll to show it waiting. Nor may the card of a dialog
        that only a reminder reported (``_reminded_dialog_gone``).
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
            row_said = row.ask_id in waited or row.opened_at < self.tracker.started_at
            if row_said or (self._reminded_dialog_gone(ask=row) and not self._screen_saw_dialog(since=row.opened_at)):
                finish_in_transaction(
                    session=self.db, row=row, state="answered_in_tab", source="agent_view", at=self.polled_at,
                )
                self.changes.released.append(row.ask_id)
                self.changes.stored = True
                if not row_said and self.screen.lost:
                    # Only the base's rule for a reminder's card closed it, with nothing on the screen to read.
                    self.lost_closed.append(row.ask_id)

    def _reminded_dialog_gone(self, *, ask: AskRow) -> bool:
        """Whether only Claude Code's reminder reported the ask's dialog, and this later row waits for nothing.

        Claude Code sends that reminder about 6 s after a dialog opens and only while it shows. For a dialog with no
        PermissionRequest hook, as the one that holds another session's message, no hook names the ask when the user
        answers, and a denied message fires none at all. So the first later row that doesn't wait shows that the user
        answered, whether or not a poll saw the dialog. A row that waits for something else may show this dialog."""
        row = self.observed.row
        return (ask.source == "hook" and ask.hook_match is not None
                and HookMatch.model_validate(ask.hook_match).origin == "permission_prompt"
                and row is not None and row.status != "waiting" and ask.opened_at < self.polled_at)

    def _screen_saw_dialog(self, *, since: datetime) -> bool:
        """Whether the screen may still show the dialog of a card that opened at ``since``: its newest reading shows a
        dialog, it holds one, it held one that went at or after ``since``, or this poll's read failed. A reminder's card
        for such a dialog closes by the screen's rules (``_screen_moved``), since a row that lags or a read that
        failed says nothing of whether the dialog still shows. A screen desktop main lost (``ScreenSeen.lost``) has
        nothing to read for as long as its pty host lasts, so it says nothing, and the card follows the base's rules:
        the rows, the tool's report and the turn's end."""
        screen, gone_at = self.screen, self.screen.gone_at
        if screen.lost:
            return False
        return (screen.latest is not None or screen.held is not None or screen.missed > 0
                or (gone_at is not None and gone_at >= since))

    def _on_screen(self, *, wait: AskRow) -> bool:
        """Whether an open wait can be the dialog on the agent's screen now, so no other card opens for it.

        Only Claude Code's own dialogs show there: the list's own card, or an ask a hook opened that can still show
        (``hook_ask_shows``), since Claude Code takes a hook's answer at once. An ask whose tool the screen's label
        clearly is not (``AskDialog.ruled_out``) waits behind the dialog on screen, as a subagent's request does
        behind the writer's dialog. Only a reading a poll took once the ask opened speaks for it (``ScreenSeen.since``),
        since one kept through failed reads can be of the dialog before. A submitted sign-off, a Cowork tool call's
        card and a Linear card (``shows_linear_prompt``) hold no dialog on this screen."""
        if wait.source == "agent_view":
            return True
        if wait.source != "hook" or AskDialog.of(wait).ruled_out(self.screen.since(wait.opened_at)):
            return False
        held_on = self.screen if hooks_hold_answers(self.launch.data.get("harness_version")) else None
        return hook_ask_shows(wait, at=self.polled_at, held_on=held_on)

    def _screen_moved(self, *, waits: list[AskRow], status: AgentViewStatus | None) -> list[AskRow]:
        """Close each Terminal card no hook holds (``_tab_card``) as answered in the Terminal once the screen that held
        a dialog holds another one, or none while no waiting row says the agent still waits (``held_screen``). Returns
        the waits still open. ``status`` is this poll's row's, None when the list showed no row.

        A failed read keeps the last reading, and a stray reading changes nothing held, so only a new dialog, or
        none, on two polls in a row closes the card. A reading of a new kind of dialog that the row's wait confirms
        (``new_kind``) closes it at once. A card that opened once the new reading showed, as a waiting row's, stands
        for the new dialog and stays. So does a card that opened once the dialog before went (``ScreenSeen.went``),
        as while the screen held none or counted as unknown.

        A screen whose held dialog went by a row that moved on closes the card at once, and so does one whose held
        dialog went by two readings of no dialog for a card a waiting row showed. The list's own card, and a reminder's
        card under a row that waits for nothing, need ``SCREEN_CLEARS_GONE`` readings of no dialog in a row when no
        waiting row showed them, since a view over the dialog can hide it for two while the row says nothing; this poll
        records each card those readings alone closed (``cleared``), which opens again if its dialog shows again
        (``_reopen_cleared``). A reminder's card with no row stays for its hooks until ``SCREEN_CLEARS_FOR_GOOD``
        readings say the dialog went for good. A screen whose dialog went unread
        (``ScreenSeen.went_unread``), as the screen turned unknown or lost, closes a card no waiting row showed only
        once the agent moved past the card's dialog (``_moved_past``). A launch whose screen no poll read leaves every
        card to the row."""
        previous = self.previous
        if previous is None or self.screen.read_at is None:
            return waits
        before, held = previous.screen.held or previous.screen.went, self.held_screen
        confirmed = self.new_kind or (held is not None and before is not None and not same_dialog(before, held))
        gone_at = self.screen.gone_at
        if not confirmed and (held is not None or status == "waiting" or gone_at is None):
            return waits
        # A card that opened once the new reading showed stands for it; a card that opened once the held dialog
        # went stands for none the screen held.
        since = self.screen.changed_at if confirmed else gone_at
        if confirmed and previous.screen.held is None and since is not None and gone_at is not None:
            since = min(since, gone_at)
        # Only a row that moved on, or enough readings of no dialog, say the held dialog went; a screen that turned
        # unknown or lost says nothing of it, and leaves the card to the agent's moving past its dialog.
        cleared_out = not self.screen.went_unread and self.screen.clears >= SCREEN_CLEARS_GONE
        for row in waits:
            if not _tab_card(row) or (since is not None and row.opened_at >= since):
                continue
            if confirmed or self.released or row.ask_id in previous.waited_asks or self._moved_past(row):
                pass
            elif cleared_out and (row.source == "agent_view" or status in ("busy", "idle")
                                  or self.screen.clears >= SCREEN_CLEARS_FOR_GOOD):
                # Only readings of no dialog say this card's dialog went, which a view over it can't be told from. They
                # close it only where the base's rules can't: the list's own card, which no waiting row showed, and a
                # reminder's card under a row that waits for nothing, which the base's rule closes at once
                # (``_reminded_dialog_gone``). A reminder's card with no row stays for its hooks, the turn's end, the
                # Interrupt or a new dialog's reminder, until more readings of no dialog than a view hides say the
                # dialog went for good. Either close opens again if the dialog shows again (``_reopen_cleared``).
                self.cleared.append(row.ask_id)
            else:
                continue
            finish_in_transaction(
                session=self.db, row=row, state="answered_in_tab", source="agent_view", at=self.polled_at,
            )
            self.changes.released.append(row.ask_id)
            self.changes.stored = True
        return [wait for wait in waits if wait.state == "open"]

    def _drop_unbacked(self, *, waits: list[AskRow], status: AgentViewStatus | None) -> list[AskRow]:
        """Expire each card the screen alone opened (source ``agent_view``) that no waiting row ever showed, once
        desktop main says the tab has no screen to read (``AgentViewSession.screen_lost``) and the row doesn't wait.
        Returns the waits still open.

        A lost screen says nothing of the dialog, so the card follows the base's rules, which open the list's card only
        for a waiting row: nothing but the screen backs this one, and nothing will close it once the Terminal's answer
        runs a tool that never reports, so it expires instead of standing for good. The poll records each card it
        expires (``lost_closed``), which opens again once the screen is back and shows the same dialog
        (``_reopen_cleared``). A card a waiting row showed stays for the row to settle (``_moved_on``), and a hook or
        reminder card stays for its own hooks."""
        if not self.screen.lost or status == "waiting":
            return waits
        waited = self.previous.waited_asks if self.previous is not None else frozenset()
        for row in waits:
            if row.source != "agent_view" or row.ask_id in waited:
                continue
            finish_in_transaction(session=self.db, row=row, state="expired", source="agent_view", at=self.polled_at)
            self.changes.released.append(row.ask_id)
            self.changes.stored = True
            self.lost_closed.append(row.ask_id)
        return [wait for wait in waits if wait.state == "open"]

    def _moved_past(self, card: AskRow) -> bool:
        """Whether the agent moved past the dialog ``card`` stands for, which the screen held until ``gone_at``
        (``ScreenSeen.went``): the turn ended, as an idle row says (``_turn_over``), or a turn end or a tool report
        stored after the card opened says so (``moved_past_dialog``). The dialog's tool reports only once the dialog
        is answered. A screen that turned unknown or lost (``ScreenSeen.went_unread``) says nothing of the dialog, and
        a mirror desktop main lost stays lost for as long as its pty host lasts, so only these speak for it then."""
        if self._turn_over:
            return True
        return moved_past_dialog(
            self.db, session_id=self.session_id, launch_seq=self.launch.seq, after=card.opened_at,
            reading=self.screen.went, agent=_tab_card_agent(card),
            transcript=_writer_transcript(db_uri=self.db_uri, session_id=self.session_id, launch_seq=self.launch.seq),
        )

    def _shows_again(self, *, dialog: AgentViewScreen, since: datetime, agent: bool, waits: list[AskRow]) -> bool:
        """Whether this poll's reading shows again the dialog ``dialog``, which the screen stopped showing by
        ``since``, rather than the next dialog that reads the same (``same_dialog``). ``dialog`` carries its header as
        Claude Code drew it (``ScreenSeen.drawn``). It counts only for a permission dialog that names no agent, with no
        hook that named another agent, whose header this reading draws as the readings before the dialog hid drew it:
        a header that showed then and not now, or the reverse, is another agent's dialog, as a subagent's tall one
        whose header is off the screen after the writer's, and that agent's call never reaches the writer's session
        file. The dialog's calls are the writer's, which its session file holds: Claude Code writes the model's call
        before it asks about it, so a call of a tool the label allows made after ``since`` (``_writer_called_since``)
        is the next dialog's, and the dialog's own call still waits on it with no result (``_writer_call_waits``),
        since Claude Code writes the call's result once it ran and the rejection once the person answered No. A
        reading with no header can be a subagent's dialog as well, so a subagent's own file that holds a call of the
        label's tool made since then with no result (``call_waits_since``) says the reading is that dialog. Nothing
        may have moved past the dialog since then either: no read of another dialog or row that moved on
        (``ScreenSeen.parted_at``), no idle row, no tool report from the writer or turn end (``moved_past_dialog``), and
        no card that opened since, as a hook's for the dialog that shows. Another agent's dialog, or a writer's dialog
        whose session file no hook named or that can't be read now, can't be told from the next one, so it never shows
        again."""
        now = self.observed.screen if self.read and not self.lost else None
        if now is None or self.new_kind or agent or not same_dialog(dialog, now):
            return False
        if dialog.dialog != "permission" or now.dialog != "permission":
            return False
        if dialog.agent is not None or now.agent is not None:
            return False
        if dialog.header_shown != now.header_shown:
            return False
        parted = self.screen.parted_at
        if (parted is not None and parted >= since) or self._turn_over or any(wait.opened_at > since for wait in waits):
            return False
        transcript = _writer_transcript(db_uri=self.db_uri, session_id=self.session_id, launch_seq=self.launch.seq)
        label = _raw_label(dialog)
        if transcript is None or _writer_called_since(transcript, since=since, label=label) is not False:
            return False
        if not _writer_call_waits(transcript, made_by=since, label=label, reported=None):
            return False
        if not now.header_shown and call_waits_since(transcript, since=since, until=self.polled_at, label=label,
                                                     files=CallFiles(writer=False, subagents=True)):
            # A reading with no header can be a subagent's dialog, and that subagent's call of the label's tool made
            # since the dialog hid waits on it.
            return False
        return not moved_past_dialog(self.db, session_id=self.session_id, launch_seq=self.launch.seq, after=since,
                                     reading=dialog, agent=False, transcript=transcript)

    def _hidden(self) -> tuple[AgentViewScreen, datetime] | None:
        """The dialog that the newest readings of no dialog, up to the poll before this one, took the place of, and the
        poll of the first of them; None when the poll before read a dialog, or its held dialog went by a row that moved
        on or by the screen turning unknown or lost, or when more readings of no dialog came than a view hides
        (``SCREEN_CLEARS_FOR_GOOD``). One reading of no dialog leaves the held dialog held. The dialog keeps its header
        as Claude Code drew it (``ScreenSeen.drawn``)."""
        before = self.previous.screen if self.previous is not None else None
        if before is None or before.clears == 0 or before.went_unread or before.clears >= SCREEN_CLEARS_FOR_GOOD:
            return None
        if before.held is not None and before.cleared_at is not None:
            return before.drawn(before.held), before.cleared_at
        if before.went is not None and before.gone_at is not None:
            return before.drawn(before.went), before.gone_at
        return None

    def _reopen_cleared(self, *, waits: list[AskRow]) -> tuple[list[AskRow], _ClearedCards | None]:
        """Open again the cards that closed while their dialog may still show (``_ClearedCards``) once a poll reads
        their dialog again (``_shows_again``), and mark a reading of the writer's dialog that readings of no dialog hid
        as shown again (``ScreenSeen.reshown_at``), whether or not a card closed.

        A card readings of no dialog alone closed opens again only within ``SCREEN_REOPEN_POLLS`` polls of the close. A
        view over the dialog, as one desktop main doesn't recognize, read as no dialog for as long as it showed, so the
        dialog never went and the same card stands for it, not a second one. A card the base's rules closed while
        desktop main had lost the screen, as an expired screen card (``_drop_unbacked``) or a reminder's card a row
        that waits for nothing closed (``_moved_on``), opens again on the first reading once the screen is back, for
        the dialog never went while nothing could be read. Returns the open waits with the cards opened again, and the
        cards still closed that a later reading can open again; a reading of no dialog once a lost screen is back, a
        reading of another dialog or of the next one, a later poll, or anything that moved past the cards' dialog leaves
        the close as it stands, and the dialog that shows gets its own card."""
        record = self.previous.cleared if self.previous is not None else None
        closed = self.cleared or self.lost_closed
        if closed:
            went = self.screen.went
            since = self.screen.gone_at if self.cleared else self.screen.read_at
            if went is None or since is None:
                return waits, None
            return waits, _ClearedCards(
                ask_ids=frozenset(closed), dialog=self.screen.drawn(went), since=since, closed_at=self.polled_at,
                agent=any(_tab_card_agent(wait) for wait in waits if wait.ask_id in closed),
                lost=not self.cleared,
            )
        hidden = self._hidden()
        if hidden is not None and self._shows_again(dialog=hidden[0], since=hidden[1], agent=False, waits=waits):
            self._reshow()
        if record is None:
            return waits, None
        now = self.observed.screen if self.read and not self.lost else None
        if record.lost:
            if self.lost or not self.read:
                # Desktop main still has nothing to read.
                return waits, record
            if now is None:
                return waits, None
        else:
            if record.polls >= SCREEN_REOPEN_POLLS:
                return waits, None
            record = replace(record, polls=record.polls + 1)
            if now is None:
                return waits, record
        if not self._shows_again(dialog=record.dialog, since=record.since, agent=record.agent, waits=waits):
            return waits, None
        reopened = [row for row in self.db.exec(select(AskRow).where(col(AskRow.ask_id).in_(record.ask_ids))).all()
                    if row.state in ("answered_in_tab", "expired") and row.closed_at == record.closed_at]
        for row in reopened:
            reopen_tab_card_in_transaction(session=self.db, row=row, at=self.polled_at, source="agent_view")
            self.changes.state_changed = True
        self._reshow()
        return sorted([*waits, *reopened], key=lambda wait: wait.opened_seq), None

    def _reshow(self) -> None:
        """Mark this poll's reading as the dialog the screen showed before, shown again (``ScreenSeen.reshown_at``): a
        view covered it until now, so a reminder Claude Code sends once the dialog draws again is the same dialog's
        (``claude_permission_asks._dialog_went``)."""
        self.screen = replace(self.screen, covered_at=self.polled_at, uncovered_at=self.polled_at,
                              reshown_at=self.polled_at)

    def _name_screens_tool(self, *, waits: list[AskRow]) -> None:
        """Name the tool of the permission dialog the screen holds (``held_screen``) and still shows on each Terminal
        card that stands for it with no tool named (``_tab_card``), as one Claude Code's reminder opened, or one a
        waiting row opened before the screen showed the dialog."""
        held, latest = self.held_screen, self.screen.latest
        if (held is None or held.dialog != "permission" or not held.tool or latest is None
                or not same_dialog(held, latest)):
            return
        for card in waits:
            if _tab_card(card) and card.summary == "Permission":
                card.summary = one_line_summary(text=f"Permission: {held.tool}") or card.summary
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

    def _open_unshown(self, *, waits: list[AskRow], waits_now: bool, row: AgentViewRow | None) -> str | None:
        """Open the list's card for a wait the row shows (``waits_now``), or for a dialog the screen showed on this poll
        and the one before (``_screen_opens``), when no open ask can be the dialog on screen. Returns the card's id when
        it opened. A Linear write's prompt opens nothing, since its own card stands for it."""
        if not (waits_now or self._screen_opens(row=row)) or any(self._on_screen(wait=wait) for wait in waits):
            return None
        if shows_linear_prompt(db=self.db, db_uri=self.db_uri, session_id=self.session_id):
            return None
        waiting_for = row.waiting_for if row is not None and row.status == "waiting" else None
        return self._open_wait(waiting_for=waiting_for, screen=self.screen.shown)

    def _screen_opens(self, *, row: AgentViewRow | None) -> bool:
        """Whether this poll read a dialog that the poll before read too (``same_dialog``) and that may open a card.

        A permission dialog opens one whatever the row says, since desktop main reads it from the dialog itself. Any
        other dialog opens one only while the row waits for something other than a slash command's panel
        (``SLASH_PANEL``): an idle or busy agent shows a panel or Claude Code's effort nudge, which ask nothing, and a
        listed process that sent no hook shows its folder-trust prompt so. A process that sent no hook and that the
        list never showed shows that prompt or Claude Code's first-run setup, which ``session.trust_pending`` stands
        for, so its screen opens nothing."""
        latest, previous = self.screen.latest, self.previous
        if not self.read or latest is None or previous is None or previous.screen.shown is None:
            return False
        if self.new_kind or not same_dialog(previous.screen.shown, latest):
            return False
        if latest.dialog != "permission" and (
            row is None or row.status != "waiting" or one_line_summary(text=row.waiting_for) == SLASH_PANEL
        ):
            return False
        return self.hook is not None or previous.listed

    def run(self) -> _Seen:
        row = self.observed.row
        previous = self.previous
        waited = previous.waited_asks if previous is not None else frozenset()
        if row is None:
            self._trust_pending()
            waits = self._screen_moved(waits=open_waits(session=self.db, session_id=self.session_id), status=None)
            waits = self._drop_unbacked(waits=waits, status=None)
            waits, cleared = self._reopen_cleared(waits=waits)
            self._name_screens_tool(waits=waits)
            self._open_unshown(waits=waits, waits_now=False, row=None)
            return _Seen(
                launch_seq=self.launch.seq, polled_at=self.polled_at, status=None, waiting_for=None, waiting_polls=0,
                listed=previous is not None and previous.listed, waited_asks=waited, screen=self.screen,
                last_waiting_for=previous.last_waiting_for if previous is not None else None, cleared=cleared,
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
        waiting_for = self.waiting_for
        switched = row.status == "waiting" and previous is not None and previous.status == "waiting" and (
            previous.waiting_for != waiting_for
        )
        waits = open_waits(session=self.db, session_id=self.session_id)
        if row.status != "waiting" or switched:
            self._moved_on(waits=waits, idle=row.status == "idle")
            waits = [wait for wait in waits if wait.state == "open"]
        if row.status == "waiting" and row.waiting_for == PERMISSION_PROMPT:
            self._still_asks(waits=waits)
        waits = self._screen_moved(waits=waits, status=row.status)
        waits = self._drop_unbacked(waits=waits, status=row.status)
        waits, cleared = self._reopen_cleared(waits=waits)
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
        # A slash command's panel blocks no turn and asks the user nothing.
        opened = self._open_unshown(
            waits=waits, waits_now=row.status == "waiting" and follows_waits and waiting_for != SLASH_PANEL, row=row,
        )
        waited = waited & {wait.ask_id for wait in waits}
        if row.status == "waiting":
            waited |= {wait.ask_id for wait in waits if wait.opened_at <= self.polled_at}
            if opened is not None:
                waited |= {opened}
        last_waiting_for = previous.last_waiting_for if previous is not None else None
        if waiting_for is not None:
            last_waiting_for = waiting_for
        return _Seen(
            launch_seq=self.launch.seq, polled_at=self.polled_at, status=row.status, waiting_for=waiting_for,
            waiting_polls=waiting_polls, listed=True, waited_asks=frozenset(waited), screen=self.screen,
            last_waiting_for=last_waiting_for, cleared=cleared,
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


def screen_seen(*, db_uri: str, session_id: str, launch_seq: int) -> ScreenSeen | None:
    """What the polls of the session's launch read off its tab's screen, as the newest poll left it; None when no poll
    of that launch came since this sidecar process started. Read it under the store's writer lock, as a hook's store
    does."""
    seen = agent_view_tracker(db_uri=db_uri).seen.get(session_id)
    return seen.screen if seen is not None and seen.launch_seq == launch_seq else None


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
