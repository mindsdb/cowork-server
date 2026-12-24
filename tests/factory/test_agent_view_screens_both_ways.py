"""Claude Code dialogs and the agent list's Terminal cards, both ways: each cell of both_ways_agent_view_screens.py at
the head, 7d6a5af1f, held to its outcome at the base, 5186632e3, the branch's merge base with factory-m0.

TLDR; the head fails the bar in 10 of 1,358 cells, each a view over the dialog that its cleared card can't reopen
through: one that hides 5 or 6 reads, or one after a sidecar restart (``FAILING``, ``FAILS``; ``test_the_bar_passes``
fails and names them). It gains 444 catches and loses none (1,225 to 1,669 of the 1,787 dialogs that want a card). Extra
cards fall from 52 to 45 (3.83 to 3.31 per 100 cells, 2.91 to 2.52 per 100 dialogs that want a card), false closes fall
from 229 to 66, of which 30 are gained cards closed early, and asks left open fall from 24 to 11. Cards in cells that
must stay free stay at 3, and no card opens again for the next dialog at either commit.

Each fixture comes from both_ways_agent_view_screens.py run in a git archive export of its commit, with this module and
that one copied in. The per-100 rates follow how the grid is built, not how often each case happens.

The bar (``_fails_bar``): no cell loses a catch the base had, and no cell rises over the base in extra cards, in false
closes (any sidecar close of a card while its dialog shows, expired and withdrawn included, even when the card opens
again) or in asks left open, unless the extra card is justified (``JUSTIFIED``). Where the base gives a dialog no card
at all, the head's card is a gain, so its early close is a gained card closed early (``gained_closed_early``), which is
counted and not held against the head. A card the sidecar opens again for a dialog other than the one it first stood for
fails the bar too (``_reopened_for_next``), since its record misstates which dialog it stands for and since when.

The 10 failing cells, by reason:

- ``long_view_opens_second_card`` (6 cells): ``view_over_5`` and ``view_over_6`` where only the reminder came and the
  list lags, or nothing came and the list lags or failed. A view desktop main doesn't recognize hides the dialog for 5
  or 6 reads, past ``SCREEN_REOPEN_POLLS``, so a second card opens. No recording shows such a view.
- ``long_view_closes_reminder_card`` (2 cells): the same views where only the reminder came and the list failed. The
  reminder's card with no row closes at the fifth read of no dialog and opens again.
- ``restart_loses_reopen`` (2 cells): ``restart_then_view_over_3`` where nothing came and the list lags or failed. No
  hook after the restart refills the tracker's session file, so the cleared card can't open again and a second card
  opens.

The head removes the base's extra card in 20 cells and adds one in 13: the 8 failing cells above and 5 that
``JUSTIFIED`` covers. 32 cells hold the same extra card at both commits (``AT_BOTH``). Each cell the head changes has
one reason (``REASONS``), which ``_reason`` predicts from the cell's fields, and the comment above ``REASONS`` explains
each reason once.

AGENT_VIEW_SCREENS_BOTH_WAYS_OUT=<file> writes this commit's capture, for an export, under the commit named by
AGENT_VIEW_SCREENS_BOTH_WAYS_COMMIT. AGENT_VIEW_SCREENS_BOTH_WAYS_TABLE=<file> writes the numbers and each changed cell
with its base, its head and its reason as Markdown, from the two fixtures.
"""

import json
import os
from functools import cache
from pathlib import Path
from typing import Literal

import pytest

from tests.factory.both_ways_agent_view_screens import (
    CELLS,
    COMMIT_VAR,
    OUT_VAR,
    PROMPTS,
    REMINDER_AFTER,
    AskSeen,
    Checkpoint,
    Close,
    DialogShape,
    PromptVerdict,
    ScreensCapture,
    ScreensCell,
    ScreensOutcome,
    Shown,
    _owner,
    _screen,
    _shape,
    capture,
    judge,
    permission_fields,
    posted_screen,
    route_app,
    run_cell,
    screen_supported,
    script_for,
)

FIXTURES = Path(__file__).parent / "fixtures"
BASE_COMMIT = "5186632e3"
HEAD_COMMIT = "7d6a5af1f"
TABLE_VAR = "AGENT_VIEW_SCREENS_BOTH_WAYS_TABLE"
RECORDINGS = FIXTURES / "claude_2_1_355"

Reason = Literal[
    "beside_holds_no_dialog", "screen_without_wait", "linear_card_narrowed", "label_rules_out_ask",
    "screen_names_tool", "reminder_card_kept_on_screen", "failed_reads_keep_reminder_card",
    "screen_frees_next_reminder", "screen_before_late_report", "same_verdict_ask_moves",
    "sent_answer_stands_for_nothing", "sent_answer_frees_unread_dialog",
    "full_labels_kept_apart", "restart_lag_reopen", "late_hook_takes_over", "subagent_hook_takes_screen_card",
    "label_keeps_writer_card", "kept_card_taken_over_leaves_stray", "label_rules_out_stale_hook",
    "new_reminder_parts_dialogs", "new_reminder_parts_unread_dialogs", "second_reminder_joins_kept_card",
    "teammate_reminder_joins_card", "unread_second_reminder_joins_card", "screen_agent_parts_dialogs",
    "screen_keeps_card_after_wait", "screen_keeps_card_before_wait", "screen_opens_before_wait",
    "lag_after_wait_reopen", "busy_row_parts_reminder", "reminder_agent_id_parts_dialogs", "cleared_card_reopens",
    "lost_screen_leaves_base_rules", "writer_hook_takes_screen_card", "covered_read_busy_row_parts_next_dialog",
    "next_dialog_after_clear_gets_own_card", "mirror_return_reopens_card", "reminder_card_outlasts_hidden_reads",
    "cut_header_names_first_only", "late_resent_reminder_parts_at_both", "long_view_opens_second_card",
    "long_view_closes_reminder_card", "restart_loses_reopen", "waiting_call_parts_reminder_in_window",
]
# The reasons, each said once. "The list lags" means a busy row while the dialog shows, and "the list failed" means no
# row. Times are seconds after the launch's go.
#
# The base opens the list's Terminal card only for a waiting row while no ask at all is open, and takes no screen. It
# has upstream's rule that a card only Claude Code's reminder opened closes as answered in the Terminal at the first
# later row that waits for nothing (``_reminded_dialog_gone``), so where the list lags it closes every reminder card at
# the first poll after it opens, while the dialog still shows. The head opens the card when no open ask can be the
# dialog on screen, and also from desktop main's screen reading, and it applies upstream's rule only when the screen may
# not still show the dialog (``_screen_saw_dialog``).
#
# The reasons that gain a catch, name a tool or move a time:
#
# - ``beside_holds_no_dialog``: the dialog's hook and reminder never came and the list shows the wait, but something
#   else is open: a submitted sign-off, an earlier prompt's Inbox allow whose tool reported or its Inbox deny, a Linear
#   card a tool call holds, an ask to add a repository, or (``two_prompts``) the first prompt's Inbox allow. The base
#   waits on that ask, so the dialog has no card. The head sees that none of them is on screen (``_on_screen``), and the
#   list's card opens at 15 (at 20 for the second dialog of ``two_prompts``). An elicitation's card gains too.
# - ``screen_without_wait``: the dialog's hook and reminder never came, and the list lags or failed. The base opens
#   nothing. The head reads the permission dialog on two polls in a row and opens a card named after the screen's tool,
#   through failed reads, a redraw, a cut label, a restart, a second busy tab, an exit, a long tool, an Esc or a panel,
#   and on each launch of a relaunch, whose first poll opens nothing. Where a subagent's same-tool request or a stale
#   hook takes the card over later, the dialog keeps its catch. An elicitation reads ``unreadable``, so with no waiting
#   row it opens nothing at either commit. In ``long_tool`` and ``endless_tool`` the card closes at 45, after three
#   readings of no dialog (``SCREEN_CLEARS_GONE``). In the ``next_in_window_*`` and ``same_type_next_in_window`` cells,
#   B, the same tool with the same header 0.2 s after A, gets no card at either commit.
# - ``linear_card_narrowed``: only the reminder came, beside a Linear card a tool call holds. The base reads any open
#   Linear card as the dialog on screen (``shows_linear_prompt``) and swallows the reminder. The head counts only a
#   Linear card no call took over, so the reminder opens its card at 12.
# - ``label_rules_out_ask``: an open hook ask whose tool the screen's label clearly is not (``AskDialog.ruled_out``) is
#   not the dialog on screen. In ``writer_behind_subagent`` and ``write_as_edit_queued`` a subagent's Edit request,
#   hooked at 9, waits behind the writer's Bash or Write dialog, whose hook was dropped; the base misses the writer's
#   dialog, and the head's reminder opens its card at 12, or the screen or the waiting row at 15. In ``subagent_beside``
#   with a waiting row, the head opens the subagent's card at 20, 5 s sooner than the base.
# - ``screen_names_tool``: the dialog has a card at both commits, which the base names only "Permission" and the head
#   names after the screen's tool, as "Permission: Bash". Close times move with the screen's rules: a reminder card
#   whose list failed closes once the screen reads no dialog (at the fifth reading, ``SCREEN_CLEARS_FOR_GOOD``, for a
#   reminder's card with no row), before the base's close at the turn's Stop, and a card the base leaves open for good
#   (``endless_tool``, ``subagent_repeat_reminder`` and ``agent_id_tall_teammates`` where the list failed) closes. In
#   ``endless_tool_mirror_lost`` where only the reminder came and the list failed, the lost screen leaves the card open
#   for good at both commits.
# - ``reminder_card_kept_on_screen``: only the reminder came and the list lags. The base closes the reminder's card as
#   answered in the Terminal at the first busy row, at 15, though the dialog shows until 33. The head's screen saw the
#   dialog, so the card stays open, named after the tool, until the screen reads no dialog: one false close fewer (two
#   in a relaunch or a back-to-back pair).
# - ``failed_reads_keep_reminder_card``: every screen read times out (``timeout_every_poll``, ``timeout_long`` and the
#   first dialog of ``form_after_permission_reads_time_out``) and the list lags. The base closes the reminder's card at
#   15; the head counts a failed read as a screen that may still show the dialog and keeps the card until the turn's
#   Stop. No reading names the tool.
# - ``screen_frees_next_reminder``: two dialogs back to back with reminders only and the list failed
#   (``unknown_then_new``, ``teammate_then_writer_long``, ``denied_then_retry``). The base keeps the first reminder card
#   until the turn's Stop, so the second dialog has no card of its own. The head closes the first card once the screen
#   reads no dialog, and the second reminder opens its own card.
# - ``screen_before_late_report``: a Bash dialog opened at 9.9, and its hook or its reminder reached the sidecar only at
#   15.9 or 16, while the list lags or failed. The screen's card opens at 15 and the late hook or reminder takes it
#   over, so the dialog is caught up to 1 s sooner with the same one card.
# - ``same_verdict_ask_moves``: no derived value changes, but a card's summary moves: a late elicitation's reminder card
#   reads "input needed" where the base's reads "MCP".
# - ``sent_answer_stands_for_nothing``: on 2.1.355 the Inbox allows or denies a hooked Bash prompt at 8 and the parallel
#   call's Bash dialog opens at 8.1. The base counts the sent answer as the dialog on screen and opens nothing. The head
#   knows 2.1.355 applies an answer at once (``hooks_hold_answers``), and opens the new dialog's card from the reminder
#   at 14.1 or from the screen or the waiting row at 15.
# - ``sent_answer_frees_unread_dialog``: the same with every screen read from 10 on timed out. The reminder or the
#   waiting row opens the new dialog's card, which no reading names; with neither, both commits miss the dialog.
# - ``label_rules_out_stale_hook``: an earlier Edit dialog's PermissionRequest, relayed late, lands at 16 while a card
#   stands for the writer's Bash dialog (``late_other_tool_hook``). At the base the stale hook takes the card over; at
#   the head the screen's "Bash" rules it out, so the dialog keeps its own card and the hook opens its own.
# - ``full_labels_kept_apart``: Linear's Create issue and Create issue comment dialogs back to back, both labels in
#   full. The head names each card and keeps the dialogs apart, and the dialogs gain their cards where the list lags or
#   failed.
# - ``new_reminder_parts_dialogs``: two dialogs back to back that only reminders announced, where the screen reads them
#   alike. The second reminder starts after the first card's reminder and after the first dialog's tool reported, or
#   after readings of no dialog, so it marks a new dialog (``_of_new_dialog``): the first card closes as answered in the
#   Terminal, after its dialog closed, and the second dialog gets its own card. Where the list lags, the base's two
#   false closes are gone; where the list failed, the base keeps one card for both, so the second dialog gains its
#   catch.
# - ``new_reminder_parts_unread_dialogs``: the same where every screen read times out or the mirror drops for good at
#   12. No reading names either tool.
# - ``second_reminder_joins_kept_card``: a second reminder while the kept reminder card is open, where the list lags and
#   a read was covered since the busy row (a failed read, or a view over the dialog before a reminder sent again within
#   ``_RESENT_REMINDER_WITHIN``). The covered read keeps the busy row from saying the dialog went (``_dialog_went``), so
#   the reminder joins the card: one card fewer and fewer false closes than the base's two. A teammate's dialog behind
#   it gains the screen's card at 50.
# - ``teammate_reminder_joins_card``: a teammate's reminder where the list failed. The base keeps the writer's card
#   until the Stop and misses the teammate's dialog; the head names and closes the writer's card at 50, and the
#   teammate's dialog gains the screen's card at 50.
# - ``unread_second_reminder_joins_card``: the same two reminders where every read times out and the list lags. The
#   base's lagging row closes both cards falsely; the head's second reminder joins the writer's card, which stays until
#   the Stop: one card fewer and two false closes fewer.
# - ``screen_agent_parts_dialogs``: two dialogs of the same tool back to back whose headers name different agents (the
#   writer and worker3, worker1 and worker2, or worker1 and worker10, a name the other only starts). The reading at 25
#   names another agent, so the first card closes at 25, after its dialog closed at 19, and the second dialog gets its
#   own card, named after Bash.
# - ``screen_keeps_card_after_wait``: ``waits_then_lags``, a row that waits at 10 and 15 and lags from 20, with only the
#   reminder or nothing. The base closes the card at 20, though the dialog shows until 40; the head's screen keeps it.
# - ``screen_keeps_card_before_wait``: ``lags_then_waits`` with only the reminder. The base closes the reminder card
#   falsely at 15 and the waiting row opens a second card; the head keeps the first card.
# - ``screen_opens_before_wait``: ``lags_then_waits`` with nothing delivered. The base opens the list's card at 25, at
#   the row's second wait; the head's screen opens it at 15.
# - ``busy_row_parts_reminder``: a busy row between two reminders of one agent with every read clear (the teammate and
#   repeat reminders, ``subagent_repeat_reminder*`` where the list lags, the two partial-lag repeat cells, and
#   ``same_type_back_to_back_long_no_agent_id`` where the list lags). The head reads the first dialog as gone, so the
#   second reminder closes the kept card and opens its own. Where one dialog still shows, both commits hold the same
#   extra card (``AT_BOTH``) and the head has fewer false closes; where the second reminder is another subagent's, the
#   parting is right and the base's two false closes are gone.
# - ``reminder_agent_id_parts_dialogs``: two agents' dialogs back to back whose reminders carry each agent's agent_id
#   (``same_type_back_to_back*``, and ``agent_id_tall_teammates`` where the list lags). The second reminder names
#   another agent_id, so it marks a new dialog with its own card.
# - ``cleared_card_reopens``: a view desktop main doesn't recognize hides the dialog for 3 or 4 reads (``view_over_3``,
#   ``view_over_4``, and ``restart_then_view_over_3`` where the list lags with the hook or the reminder). Three reads of
#   no dialog close the card at 30 (``SCREEN_CLEARS_GONE``), and it opens again when the same dialog shows within
#   ``SCREEN_REOPEN_POLLS``, with the writer's header shown and no new call in the writer's session file. Where the
#   reminder came, the base closes the card falsely at 15, so the head's close adds nothing; where nothing came, the
#   head's close is a gained card closed early.
# - ``lost_screen_leaves_base_rules``: the mirror drops for good at 20 after two reads of the dialog, where the list
#   lags or failed and no hook came, or only the reminder came and the list lags. A lost screen leaves a reminder's card
#   to the base's rules, so the lagging row closes it at 20, where the base closes it at 15. A card only the screen
#   opened expires at 20 (``_drop_unbacked``), a gained card closed early.
# - ``writer_hook_takes_screen_card``: ``teammate_then_writer`` with the hooks delivered. worker3's hook goes to its own
#   process, so its dialog reaches this sidecar only on the screen and the list; the screen's card opens at 15, and the
#   writer's own hook at 19.2 takes it over.
# - ``covered_read_busy_row_parts_next_dialog``: two Bash dialogs back to back, A's command running on, the list
#   lagging, and covered reads before B. B's reminder at 37.2 comes past ``_RESENT_REMINDER_WITHIN`` after the first
#   uncovered read, so the busy row parts it: A's card closes and B gets its own card, and the base's two false closes
#   are gone.
# - ``waiting_call_parts_reminder_in_window``: the same pair with B opening 0.2 s after the first uncovered read, so B's
#   reminder comes inside ``_RESENT_REMINDER_WITHIN``. B's call, made after the view's last covered poll, still waits in
#   its agent's file (``call_waits_since``), so the reminder is B's: A's card closes and B gets its own card at 31.4 or
#   36.4, as soon as the base's, with no false close.
# - ``next_dialog_after_clear_gets_own_card``: the writer's Bash dialog A answered No or Yes, its card cleared by
#   readings of no dialog, and the next Bash dialog B (``quick_*``, ``retry_call_written_late``, ``cleared_*``,
#   ``reminder_card_then_hookless_retry``). A's card opens again only for its own dialog: B's call in the writer's file,
#   A's rejection result there, B's header drawn otherwise than A's, or B's call in a subagent's file says B is the next
#   dialog. So B gets its own card, from its reminder or from its reading on two polls, and no card stands for two
#   dialogs.
# - ``mirror_return_reopens_card``: the mirror is lost from 20 to 40 while the dialog shows until 90. The card the lost
#   mirror expired, or the lagging row closed, opens again at 40 when the mirror comes back, so the dialog keeps one
#   card.
# - ``reminder_card_outlasts_hidden_reads``: a view over the dialog where only the reminder came and the list failed. A
#   reminder's card with no row closes only after five readings of no dialog (``SCREEN_CLEARS_FOR_GOOD``), so the 3 or 4
#   hidden reads leave it open and it closes after the dialog closed.
# - ``cut_header_names_first_only``: ``cleared_then_cut_subagent``. The screen names A's card, and B's header, cut
#   before " · from", names no tool, so B's card names no tool. Where the list waits, both dialogs keep their cards
#   at both commits; where it lags or failed, B gets a card of its own as in ``next_dialog_after_clear_gets_own_card``.
# - ``late_resent_reminder_parts_at_both``: a reminder sent again 7.4 s after a view closed, where the list lags, comes
#   past ``_RESENT_REMINDER_WITHIN``, so the head takes it for a new dialog. The base parts it too, so both commits hold
#   one extra card (``AT_BOTH``).
#
# The reasons that change the count of cards:
#
# - ``restart_lag_reopen`` (justified): after a sidecar restart, the first poll's busy row closes the dialog's card at
#   20 at both commits, though the dialog still shows. The head's screen opens a second card at 25.
# - ``late_hook_takes_over``: a hook whose shim started at 16, after the waiting row's card opened at 15, takes that
#   card over at the head, where the base closes it and opens another: one false card fewer.
# - ``subagent_hook_takes_screen_card``: a subagent's Bash request at 17 takes over the list's card for the writer's
#   Bash dialog, which the screen's label can't rule out, where the base closes that card: one false close fewer.
# - ``label_keeps_writer_card``: the screen's label rules out a subagent's request for another tool, so the writer keeps
#   its card and the request opens its own: one false close or one stray card fewer.
# - ``kept_card_taken_over_leaves_stray`` (justified): ``queued_after_screen`` or ``queued_reads_fail`` with a
#   subagent's Bash request, the writer's reminder only, and the list lagging. The head keeps the writer's card, the
#   request takes it over, and the subagent's reminder leaves a stray card at 42.5, the stray both commits leave where
#   the list waits or failed.
# - ``lag_after_wait_reopen`` (justified): ``waits_then_lags`` with the dialog's hook. Both commits close the hook's
#   card at 20; the head's screen opens a second card at 20.
# - ``long_view_opens_second_card``, ``long_view_closes_reminder_card`` and ``restart_loses_reopen`` fail the bar
#   (``FAILS``).
#
# Dialogs missed at both commits (118): an elicitation, or a form after or before a Bash dialog, with no hook or
# reminder and no waiting row (16); a dialog whose every read times out or whose mirror drops early with no hook,
# reminder or waiting row (24, in ``timeout_*``, ``*_reads_time_out`` and ``two_tools_mirror_lost``); the second dialog
# of a pair whose labels or headers read alike, where nothing came and no waiting row parts them (32, in
# ``same_tool_twice*``, ``titles_*``, ``same_type_*`` and the ``next_in_window`` cells); the second dialog on Claude
# Code 2.1.348, whose sent answer can still hold a dialog of the same tool on screen (12); a teammate's dialog no read
# names (4); the second dialog after a teammate's tall or cut-header dialog (17, in ``tall_teammates_*``,
# ``teammate_header_cut_then_writer`` and ``agent_id_tall_teammates``); B of the covered pairs where the list waits or
# failed (8); and a few with no hook and no row, or a teammate's hook that goes to its own process (2 in
# ``hookless_same_tool_long_gap``, 2 in ``cleared_then_tall_teammate``, 1 in ``reminder_card_then_hookless_retry``). The
# cells copy Claude Code 2.1.355's recorded layouts and hooks (fixtures/claude_2_1_355, and recordings r01, r03, r04,
# r09, c06 and m3).

#: Why a cell's outcome at the head differs from the base's, in one line each (explained in the comment above).
REASONS: dict[Reason, str] = {
    "beside_holds_no_dialog": "An open ask that holds no dialog on screen keeps the list's card shut only at the base.",
    "screen_without_wait": "The screen shows the permission dialog on two polls while the list lags or failed.",
    "linear_card_narrowed": "A Linear card a tool call holds swallows Claude Code's reminder only at the base.",
    "label_rules_out_ask": "A hook ask the screen's label rules out stands for the dialog on screen only at the base.",
    "screen_names_tool": "The screen's tool names the card the list or the reminder opened.",
    "reminder_card_kept_on_screen": "A lagging row closes a reminder card the screen saw only at the base.",
    "failed_reads_keep_reminder_card": "Failed screen reads keep the reminder card a lagging row closes at the base.",
    "screen_frees_next_reminder": "The screen closes the first reminder card, so the next reminder opens its own.",
    "screen_before_late_report": "The screen opens the card before a late hook or reminder, which takes it over.",
    "same_verdict_ask_moves": "No derived value changes; a card's summary or close time moves.",
    "sent_answer_stands_for_nothing": "A sent Inbox answer stands for the next same-tool dialog only at the base.",
    "sent_answer_frees_unread_dialog": "A sent Inbox answer stands for the next, unread dialog only at the base.",
    "full_labels_kept_apart": "Full labels keep two dialogs apart and name each card.",
    "restart_lag_reopen": "After a restart a lagging row closes the card; the screen opens another (justified extra).",
    "late_hook_takes_over": "A hook whose shim started late takes over the list's card (one false card fewer).",
    "subagent_hook_takes_screen_card": "A subagent's request the label can't rule out takes over the list's card.",
    "label_keeps_writer_card": "The label rules out a subagent's other-tool request; the writer keeps its card.",
    "kept_card_taken_over_leaves_stray": "The kept card is taken over and leaves a stray after 42 (justified extra).",
    "label_rules_out_stale_hook": "The label rules out a stale hook of another tool; the dialog keeps its own card.",
    "new_reminder_parts_dialogs": "A second reminder marks a new dialog of the same reading, which gets its own card.",
    "new_reminder_parts_unread_dialogs": "A second reminder marks a new dialog no read names, which gets its own card.",
    "second_reminder_joins_kept_card": "A second reminder of a dialog the screen kept showing joins its card.",
    "teammate_reminder_joins_card": "A teammate's reminder joins the writer's card while the screen shows it.",
    "unread_second_reminder_joins_card": "A second reminder joins the card when no read says the dialog went.",
    "screen_agent_parts_dialogs": "The header's agent name gives a teammate's same-tool dialog its own card.",
    "screen_keeps_card_after_wait": "The screen keeps the card a row that turns busy closes at the base.",
    "screen_keeps_card_before_wait": "The screen keeps the card a busy row closes at the base; no second card opens.",
    "screen_opens_before_wait": "The screen opens the card at 15, before the row's late wait opens it at 25.",
    "lag_after_wait_reopen": "A row that turns busy closes the hook's card; the screen opens another (justified).",
    "busy_row_parts_reminder": "A busy row between two reminders of one agent parts them; the second opens a card.",
    "reminder_agent_id_parts_dialogs": "A reminder naming another agent_id marks a new dialog with its own card.",
    "cleared_card_reopens": "Hidden reads close the card at 30; it reopens when the same dialog shows again.",
    "lost_screen_leaves_base_rules": "A lost screen leaves a reminder card to the base's rules; a screen card expires.",
    "writer_hook_takes_screen_card": "The writer's hook takes over the screen's card of a teammate's closed dialog.",
    "covered_read_busy_row_parts_next_dialog": "A busy row after covered reads parts B's late reminder; B gets a card.",
    "next_dialog_after_clear_gets_own_card": "A cleared card stays its dialog's; the next dialog gets its own card.",
    "mirror_return_reopens_card": "The card the lost mirror closes reopens when the mirror comes back; one card.",
    "reminder_card_outlasts_hidden_reads": "A reminder's card with no row outlasts hidden reads (no false close).",
    "cut_header_names_first_only": "The screen names the first card; the next dialog's cut header names no tool.",
    "late_resent_reminder_parts_at_both": "A reminder sent again 7.4 s after a view closed parts the dialog at both.",
    "long_view_opens_second_card": "A view hiding 5 or 6 reads outlasts the reopen window; a second card opens.",
    "long_view_closes_reminder_card": "A view hiding 5 or 6 reads closes a reminder's card with no row; it reopens.",
    "restart_loses_reopen": "After a restart the cleared screen card can't reopen; a second card opens.",
    "waiting_call_parts_reminder_in_window": "B's waiting call parts its reminder inside the window; B gets a card.",
}
#: The reasons whose cells gain a catch the base missed, and no others.
GAINS: frozenset[Reason] = frozenset({
    "beside_holds_no_dialog", "screen_without_wait", "linear_card_narrowed", "sent_answer_stands_for_nothing",
    "screen_frees_next_reminder", "sent_answer_frees_unread_dialog", "teammate_reminder_joins_card",
    "restart_loses_reopen",
})
#: The reasons that gain a catch in some of their cells and not in the rest.
GAINS_SOMETIMES: frozenset[Reason] = frozenset({
    "label_rules_out_ask", "full_labels_kept_apart", "label_rules_out_stale_hook", "new_reminder_parts_dialogs",
    "new_reminder_parts_unread_dialogs", "second_reminder_joins_kept_card", "screen_agent_parts_dialogs",
    "busy_row_parts_reminder", "reminder_agent_id_parts_dialogs", "cleared_card_reopens",
    "lost_screen_leaves_base_rules", "writer_hook_takes_screen_card", "next_dialog_after_clear_gets_own_card",
    "mirror_return_reopens_card", "long_view_opens_second_card", "cut_header_names_first_only",
})
#: The reasons whose cells lose a catch the base had, which fails the bar, and the dialog that loses it. No cell loses
#: one at the head.
LOSES: dict[Reason, str] = {}
#: The dialogs each reason adds cards to beyond the one a dialog the base missed gains, by key, and how many; negative
#: where it removes one.
EXTRA_CARDS: dict[Reason, tuple[tuple[str, ...], int]] = {
    "restart_lag_reopen": (("prompt",), 1), "late_hook_takes_over": (("prompt",), -1),
    "second_reminder_joins_kept_card": (("writer", "prompt"), -1),
    "unread_second_reminder_joins_card": (("writer", "prompt"), -1),
    "screen_keeps_card_before_wait": (("prompt",), -1), "lag_after_wait_reopen": (("prompt",), 1),
    "long_view_opens_second_card": (("prompt",), 1), "restart_loses_reopen": (("prompt",), 1),
}
#: The reasons that change the stray cards: ``removed`` leaves the head none, ``added`` adds one to the base's.
STRAYS: dict[Reason, Literal["removed", "added"]] = {
    "label_keeps_writer_card": "removed", "kept_card_taken_over_leaves_stray": "added",
}
#: The reasons whose head card may not name the tool, since no screen reading ever came.
NAMELESS: frozenset[Reason] = frozenset({
    "failed_reads_keep_reminder_card", "sent_answer_frees_unread_dialog", "new_reminder_parts_unread_dialogs",
    "unread_second_reminder_joins_card", "cut_header_names_first_only",
})
#: Why each reason that adds an extra card over the base is justified, as the bar requires.
JUSTIFIED: dict[Reason, str] = {
    "restart_lag_reopen": (
        "Both commits close the dialog's card as answered in the Terminal at 20 after the restart, though the dialog "
        "still shows; the head's second card at 25 is the only card the person can answer until 40."
    ),
    "kept_card_taken_over_leaves_stray": (
        "The stray card at 42.5 is the one both commits leave where the list waits or failed (AT_BOTH); the base "
        "avoids it where the list lags only because it closes the writer's reminder card as answered in the Terminal "
        "at 15 while the dialog shows, a false close the head removes."
    ),
    "lag_after_wait_reopen": (
        "Both commits close the hook's card as answered in the Terminal at 20, when the row turns from the wait to "
        "busy though the dialog still shows; the head's second card at 20 is the only card the person can answer until 40."
    ),
}
#: Why the head fails the bar, by the reason of the cells that fail it (``FAILING``).
FAILS: dict[Reason, str] = {
    "long_view_opens_second_card": (
        "A view desktop main doesn't recognize hides the Bash dialog from 5 or 6 reads (20 to 40 or 20 to 45), and no "
        "waiting row shows it. Three reads of no dialog close the card at 30, and the dialog shows again only after "
        "``SCREEN_REOPEN_POLLS`` (2) polls, so a second card opens at 50 or 55: one extra card over the base, which "
        "gives one card where the reminder came and the list lags and none where nothing came."
    ),
    "long_view_closes_reminder_card": (
        "The same view over a dialog whose reminder came where the list failed: the reminder's card with no row closes "
        "at the fifth read of no dialog (40, ``SCREEN_CLEARS_FOR_GOOD``) and opens again at 45 or 50 once the dialog "
        "shows. One false close over a base that keeps the card until the turn's end."
    ),
    "restart_loses_reopen": (
        "view_over_3 with the sidecar restarting at 8 and no hook or reminder after it, the list lagging or failed. "
        "Three hidden reads close the screen's card at 30, and the reopen guard reads the writer's session file from "
        "the in-memory tracker (``_writer_transcript``), which the restart emptied and no hook since refilled, so the "
        "card can't open again at 35 and a second card opens at 40: one extra card over a base that opens nothing."
    ),
}
#: The cells where the head fails the bar against the base, by their reason (``FAILS``).
FAILING: dict[str, Reason] = {
    **{f"view_over_{reads}/bash/{delivery}/{shape}/nothing": "long_view_opens_second_card"
       for reads in (5, 6) for delivery, shape in (("reminder", "lags"), ("dropped", "lags"), ("dropped", "failed"))},
    **{f"view_over_{reads}/bash/reminder/failed/nothing": "long_view_closes_reminder_card" for reads in (5, 6)},
    **{f"restart_then_view_over_3/bash/dropped/{shape}/nothing": "restart_loses_reopen"
       for shape in ("lags", "failed")},
}
#: The reasons whose cells keep the base's verdict.
SAME_VERDICT: frozenset[Reason] = frozenset({"same_verdict_ask_moves"})
#: The pinned numbers over the prompts that want a card, and the cards over all cells (``numbers``).
NUMBERS = {
    "cells": 1358, "stay_free_cells": 27, "prompts": 1787, "caught_base": 1225, "caught_head": 1669, "gained": 444,
    "lost": 0, "caught_sooner": 21, "caught_later": 0, "extra_base": 52, "extra_head": 45, "duplicates_base": 0,
    "duplicates_head": 0, "false_close_base": 229, "false_close_head": 66, "stay_free_cards_base": 3,
    "stay_free_cards_head": 3, "left_open_base": 24, "left_open_head": 11, "named_base": 536, "named_head": 1569,
    "closes_later": 177, "closes_sooner": 135, "reopened_for_next_base": 0, "reopened_for_next_head": 0,
}
#: The cells with extra cards at both commits, reported and not held against the head: base and head counts. A
#: reminder that races its own dialog's Inbox deny opens a stray card (``deny_reminder_races``, which must stay free); a
#: late hook or a queued subagent's request that takes over a reminder's card leaves that reminder's stray card
#: (``late_hook``, ``queued_after_screen`` and ``queued_reads_fail``); a stale hook from an earlier dialog opens a card
#: of its own or takes one over (``late_earlier_hook``, ``late_other_tool_hook``); a busy row between two reminders of
#: one dialog gives it a second card (``busy_row_parts_reminder``); a restart's lagging row closes the hook's card
#: before a view (``restart_then_view_over_3``); and a reminder sent again 7.4 s after a view closes parts the dialog
#: (``late_resent_reminder_parts_at_both``).
AT_BOTH: dict[str, tuple[int, int]] = {
    **{f"deny_reminder_races/connector_write/reminder/{shape}/nothing": (1, 1)
       for shape in ("waits", "lags", "failed")},
    **{f"late_hook/bash/reminder/{shape}/nothing": (1, 1) for shape in ("waits", "lags", "failed")},
    **{f"queued_after_screen/bash/reminder/{shape}/nothing": (1, 1) for shape in ("waits", "failed")},
    **{f"late_earlier_hook/bash/{delivery}/{shape}/nothing": (1, 1)
       for delivery in ("dropped", "reminder") for shape in ("waits", "lags", "failed")},
    **{f"late_other_tool_hook/bash/{delivery}/{shape}/nothing": (1, 1)
       for delivery in ("dropped", "reminder") for shape in ("waits", "lags", "failed")},
    **{f"queued_reads_fail/bash/reminder/{shape}/nothing": (1, 1) for shape in ("waits", "failed")},
    **{f"teammate_reminder_beside/{prompt}/reminder/lags/nothing": (1, 1) for prompt in ("edit", "bash")},
    "repeat_reminder/bash/reminder/lags/nothing": (1, 1),
    **{f"{scenario}/bash/reminder/lags/nothing": (1, 1)
       for scenario in ("subagent_repeat_reminder", "subagent_repeat_reminder_other_id")},
    **{f"{scenario}/bash/reminder/waits/nothing": (1, 1)
       for scenario in ("waits_then_lags_repeat_reminder", "lags_then_waits_repeat_reminder")},
    "restart_then_view_over_3/bash/hook/lags/nothing": (1, 1),
    **{f"{scenario}/bash/reminder/lags/nothing": (1, 1)
       for scenario in ("reminded_7_4_after_view_over", "reminded_7_4_after_transcript_view")},
}
#: The 22 cells where a screen rule could close a shown dialog's card or part one dialog in two, by the risk each
#: guards: a dark screen's settle that closes the shown dialog's card, hidden reads or a late header that part the
#: dialog, another agent's reminder that joins a card, and a teammate's name another only starts. Each passes the bar
#: (``test_the_screen_rule_risk_cells_pass_the_bar``).
SCREEN_RULE_RISKS: dict[str, str] = {
    **{f"dark_long/bash/{cut}/nothing": "dark_settle_closes_shown_dialog"
       for cut in ("reminder/failed", "dropped/lags", "dropped/failed")},
    **{f"view_over_{reads}/bash/{cut}/nothing": "hidden_reads_part_dialog"
       for reads in (3, 4) for cut in ("reminder/lags", "reminder/failed", "dropped/lags", "dropped/failed")},
    **{f"tall_teammate_header_late/bash/{delivery}/{shape}/nothing": "late_header_parts_dialog"
       for delivery in ("dropped", "reminder") for shape in ("waits", "lags", "failed")},
    **{f"writer_then_tall_teammate/bash/reminder/{shape}/nothing": "late_header_parts_dialog"
       for shape in ("lags", "failed")},
    **{f"{scenario}/bash/reminder/lags/nothing": "other_agents_reminder_joins_card"
       for scenario in ("same_type_back_to_back", "same_type_back_to_back_long")},
    "teammates_prefix_back_to_back/bash/reminder/lags/nothing": "prefix_names_join_dialogs",
}
#: The scenarios where a held answer, or a failed, redrawn, cut or unreadable screen, could add a false card, which the
#: head keeps as the base has them.
FALSE_CARD_RISKS = frozenset({
    "allow_held", "deny_held", "screen_fails_twice", "screen_flicker", "label_changes", "panel_unreadable",
    "nudge_unreadable", "trust_listed",
})
#: The scenarios whose mirror drops for good at 20, after the screen read the dialog on two polls.
SCREEN_LOST = frozenset({
    "mirror_lost", "mirror_lost_beside", "mirror_lost_long", "mirror_lost_subagent_bash", "mirror_lost_parallel_bash",
    "endless_tool_mirror_lost", "esc_after_mirror_lost", "dark_long",
})
#: The scenarios whose cells the head leaves as the base has them.
KEPT = frozenset({
    "allow_held", "deny_held", "linear_prompt", "answered_unseen", "answered_seen_once", "trust_prompt",
    "effort_nudge", "user_panel", "panel_unreadable", "nudge_unreadable", "trust_listed", "allow_then_same_tool_held",
    "deny_then_same_tool_held",
})


def load(commit: str) -> ScreensCapture:
    path = FIXTURES / f"agent_view_screens_both_ways_{commit}.json"
    return ScreensCapture.model_validate_json(path.read_text(encoding="utf-8"))


def _pairs() -> list[tuple[ScreensOutcome, ScreensOutcome]]:
    return list(zip(load(BASE_COMMIT).outcomes, load(HEAD_COMMIT).outcomes, strict=True))


def _wanted(outcome: ScreensOutcome) -> list[PromptVerdict]:
    return [prompt for prompt in outcome.verdict.prompts if prompt.wants_card]


def _reason(cell: ScreensCell) -> Reason | None:
    """The reason the head changes ``cell``, from its fields, or None where it must not."""
    scenario, shape, delivery = cell.scenario, cell.agent_list, cell.delivery
    if cell.side == "must_stay_free" or scenario in KEPT:
        return None
    if delivery == "hook":
        # A delivered hook keeps its one card, except after a restart's lagging row or from a late shim.
        if scenario == "sidecar_restart" and shape == "lags":
            return "restart_lag_reopen"
        if scenario == "late_hook":
            if shape == "waits":
                return "late_hook_takes_over"
            return None if cell.prompt == "elicitation" else "screen_before_late_report"
        if scenario == "waits_then_lags":
            return "lag_after_wait_reopen"
        # A teammate's hook goes to the teammate's own process, so its dialog reaches this sidecar as a dropped one.
        if scenario == "teammate_then_writer":
            return "writer_hook_takes_screen_card"
        if scenario in ("teammate_then_writer_long", "tall_writer_then_teammate"):
            return "screen_names_tool" if shape == "waits" else "screen_without_wait"
        if scenario == "cleared_then_tall_teammate" and shape == "waits":
            return "screen_names_tool"
        if scenario == "restart_then_view_over_3" and shape == "lags":
            # The restart's lagging row closes the hook's card at 10 and the reminder's at 15 at both commits; the head
            # keeps the reminder's card until three hidden reads clear it at 30, and the dialog reopens it at 35.
            return "cleared_card_reopens"
        return None
    if cell.prompt == "elicitation":
        # An elicitation reads unreadable, which opens nothing without a waiting row, and its reminder is no
        # permission prompt's, so upstream's rule leaves it alone.
        if scenario == "late_reminder" and shape == "waits":
            return "same_verdict_ask_moves"
        if scenario == "one_prompt" and delivery == "dropped" and shape == "waits" and cell.beside != "nothing":
            return "beside_holds_no_dialog"
        return None
    reminder_lags = delivery == "reminder" and shape == "lags"
    usual: Reason = ("reminder_card_kept_on_screen" if reminder_lags
                     else "screen_without_wait" if delivery == "dropped" and shape != "waits"
                     else "screen_names_tool")
    if scenario in SCREEN_LOST and ((delivery == "dropped" and shape != "waits") or reminder_lags):
        # Once the mirror drops at 20, a card only the screen opened expires, and the lagging row closes the reminder's
        # card as the base's rule does.
        return "lost_screen_leaves_base_rules"
    if (edge := _reopen_guard_edge_reason(cell, usual)) is not None:
        return edge
    if scenario.startswith("covered_"):
        # A's command running on: where the list lags, the busy row after the covered reads parts B's reminder, which
        # comes more than _RESENT_REMINDER_WITHIN after the last uncovered read. A's report at 31.5 parts them wherever
        # the list stands.
        if "_long_" in scenario:
            return "covered_read_busy_row_parts_next_dialog" if shape == "lags" else usual
        return "new_reminder_parts_dialogs"
    if scenario.startswith("quick_"):
        # Where no waiting row parts them, A's card closes and B's call in the writer's session file gives B its own.
        return usual if shape == "waits" else "next_dialog_after_clear_gets_own_card"
    if scenario in ("teammate_header_cut_then_named", "teammate_header_named_then_cut"):
        # A header cut before " · from" posts no agent and header_shown false, so it parts nothing.
        return usual
    if scenario == "mirror_returns":
        return "mirror_return_reopens_card" if usual != "screen_names_tool" else usual
    if scenario in ("subagent_repeat_reminder", "subagent_repeat_reminder_other_id",
                    "waits_then_lags_repeat_reminder", "lags_then_waits_repeat_reminder"):
        # A busy row between the two reminders parts them, as in repeat_reminder where the list lags.
        if shape == "lags" or scenario in ("waits_then_lags_repeat_reminder", "lags_then_waits_repeat_reminder"):
            return "busy_row_parts_reminder"
        # Another agent_id joins the card while the screen held the one dialog and the subagent's folder has no file.
        return usual
    if scenario in ("one_prompt", "two_prompts"):
        if delivery == "reminder" and cell.beside == "linear_call":
            return "linear_card_narrowed"
        if delivery == "dropped" and shape == "waits" and (cell.beside != "nothing" or scenario == "two_prompts"):
            return "beside_holds_no_dialog"
        return usual
    if scenario == "sidecar_restart":
        return "restart_lag_reopen" if reminder_lags else usual
    if scenario == "subagent_beside":
        return "label_rules_out_ask" if shape == "waits" else usual
    if scenario in ("writer_behind_subagent", "write_as_edit_queued"):
        return "label_rules_out_ask"
    if scenario == "late_hook":
        if shape != "waits":
            return "screen_before_late_report"
        # A waiting row opened the list's card at 15 at both commits, and the reminder's stray card closes at 35 at both.
        return None
    if scenario == "late_reminder":
        return "screen_names_tool" if shape == "waits" else "screen_before_late_report"
    if scenario in ("timeout_every_poll", "timeout_long", "form_after_permission_reads_time_out"):
        return "failed_reads_keep_reminder_card" if reminder_lags else None
    if scenario in ("two_tools_reads_time_out", "same_tool_twice_reads_time_out"):
        return "new_reminder_parts_unread_dialogs" if delivery == "reminder" and shape != "waits" else None
    if scenario == "two_tools_mirror_lost":
        # Where the list lags, the screen read the first dialog once before the mirror dropped, so both commits close
        # each reminder card at the next busy row.
        return "new_reminder_parts_unread_dialogs" if delivery == "reminder" and shape == "failed" else None
    if scenario in ("allow_then_same_tool_reads_time_out", "deny_then_same_tool_reads_time_out"):
        # From 10 on no screen reading comes, so only the reminder or the waiting row opens the new dialog's card.
        return "sent_answer_frees_unread_dialog" if delivery == "reminder" or shape == "waits" else None
    if scenario == "late_other_tool_hook":
        return "label_rules_out_stale_hook"
    if scenario in ("same_tool_twice", "same_tool_twice_on_poll", "titles_alike", "titles_both_cut"):
        # A waiting row parts the dialogs at both commits, except in titles_both_cut, whose gap no poll sees.
        if delivery == "reminder" and (shape != "waits" or scenario == "titles_both_cut"):
            return "new_reminder_parts_dialogs"
        return usual
    if scenario == "titles_alike_full":
        return "full_labels_kept_apart"
    if scenario.startswith(("teammate_reminder_beside", "repeat_reminder")):
        # A second reminder while the writer's reminder card is open: a teammate's, or the same dialog's again. A failed
        # read says nothing of the dialog, so one failed read changes nothing; with every read timed out, no reading
        # names the tool or opens the teammate's card. Where the list lags with every read clear, the busy row between
        # the reminders parts them.
        unread = scenario.endswith("_reads_time_out")
        if shape == "lags":
            if unread:
                return "unread_second_reminder_joins_card"
            return "second_reminder_joins_kept_card" if scenario.endswith("_read_fails") else "busy_row_parts_reminder"
        if unread:
            return None
        return "teammate_reminder_joins_card" if shape == "failed" and scenario.startswith("teammate") else usual
    if scenario == "teammate_same_tool_back_to_back":
        return "screen_agent_parts_dialogs"
    if scenario in ("view_over_3", "view_over_4"):
        # A waiting row keeps the card at both commits; a reminder's card with no row outlasts the hidden reads; else
        # three hidden reads close it and the dialog reopens it.
        if shape == "waits":
            return "screen_names_tool"
        return "reminder_card_outlasts_hidden_reads" if delivery == "reminder" and shape == "failed" \
            else "cleared_card_reopens"
    if scenario in ("writer_then_tall_teammate", "tall_writer_then_teammate"):
        # The second dialog's reminder comes after the first dialog's tool reported, so it marks a new dialog.
        return "new_reminder_parts_dialogs" if delivery == "reminder" and shape != "waits" else usual
    if scenario in ("same_type_back_to_back", "same_type_back_to_back_long"):
        return "reminder_agent_id_parts_dialogs" if delivery == "reminder" else usual
    if scenario == "same_type_back_to_back_no_agent_id":
        return "new_reminder_parts_dialogs"
    if scenario == "same_type_back_to_back_long_no_agent_id":
        # No report, no agent_id and alike headers: only a busy row parts the two dialogs.
        return "busy_row_parts_reminder" if shape == "lags" else usual
    if scenario in ("teammates_back_to_back", "teammates_prefix_back_to_back"):
        return "screen_agent_parts_dialogs"
    if scenario == "teammate_then_writer":
        return "screen_agent_parts_dialogs"
    if scenario in ("teammate_then_writer_long", "denied_then_retry"):
        # Three readings of no dialog close the first card, so the second reminder or reading opens its own.
        return "screen_frees_next_reminder" if delivery == "reminder" and shape == "failed" else usual
    if scenario == "hookless_same_tool_long_gap" and shape == "failed":
        # No hook and no row: the sidecar sees no turn, so the screen opens nothing at either commit.
        return None
    if scenario.startswith("reminded_after_"):
        # The reminder sent again at 39 comes after covered reads, so it joins the kept card. Under the view desktop
        # main doesn't recognize where the list failed, the reminder's card with no row outlasts the hidden reads.
        if reminder_lags:
            return "second_reminder_joins_kept_card"
        if scenario == "reminded_after_view_over" and delivery == "reminder" and shape == "failed":
            return "reminder_card_outlasts_hidden_reads"
        return usual
    if scenario == "waits_then_lags":
        return "screen_keeps_card_after_wait"
    if scenario == "lags_then_waits":
        return "screen_keeps_card_before_wait" if delivery == "reminder" else "screen_opens_before_wait"
    if scenario == "unknown_then_new":
        return "screen_frees_next_reminder" if delivery == "reminder" and shape == "failed" else usual
    if scenario in ("allow_then_same_tool", "deny_then_same_tool"):
        return "sent_answer_stands_for_nothing"
    if scenario in ("queued_after_screen", "queued_reads_fail") and cell.prompt == "bash":
        if delivery == "dropped" and shape == "waits":
            return "subagent_hook_takes_screen_card"
        return "kept_card_taken_over_leaves_stray" if reminder_lags else usual
    if scenario in ("queued_after_screen", "queued_reads_fail", "connector_queued", "connector_queued_cut"):
        # The label rules out the subagent's request: an Edit for a Bash or Write dialog, or Linear for "Claude Do…",
        # which a cut connector label matches only by what it starts.
        keeps = shape == "waits" if delivery == "dropped" else not reminder_lags
        return "label_keeps_writer_card" if keeps else usual
    return usual


def _reopen_guard_edge_reason(cell: ScreensCell, usual: Reason) -> Reason | None:
    """The reason the head changes a cell of ``_reopen_guard_edges`` that a hook doesn't announce, or None for a cell of
    another group."""
    scenario, shape, delivery = cell.scenario, cell.agent_list, cell.delivery
    reminder_lags = (delivery, shape) == ("reminder", "lags")
    if scenario in ("view_over_5", "view_over_6"):
        if shape == "waits":
            return "screen_names_tool"
        return "long_view_closes_reminder_card" if (delivery, shape) == ("reminder", "failed") \
            else "long_view_opens_second_card"
    if scenario.startswith("cleared_"):
        # B's header differs from A's, or its call never reaches the writer's file, so A's card never opens again for B.
        if scenario == "cleared_then_cut_subagent":
            return "cut_header_names_first_only"
        return "screen_names_tool" if shape == "waits" else "next_dialog_after_clear_gets_own_card"
    if scenario == "retry_call_written_late":
        # A's rejection result is in the writer's file, so A's card never opens again for B.
        return "screen_names_tool" if shape == "waits" else "next_dialog_after_clear_gets_own_card"
    if scenario == "restart_then_view_over_3":
        if shape == "waits":
            return "screen_names_tool"
        if delivery == "dropped":
            return "restart_loses_reopen"
        return "cleared_card_reopens" if shape == "lags" else "reminder_card_outlasts_hidden_reads"
    if scenario in ("next_in_window_after_transcript_view", "next_in_window_after_read_fails",
                    "same_type_next_in_window"):
        # Where nothing came, the screen reads one Bash dialog from 10 to 60 and B never gets a card at either commit.
        return "waiting_call_parts_reminder_in_window" if reminder_lags else usual
    if scenario in ("reminded_7_4_after_view_over", "reminded_6_0_after_view_over",
                    "reminded_7_4_after_transcript_view"):
        if reminder_lags:
            return "second_reminder_joins_kept_card" if "_6_0_" in scenario else "late_resent_reminder_parts_at_both"
        if scenario.endswith("_view_over") and shape == "failed":
            return "reminder_card_outlasts_hidden_reads"
        return usual
    if scenario == "agent_id_tall_teammates":
        return "reminder_agent_id_parts_dialogs" if shape == "lags" else usual
    if scenario == "reminder_card_then_hookless_retry":
        return "next_dialog_after_clear_gets_own_card" if shape == "lags" else usual
    return None


def gained_closed_early(base: ScreensOutcome, head: ScreensOutcome) -> dict[str, int]:
    """The dialogs that want a card and get none at the base, whose head card the sidecar closed while the dialog
    showed, with how many such closes each has. The head's card for such a dialog is a gain over the base, so its early
    close is reported as a gained card closed early and does not count against the head as a false close."""
    return {new.key: len(new.false_close) for old, new in zip(base.verdict.prompts, head.verdict.prompts, strict=True)
            if old.wants_card and not old.cards and new.false_close}


def _fails_bar(base: ScreensOutcome, head: ScreensOutcome) -> list[str]:
    """What fails the bar in one cell: each dialog that loses its catch, and a rise in extra cards, in false closes
    (``PromptVerdict.false_close``: a card the sidecar closed while its dialog showed, as answered in the Terminal,
    expired or withdrawn, even one it opened again, or one closed as answered in the Terminal where the Inbox or an exit
    ended the dialog), or in cards left open at the end, each of which stands for no dialog once the dialog closed; and
    each card the sidecar opened again for a dialog other than the one it first stood for (``_reopened_for_next``),
    whose record misstates which dialog it stands for and since when. A close of a card for a dialog the base gives no
    card at all is a gained card closed early (``gained_closed_early``), which is reported and does not fail the bar; a
    close of a card for a dialog the base did give a card counts in full."""
    found = [f"{old.key} lost its catch" for old, new in zip(_wanted(base), _wanted(head), strict=True)
             if old.caught and not new.caught]
    if head.verdict.extra > base.verdict.extra:
        found.append(f"extra cards {base.verdict.extra} -> {head.verdict.extra}")
    false_close = head.verdict.false_close - sum(gained_closed_early(base, head).values())
    if false_close > base.verdict.false_close:
        found.append(f"false closes {base.verdict.false_close} -> {false_close}")
    if len(head.verdict.left_open) > len(base.verdict.left_open):
        found.append(f"cards left open {len(base.verdict.left_open)} -> {len(head.verdict.left_open)}")
    if (reopened := sorted(set(_reopened_for_next(head)) - set(_reopened_for_next(base)))):
        found.append(f"reopened for the next dialog: {', '.join(reopened)}")
    return found


def _elicits(outcome: ScreensOutcome, key: str) -> bool:
    """Whether the dialog ``key`` is an MCP server's form, which desktop main can't read as a permission."""
    names, = [shown.names for shown in outcome.shown if shown.key == key]
    return PROMPTS["elicitation"].elicitation[1] in names


def _strays_hold(reason: Reason, base: ScreensOutcome, head: ScreensOutcome) -> bool:
    """Whether the head's stray cards are the base's, or what ``STRAYS`` says the reason does to them."""
    strays = [[by.opened_at for by in outcome.asks if by.ask in outcome.verdict.stray] for outcome in (base, head)]
    change = STRAYS.get(reason)
    if change == "removed":
        return strays[1] == []
    if change == "added":
        return len(strays[1]) == len(strays[0]) + 1 and set(strays[0]) <= set(strays[1])
    return strays[0] == strays[1]


def _holds(reason: Reason | None, base: ScreensOutcome, head: ScreensOutcome) -> str | None:
    """What is wrong with the head's verdict for ``reason``, or None when it is the reason's change: no dialog loses its
    catch or gets it later, a dialog the base missed gets one card or stays as the base had it, each reason adds or
    removes the cards ``EXTRA_CARDS`` says and no more, a dialog that wants no card keeps its count of cards and of
    false closes, the stray cards change only as ``STRAYS`` says, and every card the head adds names the dialog's tool
    unless desktop main can't read the dialog as a permission (an elicitation) or no reading came (``NAMELESS``, or a
    scenario whose every read timed out)."""
    if reason is None or reason in SAME_VERDICT:
        return None if head.verdict == base.verdict else "the verdict changed"
    for old, new in zip(base.verdict.prompts, head.verdict.prompts, strict=True):
        if not old.wants_card:
            if (len(new.cards), len(new.false_close)) != (len(old.cards), len(old.false_close)):
                return f"{old.key}, which wants no card, has other cards"
            continue
        if not new.caught:
            if old.caught:
                if LOSES.get(reason) != old.key:
                    return f"{old.key} has no card"
            elif new.cards != old.cards:
                return f"{old.key}, missed at both, has other cards"
            continue
        if old.caught and new.caught_at > old.caught_at:
            return f"{old.key} was caught later"
        added = len(new.cards) - len(old.cards)
        dialogs, more = EXTRA_CARDS.get(reason, ((old.key,), 0))
        if added != (0 if old.caught else 1) + (more if old.key in dialogs else 0):
            return f"{old.key} has {added} more cards"
        unread = head.cell.scenario.endswith("_reads_time_out")
        if not new.named and not _elicits(head, old.key) and reason not in NAMELESS and not unread:
            return f"{old.key} has no card naming its tool"
    if not _strays_hold(reason, base, head):
        return "the stray cards changed"
    return None


def _reopened_for_next(outcome: ScreensOutcome) -> list[str]:
    """The cards the sidecar opened again for a dialog other than the one they first stood for: the card keeps the
    first dialog's ``opened_at`` and loses its answer, so it reads as the next dialog's card waiting since then."""
    return [ask.ask for ask in outcome.asks if ask.reopened_at is not None and ask.ask not in outcome.setup
            and _owner(ask.model_copy(update={"reopened_at": None}), outcome.shown) != _owner(ask, outcome.shown)]


def numbers(pairs: list[tuple[ScreensOutcome, ScreensOutcome]]) -> dict[str, int]:
    """Catches over the prompts that want a card, extra cards (``duplicates`` of them open beside another card of the
    dialog), false closes, cards in the cells that must stay free, asks left open, cards reopened for the next dialog,
    named prompts, and the
    dialogs whose last card closes later or sooner at the head, from cards that closed at both commits."""
    found = dict.fromkeys(NUMBERS, 0)
    for base, head in pairs:
        found["cells"] += 1
        found["stay_free_cells"] += base.cell.side == "must_stay_free"
        for side, outcome in (("base", base), ("head", head)):
            found[f"extra_{side}"] += outcome.verdict.extra
            found[f"duplicates_{side}"] += outcome.verdict.duplicates
            found[f"false_close_{side}"] += outcome.verdict.false_close
            found[f"left_open_{side}"] += len(outcome.verdict.left_open)
            found[f"reopened_for_next_{side}"] += len(_reopened_for_next(outcome))
            if outcome.cell.side == "must_stay_free":
                found[f"stay_free_cards_{side}"] += outcome.verdict.extra
        for old, new in zip(_wanted(base), _wanted(head), strict=True):
            found["prompts"] += 1
            found["caught_base"] += old.caught
            found["caught_head"] += new.caught
            found["gained"] += new.caught and not old.caught
            found["lost"] += old.caught and not new.caught
            if old.caught and new.caught:
                found["caught_sooner"] += new.caught_at < old.caught_at
                found["caught_later"] += new.caught_at > old.caught_at
            found["named_base"] += old.named
            found["named_head"] += new.named
            if len(old.cards) == len(new.cards) == 1 and None not in (old.last_close, new.last_close):
                found["closes_later"] += new.last_close > old.last_close
                found["closes_sooner"] += new.last_close < old.last_close
    return found


def table(pairs: list[tuple[ScreensOutcome, ScreensOutcome]]) -> str:
    """The numbers, then each changed cell, its base and head per dialog, and its reason, as Markdown."""
    def words(prompt: PromptVerdict) -> str:
        caught = f"card at {prompt.caught_at:g} s" if prompt.caught else "no card"
        false_close = f", {len(prompt.false_close)} closed while it showed" if prompt.false_close else ""
        return f"{prompt.key}: {caught}, {len(prompt.cards)} card(s){', named' if prompt.named else ''}{false_close}"

    found = numbers(pairs)
    gained_early = {base.cell.id: sum(gained_closed_early(base, head).values()) for base, head in pairs}
    gained_early = {cell: closes for cell, closes in gained_early.items() if closes}
    per_100 = {side: 100 * found[f"extra_{side}"] / found["cells"] for side in ("base", "head")}
    per_dialog = {side: 100 * found[f"extra_{side}"] / found["prompts"] for side in ("base", "head")}
    lines = [
        (f"Base {BASE_COMMIT}, head {HEAD_COMMIT}: {found['cells']} cells ({found['stay_free_cells']} must stay free), "
         f"{found['prompts']} dialogs that want a card."), "",
        (f"- Catches: base {found['caught_base']}, head {found['caught_head']}; gained {found['gained']}, lost "
         f"{found['lost']}; sooner {found['caught_sooner']}, later {found['caught_later']}."),
        (f"- Extra cards: base {found['extra_base']} ({per_100['base']:.2f} per 100 cells), head {found['extra_head']} "
         f"({per_100['head']:.2f} per 100 cells); per 100 dialogs that want a card: base {per_dialog['base']:.2f}, "
         f"head {per_dialog['head']:.2f}; open beside another card of the dialog: base "
         f"{found['duplicates_base']}, head {found['duplicates_head']}."),
        (f"- False closes (a card the sidecar closed while its dialog showed, even one it opened again): base "
         f"{found['false_close_base']}, head {found['false_close_head']}. Cards reopened for the next dialog: base "
         f"{found['reopened_for_next_base']}, head {found['reopened_for_next_head']}."),
        (f"- Gained cards closed early (the head's close of a card for a dialog the base gives no card, which the bar "
         f"doesn't hold against the head): {sum(gained_early.values())} in {len(gained_early)} cells"
         + (f": {', '.join(f'`{cell}`' for cell in gained_early)}." if gained_early else ".")),
        (f"- Cards in cells that must stay free: base {found['stay_free_cards_base']}, head "
         f"{found['stay_free_cards_head']}. Asks left open: base {found['left_open_base']}, head "
         f"{found['left_open_head']}."),
        f"- Dialogs whose card names the tool: base {found['named_base']}, head {found['named_head']}.", "",
        "| Cell | Base | Head | Reason |", "| --- | --- | --- | --- |",
    ]
    for base, head in pairs:
        reason = _reason(base.cell)
        if reason is None:
            continue
        lines.append(f"| `{base.cell.id}` | {'; '.join(words(p) for p in base.verdict.prompts)} | "
                     f"{'; '.join(words(p) for p in head.verdict.prompts)} | {REASONS[reason]} |")
    return "\n".join(lines) + "\n"


def test_the_fixtures_name_their_commits_and_hold_every_cell():
    base, head = load(BASE_COMMIT), load(HEAD_COMMIT)
    assert (base.commit, base.tree, head.commit, head.tree) == (
        BASE_COMMIT, f"base-{BASE_COMMIT}", HEAD_COMMIT, f"head-{HEAD_COMMIT}",
    )
    assert [outcome.cell for outcome in base.outcomes] == [outcome.cell for outcome in head.outcomes] == list(CELLS)
    # The base's contract has no screen, so its polls posted none, as its desktop main does.
    assert {outcome.screen_posted for outcome in base.outcomes} == {False}
    assert {outcome.screen_posted for outcome in head.outcomes} == {True}


def test_each_verdict_is_judges_reading_of_its_run():
    for base, head in _pairs():
        for outcome in (base, head):
            assert outcome.verdict == judge(shown=outcome.shown, setup=outcome.setup, checkpoints=outcome.checkpoints,
                                            closes=outcome.closes, asks=outcome.asks), outcome.cell.id


def test_the_cells_use_claude_code_2_1_355s_recorded_bodies_and_timing():
    """The four recorded prompts' PermissionRequest fields are the module's, and their reminder comes 6 s later."""
    for run, kind in (("bash", "bash"), ("connector_read", "connector_read"), ("connector_write", "connector_write"),
                      ("requires_user_interaction", "requires_interaction")):
        hooks = [json.loads(line) for line in (RECORDINGS / f"{run}.jsonl").read_text(encoding="utf-8").splitlines()]
        request, = [hook for hook in hooks if hook["event"] == "PermissionRequest"]
        reminder, = [hook for hook in hooks if hook["event"] == "Notification"]
        recorded = {key: value for key, value in request["body"].items()
                    if key not in ("session_id", "transcript_path", "cwd", "prompt_id", "hook_event_name")}
        assert recorded == permission_fields(PROMPTS[kind]), run
        assert reminder["body"]["notification_type"] == "permission_prompt"
        assert round(reminder["t"] - request["t"]) == REMINDER_AFTER


def test_the_numbers_both_ways():
    """439 catches gained and 3 lost, 26 caught sooner and none later, over 1,787 dialogs that want a card (1,225
    caught at the base, 1,661 at the head; 30 of the gains are cards only the screen opened whose close while the
    dialog shows counts as a false close and as a gained card closed early). Extra cards fall from 52 to 45 in 1,358
    cells (3.83 to 3.31 per 100). No cell holds two of a dialog's cards open at once at either commit. False closes
    fall from 229 to 66, cards in cells that must stay free stay at 3, and asks left open fall from 24 to 11. At the
    head 15 cards open again for a dialog other than the one they first stood for, and none at the base. Dialogs whose
    card names the tool rise from 536 to 1,565. Of the dialogs with one card at both commits, 169 close later at the
    head (the screen keeps a reminder card the base's lagging row closed at 15, or holds a card until readings of no
    dialog) and 130 sooner (the screen, a tool's report or the next dialog's reminder closes a reminder card before the
    turn's Stop)."""
    assert numbers(_pairs()) == NUMBERS


def test_every_changed_cell_has_its_reason_and_every_other_cell_holds():
    found: dict[str, str] = {}
    reasons: set[Reason] = set()
    for base, head in _pairs():
        reason = _reason(base.cell)
        changed = head.verdict != base.verdict or head.asks != base.asks
        if reason is None and changed:
            found[base.cell.id] = "changed with no reason"
        elif reason is not None and not changed:
            found[base.cell.id] = f"unchanged, though {reason} predicts a change"
        elif (miss := _holds(reason, base, head)) is not None:
            found[base.cell.id] = f"{reason}: {miss}"
        if reason is not None:
            reasons.add(reason)
            gains = any(not old.caught and new.caught for old, new in zip(_wanted(base), _wanted(head), strict=True))
            if reason not in GAINS_SOMETIMES:
                assert (reason in GAINS) is gains, base.cell.id
    assert not found, "\n".join(f"{cell}: {miss}" for cell, miss in found.items())
    assert reasons == set(REASONS)


def _bar(pairs: list[tuple[ScreensOutcome, ScreensOutcome]]) -> tuple[dict[str, str], dict[str, Reason | None]]:
    """The cells that fail the bar, with their reason and failures, and the cells whose rise ``JUSTIFIED`` covers."""
    failing, justified = {}, {}
    for base, head in pairs:
        reason = _reason(base.cell)
        failures = _fails_bar(base, head)
        lost = [failure for failure in failures if failure.endswith("lost its catch")]
        if lost or (failures and reason not in JUSTIFIED):
            failing[base.cell.id] = f"{reason}: {'; '.join(failures)}"
        elif failures:
            justified[base.cell.id] = reason
    return failing, justified


def test_the_cells_that_fail_the_bar_are_the_pinned_ones():
    """The head fails the bar in the 10 cells of ``FAILING``, each for a reason ``FAILS`` explains, and in no other
    cell: 6 of ``long_view_opens_second_card`` (one extra card each), 2 of ``long_view_closes_reminder_card`` (one
    false close each) and 2 of ``restart_loses_reopen`` (one extra card each). No card opens again for the next dialog
    and no dialog loses its catch. This pins them so a change shows; it does not pass the bar
    (``test_the_bar_passes``)."""
    pairs = _pairs()
    failing, _ = _bar(pairs)
    assert {cell: why.split(":")[0] for cell, why in failing.items()} == FAILING
    assert set(FAILING.values()) == set(FAILS)
    assert {head.cell.id: _reopened_for_next(head) for _, head in pairs if _reopened_for_next(head)} == {}
    lost = {base.cell.id: old.key for base, head in pairs for old, new in zip(_wanted(base), _wanted(head), strict=True)
            if old.caught and not new.caught}
    assert lost == {cell: dialog for cell, reason in FAILING.items() if (dialog := LOSES.get(reason))} == {}


@pytest.mark.xfail(strict=True, reason="the head fails the bar in the 10 cells of FAILING")
def test_the_bar_passes():
    """The bar: the head loses no catch the base had, and no cell rises over the base in extra cards, in false closes
    (any sidecar close of a card while its dialog shows, expired and withdrawn included, even when the card opens
    again) or in asks left open at the end. The one exception is an extra card that is justified (``JUSTIFIED``).
    Where the base gives a dialog no card at all, the head's card is a gain, so its early close is a gained card closed
    early (``gained_closed_early``), counted and listed by ``table`` and not held against the head; a close of a card
    for a dialog the base did give a card counts in full. Extra cards at both commits (``AT_BOTH``) are reported and
    don't fail the head. A card the sidecar opens again for a dialog other than the one it first stood for fails the
    head too (``_reopened_for_next``), since its record misstates which dialog it stands for and since when.

    The head fails the bar against the base in the 10 cells of ``FAILING``, so this test is a strict expected failure:
    it turns into a failure once the head passes the bar, and the mark comes off then.
    It adds an extra card over the base in 5 more cells, each justified: 2 of ``restart_lag_reopen`` (both commits close
    the card falsely at 20 after a restart, and the head's second card at 25 is the only one the person can answer until
    40), 2 of ``kept_card_taken_over_leaves_stray`` (the stray at 42.5 is the one both commits leave where the list
    waits or failed; the base avoids it only by a false close at 15) and 1 of ``lag_after_wait_reopen`` (both commits
    close the hook's card falsely at 20, and the head's second card is the only one the person can answer until 40). The
    32 cells of ``AT_BOTH`` hold one extra card at both commits. Of the head's 66 false closes, 30 are gained cards
    closed early, in 30 cells."""
    pairs = _pairs()
    failing, justified = _bar(pairs)
    at_both = {base.cell.id: (base.verdict.extra, head.verdict.extra) for base, head in pairs
               if base.verdict.extra and head.verdict.extra}
    assert at_both == AT_BOTH
    assert justified == {
        **{f"sidecar_restart/bash/{delivery}/lags/nothing": "restart_lag_reopen" for delivery in ("hook", "reminder")},
        "queued_after_screen/bash/reminder/lags/nothing": "kept_card_taken_over_leaves_stray",
        "queued_reads_fail/bash/reminder/lags/nothing": "kept_card_taken_over_leaves_stray",
        "waits_then_lags/bash/hook/waits/nothing": "lag_after_wait_reopen",
    }
    assert set(justified.values()) <= set(JUSTIFIED)
    gained_early = {base.cell.id: gained_closed_early(base, head) for base, head in pairs}
    assert {cell for cell, closes in gained_early.items() if closes} == {
        cell for cell, risk in CLEAR_AND_REOPEN_RISKS.items() if risk == "screen_card_expires_while_shown"} | {
        f"{scenario}/bash/dropped/{shape}/nothing"
        for scenario in ("view_over_3", "view_over_4", "mirror_returns", "view_over_5", "view_over_6",
                         "restart_then_view_over_3")
        for shape in ("lags", "failed")}
    assert failing == {}, (
        f"the head ({HEAD_COMMIT}) fails the bar against the base ({BASE_COMMIT}) in {len(failing)} cells:\n"
        + "\n".join(f"{cell}: {why}" for cell, why in failing.items()))


def test_the_screen_rule_risk_cells_pass_the_bar():
    """Each of the 22 cells of ``SCREEN_RULE_RISKS`` passes the bar: worker10 and subagent B keep their catch, a late
    teammate header parts nothing, ``view_over_3`` and ``view_over_4`` where the reminder came hold one card (through
    the hidden reads where the list failed), and ``dark_long`` where only the reminder came and the list failed closes
    nothing at 140. ``dark_long`` where nothing came, whose screen card expires at 20
    (``lost_screen_leaves_base_rules``), and ``view_over_3`` and ``view_over_4`` where nothing came, whose card closes
    at 30 and opens again (``cleared_card_reopens``), are gained cards closed early."""
    by_id = {base.cell.id: (base, head) for base, head in _pairs()}
    assert {cell for cell in SCREEN_RULE_RISKS if _fails_bar(*by_id[cell])} == set()
    assert {cell for cell in SCREEN_RULE_RISKS if gained_closed_early(*by_id[cell])} == {
        f"{scenario}/bash/dropped/{shape}/nothing" for scenario in ("dark_long", "view_over_3", "view_over_4")
        for shape in ("lags", "failed")}


def test_a_card_only_the_screen_opened_expires_when_the_mirror_drops():
    """Where the mirror drops at 20 and no hook or reminder came while the list lags or failed, the screen's card opens
    at 15 and expires at 20 (``_drop_unbacked``), while the dialog still shows until 33, 40, 90 or 200. The judge counts
    the dialog as caught at 15 and the expiry as a false close, a gained card closed early in these 18 cells
    (``lost_screen_leaves_base_rules``). In ``mirror_returns`` the card expires at 20 as well, then opens again at 40
    when the mirror comes back (``mirror_return_reopens_card``), so it ends answered, not expired. No card expires
    while its dialog shows at the base."""
    found = {}
    for base, head in _pairs():
        for side, outcome in (("base", base), ("head", head)):
            shows = {shown.key: shown for shown in outcome.shown}
            for prompt in outcome.verdict.prompts:
                for ask in outcome.asks:
                    if ask.ask in prompt.cards and ask.state == "expired" and ask.closed_at is not None \
                            and ask.closed_at < shows[prompt.key].shows_until:
                        found[(side, base.cell.id)] = (ask.opened_at, ask.closed_at)
    assert found == {
        ("head", f"{scenario}/{prompt}/dropped/{shape}/nothing"): (15.0, 20.0)
        for scenario, prompt in (*((name, "bash") for name in sorted(SCREEN_LOST)), ("mirror_lost_long", "edit"))
        for shape in ("lags", "failed")
    }


def test_held_and_unreadable_screens_open_no_false_card():
    """Where a held answer, a failed, redrawn, cut or unreadable screen, or a late hook with no waiting row could add a
    false card (``FALSE_CARD_RISKS``), the head opens no card the base didn't and closes none early."""
    found = []
    for base, head in _pairs():
        cell = base.cell
        late_hook_alone = cell.scenario == "late_hook" and cell.delivery == "hook"
        if (cell.scenario in FALSE_CARD_RISKS or late_hook_alone) and (
                (head.verdict.extra, head.verdict.false_close) != (0, 0) or head.verdict.extra > base.verdict.extra):
            found.append(f"{cell.id}: extra {head.verdict.extra}, false closes {head.verdict.false_close}")
    assert found == [], "\n".join(found)


def test_a_delivered_hook_keeps_its_one_card_and_a_relaunch_opens_nothing_on_its_first_poll():
    for base, head in _pairs():
        for outcome in (base, head):
            cell = outcome.cell
            if cell.scenario == "one_prompt" and cell.delivery == "hook":
                prompt, = outcome.verdict.prompts
                assert (len(prompt.cards), prompt.caught_at, outcome.verdict.stray) == (1, 6.0, []), cell.id
            if cell.scenario == "relaunch_carryover":
                second = outcome.verdict.prompts[1]
                assert second.caught_at is None or second.caught_at >= 35.0, cell.id


def test_the_cells_that_must_stay_free_open_cards_where_pinned():
    """At both commits a reminder racing its own dialog's deny opens one stray card; every other stay-free cell stays
    free at both."""
    for base, head in _pairs():
        cell = base.cell
        if cell.side != "must_stay_free":
            continue
        raced = 1 if cell.scenario == "deny_reminder_races" else 0
        assert base.verdict.extra == head.verdict.extra == raced, cell.id


def test_the_writers_dialog_in_front_of_a_subagents_hooked_one_gets_its_card_at_the_head():
    """The base counts the subagent's open hook ask as on screen and misses the writer's dialog. The head rules that
    ask out by the screen's "Bash" label (``label_rules_out_ask``): the writer's reminder opens its card at 12, or the
    screen or the waiting row at 15. The subagent's hooked dialog keeps its catch at 20 at both."""
    for base, head in _pairs():
        cell = base.cell
        if cell.scenario != "writer_behind_subagent":
            continue
        writer, subagent = base.verdict.prompts
        assert (writer.caught, subagent.caught_at) == (False, 20.0), cell.id
        writer, subagent = head.verdict.prompts
        expected = 12.0 if cell.delivery == "reminder" else 15.0
        assert (writer.caught_at, len(writer.cards), writer.named, subagent.caught_at) == (expected, 1, True, 20.0), \
            cell.id


def test_a_lagging_rows_close_of_a_reminder_card_the_screen_saw_is_gone():
    """Upstream's rule closes a reminder's card at the first row that waits for nothing. Where the list lags, the base
    closes it at 15 while the dialog shows; the head keeps it while the screen may still show the dialog
    (``_screen_saw_dialog``), and a back-to-back pair's second reminder closes the first card only once it marks a new
    dialog (``new_reminder_parts_dialogs``, ``new_reminder_parts_unread_dialogs``), or joins it when a read was covered
    since (``second_reminder_joins_kept_card``, ``unread_second_reminder_joins_card``). In
    ``reminded_after_view_over`` the card the head keeps still closes once, at 30, when three reads of no dialog clear
    it before it opens again.

    The head's 66 false closes, in 63 cells: 25 the base makes too in the same 22 cells (the two a restart's lagging
    row makes, the two of ``two_tools_mirror_lost`` where the list lags, the one a row that turns from the wait to busy
    makes of a hook's card, the nine the lagging row makes at 20 once the mirror dropped, at 15 at the base, the one it
    makes at 20 in ``mirror_returns`` before the card opens again, the four of ``view_over_3`` to ``view_over_6`` where
    the reminder came and the list lags, the one of ``lags_then_waits_repeat_reminder``, the three of
    ``restart_then_view_over_3`` where the list lags, and the two of ``reminded_7_4_after_view_over`` where the list
    lags); 9 where the base makes two, in the cells where a busy row parts one dialog's two reminders
    (``busy_row_parts_reminder``), the reopen of ``reminded_after_view_over`` and ``reminded_6_0_after_view_over``
    where the list lags, and ``reminded_7_4_after_transcript_view`` there; 30 gained cards closed early, in cells where
    the base misses the dialog; and 2 the base doesn't make, which fail the bar (``long_view_closes_reminder_card``)."""
    kept = ("reminder_card_kept_on_screen", "failed_reads_keep_reminder_card", "second_reminder_joins_kept_card",
            "unread_second_reminder_joins_card")
    for base, head in _pairs():
        reason = _reason(base.cell)
        if base.cell.id in ("reminded_after_view_over/bash/reminder/lags/nothing",
                            "reminded_6_0_after_view_over/bash/reminder/lags/nothing"):
            assert (base.verdict.false_close, head.verdict.false_close) == (2, 1)
        elif reason in kept or (reason in ("new_reminder_parts_dialogs", "new_reminder_parts_unread_dialogs")
                                and base.cell.agent_list == "lags"):
            assert base.verdict.false_close > 0 and head.verdict.false_close == 0, base.cell.id
    assert {base.cell.id: (base.verdict.false_close, head.verdict.false_close) for base, head in _pairs()
            if head.verdict.false_close} == {
        "sidecar_restart/bash/hook/lags/nothing": (1, 1), "sidecar_restart/bash/reminder/lags/nothing": (1, 1),
        "two_tools_mirror_lost/bash/reminder/lags/nothing": (2, 2), "waits_then_lags/bash/hook/waits/nothing": (1, 1),
        **{f"{scenario}/bash/reminder/lags/nothing": (1, 1) for scenario in SCREEN_LOST},
        "mirror_lost_long/edit/reminder/lags/nothing": (1, 1),
        **{f"teammate_reminder_beside/{prompt}/reminder/lags/nothing": (2, 1) for prompt in ("edit", "bash")},
        **{f"{scenario}/bash/reminder/lags/nothing": (2, 1)
           for scenario in ("repeat_reminder", "subagent_repeat_reminder", "subagent_repeat_reminder_other_id")},
        "waits_then_lags_repeat_reminder/bash/reminder/waits/nothing": (2, 1),
        "lags_then_waits_repeat_reminder/bash/reminder/waits/nothing": (1, 1),
        **{f"view_over_{reads}/bash/reminder/lags/nothing": (1, 1) for reads in (3, 4)},
        "reminded_after_view_over/bash/reminder/lags/nothing": (2, 1),
        "mirror_returns/bash/reminder/lags/nothing": (1, 1),
        **{cell: (0, 1) for cell, risk in CLEAR_AND_REOPEN_RISKS.items() if risk == "screen_card_expires_while_shown"},
        **{f"{scenario}/bash/dropped/{shape}/nothing": (0, 1)
           for scenario in ("view_over_3", "view_over_4", "mirror_returns", "view_over_5", "view_over_6",
                            "restart_then_view_over_3") for shape in ("lags", "failed")},
        **{f"view_over_{reads}/bash/reminder/lags/nothing": (1, 1) for reads in (5, 6)},
        **{f"view_over_{reads}/bash/reminder/failed/nothing": (0, 1) for reads in (5, 6)},
        "restart_then_view_over_3/bash/hook/lags/nothing": (2, 2),
        "restart_then_view_over_3/bash/reminder/lags/nothing": (1, 1),
        "reminded_7_4_after_view_over/bash/reminder/lags/nothing": (2, 2),
        "reminded_6_0_after_view_over/bash/reminder/lags/nothing": (2, 1),
        "reminded_7_4_after_transcript_view/bash/reminder/lags/nothing": (2, 1),
    }


def test_the_next_dialog_after_a_cleared_card_gets_its_own_card():
    """The writer's Bash dialog A from 6 to 20, answered No or Yes with a command that runs until 90, and the same
    tool's dialog B from 32 or 37 (``quick_retry_after_no_*``, ``quick_next_after_long_yes_*``), where no waiting row or
    hook parts them. The writer's session file holds B's call, made after A hid, so A's card never opens again for B
    (``next_dialog_after_clear_gets_own_card``): it closes at 30 after three readings of no dialog, or, as a reminder's
    card with no row, when B's reminder parts the dialogs at 38 or 43. B gets a card of its own from its reminder at 38
    or 43, or from its reading on two polls at 40 or 45. Were A's card to open again for B, the record would read as
    one dialog waiting since 12 or 15."""
    found = {}
    for _, head in _pairs():
        cell = head.cell
        if not cell.scenario.startswith("quick_") or cell.agent_list == "waits" or cell.delivery == "hook":
            continue
        assert _reopened_for_next(head) == [], cell.id
        a, b = head.verdict.prompts
        assert (len(a.cards), len(b.cards), a.false_close, b.false_close) == (1, 1, [], []), cell.id
        assert a.cards != b.cards, cell.id
        found[cell.id] = (a.last_close, b.caught_at)
    assert found == {
        f"{scenario}_{opens}/bash/{delivery}/{shape}/nothing": (
            float(opens + 6) if (delivery, shape) == ("reminder", "failed") else 30.0,
            float(opens + 6) if delivery == "reminder" else float(opens + 8))
        for scenario in ("quick_retry_after_no", "quick_next_after_long_yes") for opens in (32, 37)
        for delivery in ("reminder", "dropped") for shape in ("lags", "failed")
    }


def test_each_dialog_of_a_back_to_back_pair_that_only_reminders_announce_gets_its_own_card_at_the_head():
    """Claude Code sends one reminder per dialog, so the second dialog's reminder marks a new dialog
    (``_of_new_dialog``), closes the first card and opens its own, whatever the list shows and whether or not the
    screen reads. Where the list lags in ``two_tools_mirror_lost``, the base's lagging row closes the first card before
    the second reminder at both commits, and the second reminder opens its own card there too."""
    pairs = ("same_tool_twice", "same_tool_twice_on_poll", "titles_alike", "titles_alike_full", "titles_both_cut",
             "two_tools_reads_time_out", "same_tool_twice_reads_time_out", "two_tools_mirror_lost")
    for base, head in _pairs():
        cell = base.cell
        if cell.scenario not in pairs or cell.delivery != "reminder":
            continue
        first, second = head.verdict.prompts
        assert (first.caught, len(first.cards), len(second.cards), head.verdict.duplicates) == (True, 1, 1, 0), cell.id
        assert second.caught_at in (26.3, 27.3, 29.0), cell.id


def test_a_teammates_dialog_of_the_writers_tool_gets_its_own_card_at_the_head():
    """The reading at 25 names the teammate in its header where the writer's named none (``screen_agent_parts_dialogs``),
    so the writer's card closes at 25, after its dialog closed at 19, and the teammate's dialog gets its own card at 25,
    named after Bash, with no false close and no extra card."""
    for base, head in _pairs():
        cell = base.cell
        if cell.scenario != "teammate_same_tool_back_to_back":
            continue
        writer, teammate = head.verdict.prompts
        assert (writer.last_close, len(writer.cards)) == (25.0, 1), cell.id
        assert (teammate.caught_at, len(teammate.cards), teammate.named) == (25.0, 1, True), cell.id
        assert (head.verdict.extra, head.verdict.false_close) == (0, 0), cell.id


def test_a_second_reminder_after_a_failed_read_keeps_one_card():
    """A failed read says nothing of the dialog (``_dialog_went``), so a teammate's reminder or the same dialog's second
    reminder after one failed read, or after every read timed out, joins the writer's card: the writer's dialog keeps
    one card, closed by no false Terminal close, wherever the list stands."""
    for base, head in _pairs():
        cell = base.cell
        if not cell.scenario.endswith(("_read_fails", "_reads_time_out")) or not cell.scenario.startswith(
                ("teammate_reminder_beside", "repeat_reminder")):
            continue
        writer = head.verdict.prompts[0]
        assert (len(writer.cards), writer.false_close, head.verdict.extra) == (1, [], 0), cell.id


def test_long_hidden_jittered_and_partial_lag_dialogs_keep_one_card():
    """A dialog left open until 200 with the mirror kept (``open_long``), two hidden reads (``view_over_2``), polls off
    the beat (``jittered_timing``), a row that lags for part of the dialog (``waits_then_lags``, ``lags_then_waits``,
    but the hook cell of ``waits_then_lags``) and two teammates with names neither starts (``teammates_back_to_back``)
    give each dialog one card at the head, closed by no false Terminal close and caught no later than at the base."""
    held = ("open_long", "view_over_2", "jittered_timing", "waits_then_lags", "lags_then_waits",
            "teammates_back_to_back")
    for base, head in _pairs():
        cell = base.cell
        if cell.scenario not in held or cell.id == "waits_then_lags/bash/hook/waits/nothing":
            continue
        for old, new in zip(base.verdict.prompts, head.verdict.prompts, strict=True):
            assert (len(new.cards), new.false_close) == (1, []), cell.id
            assert not old.caught or new.caught_at <= old.caught_at, cell.id
        assert head.verdict.extra == 0, cell.id


# A full capture runs every cell through the route, past pytest's default timeout.
@pytest.mark.timeout(1800)
async def test_the_capture_writes_this_commits_outcomes(migrated_factory_database, tmp_path):
    out = os.environ.get(OUT_VAR)
    if not out:
        pytest.skip(f"{OUT_VAR} names no file")
    result = await capture(root=tmp_path / "cells", template=migrated_factory_database,
                           commit=os.environ.get(COMMIT_VAR, "head"))
    Path(out).write_text(result.dump(), encoding="utf-8")


@pytest.fixture(scope="module")
def app():
    with route_app() as built:
        yield built


@pytest.mark.parametrize("cell", CELLS, ids=lambda cell: cell.id)
async def test_each_cell_at_this_checkout_gives_the_heads_outcome(app, migrated_factory_database, tmp_path, cell):
    """The checkout's run of the cell is the head fixture's, so the fixture measures this code, and it holds to the
    base by the cell's reason."""
    assert screen_supported()
    outcome = await run_cell(cell, root=tmp_path / "cell", template=migrated_factory_database, app=app)
    (base, head), = [(base, head) for base, head in _pairs() if base.cell == cell]
    assert outcome == head
    assert _holds(_reason(cell), base, outcome) is None


def test_write_the_table():
    if path := os.environ.get(TABLE_VAR):
        Path(path).write_text(table(_pairs()), encoding="utf-8")


_BASH_SHAPE = DialogShape(title="Bash command", question="Do you want to proceed?")
_FORM_SHAPE = DialogShape(title="MCP server “probe-srv” requests your input", question="Pick a deploy target")
_OTHER_FORM_SHAPE = DialogShape(title="MCP server “probe-srv” requests your input", question="Pick a region")
_PANEL_SHAPE = DialogShape(title="panel", question=None)


@pytest.mark.parametrize(("row", "screen", "shape", "last_posted", "posted"), [
    (None, None, None, _BASH_SHAPE, None),
    ({"status": "busy", "waiting_for": None}, {"dialog": "permission", "tool": "Bash"}, _BASH_SHAPE, None,
     {"dialog": "permission", "tool": "Bash"}),
    ({"status": "waiting", "waiting_for": "input needed"}, {"dialog": "unreadable", "tool": None}, _FORM_SHAPE, None,
     {"dialog": "unreadable", "tool": None}),
    ({"status": "busy", "waiting_for": None}, {"dialog": "unreadable", "tool": None}, _BASH_SHAPE, None, None),
    ({"status": "busy", "waiting_for": None}, {"dialog": "unreadable", "tool": None}, _BASH_SHAPE, _BASH_SHAPE,
     {"dialog": "unreadable", "tool": None}),
    (None, {"dialog": "unreadable", "tool": None}, _FORM_SHAPE, _FORM_SHAPE, {"dialog": "unreadable", "tool": None}),
    ({"status": "busy", "waiting_for": None}, {"dialog": "unreadable", "tool": None}, _OTHER_FORM_SHAPE, _FORM_SHAPE,
     {"dialog": "unreadable", "tool": None}),
    ({"status": "busy", "waiting_for": None}, {"dialog": "unreadable", "tool": None}, _PANEL_SHAPE, _BASH_SHAPE, None),
    (None, {"dialog": "unreadable", "tool": None}, _PANEL_SHAPE, _BASH_SHAPE, None),
    ({"status": "busy", "waiting_for": None}, {"dialog": "unreadable", "tool": None}, _FORM_SHAPE, _BASH_SHAPE, None),
    ({"status": "waiting", "waiting_for": "dialog open"}, {"dialog": "unreadable", "tool": None}, _BASH_SHAPE,
     _BASH_SHAPE, None),
], ids=["no_dialog", "permission", "unreadable_waits", "unreadable_lags", "redraw_lags", "redraw_failed",
        "same_title_lags", "other_shape_lags", "other_shape_failed", "form_after_permission_lags", "panel"])
def test_the_cells_post_what_desktop_mains_posted_screen_posts(row, screen, shape, last_posted, posted):
    """A permission reading posts whatever the row says; an unreadable one posts under a row that waits for something
    other than a panel, or while the row doesn't wait for a panel and the session last posted a dialog of the same
    shape, the same title or the same question as claude-screen.ts's ``sameDialogShape`` matches them, so a panel or a
    form that follows a permission dialog under a row that lags or a list that failed posts null, and a second form
    of the same server posts as a redraw."""
    assert posted_screen(row, screen, shape=shape, last_posted=last_posted) == posted


def test_a_cells_shapes_match_as_desktop_main_reads_them():
    """Each shown dialog's shape copies what desktop main reads off a recorded layout: a form's title and message
    (elicitation-2.1.355-120x32), and a permission dialog's header and "Do you want to proceed?"
    (bash-permission-2.1.355-120x32). So two forms of one MCP server back to back share a title and read as one
    dialog's redraw, while a form after a Bash dialog, or a subagent's Bash dialog, reads as another shape's title."""
    form_after_bash = script_for(ScreensCell(scenario="form_after_permission", delivery="hook"))
    assert _shape(form_after_bash, 25.0) == _FORM_SHAPE
    bash = _shape(form_after_bash, 10.0)
    assert bash == DialogShape(title="Bash", question="Do you want to proceed?")
    assert DialogShape.of(key="b", dialog="permission", label="Bash", agent="general-purpose", elicitation=None) == (
        DialogShape(title="Bash · from the general-purpose agent", question="Do you want to proceed?"))
    assert DialogShape.of(key="panel", dialog="unreadable", label=None, agent=None, elicitation=None) == _PANEL_SHAPE


def test_a_reopened_card_stands_for_the_dialog_that_shows_when_it_opened_again():
    """The writer's Bash dialog A shows from 6 to 20 and its next Bash dialog B from 45 to 60. The card a1 opens at 15
    for A, closes at 30, and the sidecar opens it again at 45, which keeps its opened_at. Judged from the time it
    opened again (``AskSeen.reopened_at``), a1 stands for B from 45, so B counts as caught there and a1 among its
    cards, rather than A's card shown open past A."""
    names = PROMPTS["bash"].names
    shown = [Shown(key="a", shows_from=6, shows_until=20, names=names),
             Shown(key="b", shows_from=45, shows_until=60, names=names)]
    first = AskSeen(ask="a1", kind="permission", summary="Permission: Bash", source="agent_view",
                    answerable_in=["tab"], opened_at=15)
    again = first.model_copy(update={"reopened_at": 45})
    verdict = judge(shown=shown, setup=[], checkpoints=[
        Checkpoint(at=15, open=[first]), Checkpoint(at=30, open=[]), Checkpoint(at=45, open=[again]),
        Checkpoint(at=65, open=[]),
    ], closes=[Close(ask="a1", at=30, state="answered_in_tab"), Close(ask="a1", at=65, state="answered_in_tab")],
        asks=[again.model_copy(update={"state": "answered_in_tab", "closed_at": 65, "answered_in": "tab"})])
    by_key = {prompt.key: prompt for prompt in verdict.prompts}
    assert (by_key["b"].cards, by_key["b"].caught_at) == (["a1"], 45)
    # A's card closed at 30, after A closed at 20, and B's at 65, after B closed at 60: no false close.
    assert (by_key["a"].false_close, by_key["b"].false_close) == ([], [])


def test_a_card_closed_or_expired_while_its_dialog_shows_is_a_false_close():
    """A card that closes while its dialog shows leaves the dialog without it, whether the sidecar closed it as answered
    in the Terminal and opened it again later, or let it expire. Each such close is a false close; the person's Inbox
    answer is not."""
    names = PROMPTS["bash"].names
    shown = [Shown(key="prompt", shows_from=6, shows_until=60, names=names)]
    card = AskSeen(ask="a1", kind="permission", summary="Permission: Bash", source="agent_view", answerable_in=["tab"],
                   opened_at=15)
    again = card.model_copy(update={"reopened_at": 40})
    reopened = judge(shown=shown, setup=[], checkpoints=[
        Checkpoint(at=15, open=[card]), Checkpoint(at=30, open=[]), Checkpoint(at=40, open=[again]),
        Checkpoint(at=65, open=[]),
    ], closes=[Close(ask="a1", at=30, state="answered_in_tab"), Close(ask="a1", at=65, state="answered_in_tab")],
        asks=[again.model_copy(update={"state": "answered_in_tab", "closed_at": 65, "answered_in": "tab"})])
    assert (reopened.prompts[0].false_close, reopened.prompts[0].last_close) == (["a1"], 65)
    expired = judge(shown=shown, setup=[], checkpoints=[Checkpoint(at=15, open=[card]), Checkpoint(at=20, open=[])],
                    closes=[Close(ask="a1", at=20, state="expired")],
                    asks=[card.model_copy(update={"state": "expired", "closed_at": 20})])
    assert (expired.prompts[0].caught_at, expired.prompts[0].false_close) == (15, ["a1"])
    answered = judge(shown=shown, setup=[], checkpoints=[Checkpoint(at=15, open=[card]), Checkpoint(at=20, open=[])],
                     closes=[Close(ask="a1", at=20, state="answered")],
                     asks=[card.model_copy(update={"state": "answered", "closed_at": 20, "answered_in": "inbox"})])
    assert answered.prompts[0].false_close == []


#: The 46 cells where the screen's clears and reopens could fail the bar, by the risk each guards: a screen card that
#: expires while its dialog shows when the mirror drops (a gained card closed early), hidden reads that close a card,
#: a covered read that joins the next dialog's reminder to the card, a cut header that parts one dialog, a returning
#: mirror that opens a second card, and a reminder naming another agent_id that parts one dialog. Each passes the bar
#: in the fixture and at this checkout (``test_each_clear_and_reopen_risk_cell_passes_the_bar_at_this_checkout``).
CLEAR_AND_REOPEN_RISKS: dict[str, str] = {
    **{f"{scenario}/{prompt}/dropped/{shape}/nothing": "screen_card_expires_while_shown"
       for scenario, prompt in (*((name, "bash") for name in sorted(SCREEN_LOST)), ("mirror_lost_long", "edit"))
       for shape in ("lags", "failed")},
    **{f"view_over_{reads}/bash/{cut}/nothing": "hidden_reads_close_card"
       for reads in (3, 4) for cut in ("reminder/failed", "dropped/lags", "dropped/failed")},
    "reminded_after_view_over/bash/reminder/failed/nothing": "hidden_reads_close_card",
    **{f"{scenario}/bash/reminder/lags/nothing": "covered_read_joins_next_dialog"
       for scenario in ("covered_same_type_long_read_fails", "covered_same_type_long_transcript_view",
                        "covered_writer_long_read_fails", "covered_writer_long_transcript_view")},
    **{f"{scenario}/bash/{delivery}/{shape}/nothing": "cut_header_parts_dialog"
       for scenario in ("teammate_header_cut_then_named", "teammate_header_named_then_cut")
       for delivery in ("dropped", "reminder") for shape in ("waits", "lags", "failed")},
    **{f"mirror_returns/bash/{cut}/nothing": "mirror_return_opens_second_card"
       for cut in ("reminder/lags", "dropped/lags", "dropped/failed")},
    **{f"subagent_repeat_reminder_other_id/bash/reminder/{shape}/nothing": "reminder_agent_id_parts_one_dialog"
       for shape in ("waits", "failed")},
}


@cache
def _base_outcomes() -> dict[str, ScreensOutcome]:
    return {outcome.cell.id: outcome for outcome in load(BASE_COMMIT).outcomes}


def _outcome(*, closes: list[Close], asks: list[AskSeen]) -> ScreensOutcome:
    """One Bash dialog from 6 to 60 in a cell of its own, with ``asks`` and their ``closes``, judged."""
    shown = [Shown(key="prompt", shows_from=6, shows_until=60, names=PROMPTS["bash"].names)]
    checkpoints = [Checkpoint(at=0, open=[])] + [Checkpoint(at=ask.opened_at, open=[ask]) for ask in asks]
    checkpoints += [Checkpoint(at=close.at, open=[]) for close in closes]
    cell, = [cell for cell in CELLS if cell.id == "mirror_lost/bash/dropped/lags/nothing"]
    return ScreensOutcome(cell=cell, screen_posted=True, shown=shown, setup=[], checkpoints=checkpoints,
                          closes=closes, asks=asks,
                          verdict=judge(shown=shown, setup=[], checkpoints=checkpoints, closes=closes, asks=asks))


def test_an_early_close_of_a_card_the_base_never_gave_is_a_gained_card_closed_early():
    """The bar: where the base gives a dialog no card at all, the head's card for it is a gain, so the sidecar's close
    of that card while the dialog shows is a gained card closed early (``gained_closed_early``), reported and not held
    against the head. Where the base gave the dialog a card, the same close counts in full as a false close."""
    card = AskSeen(ask="a1", kind="permission", summary="Permission: Bash", source="agent_view", answerable_in=["tab"],
                   opened_at=15)
    expired = _outcome(closes=[Close(ask="a1", at=20, state="expired")],
                       asks=[card.model_copy(update={"state": "expired", "closed_at": 20})])
    none = _outcome(closes=[], asks=[])
    kept = _outcome(closes=[Close(ask="a1", at=65, state="answered_in_tab")],
                    asks=[card.model_copy(update={"state": "answered_in_tab", "closed_at": 65})])
    assert (gained_closed_early(none, expired), _fails_bar(none, expired)) == ({"prompt": 1}, [])
    assert (gained_closed_early(kept, expired), _fails_bar(kept, expired)) == ({}, ["false closes 0 -> 1"])


def test_a_screen_card_that_expires_when_the_mirror_drops_is_a_gained_card_closed_early():
    """Where the mirror drops for good at 20 and no hook or reminder came while the list lags or failed, the base opens
    no card, and the head's screen card opens at 15 and expires at 20 (``_drop_unbacked``). Keeping it until the base's
    rules or the turn's end would leave ``endless_tool_mirror_lost``'s card open for good, one ask left open over the
    base, so it expires, and the bar reports each of these 18 dialogs as a gained card closed early."""
    found = {}
    for base, head in _pairs():
        cell = base.cell
        if cell.scenario in SCREEN_LOST and cell.delivery == "dropped" and cell.agent_list in ("lags", "failed"):
            assert _fails_bar(base, head) == [], cell.id
            found[cell.id] = gained_closed_early(base, head)
    assert found == {cell: {"prompt": 1} for cell, risk in CLEAR_AND_REOPEN_RISKS.items()
                     if risk == "screen_card_expires_while_shown"}


def test_a_header_cut_before_from_posts_no_agent_and_the_header_not_shown():
    """Desktop main posts a teammate's header cut before " · from" with no agent and ``header_shown`` false, since the
    name it can't read says nothing of the agent, and with no tool, since the cut title is none it knows; the poll
    replay posts the same, and the whole header at 20 names Bash and worker3."""
    cell, = [cell for cell in CELLS if cell.id == "teammate_header_cut_then_named/bash/dropped/waits/nothing"]
    script = script_for(cell)
    assert _screen(script, 10.0) == {"dialog": "permission", "tool": None, "agent": None, "header_shown": False}
    assert _screen(script, 20.0) == {"dialog": "permission", "tool": "Bash", "agent": "worker3", "header_shown": True}


@pytest.mark.parametrize("cell", [cell for cell in CELLS if cell.id in CLEAR_AND_REOPEN_RISKS],
                         ids=lambda cell: cell.id)
async def test_each_clear_and_reopen_risk_cell_passes_the_bar_at_this_checkout(app, migrated_factory_database, tmp_path,
                                                                               cell):
    """Each of the 46 cells of ``CLEAR_AND_REOPEN_RISKS`` passes the bar at this checkout, against the base's run: B
    keeps its card after a covered read (``covered_read_joins_next_dialog``); a view over the dialog leaves a reminder's
    card with no row open, and the list's card opens again for the same dialog (``hidden_reads_close_card``); a header
    cut before " · from" parts nothing (``cut_header_parts_dialog``); a returning mirror takes the expired card back up
    (``mirror_return_opens_second_card``); a repeat reminder that names another agent_id joins the card while the screen
    holds the one dialog (``reminder_agent_id_parts_one_dialog``); and a screen card the lost mirror expires is a gained
    card closed early (``screen_card_expires_while_shown``)."""
    outcome = await run_cell(cell, root=tmp_path / "cell", template=migrated_factory_database, app=app)
    base = _base_outcomes()[cell.id]
    assert _fails_bar(base, outcome) == []
    if CLEAR_AND_REOPEN_RISKS[cell.id] != "screen_card_expires_while_shown":
        assert gained_closed_early(base, outcome) == {} or cell.delivery == "dropped", cell.id
        assert outcome.verdict.extra <= base.verdict.extra


@pytest.mark.parametrize("cell", [cell for cell in CELLS if cell.scenario.startswith("quick_")],
                         ids=lambda cell: cell.id)
async def test_no_card_opens_again_for_the_next_dialog_at_this_checkout(app, migrated_factory_database, tmp_path, cell):
    """The writer's Bash dialog A from 6 to 20, answered No or Yes with a command that runs until 90, and the same tool
    again from 32 or 37, inside ``SCREEN_REOPEN_POLLS`` (``quick_retry_after_no_*``, ``quick_next_after_long_yes_*``).
    The writer's session file holds B's call, made after A went, so B's reading is the next dialog and never opens A's
    card again: no card stands for a dialog other than the one it opened for (``reopened_for_next`` is 0), and each
    cell passes the bar."""
    outcome = await run_cell(cell, root=tmp_path / "cell", template=migrated_factory_database, app=app)
    assert _reopened_for_next(outcome) == []
    assert _fails_bar(_base_outcomes()[cell.id], outcome) == []


@pytest.mark.parametrize(("scenario", "base_counts", "head_counts"), [
    ("waits_then_lags_repeat_reminder", (1, 2), (1, 1)), ("lags_then_waits_repeat_reminder", (1, 1), (1, 1)),
])
async def test_a_busy_row_under_a_partial_lag_parts_a_reminded_dialog_no_worse_than_the_base(
        app, migrated_factory_database, tmp_path, scenario, base_counts, head_counts):
    """``repeat_reminder``'s Bash dialog from 6 to 40, reminded at 12 and again at 30, with a row that waits before 20
    and lags from 20, or the reverse. The busy row between the two reminders parts the dialog at both commits: one
    extra card each, with two false closes at the base and one at this checkout where the row lags late, and one each
    where it lags early. The checkout is no worse than the base."""
    cell, = [cell for cell in CELLS if cell.id == f"{scenario}/bash/reminder/waits/nothing"]
    outcome = await run_cell(cell, root=tmp_path / "cell", template=migrated_factory_database, app=app)
    base = _base_outcomes()[cell.id]
    assert (base.verdict.extra, base.verdict.false_close) == base_counts
    assert (outcome.verdict.extra, outcome.verdict.false_close) == head_counts
    assert _fails_bar(base, outcome) == []
