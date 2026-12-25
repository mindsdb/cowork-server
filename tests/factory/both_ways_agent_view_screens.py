"""Claude Code dialogs and the agent list's Terminal cards, both ways, at one commit's code.

TLDR; ``CELLS`` names every cell by its inputs (``ScreensCell``). ``capture`` runs each cell in a store of its own
through the ``cowork`` package this process imports, and ``judge`` reads each run as catches, cards, false closes and
asks left open. test_agent_view_screens_both_ways.py holds the head's capture to the base's, and each capture comes
from a git archive export of its commit with this module and its test copied in.

A cell drives one hosted Claude Code tab through the agent-list route desktop main posts to (``AGENT_VIEW_PATH``) and
through the hook adapter. Its times are seconds after the launch's go. Desktop main polls the agent list every 5
seconds. Claude Code 2.1.355 sends its PermissionRequest about 0.05 seconds after the call and its
``permission_prompt`` reminder about 6 seconds after a dialog opens (fixtures/claude_2_1_355). The hook bodies keep
2.1.355's recorded fields (``REQUEST_FIELDS``, ``permission_fields``), and a cell changes only the conversation, the
prompt id, the transcript and the folder. The screens copy recorded layouts: the teammate header of r09 and m3, the
tall Bash dialog of r04, and the transcript view of r01-transcript-prose. No recording holds a header cut before
" · from", a mirror that comes back, a reminder with an agent_id, a call line written late, a view over a pending
dialog or a reminder sent again, so the cells with those inputs are plausible rather than recorded.

The grid (``scenario`` ``one_prompt``) crosses:

- the prompt (``PromptKind``): a built-in Bash or Edit, an MCP tool from ``--mcp-config``, a claude.ai connector's
  read tool and its write tool, the claude-artifacts publish tool, a tool its server marks ``requiresUserInteraction``,
  and an MCP elicitation;
- what reaches the sidecar (``Delivery``): the dialog's hook and its reminder, only the reminder, or neither;
- what the agent list shows while the dialog shows (``ListShape``): the wait, busy as a list that lags behind, or no
  row because ``claude agents --json`` failed;
- what else is open in the session (``Beside``): nothing, a submitted sign-off, an earlier prompt's Inbox allow whose
  tool already reported, an earlier prompt's Inbox deny with a note, a Linear card a tool call holds, or an ask to add
  a repository.

The sequences beside the grid, by what they test (each group's script is the helper named, and each scenario's
comment there says what it shows):

- ``script_for``: two prompts in one turn, a sidecar restart mid-wait, a subagent's prompt queued behind the writer's,
  a long turn, a Linear write's prompt, a screen read that fails once, an Inbox answer another hook holds on screen, a
  dialog answered within one poll, a folder-trust prompt, the effort nudge and a user's panel over an idle agent.
- ``_opener_sides``: the screen's opener reached from more sides, such as failed or unreadable reads, a cut label, a
  late hook or reminder, a second busy tab, a process exit, a relaunch and an unreadable screen over an idle agent.
- ``_held_screen``: a held screen that could keep a card too long, read null as no dialog, or meet a hook for another
  dialog, such as a lost mirror, the same tool twice, alike titles and a queued subagent's request.
- ``_unknown_screen``: a screen that holds no dialog or counts as unknown while another agent's tool reports, a new
  dialog opens, a tool runs long, the person presses Esc, or another connector asks.
- ``_spanning_dialogs``: a held or unknown screen that spans two dialogs, a dialog that long outlasts a lost screen, and
  the held-screen sequences with failed reads or on Claude Code 2.1.348.
- ``_second_reminders``: a second reminder from the same dialog or another agent's, a tool that reports beside a lost
  mirror, a turn that never ends, and an Esc after the mirror dropped.
- ``_parted_or_closed``: the screen's rules closing or parting a card while its dialog shows, two agents' dialogs that
  read alike, and timing off the grid's beat.
- ``_recognized_views``: Claude Code's transcript view over the dialog, which desktop main recognizes, and reminders
  that name no agent.
- ``_next_after_cleared``: a dialog of the same tool after one whose card readings of no dialog closed, a tall writer's
  dialog before a teammate's, and a reminder sent again after a view closes.
- ``_reopen_window``: a covered read before the next dialog of a back-to-back pair, a quick retry inside the reopen
  window, a teammate's header cut before " · from", tall teammates back to back, a mirror that comes back, a reminder
  that names another agent_id, and a row that lags for part of a dialog reminded twice.
- ``_reopen_guard_edges``: the other side of each reopen guard, such as another agent's tall or cut dialog after a
  cleared card, the next reminder inside ``_RESENT_REMINDER_WITHIN``, a view after a sidecar restart, a view that hides
  5 or 6 reads, and a retry whose call line reaches the session file late.

A subagent's call and its result go to the subagent's own file beside the conversation's
(``<session id>/subagents/agent-<agent id>.jsonl``, every line ``isSidechain``), as Claude Code keeps them. A No in the
Terminal writes the call's rejection result to the agent's file at once, as Claude Code 2.1.355 does (recording
live-eng5783-87p0, ``Transcript.rejected_in_terminal``).

Combinations that can't happen are left out: a Linear write's waiting prompt crosses no other prompt; a dialog
answered before its reminder fires sends no reminder, and one whose hook arrived is no unseen dialog; a folder-trust
prompt sends no hook; a panel or the effort nudge blocks no turn, so the list never shows it as a wait; and a Write
over an existing file is drawn under "Overwrite file", which desktop main labels Write, never under "Edit file"
(recordings k1-v351-overwrite-120x32 on 2.1.351 and ``write_as_edit`` on 2.1.355).

At a commit whose contract has no ``screen`` on ``AgentViewSession``, a poll posts no ``screen`` key, as that commit's
desktop main posts none. At a commit with it, each poll posts what desktop main's ``postedScreen`` posts
(``posted_screen``), with ``screen_lost`` and the header's agent where the contract takes them
(``screen_agent_supported``) and whether the header was on the screen where it takes that (``screen_header_supported``).
``judge`` attributes each ask to a dialog at every checkpoint and at the end (``_owner``) and derives the verdict
(``PromptVerdict``, ``Verdict``).

The module imports only what the base commit, the branch's merge base with factory-m0, already has.
"""

import json
import os
import shutil
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, NamedTuple, get_args

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, computed_field
from sqlmodel import col, select

import cowork
from cowork import app_secret, capability_tokens
from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.common.settings.app_settings import get_app_settings
from cowork.db import session as db_session
from cowork.factory import (
    agent_view_routes,
    ask_broker,
    claude_agent_view,
    hosted_tabs,
    write_path,
)
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Ask, Grant, RepositoryAddRequest
from cowork.factory.claude_agent_view import record_sidecar_restart
from cowork.factory.claude_hook_adapter import store_hook_with_permissions
from cowork.factory.claude_permission_asks import ClaudePermissions
from cowork.factory.contract import AGENT_VIEW_PATH, AgentViewSession, HostedTabExit
from cowork.factory.hook_inputs import HOOK_INPUT, tool_key
from cowork.factory.hooks import ReceivedHook
from cowork.factory.hosted_tabs import record_exit
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.linear_contracts import (
    LinearBinding,
    LinearTextChange,
    LinearUpdateCard,
)
from cowork.factory.models import AskRow, FactoryEventRow
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.server import create_app
from tests.factory.test_claude_agent_view import (
    BEARER,
    CONVERSATION,
    HANDOFF,
    PID,
    SESSION,
    START,
    at,
    launch,
)

#: The variables test_agent_view_screens_both_ways.py reads: the file a capture writes and the commit it names.
OUT_VAR = "AGENT_VIEW_SCREENS_BOTH_WAYS_OUT"
COMMIT_VAR = "AGENT_VIEW_SCREENS_BOTH_WAYS_COMMIT"

#: Claude Code 2.1.355, whose hooks the bodies are.
VERSION = "2.1.355"
#: Claude Code 2.1.348, which waits for every PermissionRequest hook before it applies an answer, so another hook of
#: the user's can hold an answered prompt on screen. 2.1.350 and later apply the first answer at once, so the
#: held-answer scenarios launch 2.1.348.
HOLDING_VERSION = "2.1.348"
#: Desktop main polls the agent list this often.
POLL_EVERY = 5.0
#: Claude Code's reminder of a dialog on screen comes about this long after the dialog opens.
REMINDER_AFTER = 6.0
#: The PermissionRequest fires as the dialog opens, this long after the model's call.
HOOK_AFTER = 0.05
#: The turn's prompt id.
TURN = "p1"
#: The subagent whose prompt one scenario queues behind the writer's.
SUBAGENT = {"agent_id": "subagent-1", "agent_type": "Explore"}
#: A teammate of the writer's. Its tool hooks name it by its id and by its name in ``agent_type``, as
#: fixtures/claude_2_1_355/teammate.jsonl's and recordings r09 and m3's do, Claude Code 2.1.355's reminder
#: of its dialog names no agent (r09), and its dialog's header draws its name (" Bash command · from the worker3 agent").
TEAMMATE = {"agent_id": "aworker3-e37b0309907d1c0e", "agent_type": "worker3"}
#: Two general-purpose subagents, whose headers draw the same name.
GENERAL_A = {"agent_id": "subagent-a", "agent_type": "general-purpose"}
GENERAL_B = {"agent_id": "subagent-b", "agent_type": "general-purpose"}
#: Teammates for the back-to-back pairs: worker10's name starts with worker1's.
WORKER1 = {"agent_id": "aworker1-5d0c1e2f3a4b5c6d", "agent_type": "worker1"}
WORKER2 = {"agent_id": "aworker2-6e1d2f3a4b5c6d7e", "agent_type": "worker2"}
WORKER10 = {"agent_id": "aworker10-7f2e3a4b5c6d7e8f", "agent_type": "worker10"}

PromptKind = Literal[
    "bash", "edit", "mcp_config", "connector_read", "connector_write", "artifacts_publish", "requires_interaction",
    "elicitation",
]
PROMPT_KINDS: tuple[PromptKind, ...] = get_args(PromptKind)
#: What reaches the sidecar of the dialog: its hook and the reminder, only the reminder, or neither.
Delivery = Literal["hook", "reminder", "dropped"]
DELIVERIES: tuple[Delivery, ...] = get_args(Delivery)
#: What the agent list shows while the dialog shows: the wait, busy, or no row (the list run failed); or idle whatever
#: the screen shows, for a dialog that blocks no turn.
ListShape = Literal["waits", "lags", "failed", "idle"]
#: The shapes a dialog that blocks the turn crosses.
LIST_SHAPES: tuple[ListShape, ...] = ("waits", "lags", "failed")
#: What else is open in the session when the dialog opens.
Beside = Literal["nothing", "sign_off", "reported_allow", "sent_deny", "linear_call", "repository_add"]
BESIDES: tuple[Beside, ...] = get_args(Beside)
Scenario = Literal[
    "one_prompt", "two_prompts", "sidecar_restart", "subagent_beside", "long_turn", "linear_prompt",
    "screen_fails_once", "allow_held", "deny_new_dialog", "deny_reminder_races", "answered_unseen",
    "answered_seen_once", "trust_prompt", "effort_nudge", "user_panel", "deny_held", "screen_fails_twice",
    "late_hook", "late_reminder", "screen_flicker", "label_changes", "writer_behind_subagent", "two_sessions",
    "process_exits", "relaunch_carryover", "panel_unreadable", "nudge_unreadable", "trust_listed",
    "mirror_lost", "same_tool_twice", "same_tool_twice_on_poll", "titles_alike", "titles_alike_full",
    "titles_both_cut", "queued_after_screen", "queued_reads_fail", "allow_then_same_tool", "deny_then_same_tool",
    "write_as_edit", "write_as_edit_queued", "form_after_permission", "permission_after_form",
    "permission_then_panel", "late_earlier_hook", "timeout_every_poll", "timeout_after_reads",
    "mirror_lost_beside", "unknown_then_new", "long_tool", "esc_interrupt", "connector_queued",
    "two_tools_reads_time_out", "same_tool_twice_reads_time_out", "two_tools_mirror_lost", "mirror_lost_long",
    "timeout_long", "allow_then_same_tool_reads_time_out", "deny_then_same_tool_reads_time_out",
    "allow_then_same_tool_held", "deny_then_same_tool_held", "form_after_permission_reads_time_out",
    "late_other_tool_hook", "connector_queued_cut", "teammate_reminder_beside", "teammate_reminder_beside_read_fails",
    "teammate_reminder_beside_reads_time_out", "repeat_reminder", "repeat_reminder_read_fails",
    "repeat_reminder_reads_time_out", "mirror_lost_subagent_bash", "mirror_lost_parallel_bash", "endless_tool",
    "endless_tool_mirror_lost", "esc_after_mirror_lost", "teammate_same_tool_back_to_back", "dark_long", "open_long",
    "view_over_2", "view_over_3", "view_over_4", "tall_teammate_header_late", "writer_then_tall_teammate",
    "same_type_back_to_back", "same_type_back_to_back_long", "teammates_back_to_back", "teammates_prefix_back_to_back",
    "waits_then_lags", "lags_then_waits", "jittered_timing", "teammate_answered_seen_once", "transcript_view_2",
    "transcript_view_3", "transcript_view_4", "same_type_back_to_back_no_agent_id",
    "same_type_back_to_back_long_no_agent_id", "teammate_then_writer", "teammate_then_writer_long",
    "denied_then_retry", "hookless_same_tool_long_gap", "tall_writer_then_teammate", "reminded_after_transcript_view",
    "reminded_after_view_over", "covered_same_type_long_read_fails", "covered_same_type_long_transcript_view",
    "covered_same_type_read_fails", "covered_same_type_transcript_view", "covered_writer_long_read_fails",
    "covered_writer_long_transcript_view", "quick_retry_after_no_32", "quick_retry_after_no_37",
    "quick_next_after_long_yes_32", "quick_next_after_long_yes_37", "teammate_header_cut_then_named",
    "teammate_header_named_then_cut", "teammate_header_cut_then_writer", "tall_teammates_back_to_back",
    "tall_teammates_second_header_late", "mirror_returns", "subagent_repeat_reminder",
    "subagent_repeat_reminder_other_id", "waits_then_lags_repeat_reminder", "lags_then_waits_repeat_reminder",
    "view_over_5", "view_over_6", "cleared_then_tall_subagent", "cleared_long_then_tall_subagent",
    "cleared_then_cut_subagent", "cleared_then_tall_teammate", "restart_then_view_over_3",
    "next_in_window_after_transcript_view", "next_in_window_after_read_fails", "same_type_next_in_window",
    "reminded_7_4_after_view_over", "reminded_6_0_after_view_over", "reminded_7_4_after_transcript_view",
    "retry_call_written_late", "agent_id_tall_teammates", "reminder_card_then_hookless_retry",
]
#: The scenarios in which no card may open beyond a hook's own card for its dialog.
STAY_FREE: frozenset[Scenario] = frozenset({
    "deny_reminder_races", "answered_unseen", "answered_seen_once", "trust_prompt", "effort_nudge", "user_panel",
    "panel_unreadable", "nudge_unreadable", "trust_listed", "teammate_answered_seen_once",
})
#: How a shown dialog ends: the Terminal answers it, the Inbox's answer reaches Claude Code, or the process exits.
AnsweredBy = Literal["tab", "inbox", "exit"]
#: The second hosted tab one scenario polls beside the first.
OTHER_SESSION = "agent-list-session-b"
#: The label a narrow window cuts the claude-artifacts tool's label to.
CUT_LABEL = "claude-artifacts — publish_ver…"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class PromptSpec(_Frozen):
    """One prompt's dialog: the tool it asks about, its hook's fields, and the label Claude Code draws for it."""

    tool_name: str
    tool_input: dict
    #: The tool's label as desktop main reads it off the screen.
    label: str
    #: The request's ``permission_suggestions``; None for an elicitation, which sends no PermissionRequest.
    suggestions: list | None
    mcp_server: dict | None = None
    #: The MCP server and message of an elicitation.
    elicitation: tuple[str, str] | None = None

    @property
    def waiting_for(self) -> str:
        return "input needed" if self.elicitation else "permission prompt"

    @property
    def dialog(self) -> str:
        return "unreadable" if self.elicitation else "permission"

    @property
    def names(self) -> tuple[str, ...]:
        """What a card's summary holds when it names this prompt's tool."""
        return (self.tool_name, self.label, *(self.elicitation or ()))


_DOCS = {"name": "claude.ai Claude Docs", "source": "claudeai"}
_PROBE = {"name": "probe-srv", "source": "dynamic"}


def _allow_rule(tool: str) -> list:
    return [{"type": "addRules", "rules": [{"toolName": tool}], "behavior": "allow", "destination": "localSettings"}]


#: Each prompt, with 2.1.355's recorded tool, input and suggestions where a recording has them (bash, connector_read,
#: connector_write, requires_interaction), and the same shapes for the rest.
PROMPTS: dict[PromptKind, PromptSpec] = {
    "bash": PromptSpec(
        tool_name="Bash", label="Bash",
        tool_input={"command": "touch /probe/x", "description": "Create empty file x at the probe scratchpad path"},
        suggestions=[{"type": "addDirectories", "directories": ["/probe"], "destination": "session"},
                     {"type": "setMode", "mode": "acceptEdits", "destination": "session"}],
    ),
    "edit": PromptSpec(
        tool_name="Edit", label="Edit",
        tool_input={"file_path": "/probe/work/notes.md", "old_string": "draft", "new_string": "final"},
        suggestions=[{"type": "setMode", "mode": "acceptEdits", "destination": "session"}],
    ),
    "mcp_config": PromptSpec(
        tool_name="mcp__probe-srv__lookup", label="probe-srv — lookup", tool_input={"query": "release notes"},
        suggestions=_allow_rule("mcp__probe-srv__lookup"), mcp_server=_PROBE,
    ),
    "connector_read": PromptSpec(
        tool_name="mcp__claude_ai_Claude_Docs__guide", label="Claude Docs — Guide",
        tool_input={"items": ["topic.index"]}, suggestions=_allow_rule("mcp__claude_ai_Claude_Docs__guide"),
        mcp_server=_DOCS,
    ),
    "connector_write": PromptSpec(
        tool_name="mcp__claude_ai_Claude_Docs__create", label="Claude Docs — Create doc, tab, or comment",
        tool_input={"object": "file", "payload": {"title": "probe"}},
        suggestions=_allow_rule("mcp__claude_ai_Claude_Docs__create"), mcp_server=_DOCS,
    ),
    "artifacts_publish": PromptSpec(
        tool_name="mcp__claude-artifacts__publish_version", label="claude-artifacts — publish_version",
        tool_input={"title": "Release notes", "content": "<!DOCTYPE html><p>Notes</p>"},
        suggestions=_allow_rule("mcp__claude-artifacts__publish_version"),
        mcp_server={"name": "claude-artifacts", "source": "dynamic"},
    ),
    "requires_interaction": PromptSpec(
        tool_name="mcp__probe-srv__confirm_card", label="probe-srv — confirm_card", tool_input={"text": "hi"},
        suggestions=[], mcp_server=_PROBE,
    ),
    "elicitation": PromptSpec(
        tool_name="mcp__probe-srv__deploy", label="probe-srv — deploy", tool_input={"service": "web"},
        suggestions=None, mcp_server=_PROBE, elicitation=("probe-srv", "Pick a deploy target"),
    ),
}
#: The earlier prompts the grid's ``reported_allow`` and ``sent_deny`` answer from the Inbox, and the queued
#: subagent's.
EARLIER_ALLOW = PromptSpec(tool_name="Bash", label="Bash", tool_input={"command": "make test"},
                           suggestions=PROMPTS["bash"].suggestions)
EARLIER_DENY = PromptSpec(tool_name="Bash", label="Bash", tool_input={"command": "rm -rf build"},
                          suggestions=PROMPTS["bash"].suggestions)
#: A second Bash call, for the sequences that show the same tool's dialog twice.
BASH_AGAIN = PromptSpec(tool_name="Bash", label="Bash", tool_input={"command": "rm -rf /probe/old"},
                        suggestions=PROMPTS["bash"].suggestions)
#: A Write over an existing file, whose dialog Claude Code 2.1.351 and 2.1.355 draw under "Overwrite file" with "Do
#: you want to overwrite …?", which desktop main labels Write. Its scenarios are ``write_as_edit`` and
#: ``write_as_edit_queued``.
WRITE_AS_EDIT = PromptSpec(tool_name="Write", label="Write",
                           tool_input={"file_path": "/probe/work/notes.md", "content": "final"},
                           suggestions=PROMPTS["edit"].suggestions)
#: Claude Docs' create tool as a narrow window cuts its label before the connector mark, so the label names no
#: connector.
CONNECTOR_WRITE_CUT = PROMPTS["connector_write"].model_copy(update={"label": "Claude Do…"})
_LINEAR = {"name": "claude.ai Linear", "source": "claudeai"}
#: Two claude.ai Linear tools whose labels start alike, in full and as a narrow window cuts them.
LINEAR_ISSUE = PromptSpec(tool_name="mcp__claude_ai_Linear__create_issue", label="Linear — Create issue",
                          tool_input={"title": "Release notes"},
                          suggestions=_allow_rule("mcp__claude_ai_Linear__create_issue"), mcp_server=_LINEAR)
LINEAR_COMMENT = PromptSpec(tool_name="mcp__claude_ai_Linear__create_comment", label="Linear — Create issue comment",
                            tool_input={"body": "Shipped"},
                            suggestions=_allow_rule("mcp__claude_ai_Linear__create_comment"), mcp_server=_LINEAR)
LINEAR_COMMENT_CUT = LINEAR_COMMENT.model_copy(update={"label": "Linear — Create issue…"})
LINEAR_ISSUE_CUT_SHORT = LINEAR_ISSUE.model_copy(update={"label": "Linear — Create…"})
LINEAR_COMMENT_CUT_SHORT = LINEAR_COMMENT.model_copy(update={"label": "Linear — Create…"})
#: The fields every 2.1.355 PermissionRequest body carries beside the tool's, as the recordings hold them.
REQUEST_FIELDS = {
    "scratchpad_dir": "/probe/scratchpad", "permission_mode": "default", "effort": {"level": "medium"},
    "model": "claude-haiku-5-5", "context_window": {"context_window_size": 1000000},
}
#: The Linear write whose waiting prompt one scenario shows.
LINEAR_LABEL = "cowork — linear_issue_update"
LINEAR_SUMMARY = "Update ENG-12"


def permission_fields(spec: PromptSpec) -> dict:
    """The PermissionRequest's fields for ``spec`` beside its event name, conversation, prompt, transcript and
    folder."""
    assert spec.suggestions is not None
    return {**REQUEST_FIELDS, "tool_name": spec.tool_name, "tool_input": spec.tool_input,
            "permission_suggestions": spec.suggestions, **({"mcp_server": spec.mcp_server} if spec.mcp_server else {})}


class ScreensCell(_Frozen):
    """One tab's run: its ``scenario``, and for the grid and the sequences that cross them, the ``prompt``, what
    reaches the sidecar of it (``delivery``), what the agent list shows (``agent_list``) and what else is open
    (``beside``)."""

    scenario: Scenario = "one_prompt"
    prompt: PromptKind = "connector_write"
    delivery: Delivery = "dropped"
    agent_list: ListShape = "waits"
    beside: Beside = "nothing"

    @computed_field
    @property
    def id(self) -> str:
        return f"{self.scenario}/{self.prompt}/{self.delivery}/{self.agent_list}/{self.beside}"

    @computed_field
    @property
    def side(self) -> str:
        return "must_stay_free" if self.scenario in STAY_FREE else "must_hold"


def _cells() -> tuple[ScreensCell, ...]:
    grid = [ScreensCell(prompt=prompt, delivery=delivery, agent_list=shape, beside=beside)
            for beside in BESIDES for prompt in PROMPT_KINDS for delivery in DELIVERIES for shape in LIST_SHAPES]
    crossed = [
        *(ScreensCell(scenario="two_prompts", delivery=delivery, agent_list=shape)
          for delivery in ("dropped", "reminder") for shape in LIST_SHAPES),
        *(ScreensCell(scenario="sidecar_restart", prompt="bash", delivery=delivery, agent_list=shape)
          for delivery in DELIVERIES for shape in LIST_SHAPES),
        *(ScreensCell(scenario="subagent_beside", prompt="edit", delivery=delivery, agent_list=shape)
          for delivery in DELIVERIES for shape in LIST_SHAPES),
        *(ScreensCell(scenario="long_turn", prompt="connector_read", delivery=delivery, agent_list=shape)
          for delivery in DELIVERIES for shape in LIST_SHAPES),
        *(ScreensCell(scenario="linear_prompt", delivery=delivery, agent_list=shape)
          for delivery in ("reminder", "dropped") for shape in LIST_SHAPES),
        *(ScreensCell(scenario="screen_fails_once", delivery=delivery, agent_list=shape)
          for delivery in ("dropped", "reminder") for shape in LIST_SHAPES),
        *(ScreensCell(scenario="allow_held", prompt="bash", delivery="hook", agent_list=shape) for shape in LIST_SHAPES),
        *(ScreensCell(scenario=scenario, delivery="reminder", agent_list=shape)
          for scenario in ("deny_new_dialog", "deny_reminder_races") for shape in LIST_SHAPES),
        *(ScreensCell(scenario=scenario, agent_list=shape)
          for scenario in ("answered_unseen", "answered_seen_once") for shape in LIST_SHAPES),
        ScreensCell(scenario="trust_prompt", agent_list="failed"),
        *(ScreensCell(scenario=scenario, agent_list=shape)
          for scenario in ("effort_nudge", "user_panel") for shape in ("waits", "failed")),
    ]
    both = ("dropped", "reminder")
    opener_sides = [
        *(ScreensCell(scenario="deny_held", prompt=prompt, delivery="hook", agent_list=shape)
          for prompt in ("bash", "connector_write") for shape in LIST_SHAPES),
        *(ScreensCell(scenario=scenario, prompt=prompt, delivery=delivery, agent_list=shape)
          for scenario, prompt in (("screen_fails_twice", "bash"), ("screen_flicker", "bash"),
                                   ("label_changes", "artifacts_publish"), ("writer_behind_subagent", "bash"),
                                   ("two_sessions", "bash"), ("relaunch_carryover", "bash"))
          for delivery in both for shape in LIST_SHAPES),
        *(ScreensCell(scenario="late_hook", prompt=prompt, delivery=delivery, agent_list=shape)
          for prompt in ("bash", "elicitation") for delivery in DELIVERIES for shape in LIST_SHAPES),
        *(ScreensCell(scenario="late_reminder", prompt=prompt, delivery="reminder", agent_list=shape)
          for prompt in ("bash", "elicitation") for shape in LIST_SHAPES),
        *(ScreensCell(scenario="process_exits", prompt="bash", delivery=delivery, agent_list=shape)
          for delivery in DELIVERIES for shape in LIST_SHAPES),
        *(ScreensCell(scenario=scenario, delivery=delivery, agent_list=shape)
          for scenario in ("panel_unreadable", "nudge_unreadable") for delivery in ("hook", "dropped")
          for shape in ("idle", "failed")),
        *(ScreensCell(scenario="trust_listed", agent_list=shape) for shape in ("idle", "lags")),
    ]
    held_screen = [
        *(ScreensCell(scenario=scenario, prompt="bash", delivery=delivery, agent_list=shape)
          for scenario in ("mirror_lost", "same_tool_twice", "same_tool_twice_on_poll", "write_as_edit",
                           "form_after_permission", "permission_after_form", "permission_then_panel",
                           "timeout_every_poll", "timeout_after_reads")
          for delivery in DELIVERIES for shape in LIST_SHAPES),
        *(ScreensCell(scenario=scenario, delivery=delivery, agent_list=shape)
          for scenario in ("titles_alike", "titles_alike_full", "titles_both_cut")
          for delivery in DELIVERIES for shape in LIST_SHAPES),
        *(ScreensCell(scenario=scenario, prompt=prompt, delivery=delivery, agent_list=shape)
          for scenario, prompt in (("queued_after_screen", "edit"), ("queued_after_screen", "bash"),
                                   ("queued_reads_fail", "edit"))
          for delivery in both for shape in LIST_SHAPES),
        *(ScreensCell(scenario=scenario, prompt="bash", delivery=delivery, agent_list=shape)
          for scenario in ("allow_then_same_tool", "deny_then_same_tool", "write_as_edit_queued",
                           "late_earlier_hook")
          for delivery in both for shape in LIST_SHAPES),
    ]
    unknown_screen = [
        *(ScreensCell(scenario=scenario, prompt="bash", delivery=delivery, agent_list=shape)
          for scenario in ("mirror_lost_beside", "unknown_then_new", "long_tool", "esc_interrupt")
          for delivery in DELIVERIES for shape in LIST_SHAPES),
        *(ScreensCell(scenario="connector_queued", prompt="connector_write", delivery=delivery, agent_list=shape)
          for delivery in both for shape in LIST_SHAPES),
    ]
    spanning_dialogs = [
        *(ScreensCell(scenario=scenario, prompt="bash", delivery=delivery, agent_list=shape)
          for scenario in ("two_tools_reads_time_out", "same_tool_twice_reads_time_out", "two_tools_mirror_lost",
                           "timeout_long")
          for delivery in DELIVERIES for shape in LIST_SHAPES),
        *(ScreensCell(scenario="mirror_lost_long", prompt=prompt, delivery=delivery, agent_list=shape)
          for prompt in ("bash", "edit") for delivery in DELIVERIES for shape in LIST_SHAPES),
        *(ScreensCell(scenario=scenario, prompt="bash", delivery=delivery, agent_list=shape)
          for scenario in ("allow_then_same_tool_reads_time_out", "deny_then_same_tool_reads_time_out",
                           "allow_then_same_tool_held", "deny_then_same_tool_held",
                           "form_after_permission_reads_time_out", "late_other_tool_hook", "queued_reads_fail")
          for delivery in both for shape in LIST_SHAPES),
        *(ScreensCell(scenario="connector_queued_cut", prompt="connector_write", delivery=delivery, agent_list=shape)
          for delivery in both for shape in LIST_SHAPES),
    ]
    second_reminders = [
        *(ScreensCell(scenario=scenario, prompt=prompt, delivery="reminder", agent_list=shape)
          for scenario in ("teammate_reminder_beside", "teammate_reminder_beside_read_fails",
                           "teammate_reminder_beside_reads_time_out")
          for prompt in ("edit", "bash") for shape in LIST_SHAPES),
        *(ScreensCell(scenario=scenario, prompt="bash", delivery="reminder", agent_list=shape)
          for scenario in ("repeat_reminder", "repeat_reminder_read_fails", "repeat_reminder_reads_time_out")
          for shape in LIST_SHAPES),
        *(ScreensCell(scenario=scenario, prompt="bash", delivery=delivery, agent_list=shape)
          for scenario in ("mirror_lost_subagent_bash", "mirror_lost_parallel_bash", "endless_tool",
                           "endless_tool_mirror_lost", "esc_after_mirror_lost")
          for delivery in DELIVERIES for shape in LIST_SHAPES),
        *(ScreensCell(scenario="teammate_same_tool_back_to_back", prompt="bash", delivery=delivery, agent_list=shape)
          for delivery in both for shape in LIST_SHAPES),
    ]
    parted_or_closed = [
        *(ScreensCell(scenario=scenario, prompt="bash", delivery=delivery, agent_list=shape)
          for scenario in ("dark_long", "open_long", "view_over_2", "view_over_3", "view_over_4", "jittered_timing")
          for delivery in DELIVERIES for shape in LIST_SHAPES),
        *(ScreensCell(scenario=scenario, prompt="bash", delivery=delivery, agent_list=shape)
          for scenario in ("tall_teammate_header_late", "writer_then_tall_teammate", "same_type_back_to_back",
                           "same_type_back_to_back_long", "teammates_back_to_back", "teammates_prefix_back_to_back")
          for delivery in both for shape in LIST_SHAPES),
        *(ScreensCell(scenario=scenario, prompt="bash", delivery=delivery, agent_list="waits")
          for scenario in ("waits_then_lags", "lags_then_waits") for delivery in DELIVERIES),
        *(ScreensCell(scenario="teammate_answered_seen_once", prompt="bash", agent_list=shape)
          for shape in LIST_SHAPES),
    ]
    recognized_views = [
        *(ScreensCell(scenario=scenario, prompt="bash", delivery=delivery, agent_list=shape)
          for scenario in ("transcript_view_2", "transcript_view_3", "transcript_view_4")
          for delivery in DELIVERIES for shape in LIST_SHAPES),
        *(ScreensCell(scenario=scenario, prompt="bash", delivery="reminder", agent_list=shape)
          for scenario in ("same_type_back_to_back_no_agent_id", "same_type_back_to_back_long_no_agent_id")
          for shape in LIST_SHAPES),
    ]
    next_after_cleared = [
        *(ScreensCell(scenario=scenario, prompt="bash", delivery=delivery, agent_list=shape)
          for scenario in ("teammate_then_writer", "teammate_then_writer_long", "denied_then_retry",
                           "tall_writer_then_teammate")
          for delivery in DELIVERIES for shape in LIST_SHAPES),
        *(ScreensCell(scenario="hookless_same_tool_long_gap", prompt="bash", agent_list=shape) for shape in LIST_SHAPES),
        *(ScreensCell(scenario=scenario, prompt="bash", delivery=delivery, agent_list=shape)
          for scenario in ("reminded_after_transcript_view", "reminded_after_view_over")
          for delivery in ("hook", "reminder") for shape in LIST_SHAPES),
    ]
    reopen_window = [
        *(ScreensCell(scenario=scenario, prompt="bash", delivery="reminder", agent_list=shape)
          for scenario in ("covered_same_type_long_read_fails", "covered_same_type_long_transcript_view",
                           "covered_same_type_read_fails", "covered_same_type_transcript_view",
                           "covered_writer_long_read_fails", "covered_writer_long_transcript_view")
          for shape in LIST_SHAPES),
        *(ScreensCell(scenario=scenario, prompt="bash", delivery=delivery, agent_list=shape)
          for scenario in ("quick_retry_after_no_32", "quick_retry_after_no_37", "quick_next_after_long_yes_32",
                           "quick_next_after_long_yes_37", "mirror_returns")
          for delivery in DELIVERIES for shape in LIST_SHAPES),
        *(ScreensCell(scenario=scenario, prompt="bash", delivery=delivery, agent_list=shape)
          for scenario in ("teammate_header_cut_then_named", "teammate_header_named_then_cut",
                           "teammate_header_cut_then_writer", "tall_teammates_back_to_back",
                           "tall_teammates_second_header_late")
          for delivery in both for shape in LIST_SHAPES),
        *(ScreensCell(scenario=scenario, prompt="bash", delivery=delivery, agent_list=shape)
          for scenario in ("subagent_repeat_reminder", "subagent_repeat_reminder_other_id")
          for delivery in ("hook", "reminder") for shape in LIST_SHAPES),
        *(ScreensCell(scenario=scenario, prompt="bash", delivery="reminder", agent_list="waits")
          for scenario in ("waits_then_lags_repeat_reminder", "lags_then_waits_repeat_reminder")),
    ]
    reopen_guard_edges = [
        *(ScreensCell(scenario=scenario, prompt="bash", delivery=delivery, agent_list=shape)
          for scenario in ("view_over_5", "view_over_6", "cleared_then_tall_subagent",
                           "cleared_long_then_tall_subagent", "cleared_then_cut_subagent", "cleared_then_tall_teammate",
                           "restart_then_view_over_3", "retry_call_written_late")
          for delivery in DELIVERIES for shape in LIST_SHAPES),
        *(ScreensCell(scenario=scenario, prompt="bash", delivery=delivery, agent_list=shape)
          for scenario in ("next_in_window_after_transcript_view", "next_in_window_after_read_fails",
                           "same_type_next_in_window")
          for delivery in both for shape in LIST_SHAPES),
        *(ScreensCell(scenario=scenario, prompt="bash", delivery=delivery, agent_list=shape)
          for scenario in ("reminded_7_4_after_view_over", "reminded_6_0_after_view_over",
                           "reminded_7_4_after_transcript_view")
          for delivery in ("hook", "reminder") for shape in LIST_SHAPES),
        *(ScreensCell(scenario=scenario, prompt="bash", delivery="reminder", agent_list=shape)
          for scenario in ("agent_id_tall_teammates", "reminder_card_then_hookless_retry")
          for shape in LIST_SHAPES),
    ]
    return (*grid, *crossed, *opener_sides, *held_screen, *unknown_screen, *spanning_dialogs, *second_reminders,
            *parted_or_closed, *recognized_views, *next_after_cleared, *reopen_window, *reopen_guard_edges)


#: Every cell, in the order ``capture`` writes them.
CELLS: tuple[ScreensCell, ...] = _cells()


class AskSeen(_Frozen):
    """One ask as the store holds it: ``ask`` is its place in opening order (``a1``, ``a2``, ...), and the times are
    seconds after the go. ``state``, ``closed_at`` and ``answered_in`` are set only in a cell's final list."""

    ask: str
    kind: str
    summary: str
    source: str
    answerable_in: list[str]
    opened_at: float
    state: str | None = None
    closed_at: float | None = None
    answered_in: str | None = None
    #: The hosted tab the ask belongs to, when it is not the cell's first (``OTHER_SESSION``).
    session: str | None = None
    #: For an ask a PermissionRequest reported (opened or took over): the digest of the request's tool and input
    #: (``HookMatch.input``) and whether a subagent's hook sent it.
    reported_input: str | None = None
    reported_by_subagent: bool | None = None
    #: When the sidecar last opened the ask again after it closed (``reopen_tab_card_in_transaction``), which keeps
    #: ``opened_at``; None while it never did.
    reopened_at: float | None = None


class Checkpoint(_Frozen):
    """The open asks from ``at`` until the next checkpoint."""

    at: float
    open: list[AskSeen]


class Close(_Frozen):
    """One ask that was open at the checkpoint before ``at`` and closed at ``at``, in the state it closed in. A card
    the sidecar opens again later keeps only its last close in its final row, so each close is kept here."""

    ask: str
    at: float
    state: str


class Shown(_Frozen):
    """One dialog the cell shows on the agent's screen from ``shows_from`` until ``shows_until``. ``names`` are what a
    card's summary holds when it names the dialog's tool; ``wants_card`` is False for a dialog no card may open
    for."""

    key: str
    shows_from: float
    shows_until: float
    names: tuple[str, ...]
    wants_card: bool = True
    answered_by: AnsweredBy = "tab"
    #: The digest of the tool and input the dialog asks about (``hook_inputs.tool_key``), and whether it is a
    #: subagent's, which the ask a PermissionRequest reported matches.
    input_key: str | None = None
    subagent: bool = False


class PromptVerdict(_Frozen):
    """What ``judge`` derives for one dialog: its cards, when it first had an answerable one while it showed, whether
    one named its tool, which of them opened while another of them was open (``duplicates``), which the sidecar closed
    while the dialog still showed, as answered in the Terminal, expired or withdrawn, counting a close that a later
    reopen undoes, or closed as answered in the Terminal though the Inbox or an exit ended the dialog
    (``false_close``, one entry per close), and when its last card closed (``last_close``; None while one stays
    open)."""

    key: str
    wants_card: bool
    cards: list[str]
    caught_at: float | None = None
    named: bool = False
    duplicates: list[str] = []
    false_close: list[str] = []
    last_close: float | None = None

    @property
    def caught(self) -> bool:
        return self.caught_at is not None

    @property
    def extra(self) -> int:
        return max(0, len(self.cards) - 1) if self.wants_card else len(self.cards)

    @property
    def replaced(self) -> int:
        """The extra cards that opened after the dialog's earlier card closed."""
        return self.extra - len(self.duplicates)


class Verdict(_Frozen):
    prompts: list[PromptVerdict]
    #: New asks no dialog of the cell accounts for.
    stray: list[str]
    #: The asks the cell measured that are still open when it ends.
    left_open: list[str] = []

    @property
    def extra(self) -> int:
        return sum(prompt.extra for prompt in self.prompts) + len(self.stray)

    @property
    def duplicates(self) -> int:
        return sum(len(prompt.duplicates) for prompt in self.prompts)

    @property
    def false_close(self) -> int:
        return sum(len(prompt.false_close) for prompt in self.prompts)


class ScreensOutcome(_Frozen):
    """One cell's run at one commit."""

    cell: ScreensCell
    #: Whether its polls posted ``screen``.
    screen_posted: bool
    shown: list[Shown]
    #: The asks open when the first measured dialog opened, which no dialog of the cell accounts for.
    setup: list[str]
    checkpoints: list[Checkpoint]
    #: Every close of an ask the cell measured, in order.
    closes: list[Close]
    asks: list[AskSeen]
    verdict: Verdict


class ScreensCapture(BaseModel):
    """Every cell's outcome at ``commit``. ``tree`` names the folder that holds the ``cowork`` package."""

    commit: str
    tree: str
    outcomes: list[ScreensOutcome]

    def dump(self) -> str:
        return self.model_dump_json(indent=1, exclude_none=True) + "\n"


def _names_any(summary: str, names: Sequence[str]) -> bool:
    return any(name and name in summary for name in names)


def _owner(ask: AskSeen, shown: Sequence[Shown]) -> str | None:
    """The dialog ``ask`` stands for as the store holds it: for an ask a PermissionRequest reported, the dialog of that
    request's tool and input from that agent; else the dialog its summary names; of several, the one showing when the
    ask opened, or opened again (``AskSeen.reopened_at``); and with none, the dialog in front then."""
    opened = ask.reopened_at if ask.reopened_at is not None else ask.opened_at
    showing = [item.key for item in shown if item.shows_from <= opened < item.shows_until]
    # A summary names a tool by its label too, and two calls of one tool by the same words, so a Write drawn as
    # "Edit" would take a subagent's Edit request and the earlier of two Bash calls the later one's; the request's
    # own digest and agent say whose it is.
    reporters = [item.key for item in shown if ask.reported_input is not None
                 and (item.input_key, item.subagent) == (ask.reported_input, ask.reported_by_subagent)]
    named = reporters or [item.key for item in shown if _names_any(ask.summary, item.names)]
    owner = next((key for key in named if key in showing), named[0] if named else None)
    if owner is None:
        owner = showing[0] if showing else None
    return owner


def judge(*, shown: Sequence[Shown], setup: Sequence[str], checkpoints: Sequence[Checkpoint],
          closes: Sequence[Close], asks: Sequence[AskSeen]) -> Verdict:
    """Attribute each new ask to a dialog (``_owner``) at every checkpoint it is open in and at the end, since a hook
    that takes a card over moves it to its own dialog. Then derive each dialog's catch (an answerable ask standing for
    it while it showed), name, cards (every ask that stood for it), extra cards, duplicates (a card that stood for it
    while an earlier one did), false closes (each close of a card that stood for it at the checkpoint before, made by
    the sidecar and not by the person's Inbox answer while the dialog still showed, and each close as answered in the
    Terminal of a card that stands for it at the end where the Inbox or an exit ended it), last close (from the asks
    that stand for it at the end), and the asks left open."""
    moments = [(checkpoint, {ask.ask: _owner(ask, shown) for ask in checkpoint.open if ask.ask not in setup})
               for checkpoint in checkpoints]
    final = {ask.ask: _owner(ask, shown) for ask in asks if ask.ask not in setup}
    order = [ask.ask for ask in asks if ask.ask not in setup]
    held: dict[str, set[str]] = {item.key: set() for item in shown}
    for owners in [owner for _, owner in moments] + [final]:
        for label, owner in owners.items():
            if owner is not None:
                held[owner].add(label)
    stray = [label for label in order if not any(label in mine for mine in held.values())]
    by_label = {ask.ask: ask for ask in asks}
    ends = [checkpoint.at for checkpoint in checkpoints[1:]] + [float("inf")]

    def owner_before(close: Close) -> str | None:
        """The dialog the closed ask stood for at the last checkpoint before it closed."""
        before = [owners for checkpoint, owners in moments if checkpoint.at < close.at]
        return before[-1].get(close.ask) if before else None
    verdicts = []
    for item in shown:
        cards = [label for label in order if label in held[item.key]]
        caught_at = None
        for (checkpoint, owners), until in zip(moments, ends, strict=True):
            if until <= item.shows_from or checkpoint.at >= item.shows_until:
                continue
            if any(owners.get(ask.ask) == item.key and ask.answerable_in for ask in checkpoint.open):
                caught_at = max(checkpoint.at, item.shows_from)
                break
        summaries = [ask.summary for checkpoint, owners in moments for ask in checkpoint.open
                     if owners.get(ask.ask) == item.key]
        summaries += [by_label[label].summary for label, owner in final.items() if owner == item.key]
        kept = [by_label[label] for label in cards if final[label] == item.key]
        # The asks standing for the dialog at each checkpoint, in opening order.
        standing = [[ask.ask for ask in checkpoint.open if owners.get(ask.ask) == item.key]
                    for checkpoint, owners in moments]
        # A close the sidecar made while the dialog showed: answered in the Terminal, expired or withdrawn. Each one
        # left the dialog without that card, even where the card opened again later.
        early = [close for close in closes if close.state != "answered" and close.ask not in setup
                 and item.shows_from <= close.at < item.shows_until and owner_before(close) == item.key]
        late_tab = [ask.ask for ask in kept if ask.state == "answered_in_tab" and item.answered_by != "tab"
                    and ask.closed_at >= item.shows_until]
        last_closes = [ask.closed_at for ask in kept]
        verdicts.append(PromptVerdict(
            key=item.key, wants_card=item.wants_card, cards=cards, caught_at=caught_at,
            named=any(_names_any(summary, item.names) for summary in summaries),
            duplicates=[label for label in cards if any(label in labels[1:] for labels in standing)],
            false_close=[close.ask for close in early] + late_tab,
            last_close=max(last_closes) if last_closes and None not in last_closes else None,
        ))
    left_open = [ask.ask for ask in asks if ask.ask not in setup and ask.state == "open"]
    return Verdict(prompts=verdicts, stray=stray, left_open=left_open)


def screen_supported() -> bool:
    """Whether this commit's contract takes desktop main's screen reading."""
    return "screen" in AgentViewSession.model_fields


def _seconds(moment: datetime | None) -> float | None:
    if moment is None:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return round((moment - START).total_seconds(), 2)


def _stamp(moment: datetime) -> str:
    return moment.isoformat().replace("+00:00", "Z")


@dataclass
class Transcript:
    """Claude Code's session file for the turn, in the shapes fixtures/claude_2_1_337 holds, written line by line as
    the cell's steps reach it."""

    path: Path
    lines: list[dict] = field(default_factory=list)
    #: Whether this is a subagent's own file, whose lines Claude Code marks ``isSidechain``.
    sidechain: bool = False
    #: Each subagent's own file, by its agent_id (``subagent``).
    subagents: dict[str, "Transcript"] = field(default_factory=dict)

    def subagent(self, agent_id: str) -> "Transcript":
        """The file of a subagent's own calls, which Claude Code keeps beside the conversation's file in
        ``<session id>/subagents/agent-<agent id>.jsonl`` with every line ``isSidechain`` (claude_transcript.py's
        ``subagent_transcript``), so none of its calls reach the writer's file."""
        if agent_id not in self.subagents:
            path = self.path.with_suffix("") / "subagents" / f"agent-{agent_id}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            self.subagents[agent_id] = Transcript(path=path, sidechain=True)
        return self.subagents[agent_id]

    def _write(self, line: dict) -> None:
        self.lines.append({"sessionId": CONVERSATION, "isSidechain": self.sidechain, **line})
        self.path.write_text("".join(f"{json.dumps(line)}\n" for line in self.lines), encoding="utf-8")

    def call(self, seconds: float, *, use_id: str, spec: PromptSpec) -> None:
        self._write({"type": "assistant", "timestamp": _stamp(at(seconds)), "message": {
            "role": "assistant", "content": [{"type": "tool_use", "id": use_id, "name": spec.tool_name,
                                              "input": spec.tool_input}],
        }})

    def decision(self, seconds: float, *, use_id: str, decision: str) -> None:
        self._write({"type": "attachment", "timestamp": _stamp(at(seconds)), "attachment": {
            "type": "hook_permission_decision", "decision": decision, "toolUseID": use_id,
            "hookEvent": "PermissionRequest",
        }})

    def result(self, seconds: float, *, use_id: str, source: str | None, rejected: bool = False) -> None:
        line: dict = {"type": "user", "timestamp": _stamp(at(seconds)), "promptId": TURN, "message": {
            "role": "user", "content": [{"type": "tool_result", "tool_use_id": use_id, "content": "done",
                                         "is_error": rejected}],
        }}
        if rejected:
            line.update(toolDenialKind="permission-rule",
                        permissionDecision={"decision": "reject", "source": source})
        elif source is not None:
            line["permissionDecision"] = {"decision": "accept", "source": source}
        self._write(line)

    def rejected_in_terminal(self, seconds: float, *, use_id: str) -> None:
        """The result Claude Code 2.1.355 writes once the person answers No in its own dialog, before the tool runs,
        with the keys recording live-eng5783-87p0's session file holds: an error result with ``toolDenialKind``
        user-rejected and no permission decision, its text cut to the first sentence."""
        self._write({"type": "user", "timestamp": _stamp(at(seconds)), "promptId": TURN, "message": {
            "role": "user", "content": [{"type": "tool_result", "tool_use_id": use_id, "is_error": True,
                                         "content": "The user doesn't want to proceed with this tool use."}],
        }, "toolUseResult": "User rejected tool use", "toolDenialKind": "user-rejected", "toolDenialBeforeRun": True})


Step = Callable[["Run"], Awaitable[None] | None]


@dataclass
class Script:
    """What a cell does, by time: its steps, the dialogs it shows, the polls desktop main posts, when its turn runs,
    and the polls whose screen read fails."""

    steps: list[tuple[float, Step]] = field(default_factory=list)
    shown: list[Shown] = field(default_factory=list)
    #: What desktop main reads off the screen for each shown dialog, by its key: the dialog and the tool's label.
    screens: dict[str, tuple[str, str | None]] = field(default_factory=dict)
    #: The agent each shown dialog's header names, by its key: the ``agent_type`` of a subagent's or a teammate's
    #: hooks, which Claude Code 2.1.355 draws as " · from the <name> agent" (recordings r03, r09, c06 and m3); None for
    #: the writer's own dialog.
    agents: dict[str, str | None] = field(default_factory=dict)
    #: The ``waiting_for`` the list shows for each shown dialog, by its key.
    waits: dict[str, str] = field(default_factory=dict)
    #: The shape desktop main reads for each shown dialog, by its key (``DialogShape``).
    shapes: dict[str, "DialogShape"] = field(default_factory=dict)
    polls: list[float] = field(default_factory=list)
    turns: list[tuple[float, float]] = field(default_factory=list)
    screen_misses: set[float] = field(default_factory=set)
    #: The polls that read the dialog in front differently, as a redraw or a narrow window draws it: the dialog and
    #: the tool's label.
    rereads: dict[float, tuple[str, str | None]] = field(default_factory=dict)
    #: The polls that post no session for the tab, as after its process exited.
    unposted: set[float] = field(default_factory=set)
    #: Other hosted tabs each poll posts busy with no dialog on screen.
    others: tuple[str, ...] = ()
    #: When the asks open count as the cell's setup, which no dialog accounts for.
    measure_from: float = 0.0
    #: Whether the list shows the process at all; a folder-trust prompt's never does.
    listed: bool = True
    #: The Claude Code release the tab launches, which the hook bodies keep as 2.1.355's.
    harness_version: str = VERSION
    #: From this poll on, desktop main has no screen to read (the mirror dropped for good), so it posts null.
    screen_lost_from: float | None = None
    #: The shown dialogs that block no turn, such as a panel over the idle agent, which the list's row ignores.
    blocks_nothing: set[str] = field(default_factory=set)
    #: The polls whose screen read finds no dialog though one shows, as under Claude Code's transcript view (Ctrl+O).
    hidden: set[float] = field(default_factory=set)
    #: When each shown dialog's header first shows on the screen, by its key; a tall dialog's header is off the top of
    #: the screen before, so desktop main reads no agent name for it.
    header_from: dict[str, float] = field(default_factory=dict)
    #: The polls at which a row that would wait shows busy instead, as a list that lags for part of the dialog.
    busy_polls: set[float] = field(default_factory=set)
    #: Until when the mirror stays lost once ``screen_lost_from`` dropped it; None while it never comes back.
    screen_lost_until: float | None = None
    #: The polls whose reading of a permission dialog draws the header cut before " · from", as a window narrower than
    #: the header draws it, so desktop main posts no tool, no agent name and the header as not shown (``header_shown``
    #: false), since the name it can't read says nothing of the agent.
    cut_headers: set[float] = field(default_factory=set)

    def at(self, seconds: float, step: Step) -> None:
        self.steps.append((seconds, step))

    def show(self, *, key: str, spec: PromptSpec | None, shows_from: float, shows_until: float,
             wants_card: bool = True, names: tuple[str, ...] | None = None, label: str | None = None,
             dialog: str = "permission", waiting_for: str = "permission prompt",
             answered_by: AnsweredBy = "tab", subagent: bool = False, agent: str | None = None) -> None:
        self.shown.append(Shown(key=key, shows_from=shows_from, shows_until=shows_until, wants_card=wants_card,
                                names=names if names is not None else spec.names, answered_by=answered_by,
                                input_key=tool_key(spec.tool_name, spec.tool_input) if spec is not None else None,
                                subagent=subagent))
        if spec is not None:
            label, dialog, waiting_for = spec.label, spec.dialog, spec.waiting_for
        self.screens[key] = (dialog, label if dialog == "permission" else None)
        self.agents[key] = agent if dialog == "permission" else None
        self.waits[key] = waiting_for
        self.shapes[key] = DialogShape.of(key=key, dialog=dialog, label=label, agent=self.agents[key],
                                          elicitation=spec.elicitation if spec is not None else None)

    def front(self, seconds: float, *, blocking: bool = False) -> str | None:
        """The dialog on screen at ``seconds``: of those showing, the one that opened first. With ``blocking``, only
        of the dialogs that block the turn."""
        showing = [item for item in self.shown if item.shows_from <= seconds < item.shows_until
                   and not (blocking and item.key in self.blocks_nothing)]
        return min(showing, key=lambda item: item.shows_from).key if showing else None


class Run:
    """One cell's tab: its store, the route's client, the hook adapter's permissions and the clock every step reads."""

    def __init__(self, *, db_uri: str, client: httpx.AsyncClient, transcript: Transcript, screens: bool) -> None:
        self.db_uri = db_uri
        self.client = client
        self.transcript = transcript
        self.screens = screens
        self.now = START
        self.permissions = ClaudePermissions(db_uri)
        self.seq = 0
        #: The launch of each tab ``Script.others`` names.
        self.other_seqs: dict[str, int] = {}
        self.labels: dict[str, str] = {}
        #: The ``opened_seq`` each ask first had, so a new one says the sidecar opened it again.
        self.first_seqs: dict[str, int] = {}
        self.checkpoints: list[Checkpoint] = []
        self.closes: list[Close] = []
        #: When the tab's current process spawned.
        self.spawned_at = START
        #: The shape of the dialog each launch of the tab last posted, by its launch, or None when it posted no
        #: dialog, as desktop main keeps it for ``posted_screen``.
        self.last_posted: dict[int, DialogShape | None] = {}
        self.setup: list[str] | None = None

    def hook(self, seconds: float, kind: str, *, prompt_id: str | None = TURN, started: float | None = None,
             **fields) -> None:
        """Store one hook received at ``seconds`` whose shim started at ``started`` (by default the same time)."""
        capability = CapabilityRecord(purpose="hooks", session_id=SESSION, scope=SessionScope(
            db_uri=self.db_uri, user_id="owner", project_id="project", work_item_id="item", harness="claude_code",
            flow_agent="build", launch_mode="own_login", launch_seq=self.seq,
        ))
        body = {"session_id": CONVERSATION, "transcript_path": str(self.transcript.path), "cwd": "/test/project",
                "hook_event_name": kind, "started_at": at(seconds if started is None else started).isoformat(),
                **({"prompt_id": prompt_id} if prompt_id else {}), **fields}
        store_hook_with_permissions(ReceivedHook(
            capability=capability, received_at=at(seconds), payload=HOOK_INPUT.validate_python(body),
        ), permissions=self.permissions)

    def rows(self) -> list[AskRow]:
        with read_transaction(db_uri=self.db_uri) as db:
            rows = list(db.exec(select(AskRow).where(col(AskRow.session_id).in_((SESSION, OTHER_SESSION)))
                                .order_by(AskRow.opened_seq)).all())
        for row in rows:
            self.labels.setdefault(row.ask_id, f"a{len(self.labels) + 1}")
            self.first_seqs.setdefault(row.ask_id, row.opened_seq)
        return rows

    def reopened_at(self, row: AskRow) -> float | None:
        """When the sidecar last opened ``row`` again: the time of the ``ask.opened`` its new ``opened_seq`` names."""
        if row.opened_seq == self.first_seqs[row.ask_id]:
            return None
        with read_transaction(db_uri=self.db_uri) as db:
            opened = db.get(FactoryEventRow, row.opened_seq)
        return _seconds(opened.at) if opened is not None else None

    def seen(self, row: AskRow, *, final: bool = False) -> AskSeen:
        extra = {"state": row.state, "closed_at": _seconds(row.closed_at), "answered_in": row.answered_in} if final else {}
        mark = row.hook_match or {}
        if mark.get("input"):
            extra.update(reported_input=mark["input"], reported_by_subagent=bool(mark.get("agent")))
        if (reopened := self.reopened_at(row)) is not None:
            extra["reopened_at"] = reopened
        return AskSeen(ask=self.labels[row.ask_id], kind=row.kind, summary=row.summary, source=row.source,
                       answerable_in=list(row.answerable_in or []), opened_at=_seconds(row.opened_at),
                       session=None if row.session_id == SESSION else row.session_id, **extra)

    def checkpoint(self, seconds: float) -> None:
        rows = self.rows()
        opened = [self.seen(row) for row in rows if row.state == "open"]
        if self.checkpoints:
            before = {ask.ask for ask in self.checkpoints[-1].open}
            self.closes += [Close(ask=self.labels[row.ask_id], at=seconds, state=row.state) for row in rows
                            if row.state != "open" and self.labels[row.ask_id] in before]
        if not self.checkpoints or self.checkpoints[-1].open != opened:
            self.checkpoints.append(Checkpoint(at=seconds, open=opened))

    def mark_setup(self) -> None:
        self.setup = [self.labels[row.ask_id] for row in self.rows() if row.state == "open"]

    def answer(self, *, body: dict, summary: str | None = None) -> None:
        """The window's answer to the open hook ask with ``summary`` and no answer sent; with no ``summary``, to the
        only such ask."""
        row, = [row for row in self.rows() if row.state == "open" and summary in (None, row.summary)
                and row.sent_at is None and row.source == "hook"]
        get_ask_broker(db_uri=self.db_uri).answer(ask_id=row.ask_id, body=body)


def _row(script: Script, cell: ScreensCell, seconds: float) -> dict | None:
    """The agent list's row at ``seconds``."""
    if not script.listed or cell.agent_list == "failed":
        return None
    turn = any(start <= seconds < stop for start, stop in script.turns)
    front = script.front(seconds, blocking=True)
    if cell.agent_list == "idle":
        # The dialog blocks no turn, so the list shows only the turn.
        front = None
    if front is not None and cell.agent_list == "waits" and seconds not in script.busy_polls:
        return {"status": "waiting", "waiting_for": script.waits[front]}
    if front is not None or turn:
        return {"status": "busy", "waiting_for": None}
    return {"status": "idle", "waiting_for": None}


class DialogShape(NamedTuple):
    """What tells one dialog from another across its redraws (claude-screen.ts's ``DialogShape``): the dialog's first
    row of text, its header or title, and its question, the row of text right over its first numbered choice or its
    selection cursor, or None when no such row shows."""

    title: str
    question: str | None

    @classmethod
    def of(cls, *, key: str, dialog: str, label: str | None, agent: str | None,
           elicitation: tuple[str, str] | None) -> "DialogShape":
        """The shape of a shown dialog. An MCP server's form draws "MCP server “<server>” requests your input" over its
        message, and the message over the field the cursor marks (recording elicitation-2.1.355-120x32). A permission
        dialog draws its header, which holds the label desktop main reads and " · from the <name> agent" for another
        agent's, and "Do you want to proceed?" over its first choice (bash-permission-2.1.355-120x32, and the MCP
        tool's dialog in elicitation-2.1.355-120x32). The rows of a panel or the folder-trust prompt stand in by the
        dialog's key, since no cell shows two of them back to back."""
        if elicitation is not None:
            server, message = elicitation
            return cls(title=f"MCP server “{server}” requests your input", question=message)
        if dialog == "permission":
            header = label or ""
            return cls(title=f"{header} · from the {agent} agent" if agent else header, question="Do you want to proceed?")
        return cls(title=key, question=None)


def same_dialog_shape(posted: DialogShape, now: DialogShape) -> bool:
    """Whether two readings show the same dialog: the same title, or the same question (claude-screen.ts's
    ``sameDialogShape``)."""
    return posted.title == now.title or (posted.question is not None and posted.question == now.question)


def _front_shown(script: Script, seconds: float) -> str | None:
    """The key of the dialog desktop main reads off the screen at ``seconds``; None when it reads none."""
    front = script.front(seconds)
    if front is None or _lost(script, seconds) or seconds in script.hidden:
        return None
    return front


def _shape(script: Script, seconds: float) -> DialogShape | None:
    """The shape of the dialog desktop main reads off the screen at ``seconds`` (claude-screen.ts's
    ``readDialogShape``); None when it reads none."""
    front = _front_shown(script, seconds)
    return None if front is None else script.shapes[front]


def screen_agent_supported() -> bool:
    """Whether this commit's contract takes a lost screen (``screen_lost``) and, with it, the agent a permission
    dialog's header names (``AgentViewScreen.agent``)."""
    return "screen_lost" in AgentViewSession.model_fields


def screen_header_supported() -> bool:
    """Whether this commit's contract takes whether a reading's header was on the screen
    (``AgentViewScreen.header_shown``)."""
    return "header_shown" in AgentViewSession.model_fields["screen"].annotation.__args__[0].model_fields


def _lost(script: Script, seconds: float) -> bool:
    """Whether desktop main has no screen to read at ``seconds``, as after the mirror dropped, for good or until
    ``Script.screen_lost_until``."""
    if script.screen_lost_until is not None and seconds >= script.screen_lost_until:
        return False
    return script.screen_lost_from is not None and seconds >= script.screen_lost_from


def _screen(script: Script, seconds: float) -> dict | None:
    front = _front_shown(script, seconds)
    if front is None:
        return None
    dialog, tool = script.rereads.get(seconds, script.screens[front])
    # A header cut before " · from" shows on the screen but names no agent desktop main can read, and its title, as
    # " Bash command · fr…" or " Bash comm…", is no title desktop main knows, so it names no tool either. A cell's tall
    # Bash dialog with its header off offers a rule for its commands or access to a folder, as r16 and m3 draw it, so
    # desktop main's ``headerOffTool`` still names Bash there.
    cut = seconds in script.cut_headers
    if cut:
        tool = None
    if not screen_agent_supported():
        return {"dialog": dialog, "tool": tool}
    header_off = seconds < script.header_from.get(front, 0.0)
    agent = script.agents[front] if dialog == "permission" and not header_off and not cut else None
    if not screen_header_supported():
        return {"dialog": dialog, "tool": tool, "agent": agent}
    # Desktop main sends whether the header row was on the screen with a name it could read with every reading: false
    # for a header off the screen, for a header cut before " · from", and for an unreadable reading.
    return {"dialog": dialog, "tool": tool, "agent": agent,
            "header_shown": dialog == "permission" and not header_off and not cut}


#: What Claude Code 2.1.355's row waits for while a panel the user's own keys open shows (agent-list.ts).
PANEL_WAITING_FOR = "dialog open"


def posted_screen(row: dict | None, screen: dict | None, *, shape: DialogShape | None,
                  last_posted: DialogShape | None) -> dict | None:
    """What desktop main's ``postedScreen`` (agent-list.ts) posts for ``screen``, whose dialog has the shape ``shape``
    (``_shape``), given the shape of the dialog the session last posted in this launch, or None when it posted none
    (``last_posted``): a permission dialog whatever the row says; an unreadable one while the row waits for something
    other than a panel, or while the row doesn't wait for a panel and the last posted dialog had the same shape
    (``same_dialog_shape``), so a redraw of a dialog already on screen keeps posting while the row lags, and another
    screen that reads unreadable there, such as a panel after the dialog, does not; and null otherwise."""
    if screen is None:
        return None
    if screen["dialog"] == "permission":
        return screen
    waiting = row is not None and row["status"] == "waiting"
    panel = waiting and row["waiting_for"] == PANEL_WAITING_FOR
    redraw = last_posted is not None and shape is not None and same_dialog_shape(last_posted, shape)
    if panel or not (waiting or redraw):
        return None
    return screen


def _poll_step(script: Script, cell: ScreensCell, seconds: float) -> Step:
    async def step(run: Run) -> None:
        sessions = []
        if seconds not in script.unposted:
            session = {"session_id": SESSION, "launch_seq": run.seq, "pid": PID,
                       "spawned_at": run.spawned_at.isoformat(), "row": _row(script, cell, seconds)}
            # A read that timed out leaves the key out, so the sidecar keeps the last reading.
            if run.screens and seconds not in script.screen_misses:
                shape = _shape(script, seconds)
                posted = posted_screen(session["row"], _screen(script, seconds), shape=shape,
                                       last_posted=run.last_posted.get(run.seq))
                session["screen"] = posted
                if screen_agent_supported() and _lost(script, seconds):
                    session["screen_lost"] = True
                run.last_posted[run.seq] = None if posted is None else shape
            sessions.append(session)
        for other, seq in run.other_seqs.items():
            session = {"session_id": other, "launch_seq": seq, "pid": PID, "spawned_at": START.isoformat(),
                       "row": {"status": "busy", "waiting_for": None}}
            if run.screens:
                session["screen"] = None
            sessions.append(session)
        answer = await run.client.post(AGENT_VIEW_PATH, headers=BEARER, json={
            "polled_at": at(seconds).isoformat(), "sessions": sessions,
        })
        assert answer.status_code == 200, answer.text
    return step


def _request(spec: PromptSpec, **fields) -> Step:
    """The dialog's own hook: a PermissionRequest, or an elicitation's Elicitation."""
    def step(run: Run) -> None:
        if spec.elicitation:
            server, message = spec.elicitation
            run.hook(run_seconds(run), "Elicitation", mcp_server_name=server, message=message,
                     requested_schema={"type": "object", "properties": {"target": {"type": "string"}}}, **fields)
        else:
            run.hook(run_seconds(run), "PermissionRequest", **permission_fields(spec), **fields)
    return step


def run_seconds(run: Run) -> float:
    return _seconds(run.now)


def _reminder(spec: PromptSpec | None, **fields) -> Step:
    """Claude Code's reminder of the dialog on screen, which names no tool."""
    elicits = spec is not None and spec.elicitation is not None
    return lambda run: run.hook(
        run_seconds(run), "Notification", message="Claude Code needs your input" if elicits else
        "Claude needs your permission", notification_type="elicitation_dialog" if elicits else "permission_prompt",
        **fields,
    )


def _reported(spec: PromptSpec, use_id: str, **fields) -> Step:
    return lambda run: run.hook(run_seconds(run), "PostToolUse", tool_name=spec.tool_name, tool_use_id=use_id,
                                tool_input=spec.tool_input, tool_response={"stdout": ""}, **fields)


def _turn(script: Script, *, stop: float) -> None:
    script.at(1, lambda run: run.hook(1, "SessionStart", prompt_id=None, source="startup"))
    script.at(2, lambda run: run.hook(2, "UserPromptSubmit", prompt="Ship the release notes"))
    script.at(stop, lambda run: run.hook(stop, "Stop", last_assistant_message="Done"))
    script.turns.append((2, stop))


def _polls(script: Script, *, until: float, skip: tuple[float, ...] = ()) -> None:
    seconds = POLL_EVERY
    while seconds <= until:
        if seconds not in skip:
            script.polls.append(seconds)
        seconds += POLL_EVERY


def _dialog(script: Script, *, key: str, spec: PromptSpec, delivery: Delivery, opens: float, answered: float,
            use_id: str, wants_card: bool = True, agent: dict | None = None, hook_at: float | None = None,
            exits: bool = False, runs_until: float | None = None, never_reports: bool = False,
            denied: bool = False, reminder_after: float = REMINDER_AFTER, reminder_names_agent: bool = True,
            call_written_at: float | None = None) -> None:
    """A dialog for ``spec`` that opens at ``opens`` and that the person answers in the Terminal at ``answered``:
    the model's call in the session file, the hook and the reminder as ``delivery`` lets them through, and the
    tool's result and report after the answer, or once the tool ran until ``runs_until``. With ``exits``, the process
    exits at ``answered`` instead, and no result or report follows. With ``never_reports``, the tool runs for good
    (a dev server or a watch), so no result or report follows either. With ``denied``, the person answers No, so
    Claude Code writes the call's rejection at once (``Transcript.rejected_in_terminal``) and the tool never runs or
    reports. Without ``reminder_names_agent``, the reminder
    names no agent though the dialog is ``agent``'s, as Claude Code 2.1.355 sends it. With ``call_written_at``, the
    call's line, which keeps its own time stamp, reaches the session file only then."""
    agent = agent or {}
    script.show(key=key, spec=spec, shows_from=opens, shows_until=answered, wants_card=wants_card,
                answered_by="exit" if exits else "tab", subagent="agent_id" in agent, agent=agent.get("agent_type"))

    def calls(run: Run) -> Transcript:
        # A subagent's call and its result go to the subagent's own file, not the writer's.
        return run.transcript.subagent(agent["agent_id"]) if "agent_id" in agent else run.transcript

    call_at = (hook_at if hook_at is not None else opens) - HOOK_AFTER
    script.at(call_at if call_written_at is None else call_written_at,
              lambda run: calls(run).call(call_at, use_id=use_id, spec=spec))
    if delivery == "hook":
        script.at(call_at + HOOK_AFTER, _request(spec, **agent))
    if delivery in ("hook", "reminder") and opens + reminder_after < answered:
        script.at(opens + reminder_after, _reminder(spec, **(agent if reminder_names_agent else {})))
    if exits:
        script.at(answered, exit_process)
        return
    if denied:
        script.at(answered + 0.05, lambda run: calls(run).rejected_in_terminal(answered + 0.05, use_id=use_id))
        return
    if never_reports:
        return
    ran = answered if runs_until is None else runs_until
    script.at(ran + 0.4, lambda run: calls(run).result(
        ran + 0.4, use_id=use_id, source=None if spec.elicitation else "user_temporary"))
    script.at(ran + 0.5, _reported(spec, use_id, **agent))


def _beside(script: Script, beside: Beside) -> None:
    """Open what else the session holds before the dialog at 6, as its own path opens it."""
    if beside == "nothing":
        return
    if beside in ("reported_allow", "sent_deny"):
        spec = EARLIER_ALLOW if beside == "reported_allow" else EARLIER_DENY
        script.at(2.9, lambda run: run.transcript.call(2.9, use_id="toolu_earlier", spec=spec))
        script.at(3, lambda run: run.hook(3, "PermissionRequest", **permission_fields(spec)))
        if beside == "reported_allow":
            script.at(3.5, lambda run: run.answer(summary="Bash", body={"decision": "allow_once"}))
            script.at(3.6, lambda run: run.transcript.decision(3.6, use_id="toolu_earlier", decision="allow"))
            script.at(4, _reported(spec, "toolu_earlier"))
            # Claude Code writes the result once the PostToolUse hook returns, and no hook reads it again until the
            # next one comes.
            script.at(4.1, lambda run: run.transcript.result(4.1, use_id="toolu_earlier", source="hook"))
        else:
            script.at(3.5, lambda run: run.answer(summary="Bash", body={"decision": "deny", "note": "Not that"}))
            script.at(3.6, lambda run: run.transcript.decision(3.6, use_id="toolu_earlier", decision="deny"))
            script.at(3.61, lambda run: run.transcript.result(3.61, use_id="toolu_earlier", source="hook",
                                                              rejected=True))
        return
    script.at(3, lambda run: _open_beside(run, beside, seconds=3))


def _open_beside(run: Run, beside: Beside, *, seconds: float, linear_hook: bool = False) -> None:
    broker = get_ask_broker(db_uri=run.db_uri)
    common = {"session_id": SESSION, "work_item_id": "item", "harness": "claude_code", "opened_at": at(seconds)}
    if beside == "sign_off":
        broker.open(ask=Ask(ask_id="sign-off", kind="sign_off", summary="Build is done", answerable_in=["inbox"],
                            **common), user_id="owner", project_id="project", source="mcp", launch_seq=run.seq)
        return
    if beside == "repository_add":
        broker.open(ask=Ask(
            ask_id="repository-add", kind="repository_add", summary="Add example/web to this work item",
            repository_add=RepositoryAddRequest(resource_id="r-web", name="web", repo="example/web",
                                                reason="The page this changes lives there."),
            answerable_in=["inbox"], expiry_effect="no_answer", **common,
        ), user_id="owner", project_id="project", source="mcp", launch_seq=run.seq)
        return
    assert beside == "linear_call"
    ask = Ask(ask_id="linear", kind="reaches_people", summary=LINEAR_SUMMARY, answerable_in=["inbox", "tab"],
              grant=Grant(type="mcp_tool", tool_name="mcp__cowork__linear_issue_update"),
              linear_write=LinearUpdateCard(team="ENG", issue="ENG-12", changes=[
                  LinearTextChange(label="status", before="Todo", after="Done")]), **common)
    broker.open(ask=ask, user_id="owner", project_id="project", source="mcp",
                tool_name="mcp__cowork__linear_issue_update", launch_seq=run.seq)
    # A card its hook opened waits for the tab's own prompt until a tool call takes it over.
    _bind_linear(run, hooked=linear_hook)


def _bind_linear(run: Run, *, hooked: bool) -> None:
    with write_transaction(db_uri=run.db_uri) as db:
        db.get(AskRow, "linear").linear_binding = LinearBinding(
            fingerprint="request", connection="tracker", team="ENG", launch=1, hook=True,
            call_id=None if hooked else "call-1", priority=2,
        ).model_dump(mode="json")


def script_for(cell: ScreensCell) -> Script:
    """The cell's steps, dialogs and polls."""
    script = Script()
    spec = PROMPTS[cell.prompt]
    if cell.scenario == "one_prompt":
        _turn(script, stop=44)
        _beside(script, cell.beside)
        script.measure_from = 5.9
        _dialog(script, key="prompt", spec=spec, delivery=cell.delivery, opens=6, answered=33, use_id="toolu_prompt")
        _polls(script, until=50)
    elif cell.scenario == "screen_fails_once":
        _turn(script, stop=44)
        script.measure_from = 5.9
        _dialog(script, key="prompt", spec=spec, delivery=cell.delivery, opens=6, answered=33, use_id="toolu_prompt")
        script.screen_misses = {20.0}
        _polls(script, until=50)
    elif cell.scenario == "allow_held":
        # The Inbox allows the prompt at 8, and another PermissionRequest hook of the user's holds it on screen until
        # 30, when Claude Code 2.1.348 applies the allow and the tool runs. The reminder at 12 comes after the allow.
        # Claude Code 2.1.350 and later apply the first answer at once, so the tab launches 2.1.348.
        script.harness_version = HOLDING_VERSION
        _turn(script, stop=45)
        script.measure_from = 5.9
        script.show(key="prompt", spec=spec, shows_from=6, shows_until=30, answered_by="inbox")
        script.at(5.95, lambda run: run.transcript.call(5.95, use_id="toolu_prompt", spec=spec))
        script.at(6, _request(spec))
        script.at(8, lambda run: run.answer(summary=spec.tool_name, body={"decision": "allow_once"}))
        script.at(12, _reminder(spec))
        script.at(30, lambda run: run.transcript.decision(30, use_id="toolu_prompt", decision="allow"))
        script.at(30.5, _reported(spec, "toolu_prompt"))
        script.at(30.6, lambda run: run.transcript.result(30.6, use_id="toolu_prompt", source="hook"))
        _polls(script, until=50)
    elif cell.scenario in ("deny_new_dialog", "deny_reminder_races"):
        # No session file reaches the sidecar, so nothing settles the Inbox's deny with a note. The deny of the Bash
        # prompt that opened at 3 is sent at 4, and the agent goes on to a connector's write whose hook is dropped and
        # whose reminder comes at 12; or the deny is sent at 8.6, and the reminder of the same dialog, which fired
        # 0.4 s later, races it.
        races = cell.scenario == "deny_reminder_races"
        earlier = EARLIER_DENY
        _turn(script, stop=20 if races else 44)
        script.measure_from = 2.9
        denied_at = 8.6 if races else 4
        script.show(key="earlier", spec=earlier, shows_from=3, shows_until=denied_at + 0.05, answered_by="inbox")
        script.at(3, _request(earlier))
        script.at(denied_at, lambda run: run.answer(summary="Bash", body={"decision": "deny", "note": "Not that"}))
        if races:
            script.at(9, _reminder(earlier))
            _polls(script, until=30)
        else:
            script.show(key="prompt", spec=spec, shows_from=6, shows_until=33)
            script.at(12, _reminder(spec))
            script.at(33.5, _reported(spec, "toolu_prompt"))
            _polls(script, until=50)
    elif cell.scenario == "long_turn":
        _turn(script, stop=80)
        script.measure_from = 5.9
        _dialog(script, key="prompt", spec=spec, delivery=cell.delivery, opens=6, answered=70, use_id="toolu_prompt")
        _polls(script, until=90)
    elif cell.scenario == "two_prompts":
        # The first prompt's hook arrives, the Inbox allows it at 8 and its tool reports at 9. The second, a
        # connector's write, opens at 12 and its hook is dropped.
        _turn(script, stop=48)
        first = PROMPTS["bash"]
        script.measure_from = 5.9
        script.show(key="first", spec=first, shows_from=6, shows_until=8.1, answered_by="inbox")
        script.at(5.95, lambda run: run.transcript.call(5.95, use_id="toolu_first", spec=first))
        script.at(6, _request(first))
        script.at(8, lambda run: run.answer(summary=first.tool_name, body={"decision": "allow_once"}))
        script.at(8.1, lambda run: run.transcript.decision(8.1, use_id="toolu_first", decision="allow"))
        script.at(9, _reported(first, "toolu_first"))
        script.at(9.1, lambda run: run.transcript.result(9.1, use_id="toolu_first", source="hook"))
        _dialog(script, key="second", spec=spec, delivery=cell.delivery, opens=12, answered=38,
                use_id="toolu_second")
        _polls(script, until=55)
    elif cell.scenario == "sidecar_restart":
        # The sidecar stops at 13 and starts again at 17, so desktop main's poll at 15 reaches none.
        _turn(script, stop=50)
        script.measure_from = 5.9
        _dialog(script, key="prompt", spec=spec, delivery=cell.delivery, opens=6, answered=40, use_id="toolu_prompt")
        script.at(17, restart_sidecar)
        _polls(script, until=55, skip=(15.0,))
    elif cell.scenario == "subagent_beside":
        # The writer's Bash prompt opens at 6 with its hook. A subagent's Edit asks at 9, and Claude Code keeps its
        # dialog behind the writer's until the Terminal answers the writer's at 20.
        _turn(script, stop=45)
        writer = PROMPTS["bash"]
        script.measure_from = 5.9
        _dialog(script, key="writer", spec=writer, delivery="hook", opens=6, answered=20, use_id="toolu_writer")
        _dialog(script, key="subagent", spec=spec, delivery=cell.delivery, opens=20, answered=33,
                use_id="toolu_subagent", agent=SUBAGENT, hook_at=9)
        _polls(script, until=55)
    elif cell.scenario == "linear_prompt":
        # A Linear write's hook opened its card at 6, which waits for the tab's prompt until the call takes it over
        # at 33, when the Terminal lets the call through.
        _turn(script, stop=60)
        script.measure_from = 5.9
        script.show(key="linear", spec=None, shows_from=6, shows_until=33, names=(LINEAR_SUMMARY,),
                    label=LINEAR_LABEL)
        script.at(6, lambda run: _open_beside(run, "linear_call", seconds=6, linear_hook=True))
        if cell.delivery == "reminder":
            script.at(12, _reminder(None))
        script.at(33, lambda run: _bind_linear(run, hooked=False))
        _polls(script, until=50)
    elif cell.scenario in ("answered_unseen", "answered_seen_once"):
        # The person answers in the Terminal at 13, before any reminder: no poll sees the dialog, or only the one
        # at 10.
        opens = 11 if cell.scenario == "answered_unseen" else 8
        _turn(script, stop=20)
        script.measure_from = opens - 0.1
        _dialog(script, key="prompt", spec=spec, delivery="dropped", opens=opens, answered=13, use_id="toolu_prompt",
                wants_card=False)
        _polls(script, until=30)
    elif cell.scenario == "trust_prompt":
        # Claude Code waits on its folder-trust prompt: no hook, no row, and a dialog desktop main can't read.
        script.listed = False
        script.show(key="trust", spec=None, shows_from=11, shows_until=60, wants_card=False, names=(),
                    dialog="unreadable")
        script.polls = [12.0, 17.0, 22.0, 27.0]
    elif cell.scenario == "effort_nudge":
        # The turn ends, and Claude Code's effort nudge shows below the prompt, which blocks nothing.
        _turn(script, stop=8)
        _polls(script, until=30)
    elif cell.scenario == "user_panel":
        # The person opened a panel such as /model over an idle agent; desktop main posts no dialog for it.
        script.at(1, lambda run: run.hook(1, "SessionStart", prompt_id=None, source="startup"))
        _polls(script, until=30)
    else:
        _opener_sides(script, cell, spec)
    for seconds in script.polls:
        script.at(seconds, _poll_step(script, cell, seconds))
    return script


def _opener_sides(script: Script, cell: ScreensCell, spec: PromptSpec) -> None:
    """The scenarios that reach the screen's opener from more sides."""
    if cell.scenario == "deny_held":
        # allow_held's deny: the Inbox denies with a note at 8, and another PermissionRequest hook of the user's holds
        # the prompt on screen until 30, when Claude Code 2.1.348 applies the deny and writes it to the session file.
        script.harness_version = HOLDING_VERSION
        _turn(script, stop=45)
        script.measure_from = 5.9
        script.show(key="prompt", spec=spec, shows_from=6, shows_until=30, answered_by="inbox")
        script.at(5.95, lambda run: run.transcript.call(5.95, use_id="toolu_prompt", spec=spec))
        script.at(6, _request(spec))
        script.at(8, lambda run: run.answer(body={"decision": "deny", "note": "Not that"}))
        script.at(12, _reminder(spec))
        script.at(30, lambda run: run.transcript.decision(30, use_id="toolu_prompt", decision="deny"))
        script.at(30.1, lambda run: run.transcript.result(30.1, use_id="toolu_prompt", source="hook", rejected=True))
        _polls(script, until=50)
    elif cell.scenario in ("screen_fails_twice", "screen_flicker", "label_changes"):
        # The dialog shows from 6 to 43. The polls at 20 and 25 read no dialog (two failed reads in a row), an
        # unreadable one (a redraw or a resize), or the label a narrow window cuts.
        _turn(script, stop=50)
        script.measure_from = 5.9
        _dialog(script, key="prompt", spec=spec, delivery=cell.delivery, opens=6, answered=43, use_id="toolu_prompt")
        if cell.scenario == "screen_fails_twice":
            script.screen_misses = {20.0, 25.0}
        else:
            reread = ("unreadable", None) if cell.scenario == "screen_flicker" else ("permission", CUT_LABEL)
            script.rereads = {20.0: reread, 25.0: reread}
        _polls(script, until=60)
    elif cell.scenario in ("late_hook", "late_reminder"):
        # The dialog opens at 9.9, just before the poll at 10, and its hook reaches the sidecar only at 16, after the
        # screen's second poll. For late_hook, ``delivery`` says how: dropped, its shim started at 9.9 and the relay
        # was slow; reminder, the same with the reminder at 15.9 before it; hook, the shim itself started only at 16.
        # late_reminder sends only the reminder, at 15.9.
        _turn(script, stop=44)
        script.measure_from = 9.8
        reminds = cell.delivery == "reminder"
        _dialog(script, key="prompt", spec=spec, delivery="reminder" if reminds else "dropped", opens=9.9, answered=33,
                use_id="toolu_prompt")
        if cell.scenario == "late_hook":
            script.at(16, _request(spec, started=16 if cell.delivery == "hook" else 9.9))
        _polls(script, until=50)
    elif cell.scenario == "writer_behind_subagent":
        # subagent_beside reversed: a subagent's Edit asks at 9 with its hook, and Claude Code keeps its dialog behind
        # the writer's Bash dialog, which opened at 6 with its hook dropped, until the Terminal answers the writer's
        # at 20.
        _turn(script, stop=45)
        script.measure_from = 5.9
        _dialog(script, key="writer", spec=spec, delivery=cell.delivery, opens=6, answered=20, use_id="toolu_writer")
        _dialog(script, key="subagent", spec=PROMPTS["edit"], delivery="hook", opens=20, answered=33,
                use_id="toolu_subagent", agent=SUBAGENT, hook_at=9)
        _polls(script, until=55)
    elif cell.scenario == "two_sessions":
        # A second tab runs a busy turn beside the first, with no dialog on its screen, in the same polls.
        _turn(script, stop=44)
        script.others = (OTHER_SESSION,)
        script.measure_from = 5.9
        _dialog(script, key="prompt", spec=spec, delivery=cell.delivery, opens=6, answered=33, use_id="toolu_prompt")
        _polls(script, until=50)
    elif cell.scenario == "process_exits":
        # The process exits at 28 while its dialog still shows, and desktop main stops posting its session.
        script.at(1, lambda run: run.hook(1, "SessionStart", prompt_id=None, source="startup"))
        script.at(2, lambda run: run.hook(2, "UserPromptSubmit", prompt="Ship the release notes"))
        script.turns.append((2, 28))
        script.measure_from = 5.9
        _dialog(script, key="prompt", spec=spec, delivery=cell.delivery, opens=6, answered=28, use_id="toolu_prompt",
                exits=True)
        _polls(script, until=50)
        script.unposted = {seconds for seconds in script.polls if seconds > 28}
    elif cell.scenario == "relaunch_carryover":
        # The first launch's dialog shows from 6 until its process exits at 27, so its last poll, at 25, reads it.
        # The tab launches again at 28, resumes, and its first poll, at 30, reads the same kind of dialog, which
        # opened at 29.8 and the Terminal answers at 48.
        script.at(1, lambda run: run.hook(1, "SessionStart", prompt_id=None, source="startup"))
        script.at(2, lambda run: run.hook(2, "UserPromptSubmit", prompt="Ship the release notes"))
        script.measure_from = 5.9
        _dialog(script, key="first", spec=spec, delivery=cell.delivery, opens=6, answered=27, use_id="toolu_first",
                exits=True)
        script.at(28, relaunch)
        script.at(28.5, lambda run: run.hook(28.5, "SessionStart", prompt_id=None, source="resume"))
        script.at(28.6, lambda run: run.hook(28.6, "UserPromptSubmit", prompt_id="p2", prompt="Go on"))
        _dialog(script, key="second", spec=spec, delivery=cell.delivery, opens=29.8, answered=48,
                use_id="toolu_second", agent={"prompt_id": "p2"})
        script.at(55, lambda run: run.hook(55, "Stop", prompt_id="p2", last_assistant_message="Done"))
        script.turns.extend([(2, 27), (28.6, 55)])
        _polls(script, until=60)
    elif cell.scenario in ("panel_unreadable", "nudge_unreadable"):
        # A panel such as /model or a resume list over an idle agent, or Claude Code's effort nudge after the turn,
        # that desktop main reads as an unreadable dialog from 8 or 9 until 40. With ``delivery`` hook, the session's
        # hooks arrive; with dropped, none does, and the list follows the turn.
        hooked = cell.delivery == "hook"
        if cell.scenario == "nudge_unreadable":
            if hooked:
                _turn(script, stop=8)
            else:
                script.turns.append((2, 8))
        elif hooked:
            script.at(1, lambda run: run.hook(1, "SessionStart", prompt_id=None, source="startup"))
        opens = 9 if cell.scenario == "nudge_unreadable" else 8
        script.show(key="panel", spec=None, shows_from=opens, shows_until=40, wants_card=False, names=(),
                    dialog="unreadable")
        _polls(script, until=50)
    elif cell.scenario == "trust_listed":
        # Claude Code waits on its folder-trust prompt with no hook, while the list shows the process idle or busy.
        script.show(key="trust", spec=None, shows_from=11, shows_until=60, wants_card=False, names=(),
                    dialog="unreadable")
        script.polls = [12.0, 17.0, 22.0, 27.0, 32.0, 37.0, 42.0]
    else:
        _held_screen(script, cell, spec)


def _held_screen(script: Script, cell: ScreensCell, spec: PromptSpec) -> None:
    """The scenarios where the held screen could keep a card too long, read null as no dialog, or meet a hook for
    another dialog."""
    scenario, delivery = cell.scenario, cell.delivery
    bash = PROMPTS["bash"]
    script.measure_from = 5.9
    if scenario in ("mirror_lost", "timeout_every_poll", "timeout_after_reads"):
        # The Bash dialog shows from 6. With mirror_lost, desktop main reads it at 10 and 15, and then the mirror drops
        # for good, so every later poll posts null while the dialog shows until 40. With timeout_every_poll, every
        # screen read times out and leaves the key out, while the dialog shows until 33. With timeout_after_reads,
        # desktop main reads the dialog at 10 and 15, the Terminal answers it at 18, and every read from 20 on times
        # out while the row works and then idles.
        _turn(script, stop=30 if scenario == "timeout_after_reads" else 50)
        answered = {"mirror_lost": 40, "timeout_every_poll": 33, "timeout_after_reads": 18}[scenario]
        _dialog(script, key="prompt", spec=bash, delivery=delivery, opens=6, answered=answered, use_id="toolu_prompt")
        _polls(script, until=55)
        if scenario == "mirror_lost":
            script.screen_lost_from = 20.0
        elif scenario == "timeout_every_poll":
            script.screen_misses = set(script.polls)
        else:
            script.screen_misses = {seconds for seconds in script.polls if seconds >= 20}
    elif scenario in ("same_tool_twice", "same_tool_twice_on_poll"):
        # Two Bash dialogs, A then B, with the turn busy between them: A shows from 6 to 19 and B from 23 to 40, so the
        # poll at 20 reads no dialog; or A until 20 and B from 20.3, a 0.3 s gap the poll at 20 lands on.
        _turn(script, stop=50)
        a_until, b_from = (19, 23) if scenario == "same_tool_twice" else (20, 20.3)
        _dialog(script, key="a", spec=bash, delivery=delivery, opens=6, answered=a_until, use_id="toolu_a")
        _dialog(script, key="b", spec=BASH_AGAIN, delivery=delivery, opens=b_from, answered=40, use_id="toolu_b")
        _polls(script, until=55)
    elif scenario in ("titles_alike", "titles_alike_full", "titles_both_cut"):
        # Linear's Create issue dialog shows from 6 to 20, then its Create issue comment dialog from 20.3 to 40. The
        # window cuts the comment's label to "Linear — Create issue…" (titles_alike), draws both in full
        # (titles_alike_full), or cuts both to "Linear — Create…" (titles_both_cut, from 6 to 21 and 21.3 to 40).
        _turn(script, stop=50)
        first, second, gap = {
            "titles_alike": (LINEAR_ISSUE, LINEAR_COMMENT_CUT, (20, 20.3)),
            "titles_alike_full": (LINEAR_ISSUE, LINEAR_COMMENT, (20, 20.3)),
            "titles_both_cut": (LINEAR_ISSUE_CUT_SHORT, LINEAR_COMMENT_CUT_SHORT, (21, 21.3)),
        }[scenario]
        _dialog(script, key="issue", spec=first, delivery=delivery, opens=6, answered=gap[0], use_id="toolu_issue")
        _dialog(script, key="comment", spec=second, delivery=delivery, opens=gap[1], answered=40,
                use_id="toolu_comment")
        _polls(script, until=55)
    elif scenario in ("queued_after_screen", "queued_reads_fail"):
        # The writer's Bash dialog shows from 6 to 30 with its hook dropped (or only its reminder), so the screen opens
        # its card at 15. A subagent's request for ``prompt`` (Edit, or Bash) arrives at 17, and Claude Code queues
        # its dialog behind the writer's until 30 and shows it until 42. With queued_reads_fail, the screen reads at 20
        # and 25 fail, so the sidecar keeps a reading older than the subagent's ask.
        _turn(script, stop=50)
        subagent = PROMPTS["edit"] if cell.prompt == "edit" else BASH_AGAIN
        _dialog(script, key="writer", spec=bash, delivery=delivery, opens=6, answered=30, use_id="toolu_writer")
        _dialog(script, key="subagent", spec=subagent, delivery="hook", opens=30, answered=42,
                use_id="toolu_subagent", agent=SUBAGENT, hook_at=17)
        _polls(script, until=55)
        if scenario == "queued_reads_fail":
            script.screen_misses = {20.0, 25.0}
    elif scenario in ("allow_then_same_tool", "deny_then_same_tool"):
        # Claude Code 2.1.355 applies the Inbox's answer at once: the Inbox allows (or denies) a hooked Bash prompt at
        # 8, and the parallel call's Bash dialog opens at 8.1 and shows until 33, with its hook as ``delivery`` lets
        # it through, so the screen reads Bash throughout with no clear read between. An allowed tool runs long and
        # reports at 45.
        _then_same_tool(script, delivery=delivery, allows=scenario == "allow_then_same_tool")
    elif scenario in ("write_as_edit", "write_as_edit_queued"):
        # A Write over an existing file, which desktop main labels Write, shows from 6 to 33; or, queued,
        # until 20 with a subagent's Edit request hooked at 9 behind it, whose dialog then shows until 33.
        _turn(script, stop=45)
        if scenario == "write_as_edit":
            _dialog(script, key="writer", spec=WRITE_AS_EDIT, delivery=delivery, opens=6, answered=33,
                    use_id="toolu_writer")
        else:
            _dialog(script, key="writer", spec=WRITE_AS_EDIT, delivery=delivery, opens=6, answered=20,
                    use_id="toolu_writer")
            _dialog(script, key="subagent", spec=PROMPTS["edit"], delivery="hook", opens=20, answered=33,
                    use_id="toolu_subagent", agent=SUBAGENT, hook_at=9)
        _polls(script, until=55)
    elif scenario in ("form_after_permission", "permission_after_form"):
        # A Bash dialog and an MCP server's form back to back, from 6 to 20 and from 20.3 to 40, in either order, with
        # hooks as ``delivery`` lets them through.
        _turn(script, stop=50)
        elicit = PROMPTS["elicitation"]
        first, second = (bash, elicit) if scenario == "form_after_permission" else (elicit, bash)
        _dialog(script, key="first", spec=first, delivery=delivery, opens=6, answered=20, use_id="toolu_first")
        _dialog(script, key="second", spec=second, delivery=delivery, opens=20.3, answered=40, use_id="toolu_second")
        _polls(script, until=55)
    elif scenario == "permission_then_panel":
        # A Bash dialog shows from 6 until the Terminal answers it at 33, the turn ends at 34, and a panel (the effort
        # nudge, or one the person opens) shows from 34.5 to 70 over the idle agent. The panel blocks no turn.
        _turn(script, stop=34)
        _dialog(script, key="prompt", spec=bash, delivery=delivery, opens=6, answered=33, use_id="toolu_prompt")
        script.show(key="panel", spec=None, shows_from=34.5, shows_until=70, wants_card=False, names=(),
                    dialog="unreadable")
        script.blocks_nothing = {"panel"}
        _polls(script, until=75)
    elif scenario == "late_earlier_hook":
        # An earlier Bash dialog shows from 3 until the Terminal answers it at 4.5, and its PermissionRequest's relay
        # is slow: it lands at 16, from a shim that started at 3. The writer's next Bash dialog shows from 6 to 33 with
        # its hook dropped (or only its reminder).
        _turn(script, stop=44)
        script.measure_from = 2.9
        earlier = EARLIER_ALLOW
        # No poll sees the earlier dialog and no hook reaches the sidecar while it shows, so no card may open for it.
        script.show(key="earlier", spec=earlier, shows_from=3, shows_until=4.5, wants_card=False)
        script.at(2.95, lambda run: run.transcript.call(2.95, use_id="toolu_earlier", spec=earlier))
        script.at(4.9, lambda run: run.transcript.result(4.9, use_id="toolu_earlier", source="user_temporary"))
        script.at(16, _request(earlier, started=3))
        _dialog(script, key="prompt", spec=bash, delivery=delivery, opens=6, answered=33, use_id="toolu_prompt")
        _polls(script, until=50)
    else:
        _unknown_screen(script, cell)


#: A Read a subagent runs beside the writer's dialog.
SUBAGENT_READ = PromptSpec(tool_name="Read", label="Read", tool_input={"file_path": "/probe/notes.md"},
                           suggestions=[])


def _unknown_screen(script: Script, cell: ScreensCell) -> None:
    """The scenarios where a screen that holds no dialog, or counts as unknown, meets another agent's tool, a new
    dialog, a long tool, an Esc, or another connector's request."""
    scenario, delivery = cell.scenario, cell.delivery
    bash = PROMPTS["bash"]
    script.measure_from = 5.9
    if scenario == "mirror_lost_beside":
        # mirror_lost: the Bash dialog shows from 6 to 40, desktop main reads it at 10 and 15, and the mirror drops for
        # good from 20. A subagent running beside the writer reports a Read at 27.
        _turn(script, stop=50)
        _dialog(script, key="prompt", spec=bash, delivery=delivery, opens=6, answered=40, use_id="toolu_prompt")
        script.at(27, _reported(SUBAGENT_READ, "toolu_read", **SUBAGENT))
        _polls(script, until=55)
        script.screen_lost_from = 20.0
    elif scenario == "unknown_then_new":
        # A Bash dialog shows from 6 until the Terminal answers it at 20, and an Edit dialog from 22 to 60. The screen
        # reads at 20, 25 and 30 time out, so the screen counts as unknown while the Edit dialog opens.
        _turn(script, stop=65)
        _dialog(script, key="a", spec=bash, delivery=delivery, opens=6, answered=20, use_id="toolu_a")
        _dialog(script, key="b", spec=PROMPTS["edit"], delivery=delivery, opens=22, answered=60, use_id="toolu_b")
        _polls(script, until=75)
        script.screen_misses = {20.0, 25.0, 30.0}
    elif scenario == "long_tool":
        # The Terminal answers the Bash dialog at 33, and the command runs until 120 before it reports. The turn ends
        # at 125.
        _turn(script, stop=125)
        _dialog(script, key="prompt", spec=bash, delivery=delivery, opens=6, answered=33, use_id="toolu_prompt",
                runs_until=120)
        _polls(script, until=130)
    elif scenario == "esc_interrupt":
        # The person rejects the Bash dialog with Esc at 33. Claude Code writes no result, reports no tool and sends
        # no Stop; it fires its Interrupt for the rejected tool (claude_2_1_351), and the turn ends.
        script.at(1, lambda run: run.hook(1, "SessionStart", prompt_id=None, source="startup"))
        script.at(2, lambda run: run.hook(2, "UserPromptSubmit", prompt="Ship the release notes"))
        script.turns.append((2, 33))
        script.show(key="prompt", spec=bash, shows_from=6, shows_until=33)
        script.at(5.95, lambda run: run.transcript.call(5.95, use_id="toolu_prompt", spec=bash))
        if delivery == "hook":
            script.at(6, _request(bash))
        if delivery in ("hook", "reminder"):
            script.at(6 + REMINDER_AFTER, _reminder(bash))
        script.at(33.05, lambda run: run.hook(33.05, "Interrupt", reason="permission_denied", source="user"))
        _polls(script, until=60)
    elif scenario == "connector_queued":
        # queued_after_screen with two connectors: the writer's Claude Docs create dialog shows from 6 to 30 with its
        # hook dropped (or only its reminder), and a subagent's Linear create_issue request arrives at 17, queued
        # behind it until 30 and shown until 42.
        _turn(script, stop=50)
        _dialog(script, key="writer", spec=PROMPTS["connector_write"], delivery=delivery, opens=6, answered=30,
                use_id="toolu_writer")
        _dialog(script, key="subagent", spec=LINEAR_ISSUE, delivery="hook", opens=30, answered=42,
                use_id="toolu_subagent", agent=SUBAGENT, hook_at=17)
        _polls(script, until=55)
    else:
        _spanning_dialogs(script, cell)


def _then_same_tool(script: Script, *, delivery: Delivery, allows: bool) -> None:
    """allow_then_same_tool's sequence: the Inbox allows (or denies) a hooked Bash prompt at 8, and the parallel call's
    Bash dialog shows from 8.1 to 33; an allowed tool reports at 45."""
    bash = PROMPTS["bash"]
    _turn(script, stop=50)
    script.show(key="first", spec=bash, shows_from=6, shows_until=8.1, answered_by="inbox")
    script.at(5.95, lambda run: run.transcript.call(5.95, use_id="toolu_first", spec=bash))
    script.at(6, _request(bash))
    body = {"decision": "allow_once"} if allows else {"decision": "deny", "note": "Not that"}
    script.at(8, lambda run: run.answer(summary="Bash", body=body))
    _dialog(script, key="second", spec=BASH_AGAIN, delivery=delivery, opens=8.1, answered=33, use_id="toolu_second")
    if allows:
        script.at(45, _reported(bash, "toolu_first"))
    _polls(script, until=55)


def _spanning_dialogs(script: Script, cell: ScreensCell) -> None:
    """The scenarios where a held or unknown screen spans two dialogs, a dialog long outlasts a lost screen, or a
    sequence of ``_held_screen`` meets failed reads or 2.1.348."""
    scenario, delivery = cell.scenario, cell.delivery
    bash = PROMPTS["bash"]
    script.measure_from = 5.9
    if scenario in ("two_tools_reads_time_out", "same_tool_twice_reads_time_out", "two_tools_mirror_lost"):
        # Bash dialog A shows from 6 to 19 and dialog B, an Edit (or another Bash), from 23 to 40. Every screen read
        # times out and leaves the key out, or (two_tools_mirror_lost) the mirror drops for good from 12, so every
        # later poll posts null.
        _turn(script, stop=50)
        second = BASH_AGAIN if scenario == "same_tool_twice_reads_time_out" else PROMPTS["edit"]
        _dialog(script, key="a", spec=bash, delivery=delivery, opens=6, answered=19, use_id="toolu_a")
        _dialog(script, key="b", spec=second, delivery=delivery, opens=23, answered=40, use_id="toolu_b")
        _polls(script, until=55)
        if scenario == "two_tools_mirror_lost":
            script.screen_lost_from = 12.0
        else:
            script.screen_misses = set(script.polls)
    elif scenario in ("mirror_lost_long", "timeout_long"):
        # The dialog (Bash, or Edit with mirror_lost_long) shows from 6 until the Terminal answers it at 90, long after
        # the screen was lost. With mirror_lost_long, desktop main reads it at 10 and 15 and the mirror drops for good
        # from 20; with timeout_long, every screen read times out.
        _turn(script, stop=100)
        spec = PROMPTS["edit"] if cell.prompt == "edit" else bash
        _dialog(script, key="prompt", spec=spec, delivery=delivery, opens=6, answered=90, use_id="toolu_prompt")
        _polls(script, until=105)
        if scenario == "mirror_lost_long":
            script.screen_lost_from = 20.0
        else:
            script.screen_misses = set(script.polls)
    elif scenario in ("allow_then_same_tool_reads_time_out", "deny_then_same_tool_reads_time_out"):
        # allow_then_same_tool or deny_then_same_tool on 2.1.355, with every screen read from 10 on timed out.
        _then_same_tool(script, delivery=delivery, allows=scenario.startswith("allow"))
        script.screen_misses = {seconds for seconds in script.polls if seconds >= 10}
    elif scenario in ("allow_then_same_tool_held", "deny_then_same_tool_held"):
        # The same on Claude Code 2.1.348, whose hooks hold answers, so the sidecar can't tell that the sent answer
        # no longer holds the dialog on screen.
        script.harness_version = HOLDING_VERSION
        _then_same_tool(script, delivery=delivery, allows=scenario.startswith("allow"))
    elif scenario == "form_after_permission_reads_time_out":
        # form_after_permission with every screen read timed out: a Bash dialog from 6 to 20 and an MCP server's form
        # from 20.3 to 40.
        _turn(script, stop=50)
        _dialog(script, key="first", spec=bash, delivery=delivery, opens=6, answered=20, use_id="toolu_first")
        _dialog(script, key="second", spec=PROMPTS["elicitation"], delivery=delivery, opens=20.3, answered=40,
                use_id="toolu_second")
        _polls(script, until=55)
        script.screen_misses = set(script.polls)
    elif scenario == "late_other_tool_hook":
        # late_earlier_hook with an Edit before the Bash: the earlier Edit dialog shows from 3 until the Terminal
        # answers it at 4.5, and its PermissionRequest lands at 16 from a shim that started at 3. The writer's Bash
        # dialog shows from 6 to 33.
        _turn(script, stop=44)
        script.measure_from = 2.9
        earlier = PROMPTS["edit"]
        script.show(key="earlier", spec=earlier, shows_from=3, shows_until=4.5, wants_card=False)
        script.at(2.95, lambda run: run.transcript.call(2.95, use_id="toolu_earlier", spec=earlier))
        script.at(4.9, lambda run: run.transcript.result(4.9, use_id="toolu_earlier", source="user_temporary"))
        script.at(16, _request(earlier, started=3))
        _dialog(script, key="prompt", spec=bash, delivery=delivery, opens=6, answered=33, use_id="toolu_prompt")
        _polls(script, until=50)
    elif scenario == "connector_queued_cut":
        # connector_queued with the writer's label cut before the connector mark ("Claude Do…").
        _turn(script, stop=50)
        _dialog(script, key="writer", spec=CONNECTOR_WRITE_CUT, delivery=delivery, opens=6, answered=30,
                use_id="toolu_writer")
        _dialog(script, key="subagent", spec=LINEAR_ISSUE, delivery="hook", opens=30, answered=42,
                use_id="toolu_subagent", agent=SUBAGENT, hook_at=17)
        _polls(script, until=55)
    else:
        _second_reminders(script, cell)


def _misses(script: Script, scenario: str, *, once: float) -> None:
    """The failed screen reads a scenario's suffix names: one at ``once`` (``_read_fails``), or every one
    (``_reads_time_out``)."""
    if scenario.endswith("_read_fails"):
        script.screen_misses = {once}
    elif scenario.endswith("_reads_time_out"):
        script.screen_misses = set(script.polls)


def _endless_turn(script: Script) -> None:
    """A turn that starts at 2 and never ends: no Stop comes while the cell runs."""
    script.at(1, lambda run: run.hook(1, "SessionStart", prompt_id=None, source="startup"))
    script.at(2, lambda run: run.hook(2, "UserPromptSubmit", prompt="Ship the release notes"))
    script.turns.append((2, float("inf")))


def _second_reminders(script: Script, cell: ScreensCell) -> None:
    """The scenarios where a second reminder may belong to the same dialog or another agent's, a tool of the same name
    reports beside a lost mirror, a turn never ends, or an Esc follows a lost mirror."""
    scenario, delivery = cell.scenario, cell.delivery
    bash = PROMPTS["bash"]
    script.measure_from = 5.9
    if scenario.startswith("teammate_reminder_beside"):
        # The writer's Bash dialog shows from 6 to 40 with only its reminder, at 12. A teammate's dialog (an Edit, or
        # another Bash) queues behind it: Claude Code 2.1.355 sends its reminder at 22 with no agent_id, draws it from
        # 40.2 to 60, and the teammate's tool reports at 60.5. The screen read at 20 times out
        # (``_read_fails``), or every read does (``_reads_time_out``).
        _turn(script, stop=70)
        other = PROMPTS["edit"] if cell.prompt == "edit" else BASH_AGAIN
        _dialog(script, key="writer", spec=bash, delivery=delivery, opens=6, answered=40, use_id="toolu_writer")
        script.show(key="teammate", spec=other, shows_from=40.2, shows_until=60, subagent=True,
                    agent=TEAMMATE["agent_type"])
        script.at(22, _reminder(other))
        script.at(60.5, _reported(other, "toolu_teammate", **TEAMMATE))
        _polls(script, until=75)
        _misses(script, scenario, once=20.0)
    elif scenario.startswith("repeat_reminder"):
        # One Bash dialog shows from 6 to 40 with only its reminder, which Claude Code sends again at 24 (a remount or
        # a resize redraws the dialog). The screen read at 20 times out, or every read does.
        _turn(script, stop=50)
        _dialog(script, key="prompt", spec=bash, delivery=delivery, opens=6, answered=40, use_id="toolu_prompt")
        script.at(24, _reminder(bash))
        _polls(script, until=55)
        _misses(script, scenario, once=20.0)
    elif scenario in ("mirror_lost_subagent_bash", "mirror_lost_parallel_bash"):
        # mirror_lost_long (Bash from 6 to 90, read at 10 and 15, mirror lost from 20), and a Bash ``ls`` reports at
        # 50 beside the dialog: a subagent's, or the writer's own parallel call.
        _turn(script, stop=100)
        _dialog(script, key="prompt", spec=bash, delivery=delivery, opens=6, answered=90, use_id="toolu_prompt")
        beside = bash.model_copy(update={"tool_input": {"command": "ls"}})
        fields = SUBAGENT if scenario == "mirror_lost_subagent_bash" else {}
        script.at(50, _reported(beside, "toolu_beside", **fields))
        _polls(script, until=105)
        script.screen_lost_from = 20.0
    elif scenario in ("endless_tool", "endless_tool_mirror_lost"):
        # The Terminal answers the Bash dialog at 33 and its command never ends (a dev server or a watch), so no
        # result, no report and no Stop come. Desktop main polls until 300. With the mirror lost, the screen reads
        # the dialog at 10 and 15 and null from 20.
        _endless_turn(script)
        _dialog(script, key="prompt", spec=bash, delivery=delivery, opens=6, answered=33, use_id="toolu_prompt",
                never_reports=True)
        _polls(script, until=300)
        if scenario == "endless_tool_mirror_lost":
            script.screen_lost_from = 20.0
    elif scenario == "esc_after_mirror_lost":
        # esc_interrupt with the mirror lost from 20: the Bash dialog shows from 6 to 33, the screen reads it at 10 and
        # 15, and the person rejects it with Esc at 33, which fires Claude Code's Interrupt and no Stop.
        script.at(1, lambda run: run.hook(1, "SessionStart", prompt_id=None, source="startup"))
        script.at(2, lambda run: run.hook(2, "UserPromptSubmit", prompt="Ship the release notes"))
        script.turns.append((2, 33))
        script.show(key="prompt", spec=bash, shows_from=6, shows_until=33)
        script.at(5.95, lambda run: run.transcript.call(5.95, use_id="toolu_prompt", spec=bash))
        if delivery == "hook":
            script.at(6, _request(bash))
        if delivery in ("hook", "reminder"):
            script.at(6 + REMINDER_AFTER, _reminder(bash))
        script.at(33.05, lambda run: run.hook(33.05, "Interrupt", reason="permission_denied", source="user"))
        _polls(script, until=60)
        script.screen_lost_from = 20.0
    elif scenario == "teammate_same_tool_back_to_back":
        # The writer's Bash dialog A shows from 6 to 19, and the Terminal's Yes runs it until 60. A teammate's Bash
        # dialog B, queued behind A, shows from 19.2 to 40; its reminder comes at 25.2 with no agent_id, and its tool
        # reports at 40.5. No poll falls in the 0.2 s gap, and no tool reports between A's answer and B's reminder.
        _turn(script, stop=65)
        _dialog(script, key="a", spec=bash, delivery=delivery, opens=6, answered=19, use_id="toolu_a", runs_until=60)
        script.show(key="b", spec=BASH_AGAIN, shows_from=19.2, shows_until=40, subagent=True,
                    agent=TEAMMATE["agent_type"])
        if delivery != "dropped":
            script.at(19.2 + REMINDER_AFTER, _reminder(BASH_AGAIN))
        script.at(40.5, _reported(BASH_AGAIN, "toolu_b", **TEAMMATE))
        _polls(script, until=70)
    else:
        _parted_or_closed(script, cell)


def _teammate_dialog(script: Script, *, key: str, spec: PromptSpec, teammate: dict, delivery: Delivery, opens: float,
                     answered: float, use_id: str, header_from: float | None = None,
                     runs_until: float | None = None) -> None:
    """A teammate's dialog for ``spec`` from ``opens`` to ``answered``: Claude Code 2.1.355 draws its header with the
    teammate's name, sends its reminder with no agent_id (r09) as ``delivery`` lets it through, writes nothing of it
    to the writer's session file, and reports the teammate's tool at ``answered`` + 0.5, or once it ran until
    ``runs_until``. With ``header_from``, the header is off the top of the screen until then."""
    script.show(key=key, spec=spec, shows_from=opens, shows_until=answered, subagent=True,
                agent=teammate["agent_type"])
    if header_from is not None:
        script.header_from[key] = header_from
    if delivery == "reminder" and opens + REMINDER_AFTER < answered:
        script.at(opens + REMINDER_AFTER, _reminder(spec))
    ran = answered if runs_until is None else runs_until
    script.at(ran + 0.5, _reported(spec, use_id, **teammate))


def _parted_or_closed(script: Script, cell: ScreensCell) -> None:
    """The scenarios where the screen's rules could close or part a card while its dialog still shows, two agents'
    dialogs read as one, or the timing leaves the grid's beat."""
    scenario, delivery = cell.scenario, cell.delivery
    bash = PROMPTS["bash"]
    script.measure_from = 5.9
    if scenario in ("dark_long", "open_long"):
        # The Bash dialog shows from 6 until the Terminal answers it at 200, and the turn ends at 210. With dark_long,
        # desktop main reads it at 10 and 15 and the mirror drops for good from 20, so the dialog waits three minutes
        # with no screen to read; with open_long, every read finds it.
        _turn(script, stop=210)
        _dialog(script, key="prompt", spec=bash, delivery=delivery, opens=6, answered=200, use_id="toolu_prompt")
        _polls(script, until=215)
        if scenario == "dark_long":
            script.screen_lost_from = 20.0
    elif scenario.startswith("view_over_"):
        # The Bash dialog shows from 6 to 60, and the person opens a view over it that desktop main doesn't recognize
        # for the reads at 20, 25, ... (2, 3 or 4 of them), which find no dialog and post null; then it shows again.
        # transcript_view_N stands for the view desktop main recognizes.
        hidden_reads = int(scenario.removeprefix("view_over_"))
        _turn(script, stop=70)
        _dialog(script, key="prompt", spec=bash, delivery=delivery, opens=6, answered=60, use_id="toolu_prompt")
        _polls(script, until=75)
        script.hidden = {20.0 + POLL_EVERY * index for index in range(hidden_reads)}
    elif scenario == "tall_teammate_header_late":
        # A teammate's tall Bash dialog shows from 6 to 50 with its header off the top of the screen for the reads at
        # 10 and 15; from 20 the header shows (the person scrolled, or the window grew), with " · from the worker3
        # agent". Its reminder comes at 12 with no agent_id, and its tool reports at 50.5.
        _turn(script, stop=60)
        _teammate_dialog(script, key="teammate", spec=bash, teammate=TEAMMATE, delivery=delivery, opens=6, answered=50,
                         use_id="toolu_teammate", header_from=20)
        _polls(script, until=65)
    elif scenario == "writer_then_tall_teammate":
        # The writer's Bash dialog shows from 6 to 50, and a teammate's tall Bash dialog queued behind it from 50.2 to
        # 80, with its header off the top of the screen for the read at 55 and shown from 60. The teammate's reminder
        # comes at 56.2 with no agent_id, and its tool reports at 80.5.
        _turn(script, stop=90)
        _dialog(script, key="writer", spec=bash, delivery=delivery, opens=6, answered=50, use_id="toolu_writer")
        _teammate_dialog(script, key="teammate", spec=BASH_AGAIN, teammate=TEAMMATE, delivery=delivery, opens=50.2,
                         answered=80, use_id="toolu_teammate", header_from=60)
        _polls(script, until=95)
    elif scenario in ("same_type_back_to_back", "same_type_back_to_back_long"):
        # Two general-purpose subagents' Bash dialogs back to back: A from 6 to 19 and B from 19.2 to 40, each
        # reminder carrying its own agent_id, and no poll in the gap. A's tool reports at 19.5, or with ``_long`` its
        # command runs until 60. Both headers draw " · from the general-purpose agent".
        _turn(script, stop=70)
        _dialog(script, key="a", spec=bash, delivery=delivery, opens=6, answered=19, use_id="toolu_a", agent=GENERAL_A,
                runs_until=60 if scenario.endswith("_long") else None)
        _dialog(script, key="b", spec=BASH_AGAIN, delivery=delivery, opens=19.2, answered=40, use_id="toolu_b",
                agent=GENERAL_B)
        _polls(script, until=75)
    elif scenario in ("teammates_back_to_back", "teammates_prefix_back_to_back"):
        # Teammate worker1's Bash dialog shows from 6 to 19 and its command runs until 60; the next teammate's Bash
        # dialog, worker2's or worker10's, shows from 19.2 to 40 and its tool reports at 40.5. Each reminder names no
        # agent, and no poll falls in the gap.
        _turn(script, stop=70)
        second = WORKER10 if scenario == "teammates_prefix_back_to_back" else WORKER2
        _teammate_dialog(script, key="a", spec=bash, teammate=WORKER1, delivery=delivery, opens=6, answered=19,
                         use_id="toolu_a", runs_until=60)
        _teammate_dialog(script, key="b", spec=BASH_AGAIN, teammate=second, delivery=delivery, opens=19.2, answered=40,
                         use_id="toolu_b")
        _polls(script, until=75)
    elif scenario in ("waits_then_lags", "lags_then_waits"):
        # The Bash dialog shows from 6 to 40. The row waits at the polls before 20 and lags (busy) from 20 on, or lags
        # before 20 and waits from 20 on.
        _turn(script, stop=50)
        _dialog(script, key="prompt", spec=bash, delivery=delivery, opens=6, answered=40, use_id="toolu_prompt")
        _polls(script, until=55)
        lags_late = scenario == "waits_then_lags"
        script.busy_polls = {seconds for seconds in script.polls if (seconds >= 20) is lags_late}
    elif scenario == "jittered_timing":
        # one_prompt's Bash dialog, 6 to 33, with desktop main's polls off the 5-second beat and the reminder 7.4 s
        # after the dialog opens.
        _turn(script, stop=44)
        _dialog(script, key="prompt", spec=bash, delivery=delivery, opens=6, answered=33, use_id="toolu_prompt",
                reminder_after=7.4)
        script.polls = [4.3, 9.1, 14.6, 19.2, 24.9, 29.4, 34.8, 39.3, 44.7, 49.6]
    elif scenario == "teammate_answered_seen_once":
        # A teammate's Bash dialog shows from 8 until the Terminal answers it at 13, before any reminder, and its
        # header names worker3 on the one read at 10. No card may open for it.
        _turn(script, stop=20)
        script.measure_from = 7.9
        script.show(key="teammate", spec=bash, shows_from=8, shows_until=13, wants_card=False, subagent=True,
                    agent=TEAMMATE["agent_type"])
        script.at(13.5, _reported(bash, "toolu_teammate", **TEAMMATE))
        _polls(script, until=30)
    else:
        _recognized_views(script, cell)


def _recognized_views(script: Script, cell: ScreensCell) -> None:
    """The scenarios with a view over the dialog that desktop main recognizes, as Claude Code's transcript view
    (Ctrl+O), whose reads it leaves out, and the back-to-back general-purpose subagents of ``same_type_back_to_back``
    with the reminders Claude Code 2.1.355 sends, which name no agent."""
    scenario, delivery = cell.scenario, cell.delivery
    bash = PROMPTS["bash"]
    script.measure_from = 5.9
    if scenario.startswith("transcript_view_"):
        # view_over_N's Bash dialog from 6 to 60, with Claude Code's transcript view (Ctrl+O) over it for the reads at
        # 20, 25, ... (2, 3 or 4 of them). Desktop main recognizes the view's banner, as the recorded transcript view
        # draws it (r01-transcript-prose's "Showing detailed transcript" and "ctrl+o to toggle"), so it leaves the
        # screen out of those polls, as for a read that timed out.
        hidden_reads = int(scenario.removeprefix("transcript_view_"))
        _turn(script, stop=70)
        _dialog(script, key="prompt", spec=bash, delivery=delivery, opens=6, answered=60, use_id="toolu_prompt")
        _polls(script, until=75)
        script.screen_misses = {20.0 + POLL_EVERY * index for index in range(hidden_reads)}
    elif scenario.startswith("same_type_back_to_back"):
        assert scenario.endswith("_no_agent_id")
        # same_type_back_to_back (A from 6 to 19, B from 19.2 to 40, both general-purpose, A's tool reporting at 19.5
        # or with ``_long`` running until 60), where each reminder names no agent, as every reminder recorded on Claude
        # Code 2.1.355 is (r04, r05, r06, r09 and m3, a teammate's in r09 and m3). The tool reports keep their
        # agent_id and agent_type, as a subagent's PostToolUse does (r03, c06).
        _turn(script, stop=70)
        _dialog(script, key="a", spec=bash, delivery=delivery, opens=6, answered=19, use_id="toolu_a", agent=GENERAL_A,
                runs_until=60 if "_long_" in scenario else None, reminder_names_agent=False)
        _dialog(script, key="b", spec=BASH_AGAIN, delivery=delivery, opens=19.2, answered=40, use_id="toolu_b",
                agent=GENERAL_B, reminder_names_agent=False)
        _polls(script, until=75)
    else:
        _next_after_cleared(script, cell)


def _next_after_cleared(script: Script, cell: ScreensCell) -> None:
    """The scenarios with a dialog of the same tool after one that readings of no dialog closed, which is the next
    dialog and not the closed one shown again; the writer's tall dialog with its header off the screen before a
    teammate's of the same tool; the writer's dialog with its header shown right after a teammate's; and a dialog's
    reminder sent again once the dialog draws after a view over it."""
    scenario, delivery = cell.scenario, cell.delivery
    bash = PROMPTS["bash"]
    script.measure_from = 5.9
    if scenario == "teammate_then_writer":
        # worker3's Bash dialog from 6 to 19, its header drawing " Bash command · from the worker3 agent" (r09, m3),
        # and its tool reports at 19.5; the writer's own Bash dialog right after it, from 19.2 to 45, with its header
        # shown and no name, as the writer's dialog draws it.
        _turn(script, stop=60)
        _teammate_dialog(script, key="a", spec=bash, teammate=TEAMMATE, delivery=delivery, opens=6, answered=19,
                         use_id="toolu_a")
        _dialog(script, key="b", spec=BASH_AGAIN, delivery=delivery, opens=19.2, answered=45, use_id="toolu_b")
        _polls(script, until=65)
    elif scenario == "teammate_then_writer_long":
        # worker3's Bash dialog from 6 to 20, whose command runs until 90 once the Terminal lets it through, so the
        # readings of no dialog alone close its card at 30; the writer's own Bash dialog from 45 to 60.
        _turn(script, stop=100)
        _teammate_dialog(script, key="a", spec=bash, teammate=TEAMMATE, delivery=delivery, opens=6, answered=20,
                         use_id="toolu_a", runs_until=90)
        _dialog(script, key="b", spec=BASH_AGAIN, delivery=delivery, opens=45, answered=60, use_id="toolu_b")
        _polls(script, until=110)
    elif scenario == "denied_then_retry":
        # The writer's Bash dialog from 6 to 20, where the person picks "No, and tell Claude what to do differently", so
        # the tool never runs or reports and the turn goes on; the model asks for Bash again from 45 to 60.
        _turn(script, stop=80)
        _dialog(script, key="a", spec=bash, delivery=delivery, opens=6, answered=20, use_id="toolu_a",
                denied=True)
        _dialog(script, key="b", spec=BASH_AGAIN, delivery=delivery, opens=45, answered=60, use_id="toolu_b")
        _polls(script, until=90)
    elif scenario == "hookless_same_tool_long_gap":
        # No hook reaches the sidecar. The writer's Bash dialog from 6 to 20, and its Bash dialog again from 400 to 415.
        script.show(key="a", spec=bash, shows_from=6, shows_until=20)
        script.show(key="b", spec=BASH_AGAIN, shows_from=400, shows_until=415)
        script.turns.append((2, 430))
        _polls(script, until=440)
    elif scenario == "tall_writer_then_teammate":
        # The writer's tall Bash dialog from 6 to 20 with its header off the top of the screen all along, as recording
        # r04 draws a tall Bash dialog at 100x24, and its tool reports at 20.5; then worker3's short Bash dialog from
        # 20.2 to 45 with its header shown (r09, m3), so the one read at 20 finds no dialog between them.
        _turn(script, stop=60)
        _dialog(script, key="a", spec=bash, delivery=delivery, opens=6, answered=20, use_id="toolu_a")
        script.header_from["a"] = 20
        _teammate_dialog(script, key="b", spec=BASH_AGAIN, teammate=TEAMMATE, delivery=delivery, opens=20.2,
                         answered=45, use_id="toolu_b")
        _polls(script, until=65)
    elif scenario in ("reminded_after_transcript_view", "reminded_after_view_over"):
        # transcript_view_3 (recognized, reads left out) or view_over_3 (unrecognized, reads of no dialog): the Bash
        # dialog from 6 to 60 under a view for the reads at 20, 25 and 30. The dialog draws again once the view closes
        # at 33, and Claude Code sends its reminder again 6 s later, at 39, as its reminder's timer runs from the
        # dialog's draw. No recording holds a view over a pending dialog, so this input is plausible, not recorded.
        _turn(script, stop=70)
        _dialog(script, key="prompt", spec=bash, delivery=delivery, opens=6, answered=60, use_id="toolu_prompt")
        script.at(39, _reminder(bash))
        _polls(script, until=75)
        covered = {20.0, 25.0, 30.0}
        if scenario == "reminded_after_transcript_view":
            script.screen_misses = covered
        else:
            script.hidden = covered
    else:
        _reopen_window(script, cell)


#: The reads the covered back-to-back pairs miss: one read that times out at 20, or Claude Code's transcript
#: view (Ctrl+O) over the reads at 20 and 25, which desktop main leaves out.
COVERED_READS = {"read_fails": {20.0}, "transcript_view": {20.0, 25.0}}


def _reopen_window(script: Script, cell: ScreensCell) -> None:
    """The scenarios with a covered read before the next dialog of a back-to-back pair, a quick retry inside the
    reopen window, a teammate's header cut before " · from", tall teammates back to back, a mirror that comes back, a
    reminder that names another agent_id, and a row that lags for part of a dialog reminded twice."""
    scenario, delivery = cell.scenario, cell.delivery
    bash = PROMPTS["bash"]
    script.measure_from = 5.9
    if scenario.startswith("covered_"):
        # Two Bash dialogs back to back with no poll between them: A from 6 to 31 and B from 31.2 to 60, both
        # general-purpose subagents' (``covered_same_type``) or both the writer's (``covered_writer``). Every reminder
        # names no agent, as Claude Code 2.1.355 sends it (r04, r05, r06, r09, m3). A's command runs until 90
        # (``_long``), so nothing reports between them, or reports at 31.5. One read times
        # out at 20, or the transcript view covers the reads at 20 and 25 (``COVERED_READS``).
        _turn(script, stop=100)
        same_type = scenario.startswith("covered_same_type")
        long = "_long_" in scenario
        _dialog(script, key="a", spec=bash, delivery=delivery, opens=6, answered=31, use_id="toolu_a",
                agent=GENERAL_A if same_type else None, runs_until=90 if long else None, reminder_names_agent=False)
        _dialog(script, key="b", spec=BASH_AGAIN, delivery=delivery, opens=31.2, answered=60, use_id="toolu_b",
                agent=GENERAL_B if same_type else None, reminder_names_agent=False)
        _polls(script, until=110)
        reads, = [reads for name, reads in COVERED_READS.items() if scenario.endswith(name)]
        script.screen_misses = set(reads)
    elif scenario.startswith("quick_"):
        # The writer's Bash dialog from 6 to 20, answered No (``quick_retry_after_no``), so the tool never runs or
        # reports, or Yes with a command that runs until 90 (``quick_next_after_long_yes``). The same tool asks again
        # at 32 or 37, within two polls of the readings of no dialog that close A's card (``SCREEN_REOPEN_POLLS``),
        # until 60.
        _turn(script, stop=80)
        b_opens = float(scenario.rsplit("_", 1)[1])
        if scenario.startswith("quick_retry_after_no"):
            _dialog(script, key="a", spec=bash, delivery=delivery, opens=6, answered=20, use_id="toolu_a",
                    denied=True)
        else:
            _dialog(script, key="a", spec=bash, delivery=delivery, opens=6, answered=20, use_id="toolu_a",
                    runs_until=90)
        _dialog(script, key="b", spec=BASH_AGAIN, delivery=delivery, opens=b_opens, answered=60, use_id="toolu_b")
        _polls(script, until=90)
    elif scenario.startswith("teammate_header_"):
        # worker3's Bash dialog, its header as r09 and m3 draw it (" Bash command · from the worker3 agent") but cut
        # before " · from" on some reads, as a window narrower than about 20 columns draws it; desktop main's
        # ``readPermissionDialog`` posts that header with no agent and ``header_shown`` false, since the name it can't
        # read says nothing of the agent. No recording holds a header cut there.
        _turn(script, stop=60)
        if scenario == "teammate_header_cut_then_writer":
            # teammate_then_writer with the teammate's header cut on both its reads (10 and 15).
            _teammate_dialog(script, key="a", spec=bash, teammate=TEAMMATE, delivery=delivery, opens=6, answered=19,
                             use_id="toolu_a")
            _dialog(script, key="b", spec=BASH_AGAIN, delivery=delivery, opens=19.2, answered=45, use_id="toolu_b")
            script.cut_headers = {10.0, 15.0}
        else:
            # The dialog from 6 to 50, its header cut at 10 and 15 and whole from 20, or whole at 10 and 15 and cut
            # from 20 to 45.
            _teammate_dialog(script, key="teammate", spec=bash, teammate=TEAMMATE, delivery=delivery, opens=6,
                             answered=50, use_id="toolu_teammate")
            script.cut_headers = ({10.0, 15.0} if scenario == "teammate_header_cut_then_named"
                                  else {20.0, 25.0, 30.0, 35.0, 40.0, 45.0})
        _polls(script, until=65)
    elif scenario.startswith("tall_teammates"):
        # worker1's tall Bash dialog from 6 to 19, whose command runs until 60, then worker2's tall Bash dialog from 19.2
        # to 40, both with their headers off the top of the screen, as r04 draws a tall Bash dialog at 100x24; with
        # ``_second_header_late`` worker2's header shows from 30. Each reminder names no agent.
        _turn(script, stop=70)
        _teammate_dialog(script, key="a", spec=bash, teammate=WORKER1, delivery=delivery, opens=6, answered=19,
                         use_id="toolu_a", runs_until=60, header_from=1000)
        _teammate_dialog(script, key="b", spec=BASH_AGAIN, teammate=WORKER2, delivery=delivery, opens=19.2,
                         answered=40, use_id="toolu_b",
                         header_from=30 if scenario.endswith("_second_header_late") else 1000)
        _polls(script, until=75)
    elif scenario == "mirror_returns":
        # The Bash dialog from 6 to 90 with the mirror lost from 20 until 40, then back. agent-list.ts keeps a lost
        # screen lost while its pty host lives, so a mirror that comes back is unlikely.
        _turn(script, stop=100)
        _dialog(script, key="prompt", spec=bash, delivery=delivery, opens=6, answered=90, use_id="toolu_prompt")
        _polls(script, until=105)
        script.screen_lost_from, script.screen_lost_until = 20.0, 40.0
    elif scenario.startswith("subagent_repeat_reminder"):
        # A general-purpose subagent's Bash dialog from 6 to 40, its reminder at 12 naming its agent_id, and the same
        # dialog's reminder again at 30 naming the same id or another one. No 2.1.355 reminder carries an agent_id, so
        # this stands for a later release that sends one.
        _turn(script, stop=50)
        _dialog(script, key="prompt", spec=bash, delivery=delivery, opens=6, answered=40, use_id="toolu_prompt",
                agent=GENERAL_A)
        other = scenario.endswith("_other_id")
        script.at(30, _reminder(bash, agent_id="subagent-a-other" if other else GENERAL_A["agent_id"],
                                agent_type=GENERAL_A["agent_type"]))
        _polls(script, until=55)
    elif scenario in ("waits_then_lags_repeat_reminder", "lags_then_waits_repeat_reminder"):
        # repeat_reminder's Bash dialog from 6 to 40 reminded at 12 and again at 30, with the row waiting before 20 and
        # lagging from 20, or the reverse.
        _turn(script, stop=50)
        _dialog(script, key="prompt", spec=bash, delivery=delivery, opens=6, answered=40, use_id="toolu_prompt")
        script.at(30, _reminder(bash))
        _polls(script, until=55)
        lags_late = scenario == "waits_then_lags_repeat_reminder"
        script.busy_polls = {seconds for seconds in script.polls if (seconds >= 20) is lags_late}
    else:
        _reopen_guard_edges(script, cell)


def _reopen_guard_edges(script: Script, cell: ScreensCell) -> None:
    """The scenarios on the other side of each ``_reopen_window`` guard: another agent's tall or cut dialog after the
    writer's cleared card, the next dialog's reminder inside the window after covered reads, a view after a sidecar
    restart, a reminder sent again 6 or 7.4 s after a view closes, a retry whose call reaches the session file late,
    tall teammates whose reminders carry their agent_id while the subagents folder exists, and a reminder card with no
    row followed by a hookless retry. ``view_over_5`` and ``view_over_6`` take ``_parted_or_closed``'s view over the
    dialog past the 4 hidden reads a card can reopen through (``SCREEN_REOPEN_POLLS``)."""
    scenario, delivery = cell.scenario, cell.delivery
    bash = PROMPTS["bash"]
    script.measure_from = 5.9
    if scenario.startswith("cleared_"):
        # The writer's Bash dialog A from 6 to 20, answered No so the tool never runs or reports, or with ``_long``
        # answered Yes with a command that runs until 90; the readings of no dialog at 20, 25 and 30 close A's card.
        # Then another agent's Bash dialog B from 32 to 60, whose call never reaches the writer's session file: a
        # general-purpose subagent's with its header off the top of the screen, as recording r04 draws a tall Bash
        # dialog at 100x24, or cut before " · from" on every read (``_cut_``), or worker3's tall one (``_teammate``).
        # Desktop main posts B as Bash with no agent and its header not shown (or, cut, with no tool). B's reminder
        # names no agent, as Claude Code 2.1.355 sends it (r04, r09, m3).
        long = "_long_" in scenario
        _turn(script, stop=100 if long else 80)
        _dialog(script, key="a", spec=bash, delivery=delivery, opens=6, answered=20, use_id="toolu_a",
                denied=not long, runs_until=90 if long else None)
        if scenario == "cleared_then_tall_teammate":
            _teammate_dialog(script, key="b", spec=BASH_AGAIN, teammate=TEAMMATE, delivery=delivery, opens=32,
                             answered=60, use_id="toolu_b", header_from=1000)
        else:
            _dialog(script, key="b", spec=BASH_AGAIN, delivery=delivery, opens=32, answered=60, use_id="toolu_b",
                    agent=GENERAL_A, reminder_names_agent=False)
            if scenario == "cleared_then_cut_subagent":
                script.cut_headers = {35.0, 40.0, 45.0, 50.0, 55.0}
            else:
                script.header_from["b"] = 1000
        _polls(script, until=105 if long else 90)
    elif scenario == "restart_then_view_over_3":
        # view_over_3 (the Bash dialog from 6 to 60 under a view desktop main doesn't recognize for the reads at 20, 25
        # and 30) with the sidecar restarting at 8, so no hook after the restart names the writer's session file.
        _turn(script, stop=70)
        _dialog(script, key="prompt", spec=bash, delivery=delivery, opens=6, answered=60, use_id="toolu_prompt")
        script.at(8, restart_sidecar)
        _polls(script, until=75)
        script.hidden = {20.0, 25.0, 30.0}
    elif scenario in ("next_in_window_after_transcript_view", "next_in_window_after_read_fails",
                      "same_type_next_in_window"):
        # The covered back-to-back pairs of ``_reopen_window`` with B opening 0.2 s after A ends, just after the first
        # uncovered read, so B's reminder comes 6.4 s after that read, inside the 6.5 s in which a reminder counts as
        # the same dialog's sent again (``_RESENT_REMINDER_WITHIN``): the transcript view over the reads at 20 and 25
        # with A from 6 to 30.2 and B from 30.4 to 60, or one read timed out at 20 with A from 6 to 25.2 and B from
        # 25.4 to 60. Both dialogs are the writer's (``next_in_window_after_``) or both general-purpose subagents'
        # (``same_type_next_in_window``, transcript view). A's command runs until 90, and every reminder names no
        # agent.
        read_fails = scenario.endswith("_read_fails")
        a_until = 25.2 if read_fails else 30.2
        same_type = scenario == "same_type_next_in_window"
        _turn(script, stop=100)
        _dialog(script, key="a", spec=bash, delivery=delivery, opens=6, answered=a_until, use_id="toolu_a",
                agent=GENERAL_A if same_type else None, runs_until=90, reminder_names_agent=False)
        _dialog(script, key="b", spec=BASH_AGAIN, delivery=delivery, opens=a_until + 0.2, answered=60, use_id="toolu_b",
                agent=GENERAL_B if same_type else None, reminder_names_agent=False)
        _polls(script, until=110)
        script.screen_misses = set(COVERED_READS["read_fails" if read_fails else "transcript_view"])
    elif scenario.startswith("reminded_") and scenario.endswith(("_after_view_over", "_after_transcript_view")):
        # reminded_after_view_over and reminded_after_transcript_view with the view closing at 34.9, just before the
        # read at 35, and the reminder sent again 7.4 s after the redraw (42.3), as jittered_timing's reminder lands,
        # or 6.0 s after it (40.9).
        _turn(script, stop=70)
        _dialog(script, key="prompt", spec=bash, delivery=delivery, opens=6, answered=60, use_id="toolu_prompt")
        script.at(40.9 if "_6_0_" in scenario else 42.3, _reminder(bash))
        _polls(script, until=75)
        covered = {20.0, 25.0, 30.0}
        if scenario.endswith("_after_transcript_view"):
            script.screen_misses = covered
        else:
            script.hidden = covered
    elif scenario == "retry_call_written_late":
        # quick_retry_after_no_37 with B's call line, time-stamped 36.95, written to the session file only at 47, after
        # the reads at 40 and 45.
        _turn(script, stop=80)
        _dialog(script, key="a", spec=bash, delivery=delivery, opens=6, answered=20, use_id="toolu_a",
                denied=True)
        _dialog(script, key="b", spec=BASH_AGAIN, delivery=delivery, opens=37, answered=60, use_id="toolu_b",
                call_written_at=47)
        _polls(script, until=90)
    elif scenario == "agent_id_tall_teammates":
        # tall_teammates_back_to_back (worker1 from 6 to 19, worker2 from 19.2 to 40, both headers off the screen) on a
        # release whose reminders carry the teammate's agent_id, after an Explore subagent's Read ran at 3, so the
        # subagents folder exists and holds no file for either teammate. worker2's tool reports at 40.5 and worker1's
        # at 60.5.
        _turn(script, stop=70)
        read = SUBAGENT_READ
        script.at(3.0, lambda run: run.transcript.subagent(SUBAGENT["agent_id"]).call(3.0, use_id="toolu_read",
                                                                                      spec=read))
        script.at(3.5, lambda run: run.transcript.subagent(SUBAGENT["agent_id"]).result(3.5, use_id="toolu_read",
                                                                                        source=None))
        script.at(3.6, _reported(read, "toolu_read", **SUBAGENT))
        script.show(key="a", spec=bash, shows_from=6, shows_until=19, subagent=True, agent=WORKER1["agent_type"])
        script.show(key="b", spec=BASH_AGAIN, shows_from=19.2, shows_until=40, subagent=True,
                    agent=WORKER2["agent_type"])
        script.header_from.update(a=1000, b=1000)
        script.at(12, _reminder(bash, agent_id=WORKER1["agent_id"]))
        script.at(25.2, _reminder(bash, agent_id=WORKER2["agent_id"]))
        script.at(40.5, _reported(BASH_AGAIN, "toolu_b", **WORKER2))
        script.at(60.5, _reported(bash, "toolu_a", **WORKER1))
        _polls(script, until=75)
    else:
        # The writer's Bash dialog A from 6 to 20 that only its reminder announces, answered No, then the writer's Bash
        # dialog B from 32 to 60 whose hook and reminder never reach the sidecar.
        assert scenario == "reminder_card_then_hookless_retry"
        _turn(script, stop=80)
        _dialog(script, key="a", spec=bash, delivery="reminder", opens=6, answered=20, use_id="toolu_a",
                denied=True)
        _dialog(script, key="b", spec=BASH_AGAIN, delivery="dropped", opens=32, answered=60, use_id="toolu_b")
        _polls(script, until=90)


def exit_process(run: Run) -> None:
    """The tab's process exits, as desktop main reports it."""
    record_exit(db_uri=run.db_uri, session_id=SESSION, expected_seq=run.seq,
                exited=HostedTabExit(quitting=False, pid=PID))


def relaunch(run: Run) -> None:
    """The tab launches again, as desktop main registers it."""
    run.seq = launch(_Home(run.db_uri), launched_at=run.now, harness_version=VERSION)
    run.spawned_at = run.now


def restart_sidecar(run: Run) -> None:
    """The sidecar's next start: a new process's broker and hook permissions settle the previous process's holds
    (``AskBroker.recover``), and the agent list starts following again (``record_sidecar_restart``)."""
    ask_broker._brokers.pop(run.db_uri, None)
    claude_agent_view._trackers.pop(run.db_uri, None)
    run.permissions = ClaudePermissions(run.db_uri)
    get_ask_broker(db_uri=run.db_uri).recover()
    record_sidecar_restart(db_uri=run.db_uri, now=run.now)


@contextmanager
def cell_store(*, root: Path, template: Path) -> Iterator[str]:
    """A store of the cell's own, copied from the migrated ``template``, with the settings, bearer and sidecar start
    test_claude_agent_view's ``home`` gives a test. Yields its database URI."""
    home = root / "home"
    home.mkdir(parents=True)
    database = home / "cowork.db"
    shutil.copyfile(template, database)
    db_uri = f"sqlite:///{database}"
    cached = set(db_session._engines)
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("COWORK_HOME", str(home))
        monkeypatch.setenv("DATABASE_URI", db_uri)
        monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
        monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
        monkeypatch.setattr(app_secret, "_handoff", HANDOFF)
        monkeypatch.setattr(capability_tokens, "_records", {})
        monkeypatch.setattr(claude_agent_view, "_trackers", {})
        get_app_settings.cache_clear()
        run_factory_migrations(db_uri=db_uri)
        # This sidecar process started well before the agent launched.
        record_sidecar_restart(db_uri=db_uri, now=at(-3600))
        try:
            yield db_uri
        finally:
            ask_broker._brokers.pop(db_uri, None)
            write_path.dispose_engines()
            for uri in set(db_session._engines) - cached:
                db_session._engines.pop(uri).dispose()
            get_app_settings.cache_clear()


@contextmanager
def route_app() -> Iterator[object]:
    """The sidecar's app, built once for many cells under the settings each cell's store sets too, since building
    it takes seconds. Its route reads the store's settings at each request."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
        monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
        monkeypatch.setattr(app_secret, "_handoff", HANDOFF)
        get_app_settings.cache_clear()
        try:
            yield create_app()
        finally:
            get_app_settings.cache_clear()


async def run_cell(cell: ScreensCell, *, root: Path, template: Path, app: object) -> ScreensOutcome:
    """Run ``cell`` in a store of its own under ``root``, through ``app``'s route (``route_app``) and the hook
    adapter of the code this process imports."""
    script = script_for(cell)
    screens = screen_supported()
    with cell_store(root=root, template=template) as db_uri, pytest.MonkeyPatch.context() as monkeypatch:
        transcript = Transcript(path=root / "claude" / "projects" / "-test-project" / f"{CONVERSATION}.jsonl")
        transcript.path.parent.mkdir(parents=True)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://127.0.0.1:8769") as client:
            run = Run(db_uri=db_uri, client=client, transcript=transcript, screens=screens)

            class Clock(datetime):
                """The cell's clock, which the route, the window's answers and a process's exit read."""

                @classmethod
                def now(cls, tz=None):
                    return run.now

            monkeypatch.setattr(agent_view_routes, "datetime", Clock)
            monkeypatch.setattr(ask_broker, "datetime", Clock)
            monkeypatch.setattr(hosted_tabs, "datetime", Clock)
            run.seq = launch(_Home(db_uri), harness_version=script.harness_version)
            run.other_seqs = {other: launch(_Home(db_uri), session_id=other, harness_version=script.harness_version)
                              for other in script.others}
            run.checkpoint(0)
            marked = False
            for seconds, step in sorted(script.steps, key=lambda pair: pair[0]):
                if not marked and seconds >= script.measure_from:
                    run.mark_setup()
                    marked = True
                run.now = at(seconds)
                done = step(run)
                if done is not None:
                    await done
                run.checkpoint(seconds)
            if not marked:
                run.mark_setup()
            asks = [run.seen(row, final=True) for row in run.rows()]
    setup = run.setup or []
    return ScreensOutcome(
        cell=cell, screen_posted=screens, shown=script.shown, setup=setup, checkpoints=run.checkpoints,
        closes=run.closes, asks=asks,
        verdict=judge(shown=script.shown, setup=setup, checkpoints=run.checkpoints, closes=run.closes, asks=asks),
    )


@dataclass(frozen=True)
class _Home:
    """What test_claude_agent_view's ``launch`` reads of its ``home``."""

    db_uri: str


async def capture(*, root: Path, template: Path, commit: str,
                  cells: Sequence[ScreensCell] = CELLS) -> ScreensCapture:
    """The outcome of each of ``cells`` at the code this process imports, under ``commit``'s name. ``root`` is an
    empty folder each cell makes its store in."""
    with route_app() as app:
        outcomes = [await run_cell(cell, root=root / f"cell-{index}", template=template, app=app)
                    for index, cell in enumerate(cells)]
    return ScreensCapture(commit=commit, tree=Path(cowork.__path__[0]).parent.name, outcomes=outcomes)


def out_path() -> Path | None:
    out = os.environ.get(OUT_VAR)
    return Path(out) if out else None
