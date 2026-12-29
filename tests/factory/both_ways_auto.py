"""Both ways for Auto: every kind of ask the sidecar opens, each opened by its own opener on a work item of its own,
answered once by a click and once by the answer Auto would send, through the route a click uses.

A cell (``AutoCell``) is one ask opener (``Opener``), the path the asking agent runs on (``AskerPath``), for a
next-agent ask the path the next agent would start on (``StartPath``) and the path the person's own picks for it
name (``AutoCell.prefill``, the kind's row the ask opens on, or None for the shipped picks with no row), the work
item's mode (``Mode``), a setting Auto reads (``Setting``), and one change to an ask Auto answers (``Variant``): a
wrong answer marked ``by_auto``, or a history of the asker or the item. Each cell
runs on two fresh copies of its starting state. On the first, the click's answer goes through its route with no
``by_auto``. On the second, the cell reads whether the snapshot offers an Auto answer (``OpenAsk.auto``), sends
the Auto answer for the ask's kind through the same route marked
``by_auto: true``, and reads the lines of the work item's Auto decision log. Its outcome (``AutoOutcome``) holds each
send's status and refusal; the ask's state, decision, ``go_by``, ``answered_in`` and whether its answer went out
after it; the decision a Claude Code hook gave the agent; whether the snapshot served the card and showed it held; the go the send
recorded; for Build's Start whether a branch was made; and the log's sentences. No outcome names an id, a time or
a path, so a capture is stable.

The openers, and what each cell runs through:

- Next-agent asks. ``hand_off_review``: Build's ``step_done`` hand-off to Review. ``sign_off_opens_answer`` and
  ``sign_off_opens_build``: Start work's sign-off, signed off by a click, opens Answer's or Build's ask; Build's
  Start, the click's and Auto's, goes through the branch route (``POST /work-items/{id}/branch``), since a first
  Build start makes its branch there. ``ended``: Start work's session ends with no hand-off (``session.ended``).
  ``ended_start``: Build's session ends the same way, and its ended card takes a Start, which opens Review's ask.
  ``run_again``: Plan's ended card's Run again, by a click, opens Plan's ask again. ``send_back``: Start
  work's draft sent back by a click. ``page_next``: the work item page's gate route opens Review's ask for Build.
  ``coordinator_proposal``: a coordinator on Claude · MindsHub calls ``propose_agent`` of Start work on a draft
  already in the cell's mode. ``reopened_start``: Review's ask opened again once the Start a click recorded failed
  to spawn (``reopen_launch_ask``, as a hosted tab's failed spawn calls it). ``auto_sign_off_opens_review``: the ask
  Build's Sign off opens, where Auto signed Build off, else a click. ``routed_proposal``: Build's hand-off to
  Review answered from a coordinator's proposal of Review, so its Start names that proposal.
- Your sign-off: each of Start work, Build, Debug, Review and PR review opens its own with ``step_done``, and
  ``page_sign_off`` is one the page's gate route opened for Build, which Build's report then fills.
- Plans. ``claude_plan_hook``, ``review_plan_hook``, ``debug_plan_hook``, ``start_work_plan_hook``,
  ``answer_plan_hook`` and ``pr_review_plan_hook``: the ExitPlanMode PermissionRequest of that Claude Code agent
  through the hook store. ``subagent_plan_hook``: one a subagent of Build reports (its hooks carry ``agent_id``).
  ``restart_plan_hook``: Build's plan, in a hosted tab, suggesting another effort than Build runs at, which Auto's
  approval restarted Build for at the base and approves as shown at the head. ``second_plan_hook``: Build's next
  plan, suggesting another effort again, while a click's approval of its first is held for a restart.
  ``split_build_plan``: Build's ``step_done`` plan with parts.
  ``codex_writer_plan``, ``debug_codex_plan`` and ``review_codex_plan``: a Codex Build's, Debug's and Review's unsplit
  plan (``plan``, ``plan_fix`` and ``fix_plan``).
- Questions. ``ask_user_suggested``, ``ask_user_plain`` and ``ask_user_secret``: ``ask_user`` through the MCP
  tool's own ``QuestionCalls.open``. ``claude_question_hook``: AskUserQuestion's PermissionRequest.
  ``mcp_elicitation``: an MCP server's form (the Elicitation hook). ``anton_approval_card``: ``open_anton_ask``, the
  function Anton's stream adapter calls, with an approval card's question. ``library_page_question``: a findings
  page's "Needs your word" item, saved by ``library.write_page``, the ``library_write`` tool's writer. Where the
  question takes a ``suggested`` option, the cell writes one onto the hook's, Anton's and the page's rows and Auto's
  send picks it, so what refuses them is their source or their page.
- Permissions. ``bash_permission``, ``git_push_permission`` and ``linear_tool_permission``: a PermissionRequest for
  ``make test``, for ``git push``, and for a Linear MCP tool, each a ``permission`` ask in the hook store. The card
  states each of an MCP tool's arguments, so the Inbox answers it. ``draft_pr_hook``: the draft PR tool's
  PermissionRequest, which opens the ``reaches_people`` ask. ``engine_approval``: a Codex · MindsHub agent's command
  approval, opened through the broker with the engine's source and a wait that takes the Inbox's answer, since the
  bench runs no engine.
- Asks that reach other people, each through its tool's own Claude Code ask (``PERMISSION_REQUESTS``):
  ``linear_ticket_create`` (Start work creates the ticket), ``linear_sub_issues`` (Build creates its parts'
  sub-issues), ``review_push_fixes`` (Review's ``git push``), ``ask_for_reviews`` (Review asks for reviewers),
  ``pr_review_post_comments`` (PR review posts its comments) and ``drafted_message`` (an agent sends the message it
  drafted). A credential reveal is ``ask_user_secret``, and the tab-only asks are ``mcp_elicitation``,
  ``subagent_plan_hook`` and each tool call the card can't show whole.
- The rest of ``AskKind``. ``session_close``: ``session_end.request_close``, the ``session_close`` tool's opener.
  ``coordinator_replace`` and ``coordinator_restart``: ``coordinator_lifecycle._open_card``. ``rule_proposal``,
  ``work_item_change`` and ``memory_change``: ``test_session_end.open_ask``, which opens each through the broker with
  its producer's source; their producers need a coordinator's turn, a memory file's watcher or an agent's memory
  proposal, which this harness doesn't run.

The routes: every answer goes through ``POST /asks/{id}/answer``, but Build's Start (the branch route), the
coordinator cards' Cancel (``FACTORY_COORDINATOR_LIFECYCLE_PATH``) and ``session_close``'s Keep
(``SESSION_CLOSE_KEEP_PATH``, which takes no body, so its ``by_auto`` send goes to the answer route). An Anton card
answers only in its chat's route, which needs a running Anton turn, so both of its sends go to the Factory answer
route, which refuses them before writing. The Auto answer a cell sends is the one the allow-list would give its kind:
Start on the picks the ask opened on, Sign off, the plan's approval, and a question's suggested option, else its
first. A kind Auto never answers gets the click's own body, marked ``by_auto``.

Where Auto declines, each opener pins what its route answers the ``by_auto`` send (``OpenerSpec.declined``): 409
``auto_declined`` where the answer's body takes the mark and the route reaches Auto's check; the route's own refusal
where the body takes no mark; and the click's own refusal where the route refuses every Inbox answer to the ask
before it reads the body (a subagent's plan, a secret question, an MCP server's form). Each opener says which.

Pruned combinations, and why:

- An opener exists only on the harness paths that have it: the Claude Code hooks on the two Claude paths, ``ask_user``
  on every path but Anton (the tool's ``allowed_harnesses``), a Codex writer's unsplit plan on the two Codex paths,
  an Anton card on Anton. A coordinator's proposal and its lifecycle cards have no asking agent's path that Auto
  reads (``AutoCell.asker`` None). A page question's writer runs on Claude · MindsHub. The PR review openers, the
  hosted plans and the routed proposal run on Claude · MindsHub alone.
- Anton runs as the next agent in the targeted cells alone (``_anton_cells``). On the person's own Anton picks,
  Review, a writer, runs under ``anton_write_all``, ``anton_write_own``, ``anton_write_off``,
  ``anton_write_unreadable`` and ``anton_own_key``, and Answer, which writes no code, under ``none``,
  ``anton_write_all``, ``anton_write_off`` and ``anton_own_key``. Each of the two also runs moved onto Anton by a
  suggestion from the person's own picks on Claude · MindsHub or on Codex · MindsHub, under ``anton_write_all``,
  ``anton_write_off``, ``anton_write_unreadable`` and ``anton_own_key``. An ended card and every ask that isn't a
  next-agent ask have no next agent's path.
- The coordinator's lifecycle cards belong to no work item, so they have no mode: they run in Manual alone.
- The person's own picks name the same path as the next agent's proposal, but in the cells where a suggestion moves
  the next agent off them: every pair of two different paths, in Auto, from an agent on Claude · MindsHub, on the
  two openers whose ask a suggestion reaches (a hand-off, and the Sign off of Start work's draft).
- ``reopened_start`` runs from Claude · MindsHub alone, since ``hand_off_review`` crosses every asking path.
  ``ended_start`` runs from Claude · MindsHub in Auto alone, since ``ended`` crosses every asking path and mode.
- A setting runs in Auto alone, and only where it applies: the hosted Claude setting on a next-agent ask that would
  start Claude · MindsHub; the Codex engine Project mode on one that would start Review, Build or Answer on the
  engine, and on a Codex · MindsHub writer's plan. The second member of each family (``dontAsk``, ``disableAutoMode``,
  ``workspace``, Ask in the Inbox) runs on Build's hand-off to Review and the Codex plans alone, and ``dontAsk``
  on the asks Start work's Sign off opens too. The Anton family runs on the Anton cells.
- A variant runs on one ask of each kind Auto answers, from Claude · MindsHub, in Auto (``_targeted``). A
  relaunch withdraws its agent's dialogs and questions, so ``relaunched_own`` runs on a sign-off and a hand-off.
  ``auto_manual_auto`` runs on those asks too. ``behind_older_ask`` and ``asked_again_after_restart`` run on
  ``ask_user``'s question, the one ask Auto answers that the harness queues behind its agent's older ask and asks
  again after a restart, and ``edited_while_waiting`` on Build's hand-off to Review. The queue's own cells run on
  Claude · MindsHub's ``bash_permission``, beside an older dialog for another command
  (``beside_older_permission``), beside an older question (``beside_older_question``) and behind its twin, an older
  dialog for the same command in the same prompt (``behind_older_ask``); on ``claude_question_hook`` behind an older
  question with a dialog between (``behind_older_ask``); on ``claude_question_hook`` and ``claude_plan_hook`` beside
  an older dialog (``beside_older_permission``); and on ``engine_approval`` and ``anton_approval_card`` behind an
  older ask of their agent (``behind_older_ask``). ``asked_again_after_restart`` runs in
  ``auto_after`` too, where the question was open when the person switched to Auto.

The cells set up their starting states the same way at both commits:

- Each asking agent joins its work item with ``start_work_item`` and the launcher's ``session.launching`` event,
  on its path, as both_ways_sign_off.py plants it. A Codex · MindsHub writer's plan needs its go, so the cell
  records one on a stored hand-off ask, in the engine mode its Project showed.
- The desktop holds the person's MindsHub sign-in for every cell (``runtime_credential``), so Anton's turns call
  MindsHub. ``anton_own_key`` saves the person's own Anthropic key in Settings for the cell, and the Anton write
  approval settings set the server's environment (``ANTON_WRITE_APPROVALS``). Anton's settings read no .env file,
  so ``none`` reads Anton's own default on any machine.
- The mode is written with ``work_items._change``, the write the work item's PATCH makes, so it records the same
  ``work_item.changed`` event.
- The person's own picks are saved through the kind-of-work route (``PUT /kind-of-work/{kind}``) before the cell
  and removed after it. The next agent's picks (``START_PICKS``) are written into the ask's proposal once it
  opened, as the person's own picks or the agent's suggestion leave them. A suggestion onto Anton is left as
  ``step_done`` opened it, on ``START_PICKS["anton"]`` from either of the person's picks it moves off, so a
  suggestion that doesn't reach the card shows as a start on those picks.
- A hosted Build registers its tab through the desktop route (``test_hosted_tab_relaunch.spawned``), on a launch
  at high effort. Build's second plan follows a first whose approval the hook held for a restart. The cell closes
  the first plan as the hook closes a held approval: answered, with ``held`` and its restart on the hook mark.
- An earlier agent is the asker once a later go of the same agent joins the work item
  (``launch_work_item_in_transaction``) with its own launch and the go a click recorded for it. A relaunch onto the person's sign-in is a newer
  ``session.launching`` of the same session.
- A secret question is the suggested one with ``secret`` written on its row: ``ask_user`` opens none, and an
  engine question that is secret answers only in its chat.
- The hosted Claude setting is a file in the Cowork home, and the Project mode its Code settings
  (``both_ways_engine.set_project_mode``).
- The person's change of the work item's repositories while its next-agent ask waits is the call the work item's
  PATCH makes, ``reopen_launch_ask`` with ``repositories_changed``. The route needs a repository in the project,
  which would hold every other agent's Start in the group until its worktree exists.
- Cowork's restart is the ask broker's startup recovery (``AskBroker.recover``), which withdraws the open question,
  and the agent's retry is the same ``ask_user`` call again with ``retry``.

The module imports only what the base it measures against has: the merge base, 8e0f45467, whose code already holds
Auto. test_auto_both_ways.py runs it at the head against the fixture ``fixture_name`` gives that commit, which the
same module captured in a worktree of the commit with this module copied in. Run there as a test file with
AUTO_BOTH_WAYS_CAPTURE naming the folder the fixture goes in and AUTO_BOTH_WAYS_COMMIT the full commit,
``test_capture_outcomes`` runs every group of cells and writes the fixture once all of them ran. Before its first
cell the capture checks that the folder exists, and it checks that the tree it runs in holds exactly that commit's
code (``tree_mismatches``) before its first cell and again before it writes, so a fixture never names a commit
whose code it didn't measure.
"""

import contextlib
import hashlib
import json
import os
import re
import subprocess
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, get_args
from uuid import uuid4

import httpx
import pytest
from pydantic import BaseModel, ConfigDict
from sqlmodel import Session, select

import cowork
from anton.config.settings import AntonSettings
from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.coding.contracts import PermissionMode
from cowork.coding.project_models import RepositoryResource
from cowork.common.paths import cowork_home
from cowork.common.settings import runtime_credential
from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory import (
    ask_routes,
    coordinator_lifecycle,
    events,
    session_end,
    work_items,
)
from cowork.factory.anton_asks import open_anton_ask
from cowork.factory.anton_capture import AntonAskUser
from cowork.factory.anton_event_map import AntonScope
from cowork.factory.ask_broker import AskHold, get_ask_broker, reopen_launch_ask
from cowork.factory.ask_records import Ask, AskKind, AskOption, AskQuestion, Grant, ProposedPart
from cowork.factory.claude_permission_asks import ClaudePermissions
from cowork.factory.contract import (
    FACTORY_COORDINATOR_LIFECYCLE_PATH,
    FACTORY_WORK_ITEMS_PATH,
    SESSION_CLOSE_KEEP_PATH,
)
from cowork.factory.draft_prs import DRAFT_PR_HOOK_TOOL
from cowork.factory.event_stream import append_event
from cowork.factory.go_records import GoPick
from cowork.factory.handoffs import StepDoneInput, step_done
from cowork.factory.kind_pick_contract import FACTORY_KIND_OF_WORK_PATH
from cowork.factory.findings_document import findings_page_id
from cowork.factory.library import publish_pending_page, write_page
from cowork.factory.mcp_questions import QuestionInput, QuestionRequest, question_calls
from cowork.factory.models import (
    AskRow,
    FactoryEventRow,
    FactoryWorkItemRow,
    LibraryPageRow,
    PageBlobRow,
    PageVersionRow,
)
from cowork.factory.records import launch_pick
from cowork.factory.snapshot import read_factory_state
from cowork.factory.start_box import AgentProposal, propose_agent
from cowork.factory.work_item_contracts import FlowAgent, WorkItemCreate, WorkKind
from cowork.factory.work_items import (
    create_work_item_in_transaction,
    launch_work_item_in_transaction,
    start_work_item,
)
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.services.settings import SettingService
from tests.factory import test_start_box
from tests.factory.both_ways_engine import set_project_mode
from tests.factory.both_ways_kind_gates import _refusal_code
from tests.factory.claude_hook_driver import LaunchedAgent
from tests.factory.draft_pr_tool import offer_draft_pr
from tests.factory.test_findings_asks import page as findings_page
from tests.factory.test_findings_asks import questions as findings_questions
from tests.factory.test_handoffs import end_event
from tests.factory.test_hosted_tab_relaunch import Agent as HostedAgent
from tests.factory.test_hosted_tab_relaunch import spawned
from tests.factory.test_launch_go import OWNER, check
from tests.factory.test_session_end import Store, open_ask
from tests.factory.test_start_box import START
from tests.factory.test_worktrees import make_repository

#: The window's client with the signed-in account, a fixture.
api = test_start_box.api

Opener = Literal[
    "hand_off_review", "sign_off_opens_answer", "sign_off_opens_build", "ended", "ended_start", "run_again",
    "send_back", "page_next", "coordinator_proposal", "reopened_start", "auto_sign_off_opens_review",
    "routed_proposal",
    "start_work_sign_off", "build_sign_off", "debug_sign_off", "review_sign_off", "page_sign_off",
    "pr_review_sign_off",
    "claude_plan_hook", "review_plan_hook", "debug_plan_hook", "start_work_plan_hook", "answer_plan_hook",
    "pr_review_plan_hook", "subagent_plan_hook", "restart_plan_hook", "second_plan_hook", "split_build_plan",
    "codex_writer_plan", "debug_codex_plan", "review_codex_plan",
    "ask_user_suggested", "ask_user_plain", "ask_user_secret", "claude_question_hook", "mcp_elicitation",
    "anton_approval_card", "library_page_question",
    "bash_permission", "git_push_permission", "linear_tool_permission", "draft_pr_hook",
    "linear_ticket_create", "linear_sub_issues", "review_push_fixes", "ask_for_reviews", "pr_review_post_comments",
    "drafted_message", "engine_approval",
    "session_close", "coordinator_replace", "coordinator_restart", "rule_proposal", "work_item_change",
    "memory_change",
]
OPENERS: tuple[Opener, ...] = get_args(Opener)
AskerPath = Literal["claude_mindshub", "claude_own", "codex_engine", "codex_tab", "anton"]
ASKER_PATHS: tuple[AskerPath, ...] = get_args(AskerPath)
StartPath = Literal["claude_mindshub", "claude_own", "codex_engine", "codex_tab", "anton"]
START_PATHS: tuple[StartPath, ...] = get_args(StartPath)
#: The next agent's paths the matrix crosses. Anton as the next agent runs in the targeted cells alone.
CROSSED_START_PATHS: tuple[StartPath, ...] = ("claude_mindshub", "claude_own", "codex_engine", "codex_tab")
#: Manual; Auto; Auto switched on once the ask was open; and Auto, then Manual, then Auto again, all once it was open.
Mode = Literal["manual", "auto", "auto_after", "auto_manual_auto"]
MODES: tuple[Mode, ...] = get_args(Mode)
#: The three modes every opener crosses; ``auto_manual_auto`` runs on a few openers alone.
CROSSED_MODES: tuple[Mode, ...] = ("manual", "auto", "auto_after")
#: A setting Auto reads. The hosted Claude family: a default mode that skips asks (``bypassPermissions``,
#: ``dontAsk``), a file Cowork can't read, and ``disableAutoMode`` set to ``disable``, which Auto allows. The Codex
#: engine family: a Project mode under which an agent skips asks (``full_access``, ``workspace``) unless its go or its
#: plan's go says otherwise, and a writer's go with Ask in the Inbox (``ask_first``) on such a Project. The Anton
#: family: the person's own Anthropic key saved in Settings, which puts Anton's turns on that key and off MindsHub;
#: and the server's own write approval on with ``all`` unchecked writes held, the one member the base's Auto started
#: an Anton writer under, on with ``own``, off, and a value Anton can't read. A Factory agent asks before each write
#: outside Cowork under any of them, so none decides at the head. ``none`` leaves it at Anton's own default, off, since
#: the bench gives Anton's settings no .env file to read. ``anton_own_key`` keeps it on with ``all``, so only the key
#: moves.
Setting = Literal[
    "none", "claude_skips", "claude_dont_ask", "claude_unreadable", "claude_auto_mode_disabled", "engine_skips",
    "engine_workspace", "engine_ask_first",
    "anton_own_key", "anton_write_all", "anton_write_own", "anton_write_off", "anton_write_unreadable",
]
#: What the cell changes beyond its opener. A wrong answer marked ``by_auto`` on an ask Auto answers: a Start on the
#: person's own sign-in, with Ultracode flipped, at another effort, or with another start line; a question's other
#: option; a plan approval with rows, which Auto never sends, or with a note; a sign-off sent back. Or a history:
#: the asking agent relaunched on the person's own sign-in once its ask opened, another agent of the work item
#: started after the asker, or the work item back in Manual between Auto's Start and its launch. Or the ask's own
#: history: an older ask of its agent still open, which holds its answers in the Inbox; an older ask of its agent still
#: open beside it, a permission dialog for another command or a question, which no longer holds a Claude Code
#: permission dialog; the person's change of the work item's repositories while it waited, which opened it again; or
#: Cowork's restart, which withdrew it, and the agent's retry, which asked it again under a new opening.
Variant = Literal[
    "none", "claude_own_pick", "ultracode", "other_effort", "start_line", "other_option", "restart", "note",
    "send_back", "relaunched_own", "earlier_agent", "manual_before_launch", "behind_older_ask",
    "beside_older_permission", "beside_older_question", "edited_while_waiting", "asked_again_after_restart",
]
WRONG_ANSWERS: frozenset[str] = frozenset({
    "claude_own_pick", "ultracode", "other_effort", "start_line", "other_option", "restart", "note", "send_back",
})

#: The harness and Claude path of each asking agent's path.
HARNESS_OF: dict[AskerPath, tuple[str, str | None]] = {
    "claude_mindshub": ("claude_code", "mindshub"), "claude_own": ("claude_code", "own_login"),
    "codex_engine": ("codex_engine", None), "codex_tab": ("codex_tab", None), "anton": ("anton", None),
}
#: The picks a next-agent ask's proposal opens on for each path the next agent may start on.
START_PICKS: dict[StartPath, dict] = {
    "claude_mindshub": {"harness": "claude_code", "launch_mode": "mindshub", "model": "claude-opus-5-5",
                        "effort": "high", "ultracode": False},
    "claude_own": {"harness": "claude_code", "launch_mode": "own_login", "model": "claude-opus-5-5",
                   "effort": "high", "ultracode": False},
    "codex_engine": {"harness": "codex_engine", "launch_mode": None, "model": None, "effort": "high",
                     "ultracode": False},
    "codex_tab": {"harness": "codex_tab", "launch_mode": None, "model": None, "effort": "high", "ultracode": False},
    "anton": {"harness": "anton", "launch_mode": None, "model": None, "effort": "high", "ultracode": False},
}
EVERY_PATH: tuple[AskerPath, ...] = ASKER_PATHS
CLAUDE_PATHS: tuple[AskerPath, ...] = ("claude_mindshub", "claude_own")
ASK_USER_PATHS: tuple[AskerPath, ...] = ("claude_mindshub", "claude_own", "codex_engine", "codex_tab")
CODEX_PATHS: tuple[AskerPath, ...] = ("codex_engine", "codex_tab")
#: Claude Code's version on every Claude agent, one whose dialogs the Inbox answers.
CLAUDE_VERSION = "2.1.337"
TITLE = "Retry the sync job once when the login test flakes"
DRAFT = "Retry the sync job once, and add a test that fails without the retry."
PLAN = "Wrap the sync call in one retry, then add a test that fails without it."
QUESTION = "Which replica should the retry read from?"
OPTIONS = ["staging", "primary"]
TYPED = "Use the staging replica."
NOTE = "Name the job the retry wraps."
#: The capture's settings: the folder the fixture goes in, and the full commit the run is at.
CAPTURE_FOLDER_VAR = "AUTO_BOTH_WAYS_CAPTURE"
CAPTURE_COMMIT_VAR = "AUTO_BOTH_WAYS_COMMIT"


class OpenerSpec(BaseModel):
    """What an opener opens and where it exists: the ask kind, the asking agent's paths (None for an ask no
    launched agent of a work item asks), whether its ask names a next agent, and whether it has a mode."""

    model_config = ConfigDict(frozen=True)

    kind: AskKind
    askers: tuple[AskerPath | None, ...]
    next_agent: bool = False
    #: The next agent writes code, so a Codex engine Project mode that skips asks applies to its start.
    next_writes_code: bool = False
    modes: tuple[Mode, ...] = CROSSED_MODES
    #: The paths the next agent's proposal may name, for a next-agent ask.
    next_paths: tuple[StartPath, ...] = CROSSED_START_PATHS
    #: The status and refusal code the head's route gives a ``by_auto`` send that Auto declines: Auto's own refusal
    #: where the answer's body takes the mark and its route reaches Auto's check, else the route's own refusal.
    #: ``as_click``: the route refuses the ask to every answer from the Inbox, the click's too, before it reads the
    #: body, so the send is refused exactly as the click is.
    declined: tuple[int, str] | Literal["as_click"] = (409, "auto_declined")


SPECS: dict[Opener, OpenerSpec] = {
    "hand_off_review": OpenerSpec(kind="next_agent", askers=EVERY_PATH, next_agent=True, next_writes_code=True),
    "sign_off_opens_answer": OpenerSpec(kind="next_agent", askers=EVERY_PATH, next_agent=True),
    "sign_off_opens_build": OpenerSpec(kind="next_agent", askers=EVERY_PATH, next_agent=True, next_writes_code=True),
    "ended": OpenerSpec(kind="next_agent", askers=EVERY_PATH),
    # An ended card's Start, which Auto never sends.
    "ended_start": OpenerSpec(kind="next_agent", askers=("claude_mindshub",), modes=("auto",)),
    "run_again": OpenerSpec(kind="next_agent", askers=EVERY_PATH, next_agent=True),
    "send_back": OpenerSpec(kind="next_agent", askers=EVERY_PATH, next_agent=True),
    "page_next": OpenerSpec(kind="next_agent", askers=EVERY_PATH, next_agent=True, next_writes_code=True),
    # A first agent's proposal's Start body (``FactoryProposalStart``) takes no mark.
    "coordinator_proposal": OpenerSpec(kind="next_agent", askers=(None,), next_agent=True, declined=(422, "Invalid answer for this ask")),
    "reopened_start": OpenerSpec(kind="next_agent", askers=("claude_mindshub",), next_agent=True,
                                 next_writes_code=True),
    "auto_sign_off_opens_review": OpenerSpec(kind="next_agent", askers=("claude_mindshub",), next_agent=True,
                                             next_writes_code=True, modes=("auto",)),
    # A coordinator's card routes only a Start on Claude Code.
    "routed_proposal": OpenerSpec(kind="next_agent", askers=("claude_mindshub",), next_agent=True, modes=("auto",),
                                  next_paths=("claude_mindshub",)),
    "start_work_sign_off": OpenerSpec(kind="sign_off", askers=EVERY_PATH),
    "build_sign_off": OpenerSpec(kind="sign_off", askers=EVERY_PATH),
    "debug_sign_off": OpenerSpec(kind="sign_off", askers=EVERY_PATH),
    "review_sign_off": OpenerSpec(kind="sign_off", askers=EVERY_PATH),
    "page_sign_off": OpenerSpec(kind="sign_off", askers=EVERY_PATH),
    "pr_review_sign_off": OpenerSpec(kind="sign_off", askers=("claude_mindshub",)),
    "claude_plan_hook": OpenerSpec(kind="plan_review", askers=CLAUDE_PATHS),
    "review_plan_hook": OpenerSpec(kind="plan_review", askers=CLAUDE_PATHS),
    "debug_plan_hook": OpenerSpec(kind="plan_review", askers=CLAUDE_PATHS),
    "pr_review_plan_hook": OpenerSpec(kind="plan_review", askers=("claude_mindshub",)),
    "restart_plan_hook": OpenerSpec(kind="plan_review", askers=("claude_mindshub",)),
    "start_work_plan_hook": OpenerSpec(kind="plan_review", askers=CLAUDE_PATHS),
    "answer_plan_hook": OpenerSpec(kind="plan_review", askers=CLAUDE_PATHS),
    # A subagent's dialog answers only in the tab.
    "subagent_plan_hook": OpenerSpec(kind="plan_review", askers=CLAUDE_PATHS, declined="as_click"),
    "second_plan_hook": OpenerSpec(kind="plan_review", askers=CLAUDE_PATHS),
    "split_build_plan": OpenerSpec(kind="plan_review", askers=EVERY_PATH),
    "codex_writer_plan": OpenerSpec(kind="plan_review", askers=CODEX_PATHS),
    "debug_codex_plan": OpenerSpec(kind="plan_review", askers=CODEX_PATHS),
    "review_codex_plan": OpenerSpec(kind="plan_review", askers=CODEX_PATHS),
    "ask_user_suggested": OpenerSpec(kind="question", askers=ASK_USER_PATHS),
    "ask_user_plain": OpenerSpec(kind="question", askers=ASK_USER_PATHS),
    # A secret question answers only where its agent runs.
    "ask_user_secret": OpenerSpec(kind="question", askers=ASK_USER_PATHS, declined="as_click"),
    "claude_question_hook": OpenerSpec(kind="question", askers=CLAUDE_PATHS),
    # An MCP server's form answers only in the tab.
    "mcp_elicitation": OpenerSpec(kind="question", askers=CLAUDE_PATHS, declined="as_click"),
    # The Factory route sends an Anton card to its chat before it reads the body, which takes no mark there.
    "anton_approval_card": OpenerSpec(kind="question", askers=("anton",), declined=(422, "anton_answers_in_chat")),
    "library_page_question": OpenerSpec(kind="question", askers=("claude_mindshub",)),
    # A permission's body (``PermissionAnswer``) takes no mark.
    "bash_permission": OpenerSpec(kind="permission", askers=CLAUDE_PATHS, declined=(422, "Invalid answer for this ask")),
    "git_push_permission": OpenerSpec(kind="permission", askers=CLAUDE_PATHS, declined=(422, "Invalid answer for this ask")),
    "linear_tool_permission": OpenerSpec(kind="permission", askers=CLAUDE_PATHS, declined=(422, "Invalid answer for this ask")),
    # A draft PR's body (``ReachesPeopleAnswer``) takes no mark.
    "draft_pr_hook": OpenerSpec(kind="reaches_people", askers=CLAUDE_PATHS, declined=(422, "Invalid answer for this ask")),
    # Each ask that reaches other people beyond the draft PR goes through its tool's own Claude Code ask. A
    # permission's body takes no mark where the Inbox answers it; a tool whose input the card can't show answers
    # only in the tab.
    "linear_ticket_create": OpenerSpec(kind="permission", askers=CLAUDE_PATHS, declined=(422, "Invalid answer for this ask")),
    "linear_sub_issues": OpenerSpec(kind="permission", askers=CLAUDE_PATHS, declined=(422, "Invalid answer for this ask")),
    "review_push_fixes": OpenerSpec(kind="permission", askers=CLAUDE_PATHS, declined=(422, "Invalid answer for this ask")),
    "ask_for_reviews": OpenerSpec(kind="permission", askers=CLAUDE_PATHS, declined=(422, "Invalid answer for this ask")),
    "pr_review_post_comments": OpenerSpec(kind="permission", askers=CLAUDE_PATHS, declined=(422, "Invalid answer for this ask")),
    "drafted_message": OpenerSpec(kind="permission", askers=CLAUDE_PATHS, declined=(422, "Invalid answer for this ask")),
    # A Codex engine approval's body (``PermissionAnswer``) takes no mark.
    "engine_approval": OpenerSpec(kind="permission", askers=("codex_engine",), modes=("auto",),
                                  declined=(422, "Invalid answer for this ask")),
    # A session close's answer body takes no mark.
    "session_close": OpenerSpec(kind="session_close", askers=("claude_mindshub",), declined=(422, "Invalid answer for this ask")),
    # The coordinator lifecycle route's body (``LifecycleAction``) takes no mark.
    "coordinator_replace": OpenerSpec(kind="coordinator_replace", askers=(None,), modes=("manual",),
                                      declined=(422, "invalid launch request")),
    "coordinator_restart": OpenerSpec(kind="coordinator_restart", askers=(None,), modes=("manual",),
                                      declined=(422, "invalid launch request")),
    # A rule proposal's body (``RuleAnswer``) takes no mark. The broker opens the stored proposal before it reads
    # the body, and this ask holds none, so the click and Auto's send are refused alike.
    "rule_proposal": OpenerSpec(kind="rule_proposal", askers=("claude_mindshub",),
                                declined=(409, "proposal_unavailable")),
    # A change card's body (``ChangeAnswer``) takes no mark.
    "work_item_change": OpenerSpec(kind="work_item_change", askers=("claude_mindshub",), declined=(422, "Invalid answer for this ask")),
    # A memory change's body (``MemoryChangeAnswer``) takes no mark.
    "memory_change": OpenerSpec(kind="memory_change", askers=(None,), declined=(422, "Invalid answer for this ask")),
}


class AutoCell(BaseModel):
    """One ask opener, the asking agent's path, the next agent's path for a next-agent ask, the work item's mode, and
    a setting that must make Auto wait."""

    model_config = ConfigDict(frozen=True)

    opener: Opener
    asker: AskerPath | None
    next_path: StartPath | None = None
    #: The person's own picks for the next agent (the kind's row the ask opens on), for a next-agent ask.
    prefill: StartPath | None = None
    mode: Mode
    setting: Setting = "none"
    variant: Variant = "none"


#: The writers' Codex plans, each on the engine's Project mode.
CODEX_PLANS: tuple[Opener, ...] = ("split_build_plan", "codex_writer_plan", "debug_codex_plan", "review_codex_plan")


def _settings(spec: OpenerSpec, opener: Opener, asker: AskerPath | None, next_path: StartPath | None) -> list[Setting]:
    """The settings that apply to a cell across the matrix: each runs in Auto alone."""
    applies: list[Setting] = []
    if next_path == "claude_mindshub":
        applies += ["claude_skips", "claude_unreadable"]
    if (next_path == "codex_engine" and (spec.next_writes_code or opener == "sign_off_opens_answer")) or (
            opener in CODEX_PLANS and asker == "codex_engine"):
        applies.append("engine_skips")
    return applies


#: The openers whose ask an agent's suggestion may move off the person's own picks: a hand-off's, and the ask the
#: Sign off before it opens.
SUGGESTING_OPENERS: tuple[Opener, ...] = ("hand_off_review", "sign_off_opens_answer", "sign_off_opens_build")
#: Everything on Claude · MindsHub, in Auto: the ask Auto answers that the targeted cells change one thing of.
ON_HUB = {"asker": "claude_mindshub", "mode": "auto"}
HUB_START = {**ON_HUB, "next_path": "claude_mindshub", "prefill": "claude_mindshub"}


def _targeted() -> Iterator[AutoCell]:
    """The cells that change one thing of an ask Auto answers, beyond the matrix."""
    for variant in ("claude_own_pick", "ultracode", "other_effort", "start_line", "relaunched_own",
                    "manual_before_launch"):
        yield AutoCell(opener="hand_off_review", **HUB_START, variant=variant)
    yield AutoCell(opener="ask_user_suggested", **ON_HUB, variant="other_option")
    for variant in ("restart", "note"):
        yield AutoCell(opener="claude_plan_hook", **ON_HUB, variant=variant)
    yield AutoCell(opener="build_sign_off", **ON_HUB, variant="send_back")
    for opener in ("ask_user_suggested", "claude_plan_hook", "build_sign_off"):
        yield AutoCell(opener=opener, **ON_HUB, variant="earlier_agent")
    # A relaunch withdraws its agent's open dialogs and questions, so only a hand-off and a sign-off outlive it.
    yield AutoCell(opener="build_sign_off", **ON_HUB, variant="relaunched_own")
    # A mode switched twice once the ask opened.
    yield AutoCell(opener="hand_off_review", **{**HUB_START, "mode": "auto_manual_auto"})
    for opener in ("ask_user_suggested", "claude_plan_hook", "build_sign_off"):
        yield AutoCell(opener=opener, **{**ON_HUB, "mode": "auto_manual_auto"})
    # The second member of each settings family, on Build's hand-off to Review, and its Codex plans.
    for setting in ("claude_dont_ask", "claude_auto_mode_disabled"):
        yield AutoCell(opener="hand_off_review", **HUB_START, setting=setting)
    yield AutoCell(opener="hand_off_review", **{**HUB_START, "next_path": "codex_engine", "prefill": "codex_engine"},
                   setting="engine_workspace")
    for opener in CODEX_PLANS:
        for setting in ("engine_workspace", "engine_ask_first"):
            yield AutoCell(opener=opener, asker="codex_engine", mode="auto", setting=setting)
    # The shipped picks with no saved row: Claude on the person's own sign-in.
    yield AutoCell(opener="hand_off_review", **{**HUB_START, "prefill": None})
    # A next-agent ask whose card warns that the hosted Claude setting skips asks (``dontAsk``).
    for opener in ("sign_off_opens_answer", "sign_off_opens_build"):
        yield AutoCell(opener=opener, **HUB_START, setting="claude_dont_ask")
    # A question behind an older question of its agent, which holds its answers in the Inbox until it closes.
    yield AutoCell(opener="ask_user_suggested", **ON_HUB, variant="behind_older_ask")
    # Claude Code's permission dialog beside an older dialog for another command, beside an older question, and
    # behind its twin; and Claude Code's question behind an older question with a dialog between.
    for variant in ("beside_older_permission", "beside_older_question", "behind_older_ask"):
        yield AutoCell(opener="bash_permission", **ON_HUB, variant=variant)
    yield AutoCell(opener="claude_question_hook", **ON_HUB, variant="behind_older_ask")
    # Claude Code's question and plan beside an older dialog, which no longer holds them.
    for opener in ("claude_question_hook", "claude_plan_hook"):
        yield AutoCell(opener=opener, **ON_HUB, variant="beside_older_permission")
    # A Codex engine's approval behind the engine's own question, and an Anton card behind an older one.
    yield AutoCell(opener="engine_approval", asker="codex_engine", mode="auto", variant="behind_older_ask")
    yield AutoCell(opener="anton_approval_card", asker="anton", mode="auto", variant="behind_older_ask")
    # A next-agent ask that the person's change of the work item's repositories opened again while it waited.
    yield AutoCell(opener="hand_off_review", **HUB_START, variant="edited_while_waiting")
    # A question asked again after Cowork restarted: one first opened in Auto, and one that was open when the person
    # switched to Auto.
    for mode in ("auto", "auto_after"):
        yield AutoCell(opener="ask_user_suggested", asker="claude_mindshub", mode=mode,
                       variant="asked_again_after_restart")
    yield from _anton_cells()


#: Anton as the next agent, on the person's own Anton picks.
ANTON_START = {**ON_HUB, "next_path": "anton", "prefill": "anton"}


def _anton_cells() -> Iterator[AutoCell]:
    """Anton as the next agent and as the agent that asks, beside the members Auto allows."""
    # Review writes code: each member of the server's own write approval, and Anton on the person's own key.
    for setting in ("anton_write_all", "anton_write_own", "anton_write_off", "anton_write_unreadable", "anton_own_key"):
        yield AutoCell(opener="hand_off_review", **ANTON_START, setting=setting)
    yield AutoCell(opener="hand_off_review", **{**ANTON_START, "mode": "manual"}, setting="anton_write_all")
    for variant in ("other_effort", "start_line"):
        yield AutoCell(opener="hand_off_review", **ANTON_START, setting="anton_write_all", variant=variant)
    # Answer writes no code, but any Anton agent can run a cell that writes. The person's own key moves it off
    # MindsHub.
    for setting in ("none", "anton_write_all", "anton_write_off", "anton_own_key"):
        yield AutoCell(opener="sign_off_opens_answer", **ANTON_START, setting=setting)
    # A suggestion that moves a writer and an agent that writes no code onto Anton from the person's own picks on
    # Claude · MindsHub or Codex · MindsHub, under write approval on, off and unreadable, and on the person's own key.
    for opener in ("hand_off_review", "sign_off_opens_answer"):
        for prefill in ("claude_mindshub", "codex_engine"):
            for setting in ("anton_write_all", "anton_write_off", "anton_write_unreadable", "anton_own_key"):
                yield AutoCell(opener=opener, **{**ANTON_START, "prefill": prefill}, setting=setting)
    # Anton asks: its hand-off and its sign-off once its turns move onto the person's own key.
    yield AutoCell(opener="hand_off_review", asker="anton", next_path="claude_mindshub", prefill="claude_mindshub",
                   mode="auto", setting="anton_own_key")
    yield AutoCell(opener="build_sign_off", asker="anton", mode="auto", setting="anton_own_key")


def _cells() -> Iterator[AutoCell]:
    for opener, spec in SPECS.items():
        for asker in spec.askers:
            for next_path in spec.next_paths if spec.next_agent else (None,):
                for mode in spec.modes:
                    yield AutoCell(opener=opener, asker=asker, next_path=next_path, prefill=next_path, mode=mode)
                for setting in _settings(spec, opener, asker, next_path):
                    yield AutoCell(opener=opener, asker=asker, next_path=next_path, prefill=next_path, mode="auto",
                                   setting=setting)
    # A suggestion that moves the next agent off the person's own picks, from an agent on MindsHub, in Auto.
    for opener in SUGGESTING_OPENERS:
        for prefill in CROSSED_START_PATHS:
            for next_path in CROSSED_START_PATHS:
                if next_path != prefill:
                    yield AutoCell(opener=opener, asker="claude_mindshub", next_path=next_path, prefill=prefill,
                                   mode="auto")
    yield from _targeted()


CELLS: list[AutoCell] = list(_cells())
#: The cells that run in one Cowork home: each opener's.
CELL_GROUPS: dict[Opener, list[AutoCell]] = {opener: [cell for cell in CELLS if cell.opener == opener]
                                             for opener in OPENERS}


def cell_id(cell: AutoCell) -> str:
    return ":".join((cell.opener, cell.asker or "-", cell.next_path or "-", cell.prefill or "-", cell.mode,
                     cell.setting, cell.variant))


class AskAfter(BaseModel):
    """The ask's state after a send."""

    model_config = ConfigDict(frozen=True)

    state: str
    decision: str | None = None
    go_by: str | None = None
    answered_in: str | None = None
    #: Whether the answer went out to the agent (``sent_at``).
    sent: bool = False


class SendResult(BaseModel):
    """One send's status, its refusal code (None when accepted), the ask after it, and for a Claude Code dialog the
    decision its hook gave the agent."""

    model_config = ConfigDict(frozen=True)

    status: int
    reason: str | None = None
    ask: AskAfter | None = None
    delivered: dict | None = None


class AutoOutcome(BaseModel):
    """What one cell did. ``kind`` is the kind of ask the opener opened, None when it opened none, and then neither
    copy sends anything."""

    model_config = ConfigDict(frozen=True)

    cell: AutoCell
    kind: str | None
    click: SendResult | None = None
    #: Whether the snapshot served the second copy's card, whose ``auto`` the cell reads.
    carded: bool = False
    #: Whether the snapshot showed that card held behind an older ask of its agent (``OpenAsk.queue_blocked``).
    held: bool = False
    #: The answer the snapshot offered for Auto, as the snapshot serves it, or None.
    offered: dict | None = None
    auto: SendResult | None = None
    #: The go the ``by_auto`` send left on the ask, without its ids.
    go_pick: dict | None = None
    #: For Build's Start: whether the ``by_auto`` send made the work item's branch.
    branch: bool | None = None
    #: For ``manual_before_launch``: the launch's go check once the item went back to Manual.
    launch: SendResult | None = None
    #: The lines of the work item's Auto decision log after the ``by_auto`` send, without their times.
    log: list[str] = []


class AutoOutcomes(BaseModel):
    """A fixture: every cell's outcome in ``CELLS`` order, with the commit they ran at."""

    commit: str
    outcomes: list[AutoOutcome]

    def dump(self) -> str:
        """The fixture's JSON, one line per outcome, so a recapture's diff reads cell by cell."""
        lines = ",\n".join("  " + outcome.model_dump_json(exclude_defaults=True) for outcome in self.outcomes)
        return f'{{\n "commit": {json.dumps(self.commit)},\n "outcomes": [\n{lines}\n ]\n}}\n'


# The bench: one Cowork home for a group of cells, each copy on a work item of its own.


@dataclass
class Bench:
    web: httpx.AsyncClient
    db_uri: str
    project_id: str
    folder: Path
    #: The project's repository, which Build's Start branches in, when the group holds it.
    repository: Path | None = None


@dataclass(frozen=True)
class Planted:
    item_id: str
    session_id: str
    scope: SessionScope


@dataclass(frozen=True)
class Send:
    """One request a click or Auto sends."""

    path: str
    body: dict | None
    #: The branch Build's Start names.
    branch: str | None = None


@dataclass(frozen=True)
class Opened:
    """The ask an opener opened, the work item whose mode and log the cell reads, the copy's answer route, and for a
    Claude Code dialog the hook's wait for its answer. ``again``, for ``asked_again_after_restart``, restarts
    Cowork and has the agent ask again, and answers the ask its retry opened."""

    ask_id: str | None
    item_id: str | None
    answer: Callable[[AskRow, bool], Send] | None = None
    wait: object | None = None
    again: Callable[[], "Opened"] | None = None


def _launch(bench: Bench, *, item_id: str | None, session_id: str, asker: AskerPath, flow_agent: FlowAgent,
            conversation: str | None = None) -> int:
    """The launcher's ``session.launching`` of ``flow_agent`` on ``asker``'s path, at high effort on every harness:
    the launcher records the effort its go picked (``launches.go_write_in_transaction``), and each go here picks
    high. Answers its seq."""
    harness, launch_mode = HARNESS_OF[asker]
    model = "claude-opus-5-5" if harness == "claude_code" else None
    pick = events.HarnessPick(harness=harness, mode="manual", launch_mode=launch_mode, model=model)
    return append_event(db_uri=bench.db_uri, event=events.SessionLaunching(
        user_id=OWNER, project_id=bench.project_id, session_id=session_id,
        harness_session_id=conversation or session_id, work_item_id=item_id, harness=harness, source="launcher",
        data=events.SessionLaunchingData(
            name=f"{flow_agent}-{session_id[:8]}", flow_agent=flow_agent, launch_mode=launch_mode, mode="manual",
            model=model, effort="high",
            harness_version=CLAUDE_VERSION if harness == "claude_code" else None, launch=launch_pick(launched=pick),
            started_by="user",
        ),
    )).row.seq


def _new_item(bench: Bench, kind: WorkKind) -> str:
    with write_transaction(db_uri=bench.db_uri) as db:
        item = create_work_item_in_transaction(session=db, owner_user_id=OWNER, project_id=bench.project_id,
                                               item=WorkItemCreate(title=TITLE, work_kind=kind))
    assert item.notes_page_id is not None
    publish_pending_page(db_uri=bench.db_uri, page_id=item.notes_page_id)
    return item.id


def plant(bench: Bench, *, kind: WorkKind, flow_agent: FlowAgent, asker: AskerPath, item_id: str | None = None,
          ) -> Planted:
    """The agent ``flow_agent`` on ``asker``'s path, joined to a new work item of ``kind`` (or to ``item_id``) as a
    go joins it."""
    item_id = item_id or _new_item(bench, kind)
    session_id = str(uuid4())
    start_work_item(db_uri=bench.db_uri, owner_user_id=OWNER, work_item_id=item_id, session_id=session_id,
                    flow_step=flow_agent, launch_id=f"go-{session_id}", start_line="Go on with the work item.")
    seq = _launch(bench, item_id=item_id, session_id=session_id, asker=asker, flow_agent=flow_agent)
    harness, launch_mode = HARNESS_OF[asker]
    return Planted(item_id=item_id, session_id=session_id, scope=SessionScope(
        db_uri=bench.db_uri, user_id=OWNER, project_id=bench.project_id, work_item_id=item_id, harness=harness,
        flow_agent=flow_agent, launch_mode=launch_mode, launch_seq=seq,
    ))


def set_mode(bench: Bench, item_id: str, mode: Mode | Literal["back_to_manual"]) -> None:
    """Put the work item in Auto, or back in Manual, with the ``work_item.changed`` event the head's PATCH records.
    A cell's mode other than Auto opens its ask in Manual."""
    if mode not in ("auto", "back_to_manual"):
        return

    def apply(db, row) -> None:
        row.mode = "auto" if mode == "auto" else "manual"

    work_items._change(db_uri=bench.db_uri, owner_user_id=OWNER, work_item_id=item_id, apply=apply)


def _opening_mode(cell: AutoCell) -> Mode:
    """The mode the cell's ask opens in."""
    return "auto" if cell.mode in ("auto", "auto_manual_auto") else "manual"


def _row(bench: Bench, ask_id: str) -> AskRow:
    with read_transaction(db_uri=bench.db_uri) as db:
        row = db.get(AskRow, ask_id)
    assert row is not None
    return row


def _edit_row(bench: Bench, ask_id: str, **columns) -> None:
    with write_transaction(db_uri=bench.db_uri) as db:
        row = db.get(AskRow, ask_id)
        for name, value in columns.items():
            setattr(row, name, value)
        db.add(row)


def _recommended(cell: AutoCell) -> dict:
    """The picks the agent that hands off suggests for the next agent when the cell's next agent runs off the
    person's own picks; nothing else."""
    if cell.next_path is None or cell.next_path == cell.prefill or cell.opener not in SUGGESTING_OPENERS:
        return {}
    pick = START_PICKS[cell.next_path]
    return {"recommended_harness": pick["harness"], "recommended_effort": pick["effort"],
            **({"recommended_model": pick["model"]} if pick["model"] else {})}


def _done(planted: Planted, args: StepDoneInput) -> str | None:
    """The agent's ``step_done``, as its MCP call makes it; the ask it opened or filled."""
    try:
        receipt = step_done(session_id=planted.session_id, scope=planted.scope, args=args)
    except Exception:  # noqa: BLE001 - a refusal opens no ask, which the outcome records
        return None
    return receipt.get("gate_ask_id") if isinstance(receipt, dict) else None


async def _click(bench: Bench, ask_id: str, decision: str, **fields) -> bool:
    """A click on a setup ask through the answer route."""
    row = _row(bench, ask_id)
    answered = await bench.web.post(f"/api/v1/factory/asks/{ask_id}/answer", headers=START,
                                    json={"decision": decision, "opened_seq": row.opened_seq, **fields})
    return answered.status_code == 200


def _newest_open(bench: Bench, item_id: str, kind: str) -> str | None:
    with read_transaction(db_uri=bench.db_uri) as db:
        rows = db.exec(select(AskRow).where(AskRow.work_item_id == item_id, AskRow.state == "open",
                                            AskRow.kind == kind)).all()
    return max(rows, key=lambda row: row.opened_seq).ask_id if rows else None


def _answer_path(ask_id: str) -> str:
    return f"/api/v1/factory/asks/{ask_id}/answer"


def _marked(body: dict, by_auto: bool) -> dict:
    return {**body, "by_auto": True} if by_auto else body


# The answers each family of ask takes. ``by_auto`` marks the second copy's send.


def _start_pick(bench: Bench, row: AskRow) -> dict:
    """The picks the ask's proposal opened on, with the Codex engine mode its card shows, as the window sends them."""
    proposal = row.proposal or {}
    pick = {name: proposal.get(name) for name in ("harness", "launch_mode", "model", "effort", "ultracode")}
    if pick["harness"] == "codex_engine":
        state = read_factory_state(db_uri=bench.db_uri, owner_user_id=OWNER)
        card = next((ask for ask in state.open_asks if ask.ask_id == row.ask_id), None)
        if card is not None and card.permission is not None:
            pick["engine_permission_mode"] = card.permission.engine_mode.value
    return pick


def _start(bench: Bench, **fields) -> Callable[[AskRow, bool], Send]:
    def answer(row: AskRow, by_auto: bool) -> Send:
        return Send(_answer_path(row.ask_id), _marked(
            {"decision": "start", "opened_seq": row.opened_seq, "pick": _start_pick(bench, row), **fields}, by_auto))
    return answer


def _branch_start(bench: Bench) -> Callable[[AskRow, bool], Send]:
    """Build's Start, which makes its branch first, through the branch route, as ``_branch_start`` in
    test_handoff_answers.py sends it."""
    def answer(row: AskRow, by_auto: bool) -> Send:
        approval = _marked({"decision": "start", "opened_seq": row.opened_seq, "pick": _start_pick(bench, row)},
                           by_auto)
        name = f"auto-{uuid4().hex[:12]}"
        return Send(f"{FACTORY_WORK_ITEMS_PATH}/{row.work_item_id}/branch", {
            "ask_id": row.ask_id, "flow_agent": "build", "name": name, "environment": {}, "approval": approval,
        }, branch=name)
    return answer


def _decision(decision: str, **fields) -> Callable[[AskRow, bool], Send]:
    def answer(row: AskRow, by_auto: bool) -> Send:
        return Send(_answer_path(row.ask_id), _marked(
            {"decision": decision, "opened_seq": row.opened_seq, **fields}, by_auto))
    return answer


def _body(body: dict, *, auto_body: dict | None = None) -> Callable[[AskRow, bool], Send]:
    """A body with no ``opened_seq``: the broker's kinds. ``auto_body`` is Auto's, where it differs."""
    def answer(row: AskRow, by_auto: bool) -> Send:
        return Send(_answer_path(row.ask_id), _marked(auto_body if by_auto and auto_body else body, by_auto))
    return answer


def _option(option: str) -> dict:
    return {"answers": [{"index": 0, "values": [option]}]}


def _text() -> dict:
    return {"answers": [{"index": 0, "text": TYPED}]}


# The openers. Each opens one ask on a fresh work item of its own and answers what the cell sends.


Open = Callable[[Bench, AutoCell], Awaitable[Opened]]


def _asker(cell: AutoCell) -> AskerPath:
    assert cell.asker is not None
    return cell.asker


def _with_next_path(bench: Bench, ask_id: str | None, cell: AutoCell) -> None:
    """Write the next agent's path into the open ask's proposal, as the person's own picks or the agent's suggestion
    leave it. A suggestion onto Anton stays as ``step_done`` opened it: from the person's picks on Claude ·
    MindsHub or Codex · MindsHub it opens on exactly ``START_PICKS["anton"]`` (``suggested_picks.suggested_pick``),
    so a suggestion that doesn't reach the card shows as a start on the person's own picks."""
    if ask_id is None or cell.next_path is None or (cell.next_path == "anton" and _recommended(cell)):
        return
    row = _row(bench, ask_id)
    if row.proposal is None:
        return
    _edit_row(bench, ask_id, proposal={**row.proposal, **START_PICKS[cell.next_path]})


async def _hand_off_review(bench: Bench, cell: AutoCell) -> Opened:
    build = plant(bench, kind="feature", flow_agent="build", asker=_asker(cell))
    set_mode(bench, build.item_id, _opening_mode(cell))
    ask_id = _done(build, StepDoneInput(summary="Ready for Review.", next="review", **_recommended(cell)))
    return Opened(ask_id, build.item_id, _start(bench))


async def _signed_off_start_work(bench: Bench, cell: AutoCell, kind: WorkKind) -> tuple[Planted, str | None]:
    """Start work's sign-off on a work item of ``kind`` in the cell's mode, signed off by a click: the ask it opens."""
    start_work = plant(bench, kind=kind, flow_agent="start_work", asker=_asker(cell))
    set_mode(bench, start_work.item_id, _opening_mode(cell))
    sign_off = _done(start_work, StepDoneInput(agent_step="sign_off", summary=DRAFT, **_recommended(cell)))
    if sign_off is None or not await _click(bench, sign_off, "sign_off"):
        return start_work, None
    return start_work, _newest_open(bench, start_work.item_id, "next_agent")


async def _sign_off_opens_answer(bench: Bench, cell: AutoCell) -> Opened:
    start_work, ask_id = await _signed_off_start_work(bench, cell, "general")
    return Opened(ask_id, start_work.item_id, _start(bench))


async def _sign_off_opens_build(bench: Bench, cell: AutoCell) -> Opened:
    start_work, ask_id = await _signed_off_start_work(bench, cell, "feature")
    return Opened(ask_id, start_work.item_id, _branch_start(bench))


async def _ended_card(bench: Bench, cell: AutoCell, *, kind: WorkKind = "general",
                      flow_agent: FlowAgent = "start_work") -> tuple[Planted, str | None]:
    """``flow_agent``'s session on a work item of ``kind`` ends with no hand-off: the ended card it opens."""
    ended = plant(bench, kind=kind, flow_agent=flow_agent, asker=_asker(cell))
    set_mode(bench, ended.item_id, _opening_mode(cell))
    end_event(ended.scope, ended.session_id, "end_agent")
    return ended, _newest_open(bench, ended.item_id, "next_agent")


async def _ended(bench: Bench, cell: AutoCell) -> Opened:
    start_work, ask_id = await _ended_card(bench, cell)
    return Opened(ask_id, start_work.item_id, _decision("rerun"))


async def _ended_start(bench: Bench, cell: AutoCell) -> Opened:
    """Build's ended card, whose Start opens Review's ask. Plan's card takes only a Run again before its draft was
    signed off."""
    build, ask_id = await _ended_card(bench, cell, kind="feature", flow_agent="build")
    return Opened(ask_id, build.item_id, _decision("start"))


async def _run_again(bench: Bench, cell: AutoCell) -> Opened:
    start_work, ended = await _ended_card(bench, cell)
    if ended is None or not await _click(bench, ended, "rerun"):
        return Opened(None, start_work.item_id)
    return Opened(_newest_open(bench, start_work.item_id, "next_agent"), start_work.item_id, _start(bench))


async def _send_back(bench: Bench, cell: AutoCell) -> Opened:
    start_work = plant(bench, kind="general", flow_agent="start_work", asker=_asker(cell))
    set_mode(bench, start_work.item_id, _opening_mode(cell))
    sign_off = _done(start_work, StepDoneInput(agent_step="sign_off", summary=DRAFT))
    if sign_off is None or not await _click(bench, sign_off, "send_back", note=NOTE):
        return Opened(None, start_work.item_id)
    return Opened(_newest_open(bench, start_work.item_id, "next_agent"), start_work.item_id, _start(bench))


async def _page_gate(bench: Bench, cell: AutoCell, body: dict) -> tuple[Planted, str | None]:
    build = plant(bench, kind="feature", flow_agent="build", asker=_asker(cell))
    set_mode(bench, build.item_id, _opening_mode(cell))
    opened = await bench.web.post(f"{FACTORY_WORK_ITEMS_PATH}/{build.item_id}/gate", headers=START, json=body)
    return build, opened.json().get("gate_ask_id") if opened.status_code == 201 else None


async def _page_next(bench: Bench, cell: AutoCell) -> Opened:
    build, ask_id = await _page_gate(bench, cell, {})
    return Opened(ask_id, build.item_id, _start(bench))


async def _reopened_start(bench: Bench, cell: AutoCell) -> Opened:
    """Review's ask opened again after its Start, which a click recorded, failed to spawn, as a hosted tab's
    failed spawn opens it again (``reopen_launch_ask``, reason ``spawn_failed``)."""
    opened = await _hand_off_review(bench, cell)
    if opened.ask_id is None:
        return opened
    _with_next_path(bench, opened.ask_id, cell)
    started = await _send(bench, opened.ask_id, _start(bench)(_row(bench, opened.ask_id), False))
    if started.status != 200:
        return Opened(None, opened.item_id)
    with write_transaction(db_uri=bench.db_uri) as db:
        reopen_launch_ask(session=db, row=db.get(AskRow, opened.ask_id), reason="spawn_failed")
    return opened


def _coordinator(bench: Bench) -> str:
    """A coordinator's session, launched on Claude · MindsHub."""
    session_id = str(uuid4())
    _launch(bench, item_id=None, session_id=session_id, asker="claude_mindshub", flow_agent="coordinator")
    return session_id


def _propose(bench: Bench, item_id: str, flow_agent: FlowAgent) -> str:
    return propose_agent(
        db_uri=bench.db_uri, owner=OWNER, project_id=bench.project_id, proposed_by_session_id=_coordinator(bench),
        proposed_by_name="coord-alpha",
        proposal=AgentProposal(flow_agent=flow_agent, work_item_id=item_id, start_line="Work on the login test."),
    ).ask_id


async def _coordinator_proposal(bench: Bench, cell: AutoCell) -> Opened:
    """A coordinator's proposal of Start work on a draft, opened once the draft is in the cell's mode."""
    with write_transaction(db_uri=bench.db_uri) as db:
        item = create_work_item_in_transaction(session=db, owner_user_id=OWNER, project_id=bench.project_id,
                                               item=WorkItemCreate(title=TITLE, work_kind="tests"))
    set_mode(bench, item.id, _opening_mode(cell))
    # A proposal no hand-off opened starts with the window's memory reading.
    return Opened(_propose(bench, item.id, "start_work"), item.id, _start(bench, memory_level=None))


async def _routed_proposal(bench: Bench, cell: AutoCell) -> Opened:
    """Build's hand-off to Review, answered from a coordinator's proposal of Review on the same work item: its card's
    Start names that proposal, at the line the card shows."""
    opened = await _hand_off_review(bench, cell)
    if opened.ask_id is None or opened.item_id is None:
        return opened
    proposal_ask = _propose(bench, opened.item_id, "review")
    routed = _row(bench, proposal_ask)

    def answer(row: AskRow, by_auto: bool) -> Send:
        link = {"ask_id": routed.ask_id, "opened_seq": routed.opened_seq}
        return Send(_answer_path(row.ask_id), _marked({
            "decision": "start", "opened_seq": row.opened_seq, "pick": _start_pick(bench, row),
            "start_line": (routed.proposal or {}).get("start_line"), "coordinator_proposal": link,
        }, by_auto))

    return Opened(opened.ask_id, opened.item_id, answer)


async def _auto_sign_off_opens_review(bench: Bench, cell: AutoCell) -> Opened:
    """The ask Build's Sign off opens, signed off by Auto where Auto signs off, else by a click."""
    build = plant(bench, kind="feature", flow_agent="build", asker=_asker(cell))
    set_mode(bench, build.item_id, _opening_mode(cell))
    sign_off = _done(build, StepDoneInput(agent_step="sign_off", summary=DRAFT))
    if sign_off is None:
        return Opened(None, build.item_id)
    row = _row(bench, sign_off)
    body = {"decision": "sign_off", "opened_seq": row.opened_seq}
    signed = await bench.web.post(_answer_path(sign_off), headers=START, json={**body, "by_auto": True})
    if signed.status_code != 200 and not await _click(bench, sign_off, "sign_off"):
        return Opened(None, build.item_id)
    return Opened(_newest_open(bench, build.item_id, "next_agent"), build.item_id, _start(bench))



async def _agent_sign_off(bench: Bench, cell: AutoCell, kind: WorkKind, agent: FlowAgent) -> Opened:
    planted = plant(bench, kind=kind, flow_agent=agent, asker=_asker(cell))
    set_mode(bench, planted.item_id, _opening_mode(cell))
    # Review reports no high finding open, which Auto needs to sign it off. The base's ``step_done`` took no count.
    count = {"open_high_findings": 0} if agent == "review" and "open_high_findings" in StepDoneInput.model_fields else {}
    ask_id = _done(planted, StepDoneInput(agent_step="sign_off", summary=DRAFT, **count))
    if cell.variant == "send_back":
        # Auto's send says Send back, which only a click may answer.
        def answer(row: AskRow, by_auto: bool) -> Send:
            decision = "send_back" if by_auto else "sign_off"
            return Send(_answer_path(row.ask_id), _marked(
                {"decision": decision, "opened_seq": row.opened_seq, **({"note": NOTE} if by_auto else {})}, by_auto))
        return Opened(ask_id, planted.item_id, answer)
    return Opened(ask_id, planted.item_id, _decision("sign_off"))


async def _page_sign_off(bench: Bench, cell: AutoCell) -> Opened:
    build, ask_id = await _page_gate(bench, cell, {"kind": "sign_off"})
    if ask_id is not None:
        # Build's report fills the sign-off the page opened.
        _done(build, StepDoneInput(agent_step="sign_off", summary=DRAFT))
    return Opened(ask_id, build.item_id, _decision("sign_off"))


#: The engine mode a writer's go recorded under each setting, and whether the go picked Ask in the Inbox.
ENGINE_GO: dict[Setting, tuple[PermissionMode, bool]] = {
    "engine_skips": (PermissionMode.full_access, False), "engine_workspace": (PermissionMode.workspace, False),
    "engine_ask_first": (PermissionMode.full_access, True),
}


def _go(bench: Bench, *, item_id: str, session_id: str, pick: GoPick) -> None:
    """The go that started ``session_id`` on ``pick``, recorded on a stored hand-off ask as a click's start leaves
    it once its agent launched."""
    store = Store(db_uri=bench.db_uri, project_id=bench.project_id, work_item_id=item_id)
    ask_id = open_ask(store, None, "next_agent")
    now = datetime.now(UTC)
    _edit_row(bench, ask_id, state="answered", decision="start", go_pick=pick.model_dump(mode="json"),
              go_by="click", go_recorded_at=now, go_used_at=now, launch_session_id=session_id)


def _engine_go(bench: Bench, writer: Planted, cell: AutoCell, flow_agent: FlowAgent) -> None:
    """The go that started a Codex · MindsHub writer, in the engine mode its Project showed."""
    mode, ask_first = ENGINE_GO.get(cell.setting, (PermissionMode.supervised, False))
    _go(bench, item_id=writer.item_id, session_id=writer.session_id, pick=GoPick(
        flow_agent=flow_agent, harness="codex_engine", effort="high", mode="manual", engine_permission_mode=mode,
        ask_first=ask_first))


def _build_writer(bench: Bench, cell: AutoCell, flow_agent: FlowAgent = "build", kind: WorkKind = "feature",
                  ) -> Planted:
    build = plant(bench, kind=kind, flow_agent=flow_agent, asker=_asker(cell))
    if cell.asker == "codex_engine":
        _engine_go(bench, build, cell, flow_agent)
    set_mode(bench, build.item_id, _opening_mode(cell))
    return build


async def _split_build_plan(bench: Bench, cell: AutoCell) -> Opened:
    build = _build_writer(bench, cell)
    part = ProposedPart(label="Retry", behavior="The sync job retries once.", low_hours=1, high_hours=2,
                        repository_ids=[])
    ask_id = _done(build, StepDoneInput(agent_step="plan", summary=PLAN, parts=[part]))
    return Opened(ask_id, build.item_id, _decision("approve_review_edits"))


#: Each Codex writer's own unsplit plan: the writer, its work item's kind, and its plan step.
CODEX_WRITER_PLANS: dict[Opener, tuple[FlowAgent, WorkKind, str]] = {
    "codex_writer_plan": ("build", "feature", "plan"), "debug_codex_plan": ("debug", "debug", "plan_fix"),
    "review_codex_plan": ("review", "feature", "fix_plan"),
}


async def _codex_writer_plan(bench: Bench, cell: AutoCell) -> Opened:
    flow_agent, kind, step = CODEX_WRITER_PLANS[cell.opener]
    writer = _build_writer(bench, cell, flow_agent, kind)
    ask_id = _done(writer, StepDoneInput(agent_step=step, summary=PLAN))
    return Opened(ask_id, writer.item_id, _decision("approve_review_edits"))


async def _ask_user(bench: Bench, cell: AutoCell) -> Opened:
    """``ask_user`` as the MCP tool opens it."""
    agent = plant(bench, kind="general", flow_agent="start_work", asker=_asker(cell))
    set_mode(bench, agent.item_id, _opening_mode(cell))
    arguments: dict = {"question": QUESTION, "options": OPTIONS}
    if cell.opener != "ask_user_plain":
        arguments["suggested"] = OPTIONS[1]
    calls = question_calls(db_uri=bench.db_uri)
    request = QuestionRequest(client="cowork-test", request_id=uuid4().hex, retry=False)
    try:
        if cell.variant == "behind_older_ask":
            # The agent's older question, still open, holds this one's answers in the Inbox until it closes.
            calls.open(session_id=agent.session_id, scope=agent.scope,
                       request=QuestionRequest(client="cowork-test", request_id=uuid4().hex, retry=False),
                       args=QuestionInput(question="Which job should retry?", options=OPTIONS))
        wait = calls.open(session_id=agent.session_id, scope=agent.scope, request=request,
                          args=QuestionInput(**arguments))
    except Exception:  # noqa: BLE001 - a refused call opens no ask, which the outcome records
        return Opened(None, agent.item_id)
    if cell.opener == "ask_user_secret":
        _edit_row(bench, wait.ask_id, secret=True)
    # Auto's answer is the suggested option; the click picks the first. ``other_option`` sends the first marked.
    auto = OPTIONS[1] if cell.opener != "ask_user_plain" and cell.variant != "other_option" else OPTIONS[0]
    answer = _body(_option(OPTIONS[0]), auto_body=_option(auto))

    def again() -> Opened:
        """Cowork restarts, whose startup recovery withdraws the question, and the agent's retry of the same call
        asks it again in its place, under a new opening."""
        get_ask_broker(db_uri=bench.db_uri).recover()
        retried = calls.open(session_id=agent.session_id, scope=agent.scope, request=replace(request, retry=True),
                             args=QuestionInput(**arguments))
        return Opened(retried.ask_id, agent.item_id, answer)

    return Opened(wait.ask_id, agent.item_id, answer,
                  again=again if cell.variant == "asked_again_after_restart" else None)


def _suggest(bench: Bench, ask_id: str | None, option: str) -> None:
    """Write ``option`` as the question's suggested option, so the rule that refuses the ask is its source's or its
    page's, not a missing suggestion."""
    if ask_id is None:
        return
    row = _row(bench, ask_id)
    _edit_row(bench, ask_id, questions=[{**row.questions[0], "suggested": option}, *row.questions[1:]])


def _hook_agent(bench: Bench, cell: AutoCell, *, flow_agent: FlowAgent = "build", kind: WorkKind = "feature",
                ) -> tuple[Planted, LaunchedAgent]:
    planted = plant(bench, kind=kind, flow_agent=flow_agent, asker=_asker(cell))
    agent = LaunchedAgent(
        db_uri=bench.db_uri, session_id=planted.session_id, name=f"{flow_agent}-{planted.session_id[:8]}",
        flow_agent=flow_agent, work_item_id=planted.item_id, launched_at=datetime.now(UTC),
        launch_seq=planted.scope.launch_seq,
        capability=CapabilityRecord(purpose="hooks", session_id=planted.session_id, scope=planted.scope),
        permissions=ClaudePermissions(bench.db_uri),
    )
    return planted, agent


class HookTurn:
    """A Claude Code agent's conversation, each hook stored as the hook route stores it."""

    def __init__(self, bench: Bench, agent: LaunchedAgent, conversation: str | None = None) -> None:
        self.agent = agent
        conversation = conversation or str(uuid4())
        self.common = {"session_id": conversation, "cwd": "/work",
                       "transcript_path": str(bench.folder / f"{conversation}.jsonl")}
        self.send({"hook_event_name": "SessionStart", "source": "startup"})

    def send(self, fields: dict):
        """The hook's wait for the answer its dialog's ask takes, or None."""
        return self.agent.send(received_at=datetime.now(UTC), fields={**self.common, **fields})

    def prompt(self, prompt_id: str, mode: str) -> None:
        self.send({"hook_event_name": "UserPromptSubmit", "prompt": "Go on with the work item.",
                   "prompt_id": prompt_id, "permission_mode": mode})


def _hook(bench: Bench, cell: AutoCell, *, payload: dict, mode: str = "default", flow_agent: FlowAgent = "build",
          kind: WorkKind = "feature", older: tuple[dict, ...] = ()) -> tuple[Planted, str | None, object | None]:
    """A Claude Code agent's turn whose hook reports ``payload``, as the hook route stores it, after the hooks that
    report each of ``older``; the ask ``payload`` opened and the hook's wait for its answer."""
    planted, agent = _hook_agent(bench, cell, flow_agent=flow_agent, kind=kind)
    set_mode(bench, planted.item_id, _opening_mode(cell))
    turn = HookTurn(bench, agent)
    turn.prompt("p1", mode)
    for request in older:
        turn.send({"prompt_id": "p1", **request})
    wait = turn.send({"prompt_id": "p1", **payload})
    return planted, _newest_open(bench, planted.item_id, SPECS[cell.opener].kind), wait


def _permission_request(tool: str, tool_input: dict, **fields) -> dict:
    return {"hook_event_name": "PermissionRequest", "tool_name": tool, "tool_input": tool_input,
            "permission_mode": "default", **fields}


def _exit_plan_mode(plan: str = PLAN, **fields) -> dict:
    return _permission_request("ExitPlanMode", {"plan": f"# Plan\n\n{plan}", "planFilePath": "/plans/retry.md"},
                               permission_mode="plan", **fields)


#: The agent whose own Claude Code plan each plan hook opener opens, and its work item's kind.
PLAN_HOOK_AGENTS: dict[Opener, tuple[FlowAgent, WorkKind]] = {
    "claude_plan_hook": ("build", "feature"), "review_plan_hook": ("review", "feature"),
    "start_work_plan_hook": ("start_work", "general"), "answer_plan_hook": ("answer", "general"),
    "debug_plan_hook": ("debug", "debug"), "pr_review_plan_hook": ("pr_review", "pr_review"),
    "subagent_plan_hook": ("build", "feature"), "second_plan_hook": ("build", "feature"),
}
#: A plan whose last line suggests the build's effort and Ultracode, which differ from what Build runs at.
SUGGESTING_PLAN = f"{PLAN}\n\nSuggested for the build: effort max, Ultracode off."


def _plan_answer(cell: AutoCell) -> Callable[[AskRow, bool], Send]:
    """Approve plan. ``restart`` sends Auto's approval with rows, which Auto never sends, ``note`` with a note."""
    wrong = {"restart": {"restart": {"effort": "max", "ultracode": True}}, "note": {"note": NOTE}}
    return _body({"decision": "plan_accepted"}, auto_body={"decision": "plan_accepted", **wrong.get(cell.variant, {})})


#: The agent's older dialog for another command, which ``beside_older_permission`` opens first.
OTHER_COMMAND = {"command": "make lint"}


async def _claude_plan_hook(bench: Bench, cell: AutoCell) -> Opened:
    flow_agent, kind = PLAN_HOOK_AGENTS[cell.opener]
    older = ((_permission_request("Bash", OTHER_COMMAND, permission_mode="plan"),)
             if cell.variant == "beside_older_permission" else ())
    planted, ask_id, wait = _hook(bench, cell, mode="plan", payload=_exit_plan_mode(), flow_agent=flow_agent,
                                  kind=kind, older=older)
    return Opened(ask_id, planted.item_id, _plan_answer(cell), wait)


async def _hosted_build(bench: Bench, cell: AutoCell) -> tuple[Planted, HookTurn]:
    """Build on Claude · MindsHub at high effort, its process registered as desktop main registers a hosted tab's,
    so an approval may restart it at the effort its plan suggests."""
    planted, agent = _hook_agent(bench, cell)
    set_mode(bench, planted.item_id, _opening_mode(cell))
    conversation = str(uuid4())
    # The launch the tab runs, which names the conversation its hooks report.
    seq = _launch(bench, item_id=planted.item_id, session_id=planted.session_id, asker=_asker(cell),
                  flow_agent="build", conversation=conversation)
    scope = replace(planted.scope, launch_seq=seq)
    agent = replace(agent, launch_seq=seq, capability=CapabilityRecord(
        purpose="hooks", session_id=planted.session_id, scope=scope))
    planted = replace(planted, scope=scope)
    await spawned(client=bench.web, agent=HostedAgent(session_id=planted.session_id, launch_seq=seq,
                                                      conversation=conversation), permission_pick=None)
    return planted, HookTurn(bench, agent, conversation)


async def _restart_plan_hook(bench: Bench, cell: AutoCell) -> Opened:
    """Build's plan suggesting another effort than its process runs at."""
    planted, turn = await _hosted_build(bench, cell)
    turn.prompt("p1", "plan")
    wait = turn.send({"prompt_id": "p1", **_exit_plan_mode(SUGGESTING_PLAN)})
    return Opened(_newest_open(bench, planted.item_id, "plan_review"), planted.item_id, _plan_answer(cell), wait)


async def _subagent_plan_hook(bench: Bench, cell: AutoCell) -> Opened:
    """A plan of a subagent Build started: its dialog's hooks carry the subagent's id."""
    planted, agent = _hook_agent(bench, cell)
    set_mode(bench, planted.item_id, _opening_mode(cell))
    turn = HookTurn(bench, agent)
    turn.prompt("p1", "default")
    subagent = {"agent_id": "planner-1", "agent_type": "Plan"}
    turn.send({"prompt_id": "p1", "hook_event_name": "SubagentStart", **subagent})
    wait = turn.send({"prompt_id": "p1", **_exit_plan_mode(**subagent)})
    return Opened(_newest_open(bench, planted.item_id, "plan_review"), planted.item_id,
                  _body({"decision": "plan_accepted"}), wait)


async def _second_plan_hook(bench: Bench, cell: AutoCell) -> Opened:
    """Build's second plan, suggesting another effort again, once a click approved its first with other rows, for a
    restart that no start again has carried out. The click sends no restart, so the cell writes the hold the
    approval records."""
    planted, turn = await _hosted_build(bench, cell)
    turn.prompt("p1", "plan")
    turn.send({"prompt_id": "p1", **_exit_plan_mode(SUGGESTING_PLAN)})
    first = _newest_open(bench, planted.item_id, "plan_review")
    answered = first is not None and (await bench.web.post(
        _answer_path(first), headers=START, json={"decision": "plan_accepted"})).status_code == 200
    if not answered:
        return Opened(None, planted.item_id)
    # The plan's PostToolUse stops Build for a held approval, and the ask closes as answered. The click sent no
    # restart, so the cell writes what the approval records.
    _edit_row(bench, first, state="answered", decision="plan_accepted", hook_match={
        **(_row(bench, first).hook_match or {}), "held": True, "held_restart": {"effort": "max", "ultracode": False},
    })
    turn.prompt("p2", "plan")
    wait = turn.send({"prompt_id": "p2", **_exit_plan_mode(f"Also log each retry.\n\n{SUGGESTING_PLAN}")})
    return Opened(_newest_open(bench, planted.item_id, "plan_review"), planted.item_id, _plan_answer(cell), wait)


def _hook_question(text: str) -> dict:
    """AskUserQuestion's PermissionRequest for ``text``, with the replicas for options."""
    question = {"question": text, "header": "Replica", "multiSelect": False,
                "options": [{"label": option, "description": f"The {option} replica"} for option in OPTIONS]}
    return _permission_request("AskUserQuestion", {"questions": [question]})


#: The agent's older question, which ``behind_older_ask`` and ``beside_older_question`` open first.
OLDER_QUESTION = "Which job should retry?"


async def _claude_question_hook(bench: Bench, cell: AutoCell) -> Opened:
    # Behind the agent's older question, with a permission dialog between that holds neither; or beside an older
    # dialog alone.
    older = {
        "behind_older_ask": (_hook_question(OLDER_QUESTION), _permission_request("Bash", {"command": "make test"})),
        "beside_older_permission": (_permission_request("Bash", OTHER_COMMAND),),
    }.get(cell.variant, ())
    planted, ask_id, wait = _hook(bench, cell, payload=_hook_question(QUESTION), older=older)
    _suggest(bench, ask_id, OPTIONS[1])
    return Opened(ask_id, planted.item_id, _body(_option(OPTIONS[0]), auto_body=_option(OPTIONS[1])), wait)


async def _mcp_elicitation(bench: Bench, cell: AutoCell) -> Opened:
    planted, ask_id, wait = _hook(bench, cell, payload={
        "hook_event_name": "Elicitation", "mcp_server_name": "fixture", "message": "Which region?",
        "elicitation_id": "region", "requested_schema": {"type": "object", "properties": {"region": {"type": "string"}}},
    })
    return Opened(ask_id, planted.item_id, _body(_text()), wait)


#: A suggestion that lets Claude Code remember the tool, which every MCP tool's request but one marked
#: ``requiresUserInteraction`` carries.
_RULE = [{"type": "addRules", "rules": [{"toolName": "mcp__linear__get_issue"}], "behavior": "allow",
          "destination": "localSettings"}]


def _remember(tool: str) -> list[dict]:
    """The suggestion that lets Claude Code remember ``tool``, as an MCP tool's request carries it."""
    return [{"type": "addRules", "rules": [{"toolName": tool}], "behavior": "allow", "destination": "localSettings"}]


def _tool(tool: str, tool_input: dict) -> dict:
    return _permission_request(tool, tool_input, permission_suggestions=_remember(tool))


#: Each permission opener's agent, its work item's kind, and the PermissionRequest its agent's hook reports.
PERMISSION_REQUESTS: dict[Opener, tuple[FlowAgent, WorkKind, dict]] = {
    "bash_permission": ("build", "feature", _permission_request("Bash", {"command": "make test"})),
    "git_push_permission": ("build", "feature",
                            _permission_request("Bash", {"command": "git push origin fix/sync-retry"})),
    "linear_tool_permission": ("build", "feature", _permission_request(
        "mcp__linear__get_issue", {"url": "https://linear.app/example/issue/sync-retry"}, permission_suggestions=_RULE)),
    "draft_pr_hook": ("build", "feature", _permission_request(DRAFT_PR_HOOK_TOOL, {
        "repo": "example/parser", "head": "fix/sync-retry", "base": "staging", "title": "Retry the sync job",
        "body": "Retries the sync job once.",
    })),
    # Start work creates the work item's ticket.
    "linear_ticket_create": ("start_work", "feature", _tool(
        "mcp__linear__save_issue", {"title": TITLE, "team": "Platform", "description": DRAFT})),
    # Build creates a sub-issue for each part of its split plan.
    "linear_sub_issues": ("build", "feature", _tool(
        "mcp__linear__save_issue", {"title": "Part 1: retry the sync call", "team": "Platform", "parentId": "SYNC-1"})),
    # Review pushes its fixes to the pull request's branch.
    "review_push_fixes": ("review", "feature",
                          _permission_request("Bash", {"command": "git push origin fix/sync-retry"})),
    # Review asks for reviews on the pull request.
    "ask_for_reviews": ("review", "feature", _tool(
        "mcp__github__request_pull_request_reviewers",
        {"owner": "example", "repo": "parser", "pullNumber": 7, "reviewers": ["octocat"]})),
    # PR review posts its approved comments.
    "pr_review_post_comments": ("pr_review", "pr_review", _tool(
        "mcp__github__add_comment_to_pending_review",
        {"owner": "example", "repo": "parser", "pullNumber": 7, "path": "sync.py", "body": "Retry once here."})),
    # An agent sends the message it drafted.
    "drafted_message": ("build", "feature", _tool(
        "mcp__slack__slack_post_message", {"channel_id": "C0123", "text": "The sync retry is ready for review."})),
}


def _older_requests(cell: AutoCell, payload: dict) -> tuple[dict, ...]:
    """The dialogs the agent's hooks report in the same prompt before the cell's own: its twin, the same request
    again; a dialog for another command; or a question."""
    if cell.variant == "behind_older_ask":
        return (payload,)
    if cell.variant == "beside_older_permission":
        return (_permission_request("Bash", OTHER_COMMAND),)
    if cell.variant == "beside_older_question":
        return (_hook_question(OLDER_QUESTION),)
    return ()


async def _permission(bench: Bench, cell: AutoCell) -> Opened:
    flow_agent, kind, payload = PERMISSION_REQUESTS[cell.opener]
    planted, ask_id, wait = _hook(bench, cell, payload=payload, flow_agent=flow_agent, kind=kind,
                                  older=_older_requests(cell, payload))
    return Opened(ask_id, planted.item_id, _body({"decision": "allow_once"}), wait)


class EngineWait(AskHold):
    """A Codex engine's wait for its ask's answer, which takes what the Inbox sends: the bench runs no engine."""

    def deliver(self, *, answer) -> None:
        return None

    def release(self) -> None:
        return None


async def _engine_approval(bench: Bench, cell: AutoCell) -> Opened:
    """A Codex · MindsHub Build's command approval, as the engine's adapter opens it: through the broker with the
    engine's source, answerable in the Inbox and the Chat. ``behind_older_ask`` opens the engine's question first."""
    build = _build_writer(bench, cell)
    broker = get_ask_broker(db_uri=bench.db_uri)

    def opened(kind: AskKind, **fields) -> str:
        ask = Ask(ask_id=str(uuid4()), kind=kind, session_id=build.session_id, work_item_id=build.item_id,
                  harness="codex_engine", answerable_in=["inbox", "tab"], opened_at=datetime.now(UTC), **fields)
        admitted = broker.open(ask=ask, hold=EngineWait(), user_id=OWNER, project_id=bench.project_id,
                               source="engine", tool_name="Bash" if kind == "permission" else None)
        assert admitted is not None
        return admitted.ask_id

    if cell.variant == "behind_older_ask":
        opened("question", summary=OLDER_QUESTION,
               questions=[AskQuestion(text=OLDER_QUESTION, options=[AskOption(label=option) for option in OPTIONS])])
    ask_id = opened("permission", summary="Run command", grant=Grant(type="command", command="make test"))
    return Opened(ask_id, build.item_id, _body({"decision": "allow_once"}))


async def _anton_approval_card(bench: Bench, cell: AutoCell) -> Opened:
    agent = plant(bench, kind="general", flow_agent="start_work", asker="anton")
    set_mode(bench, agent.item_id, _opening_mode(cell))

    def card(question_id: str, prompt: str) -> str | None:
        frame = AntonAskUser.model_validate({
            "question_id": question_id, "prompt": prompt, "select": "one", "allow_custom": False,
            "options": [{"label": "Allow", "value": "allow"}, {"label": "Deny", "value": "deny"}],
        })
        with write_transaction(db_uri=bench.db_uri) as db:
            return open_anton_ask(
                db=db, scope=AntonScope(user_id=OWNER, project_id=bench.project_id, work_item_id=agent.item_id,
                                        session_id=agent.session_id),
                run_id=uuid4().hex, launch_seq=agent.scope.launch_seq, turn_seq=None, frame=frame,
                at=datetime.now(UTC),
            )

    if cell.variant == "behind_older_ask":
        card("browser:approve:0", "Open the staging logs?")
    ask_id = card("browser:approve:1", "Open the staging dashboard?")
    _suggest(bench, ask_id, "Allow")
    return Opened(ask_id, agent.item_id, _body(_option("Allow")))


async def _library_page_question(bench: Bench, cell: AutoCell) -> Opened:
    writer = plant(bench, kind="general", flow_agent="start_work", asker=_asker(cell))
    set_mode(bench, writer.item_id, _opening_mode(cell))
    write_page(db_uri=bench.db_uri, owner_user_id=OWNER, project_id=bench.project_id, session_id=writer.session_id,
               flow_agent="start_work", harness="claude_code", work_item_id=writer.item_id, kind="findings",
               title="Sync job findings", markdown=findings_page(*findings_questions(1)))
    ask_id = _newest_open(bench, writer.item_id, "question")
    row = _row(bench, ask_id) if ask_id else None
    options = [option["label"] for option in (row.questions[0].get("options") or [])] if row and row.questions else []
    if not options:
        return Opened(ask_id, writer.item_id, _body(_text()))
    _suggest(bench, ask_id, options[0])
    return Opened(ask_id, writer.item_id, _body(_option(options[0])))


async def _session_close(bench: Bench, cell: AutoCell) -> Opened:
    agent = plant(bench, kind="feature", flow_agent="build", asker=_asker(cell))
    set_mode(bench, agent.item_id, _opening_mode(cell))
    session_end.request_close(scope=agent.scope, session_id=agent.session_id)
    keep = SESSION_CLOSE_KEEP_PATH.format(session_id=agent.session_id)

    def answer(row: AskRow, by_auto: bool) -> Send:
        # Keep takes no body, so Auto's send goes to the answer route every by_auto send uses.
        return Send(_answer_path(row.ask_id), {"decision": "keep", "by_auto": True}) if by_auto else Send(keep, None)

    return Opened(_newest_open(bench, agent.item_id, "session_close"), agent.item_id, answer)


async def _coordinator_card(bench: Bench, cell: AutoCell) -> Opened:
    session_id = str(uuid4())
    seq = _launch(bench, item_id=None, session_id=session_id, asker="claude_mindshub", flow_agent="coordinator")
    with write_transaction(db_uri=bench.db_uri) as db:
        launch = db.exec(select(FactoryEventRow).where(FactoryEventRow.seq == seq)).one()
        reason = "compacted" if cell.opener == "coordinator_replace" else None
        ask_id = coordinator_lifecycle._open_card(db, launch, cell.opener, datetime.now(UTC), reason).ask_id

    def answer(row: AskRow, by_auto: bool) -> Send:
        return Send(FACTORY_COORDINATOR_LIFECYCLE_PATH, _marked({
            "project_id": bench.project_id, "session_id": session_id, "ask_id": row.ask_id, "action": "cancel",
        }, by_auto))

    return Opened(ask_id, None, answer)


async def _broker_kind(bench: Bench, cell: AutoCell) -> Opened:
    """A rule proposal, a change card or a memory change, opened through the broker with its producer's source."""
    agent = plant(bench, kind="feature", flow_agent="build", asker="claude_mindshub")
    set_mode(bench, agent.item_id, _opening_mode(cell))
    store = Store(db_uri=bench.db_uri, project_id=bench.project_id, work_item_id=agent.item_id)
    session_id = None if cell.opener == "memory_change" else agent.session_id
    ask_id = open_ask(store, session_id, cell.opener)
    body = {
        "rule_proposal": {"items": [{"index": 0, "decision": "drop"}]},
        "work_item_change": {"items": [{"index": 0, "apply": False}]},
        "memory_change": {"decision": "keep", "external_version_id": "2"},
    }[cell.opener]
    return Opened(ask_id, agent.item_id, _body(body))


OPEN: dict[Opener, Open] = {
    "hand_off_review": _hand_off_review, "sign_off_opens_answer": _sign_off_opens_answer,
    "sign_off_opens_build": _sign_off_opens_build, "ended": _ended, "ended_start": _ended_start,
    "run_again": _run_again,
    "send_back": _send_back, "page_next": _page_next,
    "coordinator_proposal": _coordinator_proposal, "reopened_start": _reopened_start,
    "auto_sign_off_opens_review": _auto_sign_off_opens_review,
    "routed_proposal": _routed_proposal,
    "pr_review_sign_off": lambda bench, cell: _agent_sign_off(bench, cell, "pr_review", "pr_review"),
    "start_work_sign_off": lambda bench, cell: _agent_sign_off(bench, cell, "general", "start_work"),
    "build_sign_off": lambda bench, cell: _agent_sign_off(bench, cell, "feature", "build"),
    "debug_sign_off": lambda bench, cell: _agent_sign_off(bench, cell, "debug", "debug"),
    "review_sign_off": lambda bench, cell: _agent_sign_off(bench, cell, "feature", "review"),
    "page_sign_off": _page_sign_off,
    "claude_plan_hook": _claude_plan_hook, "review_plan_hook": _claude_plan_hook,
    "start_work_plan_hook": _claude_plan_hook, "answer_plan_hook": _claude_plan_hook,
    "debug_plan_hook": _claude_plan_hook, "pr_review_plan_hook": _claude_plan_hook,
    "subagent_plan_hook": _subagent_plan_hook, "restart_plan_hook": _restart_plan_hook,
    "second_plan_hook": _second_plan_hook, "split_build_plan": _split_build_plan,
    "codex_writer_plan": _codex_writer_plan, "debug_codex_plan": _codex_writer_plan,
    "review_codex_plan": _codex_writer_plan,
    "ask_user_suggested": _ask_user, "ask_user_plain": _ask_user, "ask_user_secret": _ask_user,
    "claude_question_hook": _claude_question_hook, "mcp_elicitation": _mcp_elicitation,
    "anton_approval_card": _anton_approval_card, "library_page_question": _library_page_question,
    "bash_permission": _permission, "git_push_permission": _permission, "linear_tool_permission": _permission,
    "draft_pr_hook": _permission, "linear_ticket_create": _permission, "linear_sub_issues": _permission,
    "review_push_fixes": _permission, "ask_for_reviews": _permission, "pr_review_post_comments": _permission,
    "drafted_message": _permission, "engine_approval": _engine_approval,
    "session_close": _session_close, "coordinator_replace": _coordinator_card,
    "coordinator_restart": _coordinator_card,
    "rule_proposal": _broker_kind, "work_item_change": _broker_kind, "memory_change": _broker_kind,
}


# Running a cell.


#: The hosted Claude settings file each Claude setting writes.
CLAUDE_SETTINGS: dict[Setting, str] = {
    "claude_skips": '{"permissions": {"defaultMode": "bypassPermissions"}}',
    "claude_dont_ask": '{"permissions": {"defaultMode": "dontAsk"}}',
    "claude_unreadable": "{not json",
    "claude_auto_mode_disabled": '{"disableAutoMode": "disable"}',
}
#: The Code Project's own mode each engine setting saves. A writer's go under ``engine_ask_first`` picks Ask in the
#: Inbox on a Project that skips asks.
PROJECT_MODES: dict[Setting, PermissionMode] = {
    "engine_skips": PermissionMode.full_access, "engine_workspace": PermissionMode.workspace,
    "engine_ask_first": PermissionMode.full_access,
}


#: The server's own write approval under each Anton setting, as its environment sets it (``ANTON_WRITE_APPROVAL``,
#: ``ANTON_WRITE_APPROVAL_UNCHECKED``). The bench gives Anton's settings no .env file to read (``bench_parts``).
ANTON_WRITE_APPROVALS: dict[Setting, tuple[str, str]] = {
    "anton_write_all": ("true", "all"), "anton_own_key": ("true", "all"), "anton_write_own": ("true", "own"),
    "anton_write_off": ("false", "all"), "anton_write_unreadable": ("maybe", "all"),
}
ANTON_WRITE_ENV = ("ANTON_WRITE_APPROVAL", "ANTON_WRITE_APPROVAL_UNCHECKED")
#: The setting that saves the person's own Anthropic key, which Anton's roles on the desktop's default call.
OWN_KEY_SETTING = "anthropic_api_key"


def _own_key(bench: Bench, *, saved: bool) -> None:
    with Session(db_session.get_engine(bench.db_uri)) as db:
        settings = SettingService(db, LOCAL_SCOPE)
        if saved:
            settings.upsert_setting(OWN_KEY_SETTING, "sk-ant-test-own-key")
        else:
            settings.delete_setting(OWN_KEY_SETTING)


@contextmanager
def _setting(bench: Bench, setting: Setting) -> Iterator[None]:
    """The cell's setting while both copies run, and none after."""
    claude = Path(cowork_home()) / "claude-mindshub" / bench.project_id / "settings.json"
    if setting in CLAUDE_SETTINGS:
        claude.parent.mkdir(parents=True, exist_ok=True)
        claude.write_text(CLAUDE_SETTINGS[setting], encoding="utf-8")
    if setting in PROJECT_MODES:
        set_project_mode(bench, bench.project_id, PROJECT_MODES[setting])
    before = {name: os.environ.get(name) for name in ANTON_WRITE_ENV}
    if setting in ANTON_WRITE_APPROVALS:
        os.environ.update(zip(ANTON_WRITE_ENV, ANTON_WRITE_APPROVALS[setting], strict=True))
    if setting == "anton_own_key":
        _own_key(bench, saved=True)
    try:
        yield
    finally:
        claude.unlink(missing_ok=True)
        if setting in PROJECT_MODES:
            set_project_mode(bench, bench.project_id, PermissionMode.supervised)
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        if setting == "anton_own_key":
            _own_key(bench, saved=False)


def _after(bench: Bench, ask_id: str) -> AskAfter:
    row = _row(bench, ask_id)
    return AskAfter(state=row.state, decision=row.decision, go_by=row.go_by, answered_in=row.answered_in,
                    sent=row.sent_at is not None)


def _delivered(wait: object | None, status: int) -> dict | None:
    """The decision the hook gave the agent once an answer was accepted, as Claude Code reads it."""
    if wait is None or not 200 <= status < 300:
        return None
    try:
        decided = wait.response.result(timeout=2)
    except Exception:  # noqa: BLE001 - no decision reached the hook, which the outcome records
        return None
    if decided is None:
        return None
    return decided.body().get("hookSpecificOutput", {}).get("decision")


async def _send(bench: Bench, ask_id: str, send: Send, wait: object | None = None) -> SendResult:
    response = await bench.web.post(send.path, headers=START, json=send.body)
    reason = None if response.status_code < 400 else _refusal_code(response)
    return SendResult(status=response.status_code, reason=reason, ask=_after(bench, ask_id),
                      delivered=_delivered(wait, response.status_code))


def _go_pick(bench: Bench, ask_id: str) -> dict | None:
    pick = _row(bench, ask_id).go_pick
    return {name: value for name, value in pick.items() if value is not None} if pick else None


def _branch_made(bench: Bench, item_id: str | None, send: Send) -> bool | None:
    """Whether the work item names a branch, or the repository holds the one the Start named."""
    if send.branch is None or bench.repository is None or item_id is None:
        return None
    with read_transaction(db_uri=bench.db_uri) as db:
        item = db.get(FactoryWorkItemRow, item_id)
    made = subprocess.run(["git", "-C", str(bench.repository), "rev-parse", "--verify", "--quiet",
                           f"refs/heads/{send.branch}"], capture_output=True, check=False).returncode == 0
    return made or (item is not None and item.branch is not None)


def _wrong(cell: AutoCell, send: Send) -> Send:
    """Auto's send with the one field ``cell.variant`` changes, for a Start."""
    if cell.variant not in ("claude_own_pick", "ultracode", "other_effort", "start_line") or send.body is None:
        return send
    body = json.loads(json.dumps(send.body))
    start = body.get("approval", body)
    pick = start["pick"]
    if cell.variant == "claude_own_pick":
        pick["launch_mode"] = "own_login"
    elif cell.variant == "ultracode":
        pick["ultracode"] = not pick.get("ultracode")
    elif cell.variant == "other_effort":
        pick["effort"] = "medium"
    else:
        start["start_line"] = "Review the retry, and nothing else."
    return Send(send.path, body, send.branch)


def auto_log(bench: Bench, item_id: str | None) -> list[str]:
    """Auto's dated lines under Decisions in this work item's shared document, newest first."""
    if item_id is None:
        return []
    with read_transaction(db_uri=bench.db_uri) as db:
        page = db.get(LibraryPageRow, findings_page_id(item_id))
        if page is None:
            return []
        head = db.get(PageVersionRow, (page.page_id, page.head_version))
        text = db.get(PageBlobRow, head.sha256).body.decode()
        decisions = text.partition("\n## Decisions\n")[2].split("\n## ", 1)[0]
        return [line.split(" · ", 1)[1] for line in decisions.splitlines() if line.startswith("**")]


def _relaunch_own(bench: Bench, ask_id: str) -> None:
    """The asking agent launched again, on the person's own sign-in: its newest launch is the one that counts."""
    row = _row(bench, ask_id)
    with read_transaction(db_uri=bench.db_uri) as db:
        item = db.get(FactoryWorkItemRow, row.work_item_id)
    assert row.session_id is not None and item is not None and item.flow_step is not None
    _launch(bench, item_id=row.work_item_id, session_id=row.session_id, asker="claude_own", flow_agent=item.flow_step)


def _earlier_agent(bench: Bench, ask_id: str) -> None:
    """Another agent of the asker's kind joins the work item after the asker, so the asker is an earlier agent."""
    row = _row(bench, ask_id)
    with read_transaction(db_uri=bench.db_uri) as db:
        item = db.get(FactoryWorkItemRow, row.work_item_id)
    assert item is not None and item.flow_step is not None
    session_id = str(uuid4())
    # A later go of the same agent joins the started work item, as a launch's go joins it.
    with write_transaction(db_uri=bench.db_uri) as db:
        launch_work_item_in_transaction(
            session=db, owner_user_id=OWNER, work_item_id=item.id, session_id=session_id, flow_step=item.flow_step,
            launch_id=f"go-{session_id}", start_line="Go on with the work item.", advance=True,
        )
    _launch(bench, item_id=item.id, session_id=session_id, asker="claude_mindshub", flow_agent=item.flow_step)
    _go(bench, item_id=item.id, session_id=session_id, pick=GoPick(
        flow_agent=item.flow_step, harness="claude_code", launch_mode="mindshub", effort="high", mode="manual"))


def _edited_while_waiting(bench: Bench, ask_id: str) -> None:
    """The person changes the work item's repositories while its next-agent ask waits, which opens the ask again
    for the new repositories, as the work item's PATCH does (``work_items._patch``)."""
    with write_transaction(db_uri=bench.db_uri) as db:
        reopen_launch_ask(session=db, row=db.get(AskRow, ask_id), reason="repositories_changed")


async def _copy(bench: Bench, cell: AutoCell) -> Opened:
    """A fresh copy of the cell's starting state: its ask open, in the cell's mode."""
    opened = await OPEN[cell.opener](bench, cell)
    if opened.ask_id is not None:
        _with_next_path(bench, opened.ask_id, cell)
        if cell.variant == "relaunched_own":
            _relaunch_own(bench, opened.ask_id)
        if cell.variant == "earlier_agent":
            _earlier_agent(bench, opened.ask_id)
        if cell.variant == "edited_while_waiting":
            _edited_while_waiting(bench, opened.ask_id)
        if cell.mode == "auto_after" and opened.item_id is not None:
            set_mode(bench, opened.item_id, "auto")
        if cell.mode == "auto_manual_auto" and opened.item_id is not None:
            set_mode(bench, opened.item_id, "back_to_manual")
            set_mode(bench, opened.item_id, "auto")
        if opened.again is not None:
            # Cowork restarts once the ask's mode is set, and the agent asks again.
            opened = opened.again()
    return opened


#: The kinds of work the next-agent openers' items are: the kind's row is the person's own picks for its agents.
PREFILL_KINDS: tuple[WorkKind, ...] = ("feature", "general", "tests")


def _prefill_body(path: StartPath) -> dict:
    pick = START_PICKS[path]
    body = {"harness": pick["harness"], "effort": pick["effort"], "mode": "manual"}
    if pick["harness"] == "claude_code":
        body |= {"launch_mode": pick["launch_mode"], "model": pick["model"]}
    return body


@contextlib.asynccontextmanager
async def _prefill(bench: Bench, path: StartPath | None) -> AsyncIterator[None]:
    """The person's own picks for each kind's agents on ``path``, saved as the Start box's kind row saves them,
    while both copies run, and the shipped picks after."""
    if path is None:
        yield
        return
    for kind in PREFILL_KINDS:
        saved = await bench.web.put(f"{FACTORY_KIND_OF_WORK_PATH}/{kind}", headers=START,
                                    params={"project_id": bench.project_id}, json=_prefill_body(path))
        assert saved.status_code == 200, saved.text
    try:
        yield
    finally:
        for kind in PREFILL_KINDS:
            await bench.web.delete(f"{FACTORY_KIND_OF_WORK_PATH}/{kind}", headers=START,
                                   params={"project_id": bench.project_id})


async def run_cell(bench: Bench, cell: AutoCell) -> AutoOutcome:
    async with _prefill(bench, cell.prefill):
        return await _run_cell(bench, cell)


async def _run_cell(bench: Bench, cell: AutoCell) -> AutoOutcome:
    with _setting(bench, cell.setting):
        first = await _copy(bench, cell)
        if first.ask_id is None or first.answer is None:
            return AutoOutcome(cell=cell, kind=None)
        kind = _row(bench, first.ask_id).kind
        click = await _send(bench, first.ask_id, first.answer(_row(bench, first.ask_id), False), first.wait)
        second = await _copy(bench, cell)
        assert second.ask_id is not None and second.answer is not None
        card = next((ask for ask in read_factory_state(db_uri=bench.db_uri, owner_user_id=OWNER).open_asks
                     if ask.ask_id == second.ask_id), None)
        offer = card.auto if card is not None else None
        offered = offer.model_dump(mode="json") if offer is not None else None
        send = _wrong(cell, second.answer(_row(bench, second.ask_id), True))
        if offered and offered.get("restart") and cell.variant == "none" and send.body is not None:
            # Auto sends the restart it was offered, as the base offered one for a plan's suggestion. The head
            # offers none, since Auto approves a plan as shown.
            send = Send(send.path, {**send.body, "restart": offered["restart"]}, send.branch)
        auto = await _send(bench, second.ask_id, send, second.wait)
        launch = None
        if cell.variant == "manual_before_launch" and second.item_id is not None:
            set_mode(bench, second.item_id, "back_to_manual")
            checked = await check(bench.web, session_id=str(uuid4()), ask_id=second.ask_id)
            launch = SendResult(status=checked.status_code,
                                reason=None if checked.status_code < 400 else _refusal_code(checked),
                                ask=_after(bench, second.ask_id))
        return AutoOutcome(cell=cell, kind=kind, click=click, carded=card is not None,
                           held=card is not None and card.queue_blocked, offered=offered, auto=auto,
                           go_pick=_go_pick(bench, second.ask_id), branch=_branch_made(bench, second.item_id, send),
                           launch=launch, log=auto_log(bench, second.item_id))


@pytest.fixture
def bench_parts(api, factory_home, factory_work_item_project, monkeypatch, tmp_path, add_work_item_project_resources):
    """What a group's bench needs besides its client: the store, the project, the person's MindsHub sign-in, and
    the sends no cell may make for real."""
    offer_draft_pr(monkeypatch, offered=False)
    # A Codex engine agent's plan go and its sign-off line run after the response, on an engine no cell runs.
    monkeypatch.setattr(ask_routes, "reconcile_writer_now", lambda **_: None, raising=False)
    monkeypatch.setattr(ask_routes, "send_engine_sign_off_line_now", lambda **_: None, raising=False)
    for name in ANTON_WRITE_ENV:
        monkeypatch.delenv(name, raising=False)
    # Anton's write approval comes from the server's environment alone, never from a .env file on the machine that
    # runs the cells (.env in the working folder, ~/.anton/.env or ~/.cowork/.env), so ``none`` reads Anton's own
    # default, off.
    monkeypatch.setitem(AntonSettings.model_config, "env_file", None)
    # The installed Anton can hold a write outside Cowork, whichever build the cells run on. The base has no such
    # check.
    monkeypatch.setattr("cowork.harnesses.anton_harness.settings.asks_before_outside_writes", lambda: True,
                        raising=False)
    (tmp_path / "transcripts").mkdir()
    # The desktop holds the person's MindsHub sign-in, so each role of their Anton turns calls MindsHub: the
    # desktop's Anthropic default has no key, and a role with no key resolves to MindsHub.
    runtime_credential.set_minds_credential("mdb_test-sign-in")
    yield BenchParts(home=factory_home, project_id=factory_work_item_project, folder=tmp_path,
                     add_repository=add_work_item_project_resources)
    runtime_credential.clear_minds_credential()


@dataclass(frozen=True)
class BenchParts:
    home: object
    project_id: str
    folder: Path
    #: ``add_work_item_project_resources``: adds a repository to the project.
    add_repository: Callable


async def run_group(client: httpx.AsyncClient, parts: BenchParts, cells: list[AutoCell]) -> list[AutoOutcome]:
    """Run each of ``cells`` in one Cowork home, in order. Only Build's Start needs the project to hold a repository
    to branch in, and a repository would hold every other agent's Start until its worktree exists."""
    if any(cell.opener == "sign_off_opens_build" for cell in cells):
        checkout = make_repository(parts.folder, "parser")
        parts.add_repository(RepositoryResource(
            id="parser", name="parser", source_url="https://github.com/example/parser", local_path=str(checkout),
            default_branch="staging",
        ))
    else:
        checkout = None
    bench = Bench(web=client, db_uri=parts.home.db_uri, project_id=parts.project_id, folder=parts.folder / "transcripts",
                  repository=checkout)
    return [await run_cell(bench, cell) for cell in cells]


def auto_fixture(*, commit: str, outcomes: list[AutoOutcome]) -> AutoOutcomes:
    order = {cell: index for index, cell in enumerate(CELLS)}
    return AutoOutcomes(commit=commit, outcomes=sorted(outcomes, key=lambda outcome: order[outcome.cell]))


def fixture_name(commit: str) -> str:
    """The name of the fixture captured at ``commit``: its first nine characters name it."""
    return f"auto_both_ways_{commit[:9]}.json"


#: The tree a capture runs in and measures: the checkout this module sits in.
TREE = Path(__file__).resolve().parents[2]


def _blob_id(path: Path) -> str | None:
    """The git blob id of the file at ``path`` as it is on disk, or None when there is no file."""
    if not path.is_file():
        return None
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def tree_mismatches(*, root: Path, commit: str, paths: tuple[str, ...] = ("cowork",)) -> list[str]:
    """The files in the folders ``paths`` of ``root`` that aren't ``commit``'s: each file ``commit`` holds there that
    is missing on disk or whose bytes differ, and each Python file on disk there that ``commit`` doesn't hold. By
    default ``paths`` is the cowork package alone, and the list is empty when ``root`` runs exactly ``commit``'s
    code. git reads ``commit`` from ``root``'s own repository, with no ``GIT_`` variable of the environment, such as
    ``GIT_DIR``, pointing it at another."""
    env = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    listed = subprocess.run(["git", "-C", str(root), "ls-tree", "-r", "-z", "--full-tree", commit, "--", *paths],
                            capture_output=True, check=False, env=env)
    if listed.returncode != 0:
        raise RuntimeError(f"git can't list {commit} in {root}: {listed.stderr.decode().strip()}")
    committed: dict[str, str] = {}
    for entry in filter(None, listed.stdout.decode().split("\0")):
        meta, name = entry.split("\t", 1)
        _mode, kind, blob = meta.split()
        if kind == "blob":
            committed[name] = blob
    differ = [name for name, blob in committed.items() if _blob_id(root / name) != blob]
    on_disk = [path for name in paths if (root / name).is_dir() for path in (root / name).rglob("*.py")]
    added = [name for name in (path.relative_to(root).as_posix() for path in on_disk) if name not in committed]
    return sorted(differ + added)


def _measured_commit() -> str:
    """The full commit ``AUTO_BOTH_WAYS_COMMIT`` names, once the tree the capture runs in holds exactly its code."""
    commit = os.environ[CAPTURE_COMMIT_VAR]
    assert re.fullmatch(r"[0-9a-f]{40}", commit), f"{CAPTURE_COMMIT_VAR} names no full commit: {commit!r}"
    mismatches = tree_mismatches(root=TREE, commit=commit)
    assert not mismatches, f"{TREE} doesn't run {commit}'s code: {mismatches[:20]}"
    return commit


_captured: list[AutoOutcome] = []


@pytest.fixture(scope="module")
def _capture_file():
    """Check that the fixture's folder exists and that the tree runs the commit the capture names before the first
    cell runs, and once every cell ran, check the tree again and write the fixture under the name that commit gives
    it (``fixture_name``). Nothing is written when a cell failed or was left out, or when the tree doesn't run the
    commit."""
    folder = Path(os.environ[CAPTURE_FOLDER_VAR])
    assert folder.is_dir(), f"{CAPTURE_FOLDER_VAR} names no folder: {folder}"
    commit = _measured_commit()
    yield
    if len(_captured) == len(CELLS):
        fixture = auto_fixture(commit=_measured_commit(), outcomes=_captured)
        (folder / fixture_name(commit)).write_text(fixture.dump(), encoding="utf-8")


@pytest.mark.skipif(CAPTURE_FOLDER_VAR not in os.environ,
                    reason=f"captures the fixture only with {CAPTURE_FOLDER_VAR} set")
# The largest group runs past the 180-second default, as in test_auto_both_ways.py.
@pytest.mark.timeout(600)
@pytest.mark.parametrize("group", CELL_GROUPS)
async def test_capture_outcomes(api, bench_parts, _capture_file, group):
    # The capture measures the tree it runs in, never another checkout's editable install.
    print(f"cowork imported from {cowork.__file__}")
    assert Path(cowork.__file__).resolve().is_relative_to(TREE)
    async with api as client:
        _captured.extend(await run_group(client, bench_parts, CELL_GROUPS[group]))
