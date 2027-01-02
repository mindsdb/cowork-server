"""Auto, both ways: each cell of both_ways_auto.py runs at the head and is held to the outcome it had at the base,
the merge base 8e0f45467, whose code already holds Auto. ``FIXTURE`` holds the base's outcomes, which
both_ways_auto.py captured in a worktree of that commit.

The bar, per cell:

- (a) A click answers as it did at the base: the same status and refusal, the ask left in the same state, and the
  same decision given to a Claude Code agent's hook. Where the cell's reason names the click's outcome at the head
  (``Reason.click``), the click answers as that reason says.
- (b) Every change of what Auto did from the base is explained: Auto's side of the outcome (``AUTO_SIDE``) differs
  from the base's in exactly the cells ``why_changed`` names a reason for, and only in the fields that reason may
  change (``Reason.may_change``). A reason that changes only the log's words, or only the offer, allows no other
  field to move. A reason that names the keys it adds to Auto's go (``Reason.go_pick_adds``) allows exactly the
  base's go with those keys. A reason that turns an answer into a wait, or a wait into an answer, may change all of
  Auto's side, and bar (c) or (d) holds the head's side of its cell as it holds every other cell's.
- (c) At the head, in exactly the cells ``auto_answers`` names, the snapshot serves the card and offers Auto's
  whole answer (its decision and its option), the send marked ``by_auto`` is accepted, the ask records
  Auto's decision with ``answered_in`` ``auto`` (and ``go_by`` ``auto`` for a start) in the state a click leaves it
  (a hook's or ``ask_user``'s ask stays open until its agent takes the answer), and the work item's Auto decision
  log holds exactly the line ``auto_answers`` gives. A start records its go with the engine mode its card showed.
  A plan approval lets the agent go on in the mode it started in, never ``acceptEdits``: Auto approves a plan as
  shown and never restarts the agent.
- (d) In every other cell the snapshot serves the card and offers nothing, the ask stays open as it was (no answer
  sent, no go recorded), the log holds no line, no branch is made, and the send is refused with the status and code
  its opener pins (``OpenerSpec.declined``). That is 409 ``auto_declined`` where the answer's body takes the
  ``by_auto`` mark and the route reaches Auto's check. Where the body takes no mark, it is the route's own refusal
  of that body. Where the route refuses every Inbox answer to the ask before it reads the body, or the broker
  refuses every answer before Auto's check, as for an ask behind an older ask of its agent, it is the click's own
  refusal.
- (e) A wrong answer marked ``by_auto`` on an ask Auto answers, or Auto's Start sent from a coordinator's card that
  routes onto the hand-off: the snapshot offers Auto's own answer, and the send is refused 409 ``auto_declined``,
  or 422 for a plan approval with rows, whose body ``PlanAnswer`` refuses before Auto's check. The ask stays open
  as it was, and the log holds no new line.
- (f) A go Auto recorded, once the work item is back in Manual: the launch's go check refuses it and the ask opens
  again for the person's Start.
- (g) The snapshot and the answer route agree on the agent's queue: a card whose click the broker refused with
  ``older_ask_open`` shows held (``OpenAsk.queue_blocked``), and a card that shows held never takes the click's
  answer.

``auto_answers`` states the allow-list from cowork/factory/auto_mode.py's docstrings over the cell's own fields. It
never calls ``auto_answer``, so a change to the allow-list shows up here as a cell that misses its bar.

AUTO_BOTH_WAYS_TABLE=<file> writes the counts per 100 cells, both ways, each changed cell with its reason, and every
cell as Markdown, once every group ran in one process (``-n 0``) in a tree whose cowork package and tests hold
exactly its checkout's commit.
"""

import faulthandler
import json
import os
from collections import Counter
from pathlib import Path
from typing import get_args

import pytest
from anton.config.settings import AntonSettings
from pydantic import BaseModel, ConfigDict

from cowork.coding.contracts import PermissionMode
from cowork.db import session as db_session
from cowork.factory.ask_answers import invalid_answer
from cowork.factory.ask_records import Ask, AskKind, Harness, RepositoryAddRequest
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.auto_mode import auto_answer
from cowork.factory.contract import FACTORY_WORK_SETTINGS_PATH
from cowork.factory.handoffs import HandoffError
from cowork.factory.lineage import checkout_commit
from cowork.factory.model_menu import record_model_menu
from cowork.factory.models import AskRow
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_contracts import FLOW_AGENT_LABELS, WRITERS, FlowAgent
from cowork.factory.write_path import read_transaction
from tests.factory import both_ways_auto
from tests.factory.both_ways_auto import (
    ASKER_PATHS,
    CELL_GROUPS,
    CELLS,
    CODEX_PLANS,
    HARNESS_OF,
    MODES,
    OPTIONS,
    PLAN,
    PROJECT_MODES,
    QUESTION,
    SPECS,
    START_PATHS,
    TREE,
    WRONG_ANSWERS,
    AskAfter,
    AutoCell,
    AutoOutcome,
    AutoOutcomes,
    Bench,
    BenchParts,
    Opener,
    SendResult,
    Setting,
    StartPath,
    Variant,
    auto_log,
    cell_id,
    fixture_name,
    plant,
    run_group,
    set_mode,
    tree_mismatches,
)
from tests.factory.kept_cards import kept_card
from tests.factory.test_auto_mode import _card, _opened_on
from tests.factory.test_coordinator_prepares import CLAUDE_LEVELS, _menu
from tests.factory.test_launch_go import OWNER
from tests.factory.test_session_end import Store, open_ask
from tests.factory.test_start_box import START
from tests.factory.test_worktrees import git

# The fixtures each group's bench runs on.
api = both_ways_auto.api
bench_parts = both_ways_auto.bench_parts


@pytest.fixture(autouse=True)
def _no_thread_dump_mid_group():
    """CI dumps every thread's stack once a test passes two minutes (faulthandler_timeout=120 in
    scripts/test_shards.py). The largest groups run for minutes under coverage over many short-lived worker threads,
    and the dump walks the threads without the GIL, so one exiting mid-dump can crash the xdist worker. The group's
    own pytest.mark.timeout(600) still fails a hung group by name."""
    faulthandler.cancel_dump_traceback_later()
    yield

BASE_COMMIT = "8e0f4546741c586360b25a39966f0cd67d808bb2"
FIXTURE = Path(__file__).parent / "fixtures" / fixture_name(BASE_COMMIT)
TABLE_VAR = "AUTO_BOTH_WAYS_TABLE"
#: The folders whose files make the table: the cowork package the cells measure, and the tests that run them, hold
#: their bars and keep the base's fixture.
TABLE_TREE = ("cowork", "tests")

#: The paths an agent runs on MindsHub on: Claude · MindsHub, Codex · MindsHub and Anton.
ON_MINDSHUB = {"claude_mindshub", "codex_engine", "anton"}
#: The next-agent asks an agent's own hand-off, or the Sign off of its report before it (a click's or Auto's),
#: opened, and the agent each starts. The work item page's Start, an ended agent's card, a run again, a send back,
#: a coordinator's proposal, and a start opened again after it failed each wait on the user.
HANDOFF_STARTS: dict[Opener, FlowAgent] = {
    "hand_off_review": "review", "sign_off_opens_answer": "answer", "sign_off_opens_build": "build",
    "auto_sign_off_opens_review": "review", "routed_proposal": "review",
}
#: The kinds whose ask the Inbox never shows, so the window never sends Auto an answer for one: a tray send's reopen
#: go shows on its Sent row alone (``snapshot.read_factory_state``). No cell opens one, so neither column holds an
#: outcome for it, and ``test_auto_never_answers_a_reopen_go`` holds Auto's bar for it at the head.
INBOX_LESS_KINDS = {"writer_reopen"}
#: These human-only asks postdate the base capture. A kept card waits for the user to ask again, answer or dismiss.
#: Adding a repository and continuing a skill stop also require the user. test_auto_never_answers_a_kept_card
#: and test_user_answer_releases_only_the_reported_skill_stop exercise the head-only asks.
AUTO_LESS_KINDS = {"kept_ask", "repository_add", "skill_stop"}
#: The lines Auto wrote while the opener set its ask up: Auto's own Sign off of Build.
SETUP_LOG: dict[Opener, list[str]] = {"auto_sign_off_opens_review": ["Signed off Build's work."]}


def _wrong_send(cell: AutoCell) -> bool:
    """The window sends something other than Auto's answer, marked ``by_auto``."""
    return cell.variant in WRONG_ANSWERS or cell.opener == "routed_proposal"
#: The agent whose suggestion each hand-off carries.
SUGGESTERS: dict[Opener, FlowAgent] = {
    "hand_off_review": "build", "sign_off_opens_answer": "start_work", "sign_off_opens_build": "start_work",
}
#: The Your sign-off of Build, Debug and Review, which their own report opened, and its agent.
AUTO_SIGN_OFFS: dict[Opener, FlowAgent] = {
    "build_sign_off": "build", "debug_sign_off": "debug", "review_sign_off": "review",
}
#: The Claude Code plan of Build, Debug or Review itself, not a subagent's, and its agent. Build's plan after an
#: approval held for a restart that no start again carried out waits, so ``second_plan_hook`` is not here.
OWN_HOOK_PLANS: dict[Opener, FlowAgent] = {
    "claude_plan_hook": "build", "review_plan_hook": "review", "debug_plan_hook": "debug",
    "restart_plan_hook": "build",
}
#: The writer of each Codex plan.
CODEX_PLAN_AGENTS: dict[Opener, FlowAgent] = {
    "split_build_plan": "build", "codex_writer_plan": "build", "debug_codex_plan": "debug",
    "review_codex_plan": "review",
}
#: The settings that leave a next agent on Claude · MindsHub unwatched.
CLAUDE_HOLDS: set[Setting] = {"claude_skips", "claude_dont_ask", "claude_unreadable"}
#: The settings under which the base's Codex · MindsHub writer skipped asks, in its Code Project's own mode, so the
#: base's Auto left it to the person. The head's writer builds in Ask for approval under each.
BASE_ENGINE_HOLDS: set[Setting] = {"engine_skips", "engine_workspace"}
#: The agents that write no code, which the Codex engine always runs read only.
READ_ONLY: set[FlowAgent] = {"start_work", "answer", "pr_review", "coordinator"}
#: The effort a hosted Build's process runs at, as its spawn reports it (``test_hosted_tab_relaunch.spawn_body``):
#: ``restart_plan_hook``'s Build launches at high effort, and its tab's running effort is the spawn's.
HOSTED_RUNNING_EFFORT = "xhigh"
#: The refusal of Auto's plan approval with rows (the ``restart`` variant): ``PlanAnswer`` refuses the body, so the
#: route answers its invalid-answer 422 before Auto's check.
ROWS_REFUSED = (422, invalid_answer().body["detail"])
#: The words each next agent's path takes in Auto's line: its harness, and Claude's model, which the log shows as a
#: code span, as it shows each value an agent or the person wrote.
START_LABELS: dict[StartPath, str] = {
    "claude_mindshub": "Claude · MindsHub, `claude-opus-5-5`", "codex_engine": "Codex · MindsHub", "anton": "Anton",
}
#: The Anton settings under which the base's Auto started an Anton writer: the server's own write approval on, with
#: ``all`` unchecked writes held. ``anton_own_key`` keeps that approval and moves only the key.
BASE_ANTON_HOLDS_EVERY_WRITE: set[Setting] = {"anton_write_all", "anton_own_key"}


class Expected(BaseModel):
    """What Auto gives a cell's ask: the answer the snapshot offers, and the line its log takes."""

    model_config = ConfigDict(frozen=True)

    decision: str
    option: str | None = None
    line: str
    #: For a start on the Codex engine, the engine mode the go records: the one its card showed, the Code Project's
    #: own for an agent that writes code.
    engine_mode: str | None = None


def _start_runs_on_mindshub(path: StartPath | None, setting: Setting) -> bool:
    """Claude · MindsHub and Codex · MindsHub, and Anton while the person's Anton turns call MindsHub: the bench
    holds their MindsHub sign-in, and only their own key saved in Settings moves Anton onto it."""
    return path in ("claude_mindshub", "codex_engine") or (path == "anton" and setting != "anton_own_key")


def _label(agent: FlowAgent) -> str:
    return FLOW_AGENT_LABELS[agent]


def _start(cell: AutoCell, *, anton_waits: bool) -> Expected | None:
    """Start, when the next agent runs on MindsHub on both the picks the ask opened on and the person's own picks,
    and no setting would leave it unwatched: a hosted Claude setting that skips asks or can't be read. A Codex ·
    MindsHub writer builds in Ask for approval whatever its Project's mode. With ``anton_waits``, any Anton agent
    waits on the person whatever the server's own write approval says, since Anton's write check can miss a write."""
    agent = HANDOFF_STARTS[cell.opener]
    if not (_start_runs_on_mindshub(cell.next_path, cell.setting)
            and _start_runs_on_mindshub(cell.prefill, cell.setting)):
        return None
    if cell.next_path == "claude_mindshub" and cell.setting in CLAUDE_HOLDS or cell.next_path == "anton" and anton_waits:
        return None
    assert cell.next_path is not None
    picks = [START_LABELS[cell.next_path], "high effort"]
    suggested = (f", as {_label(SUGGESTERS[cell.opener])} suggested"
                 if cell.prefill != cell.next_path and cell.opener in SUGGESTERS else "")
    engine_mode = None
    if cell.next_path == "codex_engine":
        engine_mode = "read_only" if agent in READ_ONLY else PROJECT_MODES.get(cell.setting, PermissionMode.supervised)
    return Expected(decision="start", line=f"Started {_label(agent)} on {', '.join(picks)}{suggested}.",
                    engine_mode=engine_mode)


def _plan_line(cell: AutoCell, agent: str) -> str:
    """Auto's line for a plan it approved, naming the effort the build goes on at, the high effort
    every asker runs at, and on Claude Code, the one harness that takes Ultracode, its Ultracode, off."""
    assert cell.asker is not None
    ultracode = " with Ultracode off" if HARNESS_OF[cell.asker][0] == "claude_code" else ""
    return f"Approved {agent}'s plan, for a build at high effort{ultracode}."


def auto_answers(cell: AutoCell, *, anton_waits: bool = True) -> Expected | None:
    """What Auto gives the cell's ask, or None when the ask waits on the user. A wrong answer marked ``by_auto``
    changes only what the window sends, so its cell expects Auto's own answer here. Without ``anton_waits``, what it
    gives where Auto may start an Anton agent, as the base's could."""
    # Auto answers only on a work item in Auto, for an ask that first opened after the item's mode last changed,
    # only when the agent that asks runs on MindsHub by its newest launch, and for a question, a plan or a sign-off
    # only when the asker is the work item's current agent. An ask behind an older ask of its agent waits until
    # that ask closes, since the broker answers it only then.
    if (cell.mode != "auto" or cell.asker not in ON_MINDSHUB
            or cell.variant in ("relaunched_own", "earlier_agent", "behind_older_ask")):
        return None
    if cell.asker == "anton" and cell.setting == "anton_own_key":
        return None
    if cell.opener in HANDOFF_STARTS:
        return _start(cell, anton_waits=anton_waits)
    if cell.opener in AUTO_SIGN_OFFS:
        return Expected(decision="sign_off", line=f"Signed off {_label(AUTO_SIGN_OFFS[cell.opener])}'s work.")
    if cell.opener in OWN_HOOK_PLANS:
        # Auto approves the plan as shown, on what the process runs at, whatever the plan suggests.
        agent = _label(OWN_HOOK_PLANS[cell.opener])
        if cell.opener == "restart_plan_hook":
            return Expected(decision="plan_accepted", line=(
                f"Approved {agent}'s plan, for a build at {HOSTED_RUNNING_EFFORT} effort with Ultracode off."))
        return Expected(decision="plan_accepted", line=_plan_line(cell, agent))
    if cell.opener in CODEX_PLANS:
        if cell.opener != "split_build_plan" and cell.asker != "codex_engine":
            return None
        return Expected(decision="approve_review_edits", line=_plan_line(cell, _label(CODEX_PLAN_AGENTS[cell.opener])))
    if cell.opener == "ask_user_suggested":
        # The question and its option go into the line as code spans.
        return Expected(decision="answer", option=OPTIONS[1], line=(
            f'Answered Plan\'s question "`{QUESTION}`" with its suggested option, "`{OPTIONS[1]}`".'))
    return None


#: What an outcome says Auto did, beside the click: whether the snapshot served the card and the answer it offered,
#: the send marked ``by_auto`` and the ask, the go and the branch it left, the go check once back in Manual, and the
#: Auto decision log.
AUTO_SIDE = {"carded", "offered", "auto", "go_pick", "branch", "launch", "log"}


class Reason(BaseModel):
    """Why Auto's side of a cell changed from the base, and the fields of Auto's side (``AUTO_SIDE``) that the
    change may move. A move of any other field is no part of it."""

    model_config = ConfigDict(frozen=True)

    why: str
    may_change: frozenset[str]
    #: The click's outcome at the head, where the change moves the click too. None holds the click to the base's.
    click: SendResult | None = None
    #: The keys the change adds to the base's go, and their values, where it moves the go: the head's go must be the
    #: base's with exactly these. None lets ``go_pick`` move as ``may_change`` says.
    go_pick_adds: dict[str, str | bool] | None = None

    def __hash__(self) -> int:
        # Each reason's words are its own, and a click's ``delivered`` dict can't be hashed.
        return hash(self.why)


#: Why Auto's side of a cell changed from the base, one reason per change the head makes.
ANTON_WAITS = Reason(may_change=AUTO_SIDE, why=(
    "Auto leaves each Anton start to the person: a Factory Anton agent asks before the writes outside Cowork that "
    "Anton's write check finds, whatever the server's own ANTON_WRITE_APPROVAL says, and the check can miss one. The "
    "base started an Anton writer while that setting held every write, and one that writes no code under any setting."
))
CODE_SPANS = Reason(may_change={"log"}, why=(
    "Auto's log shows each value an agent or the person wrote, such as Claude's model, a question and its option, "
    "as a code span. The base wrote it as text with its Markdown punctuation escaped."
))
CODE_SPANS_IN_AUTO_MODE = Reason(may_change={"log", "go_pick"}, go_pick_adds={"permission_mode": "auto"}, why=(
    CODE_SPANS.why + " The work item is in Auto, so Auto's go starts the Claude Code agent with "
    "``--permission-mode auto`` (``first_start.claude_permission``), where the base recorded no permission mode."
))
CODEX_ASKS = Reason(may_change={"go_pick"}, go_pick_adds={"ask_first": True}, why=(
    "Every Codex go records Ask in the Inbox (``go_records.codex_asks_first``). The base's Auto recorded none."
))
ENGINE_ASKS_ON_ANY_PROJECT = Reason(may_change=AUTO_SIDE, why=(
    "A Codex · MindsHub writer builds in Ask for approval on a Full access or Approve for me Project, so Auto starts "
    "it and approves its plan there. The base's writer ran in the Project's own mode and asked nothing, so the base's "
    "Auto left both to the person."
))
PLAN_BUILD = Reason(may_change={"log"}, why=(
    "Auto's line for a plan it approved with no restart names the effort the build goes on at, and on Claude Code "
    "its Ultracode, from the agent's running process or its launch. The base wrote \"as written\" for each such plan."
))
PERMISSIONS_ANY_ORDER = Reason(may_change=frozenset(), why=(
    "A Claude Code permission dialog neither waits behind its agent's older asks nor holds its later ones, since each "
    "PermissionRequest hook holds its own tool call and Claude Code applies the hook's answer to that call. Only its "
    "twin, an older dialog for the same input in the same prompt with no answer sent, still holds it. The base "
    "refused a click on a dialog behind any older ask of its agent with older_ask_open. Auto never answers a "
    "permission, so its side is as it was."
), click=SendResult(status=200, ask=AskAfter(state="open", decision="allow_once", sent=True),
                    delivered={"behavior": "allow"}))
DIALOG_HOLDS_NO_QUESTION = Reason(may_change={"auto"}, why=(
    "A Claude Code permission dialog no longer holds its agent's later asks, so the agent's question beside an older "
    "dialog takes a click at once, and Auto's send reaches Auto's own check, which leaves a Claude Code question to "
    "the person. The base refused both with older_ask_open."
), click=SendResult(status=200, ask=AskAfter(state="open", decision=OPTIONS[0], sent=True), delivered={
    "behavior": "allow", "updatedInput": {"questions": [{
        "question": QUESTION, "header": "Replica", "multiSelect": False,
        "options": [{"label": option, "description": f"The {option} replica"} for option in OPTIONS],
    }], "answers": {QUESTION: OPTIONS[0]}},
}))
DIALOG_HOLDS_NO_PLAN = Reason(may_change=AUTO_SIDE, why=(
    "A Claude Code permission dialog no longer holds its agent's later asks, so the agent's plan beside an older "
    "dialog takes a click at once, and Auto approves it as it approves a plan that opens alone. The base refused "
    "both with older_ask_open."
), click=SendResult(status=200, ask=AskAfter(state="open", decision="plan_accepted", sent=True), delivered={
    "behavior": "allow", "updatedInput": {"plan": f"# Plan\n\n{PLAN}", "planFilePath": "/plans/retry.md"},
    "updatedPermissions": [{"type": "setMode", "mode": "default", "destination": "session"}],
}))
QUEUED = Reason(may_change={"offered"}, why=(
    "The snapshot offers no Auto answer for an ask behind an older ask of its agent, since the broker refuses every "
    "answer to it until that ask closes. The base offered one, which the broker refused."
))
EDITED_WHILE_WAITING = Reason(may_change=AUTO_SIDE, why=(
    "Auto starts the agent of a next-agent ask that the person's change of the work item's repositories opened "
    "again, on the picks it opened on again. The base left every ask opened again to the person."
))
ASKED_AGAIN = Reason(may_change=AUTO_SIDE, why=(
    "A question asked again after Cowork restarted is Auto's only when the question first opened in Auto. The base "
    "answered the retry of a question that was open when the person switched to Auto."
))
PLAN_AS_SHOWN = Reason(may_change={"offered", "auto", "log"}, why=(
    "Auto approves a writer's plan as shown, on the effort and Ultracode its process runs at, and never restarts "
    "the agent. So for a plan that suggests other picks it offers and sends a plain approval, the hook lets the "
    "agent go on in default mode, and the log names the running effort. The base offered the plan's suggestion as "
    "a restart, the hook held the agent with its restart deny, and the log named the suggested effort."
))
AUTO_TAKES_NO_ROWS = Reason(may_change={"auto"}, why=(
    "A plan approval marked by_auto that carries rows is refused 422 by its body, since Auto never restarts an "
    "agent. The base read the body and refused it 409 auto_declined, as an answer that wasn't Auto's."
))
#: Claude Code's asks for an MCP tool whose input the base's card couldn't show.
ARGUMENT_CARDS = frozenset({
    "linear_ticket_create", "linear_sub_issues", "ask_for_reviews", "pr_review_post_comments", "drafted_message",
})
ARGUMENTS_SHOWN = Reason(may_change={"auto"}, why=(
    "A Claude Code card for an MCP tool states each of the tool's arguments, so the Inbox answers it, and a click's "
    "Allow once goes to the agent. The send marked ``by_auto`` is refused as any permission's is. The base's card "
    "couldn't show these tools' arguments, so only the tab answered, and a click and Auto's send both found no hold."
), click=SendResult(status=200, ask=AskAfter(state="open", decision="allow_once", sent=True),
                    delivered={"behavior": "allow"}))
REASONS = (ANTON_WAITS, CODE_SPANS, CODE_SPANS_IN_AUTO_MODE, CODEX_ASKS, ENGINE_ASKS_ON_ANY_PROJECT, PLAN_BUILD,
           QUEUED, EDITED_WHILE_WAITING, ASKED_AGAIN, PLAN_AS_SHOWN, AUTO_TAKES_NO_ROWS, ARGUMENTS_SHOWN, PERMISSIONS_ANY_ORDER, DIALOG_HOLDS_NO_QUESTION,
           DIALOG_HOLDS_NO_PLAN)


def _base_started_anton(cell: AutoCell) -> bool:
    """Whether the base's Auto started the cell's next agent on Anton, where the head waits on the person: one that
    writes no code, or a writer under a server write approval that holds every write."""
    return (cell.next_path == "anton" and auto_answers(cell, anton_waits=False) is not None
            and (HANDOFF_STARTS.get(cell.opener) not in WRITERS or cell.setting in BASE_ANTON_HOLDS_EVERY_WRITE))


def why_changed(cell: AutoCell) -> Reason | None:
    """Why Auto's side of the cell (``AUTO_SIDE``) differs from the base's, or None where it is the same."""
    if cell.variant == "behind_older_ask" and auto_answers(cell.model_copy(update={"variant": "none"})) is not None:
        return QUEUED
    if cell.variant == "beside_older_permission" and cell.opener == "claude_question_hook":
        return DIALOG_HOLDS_NO_QUESTION
    if cell.variant == "beside_older_permission" and cell.opener == "claude_plan_hook":
        return DIALOG_HOLDS_NO_PLAN
    if cell.variant in ("beside_older_permission", "beside_older_question"):
        return PERMISSIONS_ANY_ORDER
    if cell.variant == "edited_while_waiting":
        return EDITED_WHILE_WAITING
    if cell.variant == "asked_again_after_restart" and cell.mode == "auto_after":
        return ASKED_AGAIN
    if _base_started_anton(cell):
        return ANTON_WAITS
    if cell.opener in ARGUMENT_CARDS:
        return ARGUMENTS_SHOWN
    expected = auto_answers(cell)
    if expected is None:
        return None
    if cell.variant == "restart":
        return AUTO_TAKES_NO_ROWS
    if _wrong_send(cell):
        return None
    if cell.setting in BASE_ENGINE_HOLDS and (
            cell.asker == "codex_engine" and cell.opener in CODEX_PLANS
            or cell.next_path == "codex_engine" and HANDOFF_STARTS.get(cell.opener) in WRITERS):
        return ENGINE_ASKS_ON_ANY_PROJECT
    if expected.decision == "start" and cell.next_path == "codex_engine":
        return CODEX_ASKS
    if expected.decision == "start" and cell.next_path == "claude_mindshub":
        # The go check refuses Auto's go once the item went back to Manual, so neither side records a go.
        return CODE_SPANS if cell.variant == "manual_before_launch" else CODE_SPANS_IN_AUTO_MODE
    if expected.decision == "answer":
        return CODE_SPANS
    if cell.opener == "restart_plan_hook":
        return PLAN_AS_SHOWN
    if expected.decision in ("plan_accepted", "approve_review_edits"):
        return PLAN_BUILD
    return None


def _why(cell: AutoCell) -> str:
    """The table's words for why the cell's Auto side changed."""
    reason = why_changed(cell)
    return reason.why if reason is not None else "UNEXPLAINED"


def _fixture() -> dict[AutoCell, AutoOutcome]:
    captured = AutoOutcomes.model_validate(json.loads(FIXTURE.read_text(encoding="utf-8")))
    assert captured.commit == BASE_COMMIT
    return {outcome.cell: outcome for outcome in captured.outcomes}


OPEN = AskAfter(state="open")


def _accepted(status: int | None) -> bool:
    return status is not None and 200 <= status < 300


def _offer(offered: dict | None) -> dict | None:
    return None if offered is None else {name: offered.get(name) for name in ("decision", "option")}


def _answered(head: AutoOutcome, expected: Expected) -> list[str]:
    """Bar (c)."""
    misses: list[str] = []
    assert head.click is not None and head.click.ask is not None and head.auto is not None
    offer = {"decision": expected.decision, "option": expected.option}
    if not head.carded or _offer(head.offered) != offer:
        misses.append(f"(c) carded {head.carded}, offered {head.offered}, not {offer}")
    # A question records the option it answers with as its decision.
    recorded = AskAfter(state=head.click.ask.state, decision=expected.option or expected.decision,
                        go_by="auto" if expected.decision == "start" else None, answered_in="auto",
                        sent=head.click.ask.sent)
    log = [expected.line, *SETUP_LOG.get(head.cell.opener, [])]
    if head.cell.variant == "manual_before_launch":
        # The go check refused Auto's go once the item went back to Manual, and says so in the log.
        log = [f"{_label(HANDOFF_STARTS[head.cell.opener])} did not start, because the work item went back to Manual.",
               *log]
    if not _accepted(head.auto.status) or head.auto.ask != recorded or head.log != log:
        misses.append(f"(c) by_auto {head.auto}, log {head.log}, not {recorded} and {log}")
    if expected.decision == "start" and (head.go_pick or {}).get("engine_permission_mode") != expected.engine_mode:
        misses.append(f"(c) go {head.go_pick}, not engine mode {expected.engine_mode}")
    if expected.decision == "plan_accepted" and head.auto.delivered is not None:
        given = json.dumps(head.auto.delivered)
        if "acceptEdits" in given or head.auto.delivered.get("behavior") != "allow":
            misses.append(f"(c) the hook gave the agent {head.auto.delivered}")
    return misses


def _left_open(head: AutoOutcome, refusal: tuple[int | None, str | None], bar: str) -> list[str]:
    """Bars (d) and (e): the send refused as pinned, and the ask, the log and the branch as they were."""
    assert head.auto is not None
    if ((head.auto.status, head.auto.reason) != refusal or head.auto.ask != OPEN or head.go_pick is not None
            or head.log != SETUP_LOG.get(head.cell.opener, []) or head.branch):
        return [(f"({bar}) by_auto {head.auto}, go {head.go_pick}, branch {head.branch}, log {head.log}, "
                 f"not refused {refusal}")]
    return []


def _auto_side(outcome: AutoOutcome) -> dict:
    return outcome.model_dump(include=AUTO_SIDE)


def _changed_fields(head: AutoOutcome, base: AutoOutcome) -> set[str]:
    """The fields of Auto's side (``AUTO_SIDE``) in which ``head`` differs from ``base``."""
    head_side, base_side = _auto_side(head), _auto_side(base)
    return {name for name in AUTO_SIDE if head_side[name] != base_side[name]}


def _explained(head: AutoOutcome, base: AutoOutcome) -> list[str]:
    """Bar (b): Auto's side changed from the base exactly where ``why_changed`` names a reason, only in the fields
    that reason may change, and for a reason that names what it adds to the go (``Reason.go_pick_adds``), the head's
    go is the base's with exactly those keys."""
    reason = why_changed(head.cell)
    changed = _changed_fields(head, base)
    sides = f"{_auto_side(base)} at the base, {_auto_side(head)} at the head"
    if reason is None:
        return [f"(b) Auto's side changed in {sorted(changed)} with no reason named: {sides}"] if changed else []
    if not changed:
        # A reason that changes only the click leaves Auto's side as it was.
        return [f"(b) Auto's side is as it was at the base, where this change was named: {reason.why}"
                ] if reason.may_change else []
    if beyond := changed - reason.may_change:
        return [f"(b) Auto's side changed in {sorted(beyond)}, which this reason doesn't change: {reason.why} "
                f"{sides}"]
    if reason.go_pick_adds is not None and head.go_pick != {**(base.go_pick or {}), **reason.go_pick_adds}:
        return [f"(b) Auto's go is {head.go_pick} at the head, not the base's {base.go_pick} with exactly "
                f"{reason.go_pick_adds}: {reason.why}"]
    return []


def _misses(head: AutoOutcome, base: AutoOutcome) -> list[str]:
    """Every part of the bar ``head`` misses, against ``base``."""
    misses: list[str] = []
    if head.kind != SPECS[head.cell.opener].kind or base.kind != SPECS[base.cell.opener].kind:
        return [f"opened {base.kind} at the base and {head.kind} at the head"]
    assert head.click is not None and head.auto is not None and base.click is not None
    reason = why_changed(head.cell)
    click = reason.click if reason is not None and reason.click is not None else base.click
    if head.click != click:
        misses.append(f"(a) click {base.click} at the base, {head.click} at the head, not {click}")
    if (head.click.reason == "older_ask_open" and not head.held) or (head.held and _accepted(head.click.status)):
        misses.append(f"(g) the card shows held {head.held}, and the click answered {head.click}")
    misses += _explained(head, base)
    expected = auto_answers(head.cell)
    if _wrong_send(head.cell) and expected is not None:
        offer = {"decision": expected.decision, "option": expected.option}
        if not head.carded or _offer(head.offered) != offer:
            misses.append(f"(e) carded {head.carded}, offered {head.offered}, not {offer}")
        refusal = ROWS_REFUSED if head.cell.variant == "restart" else (409, "auto_declined")
        return misses + _left_open(head, refusal, "e")
    if expected is not None:
        misses += _answered(head, expected)
        if head.cell.variant == "manual_before_launch":
            launch = head.launch
            if launch is None or _accepted(launch.status) or launch.ask is None or launch.ask.state != "open":
                misses.append(f"(f) the go check once back in Manual: {launch}")
        return misses
    declined = SPECS[head.cell.opener].declined
    if head.cell.variant == "earlier_agent" and head.cell.opener in AUTO_SIGN_OFFS:
        # The sign-off route refuses every answer to a sign-off whose agent is no longer the current one
        # (``go_changed``), a click's too, before it reads the mark.
        declined = "as_click"
    if head.cell.variant == "behind_older_ask" and declined == (409, "auto_declined"):
        # The broker refuses every answer to an ask behind an older ask of its agent (``older_ask_open``), a
        # click's too, before Auto's check. A body that takes no mark is refused before the broker reads it.
        declined = "as_click"
    refusal = (head.click.status, head.click.reason) if declined == "as_click" else declined
    if not head.carded or head.offered is not None:
        misses.append(f"(d) carded {head.carded}, offered {head.offered}")
    return misses + _left_open(head, refusal, "d")


def test_cells_cover_every_kind_path_mode_setting_and_variant():
    """The cells open every kind of ask the code has, on every harness path, in every mode, under every setting,
    with every variant."""
    assert {SPECS[cell.opener].kind for cell in CELLS} == set(get_args(AskKind)) - INBOX_LESS_KINDS - AUTO_LESS_KINDS
    assert {cell.asker for cell in CELLS} - {None} == set(ASKER_PATHS)
    assert {harness for harness, _ in HARNESS_OF.values()} == set(get_args(Harness))
    assert {cell.next_path for cell in CELLS} - {None} == set(START_PATHS)
    assert {cell.prefill for cell in CELLS} - {None} == set(START_PATHS)
    assert {cell.mode for cell in CELLS} == set(MODES)
    assert {cell.setting for cell in CELLS} == set(get_args(Setting))
    assert {cell.variant for cell in CELLS} == set(get_args(Variant))
    # Each decision of (c) holds on some cell, and (d) on some cell.
    decisions = {expected.decision if (expected := auto_answers(cell)) else None for cell in CELLS}
    assert decisions == {None, "start", "sign_off", "plan_accepted", "approve_review_edits", "answer"}


def test_each_reason_names_a_cell():
    """Each change the head makes from the base names a cell, so a reason no cell shows is gone."""
    assert {why_changed(cell) for cell in CELLS} == {None, *REASONS}


def test_a_reason_explains_only_the_fields_it_changes():
    """A named change passes bar (b) only in the fields its reason may change: a reason that changes the log's
    words and adds ``--permission-mode auto`` to the go explains no move of the branch, and no other move of the go:
    another harness, another model, or a go that adds nothing."""
    cell = AutoCell(opener="hand_off_review", asker="claude_mindshub", next_path="claude_mindshub",
                    prefill="claude_mindshub", mode="auto")
    assert why_changed(cell) == CODE_SPANS_IN_AUTO_MODE
    base = AutoOutcome(cell=cell, kind="next_agent", go_pick={"harness": "claude_code"}, log=["Started at the base."])
    head = base.model_copy(update={"log": ["Started at the head."],
                                   "go_pick": {"harness": "claude_code", "permission_mode": "auto"}})
    assert _explained(head, base) == []
    assert _explained(base, base) != []
    assert _explained(head.model_copy(update={"branch": True}), base) != []
    assert _explained(head.model_copy(update={"go_pick": {"harness": "codex_engine", "permission_mode": "auto"}}),
                      base) != []
    assert _explained(head.model_copy(update={"go_pick": {
        "harness": "claude_code", "permission_mode": "auto", "model": "claude-haiku-4-5",
    }}), base) != []
    assert _explained(head.model_copy(update={"go_pick": base.go_pick}), base) != []
    # A go the go check refused starts nothing, so only the log's words may change.
    refused = cell.model_copy(update={"variant": "manual_before_launch"})
    assert why_changed(refused) == CODE_SPANS
    no_go = AutoOutcome(cell=refused, kind="next_agent", log=["Started at the base."])
    assert _explained(no_go.model_copy(update={"log": ["Started at the head."]}), no_go) == []
    assert _explained(no_go.model_copy(update={"go_pick": {"permission_mode": "auto"}}), no_go) != []


def test_fixture_holds_every_cell():
    assert set(_fixture()) == set(CELLS)


def test_a_capture_measures_only_the_commit_it_names(tmp_path, monkeypatch):
    """The capture's check finds each file of the tree's cowork package that isn't the named commit's, a changed
    file and a Python file the commit doesn't hold, and reads the commit from the tree's own repository even where
    the environment points git at another. The table's check covers the tree's tests too."""
    tree = tmp_path / "tree"
    (tree / "cowork").mkdir(parents=True)
    git(tree, "init", "-q")
    (tree / "cowork" / "auto_mode.py").write_text("ANSWERS = True\n", encoding="utf-8")
    (tree / "README.md").write_text("one\n", encoding="utf-8")
    git(tree, "add", ".")
    git(tree, "commit", "-q", "-m", "one")
    commit = git(tree, "rev-parse", "HEAD")
    other = tmp_path / "other"
    other.mkdir()
    git(other, "init", "-q")
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    assert tree_mismatches(root=tree, commit=commit) == []
    # The capture measures the cowork package alone.
    (tree / "README.md").write_text("two\n", encoding="utf-8")
    assert tree_mismatches(root=tree, commit=commit) == []
    (tree / "cowork" / "auto_mode.py").write_text("ANSWERS = False\n", encoding="utf-8")
    (tree / "cowork" / "extra.py").write_text("", encoding="utf-8")
    assert tree_mismatches(root=tree, commit=commit) == ["cowork/auto_mode.py", "cowork/extra.py"]
    # The table measures the tests too.
    (tree / "tests").mkdir()
    (tree / "tests" / "helper.py").write_text("", encoding="utf-8")
    assert tree_mismatches(root=tree, commit=commit) == ["cowork/auto_mode.py", "cowork/extra.py"]
    assert tree_mismatches(root=tree, commit=commit, paths=TABLE_TREE) == [
        "cowork/auto_mode.py", "cowork/extra.py", "tests/helper.py",
    ]


def test_the_bench_reads_no_env_file_for_antons_write_approval(bench_parts, monkeypatch, tmp_path):
    """The bench's ``none`` leaves the server's own write approval at Anton's default, off, whatever .env file the
    machine that runs the cells holds."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("ANTON_WRITE_APPROVAL=true\n", encoding="utf-8")
    assert AntonSettings().write_approval is False


@pytest.mark.parametrize("opener", SUGGESTERS)
async def test_claude_suggestion_needs_a_menu_and_preserves_the_personal_hold(
    api, bench_parts: BenchParts, opener: Opener,
):
    """Inspect the actual card before the comparison's _with_next_path can replace the proposal.

    A hand-off can carry the asking agent's MindsHub sign-in. The personal kind row still requires a click.
    """
    cell = AutoCell(opener=opener, asker="claude_mindshub", next_path="claude_mindshub", prefill="claude_own",
                    mode="auto")
    async with api as client:
        bench = Bench(client, bench_parts.home.db_uri, bench_parts.project_id, bench_parts.folder)
        async with both_ways_auto._prefill(bench, cell.prefill):
            with pytest.raises(HandoffError, match="invalid_argument") as refused:
                await both_ways_auto.OPEN[opener](bench, cell)
            assert refused.value.hint
            assert "No Claude models are listed yet. Leave recommended_model out." in refused.value.hint
            assert not read_factory_state(db_uri=bench.db_uri, owner_user_id=OWNER).open_asks

            release = "claude-opus-5-7"
            record_model_menu(db_uri=bench.db_uri, owner=OWNER, menu=_menu({release: CLAUDE_LEVELS}))
            opened = await both_ways_auto.OPEN[opener](bench, cell)
            assert opened.ask_id is not None
            card = _card(bench_parts.home, opened.ask_id)
            assert _opened_on(card) == {**both_ways_auto.START_PICKS["claude_mindshub"], "model": release}
            assert (card.proposal.suggested_by, card.proposal.recommended_model) == (SUGGESTERS[opener], release)
            assert (card.auto, card.auto_start_hold) == (None, "kind_own_login")


async def test_a_suggestion_onto_anton_reaches_the_card_through_step_done_alone(
    api, bench_parts: BenchParts, monkeypatch,
):
    """A cell that suggests Anton keeps the proposal ``step_done`` opened. With "Suggest each agent's picks" off,
    the hand-off drops the suggestion, so the card opens on the person's own picks, and Auto starts Review on
    Claude · MindsHub where the suggestion would have left it waiting, since Anton runs on their own key."""
    # The window's settings routes write the store the Factory reads, as one database is outside tests.
    monkeypatch.setattr(db_session.settings.database, "uri", bench_parts.home.db_uri)
    cell = AutoCell(opener="hand_off_review", asker="claude_mindshub", next_path="anton", prefill="claude_mindshub",
                    mode="auto", setting="anton_own_key")
    async with api as client:
        dropped = await client.put(FACTORY_WORK_SETTINGS_PATH, headers=START,
                                   json={"suggest_picks": False, "new_work_item_mode": "manual"})
        assert dropped.status_code == 200, dropped.text
        outcome, = await run_group(client, bench_parts, [cell])
    assert (outcome.offered or {}).get("decision") == "start", outcome
    assert (outcome.go_pick or {}).get("harness") == "claude_code", outcome


class Row(BaseModel):
    """One cell's outcome at the base and at the head."""

    model_config = ConfigDict(frozen=True)

    base: AutoOutcome
    head: AutoOutcome


ROWS: list[Row] = []


# The largest group runs about 70 seconds under coverage on a fast machine, past the 180-second default on CI.
@pytest.mark.timeout(600)
@pytest.mark.parametrize("group", CELL_GROUPS)
async def test_auto_both_ways(api, bench_parts: BenchParts, group: Opener, monkeypatch):
    if group in SUGGESTERS:
        # Keep the historical release on the menu so the click and Auto still measure the same start.
        record_model_menu(db_uri=bench_parts.home.db_uri, owner=OWNER, menu=_menu({"claude-opus-5-5": CLAUDE_LEVELS}))
    if group == "draft_pr_hook":
        # This bench has no repository. Give Auto an eligible draft and keep the real permission hook and
        # approval policy. test_draft_pr_publication.py exercises the repository checks with actual commits.
        from cowork.factory import hooks
        from cowork.factory.draft_prs import DraftPrHookCheck

        monkeypatch.setattr(hooks, "check_draft_hook", lambda **_: DraftPrHookCheck(revision="a" * 40))
    base = _fixture()
    async with api as client:
        outcomes = await run_group(client, bench_parts, CELL_GROUPS[group])
    ROWS.extend(Row(base=base[outcome.cell], head=outcome) for outcome in outcomes)
    misses = {cell_id(outcome.cell): found for outcome in outcomes
              if (found := _misses(outcome, base[outcome.cell]))}
    assert not misses, "\n".join(f"{cell}: {'; '.join(found)}" for cell, found in misses.items())


def _per_100(*, count: int, of: int) -> str:
    return f"{100 * count / of:.1f}" if of else "-"


def _auto_words(outcome: AutoOutcome) -> str:
    """Auto's side of one outcome for the table: what the snapshot offered, what the send marked ``by_auto`` got,
    and the log's newest line."""
    if outcome.auto is None:
        return "opened no ask"
    offered = (outcome.offered or {}).get("decision") or "nothing"
    sent = f"{outcome.auto.status} {outcome.auto.reason or ''}".strip()
    newest = outcome.log[0] if outcome.log else "no line"
    return f"offered {offered}; sent {sent}; log: {newest}".replace("|", "\\|")


def _auto_answered(outcome: AutoOutcome) -> bool:
    return outcome.auto is not None and _accepted(outcome.auto.status)


def _table(*, rows: list[Row], head: str) -> str:
    """The pull request's table: the counts per 100 cells, each changed cell with its reason, and every cell."""
    order = {cell: index for index, cell in enumerate(CELLS)}
    rows = sorted(rows, key=lambda row: order[row.head.cell])
    total = len(rows)
    answered_base = sum(_auto_answered(row.base) for row in rows)
    answered_head = sum(_auto_answered(row.head) for row in rows)
    # Both ways: the cells the head holds that the base answered, and the cells it answers that the base held.
    newly_held = sum(_auto_answered(row.base) and not _auto_answered(row.head) for row in rows)
    newly_answered = sum(_auto_answered(row.head) and not _auto_answered(row.base) for row in rows)
    changed = [row for row in rows if _changed_fields(row.head, row.base)]
    by_reason = Counter(_why(row.head.cell) for row in changed)
    missed = sum(bool(_misses(row.head, row.base)) for row in rows)
    lines = [
        "# Auto, both ways",
        "",
        f"TLDR; Over {total} cells, Auto answers {answered_base} at the base ({BASE_COMMIT[:9]}) and "
        f"{answered_head} at the head ({head[:9]}): the head holds {newly_held} cells the base answered and answers "
        f"{newly_answered} cells the base held. Auto's side changes in {len(changed)} cells, "
        f"{by_reason['UNEXPLAINED']} of them with no reason, and {missed} cells miss their bar at the head.",
        "",
        "tests/factory/test_auto_both_ways.py wrote this table from real runs through the routes the window calls. "
        f"The base column is the fixture tests/factory/fixtures/{FIXTURE.name}, which tests/factory/both_ways_auto.py "
        f"captured in a worktree of {BASE_COMMIT[:9]}. No measured rates exist for these asks, so every cell weighs "
        "the same, and each count per 100 counts cells, not asks in use.",
        "",
        "## Counts",
        "",
        f"| | Base {BASE_COMMIT[:9]} | Head {head[:9]} |",
        "|---|---|---|",
        f"| Cells | {total} | {total} |",
        f"| Auto answers | {answered_base} | {answered_head} |",
        f"| Auto answers per 100 cells | {_per_100(count=answered_base, of=total)} | "
        f"{_per_100(count=answered_head, of=total)} |",
        f"| Cells the base answered that the head holds | | {newly_held} |",
        f"| Cells the base answered that the head holds, per 100 cells | | {_per_100(count=newly_held, of=total)} |",
        f"| Cells the base held that the head answers | | {newly_answered} |",
        f"| Cells the base held that the head answers, per 100 cells | | "
        f"{_per_100(count=newly_answered, of=total)} |",
        f"| Cells whose Auto side changed | | {len(changed)} |",
        f"| Changed cells per 100 cells | | {_per_100(count=len(changed), of=total)} |",
        f"| Cells that miss their bar | | {missed} |",
        "",
        "## Changes by reason",
        "",
        "| Reason | Cells | Per 100 cells |",
        "|---|---|---|",
        *(f"| {reason} | {count} | {_per_100(count=count, of=total)} |" for reason, count in by_reason.most_common()),
        "",
        "## Changed cells",
        "",
        "| Cell | Base | Head | Why |",
        "|---|---|---|---|",
        *(f"| {cell_id(row.head.cell)} | {_auto_words(row.base)} | {_auto_words(row.head)} | "
          f"{_why(row.head.cell)} |" for row in changed),
        "",
        "## Every cell",
        "",
        "| Cell | Base | Head |",
        "|---|---|---|",
        *(f"| {cell_id(row.head.cell)} | {_auto_words(row.base)} | {_auto_words(row.head)} |" for row in rows),
    ]
    return "\n".join(lines) + "\n"


def test_the_table_counts_both_ways():
    """The table counts the cells the head holds that the base answered apart from the cells it answers that the
    base held, so a move one way never hides a move the other way."""
    accepted, declined = SendResult(status=200), SendResult(status=409, reason="auto_declined")
    held, answered = CELLS[0], CELLS[1]
    rows = [
        Row(base=AutoOutcome(cell=held, kind=None, auto=accepted),
            head=AutoOutcome(cell=held, kind=None, auto=declined)),
        Row(base=AutoOutcome(cell=answered, kind=None, auto=declined),
            head=AutoOutcome(cell=answered, kind=None, auto=accepted)),
    ]
    table = _table(rows=rows, head="0" * 40)
    assert "| Cells the base answered that the head holds | | 1 |" in table
    assert "| Cells the base held that the head answers | | 1 |" in table


@pytest.fixture(scope="module", autouse=True)
def _write_table():
    """Write the table once every group ran, naming the head by the commit its tree holds exactly. Nothing is
    written when a group was left out, or when the tree's cowork package or tests hold a change its checked-out
    commit doesn't (``TABLE_TREE``)."""
    yield
    if (path := os.environ.get(TABLE_VAR)) and len(ROWS) == len(CELLS):
        head = checkout_commit(folder=TREE)
        mismatches = tree_mismatches(root=TREE, commit=head, paths=TABLE_TREE)
        assert not mismatches, f"{TREE} doesn't run {head}'s code, so the table names no commit: {mismatches[:20]}"
        Path(path).write_text(_table(rows=ROWS, head=head), encoding="utf-8")


async def test_auto_never_answers_a_reopen_go(api, bench_parts: BenchParts):
    """A tray send's reopen go waits on the user's Reopen on a work item in Auto too. The snapshot serves no card
    for it, so it offers no answer, and a go marked ``by_auto`` is refused before anything is written: the ask stays
    open with no go, and the work item's Auto decision log holds no line."""
    async with api as client:
        bench = Bench(web=client, db_uri=bench_parts.home.db_uri, project_id=bench_parts.project_id,
                      folder=bench_parts.folder / "transcripts")
        agent = plant(bench, kind="feature", flow_agent="build", asker="claude_mindshub")
        set_mode(bench, agent.item_id, "auto")
        store = Store(db_uri=bench.db_uri, project_id=bench.project_id, work_item_id=agent.item_id)
        ask_id = open_ask(store, agent.session_id, "writer_reopen")
        with read_transaction(db_uri=bench.db_uri) as db:
            opened_seq = db.get(AskRow, ask_id).opened_seq

        open_asks = read_factory_state(db_uri=bench.db_uri, owner_user_id=OWNER).open_asks
        assert ask_id not in {ask.ask_id for ask in open_asks}

        sent = await client.post(f"/api/v1/factory/asks/{ask_id}/answer", headers=START,
                                 json={"decision": "reopen", "opened_seq": opened_seq, "by_auto": True})
        assert (sent.status_code, sent.json()) == (422, {"detail": "Invalid answer for this ask"})

    with read_transaction(db_uri=bench.db_uri) as db:
        row = db.get(AskRow, ask_id)
        assert (row.state, row.go_by, row.go_recorded_at) == ("open", None, None)
        assert auto_answer(session=db, row=row) is None
    assert auto_log(bench, agent.item_id) == []


async def test_auto_never_answers_a_kept_card(api, bench_parts: BenchParts):
    """A kept card on a work item in Auto waits on the user too. The snapshot serves it with no Auto answer, and a
    Dismiss marked ``by_auto`` is refused before anything is written: the card stays open, and the work item's Auto
    decision log holds no line."""
    async with api as client:
        bench = Bench(web=client, db_uri=bench_parts.home.db_uri, project_id=bench_parts.project_id,
                      folder=bench_parts.folder / "transcripts")
        agent = plant(bench, kind="feature", flow_agent="build", asker="claude_mindshub")
        set_mode(bench, agent.item_id, "auto")
        opened = get_ask_broker(db_uri=bench.db_uri).open(
            ask=kept_card(original_id="cut-plan", session_id=agent.session_id, work_item_id=agent.item_id),
            user_id=OWNER, project_id=bench.project_id, source="sidecar",
        )
        assert opened is not None

        (served,) = [ask for ask in read_factory_state(db_uri=bench.db_uri, owner_user_id=OWNER).open_asks
                     if ask.ask_id == opened.ask_id]
        assert served.auto is None

        sent = await client.post(f"/api/v1/factory/asks/{opened.ask_id}/answer", headers=START,
                                 json={"decision": "dismiss", "by_auto": True})
        assert (sent.status_code, sent.json()) == (422, {"detail": "Invalid answer for this ask"})

    with read_transaction(db_uri=bench.db_uri) as db:
        row = db.get(AskRow, opened.ask_id)
        assert (row.state, row.decision) == ("open", None)
        assert auto_answer(session=db, row=row) is None
    assert auto_log(bench, agent.item_id) == []


async def test_auto_never_answers_an_ask_to_add_a_repository(api, bench_parts: BenchParts):
    """An agent's ask to add a repository on a work item in Auto waits on the user, since a new repository widens what
    the work touches. The snapshot serves it with no Auto answer, and an Allow marked ``by_auto`` is refused before
    anything is written: the ask stays open, and the work item's Auto decision log holds no line."""
    async with api as client:
        bench = Bench(web=client, db_uri=bench_parts.home.db_uri, project_id=bench_parts.project_id,
                      folder=bench_parts.folder / "transcripts")
        agent = plant(bench, kind="feature", flow_agent="build", asker="claude_mindshub")
        set_mode(bench, agent.item_id, "auto")
        opened = get_ask_broker(db_uri=bench.db_uri).open(
            ask=Ask(
                ask_id="mcp-repository-add-auto", kind="repository_add", session_id=agent.session_id,
                work_item_id=agent.item_id, harness="claude_code", summary="Add example/web to this work item",
                repository_add=RepositoryAddRequest(resource_id="r-web", name="web", repo="example/web",
                                                    reason="The page this changes lives there."),
                answerable_in=["inbox"], expiry_effect="no_answer",
            ),
            user_id=OWNER, project_id=bench.project_id, source="sidecar",
        )
        assert opened is not None

        (served,) = [ask for ask in read_factory_state(db_uri=bench.db_uri, owner_user_id=OWNER).open_asks
                     if ask.ask_id == opened.ask_id]
        assert served.auto is None

        sent = await client.post(f"/api/v1/factory/asks/{opened.ask_id}/answer", headers=START,
                                 json={"decision": "allow_once", "by_auto": True})
        assert (sent.status_code, sent.json()) == (422, {"detail": "Invalid answer for this ask"})

    with read_transaction(db_uri=bench.db_uri) as db:
        row = db.get(AskRow, opened.ask_id)
        assert (row.state, row.decision) == ("open", None)
        assert auto_answer(session=db, row=row) is None
    assert auto_log(bench, agent.item_id) == []
