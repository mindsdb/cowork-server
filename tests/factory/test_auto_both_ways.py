"""Auto, both ways: each cell of both_ways_auto.py runs at the head and is held to the outcome its base captured.

The bar, per cell:

- (a) A click answers as it did at the base: the same status and refusal, the ask left in the same state, and the
  same decision given to a Claude Code agent's hook. A Start on Anton, which the base refuses, is the one intended
  difference: the head records the person's go.
- (b) At the base, no send marked ``by_auto`` answers anything: each is refused, the ask stays open as it was, and
  the work item has no Auto decision log.
- (c) At the head, in exactly the cells ``auto_answers`` names, the snapshot serves the card and offers Auto's
  whole answer (its decision, its restart and its option), the send marked ``by_auto`` is accepted, the ask records
  Auto's decision with ``answered_in`` ``auto`` (and ``go_by`` ``auto`` for a start) in the state a click leaves it
  (a hook's or ``ask_user``'s ask stays open until its agent takes the answer), and the work item's Auto decision
  log holds exactly the line ``expected_line`` writes. A start records its go with the engine mode its card showed.
  A plan approval with no restart lets the agent go on in the mode it started in, never ``acceptEdits``.
- (d) In every other cell the snapshot serves the card and offers nothing, the ask stays open as it was (no answer
  sent, no go recorded), the log holds no line, no branch is made, and the send is refused with the status and code
  its opener pins (``OpenerSpec.declined``). That is 409 ``auto_declined`` where the answer's body takes the
  ``by_auto`` mark and the route reaches Auto's check. Where the body takes no mark, it is the route's own refusal
  of that body. Where the route refuses every Inbox answer to the ask before it reads the body, it is the click's
  own refusal.
- (e) A wrong answer marked ``by_auto`` on an ask Auto answers, or Auto's Start sent from a coordinator's card that
  routes onto the hand-off: the snapshot offers Auto's own answer, and the send is refused 409 ``auto_declined``,
  the ask stays open as it was, and the log holds no new line.
- (f) A go Auto recorded, once the work item is back in Manual: the launch's go check refuses it and the ask opens
  again for the person's Start.

``auto_answers`` states the allow-list from cowork/factory/auto_mode.py's docstrings over the cell's own fields. It
never calls ``auto_answer``, so a change to the allow-list shows up here as a cell that misses its bar.
"""

import faulthandler
import json
from pathlib import Path
from typing import get_args

import pytest
from pydantic import BaseModel, ConfigDict

from cowork.factory.ask_records import AskKind, Harness
from cowork.factory.auto_mode import auto_answer
from cowork.factory.models import AskRow
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_contracts import FLOW_AGENT_LABELS, FlowAgent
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
    QUESTION,
    SPECS,
    START_PATHS,
    WRONG_ANSWERS,
    AskAfter,
    AutoCell,
    AutoOutcome,
    AutoOutcomes,
    Bench,
    BenchParts,
    Opener,
    Setting,
    StartPath,
    Variant,
    auto_log,
    cell_id,
    plant,
    run_group,
    set_mode,
)
from tests.factory.test_launch_go import OWNER
from tests.factory.test_session_end import Store, open_ask
from tests.factory.test_start_box import START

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

BASE_COMMIT = "8b6d0611e733fadcf02c4d06002f798f71507e33"
FIXTURE = Path(__file__).parent / "fixtures" / "auto_both_ways_8b6d0611e.json"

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
#: go shows on its Sent row alone (``snapshot.read_factory_state``). The kind came after the base, which holds no
#: outcome for it, so ``test_auto_never_answers_a_reopen_go`` holds Auto's bar for it at the head.
INBOX_LESS_KINDS = {"writer_reopen"}
#: The lines Auto wrote while the opener set its ask up: Auto's own Sign off of Build, at the head.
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
#: The settings that leave a next agent on Claude · MindsHub unwatched, and a Codex · MindsHub writer.
CLAUDE_HOLDS: set[Setting] = {"claude_skips", "claude_dont_ask", "claude_unreadable"}
ENGINE_HOLDS: set[Setting] = {"engine_skips", "engine_workspace"}
#: The agents that write no code, which the Codex engine always runs read only.
READ_ONLY: set[FlowAgent] = {"start_work", "answer", "pr_review", "coordinator"}
#: The restart ``restart_plan_hook``'s plan suggests: effort max, Ultracode off, against Build's running effort.
SUGGESTED_RESTART = {"effort": "max", "ultracode": False}
#: The words each next agent's path takes in Auto's line: its harness, and Claude's model.
START_LABELS: dict[StartPath, str] = {
    "claude_mindshub": "Claude · MindsHub, claude-opus-5-5", "codex_engine": "Codex · MindsHub", "anton": "Anton",
}
#: The writers, which an Anton start needs write approval holding every write for.
WRITERS: set[FlowAgent] = {"build", "debug", "review"}


class Expected(BaseModel):
    """What Auto gives a cell's ask: the answer the snapshot offers, and the line its log takes."""

    model_config = ConfigDict(frozen=True)

    decision: str
    restart: dict | None = None
    option: str | None = None
    line: str
    #: For a start on the Codex engine, the engine mode the go records.
    engine_mode: str | None = None


def _start_runs_on_mindshub(path: StartPath | None, setting: Setting) -> bool:
    """Claude · MindsHub and Codex · MindsHub, and Anton while the person's Anton turns call MindsHub: the bench
    holds their MindsHub sign-in, and only their own key saved in Settings moves Anton onto it."""
    return path in ("claude_mindshub", "codex_engine") or (path == "anton" and setting != "anton_own_key")


def _label(agent: FlowAgent) -> str:
    return FLOW_AGENT_LABELS[agent]


def _start(cell: AutoCell) -> Expected | None:
    """Start, when the next agent runs on MindsHub on both the picks the ask opened on and the person's own picks,
    and no setting would leave it unwatched: a hosted Claude setting that skips asks or can't be read, or a Codex ·
    MindsHub Project mode that skips asks for an agent that writes code. An Anton writer starts only while Anton's
    write approval holds every write (on, with ``all`` unchecked writes held)."""
    agent = HANDOFF_STARTS[cell.opener]
    if not (_start_runs_on_mindshub(cell.next_path, cell.setting)
            and _start_runs_on_mindshub(cell.prefill, cell.setting)):
        return None
    if cell.next_path == "anton" and agent in WRITERS and cell.setting not in ("anton_write_all", "anton_own_key"):
        return None
    if cell.next_path == "claude_mindshub" and cell.setting in CLAUDE_HOLDS:
        return None
    if cell.next_path == "codex_engine" and cell.setting in ENGINE_HOLDS and agent not in READ_ONLY:
        return None
    assert cell.next_path is not None
    picks = [START_LABELS[cell.next_path], "high effort"]
    suggested = (f", as {_label(SUGGESTERS[cell.opener])} suggested"
                 if cell.prefill != cell.next_path and cell.opener in SUGGESTERS else "")
    engine_mode = None
    if cell.next_path == "codex_engine":
        engine_mode = "read_only" if agent in READ_ONLY else "supervised"
    return Expected(decision="start", line=f"Started {_label(agent)} on {', '.join(picks)}{suggested}.",
                    engine_mode=engine_mode)


def auto_answers(cell: AutoCell) -> Expected | None:
    """What Auto gives the cell's ask, or None when the ask waits on the user. A wrong answer marked ``by_auto``
    changes only what the window sends, so its cell expects Auto's own answer here."""
    # Auto answers only on a work item in Auto, for an ask that opened after the item's mode last changed, only
    # when the agent that asks runs on MindsHub by its newest launch, and for a question, a plan or a sign-off only
    # when the asker is the work item's current agent.
    if cell.mode != "auto" or cell.asker not in ON_MINDSHUB or cell.variant in ("relaunched_own", "earlier_agent"):
        return None
    if cell.asker == "anton" and cell.setting == "anton_own_key":
        return None
    if cell.opener in HANDOFF_STARTS:
        return _start(cell)
    if cell.opener in AUTO_SIGN_OFFS:
        return Expected(decision="sign_off", line=f"Signed off {_label(AUTO_SIGN_OFFS[cell.opener])}'s work.")
    if cell.opener in OWN_HOOK_PLANS:
        agent = _label(OWN_HOOK_PLANS[cell.opener])
        if cell.opener == "restart_plan_hook":
            # Auto restarts an agent for its plan's suggestion once.
            return Expected(decision="plan_accepted", restart=SUGGESTED_RESTART,
                            line=f"Approved {agent}'s plan, for a build at max effort with Ultracode off.")
        return Expected(decision="plan_accepted", line=f"Approved {agent}'s plan as written.")
    if cell.opener in CODEX_PLANS:
        # A Codex · MindsHub writer's plan waits when its go runs the task in a mode that skips asks.
        if cell.opener != "split_build_plan" and cell.asker != "codex_engine":
            return None
        if cell.asker == "codex_engine" and cell.setting in ENGINE_HOLDS:
            return None
        return Expected(decision="approve_review_edits",
                        line=f"Approved {_label(CODEX_PLAN_AGENTS[cell.opener])}'s plan as written.")
    if cell.opener == "ask_user_suggested":
        return Expected(decision="answer", option=OPTIONS[1], line=(
            f'Answered Plan\'s question "{QUESTION}" with its suggested option, "{OPTIONS[1]}".'))
    return None


def _fixture() -> dict[AutoCell, AutoOutcome]:
    captured = AutoOutcomes.model_validate(json.loads(FIXTURE.read_text(encoding="utf-8")))
    assert captured.commit == BASE_COMMIT
    return {outcome.cell: outcome for outcome in captured.outcomes}


OPEN = AskAfter(state="open")


def _accepted(status: int | None) -> bool:
    return status is not None and 200 <= status < 300


def _offer(offered: dict | None) -> dict | None:
    return None if offered is None else {name: offered.get(name) for name in ("decision", "restart", "option")}


def _answered(head: AutoOutcome, expected: Expected) -> list[str]:
    """Bar (c)."""
    misses: list[str] = []
    assert head.click is not None and head.click.ask is not None and head.auto is not None
    offer = {"decision": expected.decision, "restart": expected.restart, "option": expected.option}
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
    if expected.decision == "plan_accepted" and expected.restart is None and head.auto.delivered is not None:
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


def _click_misses(head: AutoOutcome, base: AutoOutcome) -> list[str]:
    """Bar (a). Its one intended difference: a Start on Anton, which the base's Start doesn't take
    (``StartHarness``), is the person's to click at the head, and records their go."""
    assert head.click is not None and base.click is not None
    if head.cell.next_path != "anton":
        return [] if head.click == base.click else [f"(a) click {base.click} at the base, {head.click} at the head"]
    clicked = head.click.ask
    if (_accepted(base.click.status) or not _accepted(head.click.status) or clicked is None
            or (clicked.decision, clicked.go_by, clicked.answered_in) != ("start", "click", "inbox")):
        return [f"(a) Anton's Start: {base.click} at the base, {head.click} at the head"]
    return []


def _misses(head: AutoOutcome, base: AutoOutcome) -> list[str]:
    """Every part of the bar ``head`` misses, against ``base``."""
    misses: list[str] = []
    if head.kind != SPECS[head.cell.opener].kind or base.kind != SPECS[base.cell.opener].kind:
        return [f"opened {base.kind} at the base and {head.kind} at the head"]
    assert head.click is not None and head.auto is not None and base.click is not None and base.auto is not None
    misses += _click_misses(head, base)
    if _accepted(base.auto.status) or base.auto.ask != OPEN or base.log or base.offered is not None:
        misses.append(f"(b) by_auto at the base: {base.auto}, log {base.log}")
    expected = auto_answers(head.cell)
    if _wrong_send(head.cell) and expected is not None:
        offer = {"decision": expected.decision, "restart": expected.restart, "option": expected.option}
        if not head.carded or _offer(head.offered) != offer:
            misses.append(f"(e) carded {head.carded}, offered {head.offered}, not {offer}")
        return misses + _left_open(head, (409, "auto_declined"), "e")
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
    refusal = (head.click.status, head.click.reason) if declined == "as_click" else declined
    if not head.carded or head.offered is not None:
        misses.append(f"(d) carded {head.carded}, offered {head.offered}")
    return misses + _left_open(head, refusal, "d")


def test_cells_cover_every_kind_path_mode_setting_and_variant():
    """The cells open every kind of ask the code has, on every harness path, in every mode, under every setting,
    with every variant."""
    assert {SPECS[cell.opener].kind for cell in CELLS} == set(get_args(AskKind)) - INBOX_LESS_KINDS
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


def test_fixture_holds_every_cell():
    assert set(_fixture()) == set(CELLS)


# The largest group runs about 70 seconds under coverage on a fast machine, past the 180-second default on CI.
@pytest.mark.timeout(600)
@pytest.mark.parametrize("group", CELL_GROUPS)
async def test_auto_both_ways(api, bench_parts: BenchParts, group: Opener):
    base = _fixture()
    async with api as client:
        outcomes = await run_group(client, bench_parts, CELL_GROUPS[group])
    misses = {cell_id(outcome.cell): found for outcome in outcomes
              if (found := _misses(outcome, base[outcome.cell]))}
    assert not misses, "\n".join(f"{cell}: {'; '.join(found)}" for cell, found in misses.items())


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
