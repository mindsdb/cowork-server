"""Both ways for the work item page's Start and sign-off by hand: what each action did at 39090ea71, beside what the
head does with it, cell by cell (both_ways_next_agent.py).

The base column comes from ``FIXTURE``, which the same module captured in an export of 39090ea71, factory-m0's
commit the branch last merged. That commit has no next-agent route, so every Start there answers the router's 404,
and its sign-off by hand runs its own gate. Each cell is one expectation:

- Must hold: a stranded item made startable. After Not now on the next-agent ask, with the agent running or ended
  (which opens no ended card), the page's Start opens the following agent's ask, and its run again of an ended
  agent opens a redo. A running Build or Review with no Cowork tools, which can't hand off, takes a sign-off by
  hand. A cell catches when an ask that can start the wanted agent, or the sign-off, is open after the action.
- Must stay free: a Draft or a closed item, an ask or a go that already holds the hand-off, a run again beside a
  running agent, a Start of the agent after Start work on an item with no kind yet, a Start of the agent after a
  writer whose draft PR is due, and every action without the window's proof. A cell is flagged when the action
  opens a second open hand-off ask on one session, opens an ask on an item that isn't in progress, writes without
  the proof, opens a run again beside a running agent, opens an ask that starts an agent after Start work on an
  item with no kind yet, or opens an ask that starts the agent after a writer whose draft PR is due.
- Other: the rest, such as a Start while the agent runs and before its sign-off, which the page doesn't offer.

Every cell whose outcome changed names its reason in ``EXPLAINED``, every reason there still names a changed cell,
no catch of the base is lost, and no cell is flagged at the head that wasn't at the base. No measured rates exist
for these situations, so the counts weigh every cell the same. NEXT_AGENT_BOTH_WAYS_TABLE=<file> writes the
counts and every cell as Markdown once every group ran.
"""

import os
from pathlib import Path
from typing import Literal, NamedTuple

import pytest

from cowork.factory.contract import WORK_ITEM_NEXT_AGENT_PATH
from cowork.factory.lineage import checkout_commit
from tests.factory.both_ways_next_agent import (  # noqa: F401 - api and desk are fixtures
    CELLS,
    GROUPS,
    NEXT_AGENT_PATH,
    Action,
    Cell,
    CellRun,
    CellRuns,
    Wait,
    api,
    desk,
    group_of,
    run_group,
)

BASE_COMMIT = "39090ea71ff05e17301e71419880b500f87908b5"
BASE_SHORT = BASE_COMMIT[:9]
FIXTURE = Path(__file__).parent / "fixtures" / f"next_agent_both_ways_{BASE_SHORT}.json"
BASE = CellRuns.model_validate_json(FIXTURE.read_text(encoding="utf-8"))
BASE_RUNS: dict[Cell, CellRun] = {run.cell: run for run in BASE.runs}
TABLE_VAR = "NEXT_AGENT_BOTH_WAYS_TABLE"

Expectation = Literal["must hold", "must stay free", "other"]

NO_PROOF = "no proof"
DRAFT = "Draft, its first go recorded"
CLOSED = "closed"
RUNNING = "running with no Cowork tools"
NOT_NOW = "Not now, the agent running"
NOT_NOW_ENDED = "Not now, then the agent ended"
DRAFT_PR_DUE = "signed off, its draft PR due"
HELD = "a hand-off ask open"
ENDED_CARD = "its ended card open"
GO_PENDING = "a go recorded and not used"
#: Each in-progress wait's kind of situation, which a change's reason speaks for.
WAIT_CLASSES: dict[Wait, str] = {
    "running": RUNNING, "not_now": NOT_NOW, "not_now_ended": NOT_NOW_ENDED, "next_open": HELD,
    "sign_off_open": HELD, "draft_pr_due": DRAFT_PR_DUE, "plan_open": HELD, "ended_card": ENDED_CARD,
    "go_pending": GO_PENDING,
}
#: The kinds of situation in which an ask or a go already holds the current agent's hand-off.
HOLDING: frozenset[str] = frozenset({HELD, ENDED_CARD, GO_PENDING})
#: The waits in which the current agent still runs.
RUNNING_WAITS: frozenset[Wait] = frozenset({"running", "not_now", "draft_pr_due"})
#: The stranded cells a Start or a run again must make startable.
STRANDED: frozenset[tuple[Action, Wait]] = frozenset({
    ("start_next", "not_now"), ("start_next", "not_now_ended"), ("run_again", "not_now_ended"),
})
#: Each must-hold wait, and the must-stay-free wait beside it that differs in one fact: the next-agent ask that
#: got Not now still open, the end that opened its card, and the sign-off the agent opened itself.
BESIDE: dict[Wait, Wait] = {"not_now": "next_open", "not_now_ended": "ended_card", "running": "sign_off_open"}


def situation_class(*, cell: Cell) -> str:
    """The kind of situation a change's reason speaks for, read from the cell's inputs alone."""
    if not cell.proof:
        return NO_PROOF
    state = cell.situation.state
    if state == "draft":
        return DRAFT
    if state != "in_progress":
        return CLOSED
    return WAIT_CLASSES[cell.situation.wait]


def _starts_before_kind(*, cell: Cell) -> bool:
    """Whether the cell's Start asks for the agent after Start work on an item with no kind yet, which comes from
    the kind Start work's sign-off picks (``handoffs.following_agent``)."""
    return cell.situation.work_kind is None and cell.action == "start_next"


def _starts_before_draft_pr(*, cell: Cell) -> bool:
    """Whether the cell's Start asks for the agent after a writer whose Sign off left its draft PR due. The writer
    hands off itself once its draft PR is open (``handoffs.sign_off_successor``)."""
    return cell.situation.wait == "draft_pr_due" and cell.action == "start_next"


def expectation(*, cell: Cell) -> Expectation:
    kind = situation_class(cell=cell)
    wait = cell.situation.wait
    if (kind in (NO_PROOF, DRAFT, CLOSED) or kind in HOLDING or _starts_before_kind(cell=cell)
            or _starts_before_draft_pr(cell=cell)):
        return "must stay free"
    if cell.action == "run_again" and wait in RUNNING_WAITS:
        return "must stay free"
    if (cell.action, wait) in STRANDED:
        return "must hold"
    # The Inbox refuses Sign off on Start work's sign-off without the draft only the agent writes
    # (``draft_required`` in ``handoff_answers._decide``), so the page offers no sign-off by hand to a Start work
    # with no Cowork tools.
    if cell.action == "sign_off" and wait == "running" and cell.situation.agent != "start_work":
        return "must hold"
    return "other"


def caught(*, run: CellRun) -> bool:
    return expectation(cell=run.cell) == "must hold" and run.wanted_open


def flags(*, run: CellRun) -> list[str]:
    cell = run.cell
    found = []
    if run.opened and run.most_on_one_session > 1:
        found.append("a second open hand-off ask on one session")
    if run.opened and cell.situation.state != "in_progress":
        found.append("an ask opened on an item that isn't in progress")
    if not cell.proof and run.wrote:
        found.append("a write without the window's proof")
    if run.opened and cell.action == "run_again" and cell.situation.wait in RUNNING_WAITS:
        found.append("a run again beside a running agent")
    if run.wanted_open and _starts_before_kind(cell=cell):
        found.append("an ask for the agent after Start work before the item has its kind")
    if run.wanted_open and _starts_before_draft_pr(cell=cell):
        found.append("an ask for the agent after a writer before its draft PR's hand-off")
    return found


class Change(NamedTuple):
    """A changed cell's group, action and kind of situation, and its outcome at the base and at the head."""

    group: str
    action: Action
    situation: str
    base: str
    head: str


#: The actions each group's cells take. Review is the feature kind's last agent, so the page has no Start after it.
GROUP_ACTIONS: frozenset[tuple[str, Action]] = frozenset((group_of(cell), cell.action) for cell in CELLS)


def _each(*, groups: tuple[str, ...], actions: tuple[Action, ...], situation: str, base: str, head: str,
          reason: str) -> dict[Change, str]:
    """The same change, and its reason, in each group and for each of ``actions`` the group's cells take."""
    return {Change(group, action, situation, base, head): reason
            for group in groups for action in actions if (group, action) in GROUP_ACTIONS}


NOT_FOUND = "404 Not Found"
START_ACTIONS: tuple[Action, ...] = ("start_next", "run_again")
WITH_FOLLOWING = ("start_work", "build")

NO_ROUTE_PROOF = (
    f"{BASE_SHORT} has no next-agent route, so the router answered 404. The head's route takes the window's proof, as "
    "the gate does, and refuses a request without it before it reads anything."
)
DRAFT_NOT_OPEN = (
    "A Draft has no current agent, so Start answers not_open and opens nothing. A Draft starts through its "
    "first-start ask, which this change leaves as it was."
)
CLOSED_NOT_OPEN = (
    "A done, dropped or combined item has no current agent, so Start answers not_open and opens nothing. The "
    "combined item keeps the ended card no route closed, unanswered."
)
DRAFT_FIRST = (
    "Start work's following agent waits for Start work's signed draft, as the gate's own opening does, so Start "
    "answers sign_off_required and opens nothing."
)
EMPTY_ASK_JOINS = (
    "The agent runs and holds no ask, so Start opens the same empty window ask the gate opens. A running agent's "
    "hand-off fills that ask (handoffs.step_done) rather than opening a second one. The page offers this Start only "
    "after a sign-off."
)
STILL_RUNS = "The current agent still runs, so its run again answers agent_running and opens nothing beside it."
AFTER_NOT_NOW = (
    f"After the user's Not now, no ask held the hand-off, and {BASE_SHORT}'s page had no Start, so the item waited "
    "for the agent to hand off again. The head's Start opens the following agent's one ask through the gate's own "
    "opening."
)
AFTER_NOT_NOW_ENDED = (
    "End agent opens no ended card when the agent's newest hand-off ask is a next-agent ask the sidecar opened "
    f"(handoffs.agent_ended), and {BASE_SHORT}'s page had no Start, so nothing could start the following agent. The "
    "head's Start opens its one ask through the gate's own opening."
)
REDO_AFTER_END = (
    "End agent opens no ended card when the agent's newest hand-off ask is a next-agent ask the sidecar opened "
    f"(handoffs.agent_ended), so nothing could run the agent again at {BASE_SHORT}. The head's run again opens one "
    "redo ask that names the ended session in redo_of, as the card's Rerun would."
)
NOTE_CLOSED_STILL_RUNS = (
    "Review's closing note closes as it opens (handoffs.finish_final_handoff), so no ask holds the hand-off. "
    "The agent still runs, so its run again answers agent_running and opens nothing beside it."
)
NOTE_CLOSED_SIGNED_OFF = (
    "Review's closing note closes as it opens, so no ask is open for the gate to name. The user already signed "
    "Review off, so the head's gate refuses signed_off (handoffs.open_manual_gate_in_transaction) and opens nothing."
)
NOTE_CLOSED_NO_PROOF = (
    "Both refuse window_proof_required. The cell's asks differ only because Review's closing note closes as it "
    "opens, so it reads withdrawn with 'Work done' and not open."
)
SIGNED_OFF = (
    f"The user already signed this agent off, and its next-agent ask got Not now. {BASE_SHORT}'s gate opened a "
    "second sign-off for work the user had accepted. The head's gate refuses signed_off "
    "(handoffs.open_manual_gate_in_transaction) and opens nothing."
)
DRAFT_PR_WAITS = (
    "The user's Sign off left Build's draft PR due, so it opened no next-agent ask, and Build hands off itself once "
    "the PR is open (handoffs.sign_off_successor). Start answers draft_pr_due and opens nothing, so Review can't "
    "start before the PR and Build's report, and the gate never refuses Build's own hand-off."
)
SIGNED_OFF_DRAFT_PR_DUE = (
    f"The user already signed Build off, and its draft PR is due. {BASE_SHORT}'s gate opened a second sign-off for "
    "work the user had accepted. The head's gate refuses signed_off (handoffs.open_manual_gate_in_transaction) and "
    "opens nothing."
)
HELD_NEXT = (
    "That agent's next-agent ask is already open, so Start answers it with 200 and writes nothing, and the page "
    "opens it."
)
HELD_OTHER = (
    "Another hand-off ask of the current agent holds the hand-off, so Start names it in ask_id for the page to "
    "open and opens nothing beside it."
)
CARD_START = (
    "Start settles the open ended card through the card's own Start in the same write, so the card closes and "
    "the following agent's one ask opens."
)
CARD_NO_DRAFT = (
    "Start work ended before its draft was signed off, so its ended card offers only Rerun. Start settles the "
    "card through its own Start, which refuses sign_off_required, and the refusal rolls the settle back, so the "
    "card stays open."
)
CARD_RERUN = (
    "Run again settles the open ended card through the card's own Rerun in the same write, so the card closes "
    "and one redo ask opens."
)
GO_WAITS = "A Start is recorded and its tab hasn't started, so Start answers go_pending and opens nothing."
NO_KIND_NO_NEXT = (
    "The item has no kind yet, so Start work runs alone until its sign-off picks the kind, and no agent comes after "
    "it (handoffs.following_agent). Start of the agent after it answers invalid_agent and opens nothing."
)

#: Every change between the base and the head, by group, action and kind of situation, and why.
EXPLAINED: dict[Change, str] = {
    **_each(groups=GROUPS, actions=START_ACTIONS, situation=NO_PROOF,
            base=NOT_FOUND, head="403 window_proof_required", reason=NO_ROUTE_PROOF),
    **_each(groups=("draft",), actions=("start_next",), situation=DRAFT,
            base=NOT_FOUND, head="409 not_open", reason=DRAFT_NOT_OPEN),
    **_each(groups=("start_work", "build", "review"), actions=START_ACTIONS, situation=CLOSED,
            base=NOT_FOUND, head="409 not_open", reason=CLOSED_NOT_OPEN),
    **_each(groups=("start_work",), actions=("start_next",), situation=RUNNING,
            base=NOT_FOUND, head="409 sign_off_required", reason=DRAFT_FIRST),
    **_each(groups=("build",), actions=("start_next",), situation=RUNNING,
            base=NOT_FOUND, head="201 opened next", reason=EMPTY_ASK_JOINS),
    **_each(groups=("start_work", "build", "review", "no_kind"), actions=("run_again",), situation=RUNNING,
            base=NOT_FOUND, head="409 agent_running", reason=STILL_RUNS),
    **_each(groups=WITH_FOLLOWING, actions=("start_next",), situation=NOT_NOW,
            base=NOT_FOUND, head="201 opened next", reason=AFTER_NOT_NOW),
    **_each(groups=WITH_FOLLOWING, actions=("run_again",), situation=NOT_NOW,
            base=NOT_FOUND, head="409 agent_running", reason=STILL_RUNS),
    **_each(groups=WITH_FOLLOWING, actions=("sign_off",), situation=NOT_NOW,
            base="201 opened sign_off", head="409 signed_off", reason=SIGNED_OFF),
    **_each(groups=WITH_FOLLOWING, actions=("start_next",), situation=NOT_NOW_ENDED,
            base=NOT_FOUND, head="201 opened next", reason=AFTER_NOT_NOW_ENDED),
    **_each(groups=WITH_FOLLOWING, actions=("run_again",), situation=NOT_NOW_ENDED,
            base=NOT_FOUND, head="201 opened next", reason=REDO_AFTER_END),
    **_each(groups=WITH_FOLLOWING, actions=("sign_off",), situation=NOT_NOW_ENDED,
            base="201 opened sign_off", head="409 signed_off", reason=SIGNED_OFF),
    **_each(groups=("build",), actions=("start_next",), situation=DRAFT_PR_DUE,
            base=NOT_FOUND, head="409 draft_pr_due", reason=DRAFT_PR_WAITS),
    **_each(groups=("build",), actions=("run_again",), situation=DRAFT_PR_DUE,
            base=NOT_FOUND, head="409 agent_running", reason=STILL_RUNS),
    **_each(groups=("build",), actions=("sign_off",), situation=DRAFT_PR_DUE,
            base="201 opened sign_off", head="409 signed_off", reason=SIGNED_OFF_DRAFT_PR_DUE),
    **_each(groups=WITH_FOLLOWING, actions=("start_next",), situation=HELD,
            base=NOT_FOUND, head="200 held next", reason=HELD_NEXT),
    **_each(groups=WITH_FOLLOWING, actions=("run_again",), situation=HELD,
            base=NOT_FOUND, head="409 ask_open held next", reason=HELD_OTHER),
    **_each(groups=("review",), actions=("run_again",), situation=HELD,
            base=NOT_FOUND, head="409 agent_running", reason=NOTE_CLOSED_STILL_RUNS),
    **_each(groups=("review",), actions=("sign_off",), situation=HELD,
            base="409 gate_open", head="409 signed_off", reason=NOTE_CLOSED_SIGNED_OFF),
    **_each(groups=("review",), actions=("sign_off",), situation=NO_PROOF,
            base="403 window_proof_required", head="403 window_proof_required", reason=NOTE_CLOSED_NO_PROOF),
    **_each(groups=("start_work", "build", "review"), actions=START_ACTIONS, situation=HELD,
            base=NOT_FOUND, head="409 ask_open held sign_off", reason=HELD_OTHER),
    **_each(groups=("build", "review"), actions=START_ACTIONS, situation=HELD,
            base=NOT_FOUND, head="409 ask_open held plan", reason=HELD_OTHER),
    **_each(groups=("start_work",), actions=("start_next",), situation=ENDED_CARD,
            base=NOT_FOUND, head="409 sign_off_required", reason=CARD_NO_DRAFT),
    **_each(groups=("build",), actions=("start_next",), situation=ENDED_CARD,
            base=NOT_FOUND, head="201 opened next", reason=CARD_START),
    **_each(groups=("start_work", "build", "review", "no_kind"), actions=("run_again",), situation=ENDED_CARD,
            base=NOT_FOUND, head="201 opened next", reason=CARD_RERUN),
    **_each(groups=("start_work", "build", "review"), actions=START_ACTIONS, situation=GO_PENDING,
            base=NOT_FOUND, head="409 go_pending", reason=GO_WAITS),
    **_each(groups=("no_kind",), actions=("run_again",), situation=GO_PENDING,
            base=NOT_FOUND, head="409 go_pending", reason=GO_WAITS),
    **{change: reason for situation in (RUNNING, ENDED_CARD, GO_PENDING)
       for change, reason in _each(groups=("no_kind",), actions=("start_next",), situation=situation,
                                   base=NOT_FOUND, head="422 invalid_agent", reason=NO_KIND_NO_NEXT).items()},
}


class Row(NamedTuple):
    """One cell's run at the base and at the head."""

    base: CellRun
    head: CellRun

    @property
    def cell(self) -> Cell:
        return self.head.cell

    @property
    def change(self) -> Change:
        return Change(group_of(self.cell), self.cell.action, situation_class(cell=self.cell), self.base.outcome,
                      self.head.outcome)

    @property
    def changed(self) -> bool:
        return self.base.model_dump(exclude={"cell"}) != self.head.model_dump(exclude={"cell"})


ROWS: list[Row] = []


def test_the_fixture_holds_every_cell_at_the_base():
    assert BASE.commit == BASE_COMMIT
    assert BASE.commit.startswith(FIXTURE.stem.rsplit("_", 1)[-1])
    assert [run.cell for run in BASE.runs] == CELLS
    assert len(set(CELLS)) == len(CELLS)


def test_the_capture_starts_the_route_the_contract_names():
    assert NEXT_AGENT_PATH == WORK_ITEM_NEXT_AGENT_PATH


def test_every_must_hold_cell_has_a_must_stay_free_cell_beside_it():
    """Each must-hold cell's twin differs in one fact of what waits on the session, and stays free."""
    by_key = {(cell.situation, cell.action, cell.proof): cell for cell in CELLS}
    held = [cell for cell in CELLS if expectation(cell=cell) == "must hold"]
    assert held
    for cell in held:
        twin = by_key[(cell.situation.model_copy(update={"wait": BESIDE[cell.situation.wait]}), cell.action,
                       cell.proof)]
        assert expectation(cell=twin) == "must stay free", cell.id


@pytest.mark.timeout(300)
@pytest.mark.parametrize("group", GROUPS)
async def test_each_cell_against_the_base(*, desk, group):
    rows = [Row(base=BASE_RUNS[run.cell], head=run) for run in await run_group(desk=desk, group=group)]
    ROWS.extend(rows)
    changed = [row for row in rows if row.changed]
    # A cell whose outcome stayed while its asks or its write changed names the same outcome twice, which no
    # reason names, so it fails here too.
    assert [(row.cell.id, row.change) for row in changed if row.change not in EXPLAINED] == []
    seen = {row.change for row in changed}
    assert [change for change in EXPLAINED if change.group == group and change not in seen] == []
    assert [row.cell.id for row in rows if caught(run=row.base) and not caught(run=row.head)] == []
    assert [(row.cell.id, flag) for row in rows
            for flag in flags(run=row.head) if flag not in flags(run=row.base)] == []


def _per_100(*, count: int, of: int) -> str:
    return f"{100 * count / of:.1f}" if of else "-"


def _answers(*, run: CellRun) -> str:
    wanted = "wanted ask open" if run.wanted_open else "wanted ask not open"
    return f"{run.outcome}; {run.open_handoffs} open; {wanted}"


def _table(*, rows: list[Row]) -> str:
    """The pull request's table: the counts per 100 cells, each changed cell with its reason, and every cell."""
    order = {cell: index for index, cell in enumerate(CELLS)}
    rows = sorted(rows, key=lambda row: order[row.cell])
    held = [row for row in rows if expectation(cell=row.cell) == "must hold"]
    free = [row for row in rows if expectation(cell=row.cell) == "must stay free"]
    caught_base = sum(caught(run=row.base) for row in rows)
    caught_head = sum(caught(run=row.head) for row in rows)
    flagged_base = sum(bool(flags(run=row.base)) for row in rows)
    flagged_head = sum(bool(flags(run=row.head)) for row in rows)
    lost = sum(caught(run=row.base) and not caught(run=row.head) for row in rows)
    new = sum(any(flag not in flags(run=row.base) for flag in flags(run=row.head)) for row in rows)
    head = checkout_commit()[:9]
    total = len(rows)
    lines = [
        "# The work item page's Start and sign-off by hand, both ways",
        "",
        f"TLDR; Over {total} cells, the base ({BASE_COMMIT[:9]}) catches {caught_base} of {len(held)} must-hold "
        f"cells and the head ({head}) catches {caught_head}. The base flags {flagged_base} cells and the head "
        f"flags {flagged_head}. The head loses {lost} catches and adds {new} flags.",
        "",
        "tests/factory/test_next_agent_both_ways.py wrote this table from real runs through the routes desktop "
        f"calls. The base column is the fixture tests/factory/fixtures/{FIXTURE.name}, which "
        f"tests/factory/both_ways_next_agent.py captured in an export of {BASE_SHORT}. No measured rates exist for "
        "these situations, so every cell weighs the same, and each count per 100 counts cells, not work items in "
        "use.",
        "",
        "## Counts",
        "",
        f"| | Base {BASE_COMMIT[:9]} | Head {head} |",
        "|---|---|---|",
        f"| Cells | {total} | {total} |",
        f"| Must hold | {len(held)} | {len(held)} |",
        f"| Must stay free | {len(free)} | {len(free)} |",
        f"| Catches | {caught_base} | {caught_head} |",
        f"| Catches per 100 cells | {_per_100(count=caught_base, of=total)} | "
        f"{_per_100(count=caught_head, of=total)} |",
        f"| Catches per 100 must-hold cells | {_per_100(count=caught_base, of=len(held))} | "
        f"{_per_100(count=caught_head, of=len(held))} |",
        f"| Flagged cells | {flagged_base} | {flagged_head} |",
        f"| Flagged cells per 100 cells | {_per_100(count=flagged_base, of=total)} | "
        f"{_per_100(count=flagged_head, of=total)} |",
        f"| Lost catches | | {lost} |",
        f"| New flags | | {new} |",
        "",
        "## Must-hold cells",
        "",
        "| Cell | Base | Head |",
        "|---|---|---|",
        *(f"| {row.cell.id} | {_answers(run=row.base)} | {_answers(run=row.head)} |" for row in held),
        "",
        "## Changed cells",
        "",
        "| Cell | Expectation | Base | Head | Why |",
        "|---|---|---|---|---|",
        *(f"| {row.cell.id} | {expectation(cell=row.cell)} | {_answers(run=row.base)} | "
          f"{_answers(run=row.head)} | {EXPLAINED.get(row.change, 'UNEXPLAINED')} |" for row in rows if row.changed),
        "",
        "## Every cell",
        "",
        "| Cell | Expectation | Base | Head | Flags at the head |",
        "|---|---|---|---|---|",
        *(f"| {row.cell.id} | {expectation(cell=row.cell)} | {_answers(run=row.base)} | "
          f"{_answers(run=row.head)} | {'; '.join(flags(run=row.head)) or 'none'} |" for row in rows),
    ]
    return "\n".join(lines) + "\n"


@pytest.fixture(scope="module", autouse=True)
def _write_table():
    """Write the table once every group ran, and nothing when a group was left out."""
    yield
    if (path := os.environ.get(TABLE_VAR)) and len(ROWS) == len(CELLS):
        Path(path).write_text(_table(rows=ROWS), encoding="utf-8")
