"""Both ways for the Start that makes a work item's branch: what each cell of both_ways_branch_start.py met at
22c9d7560, beside what it meets at the head, step by step.

The base column is ``FIXTURE``, which the same module captured in an export of 22c9d7560. Each cell is one
expectation. A cell that must hold names what holds in ``Cell.hold``, and ``caught`` reads it from the steps alone. A
cell with no hold must stay free, and it is flagged when any of its requests is refused. Each cell that must hold names
the free one beside it.

A cell whose steps changed says why in ``EXPLAINED``, with every step the head answers differently, so a change nobody
explained fails here, and so does a reason whose cell no longer changes. A free cell that only the head refuses says so
there as a ``new_hold``, when the refusal is meant. A catch the head lost can't have a reason, so it fails here until
the head holds it again.

No step holds a time, so how fast the repositories are asked at once is checked in test_branch_checkouts.py. No measured
rates exist for these situations, so the counts weigh every cell the same. BRANCH_START_BOTH_WAYS_TABLE=<file> writes
the counts and every cell as Markdown once every batch ran.
"""

import json
import os
from collections import Counter
from pathlib import Path
from typing import Literal, NamedTuple

import pytest

from tests.factory.both_ways_branch_start import (  # noqa: F401 - api, desk, git_log and repository_template are fixtures
    BATCHES,
    CELLS,
    GENERAL,
    NAMES,
    SIGN_ON,
    THREE,
    URL_TOKEN,
    Cell,
    CellRun,
    CellRuns,
    Step,
    api,
    desk,
    git_log,
    repository_template,
    run_batch,
)

BASE_COMMIT = "22c9d7560f77f89d7cbe922f2c90d832c0db9e4f"
BASE_SHORT = BASE_COMMIT[:9]
FIXTURE = Path(__file__).parent / "fixtures" / f"branch_start_both_ways_{BASE_SHORT}.json"
BASE = CellRuns.model_validate_json(FIXTURE.read_text(encoding="utf-8"))
BASE_RUNS: dict[str, CellRun] = {run.cell: run for run in BASE.runs}
CELLS_BY_ID: dict[str, Cell] = {cell.id: cell for cell in CELLS}
TABLE_VAR = "BRANCH_START_BOTH_WAYS_TABLE"

#: How a changed cell compares with the base. ``new_catch`` and ``lost_catch`` are of a cell that must hold,
#: ``newly_allowed`` and ``new_hold`` of one that must stay free. In ``words_only`` only a refusal's words differ, and
#: ``other`` is a change that leaves the cell's verdict as it was.
Kind = Literal["new_catch", "lost_catch", "newly_allowed", "new_hold", "words_only", "other"]


def _first_refused(run: CellRun) -> Step | None:
    return next((step for step in run.steps if not step.passed), None)


def _nothing_recorded(step: Step) -> bool:
    return step.go is not True and step.ask_open is not False


def caught(*, cell: Cell, run: CellRun) -> bool:
    """Whether what ``cell.hold`` names held in ``run`` (``Hold``)."""
    refused = _first_refused(run)
    if cell.hold == "commits":
        return all(set(step.branches.values()) <= {"its own commits"} for step in run.steps) and run.steps[-1].passed
    if cell.hold is None or refused is None:
        return False
    before = run.steps[:run.steps.index(refused)]
    if cell.hold == "pick":
        return not refused.branches and _nothing_recorded(refused) and not any(step.branches for step in before)
    if cell.hold == "failures":
        failed = [name for name, state in refused.repositories.items() if state == "failed"]
        return failed == list(cell.broken) and list(refused.branches) == list(cell.made) and _nothing_recorded(refused)
    if cell.hold == "taken":
        kept_branches = refused.branches == before[-1].branches
        return refused.answer.startswith("409") and kept_branches and _nothing_recorded(refused)
    if cell.hold == "secret":
        return not any(URL_TOKEN in words for step in run.steps for words in step.words)
    if cell.hold == "fixed":
        kept = _first_refused(BASE_RUNS[cell.id])
        return kept is not None and refused.held == kept.held
    return refused.answer.startswith("refused") and bool(refused.words) and not refused.held


def flagged(*, cell: Cell, run: CellRun) -> bool:
    return cell.hold is None and _first_refused(run) is not None


def kind_of(*, cell: Cell, base: CellRun, head: CellRun) -> Kind:
    catches = caught(cell=cell, run=base), caught(cell=cell, run=head)
    flags = flagged(cell=cell, run=base), flagged(cell=cell, run=head)
    if catches[0] != catches[1]:
        return "new_catch" if catches[1] else "lost_catch"
    if flags[0] != flags[1]:
        return "new_hold" if flags[1] else "newly_allowed"
    without_words = [[step.model_copy(update={"words": []}) for step in run.steps] for run in (base, head)]
    return "words_only" if without_words[0] == without_words[1] else "other"


def compared(*, base: CellRun, head: CellRun) -> tuple[str, ...]:
    """Each step of the head's run: in full where the base's run has no such step, else as ``<step>: as before``."""
    before = {step.line for step in base.steps}
    return tuple(f"{step.does}: as before" if step.line in before else step.line for step in head.steps)


class Explained(NamedTuple):
    """Why a cell changed, and ``compared``'s steps of the head's run."""

    kind: Kind
    why: str
    head: tuple[str, ...]


def _start(*names: str) -> str:
    """The line of a Start that made the branch in every repository of ``names`` and recorded the go."""
    listed = ", ".join(names)
    return (f"Start: 200; {listed} created; git in {listed}; fetched {listed}; asked {listed} twice; "
            f"branch in {listed} at base; holds {listed}; go recorded; ask closed")


def _asks_plan(agent: str, *names: str) -> str:
    listed = ", ".join(f"example/{name}" for name in names or ("alpha", "beta"))
    return ("refused invalid_argument; holds none; says 'This work item has no repository yet, and "
            f"{agent} needs one for its branch. Send repositories with your sign-off, one or more of: {listed}.'")


NAMED_ALPHA = (
    "Plan signs off, naming alpha: ok; holds alpha",
    "check: 200; alpha free; git in alpha; asked alpha once; holds alpha; no go; ask open",
    _start("alpha"),
)
TODO_PICKED = (
    "start the to-do: 422 no_repository_selected; holds none",
    "pick alpha: 200; holds alpha",
    "start the to-do: 201; holds alpha",
    "make Plan's folders: 200; alpha in a worktree; git in alpha; holds alpha",
)
TODO_STARTED = (*TODO_PICKED, "Plan signs off: ok; holds alpha", _start("alpha"))
BY_HAND_PICKED = (
    "pick none: as before",
    "Start on the page: as before",
    "check: 200 no_repository_selected; holds none; no go; ask open",
    "Start: 409 no_repository_selected; holds none; no go; ask open",
    "pick alpha: 200; holds alpha; no go; ask open",
    _start("alpha"),
)
AUTO_PICKED = (
    "pick none: as before",
    "read Auto's offer: offers no start; holds none; no go; ask open",
    "pick alpha: 200; holds alpha; no go; ask open",
    "read Auto's offer: offers a start; holds alpha; no go; ask open",
    f"Auto starts{_start('alpha').removeprefix('Start')}",
)
#: What Git adds after a remote's own words when the remote ends the call.
NO_READ = (" / fatal: Could not read from remote repository. / Please make sure you have the correct access rights / "
           "and the repository exists.")
HELD_THREE = "holds alpha, beta, gamma; no go; ask open"
FREE_BESIDE_BETA = "check: 200; alpha, gamma free; beta unreachable; git in alpha, beta, gamma"
FAILED_IN_BETA = "Start: 503 git_failed; beta failed; git in alpha, beta, gamma"
FETCHED_THREE = "fetched alpha, beta, gamma"
BETA_AGAIN = "asked alpha, gamma once; asked beta twice"
BETA_FETCHED_AGAIN = "asked alpha, gamma twice; asked beta 3 times"
NO_REMOTE = f"""says "fatal: '<folder>/absent.git' does not appear to be a git repository{NO_READ}\""""
NO_BASE = """says "fatal: couldn't find remote ref refs/heads/staging\""""
NO_ANSWER = "says 'The remote did not answer in time'"
DROPPED_CALL = f"says 'Connection closed by remote host{NO_READ}'"
SIGN_ON_SAYS = f"says \"{SIGN_ON.replace('\n', ' / ')}{NO_READ}\""


def _beta_refuses(says: str, *, asked: str = BETA_AGAIN) -> tuple[str, str]:
    """The check and the Start while beta's remote answers neither."""
    return (f"{FREE_BESIDE_BETA}; {asked}; {HELD_THREE}; {says}", f"{FAILED_IN_BETA}; {asked}; {HELD_THREE}; {says}")


ONE_DEAD = _beta_refuses(NO_REMOTE)
TWO_DEAD = tuple(
    f"{answer}; git in alpha, beta, gamma; asked alpha once; asked beta, gamma twice; {HELD_THREE}; {NO_REMOTE} twice"
    for answer in ("check: 200; alpha free; beta, gamma unreachable", "Start: 503 git_failed; beta, gamma failed")
)
HANGS = _beta_refuses(NO_ANSWER, asked="asked alpha, beta, gamma once")
FETCH_REFUSED = f"{FAILED_IN_BETA}; {FETCHED_THREE}; {BETA_FETCHED_AGAIN}; {HELD_THREE}; {DROPPED_CALL}"
ONE_BASE_GONE = f"{FAILED_IN_BETA}; {FETCHED_THREE}; {BETA_FETCHED_AGAIN}; {HELD_THREE}; {NO_BASE}"
TWO_BASES_GONE = (
    f"Start: 503 git_failed; alpha, gamma failed; git in alpha, beta, gamma; {FETCHED_THREE}; asked beta twice; "
    f"asked alpha, gamma 3 times; {HELD_THREE}; {NO_BASE} twice"
)
FETCHED_AT_THE_SECOND_ASK = (
    f"Start: 200; alpha, beta, gamma created; git in alpha, beta, gamma; {FETCHED_THREE}; {BETA_FETCHED_AGAIN}; "
    "branch in alpha, beta, gamma at base; holds alpha, beta, gamma; go recorded; ask closed"
)
NAME_HELD = "a branch named 'jdoe/retry-the-sync-job' already exists"
TAKEN_BESIDE_A_DEAD_ONE = (
    "alpha free; beta taken; gamma unreachable; git in alpha, beta, gamma; asked alpha, beta once; asked gamma twice; "
    f'{HELD_THREE}; says "origin has refs/heads/jdoe/retry-the-sync-job: {NAME_HELD}"; {NO_REMOTE}'
)
CHECKED, STARTED = "check: as before", "Start: as before"

PLAN_NAMES = (
    f"At {BASE_SHORT}, Build's Start made the branch in every repository of the Project, and nobody had picked one. "
    "Plan's sign-off now asks for the repositories, and Build's Start makes the branch in the one Plan names."
)
PLAN_NAMES_EARLIER = (
    f"At {BASE_SHORT}, the Start refused with no_repository, though the Project has two, until the person picked one. "
    "Plan's sign-off now asks first. A repository with no default branch counts as one of the several, and the hint "
    "leaves it out."
)
TODO_PICKS = (
    f"At {BASE_SHORT}, the to-do's Start took every repository of the Project. It is now refused before it writes "
    "anything, and a second Start goes on in the repository the person picks."
)
TODO_REFUSED = (
    f"Plan makes no branch, and at {BASE_SHORT} it got a folder in every repository of the Project. The to-do's Start "
    "is now refused until the person picks, which is meant: a later agent of its kind makes a branch, or Plan can "
    "still pick such a kind. A pick and a second Start go on."
)
TODO_STARTS = (
    f"At {BASE_SHORT}, one repository with no default branch stopped every Start of the to-do, though nobody had "
    "picked it. The Start now asks for a pick, and goes on in the other repository."
)
TODO_FIXES = (
    f"No work item can take either repository, so there is nothing to pick. {BASE_SHORT} named the first one's "
    "problem, and the person met the second one's only after the first was fixed. The refusal now names both."
)
CARD_WAITS = (
    f"At {BASE_SHORT}, an empty list started Build in every repository of the Project. The check and the Start now "
    "answer no_repository_selected before any Git, and the ask stays open for a Start after the pick."
)
AUTO_WAITS = (
    f"At {BASE_SHORT}, Auto started Build in every repository of the Project with no click. Auto now offers no Start "
    "until someone picks, and then offers it again."
)
ASKED_AGAIN = (
    "A remote that refuses one call and answers the next no longer stops the Start, since Cowork asks a remote that "
    "refused once more before it gives up."
)
DEAD_ASKED_TWICE = (
    "Cowork asks the dead remote a second time, half a second after the first and once the others have answered, so "
    "the same refusal comes that much later. What it names and what follows are the same."
)
EVERY_FAILURE = (
    f"{BASE_SHORT} stopped at the first repository that failed, so the person met the second one only after the first "
    "was fixed. One refusal now names both, with Git's words for each."
)
PLAIN_TIMEOUT = "The refusal says that the remote did not answer in time, where the base printed Git's command line."
ALL_FETCHED = (
    f"{BASE_SHORT} fetched one repository after another and stopped at the one that failed. Every repository is now "
    "fetched at once, so gamma is fetched too, and the one that failed is asked once more. The refusal and what "
    "follows it are the same."
)
NO_TOKEN = (
    f"{BASE_SHORT} showed the access token that the remote's URL holds, in the check and in the refusal. Git's words "
    "now come with it removed."
)
TAKEN_OFF = (
    f"{BASE_SHORT} fixed the whole list once one repository had the branch, so a repository that kept failing could "
    "never leave. A change that only takes off repositories with no branch now passes, and Start finishes the rest."
)
WORDS_FOR_PLAN = (
    f"At {BASE_SHORT}, the tool failed with a 500, so Plan never learned what was wrong. The refusal now names the "
    "repository and what the person must fix."
)
FIXED_WHILE_IT_STARTS = (
    f"At {BASE_SHORT}, the change passed, so the running Start couldn't record its branches and failed, and a second "
    "one went on without gamma, as the person asked. The change is now refused, and the Start makes the branch in all "
    "three, so gamma can't come off afterwards."
)
SHARED_CHECKOUT = (
    f"At {BASE_SHORT}, the first Start failed at mirror, on the branch it had just made in the same checkout for "
    "alpha, and a second Start passed. The first one now takes that branch for both."
)
OWN_COMMITS = (
    f"At {BASE_SHORT}, one refused call made the retired branch restart at the base branch with no word, without the "
    "commits that were only on the remote. Cowork now asks again and restarts at those commits."
)
RETIRED_REFUSED = (
    f"The remote refused both calls for the retired branch, so the Start stops there. {BASE_SHORT} went on to fetch "
    "the base branch, and only that second refusal stopped it. The answer is the same."
)

EXPLAINED: dict[str, Explained] = {
    "empty list, Plan's sign-off: two repositories": Explained(
        "new_catch", PLAN_NAMES, (f"Plan signs off: {_asks_plan('Build')}", *NAMED_ALPHA)),
    "empty list, Plan's sign-off: sixteen repositories": Explained(
        "new_catch", PLAN_NAMES, (f"Plan signs off: {_asks_plan('Build', *NAMES)}", *NAMED_ALPHA)),
    "empty list, Plan's sign-off: two repositories, Debug next": Explained(
        "new_catch", PLAN_NAMES, (f"Plan signs off: {_asks_plan('Debug')}", *NAMED_ALPHA)),
    "empty list, Plan's sign-off: two repositories, one with no default branch": Explained(
        "other", PLAN_NAMES_EARLIER, (f"Plan signs off: {_asks_plan('Build', 'alpha')}", *NAMED_ALPHA[:2], STARTED)),
    "empty list, a to-do's start: two repositories": Explained("new_catch", TODO_PICKS, TODO_STARTED),
    "empty list, a to-do's start: sixteen repositories": Explained("new_catch", TODO_PICKS, TODO_STARTED),
    "empty list, a to-do's start: two repositories, one with no default branch": Explained(
        "other", TODO_STARTS, TODO_STARTED),
    "empty list, a to-do's start: two repositories, no kind yet": Explained(
        "new_catch", TODO_PICKS, (*TODO_PICKED, "Plan signs off, as feature: ok; holds alpha", _start("alpha"))),
    "empty list, a to-do's start: two repositories, neither with a default branch": Explained("other", TODO_FIXES, (
        "start the to-do: 422 Repository alpha (alpha) is missing its default branch. Repository beta (beta) is "
        "missing its default branch; holds none",
    )),
    "empty list, Build's start by hand: two repositories": Explained("new_catch", CARD_WAITS, BY_HAND_PICKED),
    "empty list, Build's start by hand: sixteen repositories": Explained("new_catch", CARD_WAITS, BY_HAND_PICKED),
    "empty list, Auto: two repositories": Explained("new_catch", AUTO_WAITS, AUTO_PICKED),
    "empty list, Auto: sixteen repositories": Explained("new_catch", AUTO_WAITS, AUTO_PICKED),
    **{f"a to-do's first agent: {plan}, two repositories": Explained("new_hold", TODO_REFUSED, TODO_PICKED)
       for plan in ("Plan of a feature", "Plan of docs", "Plan of ops", "Plan of an architecture change",
                    "Plan with no kind yet")},
    "remotes: one that refuses the check once": Explained("newly_allowed", ASKED_AGAIN, (
        f"check: 200; alpha, beta, gamma free; git in alpha, beta, gamma; {BETA_AGAIN}; {HELD_THREE}",
        FETCHED_AT_THE_SECOND_ASK,
    )),
    "remotes: one that refuses the fetch once": Explained(
        "newly_allowed", ASKED_AGAIN, (CHECKED, FETCHED_AT_THE_SECOND_ASK)),
    "remotes: one dead remote, then back": Explained("other", DEAD_ASKED_TWICE, (*ONE_DEAD, STARTED)),
    "remotes: one dead remote, then taken off": Explained(
        "other", DEAD_ASKED_TWICE, (*ONE_DEAD, "pick alpha, gamma: as before", STARTED)),
    "remotes: two dead remotes, then back": Explained("new_catch", EVERY_FAILURE, (*TWO_DEAD, STARTED)),
    "remotes: two dead remotes, then taken off": Explained(
        "new_catch", EVERY_FAILURE, (*TWO_DEAD, "pick alpha: as before", STARTED)),
    "remotes: a remote that hangs, then back": Explained("words_only", PLAIN_TIMEOUT, (*HANGS, STARTED)),
    "remotes: a remote that hangs, then taken off": Explained(
        "words_only", PLAIN_TIMEOUT, (*HANGS, "pick alpha, gamma: as before", STARTED)),
    "remotes: a remote that refuses the fetch, then back": Explained(
        "other", ALL_FETCHED, (CHECKED, FETCH_REFUSED, STARTED)),
    "remotes: a remote that refuses the fetch, then taken off": Explained(
        "other", ALL_FETCHED, (CHECKED, FETCH_REFUSED, "pick alpha, gamma: as before", STARTED)),
    "remotes: a base branch gone from its remote, then back": Explained(
        "other", ALL_FETCHED, (CHECKED, ONE_BASE_GONE, STARTED)),
    "remotes: a base branch gone from its remote, then taken off": Explained(
        "other", ALL_FETCHED, (CHECKED, ONE_BASE_GONE, "pick alpha, gamma: as before", STARTED)),
    "remotes: two base branches gone, then back": Explained(
        "new_catch", EVERY_FAILURE, (CHECKED, TWO_BASES_GONE, STARTED)),
    "remotes: two base branches gone, then taken off": Explained(
        "new_catch", EVERY_FAILURE, (CHECKED, TWO_BASES_GONE, "pick beta: as before", STARTED)),
    "remotes: a dead remote and a base branch gone, each taken off": Explained("other", DEAD_ASKED_TWICE, (
        *ONE_DEAD,
        "pick alpha, gamma: as before",
        "Start: 503 git_failed; gamma failed; git in alpha, gamma; fetched alpha, gamma; asked alpha twice; asked "
        f"gamma 3 times; holds alpha, gamma; no go; ask open; {NO_BASE}",
        "pick alpha: as before",
        STARTED,
    )),
    "remotes: one that refuses with a link to open, then back": Explained(
        "other", DEAD_ASKED_TWICE, (*_beta_refuses(SIGN_ON_SAYS), STARTED)),
    "remotes: one whose words hold its URL's token, then back": Explained("new_catch", NO_TOKEN, (
        *_beta_refuses("says \"fatal: could not read Password for 'https://[redacted]@github.com': terminal prompts "
                       f"disabled{NO_READ}\""),
        STARTED,
    )),
    "a changed list: one without the branch taken off after another has it": Explained("newly_allowed", TAKEN_OFF, (
        "pick alpha, gamma: 200; branch in alpha at base; holds alpha, gamma; no go; ask open",
        "Start: 200; alpha own; gamma created; git in gamma; fetched gamma; asked gamma twice; branch in alpha, gamma "
        "at base; holds alpha, gamma; go recorded; ask closed",
        "make its folders: 200; alpha, gamma in a worktree; git in alpha, gamma; branch in alpha, gamma at base; "
        "holds alpha, gamma; go recorded; ask closed",
    )),
    "a changed list: both without the branch taken off after another has it": Explained("newly_allowed", TAKEN_OFF, (
        "pick alpha: 200; branch in alpha at base; holds alpha; no go; ask open",
        "Start: 200; alpha own; branch in alpha at base; holds alpha; go recorded; ask closed",
    )),
    "a changed list: one taken off while the first Start runs": Explained("other", FIXED_WHILE_IT_STARTS, (
        "pick alpha, beta: 409 repositories_fixed; holds alpha, beta, gamma; no go; ask open", _start(*THREE))),
    "Plan's sign-off: none named, then one": Explained(
        "new_catch", PLAN_NAMES, (
            f"Plan signs off: {_asks_plan('Build')}", "Plan signs off, naming beta: as before", STARTED)),
    "Plan's sign-off: none named, Debug picked at the sign-off": Explained(
        "new_catch", PLAN_NAMES, (f"Plan signs off, as debug: {_asks_plan('Debug')}",)),
    "Plan's sign-off: an unusable one named, then a usable one": Explained("new_catch", WORDS_FOR_PLAN, (
        "Plan signs off, naming beta: refused invalid_argument; holds none; says 'Repository beta (beta) is missing "
        "its default branch. Tell the person to fix it in Project settings, then sign off again.'",
        "Plan signs off, naming alpha: as before", STARTED,
    )),
    "checkouts and names: two repositories on one checkout": Explained("newly_allowed", SHARED_CHECKOUT, (
        CHECKED,
        "Start: 200; alpha, mirror created; git in alpha; fetched alpha; asked alpha 4 times; branch in alpha at base; "
        "holds alpha, mirror; go recorded; ask closed",
    )),
    "checkouts and names: a retired branch whose remote refuses once": Explained("new_catch", OWN_COMMITS, (
        "Start on the page: as before",
        "Start: 200; alpha created; git in alpha; fetched alpha; asked alpha 4 times; branch in alpha at its own "
        "commits; holds alpha; go recorded; ask closed",
    )),
    "checkouts and names: a retired branch whose remote refuses twice": Explained("other", RETIRED_REFUSED, (
        "Start on the page: as before",
        f"Start: 503 git_failed; alpha failed; git in alpha; asked alpha 3 times; holds alpha; no go; ask open; "
        f"{DROPPED_CALL}",
        STARTED,
    )),
    "checkouts and names: a name the remote holds beside a dead remote": Explained("other", DEAD_ASKED_TWICE, (
        f"check: 200; {TAKEN_BESIDE_A_DEAD_ONE}", f"Start: 409 branch_taken; {TAKEN_BESIDE_A_DEAD_ONE}", STARTED)),
    "Fix my PR: a dead remote, then back": Explained("other", DEAD_ASKED_TWICE, (
        *(f"{answer}; git in alpha; fetched alpha; asked alpha twice; holds alpha; no go; ask open; {NO_REMOTE}"
          for answer in ("check: 200; alpha unreachable", "Start: 503 git_failed; alpha failed")),
        STARTED,
    )),
    "Fix my PR: a remote that refuses once": Explained("newly_allowed", ASKED_AGAIN, (
        "check: 200; alpha free; git in alpha; fetched alpha; asked alpha twice; holds alpha; no go; ask open",
        "Start: 200; alpha created; git in alpha; fetched alpha; asked alpha 3 times; branch in alpha at pr head; "
        "holds alpha; go recorded; ask closed",
    )),
}

HEAD_RUNS: dict[str, CellRun] = {}


def _problems(*, cell: Cell, head: CellRun) -> list[str]:
    """What the head's run of ``cell`` does that this file doesn't expect."""
    base, entry = BASE_RUNS[cell.id], EXPLAINED.get(cell.id)
    found = []
    if cell.hold is not None and not caught(cell=cell, run=head):
        found.append("doesn't hold")
    if head == base:
        return [*found, "no longer changes, so its entry goes"] if entry else found
    kind, steps = kind_of(cell=cell, base=base, head=head), compared(base=base, head=head)
    if entry is None:
        return [*found, f"changed with no reason, as {kind}:", *steps]
    if kind != entry.kind:
        found.append(f"is {kind}, and its entry says {entry.kind}")
    return found if steps == entry.head else [*found, "changed in another way than its entry says:", *steps]


@pytest.fixture(scope="module")
def _table():
    """Write the counts and every cell as Markdown once every batch ran, when ``TABLE_VAR`` names a file."""
    yield
    if TABLE_VAR in os.environ and len(HEAD_RUNS) == len(CELLS):
        Path(os.environ[TABLE_VAR]).write_text(_markdown(), encoding="utf-8")


def _verdict(*, cell: Cell, run: CellRun) -> str:
    if cell.hold is None:
        return "refused" if flagged(cell=cell, run=run) else "free"
    return "held" if caught(cell=cell, run=run) else "missed"


def _markdown() -> str:
    holds, free = [cell for cell in CELLS if cell.hold], [cell for cell in CELLS if not cell.hold]
    lines = [f"{len(CELLS)} cells: {len(holds)} must hold and {len(free)} must stay free.", ""]
    for name, runs in ((BASE_SHORT, BASE_RUNS), ("head", HEAD_RUNS)):
        catches = sum(caught(cell=cell, run=runs[cell.id]) for cell in holds)
        flags = sum(flagged(cell=cell, run=runs[cell.id]) for cell in free)
        lines.append(f"- {name}: {catches} of {len(holds)} held, {flags} of {len(free)} free cells refused "
                     f"({100 * flags / len(free):.1f} per 100).")
    kinds = Counter(entry.kind for entry in EXPLAINED.values())
    lines.append(f"- {len(EXPLAINED)} cells changed: "
                 + ", ".join(f"{count} {kind}" for kind, count in kinds.most_common()) + ".")
    lines += ["", f"| Cell | Must | {BASE_SHORT} | Head | Change |", "| --- | --- | --- | --- | --- |"]
    for cell in CELLS:
        entry = EXPLAINED.get(cell.id)
        change = "" if entry is None else f"{entry.kind}: {entry.why}"
        lines.append(" | ".join([
            f"| {cell.id}", f"hold ({cell.hold})" if cell.hold else "stay free",
            _verdict(cell=cell, run=BASE_RUNS[cell.id]),
            _verdict(cell=cell, run=HEAD_RUNS[cell.id]), f"{change} |",
        ]))
    return "\n".join(lines) + "\n"


def test_the_fixture_holds_every_cell_at_the_base():
    assert BASE.commit == BASE_COMMIT
    assert [run.cell for run in BASE.runs] == [cell.id for cell in CELLS]


def test_every_cell_that_must_hold_names_a_free_one_beside_it():
    for cell in CELLS:
        if cell.hold is not None:
            assert cell.free_id in CELLS_BY_ID and CELLS_BY_ID[cell.free_id].hold is None, cell.id


def test_each_reason_names_one_cell():
    assert EXPLAINED.keys() <= CELLS_BY_ID.keys()
    # A General work item makes no branch, so none of its changes has a reason. Neither has a catch that is lost.
    assert not [cell for cell, entry in EXPLAINED.items()
                if CELLS_BY_ID[cell].group == GENERAL or entry.kind == "lost_catch"]


@pytest.mark.timeout(600)
@pytest.mark.parametrize("batch", BATCHES)
async def test_cells_change_only_as_explained(*, desk, _table, batch):  # noqa: F811 - desk is the module's fixture
    runs = {run.cell: run for run in await run_batch(desk=desk, batch=batch)}
    HEAD_RUNS.update(runs)
    problems = {cell: found for cell, run in runs.items() if (found := _problems(cell=CELLS_BY_ID[cell], head=run))}
    assert not problems, json.dumps(problems, indent=1)
