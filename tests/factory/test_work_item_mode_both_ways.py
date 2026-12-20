"""A work item's mode, both ways: each cell of work_item_mode_both_ways.py runs at the head and is held to the rule
the head states, from the cell's own fields and its outcome at the base, the merge base 69d28e41e (factory-m0).
``FIXTURE`` holds the base's outcomes, which work_item_mode_both_ways.py captured in an export of that commit.

The head's rule, per cell:

- A Claude Code agent of a work item starts in the permission mode its work item's mode sets, whatever the window
  sent: Manual in ``default`` with Ask in the Inbox, and Auto in ``auto`` without it. A model Claude Code runs no auto
  mode for, ``claude-haiku-4-5`` here, starts in Auto as Manual starts it. Opus 4.6, Sonnet 4.6 and every newer
  model run auto mode, and so does Claude Code's own model (``manual_asks`` and ``auto_mode`` where that differs from
  the base).
- A work item starts in the mode the Mode pill picked, else the project's last pick, else its kind's mode, which
  is the base's mode with no pick (``project_pick`` where that differs from the base).
- A Codex tab and the Codex engine start as they did at the base. The project's coordinator runs on no work item
  and starts as Manual starts an agent, whatever the window sent. So does a coordinator's replacement, whatever go
  it copies, and its go keeps Manual's pick for its relaunches (``coordinator_manual`` where that differs from the
  base).
- Approve plan sends an agent that started in ``auto`` back to ``auto`` while its work item holds Auto, or holds
  no work item (``auto_after_plan``), and sets what it set at the base in every other ``plan_go`` cell.
- In ``plan_chain``, the approval reads the work item's mode as the person's answer arrives, so a switch while the
  plan's card is open reaches it. An agent that started in ``auto`` goes back to it while its work item holds Auto
  then. Every other agent goes on in ``default``, since the head's go always passes ``default`` or ``auto``. Settings
  that turn auto mode off start the agent in ``default``, so its approval never keeps auto. The approval adds a
  writer's worktree rules exactly when the go recorded Ask in the Inbox, which Manual does, or when the go picked
  ``auto`` and the approval doesn't keep it, so the writer goes on as a Manual writer does (``switched_at_plan``
  where the switch took it out of auto, ``auto_mode_off`` where settings did).
- In ``restore``, Build's approval follows ``plan_chain``'s rule, and the restore keeps what the approval did. A
  Build whose approval left auto mode comes back in ``default`` with Ask in the Inbox and its plan's approval. Every
  other Build comes back in the flag its go passed, with its go's Ask in the Inbox, and with its plan's approval
  when it asked first.
- In ``held_go``, a go whose work item's mode, at the go check, gives another permission mode than the go recorded
  launches nothing. The go check answers 409 ``go_changed``, and the card opens again with ``work_item_mode_changed``,
  so the next click binds the mode the card shows (``mode_changed``). A switch there and back, or one that leaves
  the permission mode as it was, launches the go as recorded.
- In ``shown_mode``, a Start with no pick starts when the mode its pill shows is the mode its work item starts in
  (the project's last pick, else its kind's mode), and otherwise refuses with 409 ``mode_changed``, naming that
  mode. The base refused the shown mode as a field it doesn't know (``shown_mode``).

WORK_ITEM_MODE_BOTH_WAYS_OUT=<file> writes this commit's capture, for the export of a base, under the commit named
by WORK_ITEM_MODE_BOTH_WAYS_COMMIT. WORK_ITEM_MODE_BOTH_WAYS_TABLE=<file> writes the counts per 100 cells, both ways,
the changes by reason, and each changed cell with its reason as Markdown, once every group ran in one process
(``-n 0``).
"""

import json
import os
from collections import Counter
from pathlib import Path
from typing import NamedTuple, get_args

import cowork
import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from cowork.factory.work_item_contracts import FlowAgent, WorkItemMode
from tests.factory import test_start_box
from tests.factory.test_codex_tab_handoffs import parser_checkout  # noqa: F401
from tests.factory.test_launch_go import store  # noqa: F401
from tests.factory.work_item_mode_both_ways import (
    CELLS,
    GROUPS,
    PICK,
    WRITERS_AND_READERS,
    Approval,
    CoordinatorCell,
    FirstStartCell,
    GoCheck,
    GoStart,
    HeldGoCell,
    LaterGoCell,
    ModeCapture,
    ModeCell,
    ModeOutcome,
    PlanChainCell,
    PlanGoCell,
    ProjectRunCell,
    Restored,
    RestoreCell,
    ShownModeCell,
    StartAnswer,
    capture,
)

api = test_start_box.api
FIXTURES = Path(__file__).parent / "fixtures"
BASE_COMMIT = "69d28e41e"
OUT_VAR = "WORK_ITEM_MODE_BOTH_WAYS_OUT"
COMMIT_VAR = "WORK_ITEM_MODE_BOTH_WAYS_COMMIT"
TABLE_VAR = "WORK_ITEM_MODE_BOTH_WAYS_TABLE"


def fixture_path(commit: str) -> Path:
    return FIXTURES / f"work_item_mode_both_ways_{commit}.json"


FIXTURE = fixture_path(BASE_COMMIT)


class ColumnPair(BaseModel):
    """A base column and the head column captured in an export of ``head``, both kept as fixtures."""

    model_config = ConfigDict(frozen=True)

    base: str
    head: str


#: The head column captured at its commit, and the base it was measured against.
HEAD_COLUMN_PAIR = ColumnPair(base="69d28e41e", head="c0243f79e")


class Permission(NamedTuple):
    """The permission mode a Claude Code go passes and whether it records Ask in the Inbox."""

    permission_mode: str
    ask_first: bool


MANUAL = Permission("default", True)
AUTO = Permission("auto", False)
#: The cells' models that Claude Code runs no auto mode for: older than their family's oldest that runs it.
NO_AUTO_MODE = frozenset({"claude-haiku-4-5"})
#: The shipped mode of each kind a ``shown_mode`` cell starts, as the base's first Start with no pick shows it.
KIND_MODES: dict[str, WorkItemMode] = {"small_fix": "manual", "docs": "auto"}
#: Why a cell's outcome at the head differs from the base's.
REASONS = {
    "project_pick": "The work item starts in the project's last Mode pick, ahead of its kind's mode.",
    "manual_asks": ("Manual, or Auto on a model with no auto mode, starts a Claude Code agent in default with Ask in "
                    "the Inbox, and the person's approval of a writer's plan adds its worktree rules."),
    "auto_mode": "Auto starts a Claude Code agent in Claude Code's auto mode, with no Ask in the Inbox.",
    "coordinator_manual": "The coordinator and its replacements start as Manual starts an agent.",
    "auto_after_plan": ("Approve plan sends an agent that started in auto mode back to it while its work item holds "
                        "Auto."),
    "switched_at_plan": ("The work item went to Manual while the plan's card was open, so the approval sends the agent "
                         "on in default with a writer's worktree rules, and a restore keeps that."),
    "auto_mode_off": ("Settings turned auto mode off, so an Auto agent's approval sends it on in default with a "
                      "writer's worktree rules, and a restore keeps that."),
    "mode_changed": ("The work item's mode changed the go's permission mode since the click, so the go check launches "
                     "nothing and the card opens again."),
    "shown_mode": ("The Start box sends the mode its pill shows, which the base refused as a field it doesn't know. "
                   "A Start whose shown mode is the mode its work item starts in starts, and any other refuses with "
                   "409 mode_changed, naming that mode, and writes nothing."),
}


def _other(mode: WorkItemMode) -> WorkItemMode:
    return "manual" if mode == "auto" else "auto"


def _start(mode: WorkItemMode, model: str | None) -> Permission:
    """The head's go for a Claude Code agent of a work item in ``mode`` on ``model``."""
    return MANUAL if mode == "manual" or model in NO_AUTO_MODE else AUTO


def _go(mode: WorkItemMode, permission: Permission) -> GoStart:
    return GoStart(mode=mode, permission_mode=permission.permission_mode, ask_first=permission.ask_first)


def _project_mode(cell: ProjectRunCell, base_mode: WorkItemMode) -> WorkItemMode:
    """The mode a run's click starts in at the head: its own pick, else the last pick in its project, else the
    base's."""
    picks = [earlier.pill for earlier in CELLS if isinstance(earlier, ProjectRunCell) and earlier.at <= cell.at
             and earlier.project == cell.project and earlier.pill is not None]
    return picks[-1] if picks else base_mode


class ApprovalRule(NamedTuple):
    """What the head's approval of a plan sends, and whether it took an agent that started in auto mode out of it."""

    approval: Approval
    left_auto: bool


def _approval(cell: PlanChainCell | RestoreCell) -> ApprovalRule:
    go = _start(cell.mode, cell.model)
    now = _other(cell.mode) if cell.switched else cell.mode
    # Settings that turn auto mode off start the agent in default, so its approval never keeps auto.
    keeps_auto = go.permission_mode == "auto" and now == "auto" and cell.own != "auto_off"
    left_auto = go.permission_mode == "auto" and not keeps_auto
    adds_rules = cell.flow_agent == "build" and (go.ask_first or left_auto)
    return ApprovalRule(Approval(set_mode="auto" if keeps_auto else "default", adds_rules=adds_rules), left_auto)


def _restored(cell: RestoreCell, rule: ApprovalRule) -> Restored:
    """The restore keeps what the approval did. The tab records the user's approval only when it added the writer's
    rules, and an approval that left auto mode brings the Build back as a Manual Build comes back."""
    go = _start(cell.mode, cell.model)
    ask_first = go.ask_first or rule.left_auto
    return Restored(permission_pick="default" if rule.left_auto else go.permission_mode, ask_first=ask_first,
                    plan_approved=ask_first and bool(rule.approval.adds_rules))


def _held(cell: HeldGoCell) -> ModeOutcome:
    recorded = _start(cell.pill, cell.model)
    now = _other(cell.pill) if cell.switch == "other" else cell.pill
    if _start(now, cell.model).permission_mode != recorded.permission_mode:
        return ModeOutcome(cell=cell, check=GoCheck(status=409, detail="go_changed", reopened="work_item_mode_changed"))
    return ModeOutcome(cell=cell, go=_go(cell.pill, recorded), check=GoCheck(status=200))


def _shown(cell: ShownModeCell) -> ModeOutcome:
    mode = cell.picked or KIND_MODES[cell.kind]
    if cell.shown != mode:
        return ModeOutcome(cell=cell, start=StartAnswer(status=409, reason="mode_changed", mode=mode))
    return ModeOutcome(cell=cell, start=StartAnswer(status=201), go=_go(mode, _start(mode, PICK["model"])))


def _expected(base: ModeOutcome) -> ModeOutcome:
    """The cell's outcome the head must give, from the cell's fields and the base's outcome."""
    cell = base.cell
    if isinstance(cell, FirstStartCell | ProjectRunCell):
        assert base.go is not None
        mode = _project_mode(cell, base.go.mode) if isinstance(cell, ProjectRunCell) else base.go.mode
        return base.model_copy(update={"go": _go(mode, _start(mode, PICK["model"]))})
    if isinstance(cell, LaterGoCell):
        if cell.flow_agent == "coordinator":
            assert base.go is not None
            return base.model_copy(update={"go": _go(base.go.mode, MANUAL)})
        if cell.harness != "claude_code":
            return base
        assert base.go is not None and cell.mode is not None
        return base.model_copy(update={"go": _go(base.go.mode, _start(cell.mode, cell.model))})
    if isinstance(cell, PlanGoCell):
        return base.model_copy(update={"approval": Approval(set_mode="auto")}) if cell.start == "auto" else base
    if isinstance(cell, PlanChainCell):
        return base.model_copy(update={"approval": _approval(cell).approval})
    if isinstance(cell, RestoreCell):
        rule = _approval(cell)
        return base.model_copy(update={"approval": rule.approval, "restored": _restored(cell, rule)})
    if isinstance(cell, HeldGoCell):
        return _held(cell)
    if isinstance(cell, ShownModeCell):
        return _shown(cell)
    assert isinstance(cell, CoordinatorCell) and base.go is not None
    return base.model_copy(update={"go": _go(base.go.mode, MANUAL), "kept": _go(base.go.mode, MANUAL)})


def _coordinator(cell: ModeCell) -> bool:
    return isinstance(cell, CoordinatorCell) or (isinstance(cell, LaterGoCell) and cell.flow_agent == "coordinator")


def _after_plan(cell: ModeCell) -> str:
    """Why an approval or a restore sends the agent on as a Manual agent goes: its go was Manual's, the switch while the
    card was open took it out of auto mode, or settings turned auto mode off."""
    assert isinstance(cell, PlanChainCell | RestoreCell)
    if _start(cell.mode, cell.model).permission_mode != "auto":
        return "manual_asks"
    return "switched_at_plan" if cell.switched else "auto_mode_off"


def reasons(base: ModeOutcome, expected: ModeOutcome) -> list[str]:
    """Why the head's outcome differs from the base's, one name of ``REASONS`` per change."""
    cell, found = base.cell, set()
    if base.go is not None and expected.go is not None:
        if base.go.mode != expected.go.mode:
            found.add("project_pick")
        if (base.go.permission_mode, base.go.ask_first) != (expected.go.permission_mode, expected.go.ask_first):
            found.add("coordinator_manual" if _coordinator(cell)
                      else "auto_mode" if expected.go.permission_mode == "auto" else "manual_asks")
    if base.check != expected.check:
        found.add("mode_changed")
    if base.start != expected.start:
        found.add("shown_mode")
    if base.kept != expected.kept:
        found.add("coordinator_manual")
    if base.approval is not None and expected.approval is not None:
        if base.approval.set_mode != expected.approval.set_mode:
            found.add("auto_after_plan" if expected.approval.set_mode == "auto" else _after_plan(cell))
        if base.approval.adds_rules != expected.approval.adds_rules:
            found.add(_after_plan(cell) if expected.approval.adds_rules else "auto_mode")
    if base.restored != expected.restored:
        assert expected.restored is not None
        found.add("auto_mode" if expected.restored.permission_pick == "auto" else _after_plan(cell))
    return sorted(found)


class FlatOutcome(BaseModel):
    """A cell of a capture an older harness wrote, flat: its group, its label, and either an approval's fields or a
    go's."""

    model_config = ConfigDict(extra="forbid")

    group: str
    id: str
    set_mode: str | None = None
    adds_rules: bool | None = None
    mode: WorkItemMode | None = None
    permission_mode: str | None = None
    ask_first: bool | None = None

    def outcome(self, cell: ModeCell) -> ModeOutcome:
        if self.set_mode is not None:
            return ModeOutcome(cell=cell, approval=Approval(set_mode=self.set_mode, adds_rules=self.adds_rules))
        assert self.mode is not None and self.ask_first is not None, self
        return ModeOutcome(cell=cell, go=GoStart(mode=self.mode, permission_mode=self.permission_mode,
                                                 ask_first=self.ask_first))


class FlatCapture(BaseModel):
    """A capture an older harness wrote, with each cell flat."""

    model_config = ConfigDict(extra="forbid")

    commit: str
    tree: str
    cells: list[FlatOutcome]


def load_capture(path: Path) -> ModeCapture:
    """A capture this harness wrote, or one an older harness wrote (``FlatCapture``). An older cell takes its inputs
    from this harness's cell of the same group and label."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if "outcomes" in raw:
        return ModeCapture.model_validate(raw)
    flat = FlatCapture.model_validate(raw)
    by_label = {(cell.group, cell.id): cell for cell in CELLS}
    return ModeCapture(commit=flat.commit, tree=flat.tree,
                       outcomes=[entry.outcome(by_label[(entry.group, entry.id)]) for entry in flat.cells])


def misses(base: list[ModeOutcome], head: list[ModeOutcome]) -> dict[str, str]:
    """Each cell whose head outcome isn't the rule's, by its group and label."""
    assert [outcome.cell for outcome in head] == [outcome.cell for outcome in base]
    found = {}
    for old, new in zip(base, head, strict=True):
        if new != (expected := _expected(old)):
            found[f"{old.cell.group} {old.cell.id}"] = f"head {_words(new)}, rule {_words(expected)}"
    return found


def _asks(outcome: ModeOutcome) -> str:
    """Whether the agent's own permission asks reach the Inbox: ``inbox`` for ``default`` with Ask in the Inbox, or a
    go whose card waits on the person again; ``harness`` for Claude Code's own mode or Codex's pick; ``auto`` for
    Claude Code's auto mode."""
    if outcome.restored is not None:
        if outcome.restored.permission_pick == "auto":
            return "auto"
        return "inbox" if outcome.restored.ask_first else "harness"
    if outcome.check is not None and outcome.check.status != 200:
        return "inbox"
    if outcome.approval is not None:
        return {"auto": "auto", "default": "inbox"}.get(outcome.approval.set_mode, "harness")
    if outcome.go is not None:
        if outcome.go.permission_mode == "auto":
            return "auto"
        return "inbox" if outcome.go.ask_first else "harness"
    return "harness"


def _words(outcome: ModeOutcome) -> str:
    parts = outcome.model_dump(exclude={"cell"}, exclude_none=True)
    return "; ".join(f"{name}: " + ", ".join(f"{key}={value}" for key, value in part.items())
                     if isinstance(part, dict) else f"{name}: {part}" for name, part in parts.items())


def _per_100(count: int, total: int) -> str:
    return f"{100 * count / total:.1f}"


def table(base: ModeCapture, head: ModeCapture) -> str:
    """The pull request's table: per group, the changed cells and the cells whose asks leave or reach the Inbox, per
    100 cells; the changes by reason; and each changed cell."""
    rows, changed, fewer, more, by_reason = [], Counter(), Counter(), Counter(), Counter()
    by_group = Counter(outcome.cell.group for outcome in base.outcomes)
    for old, new in zip(base.outcomes, head.outcomes, strict=True):
        found = reasons(old, _expected(old))
        if not found:
            continue
        group = old.cell.group
        changed[group] += 1
        by_reason.update(found)
        was, now = _asks(old), _asks(new)
        fewer[group] += was == "inbox" and now != "inbox"
        more[group] += was != "inbox" and now == "inbox"
        rows.append(f"| {group} | `{old.cell.id}` | {_words(old)} | {_words(new)} | {', '.join(found)} |")
    lines = [f"Base {base.commit} ({base.tree}), head {head.commit} ({head.tree}).", "",
             "| Group | Cells | Changed | Per 100 | Asks leave the Inbox | Per 100 | Asks reach the Inbox | Per 100 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for group, total in by_group.items():
        lines.append(f"| {group} | {total} | {changed[group]} | {_per_100(changed[group], total)} | {fewer[group]} | "
                     f"{_per_100(fewer[group], total)} | {more[group]} | {_per_100(more[group], total)} |")
    total = sum(by_group.values())
    counts = (sum(changed.values()), sum(fewer.values()), sum(more.values()))
    lines.append(f"| all | {total} | " + " | ".join(f"{count} | {_per_100(count, total)}" for count in counts) + " |")
    lines += ["", "| Reason | Cells | What changed |", "| --- | --- | --- |",
              *(f"| {name} | {count} | {REASONS[name]} |" for name, count in by_reason.most_common())]
    lines += ["", "| Group | Cell | Base | Head | Reason |", "| --- | --- | --- | --- | --- |", *rows]
    return "\n".join(lines) + "\n"


def test_the_cells_run_every_flow_agent_of_a_work_item():
    """The later go cells take each flow agent but the coordinator, which runs on no work item, from ``FlowAgent``
    itself, so a new flow agent gets its cells."""
    assert set(WRITERS_AND_READERS) == set(get_args(FlowAgent)) - {"coordinator"}
    assert {cell.flow_agent for cell in CELLS if isinstance(cell, LaterGoCell)} == set(get_args(FlowAgent))


def test_each_reason_names_a_change_and_each_cell_label_is_its_own():
    """Every reason the rule gives is in ``REASONS``, and no two cells of a group share a label, so a label finds one
    cell in an older capture."""
    labels = Counter((cell.group, cell.id) for cell in CELLS)
    assert [label for label, count in labels.items() if count > 1] == []
    base = load_capture(FIXTURE)
    assert {outcome.cell.kind: outcome.go.mode for outcome in base.outcomes if isinstance(outcome.cell, FirstStartCell)
            and outcome.cell.pill is None and outcome.cell.kind in KIND_MODES and outcome.go is not None} == KIND_MODES
    assert {name for outcome in base.outcomes for name in reasons(outcome, _expected(outcome))} <= set(REASONS)


async def test_the_capture_writes_this_commits_outcomes(api, factory_home, add_factory_project, store, parser_checkout):  # noqa: F811
    out = os.environ.get(OUT_VAR)
    if not out:
        pytest.skip(f"{OUT_VAR} names no file")
    result = await capture(client=api, home=factory_home, add_project=add_factory_project, store=store,
                           commit=os.environ[COMMIT_VAR])
    Path(out).write_text(result.dump(), encoding="utf-8")


#: The head's outcomes per group, as each group's run left them, for the table.
HEAD_RUNS: dict[str, list[ModeOutcome]] = {}


# Each group runs in its own test, so no one test runs for minutes under coverage on CI.
@pytest.mark.timeout(600)
@pytest.mark.parametrize("group", GROUPS)
async def test_each_cell_gives_the_heads_rule_and_each_change_has_its_reason(
    api, factory_home, add_factory_project, store, parser_checkout, group,  # noqa: F811
):
    base = load_capture(FIXTURE)
    assert (base.commit, base.tree) == (BASE_COMMIT, f"base-{BASE_COMMIT}")
    head = await capture(client=api, home=factory_home, add_project=add_factory_project, store=store,
                         commit=os.environ.get(COMMIT_VAR, "head"), groups={group})
    HEAD_RUNS[group] = head.outcomes
    found = misses([outcome for outcome in base.outcomes if outcome.cell.group == group], head.outcomes)
    assert not found, "\n".join(f"{cell}: {miss}" for cell, miss in found.items())


@pytest.fixture(scope="module", autouse=True)
def _write_table():
    """Write the table once every group ran in this process (``-n 0``)."""
    yield
    if (path := os.environ.get(TABLE_VAR)) and set(HEAD_RUNS) == set(GROUPS):
        head = ModeCapture(commit=os.environ.get(COMMIT_VAR, "head"), tree=Path(cowork.__path__[0]).parent.name,
                           outcomes=[outcome for group in GROUPS for outcome in HEAD_RUNS[group]])
        Path(path).write_text(table(load_capture(FIXTURE), head), encoding="utf-8")


def test_the_head_column_captured_at_its_commit_holds_the_rule():
    """The head's column as captured in an export of ``HEAD_COLUMN_PAIR.head``, the last commit that changes the rule,
    held to the rule against the base it was measured with, both kept as fixtures."""
    base = load_capture(fixture_path(HEAD_COLUMN_PAIR.base))
    head = load_capture(fixture_path(HEAD_COLUMN_PAIR.head))
    assert (base.commit, base.tree) == (HEAD_COLUMN_PAIR.base, f"base-{HEAD_COLUMN_PAIR.base}")
    assert (head.commit, head.tree) == (HEAD_COLUMN_PAIR.head, f"head-{HEAD_COLUMN_PAIR.head}")
    found = misses(base.outcomes, head.outcomes)
    assert not found, "\n".join(f"{cell}: {miss}" for cell, miss in found.items())


def test_an_older_capture_reads_through_the_typed_cells(tmp_path):
    """A flat cell of an older capture takes its inputs from this harness's cell of the same label, and its outcome's
    fields fill the typed parts."""
    flat = {"commit": "abc", "tree": "base-abc", "cells": [
        {"group": "later_go", "id": "auto/claude_code/claude-haiku-4-5/mindshub/ask_first=False/build",
         "mode": "auto", "permission_mode": None, "ask_first": False},
        {"group": "plan_chain", "id": "auto/switched/ask_first=False/own=auto_off/claude-opus-5-5/build",
         "set_mode": "default", "adds_rules": False},
        {"group": "later_go", "id": "manual/codex_engine/ask_first=False/answer", "mode": "manual",
         "permission_mode": None, "ask_first": False},
    ]}
    path = tmp_path / "older.json"
    path.write_text(json.dumps(flat), encoding="utf-8")
    go, chain, codex = load_capture(path).outcomes
    assert go.cell == LaterGoCell(mode="auto", harness="claude_code", model="claude-haiku-4-5", launch_mode="mindshub",
                                  ask_first=False, flow_agent="build")
    assert go.go == GoStart(mode="auto", permission_mode=None, ask_first=False)
    assert chain.cell == PlanChainCell(mode="auto", switched=True, ask_first=False, own="auto_off",
                                       model="claude-opus-5-5", flow_agent="build")
    assert chain.approval == Approval(set_mode="default", adds_rules=False)
    assert codex.cell == LaterGoCell(mode="manual", harness="codex_engine", model=None, launch_mode=None,
                                     ask_first=False, flow_agent="answer")
    assert codex.go == GoStart(mode="manual", ask_first=False)
    # A key an older harness never wrote fails the load.
    path.write_text(json.dumps({**flat, "cells": [{**flat["cells"][0], "refused": "ValueError"}]}), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_capture(path)
    # The rule reads the model from the cell's field: Auto on a model with no auto mode starts as Manual.
    assert _expected(go).go == GoStart(mode="auto", permission_mode="default", ask_first=True)
