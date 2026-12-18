"""A work item's mode, both ways: each cell of work_item_mode_both_ways.py runs at the head and is held to the rule
the head states, from the cell's own fields and its outcome at the base, the merge base 7596401b4. ``FIXTURE`` holds
the base's outcomes, which work_item_mode_both_ways.py captured in an export of that commit.

The head's rule, per cell:

- A Claude Code agent of a work item starts in the permission mode its work item's mode sets, whatever the window
  sent: Manual in ``default`` with Ask in the Inbox, and Auto in ``auto`` without it, except on a model Claude Code
  runs no auto mode for, such as ``claude-haiku-4-5``, which Auto starts as Manual does (``manual_asks`` and
  ``auto_mode`` where that differs from the base).
- A work item starts in the mode the Mode pill picked, else the project's last pick, else its kind's mode, which
  is the base's mode with no pick (``project_pick`` where that differs from the base).
- A Codex tab and the Codex engine start as they did at the base. The project's coordinator runs on no work item
  and starts as Manual starts an agent, whatever the window sent (``coordinator_manual`` where that differs from the
  base).
- Approve plan sends an agent that started in ``auto`` back to ``auto`` while its work item holds Auto, or holds
  no work item (``auto_after_plan``), and sets what it set at the base in every other ``plan_go`` cell.
- In ``plan_chain``, the person's approval sends an agent that started in ``auto`` back to it while its work item
  is still in Auto, and every other agent on in ``default``, since the head's go always passes ``default`` or
  ``auto``, unless settings turned auto mode off. It adds the writer's worktree rules exactly when the go recorded
  Ask in the Inbox, which Manual does, or when the go picked ``auto`` and the approval doesn't keep it, so it goes
  on as a Manual writer does (``auto_mode_off`` where settings turned auto mode off in an Auto work item).

WORK_ITEM_MODE_BOTH_WAYS_OUT=<file> writes this commit's capture, for the export of a base. WORK_ITEM_MODE_BOTH_WAYS_TABLE=<file>
writes the counts per 100 cells, both ways, and each changed cell with its reason as Markdown.
"""

import json
import os
from collections import Counter
from pathlib import Path

import pytest

from tests.factory import test_start_box
from tests.factory.work_item_mode_both_ways import PROJECT_RUN, capture

api = test_start_box.api
FIXTURE = Path(__file__).parent / "fixtures" / "work_item_mode_both_ways_7596401b4.json"
HEAD_FIXTURE = Path(__file__).parent / "fixtures" / "work_item_mode_both_ways_1c2f236c4.json"
PICK_MODEL = "claude-opus-5-5"
MANUAL = {"permission_mode": "default", "ask_first": True}
AUTO = {"permission_mode": "auto", "ask_first": False}


def _claude_code(cell: dict) -> bool:
    if cell["group"] in ("first_start", "project_run"):
        return True
    return cell["group"] == "later_go" and cell["id"].split("/")[1] == "claude_code" and not cell["id"].startswith("coordinator/")


def _start(mode: str, model: str) -> dict:
    """The head's go for a Claude Code agent of a work item in ``mode`` on ``model``."""
    return MANUAL if mode == "manual" or model == "claude-haiku-4-5" else AUTO


def _chain_rule(base: dict) -> dict:
    item_mode, kept, _ask_first, own, model, flow_agent = base["id"].split("/")
    go = _start(item_mode, model)
    now = item_mode if kept == "kept" else ("manual" if item_mode == "auto" else "auto")
    # Settings that turn auto mode off start the agent in default, so its approval never keeps auto.
    keeps_auto = go["permission_mode"] == "auto" and now == "auto" and own != "own=auto_off"
    left_auto = go["permission_mode"] == "auto" and not keeps_auto
    return {**base, "set_mode": "auto" if keeps_auto else "default",
            "adds_rules": flow_agent == "build" and (go["ask_first"] or left_auto)}


def _project_mode(cell_id: str, base_mode: str) -> str:
    """The mode a run's click starts in at the head: its own pick, else the last pick in its project, else the base's."""
    at, rest = cell_id.split(":", 1)
    project = rest.split("/")[0]
    picks = [pill for name, _kind, pill, _ask in PROJECT_RUN[:int(at)] if name == project and pill is not None]
    return picks[-1] if picks else base_mode


def head_rule(base: dict) -> tuple[dict, list[str]]:
    """The cell's outcome the head must give, and the reasons it differs from the base's."""
    expected = dict(base)
    if base["group"] == "plan_go":
        if base["id"].startswith("auto/"):
            expected["set_mode"] = "auto"
    elif base["group"] == "plan_chain":
        expected = _chain_rule(base)
    elif base["id"].startswith("coordinator/"):
        expected.update(MANUAL)
    elif _claude_code(base) and "refused" not in base:
        if base["group"] == "project_run":
            expected["mode"] = _project_mode(base["id"], base["mode"])
        model = base["id"].split("/")[2] if base["group"] == "later_go" else PICK_MODEL
        expected.update(_start(expected["mode"], model))
    reasons = []
    if expected.get("mode") != base.get("mode"):
        reasons.append("project_pick")
    if (expected.get("permission_mode"), expected.get("ask_first")) != (base.get("permission_mode"), base.get("ask_first")):
        reasons.append("coordinator_manual" if base["id"].startswith("coordinator/")
                       else "manual_asks" if expected["mode"] == "manual" else "auto_mode")
    if expected.get("set_mode") != base.get("set_mode"):
        reasons.append("auto_after_plan" if expected["set_mode"] == "auto" else "manual_asks")
    if expected.get("adds_rules") != base.get("adds_rules"):
        reasons.append(_rules_reason(base["id"]) if expected["adds_rules"] else "auto_mode")
    return expected, sorted(set(reasons))


def _rules_reason(cell_id: str) -> str:
    """Why a writer's approval adds its worktree rules where the base's didn't: the go picked auto mode for an Auto
    work item and the person's settings turned it off (``auto_mode_off``), else Manual's asks."""
    item_mode, kept, _ask_first, own, model, _flow_agent = cell_id.split("/")
    if (item_mode, kept, own) == ("auto", "kept", "own=auto_off") and _start("auto", model)["permission_mode"] == "auto":
        return "auto_mode_off"
    return "manual_asks"


def _asks(cell: dict) -> str:
    """Whether the agent's own permission asks reach the Inbox: ``inbox`` for Manual's ``default`` with Ask in the
    Inbox, ``harness`` for Claude Code's own mode or Codex's pick, ``auto`` for Claude Code's auto mode."""
    if cell.get("permission_mode") == "auto" or cell.get("set_mode") == "auto":
        return "auto"
    if cell.get("ask_first") or cell.get("set_mode") == "default":
        return "inbox"
    return "harness"


def _table(base: dict, head: dict) -> str:
    rows, changed = [], Counter()
    by_group = Counter(cell["group"] for cell in base["cells"])
    fewer, more = Counter(), Counter()
    for old, new in zip(base["cells"], head["cells"], strict=True):
        _expected, reasons = head_rule(old)
        if not reasons:
            continue
        changed[old["group"]] += 1
        was, now = _asks(old), _asks(new)
        if was == "inbox" and now != "inbox":
            fewer[old["group"]] += 1
        if was != "inbox" and now == "inbox":
            more[old["group"]] += 1
        fields = ("mode", "permission_mode", "ask_first", "set_mode", "adds_rules")
        rows.append(f"| {old['group']} | `{old['id']}` | "
                    + ", ".join(f"{key}={old[key]}" for key in fields if key in old) + " | "
                    + ", ".join(f"{key}={new[key]}" for key in fields if key in new) + f" | {', '.join(reasons)} |")
    lines = [f"Base {base['commit']}, head {head['commit']}.", "",
             "| Group | Cells | Changed | Per 100 | Asks leave the Inbox | Asks reach the Inbox |",
             "| --- | --- | --- | --- | --- | --- |"]
    for group, total in by_group.items():
        lines.append(f"| {group} | {total} | {changed[group]} | {100 * changed[group] / total:.0f} | {fewer[group]} | {more[group]} |")
    total = sum(by_group.values())
    lines.append(f"| all | {total} | {sum(changed.values())} | {100 * sum(changed.values()) / total:.0f} | "
                 f"{sum(fewer.values())} | {sum(more.values())} |")
    lines += ["", "| Group | Cell | Base | Head | Reason |", "| --- | --- | --- | --- | --- |", *rows]
    return "\n".join(lines) + "\n"


async def test_the_capture_writes_this_commits_outcomes(api, factory_home):
    out = os.environ.get("WORK_ITEM_MODE_BOTH_WAYS_OUT")
    if not out:
        pytest.skip("WORK_ITEM_MODE_BOTH_WAYS_OUT names no file")
    result = await capture(client=api, home=factory_home, commit=os.environ["WORK_ITEM_MODE_BOTH_WAYS_COMMIT"])
    Path(out).write_text(json.dumps(result, indent=2) + "\n")


async def test_each_cell_gives_the_heads_rule_and_each_change_has_its_reason(api, factory_home):
    base = json.loads(FIXTURE.read_text())
    assert base["commit"] == "7596401b4"
    head = await capture(client=api, home=factory_home, commit=os.environ.get("WORK_ITEM_MODE_BOTH_WAYS_COMMIT", "head"))
    assert [cell["id"] for cell in head["cells"]] == [cell["id"] for cell in base["cells"]]
    for old, new in zip(base["cells"], head["cells"], strict=True):
        expected, _reasons = head_rule(old)
        assert new == expected, old["id"]
    if table := os.environ.get("WORK_ITEM_MODE_BOTH_WAYS_TABLE"):
        Path(table).write_text(_table(base, head))


def test_the_head_column_captured_at_its_commit_holds_the_rule():
    """The head's column as captured in an export of 1c2f236c4, the last commit that changes the rule, kept beside
    the base's."""
    base = json.loads(FIXTURE.read_text())
    head = json.loads(HEAD_FIXTURE.read_text())
    assert (head["commit"], head["tree"]) == ("1c2f236c4", "head-1c2f236c4")
    assert [cell["id"] for cell in head["cells"]] == [cell["id"] for cell in base["cells"]]
    for old, new in zip(base["cells"], head["cells"], strict=True):
        assert new == head_rule(old)[0], old["id"]
