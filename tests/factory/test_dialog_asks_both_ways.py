"""Claude Code's question and plan dialogs and its permissions both ways: what each cell of ``dialog_asks_grid`` did at
the base, beside what the head does.

The base column comes from ``FIXTURE``: ``dialog_asks_grid.py`` run at that commit through its own store, hook
adapter and broker, which ``make fixtures/dialog-asks-base`` recaptures. The head column runs the same grid through
this checkout. A cell crosses the tool (a single, multi-select or typed question, a plan, a Bash permission, and an
MCP tool's permission whose request offers an empty suggestion list, no list, or a rule), the agent's role (two
writers, an agent that writes no code, and the coordinator), the Claude Code release, whether the permission
notification came first, and the ending: an Inbox answer, an Inbox deny, an answer in the tab, the turn's Stop, and
a sidecar restart.

Must catch: on 2.1.337 a question or a plan is answered from the Inbox, its answer reaches the hook, and the ask
closes as answered. The coordinator's dialogs, its permissions included, open asks as those of an agent that writes
no code, which the base dropped. The other permission changes: an MCP tool whose request offers an empty suggestion
list, which Claude Code offers only for a tool its server marks ``requiresUserInteraction``, opens answerable in the
tab alone, because Claude Code keeps its own prompt after a hook's allow, and an Inbox Deny with no note stops the
agent, as No in Claude Code's own prompt does, so its hook answer carries ``interrupt``. Must stay free: every other
agent's permission cell is exactly the base's, an older release keeps every dialog in the tab, the coordinator's
cell is its Start work twin's, no allow goes out without ``updatedInput``, no typed answer or note lands in an
``asks`` row or an ``ask.*`` event, and no sent answer closes as withdrawn. Every changed cell names its reason in
``EXPLAINED``, every reason there names a
changed cell, and each reason changes only the fields it names. DIALOG_ASKS_TABLE=<folder> writes each tool's
changed cells to ``<tool>.json`` there, for the pull request's table.

The head column runs one tool's cells at a time, so no test replays more than 120 cells. The shard runner dumps the
stacks of a test that runs past 120 seconds, and a worker replaying all 888 cells under coverage beside two others
crossed that mark and died during the dump.
"""

import json
import os
from collections import Counter
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict, JsonValue

from cowork.factory.lineage import run_factory_migrations
from tests.factory import dialog_asks_grid
from tests.factory.dialog_asks_grid import DIALOG_TOOLS, INPUTS, NOTE, PARSER, PARTS, TYPED, Cell, Ending, Outcome, Tool

FIXTURE = Path(__file__).parent / "fixtures" / "dialog_asks_base_c0ede578c.json"
#: Each tool's cells the module fixture ``head`` replays, once on each worker that runs one of that tool's tests.
TOOLS = sorted({cell.tool for cell in dialog_asks_grid.cells()})


class BaseRun(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    commit: str
    generated_by: str
    cells: dict[str, Outcome]


class InboxAnswer(BaseModel):
    """What the hook sends for a dialog's Inbox answer, and what the ask keeps of it: a question's picks, a plan's
    decision, and the length of typed words."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sent: dict[str, JsonValue]
    decision: str | None = None
    answer_chars: int | None = None


BASE = BaseRun.model_validate_json(FIXTURE.read_text(encoding="utf-8"))
EXPLAINED = {
    "inbox_answers_the_dialog": "On 2.1.337 the Inbox answers a question or a plan, the hook sends it, and the ask "
                                "closes as answered in the Inbox.",
    "dialog_answerable_in_the_inbox": "On 2.1.337 a question or a plan opens answerable in the Inbox too, and a "
                                      "restart turns it tab-only; its ending is the base's.",
    "coordinator_dialog_opens": "The coordinator's question, plan or permission opens an ask as an agent's that "
                                "writes no code, which the base dropped.",
    "marked_mcp_tool_stays_in_the_tab": "An MCP tool whose request offers an empty suggestion list opens answerable "
                                        "in the tab alone, and its card says Claude Code still asks there.",
    "inbox_deny_stops_the_agent": "On 2.1.337 an Inbox Deny with no note stops the agent, as No in Claude Code's own "
                                  "prompt does, so its hook answer carries interrupt.",
}
#: What a cell records when its dialog opens no ask: the sidecar holds nothing, and the Inbox has nothing to answer.
NO_ASK = Outcome(opened=None, answerable_in=None, terminal_reason=None, inbox_status=None, hook="unheld",
                 after_restart=None, state=None, answered_in=None, decision=None, answer_chars=None, text_stored=False)
#: The fields each reason may change. Every other field of a changed cell is the base's.
MOVED: dict[str, set[str]] = {
    "inbox_answers_the_dialog": {"answerable_in", "inbox_status", "hook", "state", "answered_in", "decision",
                                 "answer_chars"},
    "dialog_answerable_in_the_inbox": {"answerable_in", "hook"},
    # A coordinator's cell changes whole: the base's has no ask, and the head's is its Start work twin's.
    "coordinator_dialog_opens": set(Outcome.model_fields),
    "marked_mcp_tool_stays_in_the_tab": {"answerable_in", "terminal_reason", "inbox_status", "hook", "state",
                                         "answered_in", "decision"},
    "inbox_deny_stops_the_agent": {"hook"},
}
#: Each dialog's Inbox answer and Inbox deny, as the hook sends them and the ask keeps them.
SENT: dict[tuple[Tool, Ending], InboxAnswer] = {
    ("question_single", "inbox"): InboxAnswer(sent={"behavior": "allow", "updatedInput": {
        "questions": [PARSER], "answers": {"Which parser?": "streaming"}}}, decision="streaming"),
    ("question_multi", "inbox"): InboxAnswer(sent={"behavior": "allow", "updatedInput": {
        "questions": [PARSER, PARTS], "answers": {"Which parser?": "batch", "Which parts?": "parser, fixture"}}},
        decision="batch, parser, fixture"),
    # The typed answer reaches the agent as typed, in the hook's answer only, and the ask keeps its length.
    ("question_typed", "inbox"): InboxAnswer(sent={"behavior": "allow", "updatedInput": {
        "questions": [PARSER], "answers": {"Which parser?": TYPED}}}, answer_chars=len(TYPED)),
    ("plan", "inbox"): InboxAnswer(sent={
        "behavior": "allow", "updatedInput": INPUTS["plan"][1],
        "updatedPermissions": [{"type": "setMode", "mode": "default", "destination": "session"}],
    }, decision="plan_accepted"),
    ("plan", "inbox_deny"): InboxAnswer(sent={"behavior": "deny", "message": NOTE}, decision="send_back",
                                        answer_chars=len(NOTE)),
}


@pytest.fixture(scope="module", params=TOOLS)
def head(request, tmp_path_factory) -> dict[str, Outcome]:
    """The head's outcome for each cell of one tool."""
    folder = tmp_path_factory.mktemp(f"dialog-grid-{request.param}")
    db_uri = f"sqlite:///{folder}/cowork.db"
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("COWORK_HOME", str(folder))
        patch.setenv("DATABASE_URI", db_uri)
        from cowork.common.settings.app_settings import get_app_settings

        get_app_settings.cache_clear()
        run_factory_migrations(db_uri=db_uri)
        outcomes = dialog_asks_grid.run(db_uri=db_uri, folder=folder, tools=frozenset({request.param}))
        get_app_settings.cache_clear()
    return outcomes


def _reason(cell: Cell, base: Outcome) -> str | None:
    if cell.role == "coordinator" and base.opened is None:
        return "coordinator_dialog_opens"
    if cell.tool == "mcp_empty_list" and base.opened == "permission":
        return "marked_mcp_tool_stays_in_the_tab"
    if cell.tool not in DIALOG_TOOLS:
        held = isinstance(base.hook, dict)
        return "inbox_deny_stops_the_agent" if held and cell.ending == "inbox_deny" and base.decision == "deny" else None
    if cell.version != "2.1.337":
        return None
    if cell.ending in ("inbox", "inbox_deny"):
        return "inbox_answers_the_dialog"
    return "dialog_answerable_in_the_inbox"


def _cells() -> dict[str, Cell]:
    return {cell.id: cell for cell in dialog_asks_grid.cells()}


def test_the_grid_is_the_bases_grid():
    assert set(_cells()) == set(BASE.cells)
    assert len(BASE.cells) == 888
    assert FIXTURE.stem == f"dialog_asks_base_{BASE.commit[:9]}"


def test_every_reason_names_some_cell_of_the_grid():
    """Each reason in ``EXPLAINED`` covers a cell of the grid, so with the next test each one names a changed cell."""
    assert {_reason(cell, BASE.cells[key]) for key, cell in _cells().items()} - {None} == set(EXPLAINED)


def test_every_changed_cell_names_its_reason(head):
    cells = _cells()
    changed = {key: _reason(cells[key], BASE.cells[key]) for key in head if head[key] != BASE.cells[key]}
    unexplained = sorted(key for key, reason in changed.items() if reason is None)
    assert unexplained == []
    assert set(changed.values()) == {_reason(cells[key], BASE.cells[key]) for key in head} - {None}
    if folder := os.environ.get("DIALOG_ASKS_TABLE"):
        tool = cells[next(iter(head))].tool
        Path(folder).mkdir(parents=True, exist_ok=True)
        (Path(folder) / f"{tool}.json").write_text(json.dumps({
            "base": BASE.commit, "tool": tool, "changed": len(changed), "cells": len(head),
            "by_reason": Counter(changed.values()),
            "rows": [{"cell": key, "reason": changed[key], "base": BASE.cells[key].model_dump(mode="json"),
                      "head": head[key].model_dump(mode="json")} for key in sorted(changed)],
        }, indent=1) + "\n", encoding="utf-8")


def test_each_reason_changes_what_it_says(head):
    cells = _cells()
    for key in head:
        cell, base, now = cells[key], BASE.cells[key], head[key]
        reason = _reason(cell, base) if now != base else None
        if reason is None:
            continue
        moved = MOVED[reason]
        assert now.model_dump(exclude=moved) == base.model_dump(exclude=moved), key
        if reason == "inbox_answers_the_dialog":
            assert base.answerable_in == ["tab"] and now.answerable_in == ["inbox", "tab"], key
            assert (now.inbox_status, now.state, now.answered_in) == (200, "answered", "inbox"), key
            answer = SENT[cell.tool, cell.ending]
            assert now.hook == {"hookSpecificOutput": {
                "decision": answer.sent, "hookEventName": "PermissionRequest"}}, key
            assert (now.decision, now.answer_chars) == (answer.decision, answer.answer_chars), key
        elif reason == "dialog_answerable_in_the_inbox":
            assert base.answerable_in == ["tab"] and now.answerable_in == ["inbox", "tab"], key
            assert (base.hook, now.hook) == ("unheld", "released"), key
            if cell.ending == "restart":
                assert now.after_restart == ["tab"], key
        elif reason == "coordinator_dialog_opens":
            assert base == NO_ASK, key
            # The coordinator's dialog or permission goes as one of an agent that writes no code.
            assert now == head[cell.model_copy(update={"role": "start_work"}).id], key
        elif reason == "marked_mcp_tool_stays_in_the_tab":
            assert (base.terminal_reason, now.terminal_reason) == (None, "still_asks"), key
            assert (now.answerable_in, now.hook) == (["tab"], "unheld"), key
            assert (now.state, now.answered_in, now.decision) == ("answered_in_tab", "tab", None), key
            assert now.inbox_status == (409 if cell.ending in ("inbox", "inbox_deny") else None), key


def test_what_must_stay_free(head):
    cells = _cells()
    for key in head:
        cell, now = cells[key], head[key]
        assert not now.text_stored, key
        assert not (now.inbox_status == 200 and now.state == "withdrawn"), key
        if cell.tool not in DIALOG_TOOLS and _reason(cell, BASE.cells[key]) is None:
            assert now == BASE.cells[key], key
        if cell.version != "2.1.337" and now.answerable_in is not None:
            assert now.answerable_in == ["tab"], key
        if cell.role == "coordinator":
            assert now == head[cell.model_copy(update={"role": "start_work"}).id], key
        if isinstance(now.hook, dict) and cell.tool in DIALOG_TOOLS:
            decision = now.hook["hookSpecificOutput"]["decision"]
            assert decision["behavior"] == "deny" or "updatedInput" in decision, key
