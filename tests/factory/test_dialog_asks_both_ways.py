"""Claude Code's question and plan dialogs both ways: what each cell of ``dialog_asks_grid`` did at the base, beside
what the head does.

The base column comes from ``FIXTURE``: ``dialog_asks_grid.py`` run at that commit through its own store, hook
adapter and broker. The head column runs the same grid through this checkout. A cell crosses the tool (a single,
multi-select or typed question, a plan, and a Bash permission), the agent's role (two writers, an agent that writes
no code, and the coordinator), the Claude Code release, whether the permission notification came first, and the
ending: an Inbox answer, an Inbox deny, an answer in the tab, the turn's Stop, and a sidecar restart.

Must catch: on 2.1.337 a question or a plan is answered from the Inbox, its answer reaches the hook, and the ask
closes as answered. Must stay free: every permission cell is exactly the base's, an older release keeps every
dialog in the tab, the coordinator's permission opens no ask, no allow goes out without ``updatedInput``, no text
lands in an ``ask.*`` event, and no sent answer closes as withdrawn. Every changed cell names its reason in
``EXPLAINED``, and every reason there names a changed cell. DIALOG_ASKS_TABLE=<file> writes every changed cell
for the pull request's table.
"""

import json
import os
from collections import Counter
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict

from cowork.factory.lineage import run_factory_migrations
from tests.factory import dialog_asks_grid
from tests.factory.dialog_asks_grid import NOTE, TYPED, Cell, Outcome

FIXTURE = Path(__file__).parent / "fixtures" / "dialog_asks_base_ba8c64d2a.json"


class BaseRun(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    commit: str
    generated_by: str
    cells: dict[str, Outcome]


BASE = BaseRun.model_validate_json(FIXTURE.read_text(encoding="utf-8"))
EXPLAINED = {
    "inbox_answers_the_dialog": "On 2.1.337 the Inbox answers a question or a plan, the hook sends it, and the ask "
                                "closes as answered in the Inbox.",
    "dialog_answerable_in_the_inbox": "On 2.1.337 a question or a plan opens answerable in the Inbox too, and a "
                                      "restart turns it tab-only; its ending is the base's.",
    "coordinator_dialog_opens": "The coordinator's own question or plan opens an ask, which the base dropped.",
}


@pytest.fixture(scope="module")
def head(tmp_path_factory) -> dict[str, Outcome]:
    folder = tmp_path_factory.mktemp("dialog-grid")
    db_uri = f"sqlite:///{folder}/cowork.db"
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("COWORK_HOME", str(folder))
        patch.setenv("DATABASE_URI", db_uri)
        from cowork.common.settings.app_settings import get_app_settings

        get_app_settings.cache_clear()
        run_factory_migrations(db_uri=db_uri)
        outcomes = dialog_asks_grid.run(db_uri=db_uri, folder=folder)
        get_app_settings.cache_clear()
    return outcomes


def _reason(cell: Cell, base: Outcome) -> str | None:
    if cell.tool == "bash":
        return None
    if cell.role == "coordinator" and base.opened is None:
        return "coordinator_dialog_opens"
    if cell.version != "2.1.337":
        return None
    if cell.ending in ("inbox", "inbox_deny"):
        return "inbox_answers_the_dialog"
    return "dialog_answerable_in_the_inbox"


def _cells() -> dict[str, Cell]:
    return {cell.id: cell for cell in dialog_asks_grid.cells()}


def test_the_grid_is_the_bases_grid():
    assert set(_cells()) == set(BASE.cells)
    assert len(BASE.cells) == 528


def test_every_changed_cell_names_its_reason(head):
    cells = _cells()
    changed = {key: _reason(cells[key], BASE.cells[key]) for key in cells if head[key] != BASE.cells[key]}
    unexplained = sorted(key for key, reason in changed.items() if reason is None)
    assert unexplained == []
    assert set(changed.values()) == set(EXPLAINED)
    if table := os.environ.get("DIALOG_ASKS_TABLE"):
        Path(table).write_text(json.dumps({
            "base": BASE.commit, "changed": len(changed), "cells": len(cells),
            "by_reason": Counter(changed.values()),
            "rows": [{"cell": key, "reason": changed[key], "base": BASE.cells[key].model_dump(mode="json"),
                      "head": head[key].model_dump(mode="json")} for key in sorted(changed)],
        }, indent=1) + "\n", encoding="utf-8")


def test_each_reason_changes_what_it_says(head):
    for key, cell in _cells().items():
        base, now = BASE.cells[key], head[key]
        reason = _reason(cell, base) if now != base else None
        if reason == "inbox_answers_the_dialog" or (reason == "coordinator_dialog_opens" and cell.version == "2.1.337"
                                                    and cell.ending in ("inbox", "inbox_deny")):
            assert (now.inbox_status, now.state, now.answered_in) == (200, "answered", "inbox"), key
            decision = now.hook["hookSpecificOutput"]["decision"]
            if decision["behavior"] == "allow":
                assert "updatedInput" in decision, key
            if cell.tool == "plan":
                assert decision == ({"behavior": "deny", "message": NOTE} if cell.ending == "inbox_deny" else {
                    "behavior": "allow", "updatedInput": dialog_asks_grid.INPUTS["plan"][1],
                    "updatedPermissions": [{"type": "setMode", "mode": "default", "destination": "session"}],
                }), key
        elif reason == "dialog_answerable_in_the_inbox":
            assert base.answerable_in == ["tab"] and now.answerable_in == ["inbox", "tab"], key
            assert (now.state, now.answered_in) == (base.state, base.answered_in), key
            if cell.ending == "restart":
                assert now.after_restart == ["tab"], key
        elif reason == "coordinator_dialog_opens":
            assert now.opened == ("plan_review" if cell.tool == "plan" else "question"), key
            assert now.answerable_in == (["inbox", "tab"] if cell.version == "2.1.337" else ["tab"]), key


def test_what_must_stay_free(head):
    for key, cell in _cells().items():
        now = head[key]
        assert not now.text_in_events, key
        assert not (now.inbox_status == 200 and now.state == "withdrawn"), key
        if cell.tool == "bash":
            assert now == BASE.cells[key], key
        if cell.version != "2.1.337" and now.answerable_in is not None:
            assert now.answerable_in == ["tab"], key
        if cell.role == "coordinator" and cell.tool == "bash":
            assert now.opened is None, key
        if isinstance(now.hook, dict) and cell.tool != "bash":
            decision = now.hook["hookSpecificOutput"]["decision"]
            assert decision["behavior"] == "deny" or "updatedInput" in decision, key
    # The typed answer reached the agent as typed, in the hook's answer only.
    typed = head["question_typed-build-2.1.337-no_notice-inbox"]
    assert typed.hook["hookSpecificOutput"]["decision"]["updatedInput"]["answers"] == {"Which parser?": TYPED}
    assert (typed.decision, typed.answer_chars) == (None, 31)
