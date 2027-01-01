"""Send and Retry to an ended writer, both ways.

Each route runs at the head against the same recipients as at the merge base. The four Ended writers and a stopped Anton chat change. For either route, their notes now wait outside the tray on the user's go. TRAY_ROUTING_TABLE=<file>
writes every cell for the pull request's table.
"""

import os
from pathlib import Path

from tests.factory.both_ways_tray_reopen import (  # noqa: F401 - code is the engine fixture
    Cell,
    Grid,
    cells,
    code,
    retry_grid,
    routing_grid,
)

BASE_COMMIT = "3b51a4cf4e9c109c092bce315e7827826525f1c0"
FIXTURE = Path(__file__).parent / "fixtures" / "tray_reopen_both_ways_3b51a4cf4.json"
BASE = Grid.model_validate_json(FIXTURE.read_text(encoding="utf-8"))

# The same writers change for Send and for Retry.
EXPLAINED = {
    f"writer-{harness}-ended": "The notes wait outside the tray for the user's go to reopen the Ended writer."
    for harness in ("claude_code", "codex_tab", "codex_engine", "anton")
}
EXPLAINED["writer-anton-stopped"] = "The note stays in the tray until the user resumes the stopped chat."


def test_the_fixture_is_the_merge_bases_own_run():
    assert BASE.commit == BASE_COMMIT
    assert BASE.commit.startswith(FIXTURE.stem.rsplit("_", 1)[-1])
    expected = [name for name, *_ in cells()]
    assert len(set(expected)) == len(expected)
    assert [cell.cell for cell in BASE.send] == expected
    assert [cell.cell for cell in BASE.retry] == expected


def test_send_and_retry_require_approval_for_ended_and_stopped_writers(factory_home, library_api, handoff_held, code):  # noqa: F811
    rows = ["| Route | Cell | Base | Head | Why |", "| -- | -- | -- | -- | -- |"]
    for route, captured, run in (("Send", BASE.send, routing_grid), ("Retry", BASE.retry, retry_grid)):
        base = {cell.cell: cell for cell in captured}
        actual = run(db_uri=factory_home.db_uri, client=library_api, code=code)
        head = {cell.cell: cell for cell in actual}
        assert len(head) == len(actual)
        assert head.keys() == base.keys(), route
        changed = {name for name in head if head[name] != base[name]}
        assert changed == set(EXPLAINED), route
        for name in changed:
            if name == "writer-anton-stopped":
                assert head[name] == Cell(cell=name, status=200, delivered="held", reason="stopped", refusal=None,
                                          notes_left_tray=False), route
                continue
            assert base[name] == Cell(cell=name, status=200, delivered="held", reason="tab_gone", refusal=None,
                                      notes_left_tray=False), route
            assert head[name] == Cell(cell=name, status=200, delivered="proposed", reason=None, refusal=None,
                                      notes_left_tray=True), route
        for name in head:
            why = EXPLAINED.get(name, "unchanged")
            rows.append(f"| {route} | {name} | {_shown(base[name])} | {_shown(head[name])} | {why} |")
    if table := os.environ.get("TRAY_ROUTING_TABLE"):
        Path(table).write_text("\n".join(rows) + "\n", encoding="utf-8")


def _shown(result: Cell) -> str:
    """A cell's refusal, or what was delivered and why."""
    if result.refusal is not None:
        return result.refusal
    assert result.delivered is not None
    return result.delivered + (f" ({result.reason})" if result.reason else "")
