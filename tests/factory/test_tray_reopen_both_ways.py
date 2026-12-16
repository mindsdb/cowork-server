"""A tray send to an ended writer, both ways: what each recipient's send answered at the base, beside the head.

The base column is ``FIXTURE``: ``both_ways_tray_reopen.routing_grid`` run at that commit, end to end through a
store. The head column runs the same grid on this checkout. The head must take a send to every harness's Ended
writer as ``proposed``, with its notes out of the tray, and must answer every other recipient exactly as the base
did: an idle, working, needs-you, stopped or Failed writer, an Ended row whose terminal still runs, and each
harness's coordinator. Every changed cell names its reason in ``EXPLAINED``, and every reason there names a changed
cell. TRAY_ROUTING_TABLE=<file> writes every cell for the pull request's table.
"""

import json
import os
from pathlib import Path

from tests.factory.both_ways_tray_reopen import code, routing_grid  # noqa: F401 - the grid's engine fixture

FIXTURE = Path(__file__).parent / "fixtures" / "tray_reopen_both_ways_2b054ef4f.json"

_ENDED = ("The send to an Ended writer waits, Proposed, on the user's go to reopen it, with its notes out of the "
          "tray, instead of returning them with tab_gone.")
EXPLAINED = {f"writer-{harness}-ended": _ENDED for harness in ("claude_code", "codex_tab", "codex_engine", "anton")}


def test_only_a_send_to_an_ended_writer_changes(factory_home, library_api, handoff_held, code):  # noqa: F811
    base = {cell["cell"]: cell for cell in json.loads(FIXTURE.read_text())["cells"]}
    head = {cell["cell"]: cell for cell in routing_grid(db_uri=factory_home.db_uri, client=library_api, code=code)}
    assert head.keys() == base.keys()
    changed = {cell for cell in head if head[cell] != base[cell]}
    assert changed == set(EXPLAINED)
    for cell in changed:
        assert (base[cell]["delivered"], base[cell]["reason"], base[cell]["notes_left_tray"]) == ("held", "tab_gone", False)
        assert (head[cell]["delivered"], head[cell]["reason"], head[cell]["notes_left_tray"]) == ("proposed", None, True)
    if table := os.environ.get("TRAY_ROUTING_TABLE"):
        rows = ["| Cell | Base | Head | Why |", "| -- | -- | -- | -- |"]
        rows += [f"| {cell} | {_shown(base[cell])} | {_shown(head[cell])} | {EXPLAINED.get(cell, 'unchanged')} |"
                 for cell in head]
        Path(table).write_text("\n".join(rows) + "\n")


def _shown(result: dict) -> str:
    """A cell's answer as the table shows it: the refusal, or what was delivered and why."""
    return result["refusal"] or result["delivered"] + (f" ({result['reason']})" if result["reason"] else "")
