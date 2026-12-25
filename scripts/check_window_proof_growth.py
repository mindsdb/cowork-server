"""Fail a pull request that adds more window-proof routes than one change should.

``tests/test_window_proof_pin.py`` pins every route that asks for the window
proof in ``WINDOW_PROOF_REASONS``, one written reason per route, and its tests
hold the pin equal to the routes in both directions. So the pin's size is the
number of proof routes. This script compares that size at the commit the
branch started from (the merge base of ``--base`` and ``HEAD``) with the size
in the working tree, and fails when one change adds more
than ``MAX_ADDED_PER_CHANGE`` routes: a tripwire for a bulk change, such as a
router-wide dependency that puts the proof on every route under it.

A limit per change, measured against the base, is a line that no ordinary
pull request edits, so two pull requests that each add a route never touch
the same line. A change that does need more raises the limit in its own diff
and says why.

    python scripts/check_window_proof_growth.py --base origin/factory-m0
"""
from __future__ import annotations

import argparse
import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIN = "tests/test_window_proof_pin.py"
PIN_NAME = "WINDOW_PROOF_REASONS"
#: The most window-proof routes one change may add. The largest single change
#: so far added six (a note's review, confirm and acknowledge routes).
MAX_ADDED_PER_CHANGE = 10


class PinUnreadable(Exception):
    """The pin file holds no plain dict literal named ``WINDOW_PROOF_REASONS``."""


def count_pinned_routes(source: str) -> int:
    """How many routes the pin names, read from the file's source without importing it."""
    for node in ast.parse(source).body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target, value = node.target.id, node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target, value = node.targets[0].id, node.value
        else:
            continue
        if target != PIN_NAME:
            continue
        if not isinstance(value, ast.Dict) or any(key is None for key in value.keys):
            raise PinUnreadable(f"{PIN_NAME} is not a plain dict literal, so its routes can't be counted")
        return len(value.keys)
    raise PinUnreadable(f"{PIN} defines no {PIN_NAME}")


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True).stdout


def _base_source(*, base: str) -> str:
    """The pin as it stood where this branch started, so a route another pull
    request added to the base since then doesn't count against this one."""
    merge_base = _git("merge-base", base, "HEAD").strip()
    return _git("show", f"{merge_base}:{PIN}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", required=True, help="the git ref of the pull request's base, such as origin/factory-m0")
    args = parser.parse_args(argv)
    before = count_pinned_routes(_base_source(base=args.base))
    after = count_pinned_routes((ROOT / PIN).read_text(encoding="utf-8"))
    added = after - before
    print(f"window-proof routes: {before} at {args.base}, {after} here ({added:+d})")
    if added > MAX_ADDED_PER_CHANGE:
        print(
            f"This change adds {added} window-proof routes, more than the {MAX_ADDED_PER_CHANGE} one change "
            "may add. If that is right, raise MAX_ADDED_PER_CHANGE in scripts/check_window_proof_growth.py "
            "in this change and say why in its pull request."
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
