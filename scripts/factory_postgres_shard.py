"""Print the test files of one shard of the Factory's PostgreSQL run, on one line.

The ``factory-postgres`` shards (.github/workflows/tests-services.yml) split
``tests/factory/postgres_selection.txt`` by the seconds the broad shards recorded
for each file (``scripts/test_shard_plan.json``). A file with no recorded time
weighs the median of those that have one.

    uv run python -m scripts.factory_postgres_shard --number 1 --shards 3
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

from scripts.test_shards import balanced, read_plan

SELECTION = Path("tests/factory/postgres_selection.txt")


def selected_files() -> list[str]:
    """The files the selection names, without its comments."""
    lines = (line.strip() for line in SELECTION.read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def shard_files(*, number: int, shards: int) -> list[str]:
    """The files of shard ``number``, counted from 1, of ``shards``."""
    if not 1 <= number <= shards:
        raise ValueError(f"shard {number} is not one of {shards}")
    files = selected_files()
    seconds = read_plan().seconds
    recorded = [seconds[name] for name in files if name in seconds]
    typical = statistics.median(recorded) if recorded else 1.0
    weights = {name: seconds.get(name, typical) for name in files}
    return balanced(weights=weights, cases=dict.fromkeys(files, 1), shards=shards)[number - 1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--number", type=int, required=True, help="the shard to print, counted from 1")
    parser.add_argument("--shards", type=int, required=True, help="how many shards share the selection")
    args = parser.parse_args()
    print(" ".join(shard_files(number=args.number, shards=args.shards)))


if __name__ == "__main__":
    main()
