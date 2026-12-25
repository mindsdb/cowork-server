"""Write the Factory's PostgreSQL baseline revision from the models, or check it.

The baseline (``cowork/factory/alembic_pg/versions/<revision>_postgres_baseline.py``)
holds every statement ``cowork.factory.postgres_lineage.baseline_statements``
gives, as text, so the revision never changes when the models do. Its revision
id is a hash of those statements. Until dev, staging or production first runs
the lineage, a change to the Factory's models runs this script, which writes the
baseline under its new id and removes the old file (FACTORY.md). After that
``postgres_lineage.FROZEN_BASELINE`` names the baseline, and this script only
checks that nobody changed it.

    uv run python scripts/generate_factory_postgres_baseline.py          # write it
    uv run python scripts/generate_factory_postgres_baseline.py --check  # exit 1 when it is stale
"""

from __future__ import annotations

import argparse
import runpy
import sys

from pathlib import Path

from cowork.factory.postgres_lineage import (
    FACTORY_POSTGRES_SCRIPT_LOCATION, FROZEN_BASELINE, baseline_revision, baseline_statements,
)

VERSIONS = FACTORY_POSTGRES_SCRIPT_LOCATION / "versions"

_TEMPLATE = '''"""The Factory's PostgreSQL baseline: the schema the SQLite lineage reaches at its head.

Written by scripts/generate_factory_postgres_baseline.py from
cowork.factory.postgres_lineage.baseline_statements; edit the models or that
module and run the script, never this file.
"""

from alembic import op

revision = {revision!r}
down_revision = None
branch_labels = None
depends_on = None

STATEMENTS = (
{statements}
)


def upgrade() -> None:
    for statement in STATEMENTS:
        op.execute(statement)


def downgrade() -> None:
    raise NotImplementedError("the factory's PostgreSQL baseline has no downgrade")
'''


def render() -> tuple[Path, str]:
    """The baseline's path and its text."""
    statements = baseline_statements()
    revision = baseline_revision(statements)
    body = "\n".join(f"    {statement!r}," for statement in statements)
    return VERSIONS / f"{revision}_postgres_baseline.py", _TEMPLATE.format(revision=revision, statements=body)


def _revision_files() -> list[Path]:
    return sorted(path for path in VERSIONS.glob("*.py") if path.name != "__init__.py")


def _frozen_problem(*, frozen: str, check: bool) -> str | None:
    """Why the baseline ``frozen`` can't stay as it is, or None: a run that would write it again, or a file that
    no longer holds the statements its id names."""
    if not check:
        return (
            f"The Factory's PostgreSQL baseline is frozen at {frozen}, since a shared environment runs it. "
            "Write a PostgreSQL revision for this change in cowork/factory/alembic_pg/versions (FACTORY.md)."
        )
    path = VERSIONS / f"{frozen}_postgres_baseline.py"
    if not path.is_file() or baseline_revision(list(runpy.run_path(str(path))["STATEMENTS"])) != frozen:
        return f"The Factory's PostgreSQL baseline is frozen at {frozen}, and its file changed: restore {path.name}."
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="exit 1 when the file differs from the models")
    args = parser.parse_args()
    if FROZEN_BASELINE is not None:
        problem = _frozen_problem(frozen=FROZEN_BASELINE, check=args.check)
        if problem is not None:
            print(problem, file=sys.stderr)
        return 0 if problem is None else 1
    path, rendered = render()
    files = _revision_files()
    if args.check:
        if files != [path] or path.read_text(encoding="utf-8") != rendered:
            print(
                "The Factory's PostgreSQL baseline is stale: run uv run python scripts/generate_factory_postgres_baseline.py",
                file=sys.stderr,
            )
            return 1
        return 0
    for stale in files:
        if stale != path:
            stale.unlink()
    path.write_text(rendered, encoding="utf-8", newline="\n")
    print(f"wrote {path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
