"""Fail a pull request that rewrites the factory lineage its base published, or forks it.

The factory lineage (``cowork/factory/alembic/versions``) allows sibling
revisions: two pull requests that each add a revision on the same parent merge
in either order with no edits, and a start upgrades to every head. The next
revision then names every head as its parent, a join. Revision ids and parents
never change once published, so a database that ran a branch keeps working
after the merge.

This script compares the revision files at the pull request's base with the
working tree. The base is the merge base of ``--base`` and ``HEAD``, the commit
the branch's revisions were written on, so a sibling that merged into the base
branch after this branch started doesn't count against it. It fails, with one
line per problem, when:

- a revision the base holds is gone, or names other parents (a published
  revision was rewritten or dropped);
- a head the branch adds doesn't descend from every head of the base (the
  branch forks its own base, or leaves the base's heads unjoined);
- a revision names a parent that no revision file holds, or two files hold
  one revision;
- the lineage has more than one base.

It reads each file with ``ast`` and never imports one.

    python scripts/check_factory_lineage.py --base origin/factory-m0
"""
from __future__ import annotations

import argparse
import ast
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = "cowork/factory/alembic/versions"


@dataclass(frozen=True)
class Revision:
    """One revision file's ``revision`` and ``down_revision``."""

    revision: str
    #: The parents ``down_revision`` names: none for the base, two or more for a join.
    parents: tuple[str, ...]
    path: str


class RevisionUnreadable(Exception):
    """A revision file whose ``revision`` or ``down_revision`` is not a plain literal."""


def parse_revision(*, source: str, path: str) -> Revision | None:
    """The revision ``source`` defines, or None for a file that defines no ``revision``, such as ``__init__.py``."""
    values: dict[str, ast.expr | None] = {}
    for node in ast.parse(source, filename=path).body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            values[node.target.id] = node.value
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    values[target.id] = node.value
    if "revision" not in values:
        return None
    if "down_revision" not in values:
        raise RevisionUnreadable("it names no down_revision")
    revision = _literal(node=values["revision"], name="revision")
    down_revision = _literal(node=values["down_revision"], name="down_revision")
    if not isinstance(revision, str):
        raise RevisionUnreadable("its revision is not a string")
    if down_revision is None:
        parents: tuple[str, ...] = ()
    elif isinstance(down_revision, str):
        parents = (down_revision,)
    elif isinstance(down_revision, (tuple, list)) and all(isinstance(parent, str) for parent in down_revision):
        parents = tuple(down_revision)
    else:
        raise RevisionUnreadable("its down_revision is not None, a string, or a tuple of strings")
    return Revision(revision=revision, parents=parents, path=path)


def _literal(*, node: ast.expr | None, name: str) -> object:
    if node is None:
        raise RevisionUnreadable(f"its {name} has no value")
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError) as error:
        raise RevisionUnreadable(f"its {name} is not a plain literal") from error


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True, encoding="utf-8"
    ).stdout


def _base_files(*, commit: str) -> dict[str, str]:
    """Each revision file's source at ``commit``, by its path."""
    paths = _git("ls-tree", "--name-only", commit, f"{VERSIONS}/").splitlines()
    return {path: _git("show", f"{commit}:{path}") for path in paths if path.endswith(".py")}


def _head_files() -> dict[str, str]:
    """Each revision file's source in the working tree, by its path. Alembic reads the folder's top level only."""
    folder = ROOT / VERSIONS
    return {f"{VERSIONS}/{path.name}": path.read_text(encoding="utf-8") for path in sorted(folder.glob("*.py"))}


def read_lineage(*, files: dict[str, str], side: str, problems: list[str]) -> dict[str, Revision]:
    """The revisions ``files`` define, by id. An unreadable or repeated revision adds a problem line."""
    revisions: dict[str, Revision] = {}
    for path, source in sorted(files.items()):
        try:
            found = parse_revision(source=source, path=path)
        except (SyntaxError, RevisionUnreadable) as error:
            problems.append(f"{path} ({side}): unreadable revision file: {error}")
            continue
        if found is None:
            continue
        if found.revision in revisions:
            problems.append(
                f"factory revision {found.revision} is defined twice ({side}): "
                f"{revisions[found.revision].path} and {path}"
            )
            continue
        revisions[found.revision] = found
    return revisions


def heads(*, revisions: dict[str, Revision]) -> set[str]:
    """The revisions no other revision names as a parent."""
    named = {parent for revision in revisions.values() for parent in revision.parents}
    return set(revisions) - named


def with_ancestors(*, revisions: dict[str, Revision], revision: str) -> set[str]:
    """``revision`` and every revision it descends from. A parent no file holds ends its line."""
    found: set[str] = set()
    todo = [revision]
    while todo:
        current = todo.pop()
        if current in found or current not in revisions:
            continue
        found.add(current)
        todo.extend(revisions[current].parents)
    return found


def _named(parents: tuple[str, ...]) -> str:
    if not parents:
        return "no parent"
    return ", ".join(sorted(parents))


def lineage_problems(*, base: dict[str, Revision], head: dict[str, Revision]) -> list[str]:
    """One line for each way ``head`` rewrites, drops or forks the lineage ``base`` published."""
    problems: list[str] = []
    for revision in sorted(base):
        published = base[revision]
        if revision not in head:
            problems.append(
                f"factory revision {revision} is gone: the base published it in {published.path}, so it stays"
            )
        elif set(head[revision].parents) != set(published.parents):
            problems.append(
                f"factory revision {revision} changed its down_revision from {_named(published.parents)} "
                f"to {_named(head[revision].parents)}: the base published it, so its parents stay"
            )
    for revision in sorted(head):
        for parent in head[revision].parents:
            if parent not in head:
                problems.append(f"factory revision {revision} names parent {parent}, and no revision file holds it")
    base_heads = heads(revisions=base)
    for added_head in sorted(heads(revisions=head) - set(base)):
        unjoined = base_heads - with_ancestors(revisions=head, revision=added_head)
        if unjoined:
            problems.append(
                f"factory revision {added_head} does not descend from the base's head {_named(tuple(unjoined))}: "
                "add a join that names every head as its parent "
                "(uv run alembic -c cowork/factory/alembic.ini merge heads -m ...)"
            )
    bases = sorted(revision for revision, found in head.items() if not found.parents)
    if len(bases) > 1:
        problems.append(f"the factory lineage has {len(bases)} bases ({', '.join(bases)}); it has one")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", required=True, help="the git ref the pull request merges into")
    args = parser.parse_args(argv)
    merge_base = _git("merge-base", args.base, "HEAD").strip()
    problems: list[str] = []
    base = read_lineage(files=_base_files(commit=merge_base), side="base", problems=problems)
    head = read_lineage(files=_head_files(), side="here", problems=problems)
    problems.extend(lineage_problems(base=base, head=head))
    for problem in problems:
        print(problem)
    if problems:
        return 1
    print(
        f"factory lineage: {len(base)} revisions at the base ({merge_base[:12]}), {len(head)} here, "
        f"heads {_named(tuple(heads(revisions=head)))}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
