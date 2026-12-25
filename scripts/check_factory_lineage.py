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
- the lineage has more than one base;
- a revision the branch adds and a revision that no ancestry orders against
  it, at the base branch's tip or here, both rewrite one factory table. A store
  applies siblings in either order: siblings may each add columns, indexes or
  tables, but only one may rewrite a table, such as an ``alter_column``, a
  batch, or SQL text.

It reads each file with ``ast`` and never imports one.

    python scripts/check_factory_lineage.py --base origin/factory-m0
"""
from __future__ import annotations

import argparse
import ast
import itertools
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = "cowork/factory/alembic/versions"
MODELS = "cowork/factory/models.py"
TABLE_NAME = re.compile(r'__tablename__\s*(?::\s*[^=]+)?=\s*["\']([A-Za-z0-9_]+)["\']')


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


def _exists(commit: str, path: str) -> bool:
    return subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", f"{commit}:{path}"], capture_output=True).returncode == 0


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


def table_names(*, models: str) -> set[str]:
    """The ``__tablename__`` of each factory model in ``models``, the source of the factory's models file."""
    return set(TABLE_NAME.findall(models))


#: Operations that only add: siblings that add to one table commute, so they
#: may share it. Every other operation, and SQL text, rewrites the table.
ADDITIVE_OPERATIONS = frozenset({"add_column", "create_index", "create_table"})


def _strings(node: ast.AST, *, skip: set[int]) -> str:
    return "\n".join(
        child.value
        for child in ast.walk(node)
        if isinstance(child, ast.Constant) and isinstance(child.value, str) and id(child) not in skip
    )


def _named_tables(text: str, tables: set[str]) -> set[str]:
    return {table for table in tables if re.search(rf"(?<![A-Za-z0-9_]){re.escape(table)}(?![A-Za-z0-9_])", text)}


def tables_rewritten(*, source: str, tables: set[str]) -> set[str]:
    """The names in ``tables`` that ``source`` rewrites: named as a whole word
    by a string outside an ``add_column``, ``create_index`` or ``create_table``
    call, such as ``op.alter_column("asks", ...)``, a batch, or ``UPDATE asks
    SET``. Docstrings and ``downgrade()`` don't count."""
    tree = ast.parse(source)
    skip = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }
    for node in ast.walk(tree):
        # A store applies siblings' upgrades; a downgrade runs only on a store
        # going back, which a start never does.
        if isinstance(node, ast.FunctionDef) and node.name == "downgrade":
            skip |= {id(child) for child in ast.walk(node)}
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ADDITIVE_OPERATIONS
        ):
            skip |= {id(child) for child in ast.walk(node)}
    return _named_tables(_strings(tree, skip=skip), tables)


def sibling_problems(
    *, lineage: dict[str, Revision], sources: dict[str, str], added: set[str], tables: set[str]
) -> list[str]:
    """One line for each revision in ``added`` and revision of ``lineage`` that
    no ancestry orders against it, when both rewrite one of ``tables``.
    ``sources`` holds each revision's file source by its id."""
    ancestors = {revision: with_ancestors(revisions=lineage, revision=revision) for revision in lineage}
    touched = {
        revision: tables_rewritten(source=sources[revision], tables=tables) for revision in lineage if revision in sources
    }
    problems: list[str] = []
    for first, second in itertools.combinations(sorted(lineage), 2):
        if first not in added and second not in added:
            continue
        if first in ancestors[second] or second in ancestors[first]:
            continue
        shared = touched.get(first, set()) & touched.get(second, set())
        if shared:
            mine, theirs = (first, second) if first in added else (second, first)
            problems.append(
                f"factory revisions {mine} and {theirs} are siblings, and both rewrite {', '.join(sorted(shared))}: "
                f"a store applies siblings in either order. Point {mine}'s down_revision at {theirs} "
                "(a database that ran this branch then needs a fresh factory database)"
            )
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
    # The base branch's tip can hold siblings that merged after this branch
    # started: read them with the branch's own revisions, by id.
    tip_files = _base_files(commit=args.base)
    tip = read_lineage(files=tip_files, side="base tip", problems=[])
    head_files = _head_files()
    sources = {found.revision: tip_files[found.path] for found in tip.values()}
    sources.update({found.revision: head_files[found.path] for found in head.values()})
    tables = table_names(models=_git("show", f"{args.base}:{MODELS}") if _exists(args.base, MODELS) else "")
    if (ROOT / MODELS).is_file():
        tables |= table_names(models=(ROOT / MODELS).read_text(encoding="utf-8"))
    problems.extend(
        sibling_problems(lineage={**tip, **head}, sources=sources, added=set(head) - set(base), tables=tables)
    )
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
