"""scripts/check_factory_lineage.py against a throwaway repository: a branch may
add siblings on its base's head and joins of its base's heads, and nothing that
rewrites, drops or forks the lineage its base published."""

from __future__ import annotations

import subprocess

import pytest

from scripts import check_factory_lineage as check

JOIN_HINT = "add a join that names every head as its parent (uv run alembic -c cowork/factory/alembic.ini merge heads -m ...)"


def _git(root, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


#: A commit's author, and no signing, whatever the runner's own git config says.
IDENTITY = ("-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false")


def _commit(root, message: str) -> None:
    _git(root, "add", "-A")
    _git(root, *IDENTITY, "commit", "-q", "-m", message)


def _path(revision: str) -> str:
    return f"{check.VERSIONS}/{revision}_revision.py"


def _write(root, revision: str, *parents: str, upgrade: str = "pass") -> None:
    """Write a revision file as ``alembic revision`` does: one parent as a string, several as a tuple."""
    down_revision = None if not parents else parents[0] if len(parents) == 1 else parents
    (root / _path(revision)).write_text(
        f'"""{revision} alters asks"""\nfrom alembic import op\n\nrevision = {revision!r}\ndown_revision = {down_revision!r}\n'
        f"branch_labels = None\ndepends_on = None\n\n\ndef upgrade() -> None:\n    {upgrade}\n",
        encoding="utf-8",
    )


def _on_base(root, message: str, *revisions: tuple[str, ...]) -> None:
    """Commit ``revisions`` (each an id and its parents) on the base branch, then come back to the branch."""
    _git(root, "checkout", "-q", "base")
    for revision, *parents in revisions:
        _write(root, revision, *parents)
    _commit(root, message)
    _git(root, "checkout", "-q", "branch")


def _run(capsys) -> tuple[int, list[str]]:
    code = check.main(["--base", "base"])
    return code, capsys.readouterr().out.splitlines()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A repository whose ``base`` branch holds the chain r1, r2, r3, checked out on ``branch``."""
    (tmp_path / check.VERSIONS).mkdir(parents=True)
    (tmp_path / check.VERSIONS / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / check.MODELS).write_text(
        'class Ask:\n    __tablename__ = "asks"\n\n\nclass Mail:\n    __tablename__: str = "factory_mail"\n',
        encoding="utf-8",
    )
    _write(tmp_path, "r1")
    _write(tmp_path, "r2", "r1")
    _write(tmp_path, "r3", "r2")
    _git(tmp_path, "init", "-q", "-b", "base")
    _commit(tmp_path, "base")
    _git(tmp_path, "checkout", "-q", "-b", "branch")
    monkeypatch.setattr(check, "ROOT", tmp_path)
    return tmp_path


def test_a_revision_on_the_base_head_passes(repo, capsys):
    _write(repo, "a1", "r3")

    code, lines = _run(capsys)

    assert code == 0
    assert lines[-1].startswith("factory lineage: 3 revisions at the base (")
    assert lines[-1].endswith("), 4 here, heads a1")


def test_two_siblings_on_the_base_head_pass(repo, capsys):
    _write(repo, "s1", "r3")
    _write(repo, "s2", "r3")

    code, lines = _run(capsys)

    assert code == 0
    assert lines[-1].endswith("heads s1, s2")


def test_a_sibling_that_merged_into_the_base_first_does_not_count_against_the_branch(repo, capsys):
    """The other pull request merged while this one was open: the base branch
    holds a sibling this branch never saw, and the branch still passes."""
    _write(repo, "s2", "r3")
    _commit(repo, "the branch's sibling")
    _on_base(repo, "the other sibling merges", ("s1", "r3"))

    code, _ = _run(capsys)

    assert code == 0


def test_a_join_of_the_base_heads_passes(repo, capsys):
    _on_base(repo, "both siblings merged", ("s1", "r3"), ("s2", "r3"))
    _git(repo, "merge", "-q", "--ff-only", "base")
    _write(repo, "j1", "s1", "s2")

    code, lines = _run(capsys)

    assert code == 0
    assert lines[-1].endswith("heads j1")


def test_a_branch_that_merged_the_base_in_after_a_sibling_landed_passes_once_it_adds_a_join(repo, capsys):
    """Merging the base in moves the merge base past the other sibling, so the
    branch's own sibling no longer descends from every head of its base, and a
    join that names both clears it without editing either sibling."""
    _write(repo, "s2", "r3")
    _commit(repo, "the branch's sibling")
    _on_base(repo, "the other sibling merges", ("s1", "r3"))
    _git(repo, *IDENTITY, "merge", "-q", "--no-edit", "base")

    code, lines = _run(capsys)

    assert (code, lines) == (1, [f"factory revision s2 does not descend from the base's head s1: {JOIN_HINT}"])

    _write(repo, "j1", "s1", "s2")

    code, _ = _run(capsys)

    assert code == 0


def test_a_dropped_published_revision_fails(repo, capsys):
    (repo / _path("r3")).unlink()

    code, lines = _run(capsys)

    assert (code, lines) == (1, [f"factory revision r3 is gone: the base published it in {_path('r3')}, so it stays"])


def test_a_published_revision_with_other_parents_fails(repo, capsys):
    _write(repo, "r3", "r1")

    code, lines = _run(capsys)

    assert (code, lines) == (1, [
        "factory revision r3 changed its down_revision from r2 to r1: the base published it, so its parents stay",
    ])


def test_a_revision_off_an_older_revision_forks_the_base_and_fails(repo, capsys):
    _write(repo, "f1", "r2")

    code, lines = _run(capsys)

    assert (code, lines) == (1, [f"factory revision f1 does not descend from the base's head r3: {JOIN_HINT}"])


def test_a_revision_on_one_of_two_base_heads_leaves_the_other_unjoined_and_fails(repo, capsys):
    _on_base(repo, "both siblings merged", ("s1", "r3"), ("s2", "r3"))
    _git(repo, "merge", "-q", "--ff-only", "base")
    _write(repo, "c1", "s1")

    code, lines = _run(capsys)

    assert (code, lines) == (1, [f"factory revision c1 does not descend from the base's head s2: {JOIN_HINT}"])


def test_a_second_base_fails(repo, capsys):
    _write(repo, "x1")

    code, lines = _run(capsys)

    assert code == 1
    assert lines == [
        f"factory revision x1 does not descend from the base's head r3: {JOIN_HINT}",
        "the factory lineage has 2 bases (r1, x1); it has one",
    ]


def test_a_parent_no_file_holds_fails(repo, capsys):
    _write(repo, "a1", "r3", "missing")

    code, lines = _run(capsys)

    assert (code, lines) == (1, ["factory revision a1 names parent missing, and no revision file holds it"])


def test_a_revision_defined_twice_fails(repo, capsys):
    _write(repo, "a1", "r3")
    (repo / f"{check.VERSIONS}/a1_again.py").write_text("revision = 'a1'\ndown_revision = 'r3'\n", encoding="utf-8")

    code, lines = _run(capsys)

    assert (code, lines) == (1, [
        f"factory revision a1 is defined twice (here): {check.VERSIONS}/a1_again.py and {_path('a1')}",
    ])


def test_a_revision_file_that_is_not_plain_literals_fails(repo, capsys):
    (repo / f"{check.VERSIONS}/a1_computed.py").write_text(
        "PARENT = 'r3'\nrevision = 'a1'\ndown_revision = PARENT\n", encoding="utf-8",
    )

    code, lines = _run(capsys)

    assert (code, lines) == (1, [
        f"{check.VERSIONS}/a1_computed.py (here): unreadable revision file: its down_revision is not a plain literal",
    ])


@pytest.mark.parametrize(("source", "expected"), [
    ("revision = 'a'\ndown_revision = None\n", ("a", ())),
    ("revision = 'b'\ndown_revision = 'a'\n", ("b", ("a",))),
    ("revision = 'j'\ndown_revision = ('a', 'b')\n", ("j", ("a", "b"))),
    ("revision = 'j'\ndown_revision = ['a', 'b']\n", ("j", ("a", "b"))),
    (
        "from typing import Sequence, Union\n"
        "revision: str = 'b'\ndown_revision: Union[str, Sequence[str], None] = 'a'\n",
        ("b", ("a",)),
    ),
])
def test_each_form_alembic_writes_is_read(source, expected):
    found = check.parse_revision(source=source, path="versions/x.py")

    assert (found.revision, found.parents) == expected


def test_a_file_that_defines_no_revision_is_skipped():
    assert check.parse_revision(source="", path="versions/__init__.py") is None


ADD_TO_ASKS = 'op.add_column("asks", sa.Column("note", sa.Text()))'
BACKFILL_ASKS = 'op.execute("UPDATE asks SET state = \'open\'")'


def test_siblings_that_only_add_to_one_table_pass(repo, capsys):
    """One adds a column and backfills it, the other adds a column: either order leaves the same rows."""
    _git(repo, "checkout", "-q", "base")
    _write(repo, "s1", "r3", upgrade=f"{ADD_TO_ASKS}; {BACKFILL_ASKS}")
    _commit(repo, "the other sibling merges")
    _git(repo, "checkout", "-q", "branch")
    _write(repo, "s2", "r3", upgrade='op.add_column("asks", sa.Column("other", sa.Text()))')

    code, _ = _run(capsys)

    assert code == 0


def test_a_sibling_on_the_base_tip_that_rewrites_the_same_table_fails(repo, capsys):
    """The other pull request merged first and rewrote the same table: a store
    would apply the two in either order, so the branch must order them."""
    _git(repo, "checkout", "-q", "base")
    _write(repo, "s1", "r3", upgrade=BACKFILL_ASKS)
    _commit(repo, "the other sibling merges")
    _git(repo, "checkout", "-q", "branch")
    _write(repo, "s2", "r3", upgrade='op.alter_column("asks", "state", nullable=False)')

    code, lines = _run(capsys)

    assert code == 1
    assert lines == [
        "factory revisions s2 and s1 are siblings, and both rewrite asks: a store applies siblings in either order. "
        "Point s2's down_revision at s1 (a database that ran this branch then needs a fresh factory database)"
    ]


def test_a_sibling_ordered_after_the_other_passes(repo, capsys):
    _on_base(repo, "the other sibling merges", ("s1", "r3"))
    _git(repo, "merge", "-q", "--ff-only", "base")
    _write(repo, "s2", "s1", upgrade=BACKFILL_ASKS)

    code, _ = _run(capsys)

    assert code == 0


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ('op.create_index("ix_asks_queue", "asks", ["state"])', set()),
        ('op.add_column("asks", sa.Column("x", sa.Text()))', set()),
        ('op.alter_column("asks", "state", nullable=False)', {"asks"}),
        ('with op.batch_alter_table("asks") as batch:\n    batch.add_column(sa.Column("x", sa.Text()))', {"asks"}),
        ('"""Rewrites asks and factory_mail."""\nop.drop_table("factory_mail")', {"factory_mail"}),
        ('op.execute(f"DELETE FROM asks WHERE id = {1}")', {"asks"}),
        ('op.execute("UPDATE ix_asks_queue_x SET a = 1")', set()),
        ('def upgrade():\n    op.add_column("asks", sa.Column("x", sa.Text()))\n\n\ndef downgrade():\n    op.drop_column("asks", "x")', set()),
    ],
)
def test_the_tables_a_revision_rewrites_are_the_names_outside_its_additions(source, expected):
    assert check.tables_rewritten(source=source, tables={"asks", "factory_mail"}) == expected
