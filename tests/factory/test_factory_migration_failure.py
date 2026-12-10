"""A factory revision that raises halfway, or leaves a row ``PRAGMA
foreign_key_check`` returns, changes nothing, and the exit message names the
revision."""

from __future__ import annotations

import pytest

from cowork.app_secret import SERVER_REFUSAL_PREFIX
from cowork.dev_setup import run_dev_setup
from cowork.factory.lineage import FactoryMigrationFailed

# These tests run the factory lineage from a first start.
pytestmark = pytest.mark.usefixtures("empty_factory_database")

BASE_REVISION = "f1f33d061ffb"
GOOD = "2c3d4e5f6a7b"
BROKEN = "3d4e5f6a7b8c"

# A revision that applies, so the failing one is not the first pending.
GOOD_UPGRADE = 'op.create_table("factory_first", sa.Column("id", sa.Integer(), primary_key=True))'

RAISES_HALFWAY = """
op.create_table("factory_second", sa.Column("id", sa.Integer(), primary_key=True))
op.execute("INSERT INTO factory_second (id) VALUES (1)")
op.execute("UPDATE factory_lineage_commits SET \\"commit\\" = 'overwritten'")
raise ValueError("secret row value 4242")
"""

LEAVES_AN_ORPHAN = """
op.create_table(
    "factory_child",
    sa.Column("id", sa.Integer(), primary_key=True),
    sa.Column("lineage_id", sa.Integer(), sa.ForeignKey("factory_lineage_commits.id"), nullable=False),
)
op.execute("INSERT INTO factory_child (id, lineage_id) VALUES (1, 9999)")
"""


def _factory_state(*, factory_home) -> tuple[list[tuple], list[tuple], list[tuple]]:
    """The factory's tables and their rows, as one comparable value."""
    schema = factory_home.rows(sql=
        "SELECT name, sql FROM sqlite_master WHERE name LIKE 'factory%' OR name = 'alembic_version_factory' "
        "ORDER BY name"
    )
    return (
        schema,
        factory_home.rows(sql="SELECT * FROM alembic_version_factory"),
        factory_home.rows(sql="SELECT * FROM factory_lineage_commits ORDER BY id"),
    )


CLEANUP = "4e5f6a7b8c9d"
# Deletes the orphan BROKEN left, so only the check after each revision,
# not the one before the commit, can catch it.
CLEANUP_UPGRADE = 'op.execute("DELETE FROM factory_child")'


@pytest.mark.parametrize(
    ("upgrade", "error_class"),
    [(RAISES_HALFWAY, "ValueError"), (LEAVES_AN_ORPHAN, "ForeignKeyCheckFailed")],
    ids=["raises-halfway", "leaves-an-orphan"],
)
def test_a_failing_revision_leaves_every_factory_table_as_it_was(
    factory_home, lineage_copy, capsys, upgrade, error_class
):
    run_dev_setup()
    before = _factory_state(factory_home=factory_home)
    lineage_copy.add_revision(revision=GOOD, down_revision=lineage_copy.shipped_head, upgrade=GOOD_UPGRADE)
    lineage_copy.add_revision(revision=BROKEN, down_revision=GOOD, upgrade=upgrade)
    if upgrade is LEAVES_AN_ORPHAN:
        lineage_copy.add_revision(revision=CLEANUP, down_revision=BROKEN, upgrade=CLEANUP_UPGRADE)
    capsys.readouterr()

    with pytest.raises(FactoryMigrationFailed) as failure:
        run_dev_setup()

    assert failure.value.revision == BROKEN
    assert _factory_state(factory_home=factory_home) == before
    lines = [line for line in capsys.readouterr().err.splitlines() if line.startswith(SERVER_REFUSAL_PREFIX)]
    # The revision and the exception's class, never its message.
    assert lines == [f"cowork-server: factory migration {BROKEN} failed: {error_class}"]


def test_a_failing_first_revision_leaves_no_factory_table(factory_home, lineage_copy, capsys):
    """On a database the factory never ran on, a failure leaves no
    alembic_version_factory or factory table behind."""
    for shipped in (lineage_copy.folder / "versions").glob("*.py"):
        shipped.unlink()
    lineage_copy.add_revision(
        revision=BASE_REVISION,
        down_revision=None,
        upgrade=GOOD_UPGRADE + '\nraise RuntimeError("first revision fails")',
    )
    capsys.readouterr()

    with pytest.raises(FactoryMigrationFailed) as failure:
        run_dev_setup()

    assert failure.value.revision == BASE_REVISION
    assert factory_home.rows(sql=
        "SELECT name FROM sqlite_master WHERE name LIKE 'factory%' OR name = 'alembic_version_factory'"
    ) == []
    lines = [line for line in capsys.readouterr().err.splitlines() if line.startswith(SERVER_REFUSAL_PREFIX)]
    assert lines == [f"cowork-server: factory migration {BASE_REVISION} failed: RuntimeError"]
    # The app's chain committed before the factory step ran.
    assert factory_home.rows(sql="SELECT count(*) FROM alembic_version") == [(1,)]
