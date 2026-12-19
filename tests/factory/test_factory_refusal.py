"""A build that finds a factory revision it doesn't ship refuses to start,
names the newer commit, takes no backup, and leaves the database file as it
was."""

from __future__ import annotations

import hashlib
import os
import socket
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text

from cowork.app_secret import SERVER_REFUSAL_PREFIX
from cowork.common.settings.app_settings import get_app_settings
from cowork.db import session as db_session
from cowork.dev_setup import run_dev_setup
from cowork.factory.backup import read_only_uri
from cowork.factory.contract import FACTORY_NEWER_REFUSAL
from cowork.factory.lineage import UNKNOWN_COMMIT
from cowork.factory.start import FactoryDataIsNewer, refuse_newer_data_at_start

# These tests run the lineages from a first start.
pytestmark = pytest.mark.usefixtures("empty_factory_database")

ROOT = Path(__file__).resolve().parents[2]
NEWER = "5f6a7b8c9d0e"
NEWER_COMMIT = "c0ffee" + "0" * 34


def _newer_refusal_line(*, commit: str, revision: str) -> str:
    return (
        f"cowork-server: factory data is from a newer factory-m0 commit: {commit} (revision {revision}). "
        "Update this checkout to the newest factory-m0 commit and run make dev again."
    )


def _migrated_by_a_newer_commit(*, factory_home, lineage_copy, commit: str | None) -> None:
    """Run a start with a lineage one revision ahead, then label its lineage
    row with ``commit`` (or delete every row when None), and drop the extra
    revision so the build under test doesn't ship it."""
    lineage_copy.add_revision(
        revision=NEWER,
        down_revision=lineage_copy.shipped_head,
        upgrade='op.create_table("factory_newer", sa.Column("id", sa.Integer(), primary_key=True))',
    )
    run_dev_setup()
    engine = create_engine(factory_home.db_uri)
    with engine.begin() as connection:
        if commit is None:
            connection.execute(text("DELETE FROM factory_lineage_commits"))
        else:
            connection.execute(text('UPDATE factory_lineage_commits SET "commit" = :commit'), {"commit": commit})
    engine.dispose()
    # The newer build's sidecar exits: its last connection checkpoints the WAL.
    db_session._engines.pop(factory_home.db_uri).dispose()
    assert not (factory_home.home / "cowork.db-wal").exists()
    lineage_copy.remove_revision(revision=NEWER)


def _files_beside(*, factory_home) -> set[str]:
    return {path.name for path in factory_home.home.iterdir() if path.name.startswith("cowork.db")}


def _prefixed_lines(*, capsys) -> list[str]:
    return [line for line in capsys.readouterr().err.splitlines() if line.startswith(SERVER_REFUSAL_PREFIX)]


def _sha256(*, path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _python(*, code: str, args: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    """Run ``code`` in a fresh interpreter, from this checkout."""
    return subprocess.run(
        [sys.executable, "-c", code, *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120, check=False
    )


def test_a_newer_factory_revision_refuses_and_names_the_commit(factory_home, lineage_copy, capsys):
    _migrated_by_a_newer_commit(factory_home=factory_home, lineage_copy=lineage_copy, commit=NEWER_COMMIT)
    digest = factory_home.sha256()
    capsys.readouterr()

    with pytest.raises(FactoryDataIsNewer):
        run_dev_setup()

    assert _prefixed_lines(capsys=capsys) == [_newer_refusal_line(commit=NEWER_COMMIT, revision=NEWER)]
    assert factory_home.sha256() == digest
    assert not any("factory-backup" in name for name in _files_beside(factory_home=factory_home))
    assert factory_home.rows(sql="SELECT version_num FROM alembic_version_factory") == [(NEWER,)]


def test_the_server_start_refuses_before_the_sealing_check(factory_home, lineage_copy, capsys, monkeypatch):
    """Through the server's own lifespan, whose first step refuses before
    the sealing check opens the app's engine read-write."""
    from fastapi.testclient import TestClient

    from cowork import server

    async def sealing_check(*, check) -> None:
        pytest.fail("the refusal runs before the sealing check")

    _migrated_by_a_newer_commit(factory_home=factory_home, lineage_copy=lineage_copy, commit=NEWER_COMMIT)
    monkeypatch.setattr(db_session, "settings", get_app_settings())
    monkeypatch.setattr(server, "_run_sealing_start_check", sealing_check)
    digest = factory_home.sha256()
    capsys.readouterr()

    with pytest.raises(FactoryDataIsNewer):
        with TestClient(server.create_app()):
            pass

    (line,) = _prefixed_lines(capsys=capsys)
    assert line.startswith(SERVER_REFUSAL_PREFIX + FACTORY_NEWER_REFUSAL)
    assert NEWER_COMMIT in line
    assert factory_home.sha256() == digest
    assert not any("factory-backup" in name for name in _files_beside(factory_home=factory_home))


@pytest.mark.parametrize("commit", [None, UNKNOWN_COMMIT], ids=["no-row", "row-with-unknown-commit"])
def test_a_newer_revision_with_no_known_commit_names_an_unknown_commit(factory_home, lineage_copy, capsys, commit):
    """An empty table and a row that recorded no commit read the same way."""
    _migrated_by_a_newer_commit(factory_home=factory_home, lineage_copy=lineage_copy, commit=commit)
    digest = factory_home.sha256()
    capsys.readouterr()

    with pytest.raises(FactoryDataIsNewer):
        run_dev_setup()

    assert _prefixed_lines(capsys=capsys) == [_newer_refusal_line(commit="an unknown commit", revision=NEWER)]
    assert factory_home.sha256() == digest


def test_the_apps_chain_ahead_gets_the_same_refusal_naming_the_commit_with_no_backup(factory_home, capsys):
    """A newer factory-m0 commit that carried a newer app revision moved the
    app's chain, not the factory lineage. The older build refuses with the
    factory line, never the app's advice to reset the database."""
    run_dev_setup()
    engine = create_engine(factory_home.db_uri)
    with engine.begin() as connection:
        connection.execute(text("UPDATE alembic_version SET version_num = 'ffffffffffff'"))
        connection.execute(text('UPDATE factory_lineage_commits SET "commit" = :commit'), {"commit": NEWER_COMMIT})
    engine.dispose()
    db_session._engines.pop(factory_home.db_uri).dispose()
    digest = factory_home.sha256()
    capsys.readouterr()

    with pytest.raises(FactoryDataIsNewer):
        run_dev_setup()

    assert _prefixed_lines(capsys=capsys) == [_newer_refusal_line(commit=NEWER_COMMIT, revision="ffffffffffff")]
    assert factory_home.sha256() == digest
    assert not any("factory-backup" in name for name in _files_beside(factory_home=factory_home))


# The newer build's last act: it writes with automatic checkpoints off, then
# dies without closing its connection, as on a SIGKILL or a crash, so its
# committed pages stay in cowork.db-wal. Its revision and commit are new.
_NEWER_BUILD_DIES_WITH_PAGES_IN_ITS_WAL = """
import os
import sqlite3
import sys

database, revision, commit = sys.argv[1:]
connection = sqlite3.connect(database, autocommit=True)
connection.execute("PRAGMA wal_autocheckpoint=0")
connection.execute("CREATE TABLE factory_newer (id INTEGER PRIMARY KEY)")
connection.execute("INSERT INTO factory_newer (id) VALUES (1), (2), (3)")
connection.execute("DELETE FROM alembic_version_factory")
connection.execute("INSERT INTO alembic_version_factory (version_num) VALUES (?)", (revision,))
connection.execute('UPDATE factory_lineage_commits SET "commit" = ?', (commit,))
os._exit(0)
"""


def _free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def test_a_refusing_start_leaves_the_database_and_its_wal_as_the_newer_build_left_them(factory_home, tmp_path):
    """The real sidecar start, through ``cowork.cli.main``, refuses a
    database whose WAL still holds the pages of a newer build that died. A
    read-write connection, or its close at exit, would fold those pages into
    cowork.db, so neither file may change."""
    run_dev_setup()
    db_session._engines.pop(factory_home.db_uri).dispose()
    wal = factory_home.home / "cowork.db-wal"
    died = _python(
        code=_NEWER_BUILD_DIES_WITH_PAGES_IN_ITS_WAL, args=[str(factory_home.database), NEWER, NEWER_COMMIT]
    )
    assert died.returncode == 0, died.stderr
    assert wal.stat().st_size > 0
    database_digest, wal_digest = _sha256(path=factory_home.database), _sha256(path=wal)
    user_home = tmp_path / "user"
    user_home.mkdir()
    # The desktop spawns the sidecar from a clean login environment.
    env = {name: os.environ[name] for name in ("PATH", "LANG", "TMPDIR") if name in os.environ}
    env.update(
        {
            "HOME": str(user_home),
            "COWORK_HOME": str(factory_home.home),
            "DATABASE_URI": factory_home.db_uri,
            "COWORK_SERVER_HOST": "127.0.0.1",
            "COWORK_SERVER_PORT": str(_free_port()),
            "PYTHONUNBUFFERED": "1",
        }
    )

    started = _python(code="from cowork.cli import main; main()", args=[], env=env)

    assert started.returncode != 0, started.stderr
    refusals = [line for line in started.stderr.splitlines() if line.startswith(SERVER_REFUSAL_PREFIX)]
    assert refusals == [_newer_refusal_line(commit=NEWER_COMMIT, revision=NEWER)], started.stderr
    assert _sha256(path=factory_home.database) == database_digest
    assert _sha256(path=wal) == wal_digest
    assert not any("factory-backup" in name for name in _files_beside(factory_home=factory_home))


def test_a_refusing_dev_setup_leaves_the_database_and_its_wal_as_the_newer_build_left_them(factory_home):
    """``run_dev_setup`` also runs with no lifespan before it, as
    ``cowork-dev-setup`` does. With no rollback journal beside the database,
    its step before migrations opens nothing read-write before the look, so
    the refusal folds none of the newer build's pages into cowork.db."""
    run_dev_setup()
    db_session._engines.pop(factory_home.db_uri).dispose()
    wal = factory_home.home / "cowork.db-wal"
    died = _python(
        code=_NEWER_BUILD_DIES_WITH_PAGES_IN_ITS_WAL, args=[str(factory_home.database), NEWER, NEWER_COMMIT]
    )
    assert died.returncode == 0, died.stderr
    assert wal.stat().st_size > 0
    database_digest, wal_digest = _sha256(path=factory_home.database), _sha256(path=wal)

    with pytest.raises(FactoryDataIsNewer):
        run_dev_setup()
    db_session._engines.pop(factory_home.db_uri).dispose()

    assert _sha256(path=factory_home.database) == database_digest
    assert _sha256(path=wal) == wal_digest


# A build without the connection rules dies mid-write in the rollback journal
# mode SQLite defaults to, which leaves a hot journal beside the database.
_OLDER_BUILD_DIES_MID_WRITE = """
import os
import sqlite3
import sys

connection = sqlite3.connect(sys.argv[1])
connection.execute("PRAGMA cache_size=10")
connection.execute("BEGIN")
for _ in range(20000):
    connection.execute("INSERT INTO t (v) VALUES (?)", ("x" * 100,))
os._exit(0)
"""


def test_the_first_step_leaves_a_hot_rollback_journal_for_the_read_write_open(factory_home):
    """A read-only connection can't open a database whose rollback journal is
    hot, so the lifespan's first step skips its look there. The sealing check's
    read-write connection rolls the journal back, and the look before
    migrations runs after it."""
    connection = sqlite3.connect(factory_home.database)
    connection.execute("CREATE TABLE t (v TEXT)")
    connection.commit()
    connection.close()
    died = _python(code=_OLDER_BUILD_DIES_MID_WRITE, args=[str(factory_home.database)])
    assert died.returncode == 0, died.stderr
    journal = factory_home.home / "cowork.db-journal"
    assert journal.stat().st_size > 0
    reader = sqlite3.connect(read_only_uri(database=factory_home.database), uri=True)
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        reader.execute("SELECT count(*) FROM t").fetchall()
    reader.close()
    digest = factory_home.sha256()

    refuse_newer_data_at_start()

    assert journal.stat().st_size > 0
    assert factory_home.sha256() == digest


def test_the_step_before_migrations_rolls_a_hot_journal_back_before_its_look(factory_home):
    """``run_dev_setup`` also runs with no sealing check before it, as
    ``cowork-dev-setup`` does, so the step before migrations rolls a hot
    journal back itself and its read-only look then opens the database."""
    connection = sqlite3.connect(factory_home.database)
    connection.execute("CREATE TABLE t (v TEXT)")
    connection.commit()
    connection.close()
    died = _python(code=_OLDER_BUILD_DIES_MID_WRITE, args=[str(factory_home.database)])
    assert died.returncode == 0, died.stderr
    journal = factory_home.home / "cowork.db-journal"
    assert journal.stat().st_size > 0

    run_dev_setup()

    assert not journal.exists() or journal.stat().st_size == 0
    reader = sqlite3.connect(read_only_uri(database=factory_home.database), uri=True)
    try:
        assert reader.execute("SELECT version_num FROM alembic_version_factory").fetchall()
    finally:
        reader.close()
