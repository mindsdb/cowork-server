"""A test run that would use a database outside its own temp folder stops
before it creates a table (tests/_isolation_guard.py)."""

import contextlib
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import _isolation_guard

# factory-m0's tests folder is a package (tests/__init__.py), so pytest loaded the root
# conftest as tests.conftest. A bare `import conftest` would load a second copy, whose
# guard runs after cowork is imported and refuses.
from tests import conftest
from _isolation_guard import TestIsolationError
from cowork.db import session

REPOSITORY = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("module", _isolation_guard.SETTINGS_READERS)
def test_a_settings_reader_loaded_first_stops_the_run(module):
    with pytest.raises(TestIsolationError, match=module):
        _isolation_guard.refuse_settings_loaded_before_isolation(loaded=["cowork", "cowork.common.paths", module])


def test_other_cowork_modules_loaded_first_are_fine():
    _isolation_guard.refuse_settings_loaded_before_isolation(loaded=["cowork", "cowork.common.paths", "pytest"])


def test_this_run_is_inside_its_own_temp_folder():
    _isolation_guard.refuse_a_database_outside(test_folder=conftest.TMP)


def test_a_settings_database_outside_the_temp_folder_stops_the_run(tmp_path):
    """This run's database sits in conftest's folder, not in *tmp_path*."""
    with pytest.raises(TestIsolationError, match="The settings' database is "):
        _isolation_guard.refuse_a_database_outside(test_folder=tmp_path)


def test_the_database_the_session_module_bound_is_checked_too(tmp_path, monkeypatch):
    """The settings can name the temp database while the session module still
    holds the one it bound when it loaded."""
    outside = SimpleNamespace(database=SimpleNamespace(uri=f"sqlite:///{tmp_path / 'outside' / 'cowork.db'}"))
    monkeypatch.setattr(session, "settings", outside)

    with pytest.raises(TestIsolationError, match="The database cowork.db.session bound is "):
        _isolation_guard.refuse_a_database_outside(test_folder=conftest.TMP)


def test_a_data_home_outside_the_temp_folder_stops_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_HOME", str(tmp_path / "outside"))

    with pytest.raises(TestIsolationError, match=r"The data home \(COWORK_HOME\) is "):
        _isolation_guard.refuse_a_database_outside(test_folder=conftest.TMP)


def test_a_database_that_is_not_a_sqlite_file_is_named_by_kind_only(monkeypatch):
    outside = SimpleNamespace(database=SimpleNamespace(uri="postgresql://cowork:planted-password@db.example.test/cowork"))
    monkeypatch.setattr(session, "settings", outside)

    with pytest.raises(TestIsolationError) as refused:
        _isolation_guard.refuse_a_database_outside(test_folder=conftest.TMP)

    assert "is not a SQLite file (postgresql)" in str(refused.value)
    assert "planted-password" not in str(refused.value)


def test_a_run_that_imported_the_session_module_first_creates_no_table(tmp_path):
    """The whole path, in a process of its own: cowork.db.session loads while
    the environment names a database outside any temp folder, then pytest
    starts. Without the guard, conftest sets the environment too late, the
    schema fixture creates every table in that database, and the run passes."""
    outside = tmp_path / "outside"
    outside.mkdir()
    database = outside / "cowork.db"
    environment = {
        **{name: value for name, value in os.environ.items() if not name.startswith(("COWORK_", "PYTEST_"))},
        "COWORK_HOME": str(outside),
        "DATABASE_URI": f"sqlite:///{database}",
        "HOME": str(tmp_path / "home"),
    }
    program = (
        "import sys, cowork.db.session, pytest; "
        "sys.exit(pytest.main(['tests/test_isolation_guard.py::test_other_cowork_modules_loaded_first_are_fine', "
        "'-q', '-p', 'no:cacheprovider']))"
    )

    run = subprocess.run(
        [sys.executable, "-c", program], cwd=REPOSITORY, env=environment, capture_output=True, text=True, timeout=150
    )

    output = run.stdout + run.stderr
    assert run.returncode != 0, output
    assert "TestIsolationError" in output, output
    assert "cowork.db.session loaded before tests/conftest.py" in output, output
    assert _tables(database) == [], output


def test_a_data_home_moved_after_conftest_loads_stops_the_schema_fixture(tmp_path):
    """A plugin moves COWORK_HOME once the session starts, after conftest set
    it. The schema fixture checks again before it creates a table, so the run
    fails instead of passing against that home."""
    outside = tmp_path / "outside"
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "moves_the_data_home.py").write_text(
        "import os\n\n\ndef pytest_sessionstart(session):\n"
        f"    os.environ['COWORK_HOME'] = {str(outside)!r}\n",
        newline="\n",
    )
    environment = {
        **{name: value for name, value in os.environ.items() if not name.startswith(("COWORK_", "PYTEST_"))},
        "HOME": str(tmp_path / "home"),
        "PYTHONPATH": str(plugins),
    }

    run = subprocess.run(
        [
            sys.executable, "-m", "pytest",
            "tests/test_isolation_guard.py::test_other_cowork_modules_loaded_first_are_fine",
            "-q", "-p", "no:cacheprovider", "-p", "moves_the_data_home",
        ],
        cwd=REPOSITORY, env=environment, capture_output=True, text=True, timeout=150,
    )

    output = run.stdout + run.stderr
    assert run.returncode != 0, output
    assert "The data home (COWORK_HOME) is " in output, output
    assert not outside.exists(), output


def _tables(database: Path) -> list[str]:
    if not database.exists():
        return []
    with contextlib.closing(sqlite3.connect(database)) as connection:
        return [row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
