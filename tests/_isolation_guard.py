"""Stop a test run whose database or data home isn't the run's own temp folder.

``tests/conftest.py`` points the settings at a temp folder before it imports
any cowork module. The settings are read once: ``get_app_settings`` caches
them and ``cowork.db.session`` binds them when it loads. A run that loaded
either module before conftest set the environment keeps the database it
started with, such as a developer's own ``~/.cowork/cowork.db``, and the
schema fixture would then create every table there with no migration stamp.

Two checks, both called from conftest: one before it sets the environment,
one before the schema fixture creates a table. This module imports nothing
from cowork when it loads.
"""

import sys
from collections.abc import Iterable
from pathlib import Path

#: The modules that read the settings when they load, or cache the first read.
SETTINGS_READERS = ("cowork.common.settings.app_settings", "cowork.db.session")


class TestIsolationError(RuntimeError):
    """The run would read or write outside its own temp folder."""

    # Not a test class, whatever its name starts with.
    __test__ = False


def refuse_settings_loaded_before_isolation(*, loaded: Iterable[str] | None = None) -> None:
    """Raise when a module that reads the settings is among *loaded*, which
    defaults to the modules this process has imported."""
    names = set(sys.modules if loaded is None else loaded)
    early = [name for name in SETTINGS_READERS if name in names]
    if early:
        raise TestIsolationError(
            f"{', '.join(early)} loaded before tests/conftest.py pointed the settings at a temp folder, "
            "so this run would use the database it started with. Start pytest without importing cowork first."
        )


def refuse_a_database_outside(*, test_folder: Path) -> None:
    """Raise unless the settings' database, the one ``cowork.db.session``
    bound, and the data home all sit inside *test_folder*."""
    from cowork.common.paths import cowork_home
    from cowork.common.settings.app_settings import get_app_settings
    from cowork.db import session

    databases = {
        "The settings' database": get_app_settings().database.uri,
        "The database cowork.db.session bound": session.settings.database.uri,
    }
    for what, uri in databases.items():
        database_file = session.sqlite_database_file(db_uri=uri)
        if database_file is None:
            # A URI can hold a password, so only its kind is named.
            raise TestIsolationError(f"{what} is not a SQLite file ({uri.split(':', 1)[0]}), so no table was created.")
        _refuse_outside(what=what, path=database_file, test_folder=test_folder)
    _refuse_outside(what="The data home (COWORK_HOME)", path=cowork_home(), test_folder=test_folder)


def _refuse_outside(*, what: str, path: Path, test_folder: Path) -> None:
    if not path.resolve().is_relative_to(test_folder.resolve()):
        raise TestIsolationError(
            f"{what} is {path}, outside this run's temp folder {test_folder}, so no table was created."
        )
