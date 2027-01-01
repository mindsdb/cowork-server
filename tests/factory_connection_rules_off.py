"""Pytest plugin that turns the factory's SQLite connection rules off for the
tests outside ``tests/factory/``.

The factory's own engines (``cowork.factory.connection_rules``: the writer,
the readers and the migration engines) set WAL, ``synchronous=NORMAL``,
``foreign_keys`` and a busy timeout on every SQLite connection. The app's
engine runs its own rules (``cowork.db.connection_rules``), which this
plugin leaves alone. This plugin turns the factory's rules off before any
engine exists, so the tests outside ``tests/factory/`` see only the app's
rules. ``tests/factory/`` turns them back on for the engines its own tests
create.

``pyproject.toml`` loads it with ``-p``, before ``tests/conftest.py``, so it
imports nothing from ``cowork`` until ``pytest_configure``, after that
conftest has pointed the settings at a throwaway database.
"""


def pytest_configure(config) -> None:
    from cowork.factory import connection_rules

    connection_rules.rules_enabled = False
