"""A migration run through alembic.ini leaves the loggers that already exist on."""
from __future__ import annotations

import logging

import pytest
from alembic import command
from alembic.config import Config

from cowork.common.settings.app_settings import get_app_settings

EARLIER_LOGGER = logging.getLogger("tests.made_before_the_migration")


@pytest.fixture
def upgraded_through_alembic_ini(tmp_path, monkeypatch):
    """Upgrade a SQLite file through alembic.ini, as the migration tests do.

    It runs in the test's setup, like a migration test that ran earlier, since
    env.py's fileConfig also replaces the root logger's handlers, caplog's
    among them, and pytest adds caplog's handler again for each phase.
    """
    monkeypatch.setenv("DATABASE_URI", f"sqlite:///{tmp_path / 'cowork.db'}")
    get_app_settings.cache_clear()
    try:
        command.upgrade(Config("alembic.ini"), "head")
    finally:
        get_app_settings.cache_clear()


def test_a_logger_made_before_an_alembic_ini_upgrade_still_reaches_caplog(upgraded_through_alembic_ini, caplog):
    with caplog.at_level(logging.WARNING, logger=EARLIER_LOGGER.name):
        EARLIER_LOGGER.warning("logged after the upgrade")

    assert [(record.name, record.getMessage()) for record in caplog.records] == [
        (EARLIER_LOGGER.name, "logged after the upgrade")
    ]
