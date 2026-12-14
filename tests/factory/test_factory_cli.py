"""The factory lineage's alembic command line runs only on the database
``DATABASE_URI`` names, and never falls back to the everyday app's
``~/.cowork/cowork.db``."""

from __future__ import annotations

import os

import pytest
from alembic import command
from alembic.util import CommandError

from cowork import cli
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR, factory_owner_user_id
from cowork.factory.lineage import factory_alembic_config, factory_script


@pytest.mark.usefixtures("launch_environment_restored", "uvicorn_stubbed")
@pytest.mark.parametrize("launch_owner", [None, "", "signed-in-owner"])
def test_factory_owner_comes_from_the_launch(launch_owner, monkeypatch):
    if launch_owner is None:
        monkeypatch.delenv(FACTORY_OWNER_USER_ID_VAR, raising=False)
    else:
        monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, launch_owner)
    monkeypatch.setattr(cli, "find_dotenv", lambda: "")
    monkeypatch.setattr(cli, "load_dotenv", lambda *args, **kwargs: monkeypatch.setenv(
        FACTORY_OWNER_USER_ID_VAR, "from-settings",
    ))

    cli.main()

    assert FACTORY_OWNER_USER_ID_VAR not in os.environ
    assert factory_owner_user_id() == (launch_owner or None)


@pytest.fixture
def home_without_database_uri(tmp_path, monkeypatch):
    """A HOME and a COWORK_HOME under ``tmp_path`` and no ``DATABASE_URI``, so
    the app settings' default database would land under that HOME."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("COWORK_HOME", str(home / ".cowork"))
    monkeypatch.delenv("DATABASE_URI", raising=False)
    get_app_settings.cache_clear()
    yield home
    get_app_settings.cache_clear()


@pytest.mark.parametrize("offline", [False, True], ids=["online", "offline"])
def test_the_command_line_refuses_without_database_uri(home_without_database_uri, offline):
    with pytest.raises(CommandError, match="Set DATABASE_URI to a throwaway copy of a factory database"):
        if offline:
            command.upgrade(factory_alembic_config(), "head", sql=True)
        else:
            command.current(factory_alembic_config())

    assert list(home_without_database_uri.rglob("*")) == []


def test_the_command_line_runs_on_the_database_database_uri_names(factory_home):
    command.upgrade(factory_alembic_config(), "heads")

    assert sorted(factory_home.rows(sql="SELECT version_num FROM alembic_version_factory")) == [(head,) for head in sorted(factory_script().get_heads())]
