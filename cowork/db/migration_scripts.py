"""Alembic's shipped revision graphs for one startup."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from alembic.config import Config
from alembic.script import ScriptDirectory

_startup_scripts: ContextVar[dict[str, ScriptDirectory] | None] = ContextVar("migration_scripts", default=None)


@contextmanager
def migration_script_inventory() -> Iterator[None]:
    token = _startup_scripts.set({})
    try:
        yield
    finally:
        _startup_scripts.reset(token)


def migration_script(config: Config) -> ScriptDirectory:
    scripts = _startup_scripts.get()
    location = config.get_main_option("script_location")
    if scripts is None or location is None:
        return ScriptDirectory.from_config(config)
    if location not in scripts:
        scripts[location] = ScriptDirectory.from_config(config)
    return scripts[location]
