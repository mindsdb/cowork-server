"""Configured stores shared by desktop filesystem access checks."""

import os
import sys
from pathlib import Path

from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

from cowork.common.encryption import key_file_path
from cowork.common.paths import cowork_data_by_prefix, cowork_data_locations, cowork_home, shared_cowork_home
from cowork.common.settings.app_settings import OAuthSettings, get_app_settings


def _sqlite_file(uri: str) -> str | None:
    """The database file a SQLite URI names, or None for any other database."""
    try:
        url = make_url(uri)
    except ArgumentError:
        return None
    if not url.drivername.startswith("sqlite") or not url.database or url.database == ":memory:":
        return None
    return url.database


def private_stores() -> list[Path]:
    """Locations that remain private even when an enclosing workspace is selected."""
    settings = get_app_settings()
    stores = [
        Path(settings.project.root_dir), Path(settings.file.root_dir), Path(settings.skill.root_dir),
        Path(settings.connector.vault_dir), Path(settings.memory.root_dir), Path(settings.master_key_path),
        Path(settings.site_lessons_dir),
        Path(OAuthSettings().state_path),
    ]
    sealing_key = key_file_path()
    if sealing_key is not None:
        stores.append(sealing_key)
    database = _sqlite_file(settings.database.uri)
    if database:
        stores.extend(Path(database + suffix) for suffix in ("", "-wal", "-shm", "-journal"))
    return stores


def _homes_with_a_store() -> list[Path]:
    """Each ``.cowork*`` folder in the person's home folder (``cowork_data_by_prefix``) that holds what a build's home
    holds once a sidecar ran there: a store's database, the folder of its organizations' stores or the folder of the
    other accounts' roots. So the home ``COWORK_DEV_HOME`` names for a build from source, such as
    ``~/.cowork-factory``, counts beside the homes ``cowork_data_locations`` names, and a person's own
    ``~/.cowork-notes`` doesn't."""
    # The factory's contract names a store's entries; it loads on first use, since this module serves every caller.
    from cowork.factory.contract import ACCOUNTS_FOLDER, ORGS_FOLDER, STORE_DATABASE

    home = Path.home()
    return [
        folder for folder in cowork_data_by_prefix(platform=sys.platform)
        if folder.parent == home
        and any(os.path.lexists(folder / name) for name in (STORE_DATABASE, ORGS_FOLDER, ACCOUNTS_FOLDER))
    ]


def app_data_roots() -> list[Path]:
    """Every location that holds Cowork's own data: the Cowork home, under
    which every organization's store lives; the desktop's shared home when
    desktop main runs this sidecar on one account's root inside it
    (``shared_cowork_home``), since it holds the other accounts' data; the
    coding store; Cowork's data at the names every build gives it
    (``cowork_data_locations``): each build's home, the installers' provision
    folders, ``~/.anton`` and each build's Electron profile; each other
    ``.cowork*`` folder in the person's home that holds a store
    (``_homes_with_a_store``); and each private store. A folder a person picks
    for Cowork to use, a chat's working folder or a project's Library folder,
    may not equal, sit inside or hold one."""
    shared = shared_cowork_home()
    return [
        cowork_home(), *([] if shared is None else [shared]), Path(get_app_settings().coding.root_dir),
        *cowork_data_locations(platform=sys.platform), *_homes_with_a_store(), *private_stores(),
    ]
