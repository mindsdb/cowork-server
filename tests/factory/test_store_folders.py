"""The store folders a Cowork root holds, as the records delete and the overlap checks both list them."""

import errno
import logging
import sys
from pathlib import Path

import pytest

from cowork.factory import other_stores, records_delete
from cowork.factory.contract import ACCOUNTS_FOLDER, ORGS_FOLDER, STORE_DATABASE
from cowork.factory.store_folders import store_folders

needs_links = pytest.mark.skipif(sys.platform == "win32", reason="links need privileges on Windows")


def _store(folder: Path) -> Path:
    folder.mkdir(parents=True)
    (folder / STORE_DATABASE).write_bytes(b"")
    return folder


def _listed(folder: Path) -> tuple[list[Path], list[tuple[str, Path]]]:
    errors: list[tuple[str, Path]] = []
    found = store_folders(folder=folder, unlisted=lambda error, at: errors.append((type(error).__name__, at)))
    return found, errors


@needs_links
def test_only_the_real_folders_in_the_folder_are_stores(tmp_path):
    orgs = tmp_path / ORGS_FOLDER
    work, personal = _store(orgs / "work"), _store(orgs / "personal")
    (orgs / "linked").symlink_to(_store(tmp_path / "elsewhere"), target_is_directory=True)
    (orgs / "notes.txt").write_text("not a store\n")

    assert _listed(orgs) == ([personal, work], [])
    assert _listed(tmp_path / "missing") == ([], [])


@needs_links
def test_a_folder_that_is_itself_a_link_lists_nothing(tmp_path):
    _store(tmp_path / "real" / "work")
    (tmp_path / ORGS_FOLDER).symlink_to(tmp_path / "real", target_is_directory=True)

    assert _listed(tmp_path / ORGS_FOLDER) == ([], [])


def test_an_entry_that_cant_be_checked_leaves_out_only_that_entry(tmp_path, monkeypatch):
    orgs = tmp_path / ORGS_FOLDER
    work, failing, personal = _store(orgs / "work"), _store(orgs / "failing"), _store(orgs / "personal")
    is_dir = Path.is_dir

    def checking(self, *args, **kwargs):
        if self == failing:
            raise OSError(errno.EIO, "I/O error")
        return is_dir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "is_dir", checking)

    assert _listed(orgs) == ([personal, work], [("OSError", failing)])


def test_a_folder_that_cant_be_listed_calls_back_once_and_lists_nothing(tmp_path, monkeypatch):
    orgs = tmp_path / ORGS_FOLDER
    _store(orgs / "work")

    def refused(self):
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(Path, "iterdir", refused)

    assert _listed(orgs) == ([], [("PermissionError", orgs)])


@needs_links
def test_the_overlap_checks_and_the_records_delete_list_the_same_stores(tmp_path, monkeypatch, caplog):
    """Each skips a linked store and an entry it can't check, and logs its own event for that entry."""
    home = tmp_path / "home"
    served = _store(home)
    work, failing = _store(home / ORGS_FOLDER / "work"), _store(home / ORGS_FOLDER / "failing")
    (home / ORGS_FOLDER / "linked").symlink_to(_store(tmp_path / "elsewhere"), target_is_directory=True)
    linked_accounts = _store(tmp_path / "accounts-elsewhere" / "second")
    (home / ACCOUNTS_FOLDER).symlink_to(linked_accounts.parent, target_is_directory=True)
    monkeypatch.setattr(other_stores, "_home", lambda: home)
    monkeypatch.setattr(other_stores, "cowork_home", lambda: home)
    is_dir = Path.is_dir

    def checking(self, *args, **kwargs):
        if self == failing:
            raise OSError(errno.EIO, "I/O error")
        return is_dir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "is_dir", checking)

    with caplog.at_level(logging.WARNING):
        databases = other_stores._other_databases(db_uri=f"sqlite:///{served / STORE_DATABASE}")
        stores = records_delete._account_stores(root=home)

    assert (databases, stores) == ([work / STORE_DATABASE], [home, work])
    events = sorted((record.event, record.store_folder) for record in caplog.records if hasattr(record, "store_folder"))
    assert events == [
        ("factory_other_store_unread", f"{ORGS_FOLDER}/failing"),
        ("factory_records_marker_failed", f"{ORGS_FOLDER}/failing"),
    ]
