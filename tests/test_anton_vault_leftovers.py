"""A vault save anton cuts off leaves a temporary file that every vault reader skips.

anton's LocalDataVault.save writes a record to a temporary file whose name
ends in ".tmp", then renames it over the record. A save cut off before the
rename leaves that file behind. The sealed vault's listing and the server's
start check (SealedDataVault._record_paths and unopenable_records), the
connection inventory (cowork.ops.connection_inventory) and reseal
(cowork.ops.reseal) skip names ending in ".tmp", so a leftover never reads as a
record that won't open, which would stop the server's start.

The test runs the installed anton's own save, so a change to anton's
temporary name fails here rather than on a self-hosted start.
"""
from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest
from cryptography.fernet import Fernet, MultiFernet

from cowork.common.paths import pinned_dir
from cowork.ops import connection_inventory, reseal
from cowork.services.connectors.sealed_vault import SealedDataVault

PARTITION = "44e92829-e701-599b-88f9-69f5bf1165eb"


def _cut_off_save(*, vault: SealedDataVault, vault_dir: Path, monkeypatch) -> Path:
    """Run anton's save with its rename into the vault failing, and return the temporary file it wrote."""
    real_replace = os.replace
    cut_off: list[tuple[Path, bytes]] = []

    def replace(source, destination, *args, **kwargs):
        if Path(destination).parent == vault_dir:
            temporary = Path(source)
            cut_off.append((temporary, temporary.read_bytes()))
            raise OSError(errno.EIO, "Input/output error")
        return real_replace(source, destination, *args, **kwargs)

    monkeypatch.setattr(os, "replace", replace)
    with pytest.raises(OSError):
        vault.save("postgres", "warehouse", {"PASSWORD": "second"})
    monkeypatch.setattr(os, "replace", real_replace)
    [(temporary, written)] = cut_off
    # A process that dies between the write and the rename leaves the file
    # even where anton removes it on an error, and a crash mid-write leaves it
    # half written, which no reader can parse.
    temporary.write_bytes(written[: len(written) // 2])
    return temporary


def test_a_cut_off_anton_save_leaves_a_file_every_vault_reader_skips(tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    vault_dir = shared / PARTITION / "data-vault"
    vault = SealedDataVault(vault_dir, keys=MultiFernet([Fernet(Fernet.generate_key())]))
    record = vault.save("postgres", "warehouse", {"PASSWORD": "first"})

    leftover = _cut_off_save(vault=vault, vault_dir=vault_dir, monkeypatch=monkeypatch)

    assert sorted(os.listdir(vault_dir)) == sorted([record.name, leftover.name])
    # The sealed vault's listing, and the check that refuses the server's start.
    assert vault._record_paths() == [record]
    assert vault.unopenable_records() == []
    assert [(row["engine"], row["name"]) for row in vault.list_connections()] == [("postgres", "warehouse")]
    # The connection inventory, from a vault's records and from a partition's listing.
    with pinned_dir(vault_dir) as folder:
        assert [(row.engine, row.name) for row in connection_inventory._records(folder)] == [("postgres", "warehouse")]
    assert connection_inventory._shared_filenames(shared, [PARTITION]) == {(PARTITION, record.name)}
    # Reseal counts it as a leftover to remove, not a record that stops the command.
    with pinned_dir(vault_dir) as folder:
        contents = reseal._check_folder(directory=folder)
    assert contents.leftovers == [leftover.name]
    assert contents.problems == []
    assert [(saved.engine, saved.name) for saved in contents.records] == [("postgres", "warehouse")]
