"""The store folders a Cowork root holds, as desktop main lists them.

A start applies the records delete markers of the account's other stores (``records_delete._account_stores``), and
an overlap check reads the folders the other stores keep (``other_stores._other_databases``). Both list a root's
``ORGS_FOLDER`` and a shared home's ``ACCOUNTS_FOLDER`` here, so the two listings of one folder never disagree.
"""

from collections.abc import Callable
from pathlib import Path

#: What a lister calls for a folder it can't list, or an entry it can't check: the error and that folder or entry.
Unlisted = Callable[[OSError, Path], None]


def store_folders(*, folder: Path, unlisted: Unlisted) -> list[Path]:
    """Each folder in ``folder``, sorted: a real folder, not a link, and not a junction on Windows, since a store there
    is a real folder of the account. Nothing while ``folder`` is missing, or is itself a link or a junction.

    A ``folder`` that can't be listed calls ``unlisted`` with its error and ``folder``, and answers nothing. An entry
    that can't be checked calls ``unlisted`` with its error and that entry, and only that entry is left out."""
    try:
        if folder.is_symlink() or folder.is_junction() or not folder.is_dir():
            return []
        entries = sorted(folder.iterdir())
    except OSError as error:
        unlisted(error, folder)
        return []
    found = []
    for entry in entries:
        try:
            if not entry.is_symlink() and not entry.is_junction() and entry.is_dir():
                found.append(entry)
        except OSError as error:
            unlisted(error, entry)
    return found
