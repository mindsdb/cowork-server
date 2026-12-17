"""Why the server refuses to start on a data store it can't open.

Each refusal has a code and one sentence. The server prints them as one line
on stderr, ``cowork-server: [<code>] <sentence>``, before the start fails.
The Cowork desktop app finds the line by its prefix and reads the code in the
brackets, so the codes and the line's shape are mirrored by the app's
``src/shared/server-launch.ts``. Change one side only with the other.
"""

import sys
from enum import StrEnum
from typing import ClassVar

from cowork.app_secret import SERVER_REFUSAL_PREFIX

#: Mirrored by the desktop app, which sets it for the one start a person asks
#: to update an unstamped store in place.
UPGRADE_UNSTAMPED_STORE_ENV = "COWORK_UPGRADE_UNSTAMPED_STORE"


class DataStoreRefusal(StrEnum):
    """The refusal codes. The desktop app mirrors each value."""

    #: The first schema's tables, at least one more, and no ``alembic_version`` table.
    UNSTAMPED = "data_store_unstamped"
    #: Stamped at a revision this build doesn't ship.
    NEWER = "data_store_newer"
    #: A migration raised, and its transaction rolled back.
    MIGRATION_FAILED = "data_store_migration_failed"


_SENTENCES: dict[DataStoreRefusal, str] = {
    DataStoreRefusal.UNSTAMPED: (
        "This data store holds tables from later versions and no record of which updates it has had, "
        "so nothing in it was changed. Move the file aside to start with empty data, or start once with "
        f"{UPGRADE_UNSTAMPED_STORE_ENV}=true to update it in place."
    ),
    DataStoreRefusal.NEWER: (
        "This data store was written by a newer version of the app. Update to the latest version to open it."
    ),
    DataStoreRefusal.MIGRATION_FAILED: (
        "An update of this data store failed, and the update was undone. "
        "Move the file aside to start with empty data."
    ),
}


class DataStoreRefusedError(RuntimeError):
    """The start stops before anything in the data store is read further or
    written. Each subclass names its code. A migration that fails raises its
    own error instead, and prints the failed-migration line."""

    refusal: ClassVar[DataStoreRefusal]


def refusal_line(*, refusal: DataStoreRefusal) -> str:
    """The one line the server prints for *refusal*."""
    return f"{SERVER_REFUSAL_PREFIX}[{refusal.value}] {_SENTENCES[refusal]}"


def print_refusal(*, refusal: DataStoreRefusal) -> None:
    """Print *refusal*'s line on stderr, where the desktop app reads it."""
    print(refusal_line(refusal=refusal), file=sys.stderr, flush=True)
