"""Open a registered memory slot through its adopted project or configured tier."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from cowork.common.paths import PinnedDir
from cowork.factory.watched_files import (
    named_folder,
    open_child_file,
    open_named_file,
    read_child_file_snapshot,
    read_named_file,
)

if TYPE_CHECKING:
    from cowork.harnesses.memory.store import MemoryStore


def _location(store: MemoryStore, name: str) -> tuple[Path, tuple[str, ...]]:
    root = store.root.absolute()
    base = (store._nofollow_base or root).absolute().parent
    return base, (*root.relative_to(base).parts, name)


def _checked_by_the_store(store: MemoryStore) -> bool:
    """Whether every open of ``store``'s slots goes through the store's own folder checks (MemoryStore._root_fd).

    A desktop project's store opens its folder only through private_project_folder, and the desktop's global tier
    only while every entry in it is the user's, so a slot another account put there is never read or replaced.
    """
    return store._private_project or store._users_home_folder


@contextmanager
def _open_slot(store: MemoryStore, name: str) -> Iterator[int]:
    """Pin the regular slot file ``name``, following no link at it, through the store's checks where it has them."""
    if _checked_by_the_store(store):
        with store._root_fd(create=False) as folder, open_child_file(folder=folder, name=name, base=folder.path) as fd:
            yield fd
        return
    base, parts = _location(store, name)
    with open_named_file(base=base, parts=parts, host_root=True) as fd:
        yield fd


def slot_file_text(store: MemoryStore, name: str) -> str:
    with _open_slot(store, name) as fd:
        # Each public caller applies its own legacy newline normalization.
        with open(fd, encoding="utf-8", newline="", closefd=False) as text:
            return text.read()


class SlotTooLarge(ValueError):
    """The file is larger than a version can hold."""


class SlotNotRegular(ValueError):
    """The slot's name holds a link, or a file that isn't regular, so it has no bytes to version. A link in the
    folders above the slot reads the same way."""


def slot_version_bytes(store: MemoryStore, name: str, limit: int) -> bytes | None:
    if _checked_by_the_store(store):
        try:
            with store._root_fd(create=False) as folder:
                body = read_child_file_snapshot(folder=folder, name=name, base=folder.path, limit=limit).body
        except FileNotFoundError:
            # A store with no folder yet holds no slot.
            return None
    else:
        base, parts = _location(store, name)
        body = read_named_file(base=base, parts=parts, limit=limit, host_root=True)
    if isinstance(body, bytes):
        return body
    if body == "missing":
        return None
    if body == "too_large":
        raise SlotTooLarge("Memory slot cannot be versioned: too_large")
    # "link" or "not_regular".
    raise SlotNotRegular(f"Memory slot cannot be versioned: {body}")


@contextmanager
def version_folder(store: MemoryStore, *, create: bool) -> Iterator[PinnedDir]:
    if store._nofollow_base is not None:
        # Project writers create their tier only; the public store owns the project directory.
        with store._root_fd(create=create) as folder:
            yield folder
        return
    root = store.root.absolute()
    if create:
        root.parent.mkdir(parents=True, exist_ok=True)
    with named_folder(base=root.parent, parts=root.relative_to(root.parent).parts, create=create, host_root=True) as folder:
        if store._users_home_folder:
            store._refuse_entries_not_the_users()
        yield folder
