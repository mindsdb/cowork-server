"""Open a registered memory slot through its adopted project or configured tier."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from cowork.common.paths import PinnedDir
from cowork.factory.watched_files import named_folder, open_named_file, read_named_file

if TYPE_CHECKING:
    from cowork.harnesses.memory.store import MemoryStore


def _location(store: MemoryStore, name: str) -> tuple[Path, tuple[str, ...]]:
    root = store.root.absolute()
    base = (store._nofollow_base or root).absolute().parent
    return base, (*root.relative_to(base).parts, name)


def slot_file_text(store: MemoryStore, name: str) -> str:
    base, parts = _location(store, name)
    with open_named_file(base=base, parts=parts, host_root=True) as fd:
        # Each public caller applies its own legacy newline normalization.
        with open(fd, encoding="utf-8", newline="", closefd=False) as text:
            return text.read()


class SlotTooLarge(ValueError):
    """The file is larger than a version can hold."""


class SlotNotRegular(ValueError):
    """The slot's name holds a link, or a file that isn't regular, so it has no bytes to version. A link in the
    folders above the slot reads the same way."""


def slot_version_bytes(store: MemoryStore, name: str, limit: int) -> bytes | None:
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
        yield folder
