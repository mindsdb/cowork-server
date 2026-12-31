"""Which docs are shared.

A doc is shared when its page (doc.html) has a live entry in the folder's
``.published.json``, which the publish flow writes.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from cowork.db.scoped import LOCAL_SCOPE
from cowork.services.artifact_roots import artifacts_sources_for_scan
from cowork.services.artifacts import is_live_entry, load_published_map

from .store import DOC_HTML, is_doc_folder


def is_shared(folder: Path) -> bool:
    return is_live_entry(load_published_map(folder).get(DOC_HTML))


def doc_folders() -> Iterator[Path]:
    """Every doc with a page in this desktop's projects."""
    for source in artifacts_sources_for_scan(scope=LOCAL_SCOPE):
        root = Path(source.base)
        if not root.is_dir():
            continue
        for folder in root.iterdir():
            # One stat first: only a doc has its page, so a library of other
            # artifacts costs a stat each, not a metadata read.
            if folder.name.startswith(".") or not (folder / DOC_HTML).is_file():
                continue
            if is_doc_folder(folder):
                yield folder
