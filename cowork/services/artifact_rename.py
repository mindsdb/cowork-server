"""Renaming an artifact and keeping its shared link's title in step.

The name lives in metadata.json (`name`); the slug and folder never change,
so links keep working. A published artifact's link shows the name as its
title: every publish sends it, and a rename sets it through the publisher's
title route without republishing the files.
"""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path

logger = logging.getLogger(__name__)

#: Longest name a rename accepts. A longer existing name is cut, not refused,
#: when it becomes a link title.
ARTIFACT_NAME_MAX_CHARS = 200
_WHITESPACE_RUN = re.compile(r"\s+")


class ArtifactNameError(ValueError):
    """A name a rename can't take; the text is the user-facing reason."""


class DocRenameRefused(Exception):
    """A doc keeps its title in the doc and renames through `rename_doc`."""


def _one_line(value: str) -> str:
    return _WHITESPACE_RUN.sub(" ", value).strip()


def normalize_artifact_name(value: object) -> str:
    if not isinstance(value, str) or not _one_line(value):
        raise ArtifactNameError("The name can't be empty.")
    name = _one_line(value)
    if len(name) > ARTIFACT_NAME_MAX_CHARS:
        raise ArtifactNameError(f"The name can be at most {ARTIFACT_NAME_MAX_CHARS} characters.")
    return name


def link_title(name: str | None) -> str | None:
    if not isinstance(name, str):
        return None
    return _one_line(name)[:ARTIFACT_NAME_MAX_CHARS].rstrip() or None


def write_artifact_name(source, folder: Path, name: str) -> None:
    """Set `name` in *folder*'s metadata.json. Every level from the project's
    trusted anchor is opened without following a link: in org mode the agent
    can swap the folder's ancestors as well as the folder.

    Other keys and their order stay; `updatedAt` and the file's mtime stay
    too, so a rename does not move the artifact up the list."""
    from cowork.common.paths import dir_stat
    from cowork.docs.store import is_doc_folder, read_metadata
    from cowork.services.artifact_identity import _write_metadata, opened_artifact_folder, restore_entry_times

    if is_doc_folder(folder):
        raise DocRenameRefused()
    with opened_artifact_folder(source, folder.name) as d:
        current = read_metadata(d)
        if current.name == name:
            return
        try:
            before = dir_stat(d, "metadata.json", follow_symlinks=False)
        except OSError:
            before = None
        _write_metadata(d, current.with_value("name", name))
        restore_entry_times(d, "metadata.json", before)
