"""Merge a staged metadata.json into the shared root's.

anton rewrites metadata.json whenever it touches an artifact, and this server
writes the artifact's name and primary into it while a turn runs. Replacing
the file would undo a rename made in the UI during the turn, so a commit
takes from the staged copy only the top-level keys the turn changed.
"""
from __future__ import annotations

from typing import Any

#: Keys this server keeps (cowork/services/artifact_metadata.py): never taken
#: from a staged copy, which the pod's code can rewrite.
SERVER_KEYS = ("id", "title", "stableId")
_PROVENANCE = "provenance"


def _by_conversation(value: object) -> dict[str, dict]:
    if not isinstance(value, list):
        return {}
    return {
        entry["conversation"]: entry
        for entry in value
        if isinstance(entry, dict) and isinstance(entry.get("conversation"), str)
    }


def merge_provenance(shared: object, staged: object, reference: object) -> list | None:
    """The shared list with each staged entry this turn changed put in place
    of the entry for the same conversation, or appended. A staged entry equal
    to the reference's entry for its conversation is the checkout's copy, not
    this turn's change: the shared entry, which another conversation may have
    moved on since, stays. Entries stay in order: the first one names the
    conversation that created the artifact."""
    merged = list(shared) if isinstance(shared, list) else []
    if not isinstance(staged, list):
        return merged if isinstance(shared, list) else None
    before = _by_conversation(reference)
    position = {
        entry.get("conversation"): index
        for index, entry in enumerate(merged)
        if isinstance(entry, dict) and isinstance(entry.get("conversation"), str)
    }
    for entry in staged:
        if not isinstance(entry, dict) or not isinstance(entry.get("conversation"), str):
            continue
        if before.get(entry["conversation"]) == entry:
            continue
        index = position.get(entry["conversation"])
        if index is None:
            position[entry["conversation"]] = len(merged)
            merged.append(entry)
        else:
            merged[index] = entry
    return merged


def merge_metadata(
    shared: dict[str, Any] | None, staged: dict[str, Any], reference: dict[str, Any], *, new: bool = False,
) -> dict[str, Any]:
    """The metadata.json a commit writes.

    ``reference`` is the metadata the turn started from: the commit state's,
    or the base's before the first commit. A key whose staged value differs
    from it is taken from the staged copy; a key the reference has and the
    staged copy dropped is removed; every other key stays as the shared root
    has it. Server keys always stay; provenance is merged by conversation.

    With no shared metadata.json, only a new artifact (``new``) is merged:
    it takes the staged copy, whose id the commit checked, without ``title``
    and ``stableId``. An existing one is never merged without its shared
    file (the caller leaves its metadata.json alone).
    """
    if shared is None:
        if not new:
            # The reference is the pod's: it never supplies server keys.
            raise ValueError("an existing artifact's metadata.json is needed to merge into")
        return {key: value for key, value in staged.items() if key not in ("title", "stableId")}
    merged = dict(shared)
    for key, value in staged.items():
        if key in SERVER_KEYS or key == _PROVENANCE:
            continue
        if key not in reference or reference[key] != value:
            merged[key] = value
    for key in reference:
        if key not in staged and key not in SERVER_KEYS and key != _PROVENANCE:
            merged.pop(key, None)
    provenance = merge_provenance(shared.get(_PROVENANCE), staged.get(_PROVENANCE), reference.get(_PROVENANCE))
    if provenance is not None:
        merged[_PROVENANCE] = provenance
    return merged
