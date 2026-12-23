"""Builders for a conversation's artifact staging folder and a project's
shared artifacts root, as a pod leaves them."""
from __future__ import annotations

import json
from pathlib import Path
from uuid import UUID

from cowork.services.artifact_staging_read import staging_names


def staging_root(project: Path, conversation_id: UUID) -> Path:
    return Path(project).joinpath(*staging_names(conversation_id))


def kept_root(project: Path, conversation_id: UUID) -> Path:
    """Where a refused staged folder is moved: the conversation's files."""
    return Path(project).joinpath(*staging_names(conversation_id)[:2], "not-saved-artifacts")


def shared_root(project: Path) -> Path:
    root = Path(project) / ".anton" / "artifacts"
    root.mkdir(parents=True, exist_ok=True)
    return root


def write_files(folder: Path, files: dict[str, bytes]) -> None:
    for relpath, data in files.items():
        path = folder / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def metadata(slug: str, *, name: str = "Report", conversation: str = "conv-a", **extra) -> dict:
    """A slug ending in an 8-hex id suffix (or that suffix and a collision
    counter, `-<id8>-2`) gets the canonical 32-hex id a new artifact must
    carry; any other slug a short id like an older artifact's."""
    parts = slug.split("-")

    def hex8(part: str) -> bool:
        return len(part) == 8 and all(c in "0123456789abcdef" for c in part)

    if len(parts) > 1 and hex8(parts[-1]):
        artifact_id = parts[-1] + "0" * 24
    elif len(parts) > 2 and parts[-1].isdigit() and hex8(parts[-2]):
        artifact_id = parts[-2] + "0" * 24
    else:
        artifact_id = "a1b2c3d4"
    return {
        "id": artifact_id, "slug": slug, "name": name, "type": "document", "primary": "index.html",
        "provenance": [{"conversation": conversation}], **extra,
    }


def shared_artifact(project: Path, slug: str, files: dict[str, bytes], meta: dict | None = None) -> Path:
    folder = shared_root(project) / slug
    folder.mkdir(parents=True)
    write_files(folder, files)
    (folder / "metadata.json").write_text(json.dumps(meta or metadata(slug)))
    return folder


def stage(project: Path, conversation_id: UUID, slug: str, files: dict[str, bytes], *, meta: dict | None = None) -> Path:
    """A new artifact's staged folder with its metadata.json."""
    folder = staging_root(project, conversation_id) / slug
    folder.mkdir(parents=True)
    write_files(folder, files)
    (folder / "metadata.json").write_text(json.dumps(meta if meta is not None else metadata(slug)))
    return folder
