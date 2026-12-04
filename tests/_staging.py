"""Builders for a conversation's artifact staging folder and a project's shared
artifacts root, as the pod and earlier commits leave them."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from uuid import UUID

from anton.core.artifacts import staging_contract as sc


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def staging_root(project: Path, conversation_id: UUID) -> Path:
    return Path(project) / "conversations" / str(conversation_id) / sc.STAGING_RELPATH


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


def stage(
    project: Path, conversation_id: UUID, slug: str, files: dict[str, bytes], *,
    kind: str = "checkout", base_files: dict[str, str] | None = None, meta: dict | None = None,
    base_meta: dict | None = None, marker: str = "",
) -> Path:
    """A staged folder with its manifest marker and base file."""
    root = staging_root(project, conversation_id)
    folder = root / slug
    folder.mkdir(parents=True)
    write_files(folder, files)
    meta = meta if meta is not None else metadata(slug)
    (folder / "metadata.json").write_text(json.dumps(meta))
    (root / sc.MANIFEST_DIRNAME).mkdir(exist_ok=True)
    (root / sc.MANIFEST_DIRNAME / slug).write_text(marker)
    (root / sc.BASE_DIRNAME).mkdir(exist_ok=True)
    base = {
        "version": sc.STATE_FORMAT_VERSION, "kind": kind,
        "files": base_files if base_files is not None else {},
        "metadata": base_meta if base_meta is not None else meta,
    }
    (root / sc.BASE_DIRNAME / f"{slug}.json").write_text(json.dumps(base))
    return folder


def checkout(project: Path, conversation_id: UUID, slug: str) -> Path:
    """Copy a shared artifact into staging the way anton's checkout does."""
    source = shared_root(project) / slug
    files = {
        str(path.relative_to(source)): path.read_bytes()
        for path in source.rglob("*")
        if path.is_file() and not sc.is_commit_protected(path.relative_to(source).parts)
    }
    base_files = {relpath: sha(data) for relpath, data in files.items()}
    meta = json.loads(files.pop("metadata.json"))
    # anton's base hashes metadata.json too; the commit leaves that entry alone.
    return stage(
        project, conversation_id, slug, files, kind=sc.BASE_KIND_CHECKOUT,
        base_files=base_files, meta=meta, base_meta=meta,
    )
