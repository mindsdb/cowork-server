"""Verify the folder and project selected by this sidecar's desktop main process."""

import hmac
from uuid import UUID

from fastapi import HTTPException, Request

from cowork import app_secret

FOLDER_GRANT_HEADER = "X-Cowork-Repository-Folder-Grant"


def folder_grant(*, project_id: UUID, folder: str) -> str | None:
    handoff = app_secret.held_handoff()
    if handoff is None:
        return None
    try:
        message = f"repository-folder-import\0{project_id}\0{folder}".encode("utf-8")
    except UnicodeEncodeError:
        return None
    return hmac.digest(handoff.window_proof.encode("ascii"), message, "sha256").hex()


def require_picked_folder(*, request: Request, project_id: UUID, folder: str) -> None:
    supplied = request.headers.get(FOLDER_GRANT_HEADER, "")
    expected = folder_grant(project_id=project_id, folder=folder)
    if expected is None or not hmac.compare_digest(expected.encode("ascii"), supplied.encode()):
        raise HTTPException(status_code=403, detail="repository_folder_pick_required")
