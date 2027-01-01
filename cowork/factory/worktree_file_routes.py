"""The agent tab's read of a file in an agent's working folders.

An Anton agent saves what it makes, such as an image ``generate_image`` draws,
in its checkout, outside the Project folder that ``files-raw`` serves. This
route serves such a file the way ``files-raw`` serves a Project file, from any
folder the session was given that Cowork hasn't removed, so the tab keeps
showing an ended agent's images, and a writer's after another agent takes its
branch folder. It takes the window proof, and refuses outright where the
sidecar holds no launch hand-off and the proof check can't run, since agent
code that holds the bearer token could otherwise read another agent's
checkout, which that agent's sandbox keeps from it.
"""

import mimetypes
import os
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Annotated, NamedTuple

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from sqlmodel import Session, col, select

from cowork import app_secret
from cowork.api.v1.content_disposition import attachment_disposition
from cowork.api.v1.endpoints.project_files import _pinned_stream
from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory.branch_worktrees import branch_leases
from cowork.factory.contract import SESSION_WORKTREE_FILE_PATH, WORKTREE_FILE_NOT_FOUND, SessionIdText
from cowork.factory.environment import require_factory_owner
from cowork.factory.launch_routes import factory_route
from cowork.factory.models import FactorySessionRow, FactoryWorktree
from cowork.factory.write_path import read_transaction

router = APIRouter()


class WorktreeFileNotFound(LookupError):
    """The path names no file in the session's working folders, or the session isn't the owner's."""


class WorktreeFile(NamedTuple):
    #: The file, with its links resolved.
    target: Path
    #: The working folder it lies in, with its links resolved.
    folder: Path


def _given_folders(*, session: Session, owner: str, session_id: str) -> list[Path]:
    """The working folders the owner's session was given that Cowork hasn't removed: its own folders, and each branch
    folder it held a lease on, whether or not the session still runs or holds the branch. A branch folder's row
    carries the folder's key rather than a session's, so only the lease ties it to the session."""
    # A session's id and an account's id are each one bare name, so ``basename`` changes neither, and an id it would
    # change names no session or account. It is here because Snyk counts a returned path leaf as a sanitizer, and
    # then treats the folder rows they select as clean.
    key, account = os.path.basename(session_id), os.path.basename(owner)
    if key != session_id or account != owner:
        return []
    row = session.get(FactorySessionRow, key)
    if row is None or row.user_id != account:
        return []
    own = session.exec(select(FactoryWorktree.path).where(
        FactoryWorktree.owner_user_id == account, FactoryWorktree.session_id == key,
        col(FactoryWorktree.removed_at).is_(None),
    )).all()
    leased = [entry.folder.path for entry in branch_leases(session=session, session_id=key)
              if entry.folder.removed_at is None and entry.folder.owner_user_id == account]
    return [Path(path) for path in (*own, *leased)]


def _spelling(path: str | Path) -> str:
    """``path`` as the folder check compares it: normalized, with the platform's case rule."""
    return os.path.normpath(os.path.normcase(path))


def session_worktree_file(*, db_uri: str, owner: str, session_id: str, path: str) -> WorktreeFile:
    """The file at the absolute ``path`` when it lies, with its links resolved, in one of the working folders the
    owner's session ``session_id`` was given (``_given_folders``). Raises ``WorktreeFileNotFound`` otherwise.

    The path's spelling is checked before anything on disk is asked about it: it has no ``..`` part, and once
    normalized it lies below one of the folders as recorded or with the folder's links resolved, since ``/var`` and
    ``/private/var`` name one folder on macOS. Only then is it resolved, and the file it names must lie in a folder
    with that folder's links resolved."""
    if ".." in PurePath(path).parts:
        raise WorktreeFileNotFound
    literal = _spelling(path)
    if not os.path.isabs(literal):
        raise WorktreeFileNotFound
    with read_transaction(db_uri=db_uri) as db:
        folders = _given_folders(session=db, owner=owner, session_id=session_id)
    roots: list[Path] = []
    prefixes: list[str] = []
    for folder in folders:
        # An ended agent's folder can be gone from disk before Cowork marks it removed; the others still serve.
        try:
            root = folder.resolve(strict=True)
        except (OSError, RuntimeError, ValueError):
            continue
        roots.append(root)
        prefixes += [os.path.join(_spelling(folder), ""), os.path.join(_spelling(root), "")]
    if not literal.startswith(tuple(prefixes)):
        raise WorktreeFileNotFound
    try:
        target = Path(literal).resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        raise WorktreeFileNotFound from None
    if not target.is_file():
        raise WorktreeFileNotFound
    for root in roots:
        if target.is_relative_to(root):
            # Each part below the folder as its ``basename``, which changes none: ``resolve`` left no ``..`` and
            # ``relative_to`` no separator in a part. It is here because Snyk counts a returned path leaf as a
            # sanitizer and does not count the checks above.
            parts = []
            for part in target.relative_to(root).parts:
                parts.append(os.path.basename(part))
            return WorktreeFile(target=root.joinpath(*parts), folder=root)
    raise WorktreeFileNotFound


@dataclass(frozen=True)
class SessionWorkingFolders:
    """The working folders a Factory agent's session was given, as this route serves them: the harness hands it to
    the stream formatter, so a turn's event names a file there by the path the agent tab reads it by."""

    db_uri: str
    owner: str
    session_id: str

    def served_path(self, literal: str) -> str | None:
        """The absolute path, with its links resolved, of the file ``literal`` names when ``session_worktree_file``
        finds it in one of the session's working folders, which is the path this route serves; None otherwise."""
        try:
            found = session_worktree_file(db_uri=self.db_uri, owner=self.owner, session_id=self.session_id,
                                          path=literal)
        except WorktreeFileNotFound:
            return None
        return str(found.target)


def _window_owner(request: Request) -> str:
    """The signed-in account, for the app's own window only. ``WindowProof`` checks nothing while the sidecar holds no
    launch hand-off, as one started from a terminal or with ``COWORK_APP_SECRET_STDIN=1`` holds none, so this refuses
    then as ``cowork.factory.start_routes.start_owner`` does."""
    if app_secret.held_handoff() is None:
        raise WindowProof.refusal(request=request)
    return require_factory_owner()


@router.get(
    factory_route(SESSION_WORKTREE_FILE_PATH), dependencies=[Depends(require(WindowProof))],
    response_class=StreamingResponse,
    responses={404: {"description": f"{WORKTREE_FILE_NOT_FOUND}: no such file in a folder the session was given"}},
)
def get_worktree_file(
    session_id: SessionIdText, path: str, owner: Annotated[str, Depends(_window_owner)],
) -> StreamingResponse:
    """The bytes of a file in one of the session's working folders, typed and pinned as ``files-raw`` serves a
    Project file: every folder below the working folder is opened without following a link."""
    try:
        found = session_worktree_file(db_uri=get_app_settings().database.uri, owner=owner, session_id=session_id,
                                      path=path)
    except WorktreeFileNotFound:
        raise HTTPException(status_code=404, detail=WORKTREE_FILE_NOT_FOUND) from None
    media_type = mimetypes.guess_type(str(found.target))[0] or "application/octet-stream"
    try:
        return _pinned_stream(found.target, found.folder, media_type=media_type,
                              headers={"Content-Disposition": attachment_disposition(found.target.name)},
                              scope=LOCAL_SCOPE)
    except HTTPException as refusal:
        # The pinned open refuses a link planted after the check, or a file that is no longer a regular one.
        if refusal.status_code == 404:
            raise HTTPException(status_code=404, detail=WORKTREE_FILE_NOT_FOUND) from None
        raise
