"""Read a question's conflict markers from the asking session's own workspaces."""

import errno
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from pydantic import BaseModel
from sqlalchemy import and_, or_
from sqlmodel import Session, col, select

from cowork.common.paths import O_NOFOLLOW, O_NONBLOCK, dir_open, opened_subdir_nofollow
from cowork.factory.ask_answers import AskError
from cowork.factory.models import AskRow, FactoryBranchLease, FactoryHostedTab, FactoryWorkItemRepositoryRow, FactoryWorktree
from cowork.factory.session_launches import active_launch_in_transaction
from cowork.factory.write_path import read_transaction


class ConflictFile(BaseModel):
    path: str
    repository: str
    hunks: str
    incomplete: bool = False


class QuestionHunks(BaseModel):
    files: list[ConflictFile]


HUNK_BYTES_PER_FILE = 8 * 1024
SCAN_BYTES_PER_FILE = 4 * 1024 * 1024


@dataclass(frozen=True)
class QuestionWorkspaces:
    primary: Path
    repositories: dict[Path, str]


def _hosted_roots(db: Session, ask: AskRow, launch_seq: int) -> QuestionWorkspaces | None:
    tab = db.get(FactoryHostedTab, ask.session_id)
    if (tab is None or tab.launch_seq != launch_seq or tab.user_id != ask.user_id or tab.project_id != ask.project_id
            or tab.work_item_id != ask.work_item_id or tab.harness != ask.harness):
        return None
    roots = {Path(path): Path(path).name for path in [tab.cwd, *tab.extra_dirs]}
    rows = db.exec(select(FactoryWorktree, FactoryWorkItemRepositoryRow.repo).outerjoin(
        FactoryWorkItemRepositoryRow, and_(
            FactoryWorkItemRepositoryRow.work_item_id == FactoryWorktree.work_item_id,
            FactoryWorkItemRepositoryRow.resource_id == FactoryWorktree.resource_id,
        ),
    ).where(FactoryWorktree.owner_user_id == ask.user_id, or_(
        FactoryWorktree.session_id == ask.session_id,
        # A writer's branch folders carry the branch's key, so find them through its leases.
        col(FactoryWorktree.id).in_(select(FactoryBranchLease.worktree_id).where(FactoryBranchLease.session_id == ask.session_id)),
    )))
    for workspace, repository in rows:
        path = Path(workspace.path)
        if path in roots:
            if workspace.removed_at is not None:
                del roots[path]
            elif repository:
                roots[path] = repository
    return QuestionWorkspaces(Path(tab.cwd), roots)


def _engine_roots(session_id: str, project_id: str) -> QuestionWorkspaces | None:
    from cowork.coding.service import get_coding_service

    try:
        task = get_coding_service().get_session(session_id)
    except KeyError:
        return None
    if (task.id != session_id or task.project_id != project_id or task.engine_id != "codex"
            or not task.computer_is_local or not task.workspace_path or task.workspace_released_at is not None):
        return None
    # additional_dirs may include folders added separately from the prepared project resources.
    roots = {Path(task.workspace_path): Path(task.source_path).name}
    roots.update({Path(item.workspace_path): item.folder_name for item in task.workspaces if item.workspace_path})
    return QuestionWorkspaces(Path(task.workspace_path), roots)


def _conflicts(stream: BinaryIO, length: int) -> tuple[str, bool]:
    """Scan a bounded prefix, including output only from blocks whose closing marker was read."""
    result = bytearray()
    block: bytearray | None = None
    at_line_start = True
    closing = False
    remaining = min(length, SCAN_BYTES_PER_FILE)
    incomplete = length > remaining
    block_clipped = False
    while remaining > 0:
        part = stream.readline(min(remaining, HUNK_BYTES_PER_FILE))
        if not part:
            break
        remaining -= len(part)
        length -= len(part)
        if at_line_start:
            if part.startswith(b"<<<<<<<"):
                block = bytearray()
                block_clipped = False
            closing = part.startswith(b">>>>>>>")
        if block is not None:
            room = HUNK_BYTES_PER_FILE - len(result) - len(block)
            block.extend(part[:room])
            block_clipped |= len(part) > room
            if closing and (part.endswith(b"\n") or length == 0):
                result.extend(block)
                block = None
                if len(result) == HUNK_BYTES_PER_FILE:
                    incomplete = block_clipped or length > 0
                    break
        at_line_start = part.endswith(b"\n")
    return result.decode("utf-8", errors="ignore"), incomplete


@contextmanager
def _open_file(path: Path) -> Iterator[BinaryIO]:
    if os.name == "nt":
        from cowork.factory.windows_hunk_file import open_workspace_file

        with open_workspace_file(path) as stream:
            yield stream
        return
    with opened_subdir_nofollow(path.anchor, *path.parts[1:-1]) as folder:
        if folder.fd is None:
            raise PermissionError
        fd = dir_open(folder, path.name, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            yield stream


def _read_file(name: str, roots: QuestionWorkspaces) -> ConflictFile:
    path = Path(name)
    if not path.is_absolute():
        if roots.primary not in roots.repositories:
            raise FileNotFoundError(errno.ENOENT, "The primary workspace is unavailable")
        path = roots.primary / path
    matches = [root for root in roots.repositories if root.is_absolute() and path.is_relative_to(root)]
    if not matches:
        raise PermissionError
    root = max(matches, key=lambda candidate: len(candidate.parts))
    if os.name == "nt":
        # Only ordinary workspace entries can name a conflict file. Windows
        # also interprets device names and alternate data streams as paths.
        for part in path.relative_to(root).parts:
            if part != ".." and (":" in part or part.endswith((".", " ")) or Path(part).is_reserved()):
                raise PermissionError("Question file name is not an ordinary workspace entry")
    # On macOS /var is a system link to /private/var. All components below the
    # system prefix (on Windows, below the drive or share) stay fixed.
    prefix_length = 1 if os.name == "nt" else 2
    prefix = Path(*root.parts[:prefix_length]).resolve(strict=True)
    allowed = prefix.joinpath(*root.parts[prefix_length:])
    resolved = Path(os.path.realpath(path, strict=True))
    if resolved == allowed or not resolved.is_relative_to(allowed):
        raise PermissionError
    with _open_file(allowed / resolved.relative_to(allowed)) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise PermissionError
        hunks, incomplete = _conflicts(stream, info.st_size)
    return ConflictFile(path=name, repository=roots.repositories[root], hunks=hunks, incomplete=incomplete)


def read_question_hunks(*, db_uri: str, owner: str, ask_id: str) -> QuestionHunks:
    # Every question this reads has an MCP question's id, ``mcp-question-`` and a
    # digest (mcp_questions.QuestionRequest.ask_id), so ``basename`` changes none,
    # and an id it would change names no question here. Snyk counts a returned
    # path leaf as a sanitizer, and then treats the row it selects, whose files
    # become paths, as clean.
    key = os.path.basename(ask_id)
    if key != ask_id:
        raise AskError(status_code=404, body={"detail": "Question not found"})
    with read_transaction(db_uri=db_uri) as db:
        ask = db.get(AskRow, key)
        if (ask is None or ask.user_id != owner or ask.kind != "question" or ask.source != "mcp"
                or ask.harness not in {"claude_code", "codex_tab", "codex_engine"} or not ask.session_id or ask.secret):
            raise AskError(status_code=404, body={"detail": "Question not found"})
        session_id, project_id = ask.session_id, ask.project_id
        launch = active_launch_in_transaction(session=db, session_id=session_id)
        if (launch is None or launch.seq >= ask.opened_seq or launch.user_id != owner
                or launch.project_id != project_id or launch.work_item_id != ask.work_item_id or launch.harness != ask.harness):
            raise AskError(status_code=404, body={"detail": "Question workspace unavailable"})
        launch_seq = launch.seq
        files = list(dict.fromkeys(ask.files))
        if not files:
            return QuestionHunks(files=[])
        engine = ask.harness == "codex_engine"
        roots = None if engine else _hosted_roots(db, ask, launch_seq)
    if engine:
        roots = _engine_roots(session_id, project_id)
    if roots is None or not roots.repositories:
        raise AskError(status_code=404, body={"detail": "Question workspace unavailable"})
    readable = []
    refused = False
    for name in files:
        try:
            readable.append(_read_file(name, roots))
        except (PermissionError, ValueError):
            refused = True
        except OSError as error:
            if error.errno not in (errno.ELOOP, errno.ENOENT, errno.ENOTDIR, errno.ENAMETOOLONG, errno.EISDIR,
                                   errno.ENXIO, errno.ENODEV):
                raise
    if not readable and refused:
        raise AskError(status_code=403, body={"detail": "Question file outside the available workspaces"}) from None
    if not readable:
        raise AskError(status_code=404, body={"detail": "Question file unavailable"})
    # Filesystem and Code reads may overlap another launch. Verify the generation again in a fresh snapshot.
    with read_transaction(db_uri=db_uri) as db:
        current = active_launch_in_transaction(session=db, session_id=session_id)
        if current is None or current.seq != launch_seq:
            raise AskError(status_code=404, body={"detail": "Question workspace unavailable"})
    return QuestionHunks(files=readable)
