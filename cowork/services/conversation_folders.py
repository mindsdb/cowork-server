"""Working folders a user attaches to a desktop chat.

A working folder is a local directory the agent is told it may read and write
in, besides the chat's project. These rules decide what the agent is offered;
the desktop sandbox, when on, decides what its code can reach. They are checked
again every time a folder is used, because the folder on disk can change after
it was attached.

On a Mac with the desktop sandbox on, another of the person's projects, or a
folder inside one, can be a working folder too, even in Cowork's own data: the
sandbox keeps that project's memory, chats and skills closed.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

from sqlalchemy.exc import IntegrityError

from cowork.common.logger import get_logger
from cowork.common.paths import cowork_home
from cowork.common.private_stores import private_stores
from cowork.common.settings.app_settings import TurnQueueSettings, get_app_settings
from cowork.db.scoped import ScopedSession
from cowork.desktop_sandbox import takes_project_grants
from cowork.models.conversation import Conversation
from cowork.models.conversation_folder import ConversationFolder
from cowork.models.project import Project
from cowork.services.conversations import ConversationService
from cowork.services.project_access import visible_projects

logger = get_logger(__name__)

MAX_FOLDERS_PER_CONVERSATION = 16
_MAX_PATH_LENGTH = 1024

_NOT_AVAILABLE = "Working folders are only available in the desktop app"
_NOT_A_FOLDER = "Choose an existing local folder"
_APP_DATA = "Choose a folder that does not hold Cowork's own data"
_IN_PROJECT = "This folder is already part of the chat's project"


class FolderRefused(ValueError):
    """The folder cannot be a working folder; the message is shown to the user."""


class FolderAlreadyAttached(ValueError):
    """The chat already has this folder."""


class FolderLimitReached(ValueError):
    """The chat already has the maximum number of working folders."""


class FolderNotFound(LookupError):
    """No such chat for the caller, or no such folder on that chat."""


def _comparable(path: Path) -> Path:
    """`path` in the form two paths are compared in.

    macOS volumes are case-insensitive by default and `resolve()` keeps the
    caller's case, so `/Users/x/.COWORK` would otherwise slip past `.cowork`.
    """
    if sys.platform == "darwin":
        return Path(str(path).casefold())
    return path


def _overlaps(a: Path, b: Path) -> bool:
    """True when `a` and `b` are the same folder or one contains the other."""
    return a == b or b in a.parents or a in b.parents


def _comparable_location(raw: str | Path) -> Path:
    """`raw` resolved for comparison, or as configured when it cannot resolve.

    Falling back rather than dropping the location keeps a check that cannot
    resolve its root failing closed; the failure is logged.
    """
    path = Path(raw).expanduser()
    try:
        return _comparable(path.resolve(strict=False))
    except (OSError, RuntimeError):
        logger.warning("Could not resolve %s; comparing it as configured", path, exc_info=True)
        return _comparable(path.absolute())


#: The folders inside a project the desktop sandbox never opens to another
#: project's chat (anton's ``WITHHELD_NAMES``), in `_comparable` (folded) form.
_WITHHELD_NAMES = frozenset({".anton", "conversations", "skills"})


def project_folders_open() -> bool:
    """Whether another project's folder can be a working folder: a Mac whose desktop
    sandbox is on and whose anton can grant it, else every read in it would be refused."""
    return takes_project_grants()


def _other_project(candidate: Path, own: Path | None, projects: list[Path]) -> Path | None:
    """The project folder, not the chat's own, that `candidate` is or is inside, or None.

    All paths are in `_comparable` form, so letter case is already folded.
    """
    for project in projects:
        if project != own and (candidate == project or project in candidate.parents):
            return project
    return None


def _project_folder_refusal(candidate: Path, project: Path, own: Path | None, projects: list[Path]) -> str | None:
    """Why `candidate`, at or inside another `project`'s folder, can't be a working folder, or None.

    Refused: a folder in the chat's own project, one at or below a withheld
    name, one holding another project (the chat's own included), and one that
    is or holds a folder of Cowork's own data.
    """
    if own is not None and (candidate == own or own in candidate.parents):
        return _IN_PROJECT
    below = candidate.relative_to(project).parts
    if any(part in _WITHHELD_NAMES for part in below):
        return _APP_DATA
    if any(other != project and candidate in other.parents for other in projects):
        return _APP_DATA
    if any(candidate == root or candidate in root.parents for root in _store_roots()):
        return _APP_DATA
    return None


def _store_roots() -> list[Path]:
    raw = [cowork_home(), get_app_settings().coding.root_dir, Path.home() / ".anton", *private_stores()]
    return [_comparable_location(item) for item in raw]


def _unavailable_reason() -> str | None:
    """Why this deployment cannot offer working folders, if it cannot.

    Checked before touching the filesystem: an org deployment does not run on
    the caller's machine, and a remote turn runs in a pod that never sees it.
    """
    if get_app_settings().tenancy_mode == "org" or TurnQueueSettings().is_remote:
        return _NOT_AVAILABLE
    return None


def resolve_folder(raw_path: str, project_path: str | None, project_paths: Iterable[str] = ()) -> Path:
    """The resolved folder `raw_path` names, if it may be a working folder.

    Inputs: the requested path, the chat's project folder, and the folders of
    the person's projects (`ConversationFolderService.project_paths`), which
    count only where `project_folders_open`. Output: the resolved absolute
    path. Raises `FolderRefused` with the user-facing reason otherwise. Reads
    the filesystem; writes nothing.
    """
    return _resolve(raw_path, project_path, project_paths)[0]


def project_folder(raw_path: str, project_path: str | None, project_paths: Iterable[str] = ()) -> Path | None:
    """The resolved folder when `raw_path` is accepted as another project's folder, or one inside it.

    The desktop sandbox grants that resolved path, the one these rules
    checked, read and write; any other working folder stays as the platform's
    sandbox leaves it. Same inputs as `resolve_folder`; None for an ordinary
    or a refused folder.
    """
    try:
        resolved, is_project = _resolve(raw_path, project_path, project_paths)
    except FolderRefused:
        return None
    return resolved if is_project else None


def _resolve(raw_path: str, project_path: str | None, project_paths: Iterable[str]) -> tuple[Path, bool]:
    """`resolve_folder`'s folder, and whether it was accepted as another project's folder."""
    reason = _unavailable_reason()
    if reason is not None:
        raise FolderRefused(reason)
    path = Path(raw_path)
    if "\x00" in raw_path or not path.is_absolute():
        raise FolderRefused(_NOT_A_FOLDER)
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise FolderRefused(_NOT_A_FOLDER) from exc
    if not resolved.is_dir() or len(str(resolved)) > _MAX_PATH_LENGTH:
        raise FolderRefused(_NOT_A_FOLDER)
    candidate = _comparable(resolved)
    if project_folders_open():
        own = _comparable_location(project_path) if project_path else None
        projects = [_comparable_location(path) for path in project_paths]
        project = _other_project(candidate, own, projects)
        if project is not None:
            reason = _project_folder_refusal(candidate, project, own, projects)
            if reason is not None:
                raise FolderRefused(reason)
            return resolved, True
    if any(_overlaps(candidate, root) for root in _store_roots()):
        raise FolderRefused(_APP_DATA)
    if project_path:
        project = _comparable_location(project_path)
        if candidate == project or project in candidate.parents:
            raise FolderRefused(_IN_PROJECT)
    return resolved, False


def folder_refusal(raw_path: str, project_path: str | None, project_paths: Iterable[str] = ()) -> str | None:
    """The user-facing reason `raw_path` cannot be used now, or None if it can.

    Same rules as `resolve_folder`; for callers that skip a folder rather than
    report an error, such as the agent prompt and the folder list.
    """
    try:
        resolve_folder(raw_path, project_path, project_paths)
    except FolderRefused as exc:
        return str(exc)
    return None


class ConversationFolderService:
    """Attach, list and remove a chat's working folders.

    Every call first loads the chat through `ConversationService`, so a caller
    only ever reaches folders of a chat they own.
    """

    def __init__(self, session: ScopedSession) -> None:
        self.session = session

    def _conversation(self, conversation_id: UUID) -> Conversation:
        """The caller's own chat. Raises `FolderNotFound` for any other id."""
        try:
            return ConversationService(self.session).get_conversation(conversation_id)
        except ValueError as exc:
            raise FolderNotFound("Conversation not found") from exc

    def project_paths(self) -> list[str]:
        """The folders of the person's projects, for `resolve_folder`; none where they can't be working folders."""
        if not project_folders_open():
            return []
        projects = visible_projects(self.session, self.session.exec(self.session.select(Project)).all())
        return [project.path for project in projects if project.path]

    def _rows(self, conversation_id: UUID) -> list[ConversationFolder]:
        """The chat's folder rows, oldest first. The caller has checked ownership."""
        return list(
            self.session.exec(
                self.session.select(ConversationFolder)
                .where(ConversationFolder.conversation_id == conversation_id)
                .order_by(ConversationFolder.created_at, ConversationFolder.id)
            ).all()
        )

    def list_folders(self, conversation_id: UUID) -> tuple[Conversation, list[ConversationFolder]]:
        """The chat and its working folders, oldest first. Raises `FolderNotFound`."""
        conversation = self._conversation(conversation_id)
        return conversation, self._rows(conversation.id)

    def get_folder(
        self, conversation_id: UUID, folder_id: UUID
    ) -> tuple[Conversation, ConversationFolder]:
        """One folder of the chat, matched on both ids. Raises `FolderNotFound`."""
        conversation = self._conversation(conversation_id)
        row = self.session.exec(
            self.session.select(ConversationFolder).where(
                ConversationFolder.id == folder_id,
                ConversationFolder.conversation_id == conversation.id,
            )
        ).first()
        if row is None:
            raise FolderNotFound("Folder not found")
        return conversation, row

    def add_folder(self, conversation_id: UUID, raw_path: str) -> ConversationFolder:
        """Attach `raw_path` to the chat and commit.

        Raises `FolderNotFound`, `FolderRefused`, `FolderAlreadyAttached` or
        `FolderLimitReached`. Two concurrent adds of different folders can both
        pass the limit check; the unique index only settles duplicates.
        """
        conversation = self._conversation(conversation_id)
        project_path = conversation.project.path if conversation.project else None
        resolved = resolve_folder(raw_path, project_path, self.project_paths())
        existing = self._rows(conversation.id)
        key = _comparable(resolved)
        if any(_comparable(Path(row.path)) == key for row in existing):
            raise FolderAlreadyAttached("This folder is already attached to the chat")
        if len(existing) >= MAX_FOLDERS_PER_CONVERSATION:
            raise FolderLimitReached(
                f"A chat can have up to {MAX_FOLDERS_PER_CONVERSATION} working folders"
            )
        # Set here rather than by the column default, which SQLite stores to
        # the second: two folders added in one second would list in id order.
        row = ConversationFolder(
            conversation_id=conversation.id,
            path=str(resolved),
            created_at=datetime.now(timezone.utc),
        )
        self.session.add(row)
        try:
            self.session.commit()
        except IntegrityError as exc:
            self.session.rollback()
            raise FolderAlreadyAttached("This folder is already attached to the chat") from exc
        self.session.refresh(row)
        return row

    def remove_folder(self, conversation_id: UUID, folder_id: UUID) -> None:
        """Detach one folder from the chat and commit. Raises `FolderNotFound`."""
        _conversation, row = self.get_folder(conversation_id, folder_id)
        self.session.delete(row)
        self.session.commit()
