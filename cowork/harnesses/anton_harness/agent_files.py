"""The files a turn's agent can read, found on this server's disk: the
conversation's project, and the files attached to the conversation."""

from __future__ import annotations

import os
import stat
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path, PurePath, PurePosixPath
from uuid import UUID

from anton.core.artifacts import staging_contract as sc

from cowork.common.logger import get_logger, log_context
from cowork.common.paths import safe_join
from cowork.common.settings.app_settings import TurnQueueSettings
from cowork.db.scoped import ScopedSession, TenantScope
from cowork.db.units import run_db
from cowork.services.artifact_roots import (
    _ARTIFACTS_SUBPATH,
    CONVERSATIONS_DIRNAME,
    PROJECT_FILES_DIRNAME,
    REMOVED_DIRNAME,
    is_artifact_housekeeping,
)
from cowork.services.files import FileService, attachment_purpose
from cowork.services.project_file_view import ordinary_path

logger = get_logger(__name__)

# The folder in a conversation's folder where FileService
# .stage_conversation_attachments copies the conversation's attachments, as
# `attachments/<file_id>/<name>`, for a cloud pod to read.
STAGED_ATTACHMENTS_DIRNAME = "attachments"

# Where a cloud pod's scratchpad runs when the controller gives it an
# ephemeral workspace: a copy of the conversation's folder
# (scratchpad-controller live_pod.EPHEMERAL_WORKSPACE).
EPHEMERAL_POD_WORKING_DIR = PurePosixPath("/workspace-ephemeral")

# Where anton runs a pod's scratchpad when the controller names no workspace
# (anton.cloud_turn.session.DEFAULT_CLOUD_WORKSPACE_PATH).
DEFAULT_POD_WORKING_DIR = PurePosixPath("/workspace")

# Where a cloud pod sees its project's artifacts folder: the controller mounts
# `<project>/.anton/artifacts` there (scratchpad-controller live_pod:
# artifacts_root), and anton writes the turn's artifacts there
# (ANTON_CLOUD_ARTIFACTS_ROOT).
POD_ARTIFACTS_DIR = PurePosixPath("/project-artifacts")

# The project's artifacts folder, as a project path.
_PROJECT_ARTIFACTS_FOLDER = PurePosixPath(*_ARTIFACTS_SUBPATH)


@dataclass(frozen=True)
class _PodPlace:
    """Where a path the pod reads lands in the project: ``folder`` is the
    project folder the pod sees it in, and ``parts`` its place in that
    folder, each ``..`` kept to climb after links resolve."""

    folder: PurePosixPath
    parts: tuple[str, ...]


@dataclass(frozen=True)
class Attachment:
    """A file attached to the conversation: its id in the server's files
    store, and where the store keeps it on this server's disk."""

    file_id: str
    stored_path: str


@dataclass(frozen=True)
class NamedFile:
    """The file a path the agent's code names turns out to be, as the web UI
    can open it: ``path`` is its project-relative POSIX path, and
    ``attachment_id`` is its files-store id when it is a file attached to the
    conversation. Exactly one is set."""

    path: str | None = None
    attachment_id: str | None = None

    def __post_init__(self) -> None:
        if (self.path is None) == (self.attachment_id is None):
            raise ValueError("a named file is a project path or an attachment, not both or neither")


@dataclass(frozen=True)
class AgentFiles:
    """What a turn's agent can read, as this server finds it.

    ``project_id`` is the project the turn runs in, and ``attachments`` the
    files attached to the conversation. A turn this server runs works in the
    project root. A cloud pod's turn works in the conversation's folder in
    the project, ``pod_folder``, which the pod names by any of
    ``pod_working_dirs``. Both are empty for a turn this server runs. The pod
    also sees the project's artifacts folder at ``pod_artifacts_dir``, which
    is None when the pod's artifacts are not this project's.
    """

    project_root: Path
    project_id: str | None = None
    attachments: tuple[Attachment, ...] = ()
    pod_working_dirs: tuple[PurePosixPath, ...] = ()
    pod_folder: PurePosixPath = field(default_factory=PurePosixPath)
    pod_artifacts_dir: PurePosixPath | None = None

    @classmethod
    def on_this_server(
        cls,
        project_root: str | Path,
        *,
        project_id: UUID | str | None = None,
        attachments: Iterable[Attachment] = (),
    ) -> AgentFiles:
        """A turn this server runs: its scratchpad works in the project root
        (AntonHarness._build_chat_session tells the agent so), and the agent
        reads an attachment where the files store keeps it."""
        return cls(
            project_root=Path(project_root),
            project_id=None if project_id is None else str(project_id),
            attachments=tuple(attachments),
        )

    @classmethod
    def in_cloud_pod(
        cls,
        project_root: str | Path,
        *,
        conversation_id: UUID | str,
        workspace_rel_path: str | None,
        project_id: UUID | str | None = None,
        attachments: Iterable[Attachment] = (),
    ) -> AgentFiles:
        """A turn a cloud pod runs, in the conversation's folder, where the
        server stages its attachments for the pod to read.

        ``workspace_rel_path`` is the project's path in the organization's
        tree as the turn's job carries it to the controller, or None when it
        is unknown. The controller mounts the conversation's folder in the pod
        at ``<shared mount root>/<workspace_rel_path>/conversations/<id>``, or
        copies it to an ephemeral workspace. It mounts the project's artifacts
        folder at ``/project-artifacts``. When the path is unknown the job
        runs as the default project (turnqueue.producer
        .stream_remote_replies), so the pod's ``/project-artifacts`` is that
        project's and names none of these files.
        """
        working_dirs = [EPHEMERAL_POD_WORKING_DIR, DEFAULT_POD_WORKING_DIR]
        if workspace_rel_path:
            working_dirs.insert(0, PurePosixPath(
                TurnQueueSettings().pod_shared_mount_root,
                workspace_rel_path.lstrip("/"),
                CONVERSATIONS_DIRNAME,
                str(conversation_id),
            ))
        return cls(
            project_root=Path(project_root),
            project_id=None if project_id is None else str(project_id),
            attachments=tuple(attachments),
            pod_working_dirs=tuple(working_dirs),
            pod_folder=PurePosixPath(CONVERSATIONS_DIRNAME, str(conversation_id)),
            pod_artifacts_dir=POD_ARTIFACTS_DIR if workspace_rel_path else None,
        )

    def named_file(self, literal: str) -> NamedFile | None:
        """The file ``literal`` names, read the way the agent's OS reads it:
        one of the conversation's attachments by its files-store id, or a file
        in the agent's working directory, or a pod's artifacts folder, by its
        project path. A pod's copy of a project file names the project file.

        None when it names no file now, a place outside those folders that is
        no attachment, a file a link leads out to, or, for a pod, an
        artifact's housekeeping, which the project files routes refuse. A
        failed lookup other than a missing file is logged.
        """
        if not literal:
            return None
        try:
            return self._named_file(literal)
        except (FileNotFoundError, NotADirectoryError, ValueError):
            return None
        except OSError:
            logger.warning(
                "Could not look up a file the agent named; its figure gets no file to open",
                exc_info=True,
                extra=log_context(project_id=self.project_id),
            )
            return None

    def reported_file(self, literal: str) -> NamedFile | None:
        """named_file for a path a tool reports in the project's terms, as
        anton's generate_image does: relative to the agent's working directory,
        except that ``.anton/artifacts/...`` is the project's artifacts folder.

        On this server the two agree, the working directory being the project
        root. A cloud pod works in the conversation's folder and sees the
        project's artifacts folder at its own mount, so such a path is read
        there, and names nothing when the pod's artifacts are not this
        project's. The refusals of named_file (a ``..`` out of the folder, a
        link out of it) apply as they do to any path.
        """
        seen = PurePosixPath(literal)
        artifacts = _PROJECT_ARTIFACTS_FOLDER.parts
        if self.pod_working_dirs and not seen.is_absolute() and seen.parts[:len(artifacts)] == artifacts:
            if self.pod_artifacts_dir is None:
                return None
            literal = self.pod_artifacts_dir.joinpath(*seen.parts[len(artifacts):]).as_posix()
        return self.named_file(literal)

    def pod_project_parts(self, literal: str) -> tuple[str, ...] | None:
        """Where a path the pod names lands in the project, as path parts below
        ``project_root``, for a server that opens it one component at a time
        without following links. None for a turn this server runs, for a place
        where the pod sees nothing of the project, and for a path with a ``..``,
        which only a link-following walk could place, and for a NUL byte, which no
        path holds."""
        if not self.pod_working_dirs or not literal or "\0" in literal:
            return None
        place = self._place_in_pod(literal)
        if place is None or not place.parts or any(part in ("", ".", "..") for part in place.parts):
            return None
        return (*place.folder.parts, *place.parts)

    def adopted_path(self, literal: str) -> str | None:
        """For a path into the conversation's artifact staging folder, where a
        pod writes a new artifact as ``<slug>/<rest>`` until the server adopts
        it, the project path it has after the adoption:
        ``.anton/artifacts/<slug>/<rest>``. None for any other path, and for a
        turn this server runs."""
        parts = self.pod_project_parts(literal)
        inner = None if parts is None else self._staged_place(parts)
        return None if inner is None else _PROJECT_ARTIFACTS_FOLDER.joinpath(*inner).as_posix()

    def in_staging(self, project_path: str) -> bool:
        """Whether a project path lies in the conversation's staging folder."""
        prefix = self._staging_prefix()
        return PurePosixPath(project_path).parts[:len(prefix)] == prefix

    def _staging_prefix(self) -> tuple[str, ...]:
        return (*self.pod_folder.parts, *PurePosixPath(sc.STAGING_RELPATH).parts)

    def _staged_place(self, parts: tuple[str, ...]) -> tuple[str, ...] | None:
        prefix = self._staging_prefix()
        if parts[:len(prefix)] != prefix:
            return None
        inner = parts[len(prefix):]
        # A dot name at the top is the staging folder's own, such as its lock.
        if len(inner) < 2 or inner[0].startswith("."):
            return None
        return inner

    def _named_file(self, literal: str) -> NamedFile | None:
        """named_file, letting a failed lookup raise."""
        root = Path(os.path.realpath(self.project_root))
        if self.pod_working_dirs:
            place = self._place_in_pod(literal)
            if place is None:
                return None
            folder = place.folder
            # Resolves links and refuses a folder outside the project.
            working_dir = safe_join(root, *folder.parts)
            # Each `..` climbs from where the links before it lead, as the
            # pod's OS climbs, so the result is the file the pod read.
            target = Path(os.path.realpath(working_dir.joinpath(*place.parts)))
            # The server stages attachments in the conversation's folder only.
            attached = {
                working_dir.joinpath(
                    STAGED_ATTACHMENTS_DIRNAME, attachment.file_id, PurePath(attachment.stored_path).name,
                ): attachment.file_id
                for attachment in self.attachments
            } if folder == self.pod_folder else {}
        else:
            working_dir, folder = root, self.pod_folder
            # An absolute literal replaces the project root, and links resolve
            # before each `..` climbs, as this server's OS reads the path.
            target = Path(os.path.realpath(self.project_root / literal))
            attached = {
                Path(os.path.realpath(attachment.stored_path)): attachment.file_id
                for attachment in self.attachments
            }
        if target in attached:
            named = NamedFile(attachment_id=attached[target])
        else:
            # Any other file must be in the folder the path was read in: a pod
            # sees only its conversation's folder and the project's artifacts
            # folder, so a link out of either names a file the pod could not
            # read.
            path = _posix_path_in(target, root=working_dir)
            if path is None:
                return None
            if self.pod_working_dirs and folder == self.pod_folder:
                in_folder = PurePosixPath(path).parts
                # The conversation's copy of the project's files names the
                # project file it was copied from, which the project's
                # listing shows; the copy and what it removed are hidden
                # from the user's routes.
                if in_folder[:1] == (PROJECT_FILES_DIRNAME,):
                    return _copied_project_file(root, in_folder[1:])
                if in_folder[:1] == (REMOVED_DIRNAME,):
                    return None
            in_project = folder / path
            # Pods run the organization's turns, where the web UI gets a 404
            # for these.
            if self.pod_working_dirs and is_artifact_housekeeping(in_project.parts):
                return None
            named = NamedFile(path=in_project.as_posix())
        return named if stat.S_ISREG(os.stat(target).st_mode) else None

    def _place_in_pod(self, literal: str) -> _PodPlace | None:
        """Where the literal lands in a project folder the pod sees: its
        working directory, or the project's artifacts folder by its absolute
        mount. None when it names a place outside them: an absolute path
        elsewhere, which the pod reads from its own disk, or a ``..`` that
        climbs above the folder, where the pod sees nothing of the project."""
        seen = PurePosixPath(literal)
        folder = self.pod_folder
        if seen.is_absolute():
            if self.pod_artifacts_dir is not None and seen.is_relative_to(self.pod_artifacts_dir):
                folder, mount = _PROJECT_ARTIFACTS_FOLDER, self.pod_artifacts_dir
            else:
                mount = next((d for d in self.pod_working_dirs if seen.is_relative_to(d)), None)
                if mount is None:
                    return None
            seen = seen.relative_to(mount)
        depth = 0
        for part in seen.parts:
            depth += -1 if part == ".." else 1
            if depth < 0:
                return None
        return _PodPlace(folder=folder, parts=seen.parts)


def _posix_path_in(target: PurePath, *, root: PurePath) -> str | None:
    """``target``'s place in ``root`` with forward slashes on every OS, or
    None when it is outside ``root``. The web UI reads the path as POSIX and
    drops one with a backslash."""
    if not target.is_relative_to(root):
        return None
    return target.relative_to(root).as_posix()


def _copied_project_file(root: Path, parts: tuple[str, ...]) -> NamedFile | None:
    """The project file that a copy in the conversation's project-files
    folder was made from, by the copy's place in that folder (``parts``):
    stage_project_files copies each of the project's ordinary files there,
    keeping its folders. None unless ``parts`` make an ordinary path
    (cowork.services.project_file_view) to a regular file with one name in
    the project folder ``root``, reached through no link."""
    if not ordinary_path(parts):
        return None
    source = root.joinpath(*parts)
    if Path(os.path.realpath(source)) != source:
        return None
    info = os.lstat(source)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        return None
    return NamedFile(path="/".join(parts))


def conversation_attachments(session: ScopedSession, *, conversation_id: UUID | str) -> tuple[Attachment, ...]:
    """The files attached to the conversation that the session's user owns:
    the ones the files API serves them and FileService
    .stage_conversation_attachments copies into a pod's folder."""
    rows = FileService(session).list_file_rows(attachment_purpose(str(conversation_id)))
    return tuple(Attachment(file_id=str(row.id), stored_path=row.path) for row in rows if row.path)


async def read_conversation_attachments(
    *, conversation_id: UUID | str, scope: TenantScope,
) -> tuple[Attachment, ...]:
    """conversation_attachments, read in a database unit of its own. A failed
    read is logged and lists none, so the turn runs on and its figures name
    no attached file."""
    try:
        return await run_db(partial(conversation_attachments, conversation_id=conversation_id), scope=scope)
    except Exception:
        logger.warning(
            "Could not read the conversation's attachments; its figures name no attached file",
            exc_info=True,
            extra=log_context(conversation_id=conversation_id),
        )
        return ()
