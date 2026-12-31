from __future__ import annotations

import asyncio
import errno
import hashlib
import io
import logging
import os
import shutil
import stat
from contextlib import ExitStack, closing
from functools import partial
from pathlib import Path
from typing import BinaryIO, NamedTuple
from uuid import UUID

from fastapi import UploadFile

from cowork.common.logger import log_context
from cowork.common.paths import (
    O_NOCTTY,
    O_NOFOLLOW,
    O_NONBLOCK,
    PinnedDir,
    dir_chmod_folder,
    dir_lstat,
    dir_mkdir,
    dir_open,
    dir_rmtree,
    dir_scandir,
    dir_stat,
    dir_unlink,
    is_child_name,
    open_fd,
    open_pinned_child,
    pinned_dir,
    read_bounded,
    safe_join,
    write_all,
)
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import ScopedSession, TenantScope, scoped_storage_root
from cowork.db.units import run_db, run_efs
from cowork.models.file import File
from cowork.schemas.files import FileResponse, StoredFileContent
from cowork.services.artifact_roots import SERVER_PROJECT_FOLDERS
from cowork.services.project_file_view import OS_FILES, WalkState, walk_ordinary_files
from cowork.services.upload_types import checked_upload

logger = logging.getLogger(__name__)

#: The size of the chunks an upload is copied to storage in. A copy holds one
#: chunk in memory at a time, so its memory stays flat whatever the file's
#: size. The project file upload (_write_bytes_at_project_root in
#: cowork.api.v1.endpoints.project_files) copies in the same chunks.
UPLOAD_COPY_CHUNK_BYTES = 1024 * 1024

#: Removals of an upload's folder whose row was refused, held here until each
#: ends so the event loop keeps a reference to it.
_upload_removals: set[asyncio.Task[None]] = set()


def _remove_refused_upload(*, file_dir: Path, scope: TenantScope) -> None:
    """Remove ``file_dir`` in the background, waiting as long as it takes for
    a file store slot, so a busy or stuck mount never holds the caller's own
    error, and the folder never outlives a row that was not written."""
    removal = asyncio.ensure_future(
        run_efs(partial(shutil.rmtree, file_dir, ignore_errors=True), scope=scope, deadline=False)
    )
    _upload_removals.add(removal)
    removal.add_done_callback(_upload_removals.discard)


def unlink_file_dirs(dirs: list[Path]) -> None:
    """Best-effort removal of the per-file `<root>/<file.id>/` directories whose
    rows the caller has already committed as deleted. Log-and-continue so a
    locked file can't abort the caller's own deletion — same policy as
    move-to-project. Call this AFTER the DB delete is committed, never before:
    the row is the source of truth, so bytes must outlive an uncommitted delete.
    """
    for d in dirs:
        try:
            if d.exists():
                shutil.rmtree(d)
        except OSError:
            logger.warning("could not remove file dir %s", d, exc_info=True)


def remove_conversation_workspace_dir(
    project_path: str | Path | None, conversation_id: str | UUID
) -> None:
    """Remove ``<project>/conversations/<conv>/`` on conversation delete — the
    per-conversation workspace holding the staged attachments and instructions
    (and, in cloud, session state). Otherwise it orphans on the shared mount,
    keeping a duplicate of the very upload bytes delete_by_purpose reclaims
    (ENG-701 class). Best-effort; the id is validated so it can only ever target
    a real conversation dir. A no-op on desktop, where no such dir exists.
    """
    if project_path is None:
        return
    # Org mode only: the conversation workspace dir is a cloud artifact we
    # create. On desktop no such dir exists from our code, and a user's project
    # could coincidentally hold a `conversations/<id>/` folder — never rmtree it.
    if get_app_settings().tenancy_mode != "org":
        return
    try:
        conv_seg = str(UUID(str(conversation_id)))
    except (ValueError, TypeError):
        return
    project = Path(project_path)
    project_name = os.path.basename(project.name)
    if (
        project_name != project.name
        or project_name in {"", ".", ".."}
        or "\\" in project_name
        or "\0" in project_name
    ):
        return
    try:
        with pinned_dir(project.parent, nofollow_base=True) as parent:
            project_dir = open_pinned_child(parent, project_name)
            try:
                conversations = open_pinned_child(project_dir, "conversations")
                try:
                    try:
                        dir_rmtree(conversations, conv_seg)
                    except PermissionError:
                        # The pod took a folder's access away; give each
                        # folder left its owner's access back and remove
                        # the rest.
                        _restore_tree_access(conversations, conv_seg)
                        dir_rmtree(conversations, conv_seg)
                finally:
                    conversations.close()
            finally:
                project_dir.close()
    except FileNotFoundError:
        return
    except OSError:
        # Fields, not template values: the log formatter drops those.
        logger.warning(
            "Could not remove a deleted conversation's folder",
            exc_info=True,
            extra={"event": "conversation_folder_not_removed", **log_context(conversation_id=conv_seg)},
        )


def _restore_tree_access(parent: PinnedDir, name: str) -> None:
    """Give the folder ``name`` in ``parent``, and every folder below it,
    its owner's access back when the pod took it away (_restore_folder_mode),
    so a removal can open and empty each one. The pod runs as the server's
    user, so it can make any folder in its conversation's folder ``0o000``.

    ``os.fwalk`` opens each folder through its parent's descriptor and, with
    ``follow_symlinks=False``, never descends through a link; each mode is
    set before the walk opens that folder. A folder that goes away meanwhile
    is skipped, and one the walk can't open is left to the removal that
    follows, which raises. POSIX only, as org mode is."""
    _restore_folder_mode(parent, name)
    for path, folders, _files, folder_fd in os.fwalk(name, dir_fd=parent.fd, follow_symlinks=False):
        here = PinnedDir(folder_fd, parent.path / path)
        for folder in folders:
            try:
                _restore_folder_mode(here, folder)
            except FileNotFoundError:
                continue


def stage_project_instructions(
    project_path: str | Path, conversation_id: str | UUID, *, strict: bool = False,
) -> bool:
    """Refresh the instructions the pod reads at <workspace>/.anton/anton.md.
    False means there were no instructions, including a successful clear.
    A cloud turn requests strict staging so an error refuses the turn before
    it can read stale instructions. Older callers get a best-effort False."""
    try:
        conv_seg = str(UUID(str(conversation_id)))
        project = Path(project_path)
        if not is_child_name(project.name):
            raise ValueError("invalid project folder")
        with pinned_dir(project.parent, nofollow_base=True) as parent:
            with closing(open_pinned_child(parent, project.name)) as root:
                if root.fd is None:
                    # Windows local mode has no descriptor-relative no-follow open.
                    safe_join(project, ".anton", "anton.md")
                    safe_join(project, "conversations", conv_seg, ".anton", "anton.md")
                return _refresh_instructions(root, conv_seg)
    except (OSError, TypeError, ValueError) as error:
        if strict:
            if isinstance(error, OSError):
                raise
            raise OSError(errno.EINVAL, "invalid instructions path") from error
        logger.warning("Could not stage project instructions", exc_info=True)
        return False


def _refresh_instructions(project: PinnedDir, conv_seg: str) -> bool:
    """Open every component without following links. Restore the workspace
    and .anton folder modes before attempting to edit or clear an old copy."""
    flags = O_NOFOLLOW | O_NONBLOCK | O_NOCTTY
    with ExitStack() as stack:
        try:
            source_dir = stack.enter_context(closing(open_pinned_child(project, ".anton")))
            src = dir_open(source_dir, "anton.md", os.O_RDONLY | flags)
        except FileNotFoundError:
            src = None
        if src is not None:
            stack.callback(os.close, src)
            source = os.fstat(src)
            if not stat.S_ISREG(source.st_mode) or source.st_nlink != 1:
                raise OSError(errno.EINVAL, "expected one regular project instructions file")

        if src is not None:
            _make_dir(project, "conversations")
        try:
            conversations = stack.enter_context(closing(open_pinned_child(project, "conversations")))
            if src is not None:
                _make_dir(conversations, conv_seg)
            workspace = stack.enter_context(closing(_open_workspace_folder(conversations, conv_seg)))
            if src is not None:
                _make_dir(workspace, ".anton")
            target = stack.enter_context(closing(_open_workspace_folder(workspace, ".anton")))
            create = os.O_CREAT if src is not None else 0
            dst = dir_open(target, "anton.md", os.O_RDWR | create | flags, 0o600)
        except FileNotFoundError:
            if src is None:
                return False
            raise
        stack.callback(os.close, dst)
        before = os.fstat(dst)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise OSError(errno.EINVAL, "expected one regular staged instructions file")

        # Never unlink a staged file. A warm pod may hold the inode through
        # NFS and get ESTALE on every subsequent open if it is replaced.
        # Check the descriptor before truncating, including on a clear.
        if src is not None or before.st_size:
            os.ftruncate(dst, 0)
        if src is not None:
            # Always restage, including same-size edits in one mtime second.
            digest = hashlib.sha256()
            for chunk in read_bounded(src, source.st_size):
                write_all(dst, chunk)
                digest.update(chunk)
            os.fsync(dst)
            written = os.fstat(dst)
            os.lseek(dst, 0, os.SEEK_SET)
            check = hashlib.sha256()
            for chunk in read_bounded(dst, source.st_size):
                check.update(chunk)
            current = dir_lstat(source_dir, "anton.md")
            if (
                not os.path.samestat(source, current)
                or current.st_ctime_ns != source.st_ctime_ns
                or check.digest() != digest.digest()
                or not _folder_still_named(source_dir, project, ".anton")
            ):
                raise OSError(errno.EAGAIN, "instructions changed while staging")

        final = dir_lstat(target, "anton.md")
        if (
            not os.path.samestat(before, final)
            or final.st_nlink != 1
            or final.st_size != (source.st_size if src is not None else 0)
            or (src is not None and final.st_ctime_ns != written.st_ctime_ns)
            or not _folder_still_named(target, workspace, ".anton")
            or not _folder_still_named(workspace, conversations, conv_seg)
            or not _folder_still_named(conversations, project, "conversations")
        ):
            raise OSError(errno.EAGAIN, "staged instructions changed before dispatch")
        return src is not None


def _folder_still_named(folder: PinnedDir, parent: PinnedDir, name: str) -> bool:
    return folder.fd is None or os.path.samestat(os.fstat(folder.fd), dir_lstat(parent, name))


def project_holds_ordinary_files(project_path: str | Path) -> bool:
    """Whether a project folder holds a file a cloud turn's agent gets, by
    the rule of the copy a cloud turn reads (stage_project_files in
    cowork.services.project_file_copy): an ordinary file
    (``cowork.services.project_file_view``). A project routes as holding
    files exactly when its turn gets one, copied, or named or counted as not
    copied (a file whose path is not valid UTF-8 is counted). Stops at the
    first. A missing folder holds none; any other read error raises, and the
    caller decides."""
    try:
        state = WalkState()
        with pinned_dir(project_path) as project, closing(
            walk_ordinary_files(project, state=state)
        ) as walk:
            return next(walk, None) is not None or state.truncated
    except (FileNotFoundError, NotADirectoryError):
        return False


def project_holds_files_in_place(project_path: str | Path) -> bool:
    """Whether a project folder holds files a turn that runs in this process
    can read. Its agent works in the project folder itself, so anything
    there the user or the agent put counts: a file, or a folder with
    something in it, other than hidden ones (``.anton``), the server's own
    folders and OS files. Stops at the first. A missing folder holds none;
    any other read error raises, and the caller decides."""
    try:
        with os.scandir(project_path) as entries:
            for entry in entries:
                name = entry.name.casefold()
                if name.startswith(".") or name in SERVER_PROJECT_FOLDERS or name in OS_FILES:
                    continue
                if not entry.is_dir(follow_symlinks=False):
                    return True
                try:
                    with os.scandir(entry.path) as inner:
                        if next(inner, None) is not None:
                            return True
                except (FileNotFoundError, NotADirectoryError):
                    continue
    except (FileNotFoundError, NotADirectoryError):
        return False
    return False


def _instructions_path(project_path: str | Path) -> Path:
    """Where a project keeps its instructions for the agent."""
    return Path(project_path) / ".anton" / "anton.md"


def project_has_instructions(project_path: str | Path) -> bool:
    """Ignore the stock template. An incomplete read cannot rule out user instructions."""
    from anton.workspace import anton_md_user_text

    path = _instructions_path(project_path)
    try:
        fd = open_fd(path, os.O_RDONLY | O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
        return False
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return False
        limit = 64 * 1024
        with os.fdopen(fd, "rb", closefd=False) as stream:
            content = stream.read(limit + 1)
        return len(content) > limit or bool(anton_md_user_text(content.decode("utf-8", errors="replace")))
    finally:
        os.close(fd)


class ProjectContext(NamedTuple):
    """What a project's folder says about routing a turn."""

    #: Files the user or the agent put there, or an attachment on any turn.
    has_files: bool
    #: Project instructions, which only the agent's prompt carries.
    has_instructions: bool
    #: The folder could not be read, so neither fact is known. The turn
    #: counts as having files, and routing sends it to the agent as a router
    #: fallback (ResponsesHandler._route_request).
    unread: bool = False


def read_project_context(project_path: str | Path, *, files_known: bool, cloud: bool) -> ProjectContext:
    """Both routing facts about a project's folder in one pass on the file
    store. ``files_known`` says an attachment already counts as files, so
    the folder is not listed; ``cloud`` says the turn runs in a pod, which
    counts files by its copy's rule (project_holds_ordinary_files), and
    otherwise by what the agent reads in place
    (project_holds_files_in_place). A missing folder holds neither; any read
    error other than a missing path raises, and the caller decides."""
    holds_files = project_holds_ordinary_files if cloud else project_holds_files_in_place
    return ProjectContext(
        has_files=files_known or holds_files(project_path),
        has_instructions=project_has_instructions(project_path),
    )


def project_file_names(project_path: str | Path, *, limit: int = 30) -> list[str]:
    """Up to ``limit`` names of what the user or the agent put in a project
    folder, as paths relative to it: its files first, then those one folder
    down, skipping hidden entries (``.anton``), the server's own folders and
    OS files. A missing folder holds none. In the order the folder lists them,
    and it stops at ``limit``: every routed turn in the project reads it
    (`response_routing.context_note`), so a large folder costs no more."""
    def kept(entry: os.DirEntry) -> bool:
        name = entry.name.casefold()
        return not (name.startswith(".") or name in SERVER_PROJECT_FOLDERS or name in OS_FILES)

    names: list[str] = []
    folders: list[str] = []
    try:
        with os.scandir(project_path) as entries:
            for entry in entries:
                if len(names) >= limit:
                    break
                if not kept(entry):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    if len(folders) < limit:
                        folders.append(entry.name)
                else:
                    names.append(entry.name)
    except FileNotFoundError:
        return []
    for folder in folders:
        if len(names) >= limit:
            break
        try:
            with os.scandir(os.path.join(project_path, folder)) as inner:
                for child in inner:
                    if len(names) >= limit:
                        break
                    if kept(child):
                        names.append(f"{folder}/{child.name}" + ("/" if child.is_dir(follow_symlinks=False) else ""))
        except (FileNotFoundError, NotADirectoryError):
            continue
    return names


#: How much of the project's instructions file is read for its first line.
_INSTRUCTIONS_HEAD_BYTES = 4096


def project_instructions_line(project_path: str | Path) -> str:
    """The first non-empty line of the project's instructions
    (``.anton/anton.md``), or "" when it has none. Read without following a
    link, and only its head."""
    path = Path(project_path) / ".anton" / "anton.md"
    try:
        # Non-blocking, so a FIFO planted under the name can't stall the read.
        fd = open_fd(path, os.O_RDONLY | O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
    except OSError:
        return ""
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return ""
        head = os.read(fd, _INSTRUCTIONS_HEAD_BYTES).decode("utf-8", errors="ignore")
    except OSError:
        return ""
    finally:
        os.close(fd)
    for line in head.splitlines():
        line = line.strip().lstrip("#").strip()
        if line:
            return line
    return ""


def attachment_purpose(session_id: str) -> str:
    """Canonical purpose tag for conversation attachments. The composer
    uploads against a client-allocated conversation id, and the rail's
    Task Uploads list queries by the live conversation id — both must
    derive the tag from here or uploads strand (ENG-264).

    Keyed by the conversation/session id ONLY — never by the project name.
    The name is mutable, so embedding it stranded every attachment on a
    project rename (ENG-338) and let long names overflow the purpose column
    (ENG-333); the id is stable and fixed-width. Old-format tags
    ("attachment:{project}:{session}") are rewritten by migration
    f7d2b9e4a1c6."""
    return f"attachment:{session_id}"


def _secure_attachments_dir(conv_dir: Path, dirname: str = "attachments") -> PinnedDir | None:
    """Return a symlink-safe handle for ``<conv_dir>/attachments``.

    The worker pod mounts the conversation dir read-write, so it can replace
    ``attachments`` (or any child) with a symlink pointing into another org's
    subtree. cowork-server mounts every org, so staging or pruning *through*
    that link escapes the tenant: worst case a namespace-wide ``rmtree`` of
    every organization's data. ``safe_join`` cannot catch this, because it
    resolves the base as well as the target, so a symlinked base has already
    escaped before the containment check runs.

    Pin the conversation dir by descriptor with ``O_NOFOLLOW``, drop any symlink
    or non-directory squatting the ``attachments`` name, recreate it as a real
    directory, and hand back a handle the caller acts relative to (the same
    defence ``ProjectService`` applies to the projects root). Attachments
    staging is cowork-server-owned state, so self-healing a planted link is
    safe. The caller owns the returned handle and must ``close()`` it. ``None``
    means the dir could not be secured and the caller must not fall back to a
    path.
    """
    try:
        # The conversation dir and its `conversations` parent are cowork-server
        # state (the pod mounts INTO <conv>, it does not create it), so creating
        # them is trusted. Only the `attachments` child below is agent-reachable.
        with pinned_dir(conv_dir, create=True, nofollow_base=True) as conv:
            return _secure_workspace_child(conv, dirname)
    except OSError:
        return None


def _secure_workspace_child(parent: PinnedDir, name: str) -> PinnedDir:
    """Open the folder ``name`` in ``parent``, a folder the pod can write, as
    a pinned handle the caller must ``close()``. A link or anything else that
    is not a folder squatting the name is removed (the link only, never its
    target) and a real folder made in its place. The folder is opened by
    _open_workspace_folder, so one the pod made unreadable still opens, and a
    link planted between the check and the open raises ``OSError``."""
    try:
        st = dir_lstat(parent, name)
        if not stat.S_ISDIR(st.st_mode):
            # A symlink (S_ISLNK, never S_ISDIR under lstat) or a plain
            # file squatting the name: remove it and recreate a real dir.
            if parent.fd is not None and "\\" in name:
                # A project folder's name may hold a "\" (the copy opens its
                # folders here), an ordinary character through a descriptor.
                # dir_unlink refuses one for its path fallback, which has no
                # descriptor (is_child_name); the rest of that check holds.
                if not is_child_name(name.replace("\\", "_")):
                    raise ValueError("Unlink path must be a direct-child name")
                os.unlink(name, dir_fd=parent.fd)
            else:
                dir_unlink(parent, name)
            _make_dir(parent, name)
    except FileNotFoundError:
        _make_dir(parent, name)
    return _open_workspace_folder(parent, name)


#: The mode a folder the pod can write gets back when the pod took away any of
#: its owner's read, write or search access. The pod runs as the server's own
#: user, so it can chmod any folder in its conversation's folder, and a folder
#: it made unreadable (``0o000``) or unwritable would refuse every later turn's
#: open, copy or removal there.
_WORKSPACE_FOLDER_MODE = 0o700


def _lacks_owner_access(info: os.stat_result) -> bool:
    return info.st_mode & stat.S_IRWXU != stat.S_IRWXU


def _restore_folder_mode(parent: PinnedDir, name: str) -> os.stat_result:
    """Give the folder ``name`` in ``parent`` _WORKSPACE_FOLDER_MODE when the
    pod took its owner's access away, without opening it for reading and
    never through a link (dir_chmod_folder), and return its stat. The folder
    a later open finds may not be this one, so the caller compares their
    ``st_dev`` and ``st_ino`` (_open_workspace_folder). Anything but a folder
    is left alone, for the caller's open to refuse."""
    info = dir_lstat(parent, name)
    if parent.fd is not None and stat.S_ISDIR(info.st_mode) and _lacks_owner_access(info):
        # Windows (no descriptor) runs local mode only, with no pod.
        return dir_chmod_folder(parent, name, mode=_WORKSPACE_FOLDER_MODE)
    return info


def _open_workspace_folder(parent: PinnedDir, name: str) -> PinnedDir:
    """Open the folder ``name`` in ``parent``, a folder the pod can write, as
    a pinned handle the caller must ``close()``, giving its owner's access
    back first (_restore_folder_mode) so a folder the pod made unreadable or
    unwritable still opens and can be written. The open never follows a link,
    and must find the folder whose mode was set: one the pod swapped in
    between raises ``OSError``."""
    if parent.fd is None:
        # Windows runs local mode only, with no pod (cowork.common.paths).
        return open_pinned_child(parent, name)
    restored = _restore_folder_mode(parent, name)
    folder = open_pinned_child(parent, name)
    try:
        info = os.fstat(folder.fd)
        if (info.st_dev, info.st_ino) != (restored.st_dev, restored.st_ino):
            raise OSError(errno.EAGAIN, "the folder was replaced while its mode was restored", name)
        _own_folder(folder)
    except BaseException:
        folder.close()
        raise
    return folder


def _own_folder(folder: PinnedDir) -> None:
    """Give an open folder _WORKSPACE_FOLDER_MODE back when the pod took its
    owner's access away after it was opened."""
    if folder.fd is not None and _lacks_owner_access(os.fstat(folder.fd)):
        os.fchmod(folder.fd, _WORKSPACE_FOLDER_MODE)


def _make_dir(parent: PinnedDir, name: str) -> None:
    """Make the folder ``name``. One that appears between the check and the
    make (another staging of the same conversation, or the pod) is left to
    the open that follows, which refuses anything but a real folder."""
    try:
        dir_mkdir(parent, name)
    except FileExistsError:
        pass


# Web copies of a conversation's images, for a page (ENG-5493): a folder of
# its own beside `attachments`, so a cloud pod, which shows every file under
# `attachments/` to the model, never sees an image twice.
WEB_IMAGES_DIRNAME = "attachments-web"
# The longest side of a web copy: sharp on a full-width slide.
WEB_IMAGE_MAX_SIDE = 1920
# An image already this small (and no wider) is copied as it is.
WEB_IMAGE_KEEP_BYTES = 600 * 1024
_WEB_IMAGE_MAX_PIXELS = 60_000_000
_WEB_IMAGE_FORMATS = {"PNG", "JPEG", "WEBP"}


def web_image_name(file_id: UUID | str, name: str, *, converted: bool) -> str:
    """The web copy's file name: the upload's stem and the start of its id, so
    two pasted screenshots both called `image.png` never share a name once
    anton's page builder copies them next to the page."""
    leaf = Path(name).name or "image"
    stem, suffix = Path(leaf).stem or "image", Path(leaf).suffix.lower() or ".png"
    short = str(file_id).replace("-", "")[:8]
    return f"{stem}-{short}{'.webp' if converted else suffix}"


def _web_image_bytes(src: Path, size: int) -> tuple[bytes, bool] | None:
    """The web copy of the image at *src* and whether it was converted, or None
    when it isn't an image worth a copy (not PNG/JPEG/WebP, animated, unreadable).

    Small images are kept byte for byte. Larger ones are scaled to
    WEB_IMAGE_MAX_SIDE and saved as WebP: anton embeds a page's attached images
    in the page, at most about 6 MB of text in all, and a retina screenshot
    alone can pass that, so it was dropped ("NOT available").
    """
    from PIL import Image

    try:
        with Image.open(src) as im:
            if im.format not in _WEB_IMAGE_FORMATS or getattr(im, "is_animated", False):
                return None
            if im.width * im.height > _WEB_IMAGE_MAX_PIXELS:
                return None
            if size <= WEB_IMAGE_KEEP_BYTES and max(im.size) <= WEB_IMAGE_MAX_SIDE:
                return src.read_bytes(), False
            im.load()
            frame = im.convert("RGBA") if im.mode in ("P", "LA", "RGBA") else im.convert("RGB")
            frame.thumbnail((WEB_IMAGE_MAX_SIDE, WEB_IMAGE_MAX_SIDE), Image.Resampling.LANCZOS)
            out = io.BytesIO()
            frame.save(out, format="WEBP", quality=88, method=4)
            data = out.getvalue()
    except Exception:
        logger.warning("could not make a web copy of an attached image", exc_info=True)
        return None
    return data, True


def _existing_web_copy(web: PinnedDir, file_id: str) -> str | None:
    """The name of the web copy already in ``<web>/<file_id>/``, if one is."""
    try:
        st = dir_lstat(web, file_id)
    except FileNotFoundError:
        return None
    if not stat.S_ISDIR(st.st_mode):
        dir_unlink(web, file_id)
        return None
    id_dir = open_pinned_child(web, file_id)
    try:
        for entry in dir_scandir(id_dir):
            if entry.is_file(follow_symlinks=False):
                return entry.name
    finally:
        id_dir.close()
    return None


def _write_web_copy(web: PinnedDir, file_id: str, name: str, data: bytes) -> None:
    """Write *data* to ``<web>/<file_id>/<name>`` without following a link."""
    try:
        dir_mkdir(web, file_id)
    except FileExistsError:
        pass
    id_dir = open_pinned_child(web, file_id)
    try:
        fd = dir_open(id_dir, name, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | O_NOFOLLOW, 0o600)
        with open(fd, "wb") as dst:
            dst.write(data)
    finally:
        id_dir.close()


def staged_attachment_path(
    project_path: str | Path, conversation_id: UUID | str, file_id: UUID | str, name: str
) -> Path | None:
    """Where ``FileService.stage_conversation_attachments`` puts an attachment
    in the project: ``<project>/conversations/<conv>/attachments/<file_id>/<name>``.
    None for an id that isn't one, so no segment can be ``..``."""
    try:
        conv_seg = str(UUID(str(conversation_id)))
        file_seg = str(UUID(str(file_id)))
    except (ValueError, TypeError):
        return None
    leaf = Path(name).name
    if not leaf or leaf in {".", ".."}:
        return None
    return Path(project_path) / "conversations" / conv_seg / "attachments" / file_seg / leaf


def _stage_attachment(
    attach: PinnedDir, file_id: str, name: str, src: Path, size: int
) -> None:
    """Copy *src* to ``<attachments>/<file_id>/<name>`` relative to *attach*.

    Never follows a symlink the pod may have planted for the per-id directory or
    the file name (``O_NOFOLLOW`` on every component the agent can reach). Skips
    a copy already present at the right size so the caller stays idempotent.
    """
    id_dir = _secure_workspace_child(attach, file_id)
    try:
        try:
            dst_st = dir_stat(id_dir, name, follow_symlinks=False)
            if stat.S_ISREG(dst_st.st_mode) and dst_st.st_size == size:
                return
        except FileNotFoundError:
            pass
        dst_fd = dir_open(
            id_dir, name, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | O_NOFOLLOW, 0o600
        )
        with open(dst_fd, "wb") as dst, open(src, "rb") as fsrc:
            shutil.copyfileobj(fsrc, dst)
    finally:
        id_dir.close()


def _prune_staged_attachments(attach: PinnedDir, keep: set[str]) -> None:
    """Drop every staged entry whose file id is not in *keep*.

    Acts relative to *attach* and never follows a symlink out of the attachments
    dir: a planted link is unlinked (the link only, never its target), a real
    dir is removed with ``rmtree``.
    """
    try:
        entries = list(dir_scandir(attach))
    except OSError:
        logger.warning("could not list staged attachments for pruning", exc_info=True)
        return
    for entry in entries:
        if entry.name in keep:
            continue
        try:
            if entry.is_symlink():
                dir_unlink(attach, entry.name)
            elif entry.is_dir(follow_symlinks=False):
                dir_rmtree(attach, entry.name)
            else:
                dir_unlink(attach, entry.name)
        except OSError:
            logger.warning(
                "could not prune staged attachment %s", entry.name, exc_info=True
            )


def upload_basename(*, name: str | None) -> str | None:
    """The last component of an untrusted file name, stripped, or None when
    nothing usable is left (``''``, ``.`` or ``..``).

    Keeping only the last component stops ``../`` or an absolute path from
    leaving the file's own folder; ``.`` and ``..`` would name that folder or
    the files root itself. Uploads and channel attachments both go through
    here before store_file.
    """
    basename = Path(name or "").name.strip()
    return None if basename in ("", ".", "..") else basename


class _WrittenUpload(NamedTuple):
    """Where _write_upload put an upload, and how many bytes it copied."""

    path: Path
    size: int


def _write_upload(*, file_dir: Path, name: str, source: BinaryIO) -> _WrittenUpload:
    """Copy ``source``, from where it stands to its end, into a new file in its
    own new folder, in chunks of UPLOAD_COPY_CHUNK_BYTES. Any failure, one
    halfway through the copy included, leaves no folder behind."""
    try:
        file_dir.mkdir(parents=True)
        dest = file_dir / name
        with dest.open("wb") as out:
            shutil.copyfileobj(source, out, UPLOAD_COPY_CHUNK_BYTES)
            size = out.tell()
    except Exception:
        shutil.rmtree(file_dir, ignore_errors=True)
        raise
    return _WrittenUpload(path=dest, size=size)


def _insert_file(session, *, file: File) -> File:
    """Insert an upload's row, as a unit. Stamps its organization and author
    (ScopedSession.add) and returns it loaded."""
    session.add(file)
    session.commit()
    session.refresh(file)
    return file


def _files_root(scope: TenantScope) -> Path:
    """Local base on desktop, ``<shared>/<org>/files`` in org mode."""
    return scoped_storage_root(Path(get_app_settings().file.root_dir), scope, store="files")


async def store_file(
    *,
    scope: TenantScope,
    filename: str,
    content_type: str,
    source: BinaryIO,
    purpose: str,
    check_type: bool = False,
) -> File:
    """Save what ``source`` holds, from where it stands to its end, as a new
    file named ``filename``, which the caller has already reduced to a safe
    basename (upload_basename), and return its loaded row.

    The storage root refuses a scope with no organization where files are
    partitioned (scoped_storage_root), so a missing principal fails before any
    bytes hit disk. The bytes are copied to the file store in chunks of
    UPLOAD_COPY_CHUNK_BYTES, so memory stays flat whatever the file's size,
    then the row goes to the database, each in a worker thread of its own: no
    pooled connection waits on the file server, and the event loop waits for
    neither. The row's size is the count of bytes copied.

    When content safety is required, at most MAX_FILE_BYTES + 1 bytes are read
    from ``source`` and checked (check_file_bytes refuses more than
    MAX_FILE_BYTES with 413), and the store gets exactly those checked bytes,
    never ``source`` again.

    With ``check_type``, a file whose type is not allowed raises
    UnsupportedFileType (cowork.services.upload_types) and nothing is stored.
    """
    from cowork.services.content_safety import ContentSafetySettings, MAX_FILE_BYTES, check_file_bytes
    if ContentSafetySettings().required:
        checked = source.read(MAX_FILE_BYTES + 1)
        await check_file_bytes(checked, content_type=content_type or '', purpose='input', scope=scope)
        source = io.BytesIO(checked)
    if check_type:
        source = checked_upload(source, filename, purpose=purpose)
    file = File(
        filename=filename,
        content_type=content_type or "application/octet-stream",
        size=0,
        purpose=purpose,
        path="",
    )
    file_dir = _files_root(scope) / str(file.id)
    written = await run_efs(
        partial(_write_upload, file_dir=file_dir, name=filename, source=source), scope=scope
    )
    file.size = written.size
    file.path = str(written.path)
    try:
        return await run_db(partial(_insert_file, file=file), scope=scope)
    except Exception:
        # Not on a cancel: run_db lets a unit that already holds its
        # connection commit before the cancel propagates, so the row may name
        # these bytes. A cancel before that leaves a folder no row names.
        _remove_refused_upload(file_dir=file_dir, scope=scope)
        raise


async def save_upload(upload: UploadFile, *, purpose: str, scope: TenantScope) -> File:
    """Save an uploaded file in ``scope`` (store_file) and return its row,
    or raise UnsupportedFileType for a type users may not upload.

    store_file copies the upload in chunks straight from its spool, the
    temporary file Starlette's multipart parser wrote and rewound to its start
    (starlette.formparsers.MultiPartParser), so memory stays flat whatever the
    file's size."""
    return await store_file(
        scope=scope,
        filename=upload_basename(name=upload.filename) or "upload",
        content_type=upload.content_type,
        source=upload.file,
        purpose=purpose,
        check_type=True,
    )


def file_response(file: File) -> FileResponse:
    return FileResponse(
        id=str(file.id),
        bytes=file.size,
        created_at=int(file.created_at.timestamp()) if file.created_at else 0,
        filename=file.filename,
        purpose=file.purpose,
    )


class FileService:
    def __init__(self, session: ScopedSession) -> None:
        self.session = session

    def _root_dir(self) -> Path:
        return _files_root(self.session.scope)

    def _owned_select(self):
        """Files are personal. The scoped session enforces the org, but user_id
        has no automatic scoping (see PinService), so without this every org
        member could list/read/delete every other member's files."""
        stmt = self.session.select(File)
        if self.session.scope.org_mode:
            stmt = stmt.where(File.created_by == self.session.scope.user_id)
        return stmt

    def _owned(self, file_id: UUID) -> "File | None":
        """A file only if it belongs to the caller. A bare session.get by PK
        does no owner filter, so a guessed id must not resolve cross-user."""
        return self.session.exec(self._owned_select().where(File.id == file_id)).first()

    def _to_response(self, file: File) -> FileResponse:
        return file_response(file)

    def list_files(self, purpose: str | None = None) -> list[FileResponse]:
        stmt = self._owned_select()
        if purpose is not None:
            stmt = stmt.where(File.purpose == purpose)
        return [self._to_response(f) for f in self.session.exec(stmt).all()]

    def list_file_rows(self, purpose: str) -> list[File]:
        """Raw File rows for callers that need fields the OpenAI-style
        FileResponse drops (content_type, timestamps) — e.g. the
        attachments compat endpoints."""
        return list(
            self.session.exec(self._owned_select().where(File.purpose == purpose)).all()
        )

    def get_file_row(self, file_id: UUID) -> File:
        return self._get_file_model(file_id)

    def relink_purpose(self, old_purpose: str, new_purpose: str) -> int:
        """Repoint every file stored under `old_purpose`. Used when a
        conversation ends up with a different id than the one the client
        uploaded attachments against. Returns the number relinked."""
        files = self.session.exec(
            self._owned_select().where(File.purpose == old_purpose)
        ).all()
        for file in files:
            file.purpose = new_purpose
            self.session.add(file)
        if files:
            self.session.commit()
        return len(files)

    def get_file(self, file_id: UUID) -> FileResponse:
        file = self._owned(file_id)
        if file is None:
            raise ValueError("File not found")
        return self._to_response(file)

    def _get_file_model(self, file_id: UUID) -> File:
        file = self._owned(file_id)
        if file is None:
            raise ValueError("File not found")
        return file

    def _doomed_dirs(self, file: File) -> list[Path]:
        """Dirs to unlink on delete: the id-derived dir under the current root,
        plus the stored path's parent (bytes live there if the root moved) —
        but only when the resolved parent is literally named ``<file.id>``, so
        an escaped legacy path can never aim rmtree at an arbitrary dir."""
        dirs = [self._root_dir() / str(file.id)]
        try:
            stored = Path(file.path).parent.resolve()
            if stored.name == str(file.id) and stored != dirs[0].resolve():
                dirs.append(stored)
        except (ValueError, OSError):
            pass
        return dirs

    def delete_file(self, file_id: UUID) -> bool:
        file = self._owned(file_id)
        if file is None:
            return False
        doomed = self._doomed_dirs(file)
        self.session.delete(file)
        self.session.commit()
        unlink_file_dirs(doomed)
        return True

    def delete_by_purpose(self, purpose: str) -> list[Path]:
        """Stage deletion of every file row under `purpose`; return the on-disk
        dirs to unlink once the caller commits.

        Cleans up a conversation's attachments when the conversation (or its
        project) is deleted — otherwise the rows + bytes orphan forever
        (ENG-701). Follows the stage-only convention of
        `TaskObjectService.delete_for_conversation`: the caller owns the commit,
        so the attachment-row delete lands in the SAME transaction as the
        caller's own deletes (a crash mid-way can't leave a half-deleted
        conversation), then the caller unlinks the returned dirs via
        `unlink_file_dirs` AFTER committing.
        """
        rows = list(
            self.session.exec(self._owned_select().where(File.purpose == purpose)).all()
        )
        # Same validated candidates as delete_file (_doomed_dirs).
        dirs = [d for f in rows for d in self._doomed_dirs(f)]
        for f in rows:
            self.session.delete(f)
        return dirs

    def delete_by_purpose_for_parent_cascade(self, purpose: str) -> list[Path]:
        """Stage all org-scoped rows owned by an authorized parent resource.

        Project deletion may cascade conversations belonging to several org
        members. The conversation UUID in ``purpose`` comes from an already
        scoped, authorized parent row, so applying the ordinary user filter
        here would orphan another member's attachment rows and bytes.
        """
        rows = list(
            self.session.exec(
                self.session.select(File).where(File.purpose == purpose)
            ).all()
        )
        dirs = [directory for row in rows for directory in self._doomed_dirs(row)]
        for row in rows:
            self.session.delete(row)
        return dirs

    def stored_file(self, *, file_id: UUID) -> StoredFileContent:
        """The file's row: where its bytes are, read from the database only."""
        file = self._get_file_model(file_id)
        return StoredFileContent(content_type=file.content_type, filename=file.filename, path=Path(file.path))

    def get_file_content(self, file_id: UUID) -> StoredFileContent:
        """``stored_file``, refused with ValueError when its bytes are gone."""
        stored = self.stored_file(file_id=file_id)
        if not stored.path.exists():
            raise ValueError("File content not found on disk")
        return stored

    def stage_conversation_attachments(
        self, conversation_id: UUID | str, project_path: str | Path
    ) -> int:
        """Copy this conversation's attachments into the pod-visible workspace at
        ``<project_path>/conversations/<conv>/attachments/<file_id>/<name>`` so a
        delegated (cloud) turn can read them off the shared mount — the flat
        files store stays the source of truth.

        Re-run every turn (idempotent: skips a file already staged with the same
        size), so a file attached at message 4 is still there at message 40. The
        staged dir is kept in sync with the live rows — a deleted attachment's
        staged copy is pruned, so the agent stops seeing content the user
        removed (the store stays the source of truth). Best-effort per file:
        one unreadable file is logged and skipped, never fails the turn. Returns
        the number staged.
        """
        try:
            conv_seg = str(
                UUID(str(conversation_id))
            )  # path segment must be a real id, never `..`
        except (ValueError, TypeError):
            return 0
        # The pod mounts this conversation dir read-write, so it can replace
        # `attachments` (or a child) with a symlink into another org's subtree.
        # Pin the dir by an O_NOFOLLOW descriptor and do every copy/prune
        # relative to it, so a planted link cannot redirect us out of the tenant
        # (see _secure_attachments_fd). Fail closed rather than fall back to a
        # path the agent can still swap.
        conv_dir = Path(project_path) / "conversations" / conv_seg
        attach = _secure_attachments_dir(conv_dir)
        if attach is None:
            logger.warning(
                "could not secure attachments dir for conversation %s", conversation_id
            )
            return 0
        # Only copy bytes that live under THIS org's files root: a legacy
        # escaped row (path into another org) must not be dragged into the
        # workspace where the pod would read it.
        try:
            files_root = self._root_dir().resolve()
        except Exception:
            files_root = None
        staged_ids: set[str] = set()
        staged = 0
        try:
            rows = self.list_file_rows(attachment_purpose(str(conversation_id)))
            for row in rows:
                try:
                    src = Path(row.path)
                    if not src.is_file():
                        continue
                    if (
                        files_root is not None
                        and files_root not in src.resolve().parents
                    ):
                        logger.warning(
                            "attachment %s path is outside the org files root; skipping",
                            row.id,
                        )
                        continue
                    _stage_attachment(attach, str(row.id), src.name, src, row.size)
                    staged_ids.add(str(row.id))
                    staged += 1
                except (OSError, ValueError):
                    logger.warning(
                        "could not stage attachment %s for conversation %s",
                        getattr(row, "id", "?"),
                        conversation_id,
                        exc_info=True,
                    )
            # Prune every staged entry we did NOT just (re)stage: a deleted row, a
            # row whose source bytes vanished, or one skipped as out-of-root, so
            # the agent stops seeing content the store no longer backs.
            _prune_staged_attachments(attach, staged_ids)
        finally:
            attach.close()
        return staged

    def stage_web_images(
        self, conversation_id: UUID | str, project_path: str | Path
    ) -> dict[str, Path]:
        """Web copies of this conversation's images, for a page (ENG-5493):
        ``<project>/conversations/<conv>/attachments-web/<file_id>/<web name>``,
        each named uniquely (``web_image_name``) and scaled down when large
        (``_web_image_bytes``). Returns file id -> the copy's path.

        For a turn run in this server, which hands the agent these paths. Same
        guards as stage_conversation_attachments: the folder pinned without
        following a link, only bytes under this org's files root, a deleted
        attachment's copy pruned. A copy already there is kept, since a file
        id's bytes never change. Best-effort per file.
        """
        try:
            conv_seg = str(UUID(str(conversation_id)))
        except (ValueError, TypeError):
            return {}
        conv_dir = Path(project_path) / "conversations" / conv_seg
        web = _secure_attachments_dir(conv_dir, WEB_IMAGES_DIRNAME)
        if web is None:
            logger.warning("could not secure the web images dir for conversation %s", conversation_id)
            return {}
        try:
            files_root = self._root_dir().resolve()
        except Exception:
            files_root = None
        out: dict[str, Path] = {}
        kept: set[str] = set()
        try:
            for row in self.list_file_rows(attachment_purpose(str(conversation_id))):
                if not (row.content_type or "").startswith("image/") or not row.path:
                    continue
                try:
                    src = Path(row.path)
                    if not src.is_file():
                        continue
                    if files_root is not None and files_root not in src.resolve().parents:
                        continue
                    file_id = str(row.id)
                    existing = _existing_web_copy(web, file_id)
                    if existing is None:
                        made = _web_image_bytes(src, row.size or src.stat().st_size)
                        if made is None:
                            continue
                        data, converted = made
                        existing = web_image_name(file_id, src.name, converted=converted)
                        _write_web_copy(web, file_id, existing, data)
                    kept.add(file_id)
                    out[file_id] = conv_dir / WEB_IMAGES_DIRNAME / file_id / existing
                except (OSError, ValueError):
                    logger.warning(
                        "could not make a web copy of attachment %s", getattr(row, "id", "?"), exc_info=True,
                    )
            _prune_staged_attachments(web, kept)
        finally:
            web.close()
        return out
