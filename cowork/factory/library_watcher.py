"""Observe registered Library and memory files in the local Factory store."""

from __future__ import annotations

import asyncio
import errno
import logging
import os
import sys
import threading
from collections import defaultdict, deque
from collections.abc import Generator, Iterable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import monotonic
from typing import NamedTuple

from pydantic import BaseModel
from sqlalchemy.exc import OperationalError
from sqlmodel import select
from watchfiles import Change
from watchfiles import watch as watch_in_process

from cowork.common.paths import PinnedDir, dir_scandir
from cowork.factory.contract import LIBRARY_WATCH_ENTRY_LIMIT
from cowork.factory.environment import factory_owner_user_id
from cowork.factory.event_stream import append_event
from cowork.factory.events import LibraryWatcherStopped, LibraryWatcherStoppedData
from cowork.factory.library import (
    PageLocationError,
    WatchedFolder,
    _page_folder,
    _sqlite_busy,
    check_page_file,
    kind_folders,
    page_watch_targets,
    warn_unplaced,
)
from cowork.factory.library_contracts import path_key
from cowork.factory.library_watch_runner import ChildWatch, watch_in_child
from cowork.factory.models import LibraryPageRow
from cowork.factory.notifier import notifier_for
from cowork.factory.watch_inventory import FileStamp, child_stamp, directory_count, directory_stamp
from cowork.factory.watched_files import is_project_key, memory_tier_folder
from cowork.factory.write_path import read_transaction

logger = logging.getLogger(__name__)
_ChangeSet = set[tuple[Change, str]]
_Subscription = Generator[_ChangeSet, None, None] | ChildWatch
#: macOS starts its event stream again for each path a watch names, and each
#: start can take seconds, so there the watch names each Library folder and
#: each memory tier once, with everything below it (``_watch_paths``), and a
#: helper process opens it (``library_watch_runner``). Linux and Windows add a
#: watched folder without starting anything again, so each page folder keeps
#: its own watch, opened in this process.
_MACOS = sys.platform == "darwin"
watch = watch_in_child if _MACOS else watch_in_process
# Bound metadata work between turns of the native stream, even at the page limit.
_AUDIT_FILES_PER_SECOND = 32
_AUDIT_ROOTS_PER_SECOND = 8


def _update_rotation(*, queue: deque[Path], current: set[Path]) -> deque[Path]:
    remaining = deque(path for path in queue if path in current)
    remaining.extend(sorted(current.difference(remaining)))
    return remaining


def _sample(*, queue: deque[Path], limit: int) -> Iterator[Path]:
    for _ in range(min(len(queue), limit)):
        path = queue[0]
        queue.rotate(-1)
        yield path


class WatcherStopStatus(BaseModel):
    """A stopped watch of one of a project's page folders: its direct entries
    when it stopped, and, as ``largest_folder``, that one folder's path in the
    project's Library folder (``WatchedFolder.relative``), such as
    ``findings`` in the store's Library folder, ``reports/2026`` in a
    project's own folder, or ``.`` for the Library folder itself."""

    entries: int
    largest_folder: str


class FolderIdentity(NamedTuple):
    """A folder's device and inode, which every spelling its volume opens as
    that folder shares."""

    device: int
    inode: int


def _folder_identity(*, folder: PinnedDir) -> FolderIdentity:
    stamp = directory_stamp(folder=folder)
    return FolderIdentity(device=stamp.device, inode=stamp.inode)


class StoppedFolder(NamedTuple):
    """A page folder whose watch stopped past ``LIBRARY_WATCH_ENTRY_LIMIT``, and its project."""

    project_id: str
    status: WatcherStopStatus
    #: The folder's identity when its watch stopped, which another spelling
    #: of the folder shares (``LibraryWatcher._alias_stop``).
    identity: FolderIdentity


def _path_key(*, path: Path) -> str:
    """The key every spelling of one path shares on APFS, read from the path
    alone: case-folded, in one Unicode normalization (``path_key``)."""
    return path_key(path=os.fspath(path))


# The route reads the active run's snapshot. Stops from prior runs remain in the event stream.
_active: dict[str, LibraryWatcher] = {}
_registry_lock = threading.Lock()


class WatchRefresh(NamedTuple):
    """A refresh the store watcher took, which ``wait_for_watch_targets`` waits for."""

    watcher: LibraryWatcher
    #: The watcher's ``requested`` count once it took the refresh.
    ticket: int


def refresh_watch_targets(*, db_uri: str, path: Path | None = None) -> WatchRefresh | None:
    """Wake the store watcher after a folder, page, or memory tier becomes
    available. A page's file wakes it while the watcher has yet to register
    the page, even in a folder whose watch stopped, so that its discovery
    registers the page, which then names the stop (``watcher_status``). A
    registered page's file wakes it while the watcher has yet to watch the
    page's folder, unless that folder's watch stopped. Answers the refresh
    it took, or None when no watcher runs or the page needs none."""
    with _registry_lock:
        watcher = _active.get(db_uri)
        if watcher is None:
            return None
        if path is None or path not in watcher.pages or (
            path.parent not in watcher.roots and path.parent not in watcher.stops
        ):
            return WatchRefresh(watcher=watcher, ticket=watcher.request_refresh())
    return None


def wait_for_watch_targets(*, refresh: WatchRefresh, timeout: float, stop: threading.Event) -> bool:
    """Wait until the watcher has configured its watches for ``refresh``: a
    pass of ``_configure`` that began after the refresh and ended with its
    watches open. Answers False when ``timeout`` seconds pass, ``stop`` is
    set, or the watcher's run ends first."""
    watcher = refresh.watcher
    deadline = monotonic() + timeout
    with watcher.configured_changed:
        while watcher.configured < refresh.ticket:
            left = deadline - monotonic()
            if left <= 0 or stop.is_set() or watcher.done.is_set():
                return False
            # A short wait, so a set stop or an ended run ends the wait soon.
            watcher.configured_changed.wait(min(left, 0.25))
    return True


def watcher_status(
    *, db_uri: str, owner: str, project_id: str | None, page_id: str | None = None,
) -> WatcherStopStatus | None:
    """A stopped watch of the project's page folders, or None. Without
    ``page_id``, the stop with the most entries; with it, the stop of the
    folder that holds that page, so a page in a watched folder gets None. A
    stop counts while the last discovery still found the folder among the
    project's page folders (``LibraryWatcher.live_stops``)."""
    with _registry_lock:
        watcher = _active.get(db_uri)
        if watcher is None or not project_id or watcher.owners.get(project_id) != owner:
            return None
        stops = {folder: watcher.stops[folder] for folder in watcher.live_stops}
        stops = {folder: stop for folder, stop in stops.items() if stop.project_id == project_id}
        if page_id is None:
            statuses = [stop.status for stop in stops.values()]
        else:
            # Only a project with a stop looks up the folder that holds the page.
            folders = {path.parent for path, page in watcher.pages.items() if page == page_id} if stops else set()
            statuses = [stops[folder].status for folder in folders & stops.keys()]
    return min(statuses, key=lambda status: (-status.entries, status.largest_folder), default=None)


class LibraryWatcher:
    def __init__(self, *, db_uri: str) -> None:
        self.db_uri = db_uri
        self.refresh = threading.Event()
        self.recover_legacy_memory = True
        self.done = threading.Event()
        self.pages: dict[Path, str] = {}
        #: The file stamp each page in ``pages`` kept at the last discovery
        #: (``WatchedPage.stamp``), which the first look at its file compares.
        self.page_stamps: dict[Path, FileStamp | None] = {}
        self.slots: dict[Path, tuple[str, str]] = {}
        self.owners: dict[str, str] = {}
        #: Each page folder the watch may cover, whether or not it exists, by
        #: its path in its stored spelling. Each one is watched on its own.
        self.folders: dict[Path, WatchedFolder] = {}
        #: Each page folder whose watch stopped for the rest of the run, by
        #: each stored spelling that names it (``_alias_stop``).
        self.stops: dict[Path, StoppedFolder] = {}
        #: The folders in ``stops`` that the last discovery still found among
        #: the page folders, which are the stops the Library names.
        self.live_stops: frozenset[Path] = frozenset()
        #: The pages in those folders at the last discovery, each of which
        #: names its folder's stop.
        self.stopped_pages: frozenset[str] = frozenset()
        self.entries: dict[Path, set[str]] = {}
        self.roots: frozenset[Path] = frozenset()
        #: The paths the open subscription names (``_watch_paths``).
        self.watched: tuple[Path, ...] = ()
        #: The store's Library folder at the last discovery.
        self.store: Path | None = None
        #: The helper watches this run opened that may still run, which
        #: ``stop`` ends.
        self.helpers: set[ChildWatch] = set()
        self._helpers_lock = threading.Lock()
        #: The watched folders by ``_path_key`` of each path the system may
        #: report them under: their stored spelling and their real path. Two
        #: stored spellings of one folder are two watched folders. Folders
        #: that share a key but are two folders on their volume, as ``Notes``
        #: and ``notes`` on a case-sensitive one, are in ``exact_aliases``
        #: instead, by those two paths as they are.
        self.aliases: dict[str, tuple[Path, ...]] = {}
        self.exact_aliases: dict[str, tuple[Path, ...]] = {}
        self.replaced_roots: set[Path] = set()
        self.unavailable_roots: set[Path] = set()
        self.subscription: _Subscription | None = None
        self.missing_tiers: dict[Path, str] = {}
        self.missing_page_folders: set[Path] = set()
        #: The listed pages no Library folder holds at the last discovery,
        #: whose warning is logged again only when their number changes.
        self.unplaced = 0
        self.retry_files: dict[Path, tuple[float, float]] = {}
        self.folder_stamps: dict[Path, FileStamp] = {}
        self.file_stamps: dict[Path, FileStamp | None] = {}
        self.page_states: dict[str, str] = {}
        self.names_by_folder: dict[Path, dict[str, list[Path]]] = {}
        self.tiers: dict[Path, str] = {}
        self.next_inventory_check: dict[Path, float] = {}
        self.audit_roots: deque[Path] = deque()
        self.audit_files: deque[Path] = deque()
        #: How many refreshes callers have asked for (``request_refresh``),
        #: and how many of them a finished ``_configure`` covers.
        self.requested = 0
        self.configured = 0
        self.configured_changed = threading.Condition()

    def request_refresh(self) -> int:
        """Ask for a ``_configure`` pass, and answer the count that pass reaches."""
        with self.configured_changed:
            self.requested += 1
            ticket = self.requested
        self.refresh.set()
        return ticket

    def _page_folder(self, *, folder: Path):
        """Open a page folder through its Library folder, following no link below its base."""
        return _page_folder(folder=self.folders[folder].folder, create=False)

    def _page_folder_identity(self, *, folder: Path) -> FolderIdentity | None:
        """The page folder's identity, or None while it doesn't open."""
        try:
            with self._page_folder(folder=folder) as pinned:
                return _folder_identity(folder=pinned)
        except OSError as error:
            if error.errno not in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.EACCES, errno.EPERM):
                logger.warning("Could not inspect a Library folder", extra={"error_class": type(error).__name__})
            return None

    def _page_folder_exists(self, *, folder: Path) -> bool:
        return self._page_folder_identity(folder=folder) is not None

    def _missing_page_folder_found(self) -> bool:
        """Whether a missing page folder opens again. While a project's own
        Library folder is away itself, as on a drive the user unplugged, it
        costs one check, and none of its page folders is opened."""
        present: dict[Path, bool] = {}
        for folder in self.missing_page_folders:
            top = self.folders[folder].folder.picked_folder()
            if top is not None:
                if top not in present:
                    # ``isdir`` answers False for any error, as the open of
                    # each folder below would fail. The next check asks again.
                    present[top] = os.path.isdir(top)
                if not present[top]:
                    continue
            if self._page_folder_exists(folder=folder):
                return True
        return False

    def _alias_stop(self, *, folder: Path, identity: FolderIdentity) -> StoppedFolder | None:
        """The stop of another stored spelling of ``folder`` that its volume
        opens as the same folder, as ``Findings`` for ``findings`` on APFS, or
        None. A folder made later under another name never matches, even
        where the volume gives it a stopped folder's inode again."""
        if not self.stops:
            return None
        key = _path_key(path=folder)
        return next((stop for stopped, stop in list(self.stops.items())
                     if stop.identity == identity and _path_key(path=stopped) == key), None)

    def _aliased(self, *, path: Path) -> set[Path]:
        """The watched folders an event's ``path`` may name (``aliases`` and ``exact_aliases``)."""
        return {*self.aliases.get(_path_key(path=path), ()), *self.exact_aliases.get(os.fspath(path), ())}

    def _discover(self) -> tuple[set[Path], set[Path]]:
        from cowork.factory.memory_watch import memory_tier_exists, memory_watch_targets, recover_memory_change_asks

        recover_memory_change_asks(db_uri=self.db_uri, include_legacy=self.recover_legacy_memory)
        if factory_owner_user_id():
            self.recover_legacy_memory = False
        targets = page_watch_targets(db_uri=self.db_uri)
        if targets.unplaced and targets.unplaced != self.unplaced:
            warn_unplaced(event="factory_library_watch_unplaced", count=targets.unplaced)
        self.unplaced = targets.unplaced
        self.store = targets.roots.store
        pages = {path: target.page_id for path, target in targets.pages.items()}
        slots = memory_watch_targets(db_uri=self.db_uri)
        with read_transaction(db_uri=self.db_uri) as db:
            rows = db.exec(select(LibraryPageRow.project_id, LibraryPageRow.owner_user_id).distinct()).all()
        owner = factory_owner_user_id()
        owners = dict(rows)
        if owner:
            owners.update({project: owner for project, user in rows if user == owner})
            for project, _ in slots.values():
                if is_project_key(key=project):
                    owners.setdefault(project, owner)
        self.owners = owners
        self.pages, self.slots = pages, slots
        self.page_stamps = {path: target.stamp for path, target in targets.pages.items()}
        tiers = {path.parent: project for path, (project, _) in slots.items()}
        live_tiers = {folder for folder, key in tiers.items() if memory_tier_exists(directory=folder, project_key=key)}
        self.tiers = tiers
        self.missing_tiers = {folder: key for folder, key in tiers.items() if folder not in live_tiers}

        # A project in the store's Library folder has its kind folders watched,
        # and every folder that holds a registered page is watched, at any depth
        # in a project's own folder. The project comes from the page record.
        # A loop, not a comprehension over ``owners``, which holds the owner the
        # launch names: Snyk counts what ``kind_folders`` returns as sanitized,
        # but not a comprehension over a collection that holds such a value.
        folders: dict[Path, WatchedFolder] = {}
        for project in owners:
            for watched in kind_folders(roots=targets.roots, project_id=project):
                folders[watched.folder.path()] = watched
        for path, target in targets.pages.items():
            folders.setdefault(path.parent, target.folder)
        self.folders = {folder: watched for folder, watched in folders.items() if folder not in self.stops}
        page_folders: set[Path] = set()
        for folder in list(self.folders):
            identity = self._page_folder_identity(folder=folder)
            if identity is None:
                continue
            alias = self._alias_stop(folder=folder, identity=identity)
            if alias is None:
                page_folders.add(folder)
            else:
                # Another stored spelling of a stopped folder stays stopped
                # too, so the folder is never listed or stopped again.
                self.stops[folder] = alias
                del self.folders[folder]
        live_stops = frozenset(folder for folder in folders if folder in self.stops)
        stopped_pages = frozenset(page for path, page in pages.items() if path.parent in self.stops)
        notices_changed = (live_stops, stopped_pages) != (self.live_stops, self.stopped_pages)
        self.live_stops, self.stopped_pages = live_stops, stopped_pages
        if notices_changed:
            # The Library names other stops now, as after the last page in a
            # stopped folder went to Archived or a page was published into
            # one, so the desktop reads them again.
            notifier_for(db_uri=self.db_uri).publish_state_change()
        self.missing_page_folders = {path.parent for path in targets.pages if path.parent in self.folders} - page_folders
        return page_folders, live_tiers

    def _stop_large_folders(self) -> None:
        """Stop the watch of each page folder past ``LIBRARY_WATCH_ENTRY_LIMIT``
        direct entries for the rest of the run. The project's other folders,
        and every other project, stay watched."""
        for folder, names in list(self.entries.items()):
            watched = self.folders.get(folder)
            if (len(names) <= LIBRARY_WATCH_ENTRY_LIMIT or folder in self.stops or watched is None
                    or watched.project_id not in self.owners):
                continue
            # A delayed native batch can name a file already gone. Confirm the
            # permanent stop against the current direct count once at the boundary.
            with self._watch_folder(folder=folder) as pinned:
                if pinned is None:
                    continue
                identity = _folder_identity(folder=pinned)
                count = directory_count(folder=pinned)
                if count is None or count != len(names):
                    self._list_entries(folder=folder, pinned=pinned)
                    count = len(self.entries[folder])
            if count <= LIBRARY_WATCH_ENTRY_LIMIT:
                continue
            alias = self._alias_stop(folder=folder, identity=identity)
            if alias is not None:
                # Two stored spellings of one folder crossed the limit in one
                # pass: the folder stops once, with one event.
                self.stops[folder] = alias
            else:
                status = WatcherStopStatus(entries=count, largest_folder=watched.relative)
                project = watched.project_id
                append_event(db_uri=self.db_uri, event=LibraryWatcherStopped(
                    user_id=self.owners[project], project_id=project,
                    data=LibraryWatcherStoppedData(project_id=project, **status.model_dump()),
                ))
                self.stops[folder] = StoppedFolder(project_id=project, status=status, identity=identity)
            self.live_stops = self.live_stops | {folder}
            notifier_for(db_uri=self.db_uri).publish_state_change()
            self.refresh.set()

    @contextmanager
    def _watch_folder(self, *, folder: Path) -> Iterator[PinnedDir | None]:
        if folder not in self.tiers and folder not in self.folders:
            # The last discovery dropped the folder, which an earlier
            # subscription's last batch or a queued recheck still names.
            yield None
            return
        context = (memory_tier_folder(directory=folder, project_key=self.tiers[folder])
                   if folder in self.tiers else self._page_folder(folder=folder))
        with ExitStack() as stack:
            try:
                pinned = stack.enter_context(context)
            except (OSError, ValueError) as error:
                if folder not in self.unavailable_roots:
                    self.unavailable_roots.add(folder)
                    if folder in self.tiers and isinstance(error, FileNotFoundError):
                        self.refresh.set()
                    logger.warning("Could not open a watched folder", extra={"error_class": type(error).__name__})
                    if folder in self.entries:
                        notifier_for(db_uri=self.db_uri).publish_state_change()
                yield None
                return
            if folder in self.unavailable_roots:
                self.unavailable_roots.remove(folder)
                self.replaced_roots.add(folder)
                self.refresh.set()
            yield pinned

    def _list_entries(self, *, folder: Path, pinned: PinnedDir) -> None:
        # Sample before iterating; changes during iteration stay eligible for recovery.
        self.folder_stamps[folder] = directory_stamp(folder=pinned)
        with dir_scandir(pinned) as entries:
            self.entries[folder] = {entry.name for entry in entries}

    def _registered(self, *, path: Path, pinned: PinnedDir) -> Iterable[Path]:
        for candidate in self.names_by_folder.get(path.parent, {}).get(path_key(path=path.name), ()):
            if candidate.name == path.name:
                yield candidate
                continue
            # Confirm aliases against this volume. A file whose name differs in case
            # or Unicode normalization on a sensitive volume isn't an event for the
            # registered name.
            observed = child_stamp(folder=pinned, name=path.name)
            canonical = child_stamp(folder=pinned, name=candidate.name)
            if observed is None and canonical is None:
                yield candidate
            elif observed is not None and canonical is not None and observed[:2] == canonical[:2]:
                if observed.links > 1:
                    # Distinct hard links can differ only in case on a sensitive
                    # volume. An event for the unregistered spelling stays outside.
                    with dir_scandir(pinned) as entries:
                        spellings = {entry.name for entry in entries if entry.name in (path.name, candidate.name)}
                    if len(spellings) == 2:
                        continue
                yield candidate

    def _reconcile(self, *, path: Path, stamp: FileStamp | None) -> bool:
        """Check a registered file, and answer whether its page's state
        changed. The first look at a page's file whose stamp is the one the
        page keeps (``page_stamps``) reads nothing: the file holds what the
        page last proved it held. Every other look checks the file
        (``check_page_file``), and a page whose text Cowork hasn't read yet
        stays unread, its stamp following the file (``keep_unread``)."""
        from cowork.factory.memory_watch import check_memory_slot

        page = self.pages.get(path)
        if page is not None and path.parent in self.stops:
            page = None
        first_look = path not in self.file_stamps
        try:
            if path in self.slots:
                key, slot = self.slots[path]
                check_memory_slot(db_uri=self.db_uri, project_key=key, slot=slot)
            if page is None:
                state = None
            elif first_look and stamp is not None and stamp == self.page_stamps.get(path):
                state = "unchanged"
            else:
                state = check_page_file(db_uri=self.db_uri, page_id=page, notify=False, keep_unread=True)
        except (OSError, OperationalError, PageLocationError) as error:
            if isinstance(error, PageLocationError):
                # No Library folder holds the page's stored path any more, as
                # when a delete of its project took the project's own folder
                # row. A retry can't change that, so the watch reads its
                # targets again, which leave the page out.
                retry = False
                self.refresh.set()
            elif isinstance(error, OperationalError):
                retry = _sqlite_busy(error=error)
            else:
                retry = error.errno not in (errno.ELOOP, errno.ENOTDIR, errno.EINVAL, errno.ENAMETOOLONG)
            if retry:
                delay = min(self.retry_files.get(path, (0.0, 0.25))[1] * 2, 30.0)
                self.retry_files[path] = (monotonic() + delay, delay)
            else:
                self.retry_files.pop(path, None)
            logger.warning("Could not reconcile a watched Factory file", extra={"error_class": type(error).__name__})
            if isinstance(error, OperationalError) or page is None:
                return False
            state = "unreadable"
        else:
            self.retry_files.pop(path, None)
        self.file_stamps[path] = stamp
        if page is None:
            return False
        previous = self.page_states.get(page, "unchanged")
        self.page_states[page] = "unchanged" if state in ("kept", "pending") else state
        return state == "kept" or previous != self.page_states[page]

    def _process(self, *, changes: _ChangeSet, overlap: bool = False) -> None:
        if not changes:
            return
        touched: dict[Path, dict[str, set[Change]]] = defaultdict(lambda: defaultdict(set))
        for change, name in changes:
            # Drop each event by its path alone, before any read. A folder the
            # system spells differently from its stored path, such as
            # Findings/ for findings/ or a name in NFD, keys the same.
            observed = Path(name)
            for folder in self._aliased(path=observed.parent):
                touched[folder][observed.name].add(change)
            if change in (Change.added, Change.deleted):
                for folder in self._aliased(path=observed):
                    self.replaced_roots.add(folder)
                    self.refresh.set()

        registered: dict[Path, FileStamp | None] = {}
        for folder, changed_names in touched.items():
            names = self.entries.get(folder)
            if not any(path_key(path=name) in self.names_by_folder.get(folder, {}) or
                       (names is not None and kinds != {Change.modified}) for name, kinds in changed_names.items()):
                continue
            try:
                with self._watch_folder(folder=folder) as pinned:
                    if pinned is None:
                        continue
                    for name, kinds in changed_names.items():
                        if names is not None and kinds != {Change.modified}:
                            if overlap or (Change.added in kinds and Change.deleted in kinds):
                                exists = child_stamp(folder=pinned, name=name) is not None
                            else:
                                exists = Change.added in kinds
                            if exists:
                                names.add(name)
                            else:
                                names.discard(name)
                        for path in self._registered(path=folder / name, pinned=pinned):
                            registered[path] = child_stamp(folder=pinned, name=path.name)
            except OSError as error:
                logger.warning("Could not inspect a watched entry", extra={"error_class": type(error).__name__})
        self._stop_large_folders()
        changed_page = False
        for path, stamp in registered.items():
            changed_page |= self._reconcile(path=path, stamp=stamp)
        if changed_page:
            notifier_for(db_uri=self.db_uri).publish_state_change()

    def _audit(self, *, now: float) -> None:
        """Recover dropped notifications using only direct-root and registered-file metadata."""
        changed: _ChangeSet = set()
        roots = set(_sample(queue=self.audit_roots, limit=_AUDIT_ROOTS_PER_SECOND))
        files: dict[Path, list[Path]] = defaultdict(list)
        for path in _sample(queue=self.audit_files, limit=_AUDIT_FILES_PER_SECOND):
            if path not in self.retry_files:
                files[path.parent].append(path)

        for folder in roots | files.keys():
            try:
                with self._watch_folder(folder=folder) as pinned:
                    if pinned is None:
                        continue
                    if folder in roots:
                        stamp = directory_stamp(folder=pinned)
                        previous = self.folder_stamps.get(folder)
                        if previous is not None and previous[:2] != stamp[:2]:
                            self.replaced_roots.add(folder)
                            self.refresh.set()
                            continue
                        if folder in self.entries:
                            count = directory_count(folder=pinned)
                            if count is None:
                                # Filesystems without an entry count cannot distinguish a
                                # dropped create from other delivered changes by mtime alone.
                                if previous != stamp and now >= self.next_inventory_check.get(folder, 0.0):
                                    self._list_entries(folder=folder, pinned=pinned)
                                    self.next_inventory_check[folder] = now + 30
                            elif count != len(self.entries[folder]):
                                self._list_entries(folder=folder, pinned=pinned)
                            else:
                                self.folder_stamps[folder] = stamp
                        else:
                            self.folder_stamps[folder] = stamp
                    for path in files.get(folder, ()):
                        if path not in self.file_stamps or child_stamp(folder=pinned, name=path.name) != self.file_stamps[path]:
                            changed.add((Change.modified, os.fspath(path)))
            except OSError as error:
                logger.warning("Could not inspect a watched entry", extra={"error_class": type(error).__name__})
        self._stop_large_folders()
        self._process(changes=changed)

    def _watch_paths(self, *, roots: frozenset[Path]) -> tuple[Path, ...]:
        """The paths the native watch names for ``roots``. On macOS, the
        Library folder each page folder is in, the store's or a project's
        own, and each memory tier, less any of them inside another: the
        watch there covers what is below each path, and ``_process`` drops
        by its path every event outside ``roots``. Elsewhere, ``roots``."""
        if not _MACOS:
            return tuple(sorted(roots))
        tops: set[Path] = set()
        for folder in roots:
            watched = self.folders.get(folder)
            if watched is None:
                tops.add(folder)
            else:
                tops.add(watched.folder.picked_folder() or self.store or folder)
        return tuple(sorted(top for top in tops if tops.isdisjoint(top.parents)))

    def _open(self, *, paths: tuple[Path, ...]) -> _Subscription:
        new = watch(*paths, recursive=_MACOS, watch_filter=None, force_polling=False,
                    debounce=180, step=40, rust_timeout=200, yield_on_timeout=True,
                    raise_interrupt=False, ignore_permission_denied=True)
        if isinstance(new, ChildWatch):
            with self._helpers_lock:
                self.helpers = {helper for helper in self.helpers if not helper.ended} | {new}
            if self.done.is_set():
                # ``stop`` may have run before this helper was registered.
                new.close()
        return new

    def stop(self) -> None:
        """End the run. A helper's watch ends here, so a worker that waits
        for the helper's next line returns at once. A watch in this process
        yields within its timeout on its own."""
        self.done.set()
        self.refresh.set()
        with self._helpers_lock:
            helpers = set(self.helpers)
        for helper in helpers:
            helper.close()

    def _configure(self) -> bool:
        """Discover the watch targets and watch them. Answers False when a
        page folder went away before its watch opened, which leaves the
        previous watches and asks for another pass."""
        from cowork.factory.library_folder import _one_folder

        prior_pages, prior_page_stamps, prior_slots = self.pages, self.page_stamps, self.slots
        page_folders, tiers = self._discover()
        for path in prior_slots.keys() & self.slots.keys():
            if path.parent in self.roots and path.parent not in tiers:
                # Recheck the named slot when its entire tier disappears. An unsafe or unreadable
                # tier still fails the pinned read and keeps its existing decision.
                self._reconcile(path=path, stamp=None)
        roots = frozenset(page_folders | tiers)
        watched = self._watch_paths(roots=roots)
        replaced, self.replaced_roots = self.replaced_roots, set()
        initial: _ChangeSet = set()
        # A page folder that joins or leaves under a path the subscription
        # already names needs no new subscription.
        if watched != self.watched or replaced & roots or (roots and self.subscription is None):
            new = None
            try:
                if roots:
                    new = self._open(paths=watched)
                    try:
                        initial = next(new)  # Establish the replacement before releasing the previous watches.
                    except FileNotFoundError:
                        # A poll watcher refuses a page folder that a git switch
                        # took away after the discovery found it. With no watch
                        # to keep, the run loop waits and tries again.
                        if self.subscription is None:
                            raise
                        # The previous watches stay, and the next discovery
                        # leaves the folder out. That configure sees the pages
                        # and slots this pass registered as new, so it rechecks
                        # them once its subscription opens.
                        new.close()
                        self.pages, self.page_stamps, self.slots = prior_pages, prior_page_stamps, prior_slots
                        self.replaced_roots |= replaced
                        self.refresh.set()
                        return False
                if self.subscription is not None:
                    self._process(changes=next(self.subscription), overlap=True)
                    self.subscription.close()
                self.subscription = new
                self.watched = watched
            except BaseException:
                if new is not None:
                    new.close()
                raise
        new_roots = (roots - self.roots) | (roots & replaced)
        self.roots = roots
        self.unavailable_roots.intersection_update(roots)
        keyed: dict[str, list[Path]] = defaultdict(list)
        for folder in sorted(roots):
            for alias in {_path_key(path=folder), _path_key(path=Path(os.path.realpath(folder)))}:
                keyed[alias].append(folder)
        aliases: dict[str, tuple[Path, ...]] = {}
        exact: dict[str, set[Path]] = defaultdict(set)
        for alias, folders in keyed.items():
            if all(_one_folder(left=folders[0], right=other) for other in folders[1:]):
                aliases[alias] = tuple(folders)
                continue
            # Two folders that share a key on a volume that keeps case or
            # Unicode normalization apart, as ``Notes`` and ``notes`` on ext4:
            # each takes only the events for its own path.
            for folder in folders:
                for spelling in (os.fspath(folder), os.path.realpath(folder)):
                    exact[spelling].add(folder)
        self.aliases = aliases
        self.exact_aliases = {spelling: tuple(sorted(folders)) for spelling, folders in exact.items()}
        self.names_by_folder = {}
        for path in self.pages.keys() | self.slots.keys():
            if path.parent in roots:
                self.names_by_folder.setdefault(path.parent, {}).setdefault(path_key(path=path.name), []).append(path)
        self.retry_files = {p: retry for p, retry in self.retry_files.items() if p.parent in roots and (p in self.slots or p in self.pages)}
        self.file_stamps = {p: stamp for p, stamp in self.file_stamps.items() if p in self.slots or p in self.pages}
        live_pages = set(self.pages.values())
        self.page_states = {page: state for page, state in self.page_states.items() if page in live_pages}
        self.folder_stamps = {root: stamp for root, stamp in self.folder_stamps.items() if root in roots - replaced}
        self.audit_roots = _update_rotation(queue=self.audit_roots, current=set(roots))
        self.audit_files = _update_rotation(queue=self.audit_files, current={
            path for path in self.pages.keys() | self.slots.keys() if path.parent in roots
        })
        self.next_inventory_check = {root: when for root, when in self.next_inventory_check.items() if root in roots}
        self.entries = {folder: names for folder, names in self.entries.items()
                        if folder in page_folders and folder not in replaced}
        for folder in page_folders - self.entries.keys():
            with self._watch_folder(folder=folder) as pinned:
                if pinned is not None:
                    self._list_entries(folder=folder, pinned=pinned)
        # Recheck newly registered names **after** subscribing, including edits made during startup.
        for targets, old in ((self.pages, prior_pages), (self.slots, prior_slots)):
            for path, identity in targets.items():
                if path.parent in roots and (path.parent in new_roots or old.get(path) != identity):
                    initial.add((Change.modified, os.fspath(path)))
        self._process(changes=initial, overlap=True)
        self._stop_large_folders()
        return True

    def run(self) -> None:
        from cowork.factory.memory_watch import memory_tier_exists, track_memory_projects

        self.refresh.set()
        next_audit = next_missing = 0.0
        missing_delay = 0.5
        with track_memory_projects(db_uri=self.db_uri, refresh=self.refresh.set):
            try:
                while not self.done.is_set():
                    try:
                        if self.refresh.is_set():
                            self.refresh.clear()
                            # Read after the clear: a refresh asked for later sets the event
                            # again, and one asked for earlier is one this pass discovers.
                            with self.configured_changed:
                                reaching = self.requested
                            if self._configure():
                                with self.configured_changed:
                                    self.configured = max(self.configured, reaching)
                                    self.configured_changed.notify_all()
                        if self.subscription is None:
                            self.refresh.wait(0.25)
                        else:
                            self._process(changes=next(self.subscription))
                        now = monotonic()
                        due = {(Change.modified, os.fspath(path)) for path, (at, _) in self.retry_files.items() if at <= now}
                        if due:
                            self._process(changes=due)
                        if now >= next_audit:
                            self._audit(now=now)
                            next_audit = now + 1
                        if now >= next_missing:
                            found = (self._missing_page_folder_found()
                                     or any(memory_tier_exists(directory=folder, project_key=key)
                                            for folder, key in self.missing_tiers.items()))
                            missing_delay = 0.5 if found else min(3, missing_delay * 2)
                            next_missing = now + missing_delay
                            if found:
                                self.refresh.set()
                    except (OSError, OperationalError, RuntimeError, StopIteration) as error:
                        # ``stop`` ends a helper's watch, which the wait for its next line reports as a failure.
                        if not self.done.is_set():
                            logger.warning("Could not watch Factory folders", extra={"error_class": type(error).__name__})
                        if self.subscription is not None:
                            self.subscription.close()
                            self.subscription = None
                        self.roots = frozenset()
                        self.entries.clear()
                        self.refresh.set()
                        self.done.wait(1)
            finally:
                if self.subscription is not None:
                    self.subscription.close()


async def watch_library(*, db_uri: str) -> None:
    watcher = LibraryWatcher(db_uri=db_uri)
    with _registry_lock:
        _active[db_uri] = watcher
    worker = asyncio.create_task(asyncio.to_thread(watcher.run))
    try:
        await asyncio.shield(worker)
    finally:
        watcher.stop()
        try:
            await worker
        finally:
            with _registry_lock:
                _active.pop(db_uri, None)
