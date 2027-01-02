"""Docs on disk: one artifact folder per doc, the doc itself in ``doc.cdoc.json``.

A doc is an ordinary anton artifact (``metadata.json`` with ``type:
"document"`` and ``primary: "doc.cdoc.json"``), so the artifacts library,
cards, provenance and deletion all work on it unchanged. What this module
adds is the doc's own write path:

- every write goes through :func:`mutate_batch`, which serialises writers of one
  doc (the agent's tool calls and the person typing in the editor) on the
  doc's lock, applies the changes to a fresh read, and replaces the file
  once, atomically. The lock holds across processes too: hosted, two replicas
  serve one shared tree, and each would otherwise write its own rev N+1 over
  the other's;
- every write belongs to an editing session: one reply of the agent's, or a
  stretch of a person's typing. When the next session starts, the doc as the
  last one left it is kept as a version in ``.revisions/doc-history/``
  (housekeeping the content walk already skips), so the doc before any agent
  reply can be brought back, and the versions read as who did what, when.

The agent's code can write in an artifact's folder, so every read and write
here goes through the folder opened without following a link: a link (or a
second name) planted where the doc keeps a file is refused or replaced, never
followed, and a write never brings back a folder that was deleted. The
history goes through the artifact journal (``cowork.services.artifact_journal``),
which works the same way.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import stat
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NamedTuple, TypeVar

from anton.core.artifacts import ArtifactStore
from anton.core.artifacts.models import ARTIFACT_ID_SLUG_PREFIX_LEN

from cowork.common.paths import (
    O_NOFOLLOW,
    O_NONBLOCK,
    PinnedDir,
    dir_atomic_write,
    dir_lstat,
    dir_mkdir,
    dir_open,
    dir_rmtree,
    dir_unlink,
    open_pinned_child,
    pinned_dir,
    read_bounded,
)
from cowork.services import app_written
from cowork.services.artifact_identity import _write_metadata
from cowork.services.artifact_journal import (
    read_journal_file,
    read_journal_json,
    remove_journal_file,
    write_journal_file,
)
from cowork.services.artifact_lock import artifact_lock
from cowork.services.artifact_metadata import ArtifactMetadata

from . import doc_diff
from .applied import without_applied
from .changelog import ChangeLog, LogUnavailable, State, Timed, file_hash, new_batch
from .hub import doc_topic
from .model import Doc, DocError, normalize_doc, same_ids
from .rebase import Trail
from .render import doc_html

logger = logging.getLogger(__name__)

DOC_FILENAME = "doc.cdoc.json"
DOC_SUFFIX = ".cdoc.json"
# The doc rendered as a standalone page: what "Open in browser" shows and what
# sharing publishes (through the same publish flow, and access, as any HTML
# artifact). Rendered once a doc's edits pause (cowork.docs.writer), and by
# whoever is about to publish it.
DOC_HTML = "doc.html"
HISTORY_DIR = (".revisions", "doc-history")
# The history's folder in the artifact's journal (.revisions).
_HISTORY = HISTORY_DIR[1]
HISTORY_KEEP = 100
# And only as many of the newest as fit in this: at up to MAX_DOC_BYTES each,
# a hundred versions could hold 800 MB of one doc.
HISTORY_MAX_BYTES = 50 * 1024 * 1024
# A person's session ends when they pause this long, or once it has run this
# long; the agent's ends with its reply. Hours of typing are then a handful of
# versions, not one, and not one every few seconds.
SESSION_PAUSE_S = 5 * 60
SESSION_MAX_S = 30 * 60
# A write that only continues a session records its time at most this often.
SESSION_SAVE_S = 10
# Agent replies whose doc-before is already kept. Two agents may take turns, so
# the last one alone is not enough.
TURNS_KEPT = 50
# A batch ends once the docs its edits made pass this: each is held whole until it is answered.
MAX_BATCH_DOC_BYTES = 64 * 1024 * 1024
# The log's share of one hold of the doc's lock.
LOG_BUDGET_S = 1.0
# How long a file older than the log is read again, before its rev is given up on.
LAG_WAIT_S = 1.0
MAX_DOC_BYTES = 8 * 1024 * 1024
_MAX_DOC_MB = MAX_DOC_BYTES // (1024 * 1024)
# More than the page of the largest doc takes, its text escaped.
_MAX_PAGE_BYTES = 8 * MAX_DOC_BYTES
_MAX_METADATA_BYTES = 1024 * 1024

_locks: dict[str, _DocLock] = {}
_locks_guard = threading.Lock()

T = TypeVar("T")


class NewDoc(NamedTuple):
    folder: Path
    slug: str
    artifact_id: str
    doc: Doc


class Write(NamedTuple):
    """One change to a doc. ``change`` takes the doc and the edits before it (``Trail``)
    and returns (new doc, result), or the doc it was given when there is nothing to
    write. A result's "changes" is what the log records of it; without one the docs are
    compared. ``turn`` names the agent reply it is part of. ``own_version``: a version
    of its own (a restore), kept with these fields. ``client_id`` and ``seq`` are its
    client's name and number for it. ``waits``: a shared page doesn't follow this write
    by itself, and waits for the person's next publish."""

    change: Callable[[Doc, Trail], tuple[Doc, Any]]
    by: str
    turn: str | None = None
    user_id: str | None = None
    own_version: dict[str, Any] | None = None
    client_id: str | None = None
    seq: int | None = None
    waits: bool = False


class Wrote(NamedTuple):
    """What one change of a batch did: the doc just before it and just after it."""

    before: Doc
    doc: Doc
    result: Any


class _DocLock:
    """One doc's write lock: re-entrant in this process, and held across processes.

    Threads here queue on an ``RLock``. The outermost hold also takes the
    artifact's lock file (``artifact_lock``), which another process on the
    same tree (a second replica) takes too. The lock file is not re-entrant,
    so a write made while the lock is already held (``cloud.apply_edit`` holds
    it around its check and the write it guards) re-enters only the ``RLock``.
    """

    def __init__(self, folder: Path) -> None:
        self._folder = folder
        self._local = threading.RLock()
        self._depth = 0  # changed only by the thread holding _local
        self._file = ExitStack()
        self._file_held: Callable[[], bool] = lambda: False

    def __enter__(self) -> None:
        self._enter(None)

    @contextmanager
    def unless(self, give_up: Callable[[], bool] | None) -> Iterator[None]:
        """The same hold, its wait for the lock file ended early once ``give_up`` answers true."""
        self._enter(give_up)
        try:
            yield
        finally:
            self.__exit__()

    def _enter(self, give_up: Callable[[], bool] | None) -> None:
        self._local.acquire()
        try:
            if self._depth == 0:
                self._lock_file(give_up)
        except BaseException:
            self._local.release()
            raise
        self._depth += 1

    def _lock_file(self, give_up: Callable[[], bool] | None) -> None:
        if self._folder.is_symlink():
            # Never followed: the lock's folder would be made wherever it points.
            raise DocError("no_doc", "this doc no longer exists.")
        try:
            # Made here, without its parents: artifact_lock makes them, and a
            # write racing the doc's deletion would bring its folder back.
            (self._folder / ".revisions").mkdir(exist_ok=True)
            self._file_held = self._file.enter_context(artifact_lock(self._folder, give_up=give_up))
        except FileNotFoundError as exc:
            raise DocError("no_doc", "this doc no longer exists.") from exc
        except TimeoutError as exc:
            raise DocError("busy", "this doc is being saved elsewhere; try again in a moment.") from exc

    def held(self) -> bool:
        """Whether the lock file is still this process's. A holder paused past the
        lock's 30 seconds may find another replica took it over and wrote."""
        try:
            return self._file_held()
        except OSError:
            return False

    def __exit__(self, *exc_info: object) -> None:
        self._depth -= 1
        try:
            if self._depth == 0:
                self._file.close()
        finally:
            self._local.release()


def _lock_for(folder: Path) -> _DocLock:
    # Keyed by the doc's folder, its parents resolved but not the folder or the
    # doc file: a link planted there must not move the lock, and the
    # .revisions folder it makes, outside the artifact.
    folder = Path(folder)
    key = str(folder.parent.resolve() / folder.name)
    with _locks_guard:
        lock = _locks.get(key)
        if lock is None:
            lock = _locks[key] = _DocLock(Path(key))
        return lock


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def is_doc_primary(name: str | None) -> bool:
    return bool(name) and str(name).lower().endswith(DOC_SUFFIX)


@contextmanager
def doc_subfolder(folder: Path, *names: str, create: bool = False) -> Iterator[PinnedDir]:
    """The doc's folder, or the folder ``names`` below it, every level opened without
    following a link. With ``create`` the folders below it are made when missing; the
    doc's folder never is, so a write racing the doc's deletion can't bring it back.

    Raises DocError: no_doc when a folder is gone, bad_doc when a link (or anything but
    a folder) stands at one of the names.
    """
    with ExitStack() as opened:
        try:
            current = opened.enter_context(pinned_dir(folder, nofollow_base=True))
            for name in names:
                if create:
                    try:
                        dir_mkdir(current, name)
                    except FileExistsError:
                        pass
                current = open_pinned_child(current, name)
                opened.callback(current.close)
        except FileNotFoundError as exc:
            raise DocError("no_doc", "this doc no longer exists.") from exc
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                raise DocError("bad_doc", "a link stands where this doc keeps a folder; it is not followed.") from exc
            raise
        yield current


def read_child(d: PinnedDir, name: str, *, max_bytes: int) -> bytes:
    """The bytes of the file ``name`` in ``d``, not following a link.

    Only a regular file with one name is read (a hard link could be any file the
    agent's code can read), and never past ``max_bytes``. Raises FileNotFoundError
    when there is none, DocError("bad_doc") for anything else at the name, and
    DocError("too_big") past the cap.
    """
    for last_try in (False, False, True):
        try:
            fd = dir_open(d, name, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise DocError("bad_doc", f"{name} in this doc's folder is a link; it is not followed.") from exc
            raise
        try:
            found = os.fstat(fd)
        except OSError:
            os.close(fd)
            raise
        if found.st_nlink != 0 or last_try:
            break
        os.close(fd)  # a write put a new file at the name since the open: that one is the doc
    try:
        if not stat.S_ISREG(found.st_mode) or found.st_nlink != 1:
            raise DocError("bad_doc", f"{name} in this doc's folder is not a file this doc wrote.")
        if found.st_size > max_bytes:
            raise DocError("too_big", f"{name} is larger than {max_bytes // (1024 * 1024) or 1} MB and cannot be read.")
        return b"".join(read_bounded(fd, found.st_size))
    finally:
        os.close(fd)


def write_child(folder: Path, name: str, payload: bytes, *, below: tuple[str, ...] = ()) -> None:
    """Replace the file ``name`` in the doc's folder (or the folder ``below`` it, made when
    missing) in one durable step. A link or second name at ``name`` is replaced, never
    written through."""
    with doc_subfolder(folder, *below, create=True) as d:
        try:
            dir_atomic_write(d, name, content=payload)
        except FileNotFoundError as exc:  # the folder went while this wrote
            raise DocError("no_doc", "this doc no longer exists.") from exc


def child_exists(folder: Path, name: str, *, below: tuple[str, ...] = ()) -> bool:
    """Whether a regular file is at ``name`` (not followed) in the doc's folder or ``below`` it."""
    try:
        with doc_subfolder(folder, *below) as d:
            return stat.S_ISREG(dir_lstat(d, name).st_mode)
    except (DocError, OSError):
        return False


def remove_child(folder: Path, name: str) -> None:
    """Remove the name ``name`` from the doc's folder; a link goes, never what it points to."""
    try:
        with doc_subfolder(folder) as d:
            dir_unlink(d, name)
    except FileNotFoundError:
        pass


def _meta_in(d: PinnedDir) -> dict[str, Any]:
    """The ``metadata.json`` in the artifact's opened folder; {} when it is missing or unreadable."""
    try:
        meta = json.loads(read_child(d, "metadata.json", max_bytes=_MAX_METADATA_BYTES))
    except (OSError, ValueError, DocError):
        return {}
    return meta if isinstance(meta, dict) else {}


def read_metadata(d: PinnedDir) -> ArtifactMetadata:
    """The ``metadata.json`` in the artifact's opened folder, not following a link
    (read_child). Raises what read_child raises, and ValueError when it won't parse."""
    return ArtifactMetadata.parse(read_child(d, "metadata.json", max_bytes=_MAX_METADATA_BYTES).decode("utf-8"))


def _read_meta(folder: Path) -> dict[str, Any]:
    """The artifact's ``metadata.json``; {} when it is missing or unreadable."""
    try:
        with doc_subfolder(folder) as d:
            return _meta_in(d)
    except (OSError, ValueError, DocError):
        return {}


def _doc_file(folder: Path, meta: dict[str, Any]) -> Path:
    primary = meta.get("primary")
    if is_doc_primary(primary):
        candidate = (folder / primary).resolve()
        if candidate.parent == folder.resolve():
            return candidate
    return folder / DOC_FILENAME


def doc_file(folder: Path) -> Path:
    """The doc file in an artifact folder: the recorded primary, else the default name."""
    return _doc_file(folder, _read_meta(folder))


def _doc_meta(folder: Path) -> dict[str, Any] | None:
    """The artifact's metadata ({} when unreadable) if ``folder`` holds a doc, else None.

    One open of the folder serves both reads; a link at ``folder`` or anything
    but a folder there fails it, so is not a doc.
    """
    try:
        with doc_subfolder(folder) as d:
            meta = _meta_in(d)
            return meta if stat.S_ISREG(dir_lstat(d, _doc_file(folder, meta).name).st_mode) else None
    except (DocError, OSError):
        return None


def is_doc_folder(folder: Path) -> bool:
    return _doc_meta(folder) is not None


def _read_bytes(folder: Path, *, missing: DocError) -> bytes:
    """The doc file in ``folder``; ``missing`` when there is none."""
    name = doc_file(folder).name
    try:
        with doc_subfolder(folder) as d:
            return read_child(d, name, max_bytes=MAX_DOC_BYTES)
    except FileNotFoundError as exc:
        raise missing from exc
    except DocError as exc:
        if exc.code == "no_doc":
            raise missing from exc
        if exc.code == "too_big":
            raise DocError("too_big", f"this doc is larger than {_MAX_DOC_MB} MB and cannot be opened.") from exc
        raise


def _parse(raw: bytes) -> Any:
    try:
        return json.loads(raw.decode("utf-8"))
    except ValueError as exc:
        raise DocError("bad_doc", f"the doc file is not valid JSON ({exc}).") from exc
    except RecursionError as exc:
        raise DocError("bad_doc", "the doc file is nested too deeply to read.") from exc


def doc_mtime(folder: Path) -> int:
    try:
        return doc_file(folder).stat().st_mtime_ns
    except OSError:
        return 0


def read_doc(folder: Path) -> tuple[Doc, State]:
    """The doc and which state of the file it is, from one read."""
    raw = _read_bytes(folder, missing=DocError("no_doc", f"this artifact is not a doc (no {DOC_FILENAME})."))
    found = file_hash(raw)
    # Blocks written by hand may have no id: whoever reads this file must give them the same ones.
    with same_ids(found):
        doc = normalize_doc(_parse(raw))
    return doc, State(doc["rev"], found)


def load_doc(folder: Path) -> Doc:
    return read_doc(folder)[0]


def doc_digest(folder: Path) -> str:
    """The doc file's digest as ``app_written`` keeps it, the same as ``State.hash``."""
    return file_hash(_read_bytes(folder, missing=DocError("no_doc", "this doc no longer exists.")))


def _encode(doc: Doc) -> bytes:
    payload = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(payload) > MAX_DOC_BYTES:
        raise DocError("too_big", f"the doc would exceed {_MAX_DOC_MB} MB; move bulky data to its own tab "
                       "or a dataset artifact.")
    return payload


def check_writable(doc: Doc) -> bytes:
    """``doc`` as its file holds it. Refuses a change that would write a doc that no longer loads or is too big."""
    normalize_doc(doc)
    return _encode(doc)


# ---------------------------------------------------------------- history


def version_name(rev: int) -> str:
    """A kept version's file in the history folder."""
    return f"{rev:07d}.json"


def read_version_bytes(folder: Path, rev: int) -> bytes | None:
    """Kept version ``rev`` as stored, or None when there is none. Raises OSError
    (JournalFileRefused) for anything at its name the history never writes."""
    return read_journal_file(folder, _HISTORY, version_name(rev), max_bytes=MAX_DOC_BYTES)


def _read_index(folder: Path) -> list[dict[str, Any]]:
    try:
        data = read_journal_json(folder, _HISTORY, "index.json")
    except (OSError, ValueError):
        return []
    return data if isinstance(data, list) else []


def open_session(folder: Path) -> dict[str, Any] | None:
    """The session that made the doc as it is now: who, which agent reply, when it started and last wrote."""
    try:
        data = read_journal_json(folder, _HISTORY, "open.json")
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _write_session(folder: Path, session: dict[str, Any]) -> None:
    write_journal_file(folder, _HISTORY, "open.json", content=json.dumps(session).encode("utf-8"))


def _stamp(now: float) -> str:
    return datetime.fromtimestamp(now, timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _seconds_since(stamp: Any, now: float) -> float:
    try:
        return now - datetime.fromisoformat(str(stamp).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return float("inf")


def _turns(session: dict[str, Any] | None) -> list[str | None]:
    """The agent replies whose doc-before is kept."""
    if session is None:
        return []
    turns = session.get("turns")
    if isinstance(turns, list):
        return turns
    # A session recorded before the list was: the one reply it named.
    return [session.get("turn")] if session.get("by") == "agent" else []


def _people(session: dict[str, Any]) -> list[str]:
    people = session.get("people")
    return people if isinstance(people, list) else []


def _new_session(write: Write, stamp: str, turns: list[str | None]) -> dict[str, Any]:
    session: dict[str, Any] = {"by": write.by, "turn": write.turn, "started": stamp, "last": stamp, "turns": turns}
    if write.user_id and write.by != "agent":
        session["people"] = [write.user_id]
    if write.own_version is not None:
        session["own"] = write.own_version
    return session


def _session_ends(session: dict[str, Any] | None, *, by: str, turn: str | None, now: float) -> bool:
    """Whether a write by ``by`` (in agent reply ``turn``) starts a session rather than continuing ``session``.

    An agent reply starts one with its first write only. After that its writes
    join whatever session is open, so a person typing while the agent makes
    fifty edits leaves two versions, not a hundred.
    """
    if session is None or "own" in session:
        return True
    if by == "agent":
        return turn not in _turns(session)
    return (session.get("by") == "agent"
            or _seconds_since(session.get("last"), now) >= SESSION_PAUSE_S
            or _seconds_since(session.get("started"), now) >= SESSION_MAX_S)


class _Session:
    """The doc's open editing session, for as long as one batch holds the lock."""

    def __init__(self, folder: Path, on_disk: Doc, still_ours: Callable[[], None]) -> None:
        self._folder = folder
        self._on_disk = on_disk
        self._still_ours = still_ours
        self._session = open_session(folder)
        self._changed = False
        self._later: list[tuple[Doc, dict[str, Any] | None]] = []

    def record(self, current: Doc, write: Write) -> None:
        """Continue the session for a write that replaces ``current``, or start one.

        Starting one keeps ``current`` as the version the previous session left:
        at once when that is the doc the file holds, else once this batch is
        saved, so a write that fails leaves no version of a doc nobody ever saw.
        A write that is a version of its own always starts one, and the next
        write after it does too.
        """
        now = time.time()
        turns = _turns(self._session)
        if write.by == "agent" and write.turn not in turns:
            turns = [*turns, write.turn][-TURNS_KEPT:]
        if write.own_version is not None or _session_ends(self._session, by=write.by, turn=write.turn, now=now):
            if current is self._on_disk:
                if current["rev"] > 0:
                    self._still_ours()
                    _keep_version(self._folder, current, self._session)
            else:
                self._later.append((current, self._session))
            self._session = _new_session(write, _stamp(now), turns)
            self._changed = True
            return
        session = self._session
        assert session is not None
        if write.by == "agent":
            if session.get("by") != "agent" and not session.get("agent"):
                session["agent"] = True
                self._changed = True
        elif write.user_id and write.user_id not in _people(session):
            session["people"] = [*_people(session), write.user_id]
            self._changed = True
        if self._changed or _seconds_since(session.get("last"), now) >= SESSION_SAVE_S:
            session["last"] = _stamp(now)
            self._changed = True

    def save(self) -> None:
        """Keep what this batch left behind. After the doc is written: a reply whose
        first edit failed must not count as one whose doc-before is kept."""
        for doc, session in self._later:
            _keep_version(self._folder, doc, session)
        self._later = []
        if self._changed and self._session is not None:
            _write_session(self._folder, self._session)
            self._changed = False


def _keep_version(folder: Path, doc: Doc, session: dict[str, Any] | None) -> None:
    """Keep ``doc`` as the version ``session`` left behind."""
    index = _read_index(folder)
    if index and index[-1].get("rev") == doc["rev"]:
        return
    payload = _encode(without_applied(doc))
    write_journal_file(folder, _HISTORY, version_name(doc["rev"]), content=payload)
    made = session or {}  # a doc written before sessions were recorded: when, but not who
    entry: dict[str, Any] = {"rev": doc["rev"], "at": made.get("last") or doc.get("updated_at") or now_iso(),
                             "started": made.get("started"), "by": made.get("by"),
                             "title": doc.get("title", ""), "bytes": len(payload)}
    for field, value in (("people", _people(made)), ("agent", made.get("agent"))):
        if value:
            entry[field] = value
    if made.get("first"):
        entry["first"] = True  # the doc as first written, not what's left once older versions are let go
    entry.update(made.get("own") or {})
    index.append(entry)
    dropped = len(index) - _versions_kept(folder, index)
    for old in index[:dropped]:
        try:
            remove_journal_file(folder, _HISTORY, version_name(int(old["rev"])))
        except (OSError, KeyError, ValueError, TypeError):
            pass
    write_journal_file(folder, _HISTORY, "index.json", content=json.dumps(index[dropped:]).encode("utf-8"))


def _versions_kept(folder: Path, index: list[dict[str, Any]]) -> int:
    """How many of the newest versions stay: HISTORY_KEEP at most, within HISTORY_MAX_BYTES, and never none."""
    total = 0
    for kept, entry in enumerate(reversed(index)):
        total += _version_bytes(folder, entry)
        if kept == HISTORY_KEEP or (kept and total > HISTORY_MAX_BYTES):
            return kept
    return len(index)


def _version_bytes(folder: Path, entry: dict[str, Any]) -> int:
    size = entry.get("bytes")
    if isinstance(size, int):
        return size
    try:  # a version kept before the index recorded sizes
        return len(read_version_bytes(folder, int(entry["rev"])) or b"")
    except (OSError, KeyError, ValueError, TypeError):
        return 0


def list_history(folder: Path) -> list[dict[str, Any]]:
    """Kept versions, newest first: each the doc as one editing session left it, and who, and when."""
    return list(reversed(_read_index(folder)))


# ---------------------------------------------------------------- writes


def write_html(folder: Path, doc: Doc) -> None:
    """Refresh doc.html from the doc. Best-effort: the doc file is the truth.
    A page that already shows the doc is left alone: a card's date is its files'."""
    try:
        page = doc_html(doc).encode("utf-8")
        if page_is_behind(folder) or _page_bytes(folder, len(page)) != page:
            write_child(folder, DOC_HTML, page)
        rendered = app_written.digest(page)
    except Exception:  # noqa: BLE001 - a page that failed to render must not fail the edit
        logger.warning("could not render %s", folder / DOC_HTML, exc_info=True)
        # What is at the page's name now can be anyone's.
        rendered = app_written.WAITS
    app_written.record(folder, {app_written.PAGE_PART: rendered})


def _page_bytes(folder: Path, most: int) -> bytes | None:
    try:
        with doc_subfolder(folder) as d:
            return read_child(d, DOC_HTML, max_bytes=most)
    except (DocError, OSError):
        return None


def page_digest(folder: Path) -> str:
    """The digest of doc.html as ``app_written`` keeps it, "" when it can't be read."""
    page = _page_bytes(folder, _MAX_PAGE_BYTES)
    return "" if page is None else app_written.digest(page)


def page_is_behind(folder: Path) -> bool:
    """Whether doc.html is missing or older than the doc it was rendered from."""
    try:
        with doc_subfolder(folder) as d:
            written = dir_lstat(d, _doc_file(folder, _meta_in(d)).name).st_mtime_ns
            try:
                return dir_lstat(d, DOC_HTML).st_mtime_ns < written
            except FileNotFoundError:
                return True
    except (DocError, OSError):
        return False


def _sync_card_title(folder: Path, title: str) -> None:
    """Best-effort: set ``name`` in ``metadata.json``, which the card and a lookup by
    title read, to the doc's title. A link at ``metadata.json`` is left as it is."""
    try:
        with doc_subfolder(folder) as d:
            if _meta_in(d).get("name") != title:
                _write_metadata(d, read_metadata(d).with_value("name", title))
        app_written.record(folder, {app_written.NAME_PART: app_written.digest(title.encode())})
    except FileNotFoundError:
        return  # no metadata, no card to rename
    except (OSError, ValueError, DocError) as exc:
        # No stack: it runs on every write of such a doc.
        logger.warning("could not set the card title of %s (%s)", folder, exc)


def doc_lock(folder: Path) -> _DocLock:
    """The lock every write to this doc holds, in this process and across processes.

    Re-entrant: a write may be made while holding it. Raises DocError("busy")
    when another process has held it for longer than ``artifact_lock`` waits.
    """
    return _lock_for(folder)


def with_doc(folder: Path, fn: Callable[[Doc, State], T], *, give_up: Callable[[], bool] | None = None) -> T:
    """``fn`` of the doc as it is now and which state of the file it is, under the doc's
    lock, so no write lands in between. ``give_up`` ends the wait for the lock file early."""
    with doc_lock(folder).unless(give_up):
        return fn(*read_doc(folder))


def _apply_one(current: Doc, write: Write, trail: Trail, session: _Session, folder: Path) -> tuple[Wrote, bytes | None]:
    """Run one change on ``current``; the doc file's new bytes, or None when nothing changed."""
    new_doc, result = write.change(current, trail)
    made = result.pop("changes", None) if isinstance(result, dict) else None
    if new_doc is current:
        return Wrote(current, current, result), None
    new_doc["updated_at"] = now_iso()
    payload = check_writable(new_doc)
    try:
        session.record(current, write)
    except OSError as exc:
        if write.own_version is not None:
            # A restore replaces the whole doc: without the version it
            # replaces kept, it couldn't be undone, so it doesn't go ahead.
            raise DocError("busy", "the doc's version history couldn't be saved, so it wasn't restored; "
                           "try again in a moment.") from exc
        # History is a safety net; never fail the edit over it.
        logger.warning("could not keep a version of %s", folder, exc_info=True)
    if trail.recording:
        if made is None and write.own_version is None:
            made = doc_diff.changes(current, new_doc)
        trail.add(doc_diff.entry(made, rev=new_doc["rev"], by=write.by, user_id=write.user_id,
                                 client_id=write.client_id, seq=write.seq))
    else:
        trail.add(None)
    return Wrote(current, new_doc, result), payload


def _with_log(folder: Path, log: Timed, give_up: Callable[[], bool] | None) -> tuple[Doc, State, bool]:
    """The doc to write on, its state, and whether the log's chain ends elsewhere, so a new
    one has to start. Raises LogUnavailable, and "busy" once ``give_up`` says so."""
    last = log.last()
    give_up_at = time.monotonic() + LAG_WAIT_S
    while True:
        doc, state = read_doc(folder)
        if last is None or last["hash"] == state.hash:
            return doc, state, False
        if last["rev"] <= doc["rev"]:
            return doc, state, True
        if time.monotonic() >= give_up_at:
            # The file went back to an older copy. A rev is never used twice, so go on from the log's.
            logger.warning("doc file is older than its log", extra={
                "event": "doc_log_ahead", "artifact_slug": folder.name})
            return {**doc, "rev": last["rev"]}, state, True
        if give_up is not None and give_up():
            raise DocError("busy", "the doc couldn't be saved right now; try again in a moment.")
        time.sleep(0.1)  # this host's view of the file may lag


def _log_batch(folder: Path, log: Timed, before: State, after: State, edits: list[dict[str, Any]], *,
               clear: bool) -> None:
    try:
        log.append(new_batch(before, after, edits), clear=clear)
    except LogUnavailable as exc:
        # The edits are saved. Whoever needs this batch finds the chain broken and reads the doc again.
        logger.warning("doc batch not logged", extra={
            "event": "doc_log_failed", "artifact_slug": folder.name, "reason": str(exc), "count": len(edits)})


def mutate_batch(
    folder: Path,
    writes: Sequence[Write],
    *,
    budget_s: float | None = None,
    give_up: Callable[[], bool] | None = None,
    after: Callable[[Doc], None] | None = None,
    log: ChangeLog | None = None,
    log_budget_s: float = LOG_BUDGET_S,
) -> list[Wrote | Exception]:
    """Apply ``writes`` in order under one hold of the doc's lock and write the file once.

    Answers each write in order: what it did, or the error that refused it; one
    refused leaves the others as they are. Past ``budget_s``, and from a write
    that is a version of its own on, the rest are left for the caller to send
    again, so the answer may be shorter than ``writes`` (never empty): such a
    write starts a batch, because the version it replaces must be the file's.
    ``give_up`` ends the wait for the lock file early, as busy. Raises when nothing
    at all was written: the lock or the file could not be had, or the lock was
    taken over meanwhile. ``after`` runs on the new doc once it is written, still
    under the lock: the page rendered from it can't be overtaken by an older one.
    A lock found lost after the write leaves the log, the history and ``after`` alone.

    ``log``: the batch is added to it under the same hold, and a late edit is carried
    over what it holds. Without the log, or when it doesn't answer within
    ``log_budget_s``, edits of the newest doc are written all the same.
    """
    name = doc_file(folder).name
    lock = _lock_for(folder)
    with lock.unless(give_up):
        started = time.monotonic()
        timed = Timed(log, doc_topic(folder), log_budget_s) if log is not None else None
        clear = False
        try:
            if timed is None:
                current, state = read_doc(folder)
            else:
                current, state, clear = _with_log(folder, timed, give_up)
            trail = Trail(state, timed)
        except LogUnavailable as exc:
            logger.warning("doc log not read", extra={
                "event": "doc_log_failed", "artifact_slug": folder.name, "reason": str(exc)})
            current, state = read_doc(folder)
            trail = Trail(state, timed, readable=False)

        def still_ours() -> None:
            if lock.held():
                return
            if not child_exists(folder, name):
                raise DocError("no_doc", "this doc no longer exists.")
            logger.warning("doc lock lost before the write", extra={
                "event": "doc_lock_lost", "artifact_slug": folder.name,
                "duration_ms": int((time.monotonic() - started) * 1000)})
            raise DocError("busy", "this doc is being saved elsewhere; try again in a moment.")

        session = _Session(folder, current, still_ours)
        payload: bytes | None = None
        out: list[Wrote | Exception] = []
        held_bytes = 0
        for write in writes:
            if out and budget_s is not None and time.monotonic() - started >= budget_s:
                break
            if held_bytes >= MAX_BATCH_DOC_BYTES:
                break
            if payload is not None and write.own_version is not None:
                break
            try:
                wrote, written = _apply_one(current, write, trail, session, folder)
            except Exception as exc:  # noqa: BLE001 - this write's answer; the others stand
                out.append(exc)
                continue
            out.append(wrote)
            if written is not None:
                current, payload = wrote.doc, written
                held_bytes += len(written)
        if payload is None:
            return out
        still_ours()
        waits = any(
            write.waits for write, wrote in zip(writes, out, strict=False)
            if isinstance(wrote, Wrote) and wrote.doc is not wrote.before
        )
        written_now = file_hash(payload)
        # A file the app didn't write holds text nobody was asked about, and it goes on in what is written now.
        held = waits or app_written.state(folder, app_written.DOC_PART, state.hash) == "changed"
        digests = {app_written.DOC_PART: app_written.WAITS if held else written_now}
        if not waits and app_written.state(folder, app_written.SENDING_PART, state.hash) == "ours":
            # On top of the doc a publish sends, whose text is no longer unasked once the page is out.
            digests[app_written.SENDING_PART] = written_now
        write_child(folder, name, payload)
        app_written.record(folder, digests)
        if not lock.held():
            # Another replica took the lock over: the history and the page are its now.
            logger.warning("doc lock lost during the write", extra={
                "event": "doc_lock_lost", "artifact_slug": folder.name,
                "duration_ms": int((time.monotonic() - started) * 1000)})
            return out
        if timed is not None and trail.readable:
            _log_batch(folder, timed, state, State(current["rev"], written_now), trail.added, clear=clear)
        try:
            session.save()
        except Exception:  # noqa: BLE001 - history is a safety net; the edits are saved
            logger.warning("could not record who wrote %s", folder, exc_info=True)
        # Against the metadata, not the previous doc: a doc renamed before this
        # sync existed catches up on its next write.
        _sync_card_title(folder, current["title"])
        if after is not None:
            after(current)
        return out


def mutate_doc(
    folder: Path,
    change: Callable[[Doc, Trail], tuple[Doc, T]],
    *,
    by: str,
    turn: str | None = None,
    own_version: dict[str, Any] | None = None,
    after: Callable[[Doc], None] | None = None,
) -> tuple[Doc, T]:
    """One write on its own (mutate_batch). Returns the new doc and ``change``'s result."""
    [out] = mutate_batch(folder, [Write(change, by, turn, own_version=own_version)], after=after)
    if isinstance(out, Exception):
        raise out
    return out.doc, out.result


def create_doc_folder(artifacts_dir: Path, *, title: str, description: str, doc: Doc,
                      by: str = "agent", turn: str | None = None) -> NewDoc:
    """Register a new document artifact and write its doc (the doc's id becomes the artifact's).

    Writing it opens the doc's first editing session, ``by`` and in ``turn``.
    """
    _encode(doc)  # a doc too big to write is refused before any folder is made
    store = ArtifactStore(artifacts_dir)
    artifact = store.create(name=title, description=description, type="document", primary=DOC_FILENAME)
    folder = store.folder_for(artifact.slug)
    # No lock: nothing else knows this folder until this returns.
    stamp = now_iso()
    written = {**doc, "id": artifact.id, "created_at": doc.get("created_at") or stamp, "updated_at": stamp}
    payload = _encode(written)
    try:
        write_child(folder, DOC_FILENAME, payload)
        app_written.record(folder, {
            app_written.DOC_PART: file_hash(payload), app_written.NAME_PART: app_written.digest(artifact.name.encode()),
            app_written.SHARING_PART: app_written.NOT_SHARED,
        })
    except BaseException:
        # A folder with no doc in it would sit in the library as a broken artifact.
        _remove_folder(Path(artifacts_dir), artifact.slug)
        raise
    try:
        turns = [turn] if by == "agent" else []
        _write_session(folder, {**_new_session(Write(lambda d, _trail: (d, None), by, turn), stamp, turns), "first": True})
    except OSError:
        logger.warning("could not record who wrote %s", folder, exc_info=True)
    return NewDoc(folder, artifact.slug, artifact.id, written)


def _remove_folder(artifacts_dir: Path, slug: str) -> None:
    """Remove the artifact folder ``slug`` this process just made, through the artifacts
    folder's descriptor: a link at the name goes, never what it points to."""
    try:
        with pinned_dir(artifacts_dir) as d:
            dir_rmtree(d, slug)
    except OSError:
        logger.warning("could not remove the unfinished doc %s", artifacts_dir / slug, exc_info=True)


def _listed_names(base: Path) -> list[str]:
    """``base``'s entries, in the order sorting their paths gives (case-blind on Windows)."""
    try:
        return sorted(os.listdir(base), key=os.path.normcase)
    except (FileNotFoundError, NotADirectoryError):
        return []


def _doc_folders(base: Path, names: Iterable[str]) -> Iterator[tuple[Path, dict[str, Any]]]:
    """The doc folders among ``names``, listed from ``base``, in that order, each with its metadata."""
    for name in names:
        folder = base / name
        meta = None if name.startswith(".") else _doc_meta(folder)
        if meta is not None:
            yield folder, meta


def _has_id(meta: dict[str, Any], hexref: str) -> bool:
    # Empty only for a ref of dashes, which must not match a doc whose metadata is unreadable.
    return bool(hexref) and str(meta.get("id", "")).replace("-", "").lower() == hexref


def find_doc_folder(artifacts_dir: Path, ref: str) -> Path:
    """A doc folder by artifact id (dashed or not), slug, or exact title.

    The folder named ``ref`` is read first, then those whose name ends in
    ``-<id[:8]>`` as anton names new artifacts, so a slug or an id is found
    without reading the rest. A title, or an id its folder's name doesn't
    carry, reads every artifact's metadata.
    """
    ref = (ref or "").strip()
    if not ref:
        raise DocError("no_doc", "name the doc: its id, slug or title (list_docs shows them).")
    base = Path(artifacts_dir)
    if not base.is_dir():
        raise DocError("no_doc", f"no doc {ref!r}: this project has no artifacts yet.")
    hexref = ref.replace("-", "").lower()
    suffix = f"-{hexref[:ARTIFACT_ID_SLUG_PREFIX_LEN]}"
    names = sorted(_listed_names(base), key=lambda name: (name != ref, not name.endswith(suffix)))
    by_title = []
    for folder, meta in _doc_folders(base, names):
        if folder.name == ref or _has_id(meta, hexref):
            return folder
        if str(meta.get("name", "")).strip().lower() == ref.lower():
            by_title.append(folder)
    if len(by_title) == 1:
        return by_title[0]
    if len(by_title) > 1:
        raise DocError("ambiguous", f"{len(by_title)} docs are titled {ref!r}; pass the id from list_docs.")
    raise DocError("no_doc", f"no doc {ref!r} in this project; list_docs shows the docs that exist.")


def list_doc_folders(artifacts_dir: Path) -> list[dict[str, Any]]:
    """The project's docs, newest first: id, slug, title, rev and tabs.

    Read lightly (no validation of every block), so a project full of long
    docs lists quickly; a doc that won't open says so when it is opened.
    """
    out = []
    base = Path(artifacts_dir)
    for folder, meta in _doc_folders(base, _listed_names(base)):
        try:
            raw = _parse(_read_bytes(folder, missing=DocError("no_doc", "")))
        except DocError:
            continue
        if not isinstance(raw, dict) or not isinstance(raw.get("tabs"), list):
            continue
        tabs = [t for t in raw["tabs"] if isinstance(t, dict)]
        out.append({
            "id": meta.get("id") or raw.get("id", ""),
            "slug": folder.name,
            "title": str(raw.get("title") or "Untitled doc"),
            "rev": raw.get("rev", 0),
            "updated_at": raw.get("updated_at", ""),
            "tabs": [{"id": t.get("id", ""), "title": t.get("title", ""), "blocks": len(t.get("blocks") or [])}
                     for t in tabs],
        })
    out.sort(key=lambda d: d.get("updated_at") or "", reverse=True)
    return out
