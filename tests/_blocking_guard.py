"""A runtime guard for blocking work where it stops other requests.

cowork-server answers every request from one event loop. A stat, a listing or
an open under COWORK_HOME, an NFS hard mount on hosted pods, that runs on the
loop stops every request on the pod until the file server answers. The same
call on one of anyio's default threads takes a thread that every
authenticated request's sync dependencies need, and on a database unit's
thread it holds a pooled connection while it waits. A pool checkout on the
loop stops the loop for up to POOL_TIMEOUT when the pool is full. File store
work belongs in ``run_efs`` and database work in ``run_db`` (cowork/db/units.py).

The guard wraps the ``os`` calls that read, change or close a file or folder
(``_PATH_PARAMETERS``), ``open`` and ``io.open``, and listens for SQLAlchemy
pool checkouts. A call is file store work when a path it names, by position
or by keyword, is under COWORK_HOME, or when it names a file descriptor. The
guard records a site:

* on a thread running an event loop: a pool checkout, and file store work.
  The site is the innermost coroutine on the stack, the one that stopped the
  loop, when it is cowork's. Under a library's coroutine, such as FastAPI's
  running a cowork validator, it is the outermost cowork function that
  coroutine called, or when it called none, the next cowork coroutine out. In
  a loop callback, which runs under no coroutine, it is the outermost cowork
  function the callback ran, not the code that drives the loop.
* on a worker thread, anyio's or the loop's default executor's, that
  ``run_efs`` did not start: file store work. The site is the outermost
  cowork function on the thread's stack, the one handed to the thread, past
  ``run_db``'s own runner and past lambdas, so a unit handed over as
  ``lambda session: _list_projects(session, principal)`` is
  ``_list_projects``. When the thread runs no cowork function, as when a
  bare ``os.stat`` is handed over, the site is the coroutine that called
  ``anyio.to_thread.run_sync``, ``asyncio.to_thread`` or
  ``loop.run_in_executor``, read when it made that call, since ``gather``,
  ``run_to_completion`` and task groups start the hand-over in a task of its
  own. When that coroutine is a library's, the site is the route whose
  request it answers, as Starlette's ``FileResponse`` stats and opens its
  file after its route returned, or else the cowork coroutine that awaits it.

A site also names its leaf: ``path:qualname`` of the cowork function nearest
the call, past the file helpers in cowork/common/paths.py, or the helper
itself when the site's own function called it. For a call a library handed
over it is the library's coroutine that handed it over, and when nothing
nearer is cowork's it is the site's own function. So new work below a listed
function is a new site, even when it goes through a listed helper, and so is
a new outermost function that calls a listed leaf. On a worker thread the
site is the function handed over, so a new coroutine that hands a listed
function to a thread is the listed site, not a new one.

File store work counts only in org tenancy, where COWORK_HOME is the shared
file store: when the environment names it, as ``org_deployment`` does, or
when the settings ``get_app_settings()`` already holds name it, as a test
that patches their ``tenancy_mode`` does. A test that patches one module's
own check, such as its ``_org_mode``, switches that module and not the
deployment, so the guard doesn't count it. On a desktop COWORK_HOME is a
local disk, and its file work on the loop is the desktop's own trade. A stat
of ``<COWORK_HOME>/.env`` doesn't count either: pydantic-settings fixes the
dotenv chain when cowork is imported, and this suite imports it in local
tenancy, so an org-tenancy test stats a file an org pod's chain leaves out
(``_env_file_chain``).

Nothing is recorded for work a test arranged: a call whose innermost
coroutine is a test's, such as a stub that runs a unit inline, a function a
test handed to a thread, or a call a test's coroutine handed over. Nor is it
for a call the garbage collector makes: a file an earlier test left open is
closed in whatever runs when a collection starts.

Each site is checked against ``ALLOWLIST``. An entry names a function's sites
of one kind by their leaves, with its reason; ``(ANY_LEAF,)`` lists every
leaf, for a function whose reason covers its whole body, such as a
desktop-only route. A site no entry lists fails the test that reached it. A
listed leaf no test reached fails the session, but only on a full-suite run,
since what a runtime guard finds depends on which tests ran
(``StaleEntryCheck``).
"""
from __future__ import annotations

import asyncio
import builtins
import gc
import inspect
import io
import os
import sys
import sysconfig
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from inspect import CO_ASYNC_GENERATOR, CO_COROUTINE
from pathlib import Path
from types import CodeType, FrameType
from typing import NamedTuple

import anyio
import anyio.to_thread
import pytest
import starlette.concurrency
from sqlalchemy import event
from sqlalchemy.pool import Pool

import cowork
from scripts.blocking_guard_evidence import BROAD_COHORT, sidecar
from scripts.pytest_inventory import _publish, source_identity
from cowork.common import paths
from cowork.common.settings.app_settings import get_app_settings
from cowork.db import units

LOOP_FILE_STORE = "file store on the loop"
THREAD_FILE_STORE = "file store off run_efs"
LOOP_POOL_CHECKOUT = "pool checkout on the loop"
ANY_LEAF = "*"

_COWORK_DIR = os.path.dirname(os.path.abspath(cowork.__file__)) + os.sep
_REPO_DIR = os.path.dirname(_COWORK_DIR.rstrip(os.sep)) + os.sep
_TESTS_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep
_UNITS_FILE = os.path.abspath(units.__file__)
#: The shared file helpers: a leaf is named past them.
_FILE_HELPERS = os.path.abspath(paths.__file__)
#: What runs a loop callback: the frames below it drive the loop.
_CALLBACK_RUNNER = asyncio.events.Handle._run.__code__
#: Where a library's code lives: a library's site is named under these.
_LIBRARY_DIRS = tuple(
    sorted({sysconfig.get_paths()[key] + os.sep for key in ("purelib", "platlib", "stdlib")}, key=len, reverse=True)
)
#: Code that hands a call to a thread for its caller: the coroutine that
#: handed the call over is the first one past these.
_THREAD_HELPERS = (
    os.path.dirname(os.path.abspath(anyio.__file__)) + os.sep,
    os.path.abspath(starlette.concurrency.__file__),
    _UNITS_FILE,
)
_ASYNC_CODE = CO_COROUTINE | CO_ASYNC_GENERATOR
_LAMBDA = "<lambda>"

#: Each wrapped ``os`` call and its parameters that name a path or a file
#: descriptor, in order. ``None`` marks one that names neither: symlink's
#: first is the text of the link it makes.
_PATH_PARAMETERS: dict[str, tuple[str | None, ...]] = {
    "stat": ("path",),
    "lstat": ("path",),
    "fstat": ("fd",),
    "open": ("path",),
    "scandir": ("path",),
    "listdir": ("path",),
    "access": ("path",),
    "readlink": ("path",),
    "statvfs": ("path",),
    "mkdir": ("path",),
    "rmdir": ("path",),
    "unlink": ("path",),
    "remove": ("path",),
    "rename": ("src", "dst"),
    "replace": ("src", "dst"),
    "link": ("src", "dst"),
    "symlink": (None, "dst"),
    "chmod": ("path",),
    "utime": ("path",),
    "truncate": ("path",),
    "read": ("fd",),
    "write": ("fd",),
    "pread": ("fd",),
    "pwrite": ("fd",),
    "fsync": ("fd",),
    "fdatasync": ("fd",),
    "ftruncate": ("fd",),
    "fchmod": ("fd",),
    "fchown": ("fd",),
    "chown": ("path",),
    "lchown": ("path",),
    "close": ("fd",),
}
_OPEN_PARAMETERS = ("file",)
_DIR_FD_KEYWORDS = ("dir_fd", "src_dir_fd", "dst_dir_fd")


class Site(NamedTuple):
    path: str
    function: str
    kind: str
    leaf: str


class Allowed(NamedTuple):
    """One ALLOWLIST entry: a function's sites of one kind, by their leaves,
    and why the work may stay."""

    path: str
    function: str
    kind: str
    leaves: tuple[str, ...]
    reason: str

    def lists(self, site: Site) -> bool:
        if (self.path, self.function, self.kind) != (site.path, site.function, site.kind):
            return False
        return self.leaves == (ANY_LEAF,) or site.leaf in self.leaves


ALLOWLIST: tuple[Allowed, ...] = (
    Allowed('cowork/server.py', 'lifespan', LOOP_POOL_CHECKOUT, (ANY_LEAF,), 'startup work before uvicorn binds the port, when no request waits on the loop'),
    Allowed('cowork/api/v1/endpoints/coding.py', 'inference_proxy', LOOP_POOL_CHECKOUT, (ANY_LEAF,), 'desktop only (LoopbackDesktopOnly on the router)'),
    Allowed('cowork/api/v1/endpoints/publish.py', 'list_publishable_endpoint', LOOP_POOL_CHECKOUT, (ANY_LEAF,), 'desktop only (DesktopOnly on the publish router)'),
    Allowed('cowork/api/v1/endpoints/publish.py', 'list_versions_endpoint', LOOP_POOL_CHECKOUT, (ANY_LEAF,), 'desktop only (DesktopOnly on the publish router)'),
    Allowed('cowork/api/v1/endpoints/settings.py', 'write_raw_settings', LOOP_POOL_CHECKOUT, (ANY_LEAF,), 'desktop only (LoopbackDesktopOnly)'),
    Allowed('cowork/services/providers.py', 'warm_enabled_model_map', LOOP_POOL_CHECKOUT, (ANY_LEAF,), 'desktop only: the boot warm and POST /api/v1/settings/raw, which org tenancy skips and refuses'),
    Allowed('cowork/services/artifacts.py', 'mount_preview', LOOP_FILE_STORE, (ANY_LEAF,), 'desktop only (DesktopOnly on POST /api/v1/artifacts/preview-mount)'),
    Allowed('cowork/services/publish.py', 'publish_artifact', THREAD_FILE_STORE, (ANY_LEAF,), "the three publish uploads (live sync, publish after an access change, autopublish) run it on the loop's default executor threads through asyncio.to_thread: mostly network time, and a burst of turn-end uploads must not take the file store slots (EFS_SLOTS)"),
)


def unlisted(found: Iterable[Site]) -> list[Site]:
    """The sites in ``found`` that no ALLOWLIST entry lists."""
    return sorted(site for site in found if not any(entry.lists(site) for entry in ALLOWLIST))


def unreached(reached: Iterable[Site]) -> list[Allowed]:
    """The ALLOWLIST entries with a leaf no site in ``reached`` has, each with
    only those leaves. An ANY_LEAF entry needs one site of its function."""
    reached = tuple(reached)
    stale = []
    for entry in ALLOWLIST:
        found = {site.leaf for site in reached if entry.lists(site)}
        if entry.leaves == (ANY_LEAF,):
            missing = () if found else entry.leaves
        else:
            missing = tuple(leaf for leaf in entry.leaves if leaf not in found)
        if missing:
            stale.append(entry._replace(leaves=missing))
    return stale


def listed_twice() -> list[Allowed]:
    """Entries that list a site another entry or leaf lists too: a second
    entry for one function and kind, a leaf named twice, or a leaf beside
    ANY_LEAF."""
    keys = [(entry.path, entry.function, entry.kind) for entry in ALLOWLIST]
    return [
        entry
        for entry, key in zip(ALLOWLIST, keys)
        if keys.count(key) > 1
        or len(set(entry.leaves)) < len(entry.leaves)
        or (ANY_LEAF in entry.leaves and len(entry.leaves) > 1)
    ]


class _Watch:
    """The sites found while a watch is open, from every thread."""

    def __init__(self, roots: tuple[str, ...]) -> None:
        self.roots = roots
        self.sites: set[Site] = set()
        self._lock = threading.Lock()

    def add(self, site: Site) -> None:
        with self._lock:
            self.sites.add(site)


_watches: list[_Watch] = []
_state = threading.local()
_homes: dict[str, tuple[str, ...]] = {}


class _HandedOver(NamedTuple):
    """Who handed the running thread its call: the site's function and leaf."""

    function: CodeType
    leaf: CodeType


#: Set by the wrappers of anyio.to_thread.run_sync and asyncio.to_thread,
#: both of which copy the caller's context into the thread, and of
#: loop.run_in_executor, which runs its call in a copy it sets.
_handed_over: ContextVar[_HandedOver | None] = ContextVar("blocking_guard_handed_over", default=None)


def _home_prefixes() -> tuple[str, ...]:
    """COWORK_HOME as given and with its links resolved, read on each call
    since tests point it elsewhere. Resolved once per value."""
    raw = os.environ.get("COWORK_HOME")
    if not raw:
        return ()
    prefixes = _homes.get(raw)
    if prefixes is None:
        given = os.path.abspath(os.path.expanduser(raw))
        prefixes = tuple({given, os.path.realpath(given)})
        _homes[raw] = prefixes
    return prefixes


def _names_the_file_store(target: object) -> bool:
    if isinstance(target, int):
        return True
    try:
        path = os.fspath(target)
    except TypeError:
        return False
    if isinstance(path, bytes):
        path = os.fsdecode(path)
    path = os.path.abspath(path)
    for home in _home_prefixes():
        if path == os.path.join(home, ".env"):
            return False
        if path == home or path.startswith(home + os.sep):
            return True
    return False


def _reaches_the_file_store(*, parameters: tuple[str | None, ...], args: tuple, kwargs: dict) -> bool:
    if any(kwargs.get(name) is not None for name in _DIR_FD_KEYWORDS):
        return True
    for position, name in enumerate(parameters):
        if name is None:
            continue
        target = args[position] if position < len(args) else kwargs.get(name)
        if target is not None and _names_the_file_store(target):
            return True
    return False


def _on_a_loop() -> bool:
    return asyncio.events._get_running_loop() is not None


def _on_a_worker() -> bool:
    thread = threading.current_thread()
    return type(thread).__name__ == "WorkerThread" or thread.name.startswith("asyncio_")


def _in_org_tenancy() -> bool:
    """Read from the environment, as tests set it, or from the settings
    get_app_settings() already holds. The guard never fills that cache: a
    call here before a test sets the deployment it builds would keep the
    wrong one."""
    if os.environ.get("COWORK_TENANCY_MODE") == "org":
        return True
    return bool(get_app_settings.cache_info().currsize) and get_app_settings().tenancy_mode == "org"


def _on_efs_thread() -> bool:
    marked = getattr(units, "on_efs_thread", None)
    return bool(marked and marked())


def _path_of(code: CodeType) -> str:
    """The code's file under site-packages or the standard library for a
    library's, else under the repo."""
    filename = code.co_filename
    base = next((root for root in _LIBRARY_DIRS if filename.startswith(root)), _REPO_DIR)
    return os.path.relpath(filename, base).replace(os.sep, "/")


class _Leaf:
    """The cowork function nearest a call past the file helpers, and the
    outermost file helper below it, as a walk out from the call finds them."""

    def __init__(self) -> None:
        self.nearest: CodeType | None = None
        self.helper: CodeType | None = None

    def passing(self, code: CodeType) -> None:
        """Note a cowork frame the walk passes."""
        if self.nearest is not None:
            return
        if code.co_filename == _FILE_HELPERS:
            self.helper = code
        else:
            self.nearest = code

    def of(self, function: CodeType) -> CodeType:
        """The leaf of a site whose own function is ``function``: the file
        helper it called itself, rather than the function again."""
        if self.nearest is None or self.nearest is function:
            return self.helper or function
        return self.nearest


def _site(function: CodeType, *, leaf: CodeType, kind: str) -> Site:
    return Site(_path_of(function), function.co_qualname, kind, f"{_path_of(leaf)}:{leaf.co_qualname}")


def _is_a_tests(code: CodeType) -> bool:
    return code.co_filename.startswith(_TESTS_DIR)


def _loop_site(frame: FrameType | None, *, roots: tuple[str, ...], kind: str) -> Site | None:
    leaf = _Leaf()
    called = None  # the outermost cowork function since the last coroutine
    while frame is not None and frame.f_code is not _CALLBACK_RUNNER:
        code = frame.f_code
        if code.co_filename != _UNITS_FILE:
            ours = code.co_filename.startswith(roots)
            if ours:
                leaf.passing(code)
            if code.co_flags & _ASYNC_CODE:
                if ours:
                    return _site(code, leaf=leaf.of(code), kind=kind)
                if _is_a_tests(code):
                    return None
                if called is not None:
                    return _site(called, leaf=leaf.of(called), kind=kind)
            elif ours:
                if called is None or code.co_name != _LAMBDA:
                    called = code
            elif _is_a_tests(code):
                called = None
        frame = frame.f_back
    return _site(called, leaf=leaf.of(called), kind=kind) if called is not None else None


def _thread_site(frame: FrameType | None, *, roots: tuple[str, ...], kind: str) -> Site | None:
    leaf = _Leaf()
    called = None
    tests_own = False
    while frame is not None:
        code = frame.f_code
        if code.co_filename != _UNITS_FILE:
            if code.co_filename.startswith(roots):
                leaf.passing(code)
                if called is None or code.co_name != _LAMBDA:
                    called = code
            elif _is_a_tests(code):
                called = None
                tests_own = True
        frame = frame.f_back
    if called is not None:
        return _site(called, leaf=leaf.of(called), kind=kind)
    if tests_own:
        return None
    handed_over = _handed_over.get()
    if handed_over is None:
        return None
    filename = handed_over.function.co_filename
    if filename.startswith(roots) or not filename.startswith((_COWORK_DIR, _TESTS_DIR)):
        return _site(handed_over.function, leaf=handed_over.leaf, kind=kind)
    return None


def _note_collection(phase: str, _info: dict) -> None:
    """A collection runs its finalizers on the thread that started it, between these two calls."""
    _state.collecting = phase == "start"


def _record(frame: FrameType, *, file_store: bool) -> None:
    if getattr(_state, "collecting", False):
        return
    if file_store and not _in_org_tenancy():
        return
    for watch in tuple(_watches):
        if _on_a_loop():
            kind = LOOP_FILE_STORE if file_store else LOOP_POOL_CHECKOUT
            site = _loop_site(frame, roots=watch.roots, kind=kind)
        elif file_store and _on_a_worker() and not _on_efs_thread():
            site = _thread_site(frame, roots=watch.roots, kind=THREAD_FILE_STORE)
        else:
            site = None
        if site is not None:
            watch.add(site)


def _guarded(real, *, parameters: tuple[str | None, ...]):
    def call(*args, **kwargs):
        if _watches and not getattr(_state, "busy", False):
            _state.busy = True
            try:
                if _reaches_the_file_store(parameters=parameters, args=args, kwargs=kwargs):
                    _record(sys._getframe(1), file_store=True)
            finally:
                _state.busy = False
        return real(*args, **kwargs)

    call.__wrapped__ = real
    return call


def _endpoint_of_request(frame: FrameType | None, *, leaf: CodeType) -> _HandedOver | None:
    """The route whose request a library's coroutine is answering, from the
    ASGI scope Starlette's router puts it in."""
    while frame is not None:
        scope = frame.f_locals.get("scope")
        endpoint = scope.get("endpoint") if isinstance(scope, dict) else None
        code = getattr(inspect.unwrap(endpoint), "__code__", None) if endpoint is not None else None
        if code is not None:
            return _HandedOver(code, leaf)
        frame = frame.f_back
    return None


def _awaiting_coroutine(frame: FrameType | None, *, leaf: CodeType) -> _HandedOver | None:
    while frame is not None:
        code = frame.f_code
        if code.co_flags & _ASYNC_CODE and code.co_filename.startswith((_COWORK_DIR, _TESTS_DIR)):
            return _HandedOver(code, leaf)
        frame = frame.f_back
    return None


def _handing_coroutine(frame: FrameType | None) -> _HandedOver | None:
    """The first coroutine past the thread helpers. A library's is named by
    the route whose response it sends, as Starlette sends a FileResponse
    after its route returned, or else by the cowork or test coroutine that
    awaits it, with the library's code as the leaf."""
    while frame is not None:
        code = frame.f_code
        if code.co_flags & _ASYNC_CODE and not code.co_filename.startswith(_THREAD_HELPERS):
            if code.co_filename.startswith((_COWORK_DIR, _TESTS_DIR)):
                return _HandedOver(code, code)
            return (
                _endpoint_of_request(frame, leaf=code)
                or _awaiting_coroutine(frame.f_back, leaf=code)
                or _HandedOver(code, code)
            )
        frame = frame.f_back
    return None


def _handing_over(real):
    """Wrap a coroutine function that runs a call in a thread, so the thread
    knows who handed it the call. The caller is read at call time, because
    gather, run_to_completion and task groups start the coroutine in a task
    of its own."""

    def hand_over(*args, **kwargs):
        if not _watches:
            return real(*args, **kwargs)
        handed = _handing_coroutine(sys._getframe(1))

        async def run():
            token = _handed_over.set(handed)
            try:
                return await real(*args, **kwargs)
            finally:
                _handed_over.reset(token)

        return run()

    inspect.markcoroutinefunction(hand_over)
    hand_over.__wrapped__ = real
    return hand_over


def _handing_to_the_executor(real):
    """Wrap BaseEventLoop.run_in_executor, so the thread knows who handed it
    the call. run_in_executor runs the call in no copy of the caller's
    context, so the wrapper runs it in a copy that names the caller. A call
    asyncio.to_thread makes already names its caller and passes through."""

    def run_in_executor(self, executor, func, *args):
        if not _watches or _handed_over.get() is not None:
            return real(self, executor, func, *args)
        context = copy_context()
        context.run(_handed_over.set, _handing_coroutine(sys._getframe(1)))
        return real(self, executor, context.run, func, *args)

    run_in_executor.__wrapped__ = real
    return run_in_executor


def _on_checkout(_dbapi_connection, _record_, _proxy) -> None:
    if not getattr(_state, "busy", False):
        _state.busy = True
        try:
            _record(sys._getframe(1), file_store=False)
        finally:
            _state.busy = False


_SUPPORTS = (os.supports_fd, os.supports_dir_fd, os.supports_follow_symlinks, os.supports_effective_ids)
_originals: dict[tuple[object, str], object] = {}


def _replace(owner: object, *, name: str, wrapper) -> None:
    real = getattr(owner, name)
    _originals[(owner, name)] = real
    setattr(owner, name, wrapper)
    # Code that asks os which calls take a descriptor, a dir_fd or
    # follow_symlinks, as shutil and pytest's tmp_path do, gets the same answer.
    for supported in _SUPPORTS:
        if real in supported:
            supported.add(wrapper)


def install() -> None:
    """Wrap the calls and listen for checkouts. Once per process."""
    if _originals:
        return
    for name, parameters in _PATH_PARAMETERS.items():
        # Windows has no os.statvfs, and its desktop tests run under this guard too.
        if hasattr(os, name):
            _replace(os, name=name, wrapper=_guarded(getattr(os, name), parameters=parameters))
    guarded_open = _guarded(io.open, parameters=_OPEN_PARAMETERS)
    _replace(io, name="open", wrapper=guarded_open)
    _replace(builtins, name="open", wrapper=guarded_open)
    _replace(anyio.to_thread, name="run_sync", wrapper=_handing_over(anyio.to_thread.run_sync))
    _replace(asyncio, name="to_thread", wrapper=_handing_over(asyncio.to_thread))
    _replace(
        asyncio.BaseEventLoop,
        name="run_in_executor",
        wrapper=_handing_to_the_executor(asyncio.BaseEventLoop.run_in_executor),
    )
    event.listen(Pool, "checkout", _on_checkout)
    gc.callbacks.append(_note_collection)


@contextmanager
def watching(*, roots: tuple[str, ...] = (_COWORK_DIR,)) -> Iterator[set[Site]]:
    """The sites found while the block runs, in code under ``roots``, and a
    library's that hands a thread a call no cowork or test code awaits."""
    install()
    watch = _Watch(roots)
    _watches.append(watch)
    try:
        yield watch.sites
    finally:
        _watches.remove(watch)


def site_line(site: Site) -> str:
    return f"  ({site.path!r}, {site.function!r}, {site.kind!r}, {site.leaf!r})"


class StaleEntryCheck:
    """Fails a full unit run that leaves a listed leaf unreached.

    A run is full when it collected every test file under ``tests_dir``
    outside integration/, deselected and filtered nothing, ran every test
    body, and was not stopped early: only then is a leaf no test reached
    stale rather than unreached. A test file that skips itself at import
    counts as collected. A run that is not full says so in one line and why,
    except a run that only lists, --collect-only, --fixtures or
    --fixtures-per-test, whose output tools read as a list.

    Under pytest-xdist each worker reaches only its share of the sites, so a
    worker hands what it saw to the controller (``WORKER_OUTPUT_KEY``) and the
    controller decides on the merged run. A worker that ended without handing
    anything over makes the run not full.
    """

    WORKER_OUTPUT_KEY = "blocking_guard_stale_check"

    def __init__(self, *, tests_dir: Path, reached: set[Site]) -> None:
        self.tests_dir = tests_dir
        self.reached = reached
        self.collected: set[Path] = set()
        self.deselected = False
        self.workers_lost: list[str] = []
        self.workers: set[str] = set()
        self.ineligible_workers: set[str] = set()
        self.skipped_because: str | None = None
        self.stale: list[Allowed] = []

    def pytest_collectstart(self, collector: pytest.Collector) -> None:
        if isinstance(collector, pytest.Module):
            self.collected.add(collector.path)

    def pytest_deselected(self) -> None:
        self.deselected = True

    @pytest.hookimpl(optionalhook=True)
    def pytest_testnodedown(self, node, error) -> None:
        """On the xdist controller: merge one worker's sites, collected files
        and run state into this check. A worker that went down with an error
        or sent nothing is recorded as lost, since its sites are missing."""
        output = getattr(node, "workeroutput", {}).get(self.WORKER_OUTPUT_KEY)
        if error or output is None:
            self.workers_lost.append(node.gateway.id)
            return
        if node.gateway.id in self.workers:
            raise ValueError("Duplicate blocking guard worker handoff")
        self.workers.add(node.gateway.id)
        if output["ineligible_because"] is not None:
            self.ineligible_workers.add(node.gateway.id)
        # execnet carries only builtin types, so Site and Path cross as tuple and str.
        self.reached.update(Site(*site) for site in output["reached"])
        self.collected.update(Path(path) for path in output["collected"])
        self.deselected = self.deselected or output["deselected"]

    def hand_over_to_controller(self, session: pytest.Session, *, exitstatus: int) -> None:
        """On an xdist worker: put what this worker saw where the controller's
        ``pytest_testnodedown`` reads it."""
        session.config.workeroutput[self.WORKER_OUTPUT_KEY] = {
            "reached": [tuple(site) for site in self.reached],
            "collected": [str(path) for path in self.collected],
            "deselected": self.deselected,
            "ineligible_because": self.not_an_execution(session, exitstatus=exitstatus),
        }

    def not_an_execution(self, session: pytest.Session, *, exitstatus: int) -> str | None:
        """Explain incomplete execution independently of which modules were selected."""
        config = session.config
        option = config.option
        if exitstatus not in (pytest.ExitCode.OK, pytest.ExitCode.TESTS_FAILED):
            return f"the run ended with exit status {int(exitstatus)}"
        # pytest sets setuponly for --setup-plan too.
        if option.setuponly:
            return "--setup-only runs no test bodies"
        if self.workers_lost:
            return f"pytest-xdist worker {', '.join(self.workers_lost)} ended without handing over its sites"
        if self.deselected or option.keyword or option.markexpr:
            return "tests were deselected"
        if session.shouldstop or session.shouldfail:
            return "the run stopped early"
        if self.ineligible_workers:
            return "a worker did not complete execution"
        return None

    def required_files(self) -> set[Path]:
        """Return the original guard's complete non-integration test-file scope."""
        return {
            path
            for path in self.tests_dir.rglob("test_*.py")
            if "integration" not in path.relative_to(self.tests_dir).parts
        }

    def not_a_full_run(self, session: pytest.Session, *, exitstatus: int) -> str | None:
        """Explain incomplete execution or collection of only part of the suite."""
        reason = self.not_an_execution(session, exitstatus=exitstatus)
        if reason is not None:
            return reason
        every_file = self.required_files()
        collected = every_file & self.collected
        if collected != every_file:
            return f"it collected {len(collected)} of {len(every_file)} test files"
        return None

    def export(self, session: pytest.Session, *, exitstatus: int) -> None:
        """Publish an opted-in broad controller's declaration and normalized observations."""
        inventory = session.config.pluginmanager.getplugin("cowork-test-inventory")
        if inventory is None or not BROAD_COHORT.fullmatch(session.config.option.test_cohort or ""):
            return
        path = sidecar(inventory.path)
        if path.resolve().is_relative_to(inventory.root) or path.exists() or path.is_symlink():
            raise ValueError("Blocking guard output must be fresh and outside the checkout")
        if listed_twice():
            raise ValueError("Duplicate blocking guard declaration")
        required = {Site(entry.path, entry.function, entry.kind, leaf) for entry in ALLOWLIST for leaf in entry.leaves}
        missing = {Site(entry.path, entry.function, entry.kind, leaf) for entry in unreached(self.reached)
                   for leaf in entry.leaves}
        collection = session.config.option.collectonly
        _publish(path, {
            "schema_version": 1, "mode": "collection" if collection else "execution",
            "cohort": session.config.option.test_cohort,
            "revision": inventory.revision, "revision_end": source_identity(inventory.root),
            "run_id": os.environ.get("GITHUB_RUN_ID"), "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
            "required": [site._asdict() for site in sorted(required)],
            "reached": [] if collection else [site._asdict() for site in sorted(required - missing)],
            "required_files": sorted(path.relative_to(inventory.root).as_posix() for path in self.required_files()),
            "collected_files": sorted(path.relative_to(inventory.root).as_posix() for path in self.collected),
            "workers": sorted(self.workers), "workers_lost": sorted(self.workers_lost),
            "ineligible_because": "collection only" if collection else self.not_an_execution(session, exitstatus=exitstatus),
        })

    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        option = session.config.option
        if option.showfixtures or option.show_fixtures_per_test:
            return
        if hasattr(session.config, "workerinput"):
            self.hand_over_to_controller(session, exitstatus=exitstatus)
            return
        if option.collectonly:
            self.export(session, exitstatus=exitstatus)
            return
        self.skipped_because = self.not_a_full_run(session, exitstatus=exitstatus)
        if self.skipped_because is None:
            self.stale = unreached(self.reached)
        if self.stale:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
        self.export(session, exitstatus=exitstatus)

    def pytest_terminal_summary(self, terminalreporter) -> None:
        if self.skipped_because is not None:
            terminalreporter.write_line(
                f"The blocking guard's stale-entry check skipped: {self.skipped_because} (tests/_blocking_guard.py)."
            )
        if self.stale:
            terminalreporter.write_line("tests/_blocking_guard.py's ALLOWLIST names sites no test reached:", red=True)
            for entry in self.stale:
                for leaf in entry.leaves:
                    terminalreporter.write_line(site_line(Site(entry.path, entry.function, entry.kind, leaf)), red=True)
