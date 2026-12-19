"""Delete Codex threads with no task runtime open, and rewrite Codex's stores without what a delete freed.

A Factory records delete removes a Codex · MindsHub agent's threads. While the
agent's task runtime is open, that runtime asks Codex (``thread/delete``).
For an agent that already ended, ``delete_threads`` starts a short-lived
``codex app-server`` on Code's shared Codex history and thread index for the
same request, so Codex removes each thread's rollout and its rows (title,
first message, logs) itself. It needs no credential: no turn runs. Codex's
delete leaves the threads a thread spawned, so ``thread_family`` reads them
first, and ``delete_threads`` returns each thread Codex can't be shown to
have deleted, so the caller keeps what names it for a retry.

Codex deletes those rows without zeroing them, so their bytes stay in its
SQLite files' free pages and write-ahead logs. ``scrub_stores`` rewrites each
store without its free pages and empties its log, as the Factory does for its
own database after a records delete, and removes the copies Codex keeps of a
store it found damaged.
"""

from __future__ import annotations

import logging
import os
import shutil
import sqlite3
import threading
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from cowork.coding.engines import codex_config

logger = logging.getLogger(__name__)

#: The folders Code's Codex homes share with the thread index's home, where
#: Codex keeps rollouts (``codex_config.prepare_home``). ``thread/delete``
#: resolves both under the app-server's own home.
_HISTORY = ("sessions", "archived_sessions")

#: The folder in Code's thread index where Codex moves a store it found
#: damaged, before it rebuilds the store from the rollouts.
_DB_BACKUPS = "db-backups"

#: How long the delete's app-server has from its start to its last answer. A
#: start runs it before the port binds, so one that never answers must not
#: hold the start: past this, it is closed, which fails every request still
#: waiting on it.
APP_SERVER_DEADLINE_S = 30.0


class LinkedCodexHome(OSError):
    """Code's Codex home is a link or a junction to another folder, which Code never makes
    (``codex_config.prepare_home``), so nothing is marked or scrubbed through it (``refuse_linked_home``)."""


def refuse_linked_home(index: Path) -> None:
    """Raise ``LinkedCodexHome`` when Code's Codex thread index ``index`` is a link or a junction.

    Code makes that folder itself, as a real folder. A link at its name
    points at another folder, such as ``~/.codex``, whose stores and the
    copies Codex keeps of them a scrub must not rewrite or remove. A name
    with nothing at it passes.
    """
    if index.is_symlink() or index.is_junction():
        raise LinkedCodexHome(f"Code's Codex home is a link: {index.name}")


def thread_family(*, cowork_root: Path, thread_ids: Sequence[str], task_folder: Path) -> list[str]:
    """Every Codex thread a Code task's delete covers, each after every thread it spawned.

    That is each of ``thread_ids``, each thread whose rollout Codex wrote
    through the task's own Codex home in ``task_folder`` (a sub-agent's or a
    reviewer's, or the task's own when its task file no longer names it), and
    every thread those spawned (``thread_spawn_edges``). Codex's
    ``thread/delete`` removes a thread's spawn edges but not the threads it
    spawned, so this reads them before anything is deleted, read-only, from
    Codex's thread index. A spawned thread comes first, so Codex never
    refuses a thread whose history another still references, and the threads
    found by the folder come before ``thread_ids``. Raises when a store of the
    index can't be read, so the caller deletes nothing it can't account for.
    """
    index = codex_config.persistent_home(cowork_root)
    found = [
        thread_id
        for prefix in _folder_prefixes(task_folder)
        for (thread_id,) in _state_rows(
            index=index, table="threads",
            statement="SELECT id FROM threads WHERE substr(rollout_path, 1, ?) = ? ORDER BY id",
            parameters=(len(prefix), prefix),
        )
    ]
    children: dict[str, list[str]] = {}
    for parent, child in _state_rows(
        index=index, table="thread_spawn_edges",
        statement="SELECT parent_thread_id, child_thread_id FROM thread_spawn_edges ORDER BY child_thread_id",
    ):
        children.setdefault(parent, []).append(child)
    family: list[str] = []
    seen: set[str] = set()
    for start in [*found, *thread_ids]:
        # Depth first, each thread written once all it spawned are: a cycle in a damaged index still ends.
        stack = [(start, False)]
        while stack:
            thread_id, expanded = stack.pop()
            if expanded:
                family.append(thread_id)
            elif thread_id not in seen:
                seen.add(thread_id)
                stack.append((thread_id, True))
                stack.extend((child, False) for child in children.get(thread_id, ()))
    return family


def delete_threads(*, cowork_root: Path, thread_ids: Sequence[str]) -> list[str]:
    """Ask Codex to delete each thread, in the order given, through one ``codex app-server`` for all of them,
    and return those it can't be shown to have deleted, in that order.

    The app-server's home is a new folder under ``cowork_root`` that links
    Code's shared history, and its ``sqlite_home`` is Code's thread index, as
    a Factory engine task's runtime has them. Codex's memories are off in it,
    so it extracts nothing from a rollout while it runs. Its start and its
    requests share ``APP_SERVER_DEADLINE_S``.

    A thread counts as deleted when Codex answers its ``thread/delete``, or
    when Codex's thread index holds no row for it: a thread Codex no longer
    finds, one an earlier removal deleted, and every thread under the code
    sandbox, where Codex never starts and so never wrote one. A thread Codex
    refuses, an app-server that can't start or runs out of time, and an index
    that can't be read are each logged with the error's class, and then the
    threads whose rows may stay are returned. Only a failure before Codex
    starts raises, such as a module that can't be loaded or the sandbox
    setting that can't be read, and the caller then keeps every thread.
    """
    if not thread_ids:
        return []
    from cowork.code_sandbox import code_sandbox_on

    answered = set() if code_sandbox_on() else _ask_codex_to_delete(cowork_root=cowork_root, thread_ids=thread_ids)
    left = [thread_id for thread_id in thread_ids if thread_id not in answered]
    if not left:
        return []
    try:
        indexed = {
            thread_id
            for (thread_id,) in _state_rows(
                index=codex_config.persistent_home(cowork_root), table="threads",
                statement=f"SELECT id FROM threads WHERE id IN ({', '.join('?' * len(left))})", parameters=left,
            )
        }
    except Exception as error:
        logger.warning(
            "Codex's thread index couldn't be read; the threads Codex didn't delete stay for a retry",
            extra={"event": "codex_thread_index_unreadable", "error_class": type(error).__name__},
        )
        return left
    return [thread_id for thread_id in left if thread_id in indexed]


def _ask_codex_to_delete(*, cowork_root: Path, thread_ids: Sequence[str]) -> set[str]:
    """The threads a short-lived app-server answered ``thread/delete`` for (``delete_threads``)."""
    from openai_codex.client import CodexClient, CodexConfig
    from openai_codex.generated.v2_all import ThreadDeleteResponse

    index = codex_config.persistent_home(cowork_root)
    deleted: set[str] = set()
    timed_out = threading.Event()
    try:
        with TemporaryDirectory(dir=cowork_root, prefix=".codex-thread-delete-") as folder:
            home = Path(folder)
            for name in _HISTORY:
                history = index.resolve() / name
                history.mkdir(mode=0o700, parents=True, exist_ok=True)
                codex_config.link_history(link=home / name, history=history)
            client = CodexClient(config=CodexConfig(
                cwd=str(home), env={"CODEX_HOME": str(home)},
                config_overrides=(f"sqlite_home={codex_config.toml_string(str(index))}", "features.memories=false"),
                client_name="mindshub_cowork", client_title="MindsHub Cowork",
            ))

            def expire() -> None:
                timed_out.set()
                client.close()

            deadline = threading.Timer(APP_SERVER_DEADLINE_S, expire)
            deadline.daemon = True
            deadline.start()
            try:
                client.start()
                if timed_out.is_set():
                    # The deadline passed before the process existed, so its close found nothing to stop.
                    raise TimeoutError("the app-server's deadline passed during its start")
                client.initialize()
                for thread_id in thread_ids:
                    if timed_out.is_set():
                        break
                    try:
                        client.request("thread/delete", {"threadId": thread_id}, response_model=ThreadDeleteResponse)
                    except Exception as error:
                        logger.warning(
                            "Codex didn't delete a deleted agent's thread; it stays for a retry",
                            extra={"event": "codex_thread_delete_failed", "error_class": type(error).__name__},
                        )
                    else:
                        deleted.add(thread_id)
            finally:
                deadline.cancel()
                client.close()
    except Exception as error:
        logger.warning(
            "Codex couldn't start to delete deleted agents' threads; they stay for a retry",
            extra={"event": "codex_thread_delete_unavailable", "error_class": type(error).__name__},
        )
    if timed_out.is_set():
        logger.warning(
            "Codex's app-server didn't finish deleting threads in time and was closed; the rest stay for a retry",
            extra={"event": "codex_thread_delete_timed_out", "deadline_s": APP_SERVER_DEADLINE_S},
        )
    return deleted


def _folder_prefixes(folder: Path) -> set[str]:
    """How a rollout path in Codex's index can start when Codex wrote it under ``folder``.

    Codex resolves its home before it names a rollout, so the resolved form
    is the one it writes. The form as given is kept for a Codex that doesn't,
    and on Windows the extended-length form a resolved Windows path can take.
    """
    resolved = str(folder.resolve())
    prefixes = {str(folder) + os.sep, resolved + os.sep}
    if os.name == "nt":
        prefixes.add("\\\\?\\" + resolved + os.sep)
    return prefixes


def _state_rows(
    *, index: Path, table: str, statement: str, parameters: Sequence[object] = (),
) -> list[tuple[object, ...]]:
    """The rows ``statement`` reads from each of Codex's thread index stores
    (``state_<version>.sqlite``) that holds ``table``, on read-only connections.

    An index folder that doesn't exist holds none. Any other failure to list
    or read a store raises.
    """
    try:
        entries = sorted(index.iterdir())
    except FileNotFoundError:
        return []
    rows: list[tuple[object, ...]] = []
    for path in entries:
        if not (path.name.startswith("state_") and path.suffix == ".sqlite") or path.is_symlink() or not path.is_file():
            continue
        # mode=ro: this never writes a store Codex owns, nor turns its log into a file of ours.
        connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=1)
        try:
            if connection.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)).fetchone():
                rows += connection.execute(statement, tuple(parameters)).fetchall()
        finally:
            connection.close()
    return rows


def scrub_stores(*, cowork_root: Path) -> bool:
    """Rewrite each of Codex's SQLite stores in Code's thread index without
    its free pages, empty its log, and remove the copies Codex keeps of a
    store it found damaged. Returns whether every store came out clean.

    Runs after ``delete_threads`` or a runtime's ``thread/delete``. A store
    another Codex process keeps busy, a recovery copy that can't be removed,
    or a store that fails another way is logged with its error's class, and
    the answer is False, so the caller scrubs again later. So is a Codex
    home that is a link, through which nothing is touched
    (``refuse_linked_home``). Never raises.
    """
    index = codex_config.persistent_home(cowork_root)
    try:
        refuse_linked_home(index)
        entries = sorted(index.iterdir())
    except FileNotFoundError:
        return True
    except OSError as error:
        _log_scrub_failure(error=error)
        return False
    clean = True
    for path in entries:
        if path.suffix != ".sqlite":
            continue
        try:
            if path.is_symlink() or not path.is_file():
                continue
            # A short wait: Codex holds its stores only for moments, and the delete's reply waits on this.
            connection = sqlite3.connect(path, timeout=1, isolation_level=None)
            try:
                # VACUUM writes the rebuilt store through the log, and the checkpoint moves it into the
                # file and empties the log, frames from before the delete included.
                connection.execute("VACUUM")
                busy, _, _ = connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            finally:
                connection.close()
        except Exception as error:
            _log_scrub_failure(error=error)
            clean = False
            continue
        if busy:
            logger.warning(
                "A Codex store's log stays until a later scrub: another Codex process reads it",
                extra={"event": "codex_store_scrub_busy"},
            )
            clean = False
    return _remove_db_backups(index=index) and clean


def _remove_db_backups(*, index: Path) -> bool:
    """Remove the copies Codex moved aside of stores it found damaged, which hold what those stores held.

    Codex reads nothing back from them once it rebuilt the stores. A link at
    the folder's name is left alone, never followed. Returns False, after
    logging, when they can't be removed.
    """
    backups = index / _DB_BACKUPS
    try:
        if backups.is_symlink() or backups.is_junction() or not backups.is_dir():
            return True
        shutil.rmtree(backups)
    except OSError as error:
        _log_scrub_failure(error=error)
        return False
    return True


def _log_scrub_failure(*, error: BaseException) -> None:
    logger.warning(
        "A Codex store keeps the bytes of a deleted thread until a later scrub",
        extra={"event": "codex_store_scrub_failed", "error_class": type(error).__name__},
    )
