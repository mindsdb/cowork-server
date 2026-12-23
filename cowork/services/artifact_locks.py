"""Per-slug publish locks for the autopublish reconciler.

Placed at `<artifacts_base>/.locks/<slug>.lock`, deliberately OUTSIDE the artifact
folders: `services.artifacts._user_files` walks a folder recursively and only
filters housekeeping names at the top level, so a lock file inside an artifact
would count as user content — moving `content_mtime`, making an empty artifact
look non-empty, and (under `static/`) riding along into a fullstack bundle.

`services.artifacts.list_artifacts` skips it by name, because every entry it
walks that starts with a dot is housekeeping rather than an artifact. Do not
rely on the absent `metadata.json` to hide this directory: an enumerator that
opens a folder before checking still finds it, which is what happened when the
symlink hardening replaced the old `metadata.json` pre-check.

The reconciler releases the lock on every way out of a publish attempt but two,
including a failure or a cancel before the upload is handed to its thread. It
deliberately does NOT release it when a publish wait times out, or when a
cancel (a Stop, a shutdown) lands once the upload is handed to
`asyncio.to_thread`. In both cases the upload may be running or still queued
for a thread. A running upload cannot be cancelled and may still write
`.published.json`, so releasing would let a second publisher into the same
slug; a queued one never runs, but the reconciler cannot tell the two apart
and keeps the lock either way. A TTL is what prevents a permanently stuck lock
in those cases.

A file lock rather than an asyncio.Lock because contention is genuinely
cross-process: `deployment/cowork-server/values.yaml` now runs `replicaCount: 2`
(the turn record buffer and the in-flight turn registry moved to Redis, so the
old single-replica pin is gone), and every replica mounts the same artifacts
tree. An in-process lock would only serialize one pod against itself.

On a shared network filesystem (EFS / RWX PVC) `O_CREAT|O_EXCL` is best-effort,
so two replicas can still both enter the same slug. That is tolerated: the real
defence against a duplicate published artifact is reusing `report_id` from
`.published.json`, which makes a second publish overwrite the same report rather
than mint a second URL.
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path

from cowork.common.paths import open_fd

logger = logging.getLogger(__name__)

LOCKS_DIRNAME = ".locks"


def _lock_path(artifacts_base: Path, slug: str) -> Path:
    """The lock file of one artifact folder. The slug comes from a folder an
    HTTP route resolved, so it must be one plain path component: anything
    that could name another place (a separator, `.` or `..`, a NUL) is
    refused with ValueError, and the lock stays inside the locks folder."""
    if not isinstance(slug, str):
        raise ValueError("Invalid artifact slug for a publish lock")
    # The path is built from the basename, never from the slug as given.
    name = os.path.basename(slug)
    if not name or name != slug or name in (".", "..") or "\0" in name or "\\" in name:
        raise ValueError("Invalid artifact slug for a publish lock")
    return Path(artifacts_base) / LOCKS_DIRNAME / f"{name}.lock"


def _create_exclusive(path: Path) -> bool:
    try:
        fd = open_fd(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return False
    except OSError:
        logger.warning("Could not create publish lock %s", path, exc_info=True)
        return False
    try:
        os.write(fd, f"{os.getpid()}\n".encode())
    except OSError:
        pass
    finally:
        os.close(fd)
    return True


def acquire(artifacts_base: Path, slug: str, *, ttl_s: float) -> bool:
    """Try to take the publish lock for one slug. True when acquired.

    A lock older than `ttl_s` is treated as abandoned and stolen. Any filesystem
    error is reported as "not acquired": skipping a publish this turn is safe (the
    next turn retries), publishing twice is not.
    """
    try:
        path = _lock_path(artifacts_base, slug)
    except ValueError:
        logger.warning("Refused a publish lock for an invalid slug")
        return False
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        logger.warning("Could not create locks dir %s", path.parent, exc_info=True)
        return False

    if _create_exclusive(path):
        return True

    try:
        age = time.time() - path.stat().st_mtime
    except OSError:
        return False
    if age < ttl_s:
        return False
    try:
        os.unlink(path)
    except OSError:
        return False
    return _create_exclusive(path)


def refresh(artifacts_base: Path, slug: str) -> None:
    """Restart the lock's TTL from now. A publish thread calls it once the
    upload service accepts the job, so the TTL then covers the job poll alone,
    however long the work before it and the upload took. Silent when the lock
    is gone.
    """
    try:
        os.utime(_lock_path(artifacts_base, slug))
    except (FileNotFoundError, ValueError):
        pass
    except OSError:
        logger.warning("Could not refresh publish lock for %s", slug, exc_info=True)


def release(artifacts_base: Path, slug: str) -> None:
    """Drop the lock. Call this on a way out where the upload was never handed
    to its thread, or has returned or raised. Never call it after a publish
    timeout, or after a cancel once the upload is handed to its thread, whether
    it runs or is still queued (see the module docstring). Silent when already
    gone.
    """
    try:
        _lock_path(artifacts_base, slug).unlink(missing_ok=True)
    except ValueError:
        pass
    except OSError:
        logger.warning("Could not release publish lock for %s", slug, exc_info=True)
