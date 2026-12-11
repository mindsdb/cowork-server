"""Renaming an artifact and keeping its shared link's title in step.

The name lives in metadata.json (`name`); the slug and folder never change,
so links keep working. A published artifact's link shows the name as its
title: every publish sends it, and a rename sets it through the publisher's
title route without republishing the files.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import urllib.error
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal

logger = logging.getLogger(__name__)

#: Longest name a rename accepts. A longer existing name is cut, not refused,
#: when it becomes a link title.
ARTIFACT_NAME_MAX_CHARS = 200
_WHITESPACE_RUN = re.compile(r"\s+")


class ArtifactNameError(ValueError):
    """A name a rename can't take; the text is the user-facing reason."""


class DocRenameRefused(Exception):
    """A doc keeps its title in the doc and renames through `rename_doc`."""


def _one_line(value: str) -> str:
    return _WHITESPACE_RUN.sub(" ", value).strip()


def normalize_artifact_name(value: object) -> str:
    if not isinstance(value, str) or not _one_line(value):
        raise ArtifactNameError("The name can't be empty.")
    name = _one_line(value)
    if len(name) > ARTIFACT_NAME_MAX_CHARS:
        raise ArtifactNameError(f"The name can be at most {ARTIFACT_NAME_MAX_CHARS} characters.")
    return name


def link_title(name: str | None) -> str | None:
    if not isinstance(name, str):
        return None
    return _one_line(name)[:ARTIFACT_NAME_MAX_CHARS].rstrip() or None


def write_artifact_name(source, folder: Path, name: str) -> None:
    """Set `name` in *folder*'s metadata.json. Every level from the project's
    trusted anchor is opened without following a link: in org mode the agent
    can swap the folder's ancestors as well as the folder.

    Other keys and their order stay; `updatedAt` and the file's mtime stay
    too, so a rename does not move the artifact up the list."""
    from cowork.common.paths import dir_stat
    from cowork.docs.store import is_doc_folder, read_metadata
    from cowork.services.artifact_identity import _write_metadata, opened_artifact_folder, restore_entry_times

    if is_doc_folder(folder):
        raise DocRenameRefused()
    with opened_artifact_folder(source, folder.name) as d:
        current = read_metadata(d)
        if current.name == name:
            return
        try:
            before = dir_stat(d, "metadata.json", follow_symlinks=False)
        except OSError:
            before = None
        _write_metadata(d, current.with_value("name", name))
        restore_entry_times(d, "metadata.json", before)


LinkTitle = Literal["none", "updated", "failed", "unsupported"]
SYNC_LINK_TITLE_BUDGET_S = 10.0
# The turn end runs before the reply's last frame: keep its wait short.
TURN_LINK_TITLE_BUDGET_S = 5.0


def artifact_name(root: Path) -> str | None:
    """The name in *root*'s metadata.json, read without following a link: it
    goes out as the link's title, so a planted link must not choose it."""
    from cowork.common.paths import pinned_dir
    from cowork.docs.store import DocError, read_metadata

    try:
        with pinned_dir(root, nofollow_base=True) as d:
            return read_metadata(d).name
    except (OSError, ValueError, DocError):
        return None


def artifact_link_title(root: Path, published_dir: Path, published_key: str, artifacts_base: Path) -> str | None:
    """The artifact's name as its link title, when (*published_dir*,
    *published_key*) is the page the artifact at *root* publishes (a doc's is
    doc.html, a primary in a subfolder lives in that subfolder); None for
    another page in it or a loose file, which keep their page title."""
    from cowork.services.publish import _resolve_publish_target

    if not (root / "metadata.json").is_file():
        return None
    _target, own_dir, own_key, _fullstack = _resolve_publish_target(root, container_dirs=[artifacts_base])
    if own_key != published_key or os.path.realpath(own_dir) != os.path.realpath(published_dir):
        return None
    return link_title(artifact_name(root))


def artifact_root(artifact: Path, artifacts_base: Path) -> Path | None:
    """The artifact folder *artifact* (a folder or a file in one) belongs to:
    itself or the nearest parent with a metadata.json, below *artifacts_base*."""
    # Resolved on both sides: the desktop compares paths only in resolved form
    # (a linked project path, /var vs /private/var on macOS).
    base = Path(os.path.realpath(artifacts_base))
    candidate = Path(os.path.realpath(artifact))
    if not candidate.is_dir():
        candidate = candidate.parent
    while candidate != base and base in candidate.parents:
        if (candidate / "metadata.json").is_file():
            return candidate
        candidate = candidate.parent
    return None


def _issued_report_id(entry) -> str | None:
    """The entry's report id when it has the shape the service issues. The pod
    can write .published.json, and the id goes into a URL path."""
    from cowork.services.sharing_contract import REPORT_ID_PATTERN

    report_id = entry.get("report_id") if isinstance(entry, dict) else None
    return report_id if isinstance(report_id, str) and REPORT_ID_PATTERN.fullmatch(report_id) else None


def published_entry_exists(folder: Path, artifacts_base: Path) -> bool:
    """Whether *folder* has a live published entry: a cheap check before any
    credential is fetched. sync_published_title reads the entry again under
    the publish lock."""
    from cowork.services.artifacts import _load_published_map
    from cowork.services.publish import _resolve_publish_target

    try:
        _t, published_dir, key, _f = _resolve_publish_target(folder, container_dirs=[artifacts_base])
    except (OSError, ValueError):
        return False
    entry = _load_published_map(published_dir).get(key)
    return isinstance(entry, dict) and entry.get("published") is not False and _issued_report_id(entry) is not None


def _route_answer(exc: urllib.error.HTTPError) -> LinkTitle:
    try:
        body = json.loads(exc.read() or b"{}")
    except Exception:
        body = {}
    code = body.get("code") if isinstance(body, dict) else None
    if exc.code == 404 and code == "report_not_found":
        return "none"
    if exc.code in (404, 405) and code is None:
        # A publisher without the title route. (API Gateway answers an unknown
        # route with 403; a stack before the route sends /a/{id}/_title to the
        # artifact gateway. Both read as "failed": deploy the route first.)
        return "unsupported"
    return "failed"


def sync_published_title(
    folder: Path, *, artifacts_base: Path, api_key: str, publish_url: str, scope, project_id: str | None,
    timeout_s: float = 30.0,
) -> LinkTitle:
    """Make the published link of *folder* show the artifact's name. Runs in a
    worker thread; the caller holds the artifact lock and owns the key."""
    from cowork.common.minds_tls import publisher_request_ssl_verify
    from cowork.services.artifacts import _load_published_map
    from cowork.services.providers import is_mindshub_publish_url
    from cowork.services.publish import _authorization_key, _resolve_publish_target
    from cowork.services.published_page_ownership import publication_owner

    if not is_mindshub_publish_url(publish_url):
        return "unsupported"
    try:
        from anton.publisher import set_title
    except ImportError:
        return "unsupported"
    try:
        target, published_dir, published_key, _fullstack = _resolve_publish_target(
            folder, container_dirs=[artifacts_base]
        )
        with publication_owner(target, published_dir=published_dir, publish_url=publish_url, scope=scope):
            entry = _load_published_map(published_dir).get(published_key)
            report_id = _issued_report_id(entry)
            if report_id is None or entry.get("published") is False:
                return "none"
            origin = entry.get("publisher_origin")
            if origin and origin != publish_url:
                return "unsupported"
            title = artifact_link_title(folder, published_dir, published_key, artifacts_base)
            if title is None:
                return "none"
            # Never the entry's own key: the pod can write .published.json.
            artifact_key = _authorization_key(published_dir, artifacts_base, project_id, scope)
            set_title(
                report_id, title, artifact_key=artifact_key, api_key=api_key,
                publish_url=publish_url, ssl_verify=publisher_request_ssl_verify(),
                timeout=max(1, int(timeout_s)),
            )
            return "updated"
    except urllib.error.HTTPError as exc:
        answer = _route_answer(exc)
        logger.warning("Could not set the link title of %s: HTTP %s (%s)", folder, exc.code, answer)
        return answer
    except Exception:
        logger.warning("Could not set the link title of %s", folder, exc_info=True)
        return "failed"


@dataclass
class PublishCredential:
    api_key: str
    publish_url: str
    # The org PublishKey to revoke, None on Desktop.
    key: object | None = None


async def title_route_offered(scope) -> bool:
    """Whether a title sync can do anything here, decided before a credential
    is fetched: no key is minted for an answer of "unsupported"."""
    import anton.publisher as publisher

    if not hasattr(publisher, "set_title"):
        return False
    if scope is not None and scope.org_mode:
        from cowork.db.units import run_on_unit_threads
        from cowork.services.artifact_autopublish import _publish_url
        from cowork.services.providers import is_mindshub_publish_url

        return is_mindshub_publish_url(await run_on_unit_threads(partial(_publish_url, scope)))
    # Desktop: the URL comes with the local credential and is checked in the thread.
    return True


async def publish_credential(scope) -> PublishCredential | None:
    """The caller's publishing credential, as live sync picks it; None without one."""
    from cowork.db.units import run_on_unit_threads

    if scope is not None and scope.org_mode:
        from cowork.services.artifact_autopublish import _active_workspace_id, _publish_url, lock_ttl_for
        from cowork.services.artifact_publish_key import PublishKey

        publish_url = await run_on_unit_threads(partial(_publish_url, scope))
        workspace_id = await run_on_unit_threads(partial(_active_workspace_id, scope))
        key = PublishKey(
            str(scope.user_id), str(scope.org_id),
            min_ttl_s=lock_ttl_for(SYNC_LINK_TITLE_BUDGET_S) + 60.0, workspace_id=workspace_id,
        )
        try:
            api_key = await key.get()
        except Exception:
            logger.warning("Could not get a publish key for a link title", exc_info=True)
            await key.revoke()
            return None
        if not api_key:
            await key.revoke()
            return None
        return PublishCredential(api_key=api_key, publish_url=publish_url, key=key)
    from fastapi.concurrency import run_in_threadpool
    from cowork.services.publish import desktop_publish_credential

    try:
        api_key, publish_url = await run_in_threadpool(desktop_publish_credential)
    except ValueError:
        # Desktop without a provider key: nothing here can update the link.
        return None
    return PublishCredential(api_key=api_key, publish_url=publish_url)


def _publish_lock_steal_s() -> float:
    # `acquire`'s ttl_s is the age past which ANOTHER holder's lock counts as
    # abandoned, not this hold's lifetime: the same threshold live sync uses,
    # so a slow fullstack publish keeps its lock.
    from cowork.services.artifact_autopublish import lock_ttl_for

    return lock_ttl_for(60.0)


async def _acquire_artifact_lock(folder: Path, scope, *, timeout_s: float) -> bool:
    from cowork.db.units import FilesystemBusy, run_efs
    from cowork.services.artifact_locks import acquire

    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    steal_s = _publish_lock_steal_s()
    while True:
        try:
            if await run_efs(partial(acquire, folder.parent, folder.name, ttl_s=steal_s), scope=scope):
                return True
        except FilesystemBusy:
            pass  # a busy file store is a busy lock: wait and try again
        if loop.time() >= deadline:
            return False
        await asyncio.sleep(0.1)


async def _release_lock(folder: Path, scope) -> None:
    from cowork.db.units import run_efs
    from cowork.services.artifact_locks import release

    await run_efs(partial(release, folder.parent, folder.name), scope=scope, deadline=False)


# Strong references to the tasks that tidy up after an abandoned thread.
_after_abandoned: set[asyncio.Task] = set()


async def sync_link_title(
    scope,
    folder: Path,
    *,
    project_id: str | None,
    credential: PublishCredential | None = None,
    owns_key: bool | None = None,
    budget_s: float = SYNC_LINK_TITLE_BUDGET_S,
    lock_wait_s: float | None = None,
) -> LinkTitle:
    """sync_published_title under the artifact lock, within *budget_s*.

    The lock is taken before publication_owner, as every publish takes them.
    *lock_wait_s* bounds the wait for a held lock (None: the whole budget); a
    held lock means a publish runs, and that publish sends the name itself.
    A thread still running at the deadline keeps the lock and an owned key
    until it returns: it writes no record, so both go as soon as it is done."""
    from cowork.db.units import run_efs

    loop = asyncio.get_running_loop()
    deadline = loop.time() + budget_s
    # A draft needs no credential: on Desktop without a provider key, or in
    # org mode without minting a key, a rename of a draft is simply "none".
    if not await run_efs(partial(published_entry_exists, folder, folder.parent), scope=scope):
        return "none"
    if not await title_route_offered(scope):
        return "unsupported"
    if credential is None:
        credential = await publish_credential(scope)
        owns_key = True
        if credential is None:
            return "failed"
    handed_off = False
    locked = False
    try:
        wait = deadline - loop.time() if lock_wait_s is None else min(lock_wait_s, deadline - loop.time())
        if not await _acquire_artifact_lock(folder, scope, timeout_s=max(0.0, wait)):
            logger.warning("Could not set the link title of %s: publish lock busy", folder)
            return "failed"
        locked = True
        remaining = deadline - loop.time()
        if remaining <= 0:
            return "failed"
        work = asyncio.ensure_future(asyncio.to_thread(
            sync_published_title, folder, artifacts_base=folder.parent,
            api_key=credential.api_key, publish_url=credential.publish_url,
            scope=scope, project_id=project_id, timeout_s=remaining,
        ))
        try:
            result = await asyncio.wait_for(asyncio.shield(work), timeout=remaining)
        except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
            # The thread runs on; it frees the lock and an owned key when done.
            handed_off = True

            async def _after() -> None:
                try:
                    await _release_lock(folder, scope)
                finally:
                    if owns_key and credential.key is not None:
                        await credential.key.revoke()

            def _on_done(_future) -> None:
                task = loop.create_task(_after())
                _after_abandoned.add(task)
                task.add_done_callback(_after_abandoned.discard)

            work.add_done_callback(_on_done)
            if isinstance(exc, asyncio.CancelledError):
                raise
            logger.warning("Could not set the link title of %s: timed out", folder)
            return "failed"
        return result
    finally:
        if locked and not handed_off:
            await _release_lock(folder, scope)
        if owns_key and credential.key is not None and not handed_off:
            await credential.key.revoke()


async def sync_turn_link_titles(
    artifacts_base: Path,
    scope,
    *,
    project_id: str | None,
    tracked: set[str] | None,
    budget_s: float = TURN_LINK_TITLE_BUDGET_S,
) -> None:
    """After a turn's cards are out: the links of the artifacts the agent's
    tools named show their names. The agent's own list, not the turn's
    content changes: a rename rewrites only metadata.json, which no content
    clock sees. One credential for the pass; a held publish lock is skipped
    at once (that publish sends the name itself), and what the budget leaves
    out the next rename, turn end or publish catches up.

    A channel turn's scope names no person, so nothing is owned and nothing
    syncs; its next owner's turn or publish catches up."""
    if not tracked:
        return
    held: list[PublishCredential] = []
    deadline = asyncio.get_running_loop().time() + budget_s
    try:
        # One deadline for preparation and the loop: this runs before the
        # reply's last frame.
        async with asyncio.timeout(budget_s):
            await _sync_turn(artifacts_base, scope, project_id, tracked, held, deadline)
    except TimeoutError:
        logger.warning("The turn's link titles did not finish within %.1f s", budget_s)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.warning("Could not update the turn's link titles", exc_info=True)
    finally:
        # A thread past its deadline then gets 401 and writes nothing: it
        # never writes a record, so revoking now loses nothing.
        for credential in held:
            if credential.key is not None:
                try:
                    await credential.key.revoke()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.warning("Could not revoke the turn's link title key", exc_info=True)


async def _sync_turn(
    artifacts_base: Path, scope, project_id: str | None, tracked: set[str],
    held: list[PublishCredential], deadline: float,
) -> None:
    from cowork.db.units import run_efs
    from cowork.services.artifact_identity import artifact_folders_named

    loop = asyncio.get_running_loop()
    base = Path(artifacts_base)
    named = await run_efs(
        partial(artifact_folders_named, base=base, slugs=set(tracked)),
        scope=scope, deadline=False,
    )
    slugs = sorted(named.found)
    if scope is not None and scope.org_mode:
        if not project_id:
            return
        from cowork.services.artifact_autopublish import _owned_slugs

        slugs = (await _owned_slugs(
            artifacts_base=base, scope=scope, project_id=project_id, slugs=slugs,
        )).owned
    # Only published artifacts need a credential at all.
    slugs = [
        slug for slug in slugs
        if await run_efs(partial(published_entry_exists, base / slug, base), scope=scope)
    ]
    if not slugs or not await title_route_offered(scope):
        return
    credential = await publish_credential(scope)
    if credential is None:
        return
    held.append(credential)
    for slug in slugs:
        try:
            left = deadline - loop.time()
            if left <= 0:
                break
            await sync_link_title(
                scope, base / slug, project_id=project_id,
                credential=credential, owns_key=False, budget_s=left, lock_wait_s=0.0,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("Could not update the link title of %s", slug, exc_info=True)
