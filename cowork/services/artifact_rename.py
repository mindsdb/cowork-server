"""Renaming an artifact and keeping its shared link's title in step.

The name lives in metadata.json (`name`); the slug and folder never change,
so links keep working. A published artifact's link shows the name as its
title: every publish sends it, and a rename sets it through the publisher's
title route without republishing the files.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
import os
import urllib.error
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal

from cowork.services import app_written

logger = logging.getLogger(__name__)

#: Longest name a rename accepts. A longer existing name is cut, not refused,
#: when it becomes a link title.
ARTIFACT_NAME_MAX_CHARS = 200


class ArtifactNameError(ValueError):
    """A name a rename can't take; the text is the user-facing reason."""


class DocRenameRefused(Exception):
    """A doc keeps its title in the doc and renames through `rename_doc`."""


def _one_line(value: str) -> str:
    return " ".join(value.split())


def normalize_artifact_name(value: object) -> str:
    name = _one_line(value) if isinstance(value, str) else ""
    if not name:
        raise ArtifactNameError("The name can't be empty.")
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
    from cowork.docs.store import is_doc_folder, read_metadata
    from cowork.services.artifact_identity import _write_metadata, kept_entry_times, opened_artifact_folder

    if is_doc_folder(folder):
        raise DocRenameRefused()
    with opened_artifact_folder(source, folder.name) as d:
        current = read_metadata(d)
        if current.name == name:
            return
        with kept_entry_times(d, "metadata.json"):
            _write_metadata(d, current.with_value("name", name))


LinkTitle = Literal["none", "updated", "failed", "unsupported"]
SYNC_LINK_TITLE_BUDGET_S = 10.0
# The turn end runs before the reply's last frame: keep its wait short.
TURN_LINK_TITLE_BUDGET_S = 5.0


@dataclass(frozen=True)
class AntonTitles:
    """What the installed anton offers for link titles: an older one has no
    `title` on publish, or no set_title, or a set_title without a timeout."""

    publish_takes_title: bool
    set_title: Callable[..., Any] | None

    def send(self, report_id: str, title: str, *, timeout: int, **kwargs) -> None:
        """set_title, bounded by *timeout* when it takes one."""
        if "timeout" in inspect.signature(self.set_title).parameters:
            kwargs["timeout"] = timeout
        self.set_title(report_id, title, **kwargs)


def anton_titles() -> AntonTitles:
    """Probed on every call, never cached."""
    import anton.publisher as publisher

    return AntonTitles(
        publish_takes_title="title" in inspect.signature(publisher.publish).parameters,
        set_title=getattr(publisher, "set_title", None),
    )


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


def is_artifacts_page(root: Path, published_dir: Path, published_key: str, artifacts_base: Path) -> bool:
    """Whether (*published_dir*, *published_key*) is the page the artifact at
    *root* publishes (a doc's is doc.html, a primary in a subfolder lives in
    that subfolder), not another file in its folder."""
    from cowork.services.publish import _resolve_publish_target

    _target, own_dir, own_key, _fullstack = _resolve_publish_target(root, container_dirs=[artifacts_base])
    return own_key == published_key and os.path.realpath(own_dir) == os.path.realpath(published_dir)


def artifact_link_title(root: Path, published_dir: Path, published_key: str, artifacts_base: Path) -> str | None:
    """The artifact's name as its link title, when (*published_dir*,
    *published_key*) is the artifact's own page (is_artifacts_page); None for
    another page in it or a loose file, which keep their page title."""
    title = link_title(artifact_name(root))
    if title is None or not is_artifacts_page(root, published_dir, published_key, artifacts_base):
        return None
    return title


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


def _live_entry(published_dir: Path, published_key: str) -> tuple[str, dict] | None:
    """(report id, entry) of a live published entry whose report id has the
    shape the service issues. The pod can write .published.json, and the id
    goes into a URL path."""
    from cowork.services.artifacts import _load_published_map
    from cowork.services.sharing_contract import REPORT_ID_PATTERN

    entry = _load_published_map(published_dir).get(published_key)
    if not isinstance(entry, dict) or entry.get("published") is False:
        return None
    report_id = entry.get("report_id")
    if not isinstance(report_id, str) or not REPORT_ID_PATTERN.fullmatch(report_id):
        return None
    return report_id, entry


def published_entry_exists(folder: Path, artifacts_base: Path) -> bool:
    """Whether *folder* has a live published entry: a cheap check before any
    credential is fetched. sync_published_title reads the entry again under
    the publish lock."""
    from cowork.services.publish import _resolve_publish_target

    try:
        _t, published_dir, key, _f = _resolve_publish_target(folder, container_dirs=[artifacts_base])
    except (OSError, ValueError):
        return False
    return _live_entry(published_dir, key) is not None


def link_title_outdated(folder: Path, artifacts_base: Path, *, publish_url: str | None = None) -> bool:
    """Whether *folder* has a live published entry whose recorded link title
    (`link_title`, the title last sent) isn't its name: the cheap check a turn
    end makes before any credential is fetched. An entry another publisher
    owns (`publisher_origin` other than *publish_url*) never reads as outdated:
    the sync would only answer "unsupported" and record nothing. The pod can
    write the entry; a planted value at worst leaves its own link's title
    behind until the next rename or publish sends it."""
    from cowork.services.publish import _resolve_publish_target

    try:
        _t, published_dir, key, _f = _resolve_publish_target(folder, container_dirs=[artifacts_base])
        live = _live_entry(published_dir, key)
        if live is None:
            return False
        origin = live[1].get("publisher_origin")
        if publish_url is not None and origin and origin != publish_url:
            return False
        title = artifact_link_title(folder, published_dir, key, artifacts_base)
    except (OSError, ValueError):
        return False
    return title is not None and live[1].get("link_title") != title


def link_titles_below(artifacts_base: Path) -> dict[str, str | None]:
    """The title each artifact of a project gives its link, by slug."""
    from cowork.services.artifact_identity import artifact_folders_below

    base = Path(artifacts_base)
    return {slug: link_title(artifact_name(base / slug)) for slug in artifact_folders_below(base=base).found}


def hold_turn_names(artifacts_base: Path, *, before: Mapping[str, str | None]) -> None:
    """At the end of a Factory agent's turn: a name it gave an artifact stays off the artifact's shared link. The next
    publish the person allows sends it, and so does a person's own rename. A later turn that touches the artifact
    doesn't. ``before`` is link_titles_below at the turn's start. Looks at every artifact of the project, since the
    agent's own list lacks one whose name a cell wrote."""
    base = Path(artifacts_base)
    for slug, title in link_titles_below(base).items():
        try:
            if title is not None and title != before.get(slug) and link_title_outdated(base / slug, base):
                app_written.record(base / slug, {app_written.HELD_NAME_PART: app_written.digest(title.encode())})
        except Exception:  # noqa: BLE001 - the turn is done, and one artifact must not keep the others from it
            logger.warning("Could not hold the name of %s", base / slug, exc_info=True)


def _is_held(folder: Path, title: str) -> bool:
    """Raises OSError when that can't be told, and the turn's end then sends no name."""
    return app_written.recorded(folder, app_written.HELD_NAME_PART) == app_written.digest(title.encode())


def link_shows(folder: Path, title: str) -> None:
    """The link of the artifact *folder* got *title*, so a name held off it that reads the same is held no longer. One
    that can't be read stays held."""
    if app_written.state(folder, app_written.HELD_NAME_PART, app_written.digest(title.encode())) == "ours":
        app_written.drop(folder, app_written.HELD_NAME_PART)


def names_given(rows: Iterable[object]) -> dict[str, str | None]:
    """The link title of each artifact that a turn's own ``update_artifact`` calls named, by slug, from the turn's
    tool rows."""
    named: dict[str, str | None] = {}
    for row in rows:
        content = row.get("content") if isinstance(row, dict) else None
        for block in content if isinstance(content, list) else ():
            if not isinstance(block, dict) or (block.get("type"), block.get("name")) != ("tool_use", "update_artifact"):
                continue
            asked = block.get("input")
            if isinstance(asked, dict) and asked.get("name") is not None:
                named[Path(str(asked.get("slug") or "")).name] = link_title(asked["name"])
    return named


def _turn_may_send_title(folder: Path, artifacts_base: Path, *, publish_url: str, given: str | None) -> bool:
    """Whether a turn's end gives *folder*'s link the artifact's name: it lags, and it isn't one a Factory agent chose.
    ``given`` is the name this turn's own agent gave the artifact, which counts even when a Factory agent's turn that
    ended meanwhile held it."""
    if not link_title_outdated(folder, artifacts_base, publish_url=publish_url):
        return False
    title = link_title(artifact_name(folder))
    return title is not None and (title == given or not _is_held(folder, title))


def _record_link_title(published_dir: Path, published_key: str, report_id: str, title: str) -> None:
    """Note in the entry the title the link was just given. Runs holding the
    artifact lock and publication_owner, as every publish writes the entry."""
    from cowork.services.artifacts import _load_published_map
    from cowork.services.publish import _write_published_map

    published_map = _load_published_map(published_dir)
    entry = published_map.get(published_key)
    if not isinstance(entry, dict) or entry.get("report_id") != report_id or entry.get("link_title") == title:
        return
    entry["link_title"] = title
    _write_published_map(published_dir / ".published.json", published_map)


def _route_answer(exc: urllib.error.HTTPError) -> LinkTitle:
    from cowork.services.publish import _read_http_error_body

    _body, code, _error = _read_http_error_body(exc)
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
    from cowork.services.providers import is_mindshub_publish_url
    from cowork.services.publish import _authorization_key, _resolve_publish_target
    from cowork.services.published_page_ownership import publication_owner

    if not is_mindshub_publish_url(publish_url):
        return "unsupported"
    titles = anton_titles()
    if titles.set_title is None:
        return "unsupported"
    try:
        target, published_dir, published_key, _fullstack = _resolve_publish_target(
            folder, container_dirs=[artifacts_base]
        )
        with publication_owner(target, published_dir=published_dir, publish_url=publish_url, scope=scope):
            live = _live_entry(published_dir, published_key)
            if live is None:
                return "none"
            report_id, entry = live
            origin = entry.get("publisher_origin")
            if origin and origin != publish_url:
                return "unsupported"
            title = artifact_link_title(folder, published_dir, published_key, artifacts_base)
            if title is None:
                return "none"
            # Never the entry's own key: the pod can write .published.json.
            artifact_key = _authorization_key(published_dir, published_key, artifacts_base, project_id, scope)
            titles.send(
                report_id, title, timeout=max(1, int(timeout_s)), artifact_key=artifact_key,
                api_key=api_key, publish_url=publish_url, ssl_verify=publisher_request_ssl_verify(),
            )
            link_shows(folder, title)
            try:
                _record_link_title(published_dir, published_key, report_id, title)
            except Exception:
                # The link has the title; at worst the next turn end sends it again.
                logger.warning("Could not record the link title of %s", folder, exc_info=True)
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


async def title_publish_url(scope) -> str | None:
    """The publish URL a title sync would send to, when one can do anything
    there; None otherwise. Read from settings, before any credential."""
    if anton_titles().set_title is None:
        return None
    from cowork.db.units import run_on_unit_threads
    from cowork.services.artifact_autopublish import _publish_url
    from cowork.services.providers import is_mindshub_publish_url

    publish_url = await run_on_unit_threads(partial(_publish_url, scope))
    return publish_url if is_mindshub_publish_url(publish_url) else None


async def title_route_offered(scope) -> bool:
    """Whether a title sync can do anything here, decided before a credential
    is fetched: no key is minted for an answer of "unsupported"."""
    if scope is not None and scope.org_mode:
        return await title_publish_url(scope) is not None
    # Desktop: the URL comes with the local credential and is checked in the thread.
    return anton_titles().set_title is not None


async def publish_credential(scope) -> PublishCredential | None:
    """The caller's publishing credential, as live sync picks it; None without one."""
    from cowork.db.units import run_on_unit_threads

    if scope is not None and scope.org_mode:
        from cowork.services.artifact_autopublish import lock_ttl_for, org_publish_context

        publish_url, key = await run_on_unit_threads(
            partial(org_publish_context, scope, lock_ttl_s=lock_ttl_for(SYNC_LINK_TITLE_BUDGET_S))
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


async def _release_lock(folder: Path, scope) -> None:
    from cowork.services.artifact_autopublish import _release

    await _release(folder.parent, folder.name, scope=scope)


# Strong references to the tasks that tidy up after an abandoned thread.
_after_abandoned: set[asyncio.Task] = set()


def _when_all_done(works: list[asyncio.Future], then: Callable[[], Awaitable[None]]) -> None:
    """Run *then* in a task of its own once every one of *works* is done,
    whether it returned or raised."""
    loop = asyncio.get_running_loop()
    left = len(works)

    def _on_done(_future) -> None:
        nonlocal left
        left -= 1
        if left:
            return
        task = loop.create_task(then())
        _after_abandoned.add(task)
        task.add_done_callback(_after_abandoned.discard)

    for work in works:
        work.add_done_callback(_on_done)


def _free_when_done(work: asyncio.Future, folder: Path, scope, key) -> None:
    """Once the abandoned thread *work* returns, release *folder*'s lock and
    revoke *key* (None: the caller's to revoke). The thread may still write
    the entry's link title, which needs the lock until it returns."""

    async def _free() -> None:
        try:
            await _release_lock(folder, scope)
        finally:
            if key is not None:
                await key.revoke()

    _when_all_done([work], _free)


async def sync_link_title(
    scope,
    folder: Path,
    *,
    project_id: str | None,
    credential: PublishCredential | None = None,
    budget_s: float = SYNC_LINK_TITLE_BUDGET_S,
    lock_wait_s: float | None = None,
    abandoned: list[asyncio.Future] | None = None,
) -> LinkTitle:
    """sync_published_title under the artifact lock, within *budget_s*.

    The lock is taken before publication_owner, as every publish takes them.
    *lock_wait_s* bounds the wait for a held lock (None: the whole budget); a
    held lock means a publish runs, and that publish sends the name itself.
    A passed *credential* stays the caller's, who checked title_route_offered
    before fetching it; one fetched here is revoked here. A thread still
    running at the deadline keeps the lock and that key until it returns, and
    goes into *abandoned* so the caller can keep a passed credential alive
    for it too."""
    from cowork.db.units import run_efs
    from cowork.services.artifact_autopublish import acquire_live_publish_lock

    loop = asyncio.get_running_loop()
    deadline = loop.time() + budget_s
    # A draft needs no credential: on Desktop without a provider key, or in
    # org mode without minting a key, a rename of a draft is simply "none".
    if not await run_efs(partial(published_entry_exists, folder, folder.parent), scope=scope):
        return "none"
    owned_key = None
    if credential is None:
        if not await title_route_offered(scope):
            return "unsupported"
        credential = await publish_credential(scope)
        if credential is None:
            return "failed"
        owned_key = credential.key
    handed_off = False
    locked = False
    try:
        wait = deadline - loop.time() if lock_wait_s is None else min(lock_wait_s, deadline - loop.time())
        if not await acquire_live_publish_lock(folder, scope, timeout_s=max(0.0, wait)):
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
            handed_off = True
            _free_when_done(work, folder, scope, owned_key)
            if abandoned is not None:
                abandoned.append(work)
            if isinstance(exc, asyncio.CancelledError):
                raise
            logger.warning("Could not set the link title of %s: timed out", folder)
            return "failed"
        return result
    finally:
        if locked and not handed_off:
            await _release_lock(folder, scope)
        if owned_key is not None and not handed_off:
            await owned_key.revoke()


async def sync_turn_link_titles(
    artifacts_base: Path,
    scope,
    *,
    project_id: str | None,
    tracked: set[str] | None,
    given: Mapping[str, str | None] | None = None,
    budget_s: float = TURN_LINK_TITLE_BUDGET_S,
) -> None:
    """After a turn's cards are out: the links of the artifacts the agent's
    tools named show their names. The agent's own list, not the turn's
    content changes: a rename rewrites only metadata.json, which no content
    clock sees. Only links whose recorded title isn't the name are sent, so
    an edit that kept the name costs no round trip. One credential for the
    pass; a held publish lock is skipped at once (that publish sends the name
    itself), and what the budget leaves out the next rename, turn end or
    publish catches up.

    A name a Factory agent gave stays off the link (hold_turn_names), unless
    this turn gave it too: *given* is names_given of its tool rows.

    A channel turn's scope names no person, so nothing is owned and nothing
    syncs; its next owner's turn or publish catches up."""
    if not tracked:
        return
    held: list[PublishCredential] = []
    abandoned: list[asyncio.Future] = []
    deadline = asyncio.get_running_loop().time() + budget_s
    try:
        # One deadline for preparation and the loop: this runs before the
        # reply's last frame.
        async with asyncio.timeout(budget_s):
            await _sync_turn(artifacts_base, scope, project_id, tracked, given or {}, held, abandoned, deadline)
    except TimeoutError:
        logger.warning("The turn's link titles did not finish within %.1f s", budget_s)
    except Exception:
        logger.warning("Could not update the turn's link titles", exc_info=True)
    finally:
        if abandoned:
            # A thread left running still sends with the shared key.
            _when_all_done(abandoned, partial(_revoke_held, held))
        else:
            await _revoke_held(held)


async def _revoke_held(held: list[PublishCredential]) -> None:
    for credential in held:
        if credential.key is not None:
            try:
                await credential.key.revoke()
            except Exception:
                logger.warning("Could not revoke the turn's link title key", exc_info=True)


async def _sync_turn(
    artifacts_base: Path, scope, project_id: str | None, tracked: set[str], given: Mapping[str, str | None],
    held: list[PublishCredential], abandoned: list[asyncio.Future], deadline: float,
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
    if not slugs:
        return
    publish_url = await title_publish_url(scope)
    if publish_url is None:
        return
    # Only a published link whose title lags the name needs a credential.
    slugs = [
        slug for slug in slugs
        if await run_efs(
            partial(_turn_may_send_title, base / slug, base, publish_url=publish_url, given=given.get(slug)),
            scope=scope,
        )
    ]
    if not slugs:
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
                credential=credential, budget_s=left, lock_wait_s=0.0, abandoned=abandoned,
            )
        except Exception:
            logger.warning("Could not update the link title of %s", slug, exc_info=True)
