"""Who besides its owner may see an artifact in the app (ENG-4337).

In MindsHub mode a non-owner may list, preview or review an artifact only when
MindsHub's sharing rule for it lets them in. MindsHub's rule is the one record
of that audience; nothing here stores a copy. Its owner always may, without a
call. Any failure to ask hides the artifact from non-owners (fail closed).
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple
from uuid import UUID

import httpx

from cowork.common.settings.app_settings import TurnQueueSettings
from cowork.db.scoped import ScopedSession, TenantScope
from cowork.services.sharing_contract import MAX_ARTIFACTS_PER_CHECK, mindshub_artifact_id

logger = logging.getLogger(__name__)

_SINGLE_TIMEOUT_SECONDS = 5.0
#: One deadline over every key one lookup asks about.
SINGLE_CHECK_SECONDS = 5.0
#: How many check-batch calls one list sends at once.
_BATCH_CONCURRENCY = 4

#: How long one allow or deny answer is reused, and how many are kept.
#: Failures are never kept.
#: Forgetting on an owner's save is per process: another replica may serve a
#: stale allow for up to the TTL.
ANSWER_TTL_SECONDS = 15.0
ANSWER_CACHE_SIZE = 10_000

#: Cache-key prefix of an answer asked with MindsHub's activity check.
_ACTIVITY = "activity:"


class _Answers:
    """MindsHub's recent answers by (viewer, rule key), oldest first. Locked:
    an owner's save forgets a key from a worker thread."""

    def __init__(self, *, ttl: float, limit: int) -> None:
        self._ttl, self._limit = ttl, limit
        self._answers: OrderedDict[tuple[str, str], tuple[float, bool]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, viewer: str, key: str) -> bool | None:
        with self._lock:
            found = self._answers.get((viewer, key))
            if found is None:
                return None
            if found[0] <= time.monotonic():
                self._answers.pop((viewer, key), None)
                return None
            return found[1]

    def put(self, viewer: str, key: str, allowed: bool) -> None:
        with self._lock:
            self._answers[(viewer, key)] = (time.monotonic() + self._ttl, allowed)
            self._answers.move_to_end((viewer, key))
            while len(self._answers) > self._limit:
                self._answers.popitem(last=False)

    def forget(self, keys: set[str]) -> None:
        with self._lock:
            for entry in [entry for entry in self._answers if entry[1].removeprefix(_ACTIVITY) in keys]:
                self._answers.pop(entry, None)

    def clear(self) -> None:
        with self._lock:
            self._answers.clear()


_answers = _Answers(ttl=ANSWER_TTL_SECONDS, limit=ANSWER_CACHE_SIZE)


def clear_answers() -> None:
    _answers.clear()


def forget_answers(*keys: str) -> None:
    """Drop this process's cached answers for ``keys``, after their owner
    changed who the artifact is shared with."""
    wanted = {key for key in keys if key}
    if wanted:
        _answers.forget(wanted)


# One client per event loop, as jev_route keeps its own; timeouts are per call.
_client: tuple[asyncio.AbstractEventLoop, httpx.AsyncClient] | None = None


def _http_client() -> httpx.AsyncClient:
    global _client
    loop = asyncio.get_running_loop()
    if _client is None or _client[0] is not loop or _client[1].is_closed:
        if _client is not None and not _client[1].is_closed:
            loop.create_task(_close_quietly(_client[1]))
        _client = (loop, httpx.AsyncClient())
    return _client[1]


async def _close_quietly(client: httpx.AsyncClient) -> None:
    """Best-effort close of a client left by an earlier event loop."""
    try:
        await client.aclose()
    except Exception:  # noqa: BLE001  (its loop may be gone)
        logger.debug("could not close an earlier visibility client", exc_info=True)


def sharing_applies(scope: TenantScope | None) -> bool:
    """MindsHub mode, for a person. Desktop, local and personal partitions,
    and background work with no person see artifacts as before."""
    from cowork.services.project_access import visibility_applies

    return bool(visibility_applies(scope) and scope.org_id)


def is_owner(owner_user_id: str | None, scope: TenantScope) -> bool:
    return bool(owner_user_id and scope.user_id and str(owner_user_id) == str(scope.user_id))


def sharing_keys(session: ScopedSession, local_ids: Iterable[str]) -> dict[str, str]:
    """MindsHub's rule key for each of ``local_ids`` (metadata ids) that has
    one, through the server-written identity alias. An id with no alias, or a
    pending one, was never published and has no rule."""
    return {local: found.key for local, found in identities(session, local_ids).items()}


class Identity(NamedTuple):
    """An artifact's rule key and the owner its identity alias is bound to."""

    key: str
    owner: str


def identities(session: ScopedSession, local_ids: Iterable[str]) -> dict[str, Identity]:
    """sharing_keys, with each alias's bound owner."""
    from cowork.models.artifact_identity import ArtifactIdentity

    by_hex: dict[str, str] = {}
    for raw in local_ids:
        try:
            by_hex[UUID(str(raw)).hex] = raw
        except (ValueError, TypeError, AttributeError):
            continue
    if not by_hex:
        return {}
    rows = session.exec(
        session.select(ArtifactIdentity).where(
            ArtifactIdentity.local_artifact_id.in_(list(by_hex))  # type: ignore[attr-defined]
        )
    ).all()
    found: dict[str, Identity] = {}
    for row in rows:
        key = mindshub_artifact_id(row.canonical_artifact_id or "")
        if key:
            found[by_hex[row.local_artifact_id]] = Identity(key, row.owner_keycloak_id)
    return found


class Choice(NamedTuple):
    """The sharing an artifact's owner last saved (artifact_owner_choices)."""

    mode: str
    published: bool

    @property
    def open_to_the_org(self) -> bool:
        from cowork.models.artifact_owner_choice import AccessMode

        return self.published and self.mode in (AccessMode.PUBLIC.value, AccessMode.WEBSITE.value)

    @property
    def asks_the_rule(self) -> bool:
        """Restricted and live: MindsHub's rule under the stable key decides.
        Password, public and unpublished never ask (a stale rule can't open)."""
        from cowork.models.artifact_owner_choice import AccessMode

        return self.published and self.mode == AccessMode.RESTRICTED.value


def owner_choices(session: ScopedSession, keys: Iterable[str]) -> dict[str, Choice]:
    """The owner's recorded choice for each of ``keys``, in the session's org."""
    from cowork.models.artifact_owner_choice import ArtifactOwnerChoice

    wanted = [key for key in dict.fromkeys(keys) if key]
    org_id = session.scope.org_id
    if not wanted or not org_id:
        return {}
    try:
        org = UUID(str(org_id))
    except ValueError:
        return {}
    rows = session.exec(
        session.select(ArtifactOwnerChoice).where(
            ArtifactOwnerChoice.org_id == org,
            ArtifactOwnerChoice.artifact_key.in_(wanted),  # type: ignore[attr-defined]
        )
    ).all()
    return {row.artifact_key: Choice(row.access_mode, bool(row.published)) for row in rows}


class Decision(NamedTuple):
    """What a non-owner's access to one artifact turns on, before any call:
    ``settled`` when no call is needed, else the keys to ask (stable first)."""

    settled: bool | None
    keys: tuple[str, ...] = ()


def decide(*, identity: Identity | None, choice: Choice | None, owner: str | None, legacy_key: str) -> Decision:
    """A folder with no owner, or whose identity alias is bound to someone
    else (its agent-writable metadata carries another artifact's id), opens
    to nobody. Then the owner's recorded choice: password or unpublished
    denies, public or a website opens to the org, restricted asks only the
    stable key. With no choice, the stable key, then the key from before
    stable ids."""
    if not owner or (identity is not None and str(identity.owner) != str(owner)):
        return Decision(False)
    if choice is not None:
        if choice.open_to_the_org:
            return Decision(identity is not None)
        if not choice.asks_the_rule or identity is None:
            return Decision(False)
        return Decision(None, (identity.key,))
    keys = tuple(key for key in (identity.key if identity else "", legacy_key) if key)
    return Decision(None, keys) if keys else Decision(False)


def legacy_rule_key(report_id: str, owner_user_id: str | None) -> str:
    """The ``<user_dir>/<report_id>`` key a report published before stable
    ids keeps its rule under, as publishing reads it (_report_rule_key), or ""."""
    if not report_id or not owner_user_id:
        return ""
    from cowork.services.publish import _report_rule_key

    return _report_rule_key({"report_id": report_id}, owner_user_id=owner_user_id)


def published_report_id(folder: Path, primary: str | None) -> str:
    """The report id ``folder``'s publish record keeps for its primary file
    (or its one live entry when it names none), "" when there is none. File
    store work."""
    from cowork.services.artifacts import _load_published_map

    entries = {
        name: entry for name, entry in _load_published_map(folder).items()
        if isinstance(entry, dict) and entry.get("published", True) and isinstance(entry.get("report_id"), str)
    }
    if primary:
        entry = entries.get(Path(primary).name) or entries.get(primary)
        return entry["report_id"] if entry else ""
    return next(iter(entries.values()))["report_id"] if len(entries) == 1 else ""


def _configured(settings: TurnQueueSettings | None) -> TurnQueueSettings | None:
    settings = settings or TurnQueueSettings()
    if not settings.auth_internal_base_url or not settings.auth_internal_secret:
        logger.warning(
            "artifact visibility check is not configured; hiding",
            extra={"event": "artifact_visibility_unconfigured"},
        )
        return None
    return settings


async def sharing_allows(
    key: str | None,
    scope: TenantScope,
    *,
    settings: TurnQueueSettings | None = None,
    client: httpx.AsyncClient | None = None,
    activity_check: bool = False,
) -> bool:
    """Whether MindsHub's rule under ``key`` lets the scope's person see it
    (check/). ``activity_check`` asks as inference does for comments, so an
    inactive organization answers no. False on any failure."""
    if not key or not scope.user_id:
        return False
    viewer = str(scope.user_id)
    cache_key = f"{_ACTIVITY}{key}" if activity_check else key
    cached = _answers.get(viewer, cache_key)
    if cached is not None:
        return cached
    settings = _configured(settings)
    if settings is None:
        return False
    try:
        response = await (client or _http_client()).post(
            f"{settings.auth_internal_base_url.rstrip('/')}/v1/internal/artifact-access/check/",
            json={"artifact_id": key, "viewer_sub": viewer, "activity_check": activity_check},
            headers={"X-Internal-Auth": settings.auth_internal_secret},
            timeout=_SINGLE_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        body = response.json()
        allowed = body.get("allowed")
        if not isinstance(allowed, bool):
            raise ValueError("check answered without an allowed flag")
    except (httpx.HTTPError, ValueError, AttributeError):
        logger.warning(
            "artifact visibility check failed; hiding", exc_info=True,
            extra={"event": "artifact_visibility_check_failed"},
        )
        return False
    # A denial from an outage on MindsHub's side: denied now, never cached.
    if body.get("retryable") is not True:
        _answers.put(viewer, cache_key, allowed)
    return allowed


async def comment_allowed(scope: TenantScope, *, is_owner: bool, stable_key: str | None) -> bool:
    """Whether inference lets the caller comment: the owner, or someone the
    stable ``artifact/<uuid>`` rule lets in under its activity check. Never a
    public choice or a report's key from before stable ids."""
    if is_owner or not sharing_applies(scope):
        return True
    return await sharing_allows(stable_key, scope, activity_check=True)


async def any_rule_allows(scope: TenantScope, keys: Iterable[str], *, known: dict[str, bool] | None = None) -> bool:
    """MindsHub's rule under any of ``keys``, in order, under one overall
    deadline; ``known`` answers already asked. False past the deadline."""
    try:
        async with asyncio.timeout(SINGLE_CHECK_SECONDS):
            for key in keys:
                answer = (known or {}).get(key)
                if answer if answer is not None else await sharing_allows(key, scope):
                    return True
    except TimeoutError:
        logger.warning("artifact visibility check timed out; hiding", extra={"event": "artifact_visibility_check_failed"})
    return False


async def sharing_allows_many(
    keys: Iterable[str],
    scope: TenantScope,
    *,
    settings: TurnQueueSettings | None = None,
    client: httpx.AsyncClient | None = None,
) -> set[str]:
    """Which of ``keys`` MindsHub's rules let the scope's person see
    (check-batch/, MAX_ARTIFACTS_PER_CHECK ids per call), reusing recent
    answers. A chunk that fails counts as none allowed."""
    if not scope.user_id:
        return set()
    viewer = str(scope.user_id)
    allowed: set[str] = set()
    wanted: list[str] = []
    for key in dict.fromkeys(key for key in keys if key):
        cached = _answers.get(viewer, key)
        if cached is None:
            wanted.append(key)
        elif cached:
            allowed.add(key)
    if not wanted:
        return allowed
    settings = _configured(settings)
    if settings is None:
        return allowed
    url = f"{settings.auth_internal_base_url.rstrip('/')}/v1/internal/artifact-access/check-batch/"
    http = client or _http_client()
    deadline = settings.artifact_visibility_batch_timeout_seconds
    gate = asyncio.Semaphore(_BATCH_CONCURRENCY)

    async def ask(chunk: list[str]) -> set[str]:
        async with gate:
            try:
                response = await http.post(
                    url,
                    json={"viewer_sub": viewer, "artifact_ids": chunk},
                    headers={"X-Internal-Auth": settings.auth_internal_secret},
                    timeout=deadline,
                )
                response.raise_for_status()
                body = response.json()
                answered = body.get("allowed")
                if not isinstance(answered, list):
                    raise ValueError("check-batch answered without an allowed list")
                # Ids MindsHub couldn't decide (an outage on its side): denied, never cached.
                undecided = body.get("unavailable")
                undecided = undecided if isinstance(undecided, list) else []
            except (httpx.HTTPError, ValueError, AttributeError):
                logger.warning(
                    "artifact visibility batch check failed; hiding", exc_info=True,
                    extra={"event": "artifact_visibility_check_failed"},
                )
                return set()
            # Only ids this chunk asked about count.
            unavailable = {key for key in undecided if isinstance(key, str)}
            granted = (set(chunk) & {key for key in answered if isinstance(key, str)}) - unavailable
            for key in chunk:
                if key not in unavailable:
                    _answers.put(viewer, key, key in granted)
            return granted

    chunks = [wanted[i:i + MAX_ARTIFACTS_PER_CHECK] for i in range(0, len(wanted), MAX_ARTIFACTS_PER_CHECK)]
    tasks = [asyncio.ensure_future(ask(chunk)) for chunk in chunks]
    # One deadline for the whole list: a chunk still out then counts as none allowed.
    done, pending = await asyncio.wait(tasks, timeout=deadline)
    for task in pending:
        task.cancel()
    # Awaited once cancelled, so none is left pending when the loop moves on.
    await asyncio.gather(*pending, return_exceptions=True)
    if pending:
        logger.warning(
            "artifact visibility batch check timed out; hiding", extra={"event": "artifact_visibility_check_failed"}
        )
    for task in done:
        allowed |= task.result()
    return allowed
