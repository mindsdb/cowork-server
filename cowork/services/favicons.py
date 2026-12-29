"""Site icons for the turn's web sources (ENG-6076).

The app shows each search result with its site's icon, and its pages load
images only from themselves and ``data:``, so the server fetches the icons and
hands them over as ``data:`` URIs in ``response.web_sources``.

The fetch is the image proxy's (`image_proxy`): the connectors' pinned GET
(``egress.pinned_get``), https only, every address the name resolves to must
be public, the vetted address is the one dialed, a capped body, a redirect
followed at most ``MAX_REDIRECTS`` times with each hop vetted the same way,
and what comes back must be an image by its first bytes. Icons are small and
optional: at most ``MAX_ICON_BYTES`` each, cached per host for an hour, a
host that has none cached as such for an hour too, one whose fetch failed or
ran out of time (a network error, a 5xx, the budget) for five minutes, and a
caller's budget is never waited past (`icons_into`).
"""
from __future__ import annotations

import asyncio
import base64
import time
from collections import OrderedDict

import httpx

from cowork.services.connectors import egress
from cowork.services.image_proxy import sniff_image_type

MAX_ICON_BYTES = 4 * 1024
MAX_REDIRECTS = 2
CACHE_SECONDS = 3600.0
#: A fetch that failed for a reason that may pass (a network error, a 5xx,
#: no answer within the budget) is not tried again for this long.
TRANSIENT_CACHE_SECONDS = 300.0
_CACHE_ENTRIES = 512
_MAX_HOST_CHARS = 253

#: host -> (expiry, data URI or None for a host with no usable icon).
_cache: OrderedDict[str, tuple[float, str | None]] = OrderedDict()


def _cached(host: str) -> tuple[bool, str | None]:
    item = _cache.get(host)
    if item is None:
        return False, None
    expiry, icon = item
    if time.monotonic() >= expiry:
        _cache.pop(host, None)
        return False, None
    _cache.move_to_end(host)
    return True, icon


def _remember(host: str, icon: str | None, *, seconds: float = CACHE_SECONDS) -> None:
    _cache[host] = (time.monotonic() + seconds, icon)
    _cache.move_to_end(host)
    while len(_cache) > _CACHE_ENTRIES:
        _cache.popitem(last=False)


class _Transient(Exception):
    """A fetch that failed for a reason that may pass."""


async def _fetch(host: str, total_seconds: float) -> str | None:
    """``https://host/favicon.ico`` as a data URI, or None when the host has
    none we use. Raises `_Transient` for a failure that may pass, and the
    caller's cancel."""
    url = httpx.URL(f"https://{host}/favicon.ico")
    for _hop in range(MAX_REDIRECTS + 1):
        try:
            answer = await egress.pinned_get(
                f"https://{url.netloc.decode('ascii')}", url.raw_path.decode("ascii") or "/",
                {"Accept": "image/*"}, total_seconds=total_seconds, max_body_bytes=MAX_ICON_BYTES + 1,
            )
        except asyncio.CancelledError:
            raise
        except (egress.EgressRefused, egress.EgressHostNotPublic):
            return None
        except Exception as exc:
            raise _Transient() from exc
        if 300 <= answer.status_code < 400 and answer.location:
            try:
                url = url.join(answer.location)
            except Exception:
                return None
            if url.scheme != "https" or not url.host or url.userinfo:
                return None
            continue
        if answer.status_code >= 500:
            raise _Transient()
        if answer.status_code != 200 or answer.truncated or not answer.body:
            return None
        media_type = sniff_image_type(answer.body)
        if media_type is None:
            return None
        return f"data:{media_type};base64,{base64.b64encode(answer.body).decode('ascii')}"
    return None


def _usable_host(host: str) -> bool:
    return bool(host) and len(host) <= _MAX_HOST_CHARS and all(c.isalnum() or c in "-." for c in host)


async def icons_into(icons: dict[str, str], hosts: list[str], *, budget_seconds: float) -> None:
    """Fill ``icons`` (host -> data URI) for ``hosts`` as each arrives,
    within ``budget_seconds`` overall. A host whose icon isn't in by then is
    left out, and its fetch is dropped. Never raises but the caller's cancel."""
    pending: dict[asyncio.Task, str] = {}
    for host in dict.fromkeys(h.lower() for h in hosts):
        if not _usable_host(host):
            continue
        known, icon = _cached(host)
        if known:
            if icon is not None:
                icons[host] = icon
            continue
        pending[asyncio.create_task(_fetch(host, budget_seconds))] = host
    if not pending:
        return
    loop = asyncio.get_running_loop()
    deadline = loop.time() + budget_seconds
    timed_out = False
    try:
        while pending:
            budget = deadline - loop.time()
            if budget <= 0:
                timed_out = True
                break
            done, _ = await asyncio.wait(pending, timeout=budget, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                host = pending.pop(task)
                if task.cancelled() or task.exception() is not None:
                    _remember(host, None, seconds=TRANSIENT_CACHE_SECONDS)
                    continue
                icon = task.result()
                _remember(host, icon)
                if icon is not None:
                    icons[host] = icon
    finally:
        for task, host in pending.items():
            if timed_out:
                # Out of time: tried again only after a while.
                _remember(host, None, seconds=TRANSIENT_CACHE_SECONDS)
            task.cancel()


def cached_icon(host: str) -> str | None:
    """``host``'s icon when the cache holds one, without fetching anything."""
    known, icon = _cached((host or "").lower())
    return icon if known else None


# Strong references: asyncio keeps only a weak one to a task nothing else holds.
_warming: set[asyncio.Task] = set()


def warm(hosts: list[str], *, budget_seconds: float) -> None:
    """Fetch the icons of ``hosts`` the cache doesn't know into it, on a task
    of its own, so a later event can carry them. Never waited for."""
    unknown = [h for h in dict.fromkeys(x.lower() for x in hosts if x) if not _cached(h)[0]]
    if not unknown:
        return
    task = asyncio.create_task(icons_into({}, unknown, budget_seconds=budget_seconds), name="cowork-favicons-warm")
    _warming.add(task)
    task.add_done_callback(_warming.discard)
