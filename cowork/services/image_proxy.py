"""Online images for the artifact preview (ENG-5493).

An artifact the agent builds may use an image from the web: a company's logo
on its own site, a product photo. The app's preview frame loads images only
from ``data:`` and ``blob:`` and carries no credential, so the app asks this
server for each one (GET /api/v1/assets/image?url=…) and hands the frame the
bytes.

The fetch is the connectors' pinned GET (``egress.pinned_get``): https only,
every address the name resolves to must be public, the vetted address is the
one dialed, no proxy, one deadline, a capped body. A redirect is followed at
most ``MAX_REDIRECTS`` times, each hop vetted the same way. What comes back
must BE an image by its first bytes, whatever the other server calls it.
Answers are cached in memory for an hour.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass

import httpx

from cowork.services.connectors import egress

MAX_IMAGE_BYTES = 5 * 1024 * 1024
FETCH_SECONDS = 8.0
MAX_REDIRECTS = 3
CACHE_SECONDS = 3600.0
_CACHE_ENTRIES = 128
_CACHE_BYTES = 64 * 1024 * 1024
_MAX_URL_CHARS = 4096


class ImageProxyError(Exception):
    """Why an image was not fetched, with the HTTP status to answer."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass(frozen=True)
class ProxiedImage:
    media_type: str
    body: bytes


def sniff_image_type(body: bytes) -> str | None:
    """The image type ``body`` starts like, or None when it is no image we serve."""
    head = body[:32]
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if head[4:8] == b"ftyp" and head[8:12] in (b"avif", b"avis"):
        return "image/avif"
    if head.startswith(b"\x00\x00\x01\x00"):
        return "image/x-icon"
    text = body[:2048].decode("utf-8", errors="ignore").lstrip("﻿ \t\r\n").lower()
    if text.startswith("<svg") or (text.startswith("<?xml") and "<svg" in text) or (
        text.startswith("<!--") and "<svg" in text
    ):
        return "image/svg+xml"
    return None


def _checked_url(raw: str) -> httpx.URL:
    if not raw or len(raw) > _MAX_URL_CHARS:
        raise ImageProxyError(400, "Give the image's https address.")
    try:
        url = httpx.URL(raw)
    except Exception as exc:
        raise ImageProxyError(400, "That is not an image address.") from exc
    if url.scheme != "https" or not url.host:
        raise ImageProxyError(400, "Only https images can be shown.")
    if url.userinfo:
        raise ImageProxyError(400, "An image address can't carry a name or password.")
    return url


class _Cache:
    def __init__(self) -> None:
        self._items: OrderedDict[str, tuple[float, ProxiedImage]] = OrderedDict()
        self._bytes = 0

    def get(self, key: str) -> ProxiedImage | None:
        item = self._items.get(key)
        if item is None:
            return None
        stamp, image = item
        if time.monotonic() - stamp > CACHE_SECONDS:
            self._drop(key)
            return None
        self._items.move_to_end(key)
        return image

    def put(self, key: str, image: ProxiedImage) -> None:
        if key in self._items:
            self._drop(key)
        self._items[key] = (time.monotonic(), image)
        self._bytes += len(image.body)
        while self._items and (len(self._items) > _CACHE_ENTRIES or self._bytes > _CACHE_BYTES):
            self._drop(next(iter(self._items)))

    def _drop(self, key: str) -> None:
        _, image = self._items.pop(key)
        self._bytes -= len(image.body)

    def clear(self) -> None:
        self._items.clear()
        self._bytes = 0


_cache = _Cache()


async def fetch_image(raw_url: str) -> ProxiedImage:
    """The image at ``raw_url``, fetched as the module says. Raises ImageProxyError."""
    url = _checked_url(raw_url)
    key = str(url)
    cached = _cache.get(key)
    if cached is not None:
        return cached
    for _hop in range(MAX_REDIRECTS + 1):
        origin = f"https://{url.netloc.decode('ascii')}"
        path = url.raw_path.decode("ascii") or "/"
        try:
            answer = await egress.pinned_get(
                origin, path, {"Accept": "image/*"},
                total_seconds=FETCH_SECONDS, max_body_bytes=MAX_IMAGE_BYTES + 1,
            )
        except (egress.EgressRefused, egress.EgressHostNotPublic) as exc:
            raise ImageProxyError(403, "That image's address is not a public one.") from exc
        except egress.EgressHostUnresolved as exc:
            raise ImageProxyError(502, "That image's site could not be found.") from exc
        except egress.EgressTimeout as exc:
            raise ImageProxyError(504, "That image took too long to load.") from exc
        except (httpx.HTTPError, OSError) as exc:
            raise ImageProxyError(502, "That image could not be loaded.") from exc
        if 300 <= answer.status_code < 400 and answer.location:
            try:
                url = _checked_url(str(url.join(answer.location)))
            except ImageProxyError as exc:
                raise ImageProxyError(403, "That image redirects somewhere it can't be loaded from.") from exc
            continue
        if answer.status_code != 200:
            raise ImageProxyError(502, f"That image's site answered {answer.status_code}.")
        if answer.truncated or len(answer.body) > MAX_IMAGE_BYTES:
            raise ImageProxyError(413, "That image is too large to show.")
        media_type = sniff_image_type(answer.body)
        if media_type is None:
            raise ImageProxyError(415, "That address is not an image.")
        image = ProxiedImage(media_type=media_type, body=answer.body)
        _cache.put(key, image)
        return image
    raise ImageProxyError(502, "That image redirects too many times.")
