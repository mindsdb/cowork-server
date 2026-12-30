"""Streaming responses that own pinned file descriptors."""
from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import ExitStack
from functools import partial

from fastapi.responses import StreamingResponse

from cowork.db.scoped import TenantScope
from cowork.db.units import run_efs, run_efs_cleanup


#: The media types that go out, whole or as byte ranges, while content safety checks are
#: required (``PinnedStreamingResponse._nosniff_media``).
RANGE_MEDIA_TYPES = frozenset({"video/mp4", "video/webm", "audio/mpeg", "audio/wav", "audio/mp4"})
#: How many of a file's first bytes say which container it is.
MEDIA_HEAD_BYTES = 12


def media_head_matches(media_type: str, head: bytes) -> bool:
    """Whether a file's first bytes are the container its media type claims:
    MP4, MOV and M4A an ISO box ``ftyp``, WebM the EBML magic, MP3 an ID3 tag
    or an MPEG frame sync, WAV ``RIFF....WAVE``."""
    if media_type in ("video/mp4", "audio/mp4"):
        return head[4:8] == b"ftyp"
    if media_type == "video/webm":
        return head[:4] == b"\x1a\x45\xdf\xa3"
    if media_type == "audio/mpeg":
        return head[:3] == b"ID3" or (len(head) >= 2 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0)
    if media_type == "audio/wav":
        return head[:4] == b"RIFF" and head[8:12] == b"WAVE"
    return False


class PinnedStreamingResponse(StreamingResponse):
    """Stream the chunks a pinned descriptor yields, and always release the
    descriptors, including before iteration starts.

    Each chunk is read on the shared file store's threads (``run_efs``), never
    on anyio's default threads, where Starlette would iterate a sync iterator.
    The headers are already out when the first read runs, so a read waits for
    a slot as long as it takes rather than cut the body short.
    """

    def __init__(
        self, chunks: Iterator[bytes], *, resources: ExitStack, scope: TenantScope,
        head: Callable[[], bytes] | None = None, **kwargs,
    ):
        self._resources = resources
        self._tenant_scope = scope
        # Reads the file's first MEDIA_HEAD_BYTES, on the file store's threads,
        # for the media exemption below; None: no exemption.
        self._head = head
        super().__init__(self._read(chunks), **kwargs)

    async def _read(self, chunks: Iterator[bytes]) -> AsyncIterator[bytes]:
        while (chunk := await run_efs(partial(next, chunks, None), scope=self._tenant_scope, deadline=False)) is not None:
            yield chunk

    async def _nosniff_media(self) -> bool:
        """A video or sound stem served with ``nosniff``, whole or a byte range,
        whose file starts as the container its type claims: the browser plays
        it as that media type and never as a document or script, and the
        whole-file check (text/plain only) could never pass one anyway, so it
        goes out, and a player may seek in it, while content safety checks are
        required. The extension alone isn't enough: a text file named .mp4 is
        checked, or refused, as before."""
        media_type = (self.media_type or "").split(";", 1)[0].strip().lower()
        if not (
            self._head is not None
            and self.status_code in (200, 206)
            and media_type in RANGE_MEDIA_TYPES
            and self.headers.get("x-content-type-options", "").lower() == "nosniff"
        ):
            return False
        head = await run_efs(self._head, scope=self._tenant_scope, deadline=False)
        return media_head_matches(media_type, head or b"")

    async def __call__(self, scope, receive, send) -> None:
        try:
            from fastapi import HTTPException
            from cowork.services.content_safety import ContentSafetySettings, MAX_FILE_BYTES, check_file_bytes
            if ContentSafetySettings().required and not await self._nosniff_media():
                if self.status_code == 206:
                    raise HTTPException(503, 'Partial file safety checks are not available yet.')
                parts, size = [], 0
                async for chunk in self.body_iterator:
                    size += len(chunk)
                    if size > MAX_FILE_BYTES:
                        raise HTTPException(413, 'This file is too large for a safety check.')
                    parts.append(chunk)
                data = b''.join(parts)
                await check_file_bytes(data, content_type=self.media_type or '', purpose='output', scope=self._tenant_scope)
                async def checked_body():
                    yield data
                self.body_iterator = checked_body()
                self.headers['content-length'] = str(len(data))
                self.headers['cache-control'] = 'no-store'
                self.headers['x-content-type-options'] = 'nosniff'
            await super().__call__(scope, receive, send)
        finally:
            # The one release, after the last frame or whatever ended the
            # response early: a disconnect cancels the stream's task group,
            # and a send that raises skips the body. It runs on the file store's
            # threads even when the response is cancelled (run_efs_cleanup).
            await run_efs_cleanup(self._resources.close, scope=self._tenant_scope)
