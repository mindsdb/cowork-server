"""The speech relay a call spoken by ElevenLabs plays through (ENG-6109).

The app's pages may only connect to this server (``connect-src`` in the
desktop shell, ``'self'`` on the web), so this server opens inference's
``WS /v1/audio/speech/stream`` as the person and pipes frames both ways. The
person's credential never reaches the browser.

A browser can't put Authorization on a WebSocket handshake, so the app mints a
single-use ticket over HTTP first (``POST /api/v1/voice/relay/tickets``, where
every auth layer and the window proof apply), as the realtime socket does
(``cowork.realtime.tickets``). The ticket holds what the handshake needs: the
upstream URL, the voice and model checked at minting, and the credential,
sealed with a key that travels only in the ticket the app holds. The store
keeps the ticket's sha256 and the sealed credential, so a dump of it opens
nothing.

The protocol is inference's, passed through unchanged. Each frame is a JSON
text frame with a ``type``:

* app → relay: ``start {voice, model, output_format}``, ``text {utterance,
  text}``, ``flush {utterance}``, ``cancel {utterance}``;
* relay → app: ``audio {utterance, audio, alignment?}``, ``done {utterance}``,
  ``error {code, message}``.

Inference closes with 4000 + an HTTP status (4401, 4402, 4403, 4429, …), at
connect or later; that code and reason reach the app unchanged. The app reads
a bare 1000 as idle and reconnects quietly, so this side never closes a real
failure that way: a refused frame is 4400, the whole-relay limit 4408, an
unreachable or dropped inference 1011, each after an ``error`` frame; a
refused ticket is 4403 (1011 if the ticket store can't answer). Only idleness
(``error {code: "idle_timeout"}``) and inference's own clean close are 1000. Inference
enforces its own idle (60 s) and length (1 h) limits; this side's are a little
longer, so inference's close is the one the app normally sees.

This side checks only what it must: the frame types, their size, and that
``start`` names the voice and model the ticket was minted for. Idle and
whole-call limits close the pipe; an upstream that can't be reached or drops
sends ``error {code: "relay_unavailable"}`` before the close, so the app falls
back to GPT-Live's voice.
"""
from __future__ import annotations

import base64
import json
import os
import time
from dataclasses import asdict, dataclass
from typing import Any

import anyio
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from cowork.realtime.tickets import MemoryTicketStore, RedisTicketStore, TicketStore
from cowork.streaming.backend import get_backend

KEY_PREFIX = "cowork:voicerelay:"
TICKET_TTL_S = 60
#: The app's frames are short: a few words of text, or a control.
MAX_CLIENT_FRAME_BYTES = 16 * 1024
#: Inference's frames carry audio chunks, base64.
MAX_UPSTREAM_FRAME_BYTES = 1024 * 1024
#: Nothing either way for this long closes the relay; the app opens another.
#: Past inference's 60 s, so its close normally comes first.
IDLE_S = 75.0
#: No call's relay lasts longer; past inference's hour.
MAX_RELAY_S = 3660.0
CONNECT_TIMEOUT_S = 10.0
CLIENT_TYPES = frozenset({"start", "text", "flush", "cancel"})
UNAVAILABLE = "The voice relay isn't available right now."


@dataclass(frozen=True)
class RelayClaims:
    user_id: str | None
    org_id: str | None
    url: str
    sealed: str
    voice: str
    model: str
    issued_at: float

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, raw: str) -> RelayClaims:
        return cls(**json.loads(raw))


_store: TicketStore[RelayClaims] | None = None


def get_store() -> TicketStore[RelayClaims]:
    global _store
    if _store is None:
        _store = (RedisTicketStore(prefix=KEY_PREFIX, from_json=RelayClaims.from_json) if get_backend() == "redis"
                  else MemoryTicketStore())
    return _store


def reset_store_for_tests() -> None:
    global _store
    _store = None


def upstream_url(base: str) -> str:
    """Inference's speech stream for an inference base such as ``https://host/v1``."""
    scheme, sep, rest = base.rstrip("/").partition("://")
    if not sep:
        return f"{base.rstrip('/')}/audio/speech/stream"
    ws = {"https": "wss", "http": "ws"}.get(scheme.lower(), scheme)
    return f"{ws}://{rest}/audio/speech/stream"


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


async def mint(*, base: str, credential: str, voice: str, model: str, user_id: str | None, org_id: str | None) -> str:
    """A single-use ticket for one relay: ``<store ticket>.<seal key>``."""
    key = AESGCM.generate_key(bit_length=256)
    nonce = os.urandom(12)
    sealed = _b64(nonce + AESGCM(key).encrypt(nonce, credential.encode(), None))
    claims = RelayClaims(user_id, org_id, upstream_url(base), sealed, voice, model, time.time())
    ticket = await get_store().put(claims, ttl_s=TICKET_TTL_S)
    return f"{ticket}.{_b64(key)}"


async def redeem(ticket: str) -> tuple[RelayClaims, str] | None:
    """The claims and the unsealed credential, once; None for an unknown,
    spent, expired or altered ticket. Raises TicketStoreUnavailable."""
    stored, sep, key = (ticket or "").rpartition(".")
    if not sep or not stored or not key:
        return None
    claims = await get_store().take(stored)
    if claims is None:
        return None
    try:
        raw = _unb64(claims.sealed)
        credential = AESGCM(_unb64(key)).decrypt(raw[:12], raw[12:], None).decode()
    except (InvalidTag, ValueError):
        return None
    return claims, credential


def check_client_frame(text: Any, claims: RelayClaims) -> str | None:
    """Why an app frame isn't passed on, as an error code, or None."""
    if not isinstance(text, str):
        return "text_frames_only"
    if len(text.encode()) > MAX_CLIENT_FRAME_BYTES:
        return "frame_too_large"
    try:
        frame = json.loads(text)
    except ValueError:
        return "bad_frame"
    if not isinstance(frame, dict) or frame.get("type") not in CLIENT_TYPES:
        return "bad_frame"
    if frame["type"] == "start":
        if frame.get("voice", claims.voice) != claims.voice:
            return "voice_not_allowed"
        if frame.get("model", claims.model) != claims.model:
            return "model_not_allowed"
    return None


def _refused_status(exc: BaseException) -> int | None:
    """The HTTP status of a refused handshake (websockets' InvalidStatus), if any."""
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    return status if isinstance(status, int) and 400 <= status < 600 else None


def error_frame(code: str, message: str) -> str:
    return json.dumps({"type": "error", "code": code, "message": message})


async def _connect(url: str, credential: str):
    from websockets.asyncio.client import connect

    return await connect(
        url, additional_headers={"Authorization": f"Bearer {credential}"},
        max_size=MAX_UPSTREAM_FRAME_BYTES, open_timeout=CONNECT_TIMEOUT_S,
    )


class _Idle:
    def __init__(self) -> None:
        self.last = time.monotonic()

    def touch(self) -> None:
        self.last = time.monotonic()


async def pipe(websocket, claims: RelayClaims, credential: str, *, connect=None) -> None:
    """Pipes one accepted app socket to inference's speech stream until either
    side closes, a limit is hit, or a frame is refused."""
    from starlette.websockets import WebSocketDisconnect

    try:
        upstream = await (connect or _connect)(claims.url, credential)
    except Exception as exc:
        status = _refused_status(exc)
        if status is not None:
            # Inference refused the handshake (401, 402, 403, 429…): its code, as it would close.
            await websocket.send_text(error_frame(f"upstream_{status}", UNAVAILABLE))
            await websocket.close(code=4000 + status, reason=f"upstream_{status}")
            return
        await websocket.send_text(error_frame("relay_unavailable", UNAVAILABLE))
        await websocket.close(code=1011)
        return
    idle = _Idle()
    outcome: dict[str, Any] = {}

    async def from_app() -> None:
        while True:
            try:
                message = await websocket.receive()
            except WebSocketDisconnect:
                return
            if message.get("type") == "websocket.disconnect":
                return
            text = message.get("text")
            if (refusal := check_client_frame(text, claims)) is not None:
                outcome["refused"] = refusal
                return
            idle.touch()
            await upstream.send(text)

    async def from_inference() -> None:
        try:
            async for frame in upstream:
                if not isinstance(frame, str):
                    continue  # the protocol is JSON text; audio travels base64 inside it
                idle.touch()
                await websocket.send_text(frame)
        except Exception:
            pass
        code = getattr(upstream, "close_code", None)
        if isinstance(code, int) and 4000 <= code < 5000:
            outcome["upstream_code"] = (code, str(getattr(upstream, "close_reason", "") or "")[:120])
        elif code in (1000, 1001):
            outcome["upstream_closed"] = True
        else:
            outcome["dropped"] = True

    async def watchdog() -> None:
        started = time.monotonic()
        while True:
            await anyio.sleep(1.0)
            now = time.monotonic()
            if now - idle.last > IDLE_S:
                outcome["limit"] = "idle"
                return
            if now - started > MAX_RELAY_S:
                outcome["limit"] = "too_long"
                return

    try:
        # anyio, not bare tasks: the server's own cancellation (a closing app
        # socket) then reaches every side, and the first to finish ends the rest.
        async with anyio.create_task_group() as group:
            async def first_done(job) -> None:
                await job()
                group.cancel_scope.cancel()

            for job in (from_app, from_inference, watchdog):
                group.start_soon(first_done, job)
    finally:
        with anyio.CancelScope(shield=True):
            try:
                await upstream.close()
            except Exception:
                pass
    try:
        # The app reads a bare 1000 as idle and reconnects quietly, so every
        # real failure closes with 4000 + an HTTP status or 1011, after an error frame.
        if refusal := outcome.get("refused"):
            await websocket.send_text(error_frame(refusal, "The relay refused a frame."))
            await websocket.close(code=4400, reason=refusal)
        elif outcome.get("limit") == "idle":
            # Truly idle: the one close the app should answer by reconnecting.
            await websocket.send_text(error_frame("idle_timeout", "The voice relay was idle."))
            await websocket.close(code=1000, reason="idle_timeout")
        elif limit := outcome.get("limit"):
            await websocket.send_text(error_frame(f"relay_{limit}", "The voice relay reached its time limit."))
            await websocket.close(code=4408, reason=f"relay_{limit}")
        elif upstream_code := outcome.get("upstream_code"):
            # Inference's own close (4000 + an HTTP status): forwarded as it came.
            await websocket.close(code=upstream_code[0], reason=upstream_code[1])
        elif outcome.get("dropped"):
            await websocket.send_text(error_frame("relay_unavailable", UNAVAILABLE))
            await websocket.close(code=1011)
        elif outcome.get("upstream_closed"):
            await websocket.close(code=1000)
    except Exception:
        pass  # the app has gone
