"""Anton's `desktop` tool, the server's half (ENG-5836), behind ``voice_anton_desktop_tool``.

A turn that asked for the computer (the floating widget's, or a voice call's
hand-off, ``voice_anton_computer``) gets this tool instead of anton's own
`computer` tool: one driver. Anton asks; the voice call on the desktop app
answers, with its own queue, store and rules:

- ``look``: a world snapshot (the front app, its window, the other windows),
  with the window's picture when asked;
- ``do``: a request for voice's queue, in the background lane by default:
  voice asks before taking the screen and never acts while the person types.
  Anton supplies any text, so voice's decisions model only places it. The
  reply is the real result and what changed;
- ``tell`` / ``show``: a spoken line, or a feed card or floating widget, in
  the live call, each with a TTL and the epoch it was asked in;
- ``history``: voice's store (events, anchors, recent requests) for a query.

**Transport.** No new channel: the server reaches the desktop app over the
computer bridge the app already registered for anton's `computer` tool
(``runtime_credential.LocalComputerBridge``: loopback address, bearer key,
held in memory, desktop only). Each request is one ``POST /voice/anton`` on
that bridge with the bridge's ``Authorization: Bearer`` key, answered when
voice has the answer, as the bridge's ``/confirm`` blocks until the person
answers. The shapes are
``evals/voice_agent/datasets/v2/desktop_bridge.schema.json``.

**Pending requests, stop and epoch.** The voice call's queue and epochs live
on the desktop, so what the server keeps is minimal and in-process: the
requests waiting on the bridge, keyed by the owner (the scope's org and
user), each with its id, op, the Anton task (conversation) id, the group id
(``anton:<conversation id>``) and the epoch it was sent in; and the latest
epoch voice reported. ``stop`` (``POST /api/v1/voice/anton/epoch``, sent by
the desktop on a voice stop or a new epoch) answers every pending acting
request (``do``, ``tell``, ``show``) of the owner, or of one group, with
``stopped`` at once, without waiting for the bridge, and then tells the
bridge which ids to drop (``op: "cancel"``). A new epoch does the same to
the acting requests sent in an older one, and a ``do`` whose epoch moved
while it ran answers ``stopped`` whatever the desktop said.

Every reply is ``{ok: true, id, op, result}`` or ``{ok: false, id, op,
error: {code, message}}``, the codes ``ERROR_CODES``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

import httpx

from cowork.common.settings.app_settings import get_app_settings
from cowork.common.settings.runtime_credential import LocalComputerBridge, get_computer_bridge

logger = logging.getLogger(__name__)

TOOL_NAME = "desktop"
OPS = ("look", "do", "tell", "show", "history")
#: Ops that act on the computer or in the call: a stop or a new epoch cancels them.
ACTING = frozenset({"do", "tell", "show"})
ERROR_CODES = ("no_desktop", "computer_off", "busy_typing", "timeout", "stopped", "bad_request")
SOURCE = "anton"
#: The bridge route the desktop app answers.
BRIDGE_ROUTE = "/voice/anton"
#: How long each op waits for voice's answer: a do may wait for the person's
#: yes before it takes the screen, and for the person to stop typing.
TIMEOUT_S = {"look": 10.0, "do": 180.0, "tell": 5.0, "show": 5.0, "history": 5.0}
#: How long a cancel to the bridge may take; it runs in the background.
CANCEL_TIMEOUT_S = 2.0
#: A spoken line or a card no longer worth showing after this long, by default, and at most.
TTL_S = {"tell": 20, "show": 60}
MAX_TTL_S = 600
MAX_TEXT = 2_000
MAX_REQUEST = 1_000
MAX_QUERY = 300
MAX_HISTORY = 20
WIDGET_FORMS = ("feed_card", "widget")
MAX_REPLY_CHARS = 16_000


class BadRequest(ValueError):
    """A tool input this tool can't send."""


def enabled() -> bool:
    return bool(get_app_settings().voice_anton_desktop_tool)


#: The key an app sets true in its bridge hand-over's permissions when it answers Anton's desktop tool
#: (/voice/anton): a permissions key, since every server takes any there and a new field would be refused by an older one.
BRIDGE_FEATURE = "voice_anton"


def bridge_serves() -> bool:
    """Whether the registered bridge answers Anton's desktop tool: an app that doesn't keeps the `computer` tool."""
    from cowork.common.settings.runtime_credential import get_computer_bridge

    bridge = get_computer_bridge()
    return bridge is not None and bridge.permissions.get(BRIDGE_FEATURE) is True


#: The server's own words for the errors it answers itself.
MESSAGES = {
    "no_desktop": "The desktop app isn't connected.",
    "computer_off": "Computer control is off.",
    "stopped": "Stopped by the person.",
    "moved_on": "The voice call moved on (a new epoch).",
    "v2_off": "Voice computer control v2 is off.",
}
#: Why the computer can't run (cowork.services.computer.unavailable_reason), as this tool's codes.
_UNAVAILABLE = {"not_desktop": "no_desktop", "not_registered": "no_desktop"}


def unavailable(user_settings: Any, op: str = "") -> tuple[str, str] | None:
    """The error code and message when the desktop can't take a request now,
    by the local checks only (the organization's switch and ZDR were read
    when the tool was offered): ``no_desktop`` off the desktop or with no
    bridge registered, ``computer_off`` with computer control off or a
    platform it can't drive, and for ``do`` with voice v2 off (the client runs
    do only through v2's queue; look, tell, show and history don't need it).
    None when it can."""
    from cowork.services.computer import unavailable_reason

    reason = unavailable_reason(user_settings, agent=False)
    if reason is None and op == "do" and not get_app_settings().voice_v2_enabled:
        return "computer_off", MESSAGES["v2_off"]
    if reason is None:
        return None
    code = _UNAVAILABLE.get(reason, "computer_off")
    return code, MESSAGES[code]


def group_id(conversation_id: str) -> str:
    """The voice group an Anton task's acting requests (do, tell, show) belong to."""
    return f"anton:{conversation_id}"


def error(request_id: str, op: str, code: str, message: str) -> dict:
    return {"ok": False, "id": request_id, "op": op, "error": {"code": code, "message": message[:300]}}


def _text(args: dict, key: str, most: int, *, required: bool = False) -> str | None:
    value = args.get(key)
    if value is None or (isinstance(value, str) and not value.strip()):
        if required:
            raise BadRequest(f"`{key}` is required for this op.")
        return None
    if not isinstance(value, str):
        raise BadRequest(f"`{key}` must be a string.")
    if len(value) > most:
        raise BadRequest(f"`{key}` must be at most {most} characters.")
    return value.strip()


def _ttl(args: dict, op: str) -> int:
    value = args.get("ttl_s", TTL_S[op])
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_TTL_S:
        raise BadRequest(f"`ttl_s` must be a whole number of seconds from 1 to {MAX_TTL_S}.")
    return value


def build_request(
    args: dict, *, conversation_id: str, epoch: int, request_id: str | None = None,
) -> dict:
    """The bridge request for the tool input *args*: ``id``, ``op``,
    ``source`` and ``task_id`` (the Anton conversation), and the op's own
    fields. *epoch* is the latest voice reported, stamped on every acting
    request. Raises BadRequest."""
    if not isinstance(args, dict):
        raise BadRequest("the input must be an object.")
    op = args.get("op")
    if op not in OPS:
        raise BadRequest(f"`op` must be one of {', '.join(OPS)}.")
    out: dict[str, Any] = {
        "id": request_id or f"d-{uuid.uuid4().hex}", "op": op, "source": SOURCE, "task_id": str(conversation_id),
    }
    if op == "look":
        for key in ("app", "window"):
            if (value := _text(args, key, 200)) is not None:
                out[key] = value
        out["screenshot"] = bool(args.get("screenshot", False))
    elif op == "do":
        out["request"] = _text(args, "request", MAX_REQUEST, required=True)
        if (text := args.get("text")) is not None:
            if not isinstance(text, str) or len(text) > MAX_TEXT:
                raise BadRequest(f"`text` must be a string of at most {MAX_TEXT} characters.")
            out["text"] = text  # typed exactly as Anton wrote it: never stripped
        lane = args.get("lane", "background")
        if lane not in ("background", "foreground"):
            raise BadRequest("`lane` must be background or foreground.")
        out.update({
            "lane": lane, "group_id": group_id(conversation_id), "epoch": epoch,
            # Voice's rules, said on the wire so the desktop never has to guess them.
            "ask_before_screen": True, "wait_while_typing": True,
        })
    elif op == "tell":
        out.update({"text": _text(args, "text", MAX_TEXT, required=True), "ttl_s": _ttl(args, "tell"),
                    "group_id": group_id(conversation_id), "epoch": epoch})
    elif op == "show":
        widget = args.get("widget")
        if not isinstance(widget, dict):
            raise BadRequest("`widget` is required for show: {form, title, body?}.")
        form = widget.get("form", "feed_card")
        if form not in WIDGET_FORMS:
            raise BadRequest(f"`widget.form` must be one of {', '.join(WIDGET_FORMS)}.")
        shown: dict[str, Any] = {"form": form, "title": _text(widget, "title", 200, required=True)}
        if (body := _text(widget, "body", MAX_TEXT)) is not None:
            shown["body"] = body
        out.update({"widget": shown, "ttl_s": _ttl(args, "show"), "group_id": group_id(conversation_id), "epoch": epoch})
    else:  # history
        out["query"] = _text(args, "query", MAX_QUERY, required=True)
        limit = args.get("limit", 8)
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_HISTORY:
            raise BadRequest(f"`limit` must be from 1 to {MAX_HISTORY}.")
        out["limit"] = limit
    return out


#: The fields each op's result must carry (desktop_bridge.schema.json's *_result).
RESULT_FIELDS = {"look": ("world",), "do": ("result", "changed"), "tell": ("said",), "show": ("shown",),
                 "history": ("items",)}


def normalize_reply(request: dict, raw: Any) -> dict:
    """The desktop's answer in the reply shape, or ``bad_request`` for one
    that isn't: a reply naming another request's id or op, a result without
    the fields its op returns, an error code it doesn't know. Never a
    success the desktop didn't report for this request."""
    rid, op = request["id"], request["op"]
    if not isinstance(raw, dict) or not isinstance(raw.get("ok"), bool):
        return error(rid, op, "bad_request", "The desktop's answer wasn't a reply.")
    if raw.get("id", rid) != rid or raw.get("op", op) != op:
        return error(rid, op, "bad_request", "The desktop answered another request.")
    if raw["ok"] is False:
        err = raw.get("error") if isinstance(raw.get("error"), dict) else {}
        code = err.get("code") if err.get("code") in ERROR_CODES else "bad_request"
        return error(rid, op, code, str(err.get("message") or code))
    result = raw.get("result")
    if not isinstance(result, dict):
        return error(rid, op, "bad_request", "The desktop's answer had no result.")
    if (missing := [k for k in RESULT_FIELDS.get(op, ()) if k not in result]):
        return error(rid, op, "bad_request", f"The desktop's answer had no {', '.join(missing)}.")
    if len(json.dumps(result, default=str)) > MAX_REPLY_CHARS * (40 if op == "look" else 1):
        return error(rid, op, "bad_request", "The desktop's answer was too large.")
    return {"ok": True, "id": rid, "op": op, "result": result}


Owner = tuple[str, str]


def owner_of(scope: Any) -> Owner:
    return (str(getattr(scope, "org_id", "") or ""), str(getattr(scope, "user_id", "") or ""))


@dataclass
class Pending:
    request: dict
    owner: Owner
    answer: asyncio.Future
    sent: asyncio.Task | None = None

    @property
    def op(self) -> str:
        return self.request["op"]


@dataclass
class _OwnerState:
    epoch: int = 0
    pending: dict[str, Pending] = field(default_factory=dict)


_owners: dict[Owner, _OwnerState] = {}


def _state(owner: Owner) -> _OwnerState:
    if owner not in _owners:
        if len(_owners) > 1024:
            for key in [k for k, v in _owners.items() if not v.pending]:
                _owners.pop(key, None)
        _owners[owner] = _OwnerState()
    return _owners[owner]


def current_epoch(owner: Owner) -> int:
    return _state(owner).epoch


def pending_ids(owner: Owner) -> list[str]:
    return list(_state(owner).pending)


def reset() -> None:
    """Forget every owner (tests)."""
    for state in _owners.values():
        for p in state.pending.values():
            if p.sent is not None:
                p.sent.cancel()
    _owners.clear()


Post = Callable[[LocalComputerBridge, dict, float], Awaitable[Any]]


async def post_to_bridge(bridge: LocalComputerBridge, body: dict, timeout: float) -> Any:
    """One ``POST /voice/anton`` on the desktop app's computer bridge: its
    JSON answer. Raises httpx errors; a 404 (an app without the route) is
    ``no_desktop`` to the caller."""
    async with httpx.AsyncClient(timeout=timeout) as client:
        answer = await client.post(
            f"{bridge.url}{BRIDGE_ROUTE}", json=body,
            headers={"Authorization": f"Bearer {bridge.key.get_secret_value()}"},
        )
    if answer.status_code == 404:
        raise _NoRoute()
    if not 200 <= answer.status_code < 300 and not (answer.status_code < 500 and _is_error_reply(answer)):
        return None  # a failed answer is never read as a success, whatever its body says
    try:
        return answer.json()
    except ValueError:
        return None


class _NoRoute(Exception):
    pass


def _is_error_reply(answer: httpx.Response) -> bool:
    """A 4xx whose body is the contract's error reply (``ok: false``): read as that error."""
    try:
        body = answer.json()
    except ValueError:
        return False
    return isinstance(body, dict) and body.get("ok") is False


_background: set[asyncio.Task] = set()


def _cancel_on_bridge(owner: Owner, ids: list[str], reason: str, post: Post) -> None:
    """Tell the desktop to drop *ids*, in the background: the server already answered them."""
    bridge = get_computer_bridge()
    if bridge is None or not ids:
        return
    body = {"id": f"d-{uuid.uuid4().hex}", "op": "cancel", "source": SOURCE, "ids": ids, "reason": reason}

    async def send() -> None:
        try:
            await post(bridge, body, CANCEL_TIMEOUT_S)
        except Exception as exc:  # noqa: BLE001 -- best effort: the requests are already answered
            logger.info("desktop tool: the bridge didn't take a cancel (%s)", type(exc).__name__)

    try:
        task = asyncio.get_running_loop().create_task(send())
    except RuntimeError:
        return
    _background.add(task)  # held until done: an unreferenced task can be collected before it runs
    task.add_done_callback(_background.discard)


async def send(owner: Owner, request: dict, *, post: Post | None = None, timeout: float | None = None) -> dict:
    """Send *request* to the desktop and wait for voice's reply, a stop, or
    the op's timeout. Always a reply, never raises (but on cancellation)."""
    post = post or post_to_bridge
    rid, op = request["id"], request["op"]
    bridge = get_computer_bridge()
    if bridge is None:
        return error(rid, op, "no_desktop", MESSAGES["no_desktop"])
    state = _state(owner)
    if op in ACTING and request.get("epoch") != state.epoch:
        return error(rid, op, "stopped", MESSAGES["moved_on"])
    loop = asyncio.get_running_loop()
    pending = Pending(request=request, owner=owner, answer=loop.create_future())
    wait_s = timeout if timeout is not None else TIMEOUT_S[op]

    async def call() -> None:
        try:
            raw = await post(bridge, request, wait_s + 1.0)
            reply = normalize_reply(request, raw)
        except _NoRoute:
            reply = error(rid, op, "no_desktop", "The desktop app doesn't take Anton's requests (update it).")
        except (httpx.TimeoutException, asyncio.TimeoutError):
            reply = error(rid, op, "timeout", "The desktop didn't answer in time.")
        except Exception as exc:  # noqa: BLE001 -- any other failure is a desktop that didn't answer
            reply = error(rid, op, "no_desktop", f"The desktop app couldn't be reached ({type(exc).__name__}).")
        if op in ACTING and reply["ok"] and state.epoch != request.get("epoch"):
            reply = error(rid, op, "stopped", "The voice call moved on (a new epoch) while this ran.")
        if not pending.answer.done():
            pending.answer.set_result(reply)

    state.pending[rid] = pending
    pending.sent = loop.create_task(call())
    try:
        return await asyncio.wait_for(asyncio.shield(pending.answer), wait_s)
    except asyncio.TimeoutError:
        pending.sent.cancel()
        _cancel_on_bridge(owner, [rid], "timeout", post)
        return error(rid, op, "timeout", f"Voice didn't answer within {int(wait_s)} s.")
    except asyncio.CancelledError:
        pending.sent.cancel()
        _cancel_on_bridge(owner, [rid], "cancelled", post)
        raise
    finally:
        state.pending.pop(rid, None)


def stop(
    owner: Owner, *, epoch: int | None = None, stop_all: bool = False, group: str | None = None,
    post: Post | None = None,
) -> dict:
    """A voice stop or a new epoch, from the desktop: answer the matching
    pending acting requests ``stopped`` now and tell the bridge to drop them.
    *epoch*: the epoch voice is in now (never goes back); every acting
    request sent in another is stopped. *stop_all*: every pending acting
    request is, or with *group* only that group's. Returns ``{epoch,
    cancelled, ms}``."""
    started = time.monotonic()
    state = _state(owner)
    if epoch is not None and epoch > state.epoch:
        state.epoch = epoch
    cancelled: list[str] = []
    for rid, p in list(state.pending.items()):
        if p.op not in ACTING:
            continue
        moved = p.request.get("epoch") != state.epoch
        hit = stop_all and (group is None or p.request.get("group_id") == group)
        if not (moved or hit):
            continue
        if not p.answer.done():
            p.answer.set_result(error(rid, p.op, "stopped", MESSAGES["stopped"] if hit else MESSAGES["moved_on"]))
        if p.sent is not None:
            p.sent.cancel()
        cancelled.append(rid)
    _cancel_on_bridge(owner, cancelled, "stop" if stop_all else "epoch", post or post_to_bridge)
    return {"epoch": state.epoch, "cancelled": cancelled, "ms": int((time.monotonic() - started) * 1000)}


__all__ = [
    "ACTING", "BadRequest", "ERROR_CODES", "OPS", "TOOL_NAME", "build_request", "current_epoch", "enabled",
    "error", "group_id", "normalize_reply", "owner_of", "pending_ids", "post_to_bridge", "reset", "send", "stop", "unavailable",
]
