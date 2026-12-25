"""In-memory registry of the SHA-256 hashes of session capability tokens."""

from __future__ import annotations

import hashlib
import secrets
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.contract import HOSTED_HARNESSES

if TYPE_CHECKING:
    from cowork.factory.events import FlowAgent, Harness

CapabilityPurpose = Literal["hooks", "mcp", "telemetry", "inference"]
HOSTED_REVOKE_GRACE_SECONDS = 10


@dataclass(frozen=True)
class SessionScope:
    """The store and launch that own a Factory capability."""

    db_uri: str
    user_id: str
    project_id: str
    work_item_id: str | None
    harness: Harness
    flow_agent: FlowAgent
    launch_mode: Literal["own_login", "mindshub"] | None
    # Sequence of the launcher's session.launching event.
    launch_seq: int | None = None


@dataclass(frozen=True)
class AnthropicTab:
    task_id: str
    generation: int


@dataclass(frozen=True)
class CapabilityRecord:
    purpose: CapabilityPurpose
    session_id: str
    # Code mode also runs outside Factory, with engine tokens minted in this process.
    scope: SessionScope | None = None
    expires_at: float | None = None
    runtime_owned: bool = field(default=False, repr=False, compare=False)
    # Keyword-only, so a positional record of the fields above never fills it.
    anthropic_tab: AnthropicTab | None = field(default=None, kw_only=True)
    # Restoring an identical hash after revocation creates a distinct grant.
    registration_id: str = field(default_factory=lambda: secrets.token_hex(16), repr=False, compare=False, kw_only=True)


@dataclass(frozen=True)
class _HostedLaunch:
    seq: int
    expires_at: float | None = None


_lock = threading.Lock()
_records: dict[bytes, CapabilityRecord] = {}
_mail_waits: dict[bytes, set[Callable[[], None]]] = {}
# Once this process has seen a Factory tab, only a fresh mint can replace its digest.
# A delayed registration after revoke must never bring the closed token back.
_known_anthropic_sessions: set[str] = set()
# Conditional closes can arrive at a fresh sidecar before the matching restore PUT.
_pending_anthropic_closes: dict[str, set[str]] = {}
# A close must survive expiry of the last hash, including a close that arrives
# before desktop main has restored any hashes. Keep one generation per session.
_hosted_launches: dict[tuple[str, str], _HostedLaunch] = {}


def token_digest(*, token: str) -> bytes:
    return hashlib.sha256(token.encode("utf-8")).digest()


def live_mail_registration(*, digest: bytes, scope: SessionScope, session_id: str) -> CapabilityRecord | None:
    with _lock:
        record = _records.get(digest)
        if (record is None or record.expires_at is not None or record.purpose != "mcp"
                or record.scope != scope or record.session_id != session_id):
            return None
        return record


@contextmanager
def watch_mail_registration(
    *, token: str, record: CapabilityRecord, retired: Callable[[], None],
) -> Iterator[bool]:
    """Stop a long-running wait as soon as this exact MCP registration is retired."""
    digest = token_digest(token=token)
    with _lock:
        live = record.purpose == "mcp" and record.expires_at is None and _records.get(digest) is record
        if live:
            _mail_waits.setdefault(digest, set()).add(retired)
    try:
        yield live
    finally:
        with _lock:
            callbacks = _mail_waits.get(digest)
            if callbacks is not None:
                callbacks.discard(retired)
                if not callbacks:
                    del _mail_waits[digest]


def _retire_mail_waits(digest: bytes) -> None:
    # Under the registry lock. Callbacks only mark the wait and signal its loop.
    for retired in _mail_waits.pop(digest, ()):
        retired()


def mint(
    *, purpose: CapabilityPurpose, session_id: str, scope: SessionScope | None = None,
    lifetime: ExitStack | None = None, anthropic_tab: AnthropicTab | None = None,
) -> str:
    """Issue a token and give its owner the raw value once."""
    token = secrets.token_urlsafe(32)
    digest = token_digest(token=token)
    if scope is None:
        with _lock:
            if anthropic_tab is not None:
                _remove_tab(session_id)
                # Factory registers a mint with the session ID as its task ID. A
                # standalone saved task gets a one-use session ID and never restores hashes.
                if anthropic_tab.task_id == session_id:
                    _known_anthropic_sessions.add(session_id)
                    _pending_anthropic_closes.pop(session_id, None)
            _records[digest] = CapabilityRecord(
                purpose=purpose, session_id=session_id, runtime_owned=lifetime is not None,
                anthropic_tab=anthropic_tab,
            )
    else:
        register_hashes(session_id=session_id, scope=scope, hashes={purpose: digest}, runtime_owned=lifetime is not None,
                        anthropic_tab=anthropic_tab)
    if lifetime is not None:
        lifetime.callback(_revoke_digest, digest=digest)
    return token


class HashConflict(ValueError):
    """A digest is already bound to another session or purpose."""


class LaunchClosed(Exception):
    """A later launch or the end of the restore grace period superseded this registration."""


def register_hashes(
    *, session_id: str, scope: SessionScope, hashes: dict[CapabilityPurpose, bytes], runtime_owned: bool = False,
    anthropic_tab: AnthropicTab | None = None,
) -> None:
    """Atomically install one hash per purpose. A retry inherits this launch's original deadline."""
    if len(set(hashes.values())) != len(hashes) or any(len(digest) != 32 for digest in hashes.values()):
        raise HashConflict("each purpose requires a distinct SHA-256 hash")
    with _lock:
        now = time.monotonic()
        launch_key = (scope.db_uri, session_id)
        launch = None
        if scope.launch_seq is not None and scope.harness in HOSTED_HARNESSES:
            launch = _hosted_launches.get(launch_key)
            if launch is None or scope.launch_seq > launch.seq:
                launch = _HostedLaunch(scope.launch_seq)
            elif scope.launch_seq < launch.seq or (launch.expires_at is not None and launch.expires_at <= now):
                raise LaunchClosed
        hosted_inference = "inference" in hashes and scope.harness != "codex_engine"
        if hosted_inference:
            if (scope.harness, scope.launch_mode) != ("claude_code", "mindshub") or anthropic_tab is None:
                raise PermissionError("this launch cannot use hosted inference")
            # Only a process restarting under its first signed-in identity can
            # recover a digest it didn't mint. An identity change ends recovery.
            if f'"{hashes["inference"].hex()}"' in _pending_anthropic_closes.get(session_id, ()):
                raise PermissionError("this session's inference token has been revoked")
            if hashes["inference"] not in _records and (
                session_id in _known_anthropic_sessions or anthropic_tab.generation != 1
            ):
                raise PermissionError("this session's inference token has been revoked")
        for purpose, digest in hashes.items():
            prior = _records.get(digest)
            if prior is None:
                continue
            if prior.expires_at is not None and prior.expires_at <= now:
                if hosted_inference and purpose == "inference":
                    raise PermissionError("this session's inference token has been revoked")
                continue
            # Desktop main registers the same digest the mint issued, acquiring its
            # Factory scope. A changed generation, task, session or purpose still conflicts.
            binds_mint = (hosted_inference and purpose == "inference" and prior.scope is None
                          and prior.anthropic_tab == anthropic_tab)
            if prior.session_id != session_id or prior.purpose != purpose or (prior.scope != scope and not binds_mint):
                raise HashConflict("a hash already has another owner or purpose")
            if purpose == "inference" and hosted_inference and prior.anthropic_tab != anthropic_tab:
                raise PermissionError("this session's inference token has been revoked")
        for key, row in list(_records.items()):
            if row.expires_at is not None and row.expires_at <= now:
                del _records[key]
                _retire_mail_waits(key)
            elif row.scope is not None and row.scope.db_uri == scope.db_uri and row.session_id == session_id:
                superseded = (
                    launch is not None and row.scope.harness in HOSTED_HARNESSES
                    and row.scope.launch_seq != launch.seq
                )
                if superseded or (row.purpose in hashes and key != hashes[row.purpose]):
                    del _records[key]
                    _retire_mail_waits(key)
        if launch is not None:
            _hosted_launches[launch_key] = launch
        expires_at = launch.expires_at if launch else None
        for purpose, digest in hashes.items():
            if hosted_inference and purpose == "inference":
                _known_anthropic_sessions.add(session_id)
                _pending_anthropic_closes.pop(session_id, None)
                prior = _records.get(digest)
                # Ownership was checked above. An identical restore PUT can race a
                # Messages request that already holds this registration.
                if prior is None or prior.scope is None:
                    _records[digest] = CapabilityRecord(purpose, session_id, scope, expires_at, anthropic_tab=anthropic_tab)
            else:
                _records.setdefault(digest, CapabilityRecord(purpose, session_id, scope, expires_at, runtime_owned))


def lookup(*, token: str | None, db_uri: str | None) -> CapabilityRecord | None:
    """Resolve a live digest only in its issuing store. None selects standalone engine tokens."""
    if not token:
        return None
    digest = token_digest(token=token)
    with _lock:
        row = _records.get(digest)
        if row is None or (row.scope.db_uri if row.scope else None) != db_uri:
            return None
        if row.expires_at is not None and row.expires_at <= time.monotonic():
            del _records[digest]
            _retire_mail_waits(digest)
            return None
        return row


def verify(*, token: str | None, purpose: CapabilityPurpose) -> CapabilityRecord | None:
    """Check an existing standalone engine credential, separate from Factory or Claude launches."""
    found = lookup(token=token, db_uri=None)
    return found if found is not None and found.purpose == purpose and found.anthropic_tab is None else None


def anthropic_registration(*, token: str | None, db_uri: str) -> CapabilityRecord | None:
    """Code mode issues an unscoped tab token. A registered Factory token belongs to its store."""
    row = lookup(token=token, db_uri=db_uri) or lookup(token=token, db_uri=None)
    return row if row is not None and row.purpose == "inference" and row.anthropic_tab is not None else None


def anthropic_tab(*, token: str | None, db_uri: str) -> AnthropicTab | None:
    row = anthropic_registration(token=token, db_uri=db_uri)
    return row.anthropic_tab if row is not None else None


def revoke(*, token: str) -> bool:
    """Revoke one token. Returns whether it was registered."""
    return _revoke_digest(digest=token_digest(token=token))


def _revoke_digest(*, digest: bytes) -> bool:
    with _lock:
        _retire_mail_waits(digest)
        return _records.pop(digest, None) is not None


def revoke_session(
    *, session_id: str, db_uri: str | None = None, launch_seq: int | None = None, engine_only: bool = False,
    include_runtime_owned: bool = True,
) -> int:
    """End a launch. RuntimeManager's local engine close also ends its Factory capabilities."""
    active_store = db_uri if db_uri is not None else get_app_settings().database.uri
    with _lock:
        deadline = time.monotonic() + HOSTED_REVOKE_GRACE_SECONDS
        include_hosted = db_uri is not None and not engine_only
        if include_hosted:
            launch_key = (active_store, session_id)
            current = _hosted_launches.get(launch_key)
            hosted_seq = current.seq if launch_seq is None and current is not None else launch_seq
            if hosted_seq is not None:
                if current and current.seq > hosted_seq:
                    return 0
                if current and current.seq == hosted_seq and current.expires_at is not None:
                    deadline = current.expires_at
                _hosted_launches[launch_key] = _HostedLaunch(hosted_seq, deadline)
        owned = []
        for digest, row in _records.items():
            if row.session_id != session_id or (row.anthropic_tab is not None and row.scope is None):
                continue
            if row.runtime_owned and not include_runtime_owned:
                continue
            if launch_seq is not None and (row.scope is None or row.scope.launch_seq != launch_seq):
                continue
            if row.scope is None:
                if db_uri is None:
                    owned.append((digest, row))
            elif row.scope.db_uri == active_store and (include_hosted or row.scope.harness == "codex_engine"):
                owned.append((digest, row))
        for digest, row in owned:
            _retire_mail_waits(digest)
            if row.scope and row.scope.harness in HOSTED_HARNESSES:
                if row.expires_at is None:
                    _records[digest] = replace(row, expires_at=deadline)
            else:
                del _records[digest]
        return len(owned)


def live_hook_sessions(*, db_uri: str) -> set[str]:
    """Sessions still able to submit hooks in this store, for pruning the receiver's retry keys."""
    with _lock:
        now = time.monotonic()
        return {
            row.session_id for row in _records.values()
            if row.purpose == "hooks" and row.scope and row.scope.db_uri == db_uri
            and (row.expires_at is None or row.expires_at > now)
        }


def revoke_anthropic_tab(*, session_id: str, if_match: str | None = None, standalone: bool = False) -> bool:
    """A late close for the previous process must leave a restored session's new token live."""
    with _lock:
        if if_match is not None and not any(
            row.session_id == session_id and row.anthropic_tab is not None and if_match == f'"{digest.hex()}"'
            for digest, row in _records.items()
        ):
            if session_id not in _known_anthropic_sessions and len(if_match) == 66:
                _pending_anthropic_closes.setdefault(session_id, set()).add(if_match)
            return False
        # Old desktops may close a Factory session before its hashes are restored.
        # Only a standalone close can drop the token without leaving a tombstone.
        if if_match is not None or not standalone:
            _known_anthropic_sessions.add(session_id)
            _pending_anthropic_closes.pop(session_id, None)
        _remove_tab(session_id)
        return True


def _remove_tab(session_id: str) -> int:
    owned = [key for key, row in _records.items() if row.session_id == session_id and row.anthropic_tab is not None]
    for key in owned:
        del _records[key]
    return len(owned)


def anthropic_status(*, session_id: str, db_uri: str, generation: int) -> tuple[bool, bool]:
    """Return (revoked, unknown), distinguishing retired tokens from a process with no registration."""
    with _lock:
        now = time.monotonic()
        for row in _records.values():
            tab = row.anthropic_tab
            if row.session_id == session_id and tab and (row.scope is None or row.scope.db_uri == db_uri):
                return tab.generation != generation or (row.expires_at is not None and row.expires_at <= now), False
        return True, True
