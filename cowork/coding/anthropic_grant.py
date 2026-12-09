"""Desktop Claude grants. All state transitions run on the sidecar's event loop."""

from __future__ import annotations

import asyncio
import logging
from time import monotonic
from typing import Literal

from pydantic import BaseModel, StrictBool, ValidationError

from cowork import app_secret, capability_tokens
from cowork.common.settings.app_settings import get_app_settings
from cowork.common.settings.runtime_credential import get_minds_credential
from cowork.db.scoped import tenant_scope_required
from cowork.services.mindshub_client import ENTITLEMENTS_PATH, MindsHubAnswer, get_mindshub_reply

logger = logging.getLogger(__name__)

GrantState = Literal["allowed", "wrong_org", "wrong_key_org", "retrying", "hidden"]
CHECK_INTERVAL = 300
# A failed read retries after 15 seconds, doubling up to 5 minutes until a definite answer.
RETRY_INTERVAL = 15
MAX_RETRY_INTERVAL = 300


def is_desktop_sidecar() -> bool:
    return (
        app_secret.held_handoff() is not None
        and not tenant_scope_required()
        and get_app_settings().deployment_kind != "self-hosted"
    )


def current_credential() -> str | None:
    """The desktop credential, if it can be sent as a single HTTP bearer value."""
    value = get_minds_credential()
    if value and value.isascii() and value.isprintable() and " " not in value:
        return value
    return None


class ClaudeCodeEntitlement(BaseModel):
    """The claude_code block from auth's entitlements/me response."""

    enabled: StrictBool
    disabled_reason: Literal["not_permitted"] | None
    organization_id: str | None

    def for_active_org(self, active_org: str) -> GrantState | None:
        if self.enabled:
            if self.disabled_reason is not None or not self.organization_id:
                return None
            return "allowed" if self.organization_id == active_org else "wrong_org"
        if self.disabled_reason == "not_permitted":
            return "hidden"
        # Auth judges the organization of the credential the sidecar forwards.
        # A saved key from another organization stays refused whatever the
        # desktop's active organization is, so the desktop names the key.
        if self.organization_id and self.organization_id != active_org:
            return "wrong_key_org"
        return "wrong_org"


async def _read_grant(credential: str, *, active_org: str) -> GrantState | None:
    """One auth read. None is a failed read, never a revocation."""
    try:
        reply = await get_mindshub_reply(ENTITLEMENTS_PATH, credential)
        if reply.answer is not MindsHubAnswer.OK or not isinstance(reply.payload, dict):
            return None
        block = ClaudeCodeEntitlement.model_validate(reply.payload.get("claude_code"))
    except ValidationError:
        return None  # A missing or unreadable block is a failed read, never a revocation.
    except Exception as exc:
        # An unexpected body, such as one nested past the recursion limit.
        logger.warning("Claude grant: the auth read failed with %s; retrying", type(exc).__name__)
        return None
    return block.for_active_org(active_org)


class ClaudeGrant:
    def __init__(self) -> None:
        self._identity: tuple[str, str] | None = None
        self._grant_generation = 0
        # Each credential handoff gets a new lock. A slow read for the previous
        # credential cannot delay or overwrite an answer for its replacement.
        self._credential_lock = asyncio.Lock()
        self._last_answer: GrantState = "hidden"
        self._unconfirmed = True
        self._next_check = 0.0
        self._retry_interval = RETRY_INTERVAL
        self._wake: asyncio.Event | None = None
        # The handoff's read when no monitor runs, kept so it is not collected mid-read.
        self._pending_read: asyncio.Task[bool] | None = None
        self._launches: dict[str, object] = {}

    @property
    def state(self) -> GrantState:
        if self._unconfirmed:
            return "retrying" if self._last_answer == "allowed" else "hidden"
        return self._last_answer

    def handoff(self, *, account_id: str | None, active_org: str | None, key_changed: bool = False) -> None:
        """Take the new credential at once; its auth read runs in the background.

        A refresh for the same account, organization and key keeps the last
        answer until that read lands, so a running tab and the grant's state
        carry over. Any other change starts a new grant.
        """
        identity = (account_id, active_org) if account_id and active_org and current_credential() else None
        self._credential_lock = asyncio.Lock()
        if identity != self._identity or key_changed:
            self._grant_generation += 1
            self._last_answer = "hidden"
            self._unconfirmed = True
            self._retry_interval = RETRY_INTERVAL
            self._identity = identity
            self._launches.clear()
        self._next_check = 0.0
        if self._wake is not None:
            self._wake.set()
        elif self._identity is not None and (self._pending_read is None or self._pending_read.done()):
            # Only the lifespan starts the monitor, so read here when it is not running.
            self._pending_read = asyncio.create_task(self.check())

    async def check(self) -> bool:
        """Read auth using exactly the account credential that inference will spend.

        A handoff that lands during the read supersedes it, and the read runs
        again with the current credential. A handoff that changes the identity
        or the key also clears pending mints, so those still fail.
        """
        while True:
            lock = self._credential_lock
            async with lock:
                if lock is not self._credential_lock:
                    continue
                identity = self._identity
                if identity is None:
                    return False
                credential = current_credential()
                if not credential:
                    self._settle(None)
                    return False
                answer = await _read_grant(credential, active_org=identity[1])
                if lock is not self._credential_lock or credential != get_minds_credential():
                    continue
                self._settle(answer)
                return answer == "allowed"

    def _settle(self, answer: GrantState | None) -> None:
        """Apply one read. A failed read keeps the last answer and backs off."""
        self._unconfirmed = answer is None
        if answer is None:
            self._next_check = monotonic() + self._retry_interval
            self._retry_interval = min(self._retry_interval * 2, MAX_RETRY_INTERVAL)
        else:
            if answer != "allowed" and self._last_answer == "allowed":
                self._grant_generation += 1
            self._last_answer = answer
            self._next_check = monotonic() + CHECK_INTERVAL
            self._retry_interval = RETRY_INTERVAL
        if self._wake:
            self._wake.set()

    async def monitor(self) -> None:
        wake = self._wake = asyncio.Event()
        try:
            while True:
                wake.clear()
                delay = self._next_check - monotonic()
                if self._identity and delay <= 0:
                    try:
                        await self.check()
                    except Exception as exc:
                        # Keep rechecking whatever goes wrong; shutdown then sees only its cancel.
                        logger.warning("Claude grant: the recheck failed with %s; retrying", type(exc).__name__)
                        self._settle(None)
                    continue
                try:
                    await asyncio.wait_for(wake.wait(), timeout=delay if self._identity else None)
                except TimeoutError:
                    pass
        finally:
            self._wake = None

    async def mint(self, *, session_id: str, task_id: str) -> str | None:
        launch = self._launches[session_id] = object()
        try:
            if not await self.check() or self._launches.get(session_id) is not launch:
                return None
            return capability_tokens.mint(
                purpose="inference", session_id=session_id,
                anthropic_tab=capability_tokens.AnthropicTab(task_id, self._grant_generation),
            )
        finally:
            if self._launches.get(session_id) is launch:
                del self._launches[session_id]

    def close(self, session_id: str) -> None:
        self._launches.pop(session_id, None)
        capability_tokens.revoke_session(session_id=session_id, anthropic=True)

    def has_live_token(self, session_id: str) -> bool:
        return capability_tokens.has_anthropic_grant(
            session_id=session_id, grant_generation=self._grant_generation,
        )

    def status_for(self, tab: capability_tokens.AnthropicTab) -> Literal[200, 401, 403]:
        if self._last_answer != "allowed":
            return 403
        return 200 if tab.grant_generation == self._grant_generation else 401


desktop_grant = ClaudeGrant()
