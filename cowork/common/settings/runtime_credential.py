"""The MindsHub credential the desktop app hands over while it runs.

The desktop app holds the user's session credential and pushes it here after
sign-in, after every token refresh, and every time the sidecar starts. Nothing
here persists it, which is the whole point: an access token that lives ten
minutes must not outlive the process on disk, and a user-supplied API key is
kept out of the settings table for the same reason the desktop keeps it out of
``.env``.

``SettingService._with_runtime_key`` overlays whatever is held here onto the stored
rows, so every reader of ``get_user_settings()`` picks it up with no further
wiring: both harnesses, the publish and comments proxies, and the readiness
gate behind ``/health``'s ``config_ready``.

**Local mode only.** An org deployment mints a per-turn credential in the turn
producer and its pods are never handed one, so a value set here would be one
tenant's credential answering for every tenant. The setter refuses in org mode
rather than trusting the route guard to be the only thing standing there.

The desktop app's own browser is handed over the same way (LocalBrowserHost):
the app runs it inside its window and serves anton's browser API on loopback
with a key it makes at each launch, then hands this process the address and
the key. Both stay in memory, like the credential, and reach anton only as the
in-process turn's browser config (cowork.services.browser.desktop_browser_config).
The holder refuses wherever more than one person may share this process: in
org tenancy, and on a local deployment that trusts identity headers
(cowork.db.scoped.tenant_scope_required), so one person's browser can never
answer another person's turn.

The desktop app's computer bridge (LocalComputerBridge, ENG-5748) is handed
over and held the same way: its loopback address, bearer key and protocol
version reach anton only as the in-process turn's computer config
(cowork.services.computer.desktop_computer_config).

Held in module globals. Uvicorn runs sync endpoints on a thread pool, so the
writes and reads land on different threads. The credential handoff and turn-key
installation share a lock, since a slow mint can finish after a second account
signs in to the same organization. The credential and its organization change
together: a reader that needs both goes through ``get_hand_over`` or
``get_inference_credential``.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pydantic import BaseModel, ConfigDict, SecretStr

from cowork.common.settings.app_settings import get_app_settings

_minds_credential: str | None = None
_minds_account_id: str | None = None
# A new sign-in or a switch between a saved key and a session ends the previous turn-key owner.
_turn_key_owner = object()
_credential_lock = threading.RLock()
# The organization the desktop has mounted, and the turn key pinned to it.
# Set only by a desktop that sends its organization; older ones leave both None.
_organization_id: str | None = None
_inference_key: InferenceKey | None = None


@dataclass(frozen=True)
class InferenceKey:
    value: str = field(repr=False)
    organization_id: str
    instance_id: str
    expires_at: datetime
    # The desktop's workspace pick it was minted for; None is the org's Default.
    workspace_id: str | None = None


def _org_mode() -> bool:
    return get_app_settings().tenancy_mode == "org"


def set_minds_credential(value: str, *, account_id: str | None = None) -> None:
    """Hold ``value`` as the MindsHub credential for the life of this process.

    A blank value is a clear rather than a stored empty string, matching how
    ``SettingService._raw_data`` already treats a blank credential: no
    credential, so the provider reads as unconfigured instead of configured
    with something unusable.
    """
    global _minds_credential, _minds_account_id, _turn_key_owner, _inference_key
    if _org_mode():
        return
    with _credential_lock:
        was_saved_key = bool(_minds_credential and _minds_credential.startswith("mdb_"))
        if not value or account_id != _minds_account_id or was_saved_key != value.startswith("mdb_"):
            _turn_key_owner = object()
            _inference_key = None
        _minds_account_id = account_id
        _minds_credential = value or None


def clear_minds_credential() -> None:
    """Drop the held credential. Sign-out and a failed hand-over both land here."""
    global _minds_credential, _minds_account_id, _turn_key_owner, _organization_id, _inference_key
    with _credential_lock:
        _minds_credential = None
        _minds_account_id = None
        _organization_id = None
        _inference_key = None
        _turn_key_owner = object()


def hand_over(value: str, organization_id: str | None, *, account_id: str | None = None) -> None:
    """Hold the credential and its organization in one step: a session token seen
    without its organization would bill whatever organization Keycloak has active."""
    with _credential_lock:
        set_minds_credential(value, account_id=account_id)
        set_organization(organization_id)


def get_hand_over() -> tuple[str | None, str | None]:
    """The held credential and its organization, read in one step."""
    with _credential_lock:
        return get_minds_credential(), get_organization()


def set_organization(organization_id: str | None) -> None:
    global _organization_id
    if not _org_mode():
        with _credential_lock:
            _organization_id = organization_id


def get_organization() -> str | None:
    return None if _org_mode() else _organization_id


def set_inference_key(key: InferenceKey | None) -> None:
    global _inference_key
    if not _org_mode():
        _inference_key = key


def get_inference_key() -> InferenceKey | None:
    return None if _org_mode() else _inference_key


def turn_key_owner(token: str) -> object | None:
    """Capture the current sign-in for a mint. Rotating the session token under that sign-in keeps the owner."""
    with _credential_lock:
        return _turn_key_owner if token == get_minds_credential() else None


def install_inference_key(key: InferenceKey, *, owner: object | None) -> bool:
    """Install only while the sign-in and mounted organization that requested the key still hold."""
    with _credential_lock:
        if owner is not _turn_key_owner or key.organization_id != get_organization():
            return False
        set_inference_key(key)
        return get_inference_key() is key


def get_inference_credential() -> str | None:
    """The credential LLM calls bill with.

    With a mounted organization, only a live key pinned to it: the session
    token would bill whatever organization Keycloak has active right now.
    """
    with _credential_lock:
        organization_id = get_organization()
        if organization_id is None:
            return get_minds_credential()
    return get_pinned_inference_credential(organization_id)


def get_pinned_inference_credential(organization_id: str) -> str | None:
    """A live turn key issued for the mounted organization, including while the desktop rotates it."""
    with _credential_lock:
        key, mounted = get_inference_key(), get_organization()
    if (
        key
        and mounted == organization_id == key.organization_id
        and key.expires_at > datetime.now(timezone.utc)
    ):
        return key.value
    return None


def missing_minds_key_message() -> str:
    """Why a MindsHub call has no key: signed out, or a pinned desktop whose turn key couldn't be minted."""
    if get_app_settings().deployment_kind == "self-hosted":
        # Its MINDS_API_KEY is always set: MindsHub stays off until the operator sets MINDS_URL.
        return "MindsHub is not connected. Set MINDS_URL on this server to use MindsHub."
    if get_organization() and get_minds_credential():
        return "The MindsHub credential for this organization is not available. Reconnect and try again."
    return "MindsHub is not connected. Sign in or configure a MindsHub API key first."


def get_minds_credential() -> str | None:
    """The held credential, or ``None`` when nothing has been handed over."""
    if _org_mode():
        return None
    return _minds_credential


class LocalBrowserHost(BaseModel):
    """The desktop app's own browser for this launch: where it listens, and
    the key that opens it. Built only from the checked hand-over body
    (cowork.api.v1.endpoints.runtime_credential.BrowserHostBody)."""

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    #: ``http://127.0.0.1:<port>``, exactly.
    url: str
    token: SecretStr


_browser_host: LocalBrowserHost | None = None


def _shared_process() -> bool:
    from cowork.db.scoped import tenant_scope_required

    return tenant_scope_required()


def set_browser_host(host: LocalBrowserHost) -> None:
    """Hold ``host`` as the desktop app's browser for the life of this process.
    Ignored where more than one person may share this process."""
    global _browser_host
    if _shared_process():
        return
    _browser_host = host


def clear_browser_host() -> None:
    """Drop the held browser. The app sends a blank hand-over when it quits its browser."""
    global _browser_host
    _browser_host = None


def get_browser_host() -> LocalBrowserHost | None:
    """The held browser, or ``None`` when the app has registered none or more
    than one person may share this process."""
    if _shared_process():
        return None
    return _browser_host


class LocalComputerBridge(BaseModel):
    """The desktop app's computer bridge for this launch (ENG-5748): where it
    listens, the bearer key that opens it, its protocol version, its platform
    (``darwin`` or ``win32``) and what the OS last said about its
    permissions. Built only from the checked hand-over body
    (cowork.api.v1.endpoints.runtime_credential.ComputerBridgeBody). Held like
    the browser: in memory, refused where more than one person may share this
    process, and the key never leaves as anything but a SecretStr."""

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    #: ``http://127.0.0.1:<port>``, exactly.
    url: str
    key: SecretStr
    version: int
    platform: str = ""
    permissions: dict[str, bool] = {}


_computer_bridge: LocalComputerBridge | None = None


def set_computer_bridge(bridge: LocalComputerBridge) -> None:
    """Hold ``bridge`` as the desktop app's computer bridge for the life of this
    process. Ignored where more than one person may share this process."""
    global _computer_bridge
    if _shared_process():
        return
    _computer_bridge = bridge


def clear_computer_bridge() -> None:
    """Drop the held bridge. The app sends DELETE when it stops its bridge."""
    global _computer_bridge
    _computer_bridge = None


def get_computer_bridge() -> LocalComputerBridge | None:
    """The held bridge, or ``None`` when the app has registered none or more
    than one person may share this process."""
    if _shared_process():
        return None
    return _computer_bridge
