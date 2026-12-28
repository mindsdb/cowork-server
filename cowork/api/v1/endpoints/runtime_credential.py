"""Runtime hand-overs from the desktop app: the MindsHub credential, the
address and launch key of the app's own browser, and the address and bearer
key of its computer bridge (ENG-5748).

The desktop app hands over credentials and its browser launch key. ``GET
/settings/reveal-key/minds`` reads the resolved credential, and ``GET
/minds/inference-key`` the key LLM calls bill with, both loopback and desktop
only. ``GET /minds/organization`` answers which organization the held
credential acts in, never the credential.
"""

import asyncio
import logging
import re
from typing import Annotated, Self

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from sqlmodel import Session

from cowork.api.v1.permissions import LoopbackDesktopOnly, WindowProof, require
from cowork.coding import anthropic_access
from cowork.common.settings import runtime_credential
from cowork.common.settings.runtime_credential import (
    LocalBrowserHost,
    LocalComputerBridge,
    clear_browser_host,
    clear_computer_bridge,
    clear_minds_credential,
    get_minds_credential,
    missing_minds_key_message,
    set_browser_host,
    set_computer_bridge,
)
from cowork.common.settings.user_settings import Provider, inference_api_key_str
from cowork.db.scoped import TenantScope, get_tenant_scope
from cowork.db.session import get_session
from cowork.schemas.base import CamelRequest, CamelResponse
from cowork.services.inference_key import (
    refresh_inference_key,
    revoke_all_inference_keys,
    revoke_held_inference_keys,
)
from cowork.services.settings import SettingService

# Both guards sit on the router rather than on the route, so a second route
# added here inherits them instead of having to remember them. Loopback because
# this accepts a bearer token and a network-exposed deployment must not let a
# remote peer choose which credential the agent spends; desktop-only because an
# org pod is handed a per-turn credential and has no use for a stored one.
router = APIRouter(dependencies=[Depends(require(LoopbackDesktopOnly))])
logger = logging.getLogger(__name__)


class MindsCredentialBody(CamelRequest):
    """The credential being handed over.

    Blank clears it, which is what sign-out sends. Modelled rather than read
    off a raw dict so the shape the desktop app writes against is declared in
    one place and validated before it reaches the holder.
    """

    value: str = ""
    # The desktop sign-in identity whose changes retire Claude Code tabs.
    account_id: str | None = None
    active_organization_id: str | None = None
    # The organization the desktop has mounted. When sent, LLM calls bill a
    # turn key pinned to it rather than the session token.
    organization_id: str | None = None
    # Sign-out only: a live token to revoke turn keys with, since the held one may have expired.
    revoke_token: str | None = None


def _send_due_build_turns() -> None:
    """Send each Codex writer's build turn whose go waited for a MindsHub key,
    and hold a plan an app shutdown left unheld
    (``cowork.factory.engine_plan_go.send_due_build_turns``). It runs after the
    push's response, and a failure here leaves the push as it was."""
    from cowork.dev_setup import local_factory_store
    from cowork.factory.engine_plan_go import send_due_build_turns
    from cowork.factory.sign_off_line import send_due_sign_off_lines

    db_uri = local_factory_store()
    if db_uri is None:
        return
    try:
        send_due_build_turns(db_uri=db_uri)
    except Exception as error:  # noqa: BLE001 - the next push runs the sweep again.
        logger.warning("Could not send the build turns due at a MindsHub credential push",
                       extra={"error_type": type(error).__name__})
    # A Codex engine agent's Sign off line that waited for the key goes now too (send_due_sign_off_lines).
    try:
        send_due_sign_off_lines(db_uri=db_uri)
    except Exception as error:  # noqa: BLE001 - the next push runs the sweep again.
        logger.warning("Could not send the sign-off lines due at a MindsHub credential push",
                       extra={"error_type": type(error).__name__})


@router.put("/minds", dependencies=[Depends(require(WindowProof))])
async def put_minds_credential(body: MindsCredentialBody, background: BackgroundTasks) -> dict[str, bool]:
    previous = get_minds_credential()
    previous_manual_key = bool(previous and previous.startswith("mdb_"))
    manual_key = body.value.startswith("mdb_")
    revoke_token = None
    organization_id = None

    if body.value:
        if manual_key:
            # The key already names its organization. Leave the old pin and
            # discard its held key so returning to that organization mints afresh.
            runtime_credential.hand_over(body.value, None, account_id=body.account_id)
            runtime_credential.set_inference_key(None)
            if previous and not previous_manual_key:
                revoke_token = previous
        else:
            # A session token with no organization keeps the existing pin.
            organization_id = body.organization_id or runtime_credential.get_organization()
            # With its organization in one step: a token seen without it would bill Keycloak's active one.
            runtime_credential.hand_over(body.value, organization_id, account_id=body.account_id)
    else:
        revoke_token = body.revoke_token or previous
        clear_minds_credential()

    if anthropic_access.is_desktop_sidecar():
        # A saved key can belong to a different account even when the sign-in
        # identity stays the same. Retire its tabs before waiting on turn keys.
        anthropic_access.desktop_access.handoff(
            account_id=body.account_id,
            active_org=body.active_organization_id,
            key_changed=previous != body.value and (previous_manual_key or manual_key),
        )

    if revoke_token:
        # Earlier keys can still be held by a scratchpad, so revoke them all.
        await asyncio.to_thread(revoke_all_inference_keys, revoke_token)
    elif organization_id:
        await asyncio.to_thread(refresh_inference_key, body.value, organization_id)
    if body.value:
        # Code turns open only with the key this push carries, so a writer's
        # plan go that came before it starts its build now, after the response,
        # since the desktop gives this push 10 seconds. Every push that sets a
        # credential runs it, a key that replaces a sign-in included: one whose
        # turn key could not be minted leaves the go due for the next.
        background.add_task(_send_due_build_turns)
    return {"ok": True}


@router.post("/minds/prepare-shutdown", dependencies=[Depends(require(WindowProof))])
def prepare_minds_shutdown() -> dict[str, bool]:
    """Revoke turn keys before the desktop stops this process.

    On Windows the desktop ends the process tree with ``taskkill /F``, so the
    lifespan's own revoke never runs there.
    """
    revoke_held_inference_keys()
    return {"ok": True}


@router.get("/minds/inference-key", dependencies=[Depends(require(WindowProof))])
def get_minds_inference_key(
    session: Annotated[Session, Depends(get_session)],
    scope: Annotated[TenantScope, Depends(get_tenant_scope)],
) -> dict[str, str]:
    """The key the desktop's Claude Code terminal bills with: the turn key pinned to its organization.
    ``reveal-key/minds`` answers the login token, which bills whatever organization the Web has active."""
    value = inference_api_key_str(SettingService(session, scope).load(), Provider.MINDS_CLOUD)
    if not value and runtime_credential.get_organization() and get_minds_credential():
        # Signed in but no turn key yet; signed out stays an empty value, as before.
        raise HTTPException(
            status_code=409, detail={"code": "turn_key_unavailable", "message": missing_minds_key_message()}
        )
    return {"value": value}


class MindsCredentialOrganization(CamelResponse):
    """The organization the held credential acts in, or None when there is no
    credential or MindsHub could not say."""

    organization_id: str | None = None


@router.get("/minds/organization", response_model=MindsCredentialOrganization)
async def get_minds_credential_organization() -> MindsCredentialOrganization:
    """Which organization the desktop's work runs under. A key the person
    supplied wins over their sign-in (the app hands over one or the other), and
    that key can belong to another organization than the one they are signed in
    to, so the sign-in's organization is not always the one that acted."""
    from cowork.services.mindshub_teams import fetch_mindshub_permissions

    credential, pinned = runtime_credential.get_hand_over()
    if not credential:
        return MindsCredentialOrganization()
    # A pinned desktop bills its mounted organization, whatever Keycloak has active.
    if pinned:
        return MindsCredentialOrganization(organization_id=pinned)
    permissions = await fetch_mindshub_permissions(bearer_token=credential, org_id="", user_id="")
    return MindsCredentialOrganization(organization_id=permissions.organization_id)


#: Where the app's browser listens: loopback, by address rather than by name,
#: since anton's browser tool takes exactly this form
#: (anton.core.browser.config.BrowserConfig).
_BROWSER_URL = re.compile(r"http://127\.0\.0\.1:(?P<port>[1-9][0-9]{0,4})")
#: The app's per-launch key: 32 random bytes, base64url without padding.
_BROWSER_KEY = re.compile(r"[A-Za-z0-9_-]{43}")


class BrowserHostBody(BaseModel):
    """The desktop app's browser being handed over: ``url`` and ``token``
    together, or both blank to clear it, which the app sends when its browser
    stops. A malformed body answers 422 and the error never echoes the key."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    url: str = ""
    token: SecretStr = SecretStr("")

    @field_validator("url")
    @classmethod
    def _loopback_port(cls, value: str) -> str:
        match = _BROWSER_URL.fullmatch(value)
        if value and (match is None or not 1 <= int(match["port"]) <= 65535):
            raise ValueError("url must be http://127.0.0.1:<port>")
        return value

    @field_validator("token")
    @classmethod
    def _launch_key(cls, value: SecretStr) -> SecretStr:
        secret = value.get_secret_value()
        if secret and not _BROWSER_KEY.fullmatch(secret):
            raise ValueError("token must be 43 base64url characters")
        return value

    @model_validator(mode="after")
    def _both_or_neither(self) -> Self:
        if bool(self.url) != bool(self.token.get_secret_value()):
            raise ValueError("url and token go together: both set, or both blank to clear")
        return self


@router.put("/browser", dependencies=[Depends(require(WindowProof))])
async def put_browser_host(body: BrowserHostBody) -> dict[str, bool]:
    if body.url:
        set_browser_host(LocalBrowserHost(url=body.url, token=body.token))
        # Read the organization's switch now, so a MindsHub outage at the
        # first turn keeps this answer rather than offering the browser.
        from cowork.services.browser import desktop_organization_off

        await desktop_organization_off()
    else:
        clear_browser_host()
    return {"ok": True}


#: The computer bridge's per-launch bearer key: 32 random bytes, as hex (64
#: characters) or base64url (43 to 44). Bounded both ways so a typo'd or
#: padded value is refused rather than held.
_COMPUTER_KEY = re.compile(r"[A-Za-z0-9_-]{43,128}")
#: The bridge protocol versions this server speaks (tests/fixtures/computer_contract/README.md).
COMPUTER_BRIDGE_VERSIONS = frozenset({1})


class ComputerBridgeBody(BaseModel):
    """The desktop app's computer bridge being handed over
    (tests/fixtures/computer_contract/runtime-credential.json). A malformed
    body answers 422 and the error never echoes the key. DELETE clears it."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    url: str
    key: SecretStr
    version: int
    platform: str = Field(default="", max_length=32)
    # The helper's computer (ENG-5822): "darwin" or "win32"
    # (cowork.services.computer_platform; anything else reads as darwin).
    # And what the OS said about screen recording, accessibility and the
    # microphone, as the bridge's /healthz reports them.
    permissions: dict[Annotated[str, Field(max_length=32)], bool] = Field(default_factory=dict, max_length=16)
    # An app that answers Anton's desktop tool over the bridge (/voice/anton) also sends "voice_anton": true here
    # (a key every server takes, so a newer app still registers with an older one); without it, turns keep the
    # `computer` tool.

    @field_validator("url")
    @classmethod
    def _loopback_port(cls, value: str) -> str:
        match = _BROWSER_URL.fullmatch(value)
        if match is None or not 1 <= int(match["port"]) <= 65535:
            raise ValueError("url must be http://127.0.0.1:<port>")
        return value

    @field_validator("key")
    @classmethod
    def _bearer_key(cls, value: SecretStr) -> SecretStr:
        if not _COMPUTER_KEY.fullmatch(value.get_secret_value()):
            raise ValueError("key must be 43 to 128 hex or base64url characters")
        return value

    @field_validator("version")
    @classmethod
    def _known_version(cls, value: int) -> int:
        if value not in COMPUTER_BRIDGE_VERSIONS:
            raise ValueError(f"version must be one of {sorted(COMPUTER_BRIDGE_VERSIONS)}")
        return value


def _forget_voice_computer() -> None:
    """A bridge that comes or goes changes whether voice can operate the computer."""
    from cowork.services.computer import forget_for_call

    forget_for_call()


@router.put("/computer", dependencies=[Depends(require(WindowProof))])
def put_computer_bridge(body: ComputerBridgeBody) -> dict[str, bool]:
    """Hold the bridge in memory. The desktop's main process sends it at
    startup and again whenever this server restarts. Answers only ``ok``: the
    key is never read back, and never logged.

    Refused, 409 ``no_window_proof``, by a server that holds no launch
    hand-off (one started from a terminal or by an older desktop app), where
    WindowProof checks nothing: driving the computer is more than the browser,
    so it doesn't take the bearer token alone."""
    from cowork import app_secret

    if app_secret.held_handoff() is None:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "no_window_proof",
                "message": "Computer control needs the desktop app's launch hand-off. Restart the app.",
            },
        )
    _forget_voice_computer()
    set_computer_bridge(LocalComputerBridge(
        url=body.url, key=body.key, version=body.version, platform=body.platform, permissions=body.permissions,
    ))
    return {"ok": True}


@router.delete("/computer", dependencies=[Depends(require(WindowProof))])
def delete_computer_bridge() -> dict[str, bool]:
    """Drop the held bridge: the app stopped it, so no turn may reach it."""
    _forget_voice_computer()
    clear_computer_bridge()
    return {"ok": True}
