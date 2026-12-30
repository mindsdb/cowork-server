"""The caller's MindsHub teams and skill-sharing permissions, read as them.

Two reads of MindsHub for sharing in MindsHub mode: ``GET /v1/me/teams/``
for the teams the caller belongs to, and ``GET /v1/entitlements/me/`` for
``permissions[]``, where it reports ``skills.share_org``,
``skills.write_org`` and ``artifacts.share_org``. The same entitlements read
carries the ``browser`` block, which says whether the caller may use the
browser on the web (cowork.services.browser.browser_entitlement). A
third, ``GET /v1/organizations/current/teams/``, lists every team of the
caller's organization, uncached, for the check an artifact save makes before
it publishes when an admin adds a team they aren't in (org_team_ids). An
artifact save that adds a team reads the caller's teams past the cache too
(read_mindshub_teams_now), so a team deleted within the cache's TTL is
refused before anything is published.

Same rules as every MindsHub read (cowork.services.mindshub_client): the
bearer is the caller's own, the host is the operator's, and the cache is
keyed per credential per caller. How MindsHub answered decides what a read
returns, never an exception, and callers fail closed on what isn't known:

- MindsHub couldn't be asked (no answer, a 5xx, a body that isn't the list):
  ``reachable`` false. An unreachable team listing grants no team skill, and
  unreachable permissions grant no capability; a change that rests on them is
  a 503.
- MindsHub refused (a 4xx other than 429): it answered that the caller has
  none, so the read is ``reachable`` with no teams or no permissions.
- MindsHub throttled the caller (a 429): the last answer it gave for this
  caller is served again, for at most _MAX_THROTTLED_AGE_S after MindsHub gave
  it, and the throttle is logged. With no such answer the read is
  ``reachable`` false, as for an outage. The read an artifact save makes
  past the cache (read_mindshub_teams_now) logs the throttle too, and raises
  MindsHubRefused (429) rather than serve an earlier answer.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from enum import StrEnum
from typing import Any, NamedTuple, TypeVar

from pydantic import BaseModel, Field, ValidationError

from cowork.services.browser_contract import BROWSER_ENTITLEMENT_KEY, BrowserEntitlement
from cowork.services.mindshub_client import (
    ENTITLEMENTS_PATH,
    MINDSHUB_TTL_OK_S,
    CallerCacheKey,
    CallerTtlCache,
    MindsHubAnswer,
    MindsHubRefused,
    MindsHubReply,
    canonical_uuid,
    get_mindshub_reply,
)
from cowork.services.sharing_contract import ORG_TEAMS_PATH, TEAMS_PATH

logger = logging.getLogger(__name__)

# How long after MindsHub last answered its answer is served while MindsHub
# throttles the caller. Bounded, so a caller who keeps MindsHub's throttle
# full can't keep a team or permission MindsHub has since taken away: that
# lasts at most this long, against MINDSHUB_TTL_OK_S when MindsHub answers.
_MAX_THROTTLED_AGE_S = 2 * MINDSHUB_TTL_OK_S


class MindsHubTeam(BaseModel):
    """One team, as MindsHub puts it on the wire. ``id`` is the team's UUID
    in its canonical lowercase form."""

    id: str
    display_name: str = ""
    is_default: bool = False


class MindsHubTeamListing(BaseModel):
    """The caller's teams. ``reachable`` false means MindsHub could not be
    asked, which is not the same as belonging to no team."""

    teams: list[MindsHubTeam] = Field(default_factory=list)
    reachable: bool = False

    @property
    def team_ids(self) -> frozenset[str]:
        return frozenset(team.id for team in self.teams)

    @property
    def default_team_id(self) -> str:
        """The org's default team, whose members are everyone in the organization:
        sharing with it is sharing with everyone. Empty when MindsHub named
        none."""
        return next((team.id for team in self.teams if team.is_default), "")


# entitlements/me's ``zdr_mode`` when ZDR is off; auth builds without the field mean off.
ZDR_OFF = "off"


class ZdrState(StrEnum):
    """Whether ZDR is on, off, or couldn't be read (which callers treat as on)."""

    OFF = "off"
    ON = "on"
    UNKNOWN = "unknown"


class MindsHubPermissions(BaseModel):
    """The caller's resolved permissions in the active organization.

    ``browser`` is the same answer's browser block. None when MindsHub couldn't
    be asked, and when it answered without a valid block, which a reader
    treats as unknown rather than as a refusal. A read MindsHub refused holds
    a block that grants nothing, like the empty ``permissions``.
    """

    permissions: frozenset[str] = frozenset()
    reachable: bool = False
    browser: BrowserEntitlement | None = None
    #: MindsHub refused the credential itself (401): the caller signs in again,
    #: which says nothing about their browser access.
    signed_out: bool = False
    #: The organization's ZDR mode (``off``, ``standard``, ``strict``); None when unknown.
    zdr_mode: str | None = None
    #: The organization the answer is for, from the browser block: the active
    #: organization for a Keycloak token, the key's own organization for an API
    #: key. None when the answer carried none.
    organization_id: str | None = None

    def is_outage_answer(self) -> bool:
        """Auth's own answer when it couldn't read membership: no permissions
        and no browser block. Kept only as long as a failure."""
        return self.reachable and self.browser is None and not self.permissions

    @property
    def zdr_state(self) -> ZdrState:
        """The ZDR mode as read; no mode, or auth's outage answer, is unknown."""
        if self.zdr_mode is None or self.is_outage_answer():
            return ZdrState.UNKNOWN
        return ZdrState.OFF if self.zdr_mode == ZDR_OFF else ZdrState.ON

    @property
    def zdr_on(self) -> bool:
        """Whether ZDR is on; an unknown mode, or auth's outage answer, counts as on."""
        return self.zdr_state is not ZdrState.OFF


def _refused_permissions(status_code: int | None) -> MindsHubPermissions:
    """What a refused entitlements read grants: nothing, the browser included."""
    return MindsHubPermissions(
        reachable=True, browser=BrowserEntitlement.for_caller(permitted=False, daily_bytes=0),
        signed_out=status_code == 401,
    )


class TeamsAndPermissions(NamedTuple):
    """The caller's teams and permissions (fetch_teams_and_permissions)."""

    teams: MindsHubTeamListing
    permissions: MindsHubPermissions


# Each kept as long as a throttled read may serve it.
_teams_cache: CallerTtlCache[MindsHubTeamListing] = CallerTtlCache(keep_s=_MAX_THROTTLED_AGE_S)
_permissions_cache: CallerTtlCache[MindsHubPermissions] = CallerTtlCache(keep_s=_MAX_THROTTLED_AGE_S)

_Read = TypeVar("_Read", MindsHubTeamListing, MindsHubPermissions)

# Each organization's last known ZDR answer and when it was read, for a push that has no credential to ask with.
_org_zdr_seen: dict[str, tuple[ZdrState, float]] = {}


def recent_org_zdr_state(org_id: str, *, max_age_s: float) -> ZdrState:
    """The org's last ON/OFF answer read in this process within ``max_age_s``, else UNKNOWN."""
    seen = _org_zdr_seen.get(org_id) if org_id else None
    if seen is None or time.monotonic() - seen[1] > max_age_s:
        return ZdrState.UNKNOWN
    return seen[0]


def _parse_teams(payload: Any) -> MindsHubTeamListing:
    """``{"results": [...]}`` or a bare list; a row with no id, or one whose
    id isn't a UUID, is dropped."""
    if payload is None:
        return MindsHubTeamListing()
    rows = payload.get("results") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        return MindsHubTeamListing()
    teams: list[MindsHubTeam] = []
    for row in rows:
        team_id = canonical_uuid(row.get("id")) if isinstance(row, dict) and row.get("id") else None
        if team_id is None:
            continue
        try:
            teams.append(MindsHubTeam.model_validate({**row, "id": team_id}))
        except Exception as exc:
            logger.debug("dropping an unreadable team row: %s", exc)
    return MindsHubTeamListing(teams=teams, reachable=True)


def _parse_permissions(payload: Any) -> MindsHubPermissions:
    if not isinstance(payload, dict) or not isinstance(payload.get("permissions"), list):
        return MindsHubPermissions()
    try:
        browser = BrowserEntitlement.model_validate(payload.get(BROWSER_ENTITLEMENT_KEY))
    except ValidationError:
        browser = None
    zdr_mode = payload.get("zdr_mode", ZDR_OFF)
    block = payload.get(BROWSER_ENTITLEMENT_KEY)
    organization_id = block.get("organization_id") if isinstance(block, dict) else None
    return MindsHubPermissions(
        permissions=frozenset(str(p) for p in payload["permissions"] if isinstance(p, str)),
        reachable=True,
        browser=browser,
        zdr_mode=zdr_mode if isinstance(zdr_mode, str) else None,
        organization_id=organization_id if isinstance(organization_id, str) and organization_id else None,
    )


async def _cached_read(
    cache: CallerTtlCache[_Read],
    *,
    path: str,
    bearer_token: str,
    org_id: str,
    user_id: str,
    parse: Callable[[Any], _Read],
    unknown: Callable[[], _Read],
    none_granted: Callable[[int | None], _Read],
    failed: Callable[[_Read], bool] = lambda _value: False,
) -> _Read:
    """``path`` read for this caller through ``cache``, by how MindsHub
    answered (the module docstring). ``parse`` reads an answer; ``unknown``
    is what couldn't be asked; ``none_granted`` is MindsHub's refusal, given
    its status, and kept only the short TTL, since a credential that expired
    a moment ago is refused too; ``failed`` says which parsed answers report
    a failure, kept as briefly."""
    key = CallerCacheKey.for_caller(org_id=org_id, user_id=user_id, bearer_token=bearer_token)
    fresh = cache.fresh(key)
    if fresh is not None:
        return fresh
    reply = await get_mindshub_reply(path, bearer_token)
    if reply.answer is not MindsHubAnswer.THROTTLED:
        return _cache_answer(cache, key, reply, parse=parse, unknown=unknown, none_granted=none_granted, failed=failed)
    last_known = cache.answered_within(key, max_age_s=_MAX_THROTTLED_AGE_S)
    _log_throttled(
        path,
        outcome="served_last_known" if last_known is not None else "unknown",
        user_id=user_id,
        org_id=org_id,
    )
    if last_known is not None:
        cache.serve_again(key)
        return last_known
    value = unknown()
    cache.put(key, value)
    return value


def _log_throttled(path: str, *, outcome: str, user_id: str, org_id: str) -> None:
    """The one log line for a read of ``path`` MindsHub throttled, with what
    the read did about it (``outcome``)."""
    logger.warning(
        "MindsHub throttled a read made for the caller",
        extra={
            "event": "mindshub_throttled",
            "route": path,
            "outcome": outcome,
            "user_id": user_id or None,
            "organization_id": org_id or None,
        },
    )


def _cache_answer(
    cache: CallerTtlCache[_Read],
    key: CallerCacheKey,
    reply: MindsHubReply,
    *,
    parse: Callable[[Any], _Read],
    unknown: Callable[[], _Read],
    none_granted: Callable[[int | None], _Read],
    failed: Callable[[_Read], bool] = lambda _value: False,
) -> _Read:
    """What ``reply``, any answer but a throttle, says for the caller,
    cached under ``key``: a refusal, or an answer that reports a failure,
    for the short TTL only."""
    if reply.answer is MindsHubAnswer.REFUSED:
        value, ttl_s = none_granted(reply.status_code), cache.ttl_fail_s
    elif reply.answer is MindsHubAnswer.OK:
        value = parse(reply.payload)
        ttl_s = cache.ttl_fail_s if failed(value) else None
    else:
        value, ttl_s = unknown(), None
    cache.put(key, value, ttl_s=ttl_s)
    return value


async def fetch_mindshub_teams(*, bearer_token: str, org_id: str, user_id: str) -> MindsHubTeamListing:
    """The teams this caller belongs to in their active organization."""
    if not bearer_token:
        return MindsHubTeamListing()
    return await _cached_read(
        _teams_cache, path=TEAMS_PATH, bearer_token=bearer_token, org_id=org_id, user_id=user_id,
        parse=_parse_teams, unknown=MindsHubTeamListing,
        none_granted=lambda _status: MindsHubTeamListing(reachable=True),
    )


async def read_mindshub_teams_now(*, bearer_token: str, org_id: str, user_id: str) -> MindsHubTeamListing:
    """The teams this caller belongs to, read from MindsHub now rather than
    from the cache, for a check that must see a team deleted a moment ago:
    an artifact save that adds a team. MindsHub's answer reads, and is
    cached, as fetch_mindshub_teams reads and caches it. A throttle is
    MindsHubRefused (429): the answer from before it is the one this read
    must not use."""
    if not bearer_token:
        return MindsHubTeamListing()
    reply = await get_mindshub_reply(TEAMS_PATH, bearer_token)
    if reply.answer is MindsHubAnswer.THROTTLED:
        _log_throttled(TEAMS_PATH, outcome="refused", user_id=user_id, org_id=org_id)
        raise MindsHubRefused(mindshub_status=reply.status_code)
    key = CallerCacheKey.for_caller(org_id=org_id, user_id=user_id, bearer_token=bearer_token)
    return _cache_answer(
        _teams_cache, key, reply, parse=_parse_teams, unknown=MindsHubTeamListing,
        none_granted=lambda _status: MindsHubTeamListing(reachable=True),
    )


async def fetch_mindshub_permissions(*, bearer_token: str, org_id: str, user_id: str) -> MindsHubPermissions:
    """The caller's ``permissions[]`` from their entitlements."""
    if not bearer_token:
        return MindsHubPermissions()
    permissions = await _cached_read(
        _permissions_cache, path=ENTITLEMENTS_PATH, bearer_token=bearer_token, org_id=org_id,
        user_id=user_id, parse=_parse_permissions, unknown=MindsHubPermissions,
        none_granted=_refused_permissions, failed=MindsHubPermissions.is_outage_answer,
    )
    # Only an answer for this org: a bearer for another org must not set its fallback.
    if org_id and permissions.organization_id == org_id and permissions.zdr_state is not ZdrState.UNKNOWN:
        _org_zdr_seen[org_id] = (permissions.zdr_state, time.monotonic())
    return permissions


async def fetch_teams_and_permissions(
    *, bearer_token: str, org_id: str, user_id: str
) -> TeamsAndPermissions:
    """Both reads at once; each fails closed on its own."""
    teams, permissions = await asyncio.gather(
        fetch_mindshub_teams(bearer_token=bearer_token, org_id=org_id, user_id=user_id),
        fetch_mindshub_permissions(bearer_token=bearer_token, org_id=org_id, user_id=user_id),
    )
    return TeamsAndPermissions(teams=teams, permissions=permissions)


async def org_team_ids(*, bearer_token: str) -> frozenset[str] | None:
    """Every team of the caller's active organization, read now, or None when
    MindsHub couldn't be asked; MindsHubRefused when it refused. Uncached:
    the check it serves must see a team deleted a moment ago."""
    if not bearer_token:
        return None
    reply = await get_mindshub_reply(ORG_TEAMS_PATH, bearer_token)
    if reply.answer in (MindsHubAnswer.REFUSED, MindsHubAnswer.THROTTLED):
        raise MindsHubRefused(mindshub_status=reply.status_code)
    if reply.answer is not MindsHubAnswer.OK:
        return None
    listing = _parse_teams(reply.payload)
    return listing.team_ids if listing.reachable else None


def reset_caches_for_tests() -> None:
    _teams_cache.clear()
    _permissions_cache.clear()
    _org_zdr_seen.clear()
