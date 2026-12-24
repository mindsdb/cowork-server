"""The agent's ``share_artifact`` tool (ENG-5386): share an artifact from chat.

Asked "share this report with adam@mindsdb.com", the agent adds people to who
can open the artifact, the way the Share dialog does. This module holds what
both surfaces share: the tool's schema and instructions, the plan (who is
new, what access to save), the confirmation card's text and the answers the
agent reads. Each surface supplies a backend that reads the artifact's
access, tells org members from everyone else, and saves:

* web (org mode): cowork.turnqueue.share_tools, through the Share dialog's
  own save (artifact_workspace.save_artifact_access);
* desktop: cowork.harnesses.anton_harness.share_tools, through the desktop
  publish tool.

The rules:

* nothing is saved until the person picks Share on a card this server shows;
* it only ever adds people: everyone who could open the artifact still can,
  with the role they had, and each person it adds is a commenter (the save
  carries no roles, so MindsHub gives them the default);
* it never makes an artifact public, password-protected or a website, and it
  never narrows one anyone with the link can already open.
"""
from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol

from cowork.common.logger import get_logger
from cowork.models.artifact_owner_choice import AccessMode
from cowork.schemas.artifact_access import ArtifactAccessRequest, ShareNotifyRequest
from cowork.services.mindshub_people import is_email_address

logger = get_logger(__name__)

TOOL_NAME = "share_artifact"
#: At most this many people in one call; the Share dialog's own limits apply after.
MAX_PEOPLE_PER_CALL = 20

DESCRIPTION = (
    "Share one of the user's artifacts with people, or say who can open it. "
    "action='share' adds people by email (and optionally everyone in the "
    "organization) to who can open it, after the user confirms on a card; "
    "everyone who could open it before still can. action='show' says who can "
    "open it now. Pass the artifact's slug (list_artifacts shows it)."
)

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["share", "show"], "description": "Default 'share'."},
        "artifact": {"type": "string", "description": "The artifact's slug, as list_artifacts shows it."},
        "people": {
            "type": "array",
            "items": {"type": "string"},
            "maxItems": MAX_PEOPLE_PER_CALL,
            "description": "Full email addresses to add. Never guess a domain: ask, or look the address up first.",
        },
        "everyone_in_org": {
            "type": "boolean",
            "description": "Also let everyone in the user's organization open it.",
        },
        "notify": {
            "type": "boolean",
            "description": "Email the new people a link. Default true; false only when the user says not to.",
        },
    },
    "required": ["artifact"],
}

PROMPT = """\
SHARING ARTIFACTS:
- When the user asks to share an artifact (a report, dashboard, doc or page you made) with \
people, call `share_artifact`. Don't send them to the Share dialog, and don't email a copy \
instead unless they ask for a copy.
- The user confirms every share on a card the tool shows, so call the tool rather than asking \
"shall I?" in chat. If they cancel, nothing was shared: don't share it another way.
- Pass full email addresses. If you only have a name or a partial address, find the full \
address first (for example in a connected mailbox) or ask.
- It only adds people. To remove someone, make it public, or protect it with a password, tell \
the user to use the artifact's Share dialog.
- To answer "who can see this?", call it with action='show'. Anyone who can open the artifact \
in Cowork may ask; only its owner can share it.
- Scheduled tasks are also managed from chat, with their own tools, when those tools are \
available: use them rather than sending the user to the Scheduled Tasks page."""

CONFIRM_OPTIONS: tuple[tuple[str, str, str], ...] = (
    ("confirm", "Share", "Share it with these people"),
    ("cancel", "Cancel", "Don't share it"),
)

NOT_CONFIRMED = {
    "cancelled": (
        "The user didn't confirm, so nothing was shared. Don't share it another way. "
        "Ask what they'd like instead."
    ),
    "timeout": "The user didn't answer the confirmation in time, so nothing was shared.",
    "unavailable": (
        "Confirmation isn't available in this conversation, so nothing was shared. "
        "Tell the user to share it from the artifact's Share dialog."
    ),
    "error": "The confirmation card failed, so nothing was shared.",
}

#: Shows the card with this prompt; returns "confirmed", "cancelled", "timeout", "unavailable" or "error".
AskCard = Callable[[str], Awaitable[str]]


class ShareRefused(Exception):
    """A refusal to pass on to the agent as it is: nothing was shared."""


@dataclass
class CurrentAccess:
    """Who can open the artifact now. ``mode`` None: not published yet."""

    title: str
    mode: AccessMode | None
    url: str = ""
    emails: list[str] = field(default_factory=list)
    user_ids: list[str] = field(default_factory=list)
    team_ids: list[str] = field(default_factory=list)
    org_allowed: bool = False


@dataclass
class SharePlan:
    access: ArtifactAccessRequest
    #: New org members, by address, with their user ids.
    members: dict[str, str]
    #: New people outside the organization, by address.
    outside: list[str]
    #: Whether the whole organization is newly added.
    org_added: bool
    notify: bool


class ShareBackend(Protocol):
    #: MindsHub mode: people in the organization are named by user id.
    org_mode: bool
    #: Desktop publishes can't email people yet.
    can_notify: bool

    async def current(self, artifact: str) -> CurrentAccess:
        """Who can open it, read as its owner; ShareRefused for anyone else."""
        ...

    async def audience(self, artifact: str) -> CurrentAccess:
        """Who can open it, for anyone who may preview it ("who can see this?")."""
        ...

    async def members(self, emails: list[str]) -> dict[str, str]:
        """The addresses among ``emails`` that belong to org members, with their
        user ids. ShareRefused when that can't be asked."""
        ...

    async def names(self, user_ids: list[str]) -> list[str]: ...

    async def save(self, artifact: str, current: CurrentAccess, plan: SharePlan) -> Any:
        """Save ``plan.access``; returns what the agent reads. ShareRefused on a refusal."""
        ...


def _clean_people(raw: Any) -> tuple[list[str], list[str]]:
    """(valid addresses, lowercased and deduplicated in order; the invalid ones)."""
    if raw is None:
        return [], []
    if not isinstance(raw, list):
        return [], [str(raw)]
    valid: list[str] = []
    invalid: list[str] = []
    for item in raw:
        address = item.strip().lower() if isinstance(item, str) else ""
        if address and is_email_address(address):
            if address not in valid:
                valid.append(address)
        else:
            invalid.append(str(item))
    return valid, invalid


def _listed(items: Iterable[str]) -> str:
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def plan_share(
    current: CurrentAccess,
    people: list[str],
    members: dict[str, str],
    *,
    everyone_in_org: bool,
    notify: bool,
    org_mode: bool,
    own_email: str = "",
    own_user_id: str = "",
) -> SharePlan | str:
    """What to save to add ``people`` (and the organization) to ``current``,
    or the answer to give when there is nothing to save."""
    if current.mode in (AccessMode.PUBLIC, AccessMode.WEBSITE):
        link = f" ({current.url})" if current.url else " (its link is on the artifact card)"
        return (
            f"Nothing changed: “{current.title}” is already open to anyone with its link{link}. "
            "Give the user the link to send. Making it private again is done in its Share dialog."
        )
    if current.mode is AccessMode.PASSWORD:
        return (
            f"Nothing changed: “{current.title}” is protected by a password. Sharing it with "
            "specific people instead is done in its Share dialog; tell the user."
        )
    own_email = own_email.strip().lower()
    own_user_id = own_user_id.strip().lower()
    have_users = {u.lower() for u in current.user_ids}
    have_emails = {e.lower() for e in current.emails}
    new_members: dict[str, str] = {}
    outside: list[str] = []
    for address in people:
        if address == own_email:
            continue
        user_id = members.get(address) if org_mode else None
        if user_id:
            if user_id.lower() != own_user_id and user_id.lower() not in have_users:
                new_members[address] = user_id
        elif address not in have_emails:
            outside.append(address)
    org_added = everyone_in_org and not current.org_allowed
    if not new_members and not outside and not org_added:
        return f"Nothing changed: everyone named can already open “{current.title}”."
    notify_request = None
    if notify and (new_members or outside):
        notify_request = ShareNotifyRequest(
            user_ids=list(new_members.values()) if org_mode else [],
            emails=outside,
        )
    access = ArtifactAccessRequest(
        mode=AccessMode.RESTRICTED,
        allowed_emails=[*current.emails, *outside],
        org_allowed=current.org_allowed or everyone_in_org,
        owner_only=False,
        # Teams are left out: in MindsHub mode a field left out keeps what the rule holds.
        allowed_user_ids=[*current.user_ids, *new_members.values()] if org_mode else None,
        notify=notify_request,
    )
    return SharePlan(access=access, members=new_members, outside=outside, org_added=org_added,
                     notify=notify_request is not None)


def card_prompt(current: CurrentAccess, plan: SharePlan, *, can_notify: bool, org_mode: bool) -> str:
    who: list[str] = list(plan.members)
    # Only MindsHub mode tells members apart; on desktop everyone is an address.
    who += [f"{address} (outside your organization)" if org_mode else address for address in plan.outside]
    if plan.org_added:
        who.append("everyone in your organization")
    verb = "Share" if current.mode is not None else "Publish and share"
    lines = [f"{verb} “{current.title}” with {_listed(who)}?"]
    if plan.notify:
        lines.append("They'll get an email with the link.")
    elif (plan.members or plan.outside) and not can_notify:
        lines.append("Nobody is emailed from here: send them the link, or have me email it.")
    lines.append("Everyone who can open it now still can.")
    return "\n".join(lines)


def describe(current: CurrentAccess, people: list[str]) -> str:
    """Who can open the artifact, for action='show'."""
    if current.mode is None:
        return f"“{current.title}” isn't shared yet: only its owner can open it."
    link = f" Link: {current.url}" if current.url else ""
    if current.mode is AccessMode.PUBLIC:
        return f"“{current.title}” is open to anyone with its link.{link}"
    if current.mode is AccessMode.WEBSITE:
        return f"“{current.title}” is a public website.{link}"
    if current.mode is AccessMode.PASSWORD:
        return f"“{current.title}” opens for anyone with its password.{link}"
    who = list(people) + list(current.emails)
    if current.team_ids:
        who.append(f"{len(current.team_ids)} team{'s' if len(current.team_ids) != 1 else ''}")
    if current.org_allowed:
        who.append("everyone in the organization")
    if not who:
        return f"“{current.title}” is published, and only its owner can open it.{link}"
    return f"“{current.title}” can be opened by its owner and {_listed(who)}.{link}"


async def run_share_tool(tc_input: dict, backend: ShareBackend, ask: AskCard,
                         *, own_email: str = "", own_user_id: str = "") -> Any:
    """One call of the tool. Never raises: every outcome is an answer."""
    try:
        return await _run(tc_input, backend, ask, own_email=own_email, own_user_id=own_user_id)
    except ShareRefused as exc:
        return f"Nothing was shared: {exc}"
    except Exception:
        logger.exception("share_artifact failed")
        return "Nothing was shared: something went wrong. Tell the user to try the artifact's Share dialog."


async def _run(tc_input: dict, backend: ShareBackend, ask: AskCard, *, own_email: str, own_user_id: str) -> Any:
    tc_input = tc_input if isinstance(tc_input, dict) else {}
    artifact = tc_input.get("artifact")
    if not isinstance(artifact, str) or not artifact.strip():
        return "Pass the artifact's slug as `artifact` (list_artifacts shows it)."
    artifact = artifact.strip()
    action = tc_input.get("action") or "share"
    if action not in ("share", "show"):
        return "`action` is 'share' or 'show'."
    if action == "show":
        seen = await backend.audience(artifact)
        names = await backend.names(seen.user_ids) if seen.user_ids else []
        return describe(seen, names)
    current = await backend.current(artifact)
    people, invalid = _clean_people(tc_input.get("people"))
    if invalid:
        return (
            f"These aren't full email addresses: {_listed(invalid)}. Find the full addresses or ask "
            "the user, then call again. Nothing was shared."
        )
    if len(people) > MAX_PEOPLE_PER_CALL:
        return f"At most {MAX_PEOPLE_PER_CALL} people per call. Nothing was shared."
    everyone = tc_input.get("everyone_in_org") is True
    if not people and not everyone:
        return "Name the people to add in `people`, or set `everyone_in_org`. Nothing was shared."
    notify = tc_input.get("notify") is not False and backend.can_notify
    members = await backend.members(people) if backend.org_mode and people else {}
    plan = plan_share(
        current, people, members, everyone_in_org=everyone, notify=notify,
        org_mode=backend.org_mode, own_email=own_email, own_user_id=own_user_id,
    )
    if isinstance(plan, str):
        return plan
    answer = await ask(card_prompt(current, plan, can_notify=backend.can_notify, org_mode=backend.org_mode))
    if answer != "confirmed":
        return NOT_CONFIRMED.get(answer, NOT_CONFIRMED["error"])
    return await backend.save(artifact, current, plan)


def shared_answer(current: CurrentAccess, plan: SharePlan, url: str, *, can_notify: bool = True) -> str:
    """What the agent reads after a save."""
    who = [*plan.members, *plan.outside]
    if plan.org_added:
        who.append("everyone in the organization")
    if plan.notify:
        told = " They were emailed the link."
    elif can_notify:
        told = " Nobody was emailed, as the user asked."
    else:
        # Desktop: MindsHub emails people only for an organization's share.
        told = (
            " Nobody was emailed: this app can't email them from here. Give the user the link, and if "
            "a mail app is connected, offer to email it to them."
        )
    link = f" Link: {url}" if url else ""
    return f"Shared “{current.title}” with {_listed(who)}.{told}{link}"


__all__ = [
    "AskCard", "CONFIRM_OPTIONS", "CurrentAccess", "DESCRIPTION", "MAX_PEOPLE_PER_CALL", "NOT_CONFIRMED",
    "PROMPT", "SCHEMA", "ShareBackend", "SharePlan", "ShareRefused", "TOOL_NAME", "card_prompt", "describe",
    "plan_share", "run_share_tool", "shared_answer",
]
