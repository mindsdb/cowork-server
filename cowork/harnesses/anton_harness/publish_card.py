"""The card a Factory Anton turn shows before a publish someone else could open, and before an edit to a doc that is
already shared, which publishes the doc's page again by itself.

The card says what cowork.services.publish worked out under the page's publish lock (PublishAsk), never what the agent
passed to its tool. The agent chose the artifact's name and can write its files, so every value sits in a code span or
a fence (factory_cards).
"""

from __future__ import annotations

from typing import Any

from cowork.harnesses.anton_harness.confirm_card import Decision
from cowork.harnesses.anton_harness.factory_cards import MAX_TEXT_CHARS, as_json, ask_card, code_span, fence
from cowork.models.artifact_owner_choice import AccessMode
from cowork.services.artifact_access import ArtifactRule
from cowork.services.publish_approval import PublishAsk

#: The most of a name, a file or an address the card shows.
_MAX_NAME_CHARS = 300

_OPENS_FOR = {
    AccessMode.PUBLIC: "anyone with the link",
    AccessMode.PASSWORD: "anyone with the link and its password",
    AccessMode.WEBSITE: "anyone, as a public website",
}


def _shown(*, text: str) -> str:
    escaped = as_json(value=text)[1:-1]
    return code_span(text=escaped if len(escaped) <= _MAX_NAME_CHARS else f"{escaped[:_MAX_NAME_CHARS]}…")


def _listed(*, values: list[str]) -> str:
    """``values`` one to a line, then how many of them the card has no room for."""
    shown: list[str] = []
    for value in values:
        line = as_json(value=value)[1:-1]
        if len(fence(text="\n".join([*shown, line]))) > MAX_TEXT_CHARS:
            break
        shown.append(line)
    parts = [fence(text="\n".join(shown))] if shown else []
    if len(shown) < len(values):
        parts.append(f"Not listed here: {len(values) - len(shown):,}{' more' if shown else ''}.")
    return "\n\n".join(parts)


def _counted(*, count: int, one: str, many: str) -> str:
    return f"{count:,} {one if count == 1 else many}"


def _people(*, audience: ArtifactRule) -> list[str]:
    """Everyone a restricted page is shared with, its owner first."""
    people = ["you"]
    if audience.org_allowed:
        people.append("everyone in your organization")
    if audience.allowed_team_ids:
        teams = _counted(count=len(audience.allowed_team_ids), one="team", many="teams")
        people.append(f"{teams} in your organization")
    if audience.allowed_user_ids:
        members = _counted(count=len(audience.allowed_user_ids), one="member", many="members")
        people.append(f"{members} of your organization")
    if audience.allowed_emails:
        people.append(_counted(count=len(audience.allowed_emails), one="person", many="people") + " by email")
    return people


def _who(*, ask: PublishAsk) -> str:
    """Who can open the page, as a phrase."""
    if ask.audience is None:
        return _OPENS_FOR[ask.mode]
    *others, last = _people(audience=ask.audience)
    return f"{', '.join(others)} and {last}" if others else f"only {last}"


def _access(*, ask: PublishAsk) -> list[str]:
    parts = [f"Who can open it: {_who(ask=ask)}."]
    if ask.audience is not None and ask.audience.allowed_emails:
        parts.append(_listed(values=ask.audience.allowed_emails))
    if ask.shared_account:
        parts.append(
            "It goes out through this server's shared publishing account, so whoever manages that account can open it."
        )
    return parts


def _link(*, ask: PublishAsk) -> str:
    if ask.report_id is None:
        return "It gets a new link."
    if ask.replaces is None:
        return "It replaces an earlier page, and this app has no record of that page's address."
    return f"It replaces the page at {_shown(text=ask.replaces)}."


def _publish_prompt(*, ask: PublishAsk) -> str:
    parts = [f"Publish {_shown(text=ask.title)} (file {_shown(text=ask.page)})?", *_access(ask=ask), _link(ask=ask)]
    if ask.connections:
        parts += [
            "It uploads the credentials of these connections to MindsHub:",
            _listed(values=[connection.label for connection in ask.connections]),
        ]
    parts.append("This card doesn't show the page's contents or any password.")
    return "\n\n".join(parts)


def _edit_prompt(*, title: str, ask: PublishAsk | None) -> str:
    parts = [
        f"Edit the shared doc {_shown(text=title)}?",
        "Its shared page changes a few seconds after the edit.",
    ]
    parts += _access(ask=ask) if ask is not None else ["This app can't tell who can open it right now."]
    if ask is not None and ask.replaces is not None:
        parts.append(f"The page is at {_shown(text=ask.replaces)}.")
    parts.append("This card doesn't show the edit, the doc's contents or any password.")
    return "\n\n".join(parts)


async def ask_to_publish(session: Any, ask: PublishAsk) -> Decision:
    """Ask the person to allow the publish ``ask`` describes."""
    return await ask_card(
        session=session, prompt=_publish_prompt(ask=ask),
        summary=f"Publish {_summary_name(text=ask.title)} for {_who(ask=ask)}",
        approve_detail="Publish it once", cancel_detail="Publish nothing", log_label="Factory publish",
    )


async def ask_to_edit_shared_doc(session: Any, title: str, ask: PublishAsk | None) -> Decision:
    """Ask the person to allow an edit of the shared doc ``title``. ``ask`` is the publish that follows it, or None
    when that can't be worked out."""
    shared_with = f", open to {_who(ask=ask)}" if ask is not None else ""
    return await ask_card(
        session=session, prompt=_edit_prompt(title=title, ask=ask),
        summary=f"Edit the shared doc {_summary_name(text=title)}{shared_with}",
        approve_detail="Make this edit and update the shared page", cancel_detail="Leave the doc as it is",
        log_label="Factory shared doc edit",
    )


def _summary_name(*, text: str) -> str:
    """The name in quotes on one line. The summary is plain text."""
    quoted = as_json(value=text)
    return quoted if len(quoted) <= _MAX_NAME_CHARS else f'{quoted[:_MAX_NAME_CHARS]}…"'
