"""What a turn's user reads about artifacts a commit did not save.

The model reads a refusal in its tool's result in the middle of a turn. A
refusal it never saw (a scheduled turn, a host tool that did not answer, a
commit that failed at the turn's end) is added to the reply as these lines.
"""
from __future__ import annotations

import logging
from collections.abc import Collection, Iterable, Mapping

from cowork.services.artifact_commit import SlugCommit
from cowork.services.mindshub_people import org_members_by_ids

logger = logging.getLogger(__name__)

ANOTHER_MEMBER = "another member"
_SKIPPED_SHOWN = 10


async def owner_names(*, bearer_token: str, owner_ids: Collection[str]) -> dict[str, str]:
    """Each owner's name from the organization's member directory, asked with
    the turn user's own token; ANOTHER_MEMBER for an owner it does not name
    or when it can't be asked."""
    wanted = {str(owner) for owner in owner_ids if owner}
    if not wanted:
        return {}
    try:
        members = await org_members_by_ids(bearer_token=bearer_token, ids=wanted)
    except Exception:
        logger.warning("could not read artifact owners' names; the reply says another member", exc_info=True)
        members = None
    found = {member.id.lower(): member.name or member.email or ANOTHER_MEMBER for member in members or ()}
    return {owner: found.get(owner.lower(), ANOTHER_MEMBER) for owner in wanted}


def _line(result: SlugCommit, names: Mapping[str, str]) -> str | None:
    name = result.display_name
    if result.status == "failed":
        return f"Not saved yet: '{name}' could not be saved. Saving is retried automatically."
    if result.status != "refused":
        return None
    if result.reason == "not_owner":
        owner = names.get(result.owner_id or "", ANOTHER_MEMBER)
        return f"Not saved: '{name}' belongs to {owner}. Nothing in it was changed."
    if result.reason == "no_owner":
        return f"Not saved: '{name}' has no owner, so it can't be changed here."
    if result.reason == "deleted":
        return f"Not saved: '{name}' was deleted while this turn was running."
    return f"Not saved: '{name}' could not be saved ({result.detail or result.reason})."


def _skipped_line(result: SlugCommit) -> str | None:
    if not result.skipped or result.status not in ("saved", "unchanged"):
        return None
    shown = ", ".join(result.skipped[:_SKIPPED_SHOWN])
    rest = len(result.skipped) - _SKIPPED_SHOWN
    if rest > 0:
        shown += f" and {rest} more"
    return f"Not saved in '{result.display_name}': {shown} (links and special files are not saved)."


def not_saved_lines(results: Iterable[SlugCommit], names: Mapping[str, str]) -> list[str]:
    lines: list[str] = []
    for result in results:
        if result.silent:
            continue
        for line in (_line(result, names), _skipped_line(result)):
            if line:
                lines.append(line)
    return lines
