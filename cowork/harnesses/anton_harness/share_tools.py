"""The ``share_artifact`` tool of an in-process turn (desktop) (ENG-5386).

The plan, the card's text and the answers are cowork.services.agent_share's.
The current access is the one the publish tool keeps on re-publish
(`.published.json`), and the save is the publish tool itself
(tools._cowork_publish_or_preview) with that access plus the new people, so
every refusal a publish can meet is answered as the publish tool answers it.
Desktop has no organization directory: everyone is added by address. Nobody
is emailed (MindsHub emails people only for an organization's share), so the
answer tells the agent to offer to send the link from a connected mail app.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any

from cowork.common.logger import get_logger
from cowork.services import agent_share
from cowork.services.agent_share import CurrentAccess, SharePlan, ShareRefused

logger = get_logger(__name__)


def _title(file_path: Path, fallback: str) -> str:
    folder = file_path if file_path.is_dir() else file_path.parent
    try:
        meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return fallback
    title = meta.get("title") or meta.get("name") if isinstance(meta, dict) else None
    return str(title) if isinstance(title, str) and title.strip() else fallback


class DesktopShareBackend:
    org_mode = False
    can_notify = False

    def __init__(self, session: Any):
        self.session = session

    def _path(self, artifact: str) -> Path:
        from .tools import _resolve_publish_path

        found = _resolve_publish_path(self.session, artifact)
        if found is None:
            raise ShareRefused(f"no artifact {artifact!r}. Use the slug list_artifacts shows.")
        return Path(found)

    async def current(self, artifact: str) -> CurrentAccess:
        from pydantic import ValidationError

        from .tools import _access_from_state, _published_owner_state, _published_state, _turn_adopted_rows

        path = self._path(artifact)
        adopted = await _turn_adopted_rows()
        title = await asyncio.to_thread(_title, path, artifact)
        entry = await asyncio.to_thread(_published_owner_state, str(path), adopted)
        if not entry.get("report_id") or entry.get("published", True) is False:
            return CurrentAccess(title=title, mode=None)
        try:
            access = _access_from_state(entry)
        except ValidationError as exc:
            # The entry is a file the agent can write; sharing on top of it
            # could change who sees the artifact.
            raise ShareRefused(
                "the access saved with this artifact can't be read. Tell the user to share it from its Share dialog."
            ) from exc
        state = await asyncio.to_thread(_published_state, str(path), adopted)
        return CurrentAccess(
            title=title, mode=access.mode, url=str(state.get("url") or ""),
            emails=list(access.allowed_emails or []), org_allowed=bool(access.org_allowed),
        )

    async def audience(self, artifact: str) -> CurrentAccess:
        # One person behind the desktop: the owner reads what the owner reads.
        return await self.current(artifact)

    async def members(self, emails: list[str]) -> dict[str, str]:
        return {}

    async def names(self, user_ids: list[str]) -> list[str]:
        return []

    async def save(self, artifact: str, current: CurrentAccess, plan: SharePlan) -> Any:
        from .tools import _cowork_publish_or_preview, _published_state, _turn_adopted_rows

        path = self._path(artifact)
        # Read before the publish: a failed read after it would answer that
        # nothing was shared, with the page already live.
        adopted = await _turn_adopted_rows()
        outcome = await _cowork_publish_or_preview(self.session, {
            "file_path": str(path),
            "title": current.title,
            "action": "publish",
            "access_mode": "restricted",
            "emails": list(plan.access.allowed_emails or []),
            "org_allowed": bool(plan.access.org_allowed),
            "owner_only": False,
        })
        # A string is one of the publish tool's refusals; a failed outcome says why.
        if isinstance(outcome, str) or getattr(outcome, "ok", True) is False:
            return outcome
        state = await asyncio.to_thread(_published_state, str(path), adopted)
        url = str(state.get("url") or "")
        return agent_share.shared_answer(current, plan, url, can_notify=False)


async def _confirm(session: Any, prompt: str) -> str:
    """The card, as the scheduled-task tools ask theirs."""
    from anton.core.interaction.elicit import AskOption, AskRequest, elicit

    request = AskRequest(
        prompt=prompt,
        options=tuple(AskOption(value=v, label=label, detail=detail) for v, label, detail in agent_share.CONFIRM_OPTIONS),
        allow_custom=False,
        timeout_s=getattr(getattr(session, "elicitor", None), "timeout_s", None),
    )
    try:
        answer = await elicit(session, f"share:{uuid.uuid4().hex}", request, counted=False)
    except Exception as exc:  # noqa: BLE001
        logger.warning("share confirmation failed (%s)", type(exc).__name__)
        return "error"
    if answer.status == "answered" and answer.values == ("confirm",):
        return "confirmed"
    if answer.status in ("answered", "cancelled"):
        return "cancelled"
    if answer.status in ("timeout", "unavailable"):
        return answer.status
    return "error"


def build_share_tool():
    """The tool for an in-process turn someone can answer a card in."""
    from anton.core.tools.tool_defs import ToolDef

    async def handle(session: Any, tc_input: dict) -> Any:
        return await agent_share.run_share_tool(
            tc_input, DesktopShareBackend(session), lambda prompt: _confirm(session, prompt),
        )

    return ToolDef(
        name=agent_share.TOOL_NAME, description=agent_share.DESCRIPTION,
        input_schema=agent_share.SCHEMA, handler=handle, prompt=agent_share.PROMPT,
    )


__all__ = ["DesktopShareBackend", "build_share_tool"]
