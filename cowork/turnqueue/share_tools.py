"""The ``share_artifact`` tool of a remote (pod) turn, run on this server (ENG-5386).

The pod forwards each call (turnqueue/host_tools.py). The plan, the card's
text and the answers are cowork.services.agent_share's; the save is the Share
dialog's own (artifact_workspace.save_artifact_access), as the turn's member,
with the MindsHub token their request carried. The card is asked here
(turnqueue/host_cards.py), as the scheduled-task tools' is.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from cowork.common.logger import get_logger
from cowork.common.settings.user_settings import use_settings_scope
from cowork.models.artifact_owner_choice import AccessMode
from cowork.services import agent_share
from cowork.services.agent_share import CurrentAccess, SharePlan, ShareRefused
from cowork.turnqueue.host_cards import CardOption, ask_card
from cowork.turnqueue.host_tools import EmitStep, HostCall, HostToolOutcome, HostToolRunner
from cowork.turnqueue.redis_client import cancel_flag_key, get_redis

if TYPE_CHECKING:
    import redis.asyncio as aioredis

    from cowork.db.scoped import TenantScope
    from cowork.principal import Principal

logger = get_logger(__name__)

__all__ = ["RemoteShareTools", "start_remote_share_tools", "remote_share_tool_specs"]

#: The pod waits at most 120 s for a host tool (anton's MAX_HOST_TOOL_TIMEOUT_S).
REMOTE_TOOL_TIMEOUT_S = 120
#: The card's wait: what the pod's 120 s leave once a live publish has its
#: 60 s (artifact_workspace._LIVE_PUBLISH_TIMEOUT_S) and the reads before it.
REMOTE_CARD_TIMEOUT_S = 50


def remote_share_tool_specs() -> list[dict[str, Any]]:
    """The tool as a remote turn's ``host_tools`` entry."""
    return [{
        "name": agent_share.TOOL_NAME, "description": agent_share.DESCRIPTION,
        "input_schema": agent_share.SCHEMA, "timeout_s": REMOTE_TOOL_TIMEOUT_S, "prompt": agent_share.PROMPT,
    }]


def _refusal(exc: BaseException) -> str:
    """An HTTP refusal of the Share dialog's save as the sentence it shows."""
    detail = getattr(exc, "detail", None)
    if isinstance(detail, dict):
        return str(detail.get("message") or detail.get("detail") or detail)
    return str(detail if detail is not None else exc) or type(exc).__name__


class WebShareBackend:
    """Org mode: the Share dialog's reads and save, as the turn's member."""

    org_mode = True
    can_notify = True

    def __init__(self, *, scope: TenantScope, project_id: str, principal: Principal | None, bearer_token: str):
        self.scope = scope
        self.project_id = project_id
        self.principal = principal
        self.bearer_token = bearer_token
        self._ids: dict[str, str] = {}

    async def _artifact_id(self, artifact: str) -> str:
        """The artifact's canonical id, from the slug or id the agent passed.

        The Share dialog's code takes only a canonical id (its routes parse a
        UUID before anything else runs). A slug is resolved the way the
        artifact delete route resolves an older client's folder name: checked
        as one path segment, found through the review lookup in this project,
        and its id read through the pinned folder, never by joining the slug
        into a path."""
        if artifact in self._ids:
            return self._ids[artifact]
        from functools import partial
        from uuid import UUID

        from cowork.api.v1.endpoints.artifacts import (
            _artifact_delete_ref,
            _artifact_folder_name,
            resolve_artifact_for_request,
        )
        from cowork.db.units import run_efs
        from cowork.services.artifacts import artifact_id_for_folder

        ref = _artifact_delete_ref(artifact)
        if ref.artifact_id is not None:
            artifact_id = ref.artifact_id
        else:
            source, folder = await resolve_artifact_for_request(self.scope, ref, project_id=UUID(self.project_id))
            artifact_id = await run_efs(
                partial(artifact_id_for_folder, source, _artifact_folder_name(source, folder)), scope=self.scope
            )
        self._ids[artifact] = artifact_id
        return artifact_id

    async def current(self, artifact: str) -> CurrentAccess:
        """Who can open it, read as its owner: the Share dialog's read, which
        refuses anyone else."""
        from cowork.api.v1.endpoints.artifact_workspace import _owner_workspace, _read_access_state

        async def read(artifact_id: str):
            source, folder, metadata, _capabilities = await _owner_workspace(self.scope, self.project_id, artifact_id)
            state = await _read_access_state(self.scope, folder, metadata, project_id=source.project_id)
            return folder, metadata, state

        return await self._read(artifact, read)

    async def audience(self, artifact: str) -> CurrentAccess:
        """Who can open it, for anyone who may preview it: GET .../audience's read."""
        from cowork.api.v1.endpoints.artifact_workspace import artifact_audience_state

        async def read(artifact_id: str):
            _source, folder, metadata, state = await artifact_audience_state(self.scope, self.project_id, artifact_id)
            return folder, metadata, state

        return await self._read(artifact, read)

    async def _read(self, artifact: str, read) -> CurrentAccess:
        from functools import partial

        from fastapi import HTTPException

        from cowork.db.units import run_efs
        from cowork.services.publish import published_state

        try:
            folder, metadata, state = await read(await self._artifact_id(artifact))
        except HTTPException as exc:
            if exc.status_code in (400, 404):
                raise ShareRefused(
                    f"no artifact {artifact!r} in this project. Use the slug list_artifacts shows."
                ) from exc
            if exc.status_code == 403:
                raise ShareRefused("only the artifact's owner can share it.") from exc
            raise ShareRefused(_refusal(exc)) from exc
        title = str(getattr(metadata, "title", None) or getattr(metadata, "name", None) or artifact)
        # A first publish still being built has no link yet, but it already has an audience to keep.
        if not state.report_id and state.access_mode is AccessMode.PUBLIC:
            return CurrentAccess(title=title, mode=None)
        try:
            url = (await run_efs(partial(published_state, str(folder), scope=self.scope), scope=self.scope)).get("url", "")
        except Exception:  # noqa: BLE001 — the link is a nicety; the card shows it anyway
            url = ""
        return CurrentAccess(
            title=title, mode=state.access_mode, url=url,
            emails=list(state.access_emails or []), user_ids=list(state.allowed_user_ids or []),
            team_ids=list(state.allowed_team_ids or []), org_allowed=bool(state.org_allowed),
        )

    async def members(self, emails: list[str]) -> dict[str, str]:
        from cowork.services.mindshub_people import org_members_by_emails

        try:
            found = await org_members_by_emails(bearer_token=self.bearer_token, emails=emails)
        except Exception as exc:  # MindsHubRefused
            raise ShareRefused(f"MindsHub refused to look these people up ({exc}).") from exc
        if found is None:
            raise ShareRefused("MindsHub can't be reached right now. Try again in a moment.")
        return {m.email.strip().lower(): m.id for m in found if m.email and m.id}

    async def names(self, user_ids: list[str]) -> list[str]:
        from cowork.services.mindshub_people import org_members_by_ids

        try:
            found = await org_members_by_ids(bearer_token=self.bearer_token, ids=user_ids)
        except Exception:  # noqa: BLE001 — fall back to a count
            found = None
        if not found:
            return [f"{len(user_ids)} people in the organization"]
        named = [m.email or m.name or m.id for m in found]
        unknown = len(user_ids) - len(named)
        return named + ([f"{unknown} more"] if unknown > 0 else [])

    async def save(self, artifact: str, current: CurrentAccess, plan: SharePlan) -> str:
        from cowork.api.v1.endpoints.artifact_workspace import save_artifact_access
        from cowork.services.sharing_contract import SHARE_ORG_REQUIRED_INSTRUCTION
        from cowork.services.publish import ShareOrgRequired

        try:
            # The agent only adds people, never sets a role: no roles go with
            # its save, so MindsHub keeps everyone's and gives each person it
            # adds the default, commenter.
            result = await save_artifact_access(
                self.scope, self.project_id, await self._artifact_id(artifact),
                plan.access.model_copy(update={"roles": None}),
                principal=self.principal, bearer_token=self.bearer_token,
            )
        except ShareOrgRequired as exc:
            raise ShareRefused(f"{exc} {SHARE_ORG_REQUIRED_INSTRUCTION}") from exc
        except Exception as exc:  # HTTPException, MindsHubUnreachable and the rest the dialog shows
            logger.info("share_artifact save refused: %s", type(exc).__name__)
            raise ShareRefused(_refusal(exc)) from exc
        url = str(getattr(result, "url", "") or (result.get("url", "") if isinstance(result, dict) else ""))
        return agent_share.shared_answer(current, plan, url)


@dataclass
class RemoteShareTools:
    runner: HostToolRunner
    specs: list[dict[str, Any]]
    names: frozenset[str]
    ended: bool = False

    def close(self) -> None:
        """The turn has ended: an open card stops waiting, and nothing more goes to the pod."""
        self.ended = True
        self.runner.close()


def start_remote_share_tools(
    *,
    scope: TenantScope,
    correlation_id: str,
    conversation_id: str,
    project_id: str,
    principal: Principal | None,
    bearer_token: str,
    r: aioredis.Redis | None = None,
) -> RemoteShareTools:
    backend = WebShareBackend(scope=scope, project_id=project_id, principal=principal, bearer_token=bearer_token)

    async def ask(prompt: str) -> str:
        status, value = await ask_card(
            conversation_id=conversation_id, correlation_id=correlation_id, prompt=prompt,
            options=[CardOption(*option) for option in agent_share.CONFIRM_OPTIONS],
            timeout_s=REMOTE_CARD_TIMEOUT_S, closed=lambda: tools.ended, r=r,
        )
        if status == "answered" and value == "confirm":
            # A Stop on another replica sets this flag before the relay sees the pod end.
            if await (r or get_redis()).exists(cancel_flag_key(correlation_id)) or tools.ended:
                return "error"
            return "confirmed"
        if status == "answered":
            return "cancelled"
        return status

    async def execute(call: HostCall, _emit_step: EmitStep) -> HostToolOutcome:
        with use_settings_scope(scope):
            return HostToolOutcome(await agent_share.run_share_tool(
                call.input, backend, ask,
                own_email=(getattr(principal, "email", "") or ""), own_user_id=str(scope.user_id or ""),
            ))

    specs = remote_share_tool_specs()
    runner = HostToolRunner(
        correlation_id=correlation_id,
        timeouts={spec["name"]: spec["timeout_s"] for spec in specs},
        execute=execute,
        r=r,
    )
    tools = RemoteShareTools(runner=runner, specs=specs, names=frozenset(spec["name"] for spec in specs))
    return tools
