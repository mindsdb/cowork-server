"""The scheduled-task tools of a remote (pod) turn, run on this server.

The pod forwards each call (turnqueue/host_tools.py). The checks, the card's
text and the writes are the desktop tools' own
(harnesses/anton_harness/schedule_tools.py); only the confirmation card
differs: the pod's session can't ask it, so this server does
(turnqueue/host_cards.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from uuid import UUID

from cowork.common.settings.user_settings import use_settings_scope
from cowork.harnesses.anton_harness.schedule_tools import (
    REMOTE_CARD_TIMEOUT_S,
    confirm_options,
    remote_schedule_tool_specs,
    run_remote_schedule_tool,
)
from cowork.turnqueue.host_cards import CardOption, ask_card
from cowork.turnqueue.redis_client import cancel_flag_key, get_redis
from cowork.turnqueue.host_tools import EmitStep, HostCall, HostToolOutcome, HostToolRunner

if TYPE_CHECKING:
    import redis.asyncio as aioredis

    from cowork.db.scoped import TenantScope

__all__ = ["RemoteScheduleTools", "start_remote_schedule_tools"]


@dataclass
class RemoteScheduleTools:
    runner: HostToolRunner
    specs: list[dict[str, Any]]
    names: frozenset[str]
    ended: bool = False

    def close(self) -> None:
        """The turn has ended: an open card stops waiting, and nothing more goes to the pod."""
        self.ended = True
        self.runner.close()


def start_remote_schedule_tools(
    *,
    scope: TenantScope,
    correlation_id: str,
    conversation_id: str,
    project_id: UUID | None,
    r: aioredis.Redis | None = None,
) -> RemoteScheduleTools:
    async def ask(action: str, prompt: str) -> str:
        status, value = await ask_card(
            conversation_id=conversation_id, correlation_id=correlation_id, prompt=prompt,
            options=[CardOption(*option) for option in confirm_options(action)],
            timeout_s=REMOTE_CARD_TIMEOUT_S, closed=lambda: tools.ended, r=r,
        )
        if status == "answered" and value == "confirm":
            # Stop on another replica sets this flag before the relay sees the
            # pod end. Local close can also land during either Redis wait.
            if await (r or get_redis()).exists(cancel_flag_key(correlation_id)) or tools.ended:
                return "error"
            return "confirmed"
        if status == "answered":
            return "cancelled"
        return status

    async def execute(call: HostCall, _emit_step: EmitStep) -> HostToolOutcome:
        # The service reads whose tasks these are from the turn's scope.
        with use_settings_scope(scope):
            return HostToolOutcome(await run_remote_schedule_tool(call.tool, call.input, project_id=project_id, ask=ask))

    specs = remote_schedule_tool_specs()
    runner = HostToolRunner(
        correlation_id=correlation_id,
        timeouts={spec["name"]: spec["timeout_s"] for spec in specs},
        execute=execute,
        r=r,
    )
    tools = RemoteScheduleTools(runner=runner, specs=specs, names=frozenset(spec["name"] for spec in specs))
    return tools
