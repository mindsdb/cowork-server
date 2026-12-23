"""What a person has done so far, for anton's proactive mode (ENG-5349).

Each turn with "Suggest next steps" on tells the agent, from our records, how
far the person has got: artifacts made (in total and in this conversation),
schedules, connections available, whether this is their first conversation,
and their plan where it is cheap to know. anton reads it as the WHERE THIS
PERSON IS line and steers a person with no artifact and no schedule toward
making something.

One database unit per turn, three indexed counts. Connections come from the
lists each call site already built for the turn; the plan from the caller.
Never raises: a failed read leaves the fields out, and anton then only says
what it knows.

Counts mean "ever made": deleting an artifact leaves its task_objects row, and
desktop work from before that index existed is only indexed when its task
moves. Both err toward "not new", which is the safe side for a nudge.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any
from uuid import UUID

from sqlalchemy import func

from cowork.db.scoped import TenantScope
from cowork.db.units import run_db
from cowork.models.task_object import TaskObject
from cowork.services.conversations import ConversationService
from cowork.services.schedules import ScheduleService
from cowork.services.task_objects import KIND_ARTIFACT

logger = logging.getLogger(__name__)

# The plan is a nice-to-have: never hold a turn for it.
PLAN_TIMEOUT_SECONDS = 1.5


def _counts(session, conversation_id: UUID) -> dict[str, Any]:
    owned = ConversationService(session).owned_ids_query()
    owned_ids = owned.scalar_subquery()
    artifacts_total = session.exec(
        session.select(TaskObject)
        .with_only_columns(func.count(), maintain_column_froms=True)
        .where(TaskObject.kind == KIND_ARTIFACT, TaskObject.conversation_id.in_(owned_ids))
    ).one()
    artifacts_here = session.exec(
        session.select(TaskObject)
        .with_only_columns(func.count(), maintain_column_froms=True)
        .where(TaskObject.kind == KIND_ARTIFACT, TaskObject.conversation_id == conversation_id,
               TaskObject.conversation_id.in_(owned_ids))
    ).one()
    schedules_total = session.exec(
        ScheduleService(session)._owned_select().with_only_columns(func.count(), maintain_column_froms=True)
    ).one()
    conversations_total = session.exec(owned.with_only_columns(func.count(), maintain_column_froms=True)).one()
    return {
        "artifacts_total": int(artifacts_total),
        "artifacts_in_conversation": int(artifacts_here),
        "schedules_total": int(schedules_total),
        # The conversation row exists before its first turn runs.
        "first_conversation": int(conversations_total) <= 1,
    }


async def user_progress(
    scope: TenantScope,
    conversation_id: UUID | str,
    *,
    connectors_total: int | None = None,
    plan: str | None = None,
) -> dict[str, Any]:
    """The ``user_progress`` anton reads; ``{}`` when nothing could be read."""
    out: dict[str, Any] = {}
    try:
        cid = conversation_id if isinstance(conversation_id, UUID) else UUID(str(conversation_id))
        out.update(await run_db(lambda s: _counts(s, cid), scope=scope))
    except Exception:  # noqa: BLE001 — a nudge is never worth a failed turn
        logger.warning("user_progress: counts unavailable", exc_info=True)
    if isinstance(connectors_total, int) and not isinstance(connectors_total, bool) and connectors_total >= 0:
        out["connectors_total"] = connectors_total
    if plan:
        out["plan"] = plan
    return out


async def desktop_plan() -> str | None:
    """The signed-in desktop user's plan tier (free / plus / pro), or None.

    Uses the credential the desktop app handed over and the usage view's own
    cache; gives up after PLAN_TIMEOUT_SECONDS. None for an ``mdb_`` key, no
    credential, the subscriptions gate off, or anything going wrong.
    """
    try:
        from cowork.build_info import desktop_account
        from cowork.common.settings import runtime_credential
        from cowork.services.mindshub_usage import fetch_mindshub_usage

        token = runtime_credential.get_minds_credential() or ""
        account = desktop_account()
        if not token or not account.get("user_id"):
            return None
        view = await asyncio.wait_for(
            fetch_mindshub_usage(
                bearer_token=token,
                org_id=account.get("organization_id", ""),
                user_id=account["user_id"],
            ),
            timeout=PLAN_TIMEOUT_SECONDS,
        )
        tier = getattr(getattr(view, "plan", None), "tier", None)
        return tier if isinstance(tier, str) and tier else None
    except Exception:  # noqa: BLE001 — includes the timeout
        return None


__all__ = ["user_progress", "desktop_plan", "PLAN_TIMEOUT_SECONDS"]
