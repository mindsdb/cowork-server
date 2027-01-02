"""Build the Factory events of an Anton agent's turns.

Each function returns the events for one thing the turn's stream showed,
with source ``anton_stream`` and harness ``anton``. The agent's session id is
its conversation id, and every key holds the turn's ``run_id``, which no
other turn of the conversation reuses, so a replayed write stores nothing.
"""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from cowork.factory import events
from cowork.factory.ask_broker import AGENT_FAILED, AGENT_INTERRUPTED, COWORK_RESTARTED, QUESTION_WITHDRAWN
from cowork.factory.contract import EngineWithdrawal
from cowork.factory.events import CHAT_DELETED_REASON
from cowork.factory.measurement_contracts import TurnOpener
from cowork.factory.reply_waits import ReplyQuestion
from cowork.handlers.turn_errors import GENERIC_TURN_ERROR_CODE
from cowork.streaming.turn_observers import TurnEnding, TurnPicks


class AntonScope(BaseModel):
    """The agent an event belongs to: its launch's owner, project and work item."""

    model_config = ConfigDict(frozen=True)

    user_id: str
    project_id: str
    work_item_id: str | None
    #: The conversation id, which is the agent's session id and its harness's id.
    session_id: str

    def envelope(self, *, source_event_id: str | None,
                 source: Literal["anton_stream", "window"] = "anton_stream") -> dict[str, Any]:
        return dict(
            user_id=self.user_id, project_id=self.project_id, work_item_id=self.work_item_id,
            session_id=self.session_id, harness_session_id=self.session_id, harness="anton",
            source=source, source_event_id=source_event_id,
        )


class TurnEndPlan(BaseModel):
    """What a turn's ending writes, in order: the withdrawal of the asks it
    left open, then ``failed`` when it failed, then ``turn.ended`` with ``reason``
    and ``cut`` (``TurnEndedData.cut``)."""

    model_config = ConfigDict(frozen=True)

    withdrawal: EngineWithdrawal
    failed: bool
    reason: Literal["stop", "interrupt", "interrupted", "failed"]
    cut: bool = False


_END_PLANS: dict[TurnEnding, TurnEndPlan] = {
    # A turn that ended on its own has closed its questions; any left were never answered.
    "completed": TurnEndPlan(withdrawal=QUESTION_WITHDRAWN, failed=False, reason="stop"),
    # A Stop, from Factory or from the chat itself.
    "cancelled": TurnEndPlan(withdrawal=AGENT_INTERRUPTED, failed=False, reason="interrupt"),
    # Cowork quit or restarted: the question closes as a restart does, and the row reads Interrupted.
    "shutdown": TurnEndPlan(withdrawal=COWORK_RESTARTED, failed=False, reason="interrupted"),
    # The idle watchdog or a stalled view, while Cowork stays open: the row reads Interrupted, with its own line.
    "interrupted": TurnEndPlan(withdrawal=AGENT_INTERRUPTED, failed=False, reason="interrupted", cut=True),
    "error": TurnEndPlan(withdrawal=AGENT_FAILED, failed=True, reason="failed"),
    # A turn or chat delete: the turn is gone, and the agent waits for the next message.
    "discarded": TurnEndPlan(withdrawal=AGENT_INTERRUPTED, failed=False, reason="stop"),
}


def turn_end_plan(*, ending: TurnEnding) -> TurnEndPlan:
    return _END_PLANS[ending]


def session_started(*, scope: AntonScope, run_id: str, at: datetime, cwd: str,
                    model: str | None) -> events.SessionStarted:
    return events.SessionStarted(
        **scope.envelope(source_event_id=f"{run_id}:session"), at=at,
        data=events.SessionStartedData(cwd=cwd, model=model),
    )


def turn_started(*, scope: AntonScope, run_id: str, at: datetime, turn_index: int,
                 opened_by: TurnOpener) -> events.TurnStarted:
    return events.TurnStarted(
        **scope.envelope(source_event_id=f"{run_id}:turn"), at=at,
        data=events.TurnStartedData(turn_index=turn_index, opened_by=opened_by, engine_turn_id=run_id),
    )


def tool_used(*, scope: AntonScope, run_id: str, at: datetime, turn_index: int, tool_name: str,
              tool_use_id: str, success: bool, answer_chars: int | None = None) -> events.ToolUsed:
    return events.ToolUsed(
        **scope.envelope(source_event_id=f"{run_id}:tool:{tool_use_id}"), at=at,
        data=events.ToolUsedData(tool_name=tool_name, tool_use_id=tool_use_id, turn_index=turn_index,
                                 success=success, answer_chars=answer_chars),
    )


def compacted(*, scope: AntonScope, run_id: str, at: datetime, count: int) -> events.Compacted:
    return events.Compacted(
        **scope.envelope(source_event_id=f"{run_id}:compacted:{count}"), at=at,
        data=events.CompactedData(trigger="auto"),
    )


def turn_ended(*, scope: AntonScope, run_id: str, at: datetime, turn_index: int, plan: TurnEndPlan,
               code: str | None, reply: str | None = None,
               question: ReplyQuestion | None = None) -> list[events.FactoryEvent]:
    """The ending's ``failed``, when it failed, and its ``turn.ended``."""
    written: list[events.FactoryEvent] = []
    if plan.failed:
        written.append(events.Failed(
            **scope.envelope(source_event_id=f"{run_id}:failed"), at=at,
            data=events.FailedData(reason=code or GENERIC_TURN_ERROR_CODE),
        ))
    written.append(events.TurnEnded(
        **scope.envelope(source_event_id=f"{run_id}:end"), at=at,
        data=events.TurnEndedData(turn_index=turn_index, reason=plan.reason, cut=plan.cut, reply=reply,
                                  question=question if plan.reason == "stop" else None),
    ))
    return written


def chat_deleted(*, scope: AntonScope, at: datetime) -> events.SessionEnded:
    return events.SessionEnded(
        **scope.envelope(source_event_id=f"{scope.session_id}:deleted"), at=at,
        data=events.ReasonData(reason=CHAT_DELETED_REASON),
    )


def interrupted_by_restart(*, scope: AntonScope, at: datetime) -> events.Interrupted:
    """A turn the previous process ran and never ended. The startup sweep writes it once per start.

    It is written under source ``anton_stream``, although the launcher's
    sweep writes it, because the reducer takes an Anton row's ``interrupted``
    from that source only (``session_state``): under any other source the row
    would not read Interrupted."""
    return events.Interrupted(**scope.envelope(source_event_id=None), at=at, data=events.InterruptedData())


# The person's model and effort changes an Anton turn starts on, each under the turn's key. Each
# pick the turn's send carried (``TurnContext.picks``) is compared with the agent's own, as its row
# ``recorded`` it, never with the conversation's earlier ones: a send on another harness in the
# same chat runs on its own picks, and the agent never ran on them. So a turn back on the agent's
# own picks changes nothing, and an Anton turn on other picks changes the agent's. A pick the send
# left out is none of the person's, so it changes nothing either.


def model_changed(*, scope: AntonScope, run_id: str, recorded: events.HarnessPick, picks: TurnPicks,
                  at: datetime) -> events.ModelChanged | None:
    """The agent's model change, when the turn's send picked another model than its row recorded."""
    if "model" not in picks.carried or picks.model == recorded.model:
        return None
    return events.ModelChanged(
        **scope.envelope(source_event_id=f"{run_id}:model", source="window"), at=at,
        data=events.ModelChangedData(from_model=recorded.model, to_model=picks.model, by="window"),
    )


def effort_changed(*, scope: AntonScope, run_id: str, recorded: events.HarnessPick, picks: TurnPicks,
                   at: datetime) -> events.EffortChanged | None:
    """The agent's effort change, when the turn's send picked another effort than its row recorded."""
    if "reasoning_effort" not in picks.carried or picks.effort == recorded.effort:
        return None
    return events.EffortChanged(
        **scope.envelope(source_event_id=f"{run_id}:effort", source="window"), at=at,
        data=events.EffortChangedData(from_effort=recorded.effort, to_effort=picks.effort),
    )
