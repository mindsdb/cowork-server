"""The work between Factory's gates. A skill stop belongs only to its own stage attempt."""

from collections.abc import Collection
from itertools import takewhile
from typing import Literal
from uuid import uuid4

from sqlmodel import Session, col, select

from cowork.factory.ask_answers import prepare_opening
from cowork.factory.ask_broker import record_opening_in_transaction, withdraw_in_transaction
from cowork.factory.ask_records import Ask, Harness
from cowork.factory.models import AskRow, FactorySessionRecordRow, FactorySessionRow
from cowork.factory.session_launches import active_launch_in_transaction, stored_projection
from cowork.factory.stage_steps import StageStep, steps_for_session
from cowork.factory.work_item_contracts import WorkItem
from cowork.factory.work_items import report_agent_step


def stage_steps(*, db: Session, item: WorkItem, session_id: str) -> list[StageStep]:
    if item.flow_step is None:
        return []
    return steps_for_session(session=db, session_id=session_id, flow_agent=item.flow_step, work_kind=item.work_kind)


def pin(*, db: Session, session_id: str, steps: list[StageStep]) -> None:
    """Give the running agent ``steps`` in place of the ones its launch pinned, on the launch, which a Resume reads, and
    on its row, which its reports and the work item read."""
    launch = active_launch_in_transaction(session=db, session_id=session_id)
    row = db.get(FactorySessionRow, session_id)
    assert launch is not None and row is not None
    stored = [step.model_dump() for step in steps]
    launch.data = {**launch.data, "stage_steps": stored}
    row.projection = {**row.projection, "stage_steps": stored}
    db.add_all([launch, row])


def attempt_sessions(*, db: Session, item: WorkItem, session_id: str) -> set[str]:
    """The session and the ones it continues in the same attempt of its stage. A continuation goes on with one
    attempt in a new session, and a run again or a Send back starts another attempt."""
    sessions = {session_id}
    record = db.get(FactorySessionRecordRow, session_id)
    while record and record.continues and record.continues not in sessions:
        previous = db.get(FactorySessionRecordRow, record.continues)
        if previous is None or (
            previous.user_id, previous.project_id, previous.work_item_id, previous.flow_agent, previous.attempt,
        ) != (item.owner_user_id, item.project_id, item.id, record.flow_agent, record.attempt):
            break
        sessions.add(previous.session_id)
        record = previous
    return sessions


def rows(*, db: Session, item: WorkItem, session_id: str):
    """The skill stops of the session's attempt, newest first."""
    return select(AskRow).where(
        AskRow.kind == "skill_stop", AskRow.user_id == item.owner_user_id, AskRow.project_id == item.project_id,
        AskRow.work_item_id == item.id, AskRow.source == "sidecar",
        col(AskRow.session_id).in_(attempt_sessions(db=db, item=item, session_id=session_id)),
    ).order_by(col(AskRow.opened_seq).desc())


def _continued():
    """The condition that picks a stop a person answered with Continue."""
    return (AskRow.state == "answered") & (AskRow.decision == "continue_step") & (AskRow.answered_in == "inbox")


def approved(*, db: Session, item: WorkItem, session_id: str) -> set[str]:
    """The ids of the declared stops a person approved in the session's attempt."""
    answered = db.exec(rows(db=db, item=item, session_id=session_id).where(_continued())).all()
    return {row.skill_step_id for row in answered if row.skill_step_id is not None}


def approved_by_session(*, db: Session, session_ids: Collection[str]) -> dict[str, set[str]]:
    """The declared stops a person approved in each session itself, in one read. ``approved`` also counts the sessions
    that a session continues."""
    found: dict[str, set[str]] = {}
    for session_id, step_id in db.exec(select(AskRow.session_id, AskRow.skill_step_id).where(
        AskRow.kind == "skill_stop", AskRow.source == "sidecar", col(AskRow.session_id).in_(session_ids), _continued(),
    )).all():
        if session_id is not None and step_id is not None:
            found.setdefault(session_id, set()).add(step_id)
    return found


def waiting(*, db: Session, item: WorkItem, session_id: str) -> AskRow | None:
    """The stop the session itself has open. Only the session that opened a stop can take its answer."""
    return db.exec(rows(db=db, item=item, session_id=session_id).where(
        AskRow.session_id == session_id, AskRow.state == "open",
    ).limit(1)).first()


def _stopping(*, db: Session, session_id: str) -> bool:
    """Whether the person's Stop of the agent is under way."""
    state = stored_projection(session=db, session_id=session_id)
    return state is not None and state.stop_attempt is not None


def _approved_for_signed_draft(*, db: Session, item: WorkItem, session_id: str) -> set[str]:
    """The ids of the stops a person approved on the way to the signed draft that a Plan running again goes on with,
    without one the Plan has open again. Empty for any other session."""
    from cowork.factory.handoffs import carried_start_draft

    signed = carried_start_draft(session=db, item=item, subject_session_id=session_id)
    if signed is None or signed.session_id is None:
        return set()
    again = waiting(db=db, item=item, session_id=session_id)
    return approved(db=db, item=item, session_id=signed.session_id) - {again.skill_step_id if again else None}


def owed(*, db: Session, item: WorkItem, session_id: str, steps: list[StageStep], before: str | None) -> StageStep | None:
    """Return the first required user answer the requested progress would pass.

    A Plan that runs again on a signed draft keeps the approvals the person gave on the way to that draft. A stop
    they never answered still holds it, and a new draft of its own needs each stop answered before its Sign-off."""
    passed = takewhile(lambda step: step.id != before, steps)
    stops = [step for step in passed if step.label is not None and step.kind == "stop"]
    if not stops:
        return None
    answered = approved(db=db, item=item, session_id=session_id)
    if before != "sign_off" and any(step.id not in answered for step in stops):
        answered |= _approved_for_signed_draft(db=db, item=item, session_id=session_id)
    return next((step for step in stops if step.id not in answered), None)


def submit(*, db: Session, item: WorkItem, session_id: str, harness: Harness, step: StageStep,
           summary: str) -> tuple[dict[str, str], Literal["event"] | None]:
    """Open the stop ``step`` with the agent's ``summary``. While the stop is open, another summary replaces its ask
    in the same write, so the person always answers the agent's newest words. Once the person approved the stop, the
    approval stands and another summary is refused."""
    from cowork.factory.handoffs import HandoffError

    answered = db.exec(rows(db=db, item=item, session_id=session_id).where(
        AskRow.skill_step_id == step.id, _continued(),
    ).limit(1)).first()
    if answered is not None:
        if answered.summary != summary:
            raise HandoffError("gate_open", hint=f"The person already approved {step.id}. Go on to your next step.")
        return {"gate_ask_id": answered.ask_id}, None
    replaced = waiting(db=db, item=item, session_id=session_id)
    if replaced is not None and replaced.summary == summary:
        return {"gate_ask_id": replaced.ask_id}, None
    if replaced is None and _stopping(db=db, session_id=session_id):
        # The Stop would wait for an answer to an ask that opened after it. An ask that was open already holds the
        # Stop, so its new summary still replaces it.
        raise HandoffError("not_open", hint=(
            f"The person is stopping you, so {step.id} can't open now. End your turn, and report {step.id} again when "
            "they resume you."
        ))
    ask = Ask(ask_id=str(uuid4()), kind="skill_stop", skill_step_id=step.id, summary=summary,
              answerable_in=["inbox"], session_id=session_id, work_item_id=item.id, harness=harness)
    if prepare_opening(ask=ask).summary != summary:
        raise HandoffError("invalid_argument", hint="Shorten the summary and remove sensitive text so the ask can show it in full.")
    report_agent_step(session=db, item=item, agent_step=step.id)
    opened, _ = record_opening_in_transaction(db=db, ask=ask, user_id=item.owner_user_id,
                                               project_id=item.project_id, source="sidecar")
    assert opened is not None
    if replaced is not None:
        # The new ask opens first, so the agent never stops waiting for the person in between.
        withdraw_in_transaction(session=db, row=replaced, reason="Report revised")
    return {"gate_ask_id": opened.ask_id}, "event"
