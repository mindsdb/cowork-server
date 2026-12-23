"""The work between Factory's gates. A skill stop belongs only to its own stage attempt."""

from typing import Literal
from uuid import uuid4

from sqlmodel import Session, col, select

from cowork.factory.ask_answers import prepare_opening
from cowork.factory.ask_broker import record_opening_in_transaction
from cowork.factory.ask_records import Ask, Harness
from cowork.factory.models import AskRow, FactorySessionRecordRow
from cowork.factory.session_launches import active_launch_in_transaction, stored_projection
from cowork.factory.session_state import INACTIVE_SESSION_STATES
from cowork.factory.stage_steps import StageStep, steps_for_session
from cowork.factory.work_item_contracts import WorkItem
from cowork.factory.work_items import report_agent_step


def stage_steps(*, db: Session, item: WorkItem, session_id: str) -> list[StageStep]:
    if item.flow_step is None:
        return []
    return steps_for_session(session=db, session_id=session_id, flow_agent=item.flow_step, work_kind=item.work_kind)


def rows(*, db: Session, item: WorkItem, session_id: str):
    return select(AskRow).where(
        AskRow.kind == "skill_stop", AskRow.user_id == item.owner_user_id, AskRow.project_id == item.project_id,
        AskRow.work_item_id == item.id, AskRow.session_id == session_id, AskRow.source == "sidecar",
    ).order_by(col(AskRow.opened_seq).desc())


def running(*, db: Session, session_id: str) -> bool:
    if active_launch_in_transaction(session=db, session_id=session_id) is None:
        return False
    state = stored_projection(session=db, session_id=session_id)
    return state is not None and state.stop_attempt is None and state.state not in INACTIVE_SESSION_STATES


def owed(*, db: Session, item: WorkItem, session_id: str, steps: list[StageStep], before: str | None) -> StageStep | None:
    """Return the first required user answer the requested progress would pass."""
    stops = []
    for step in steps:
        if step.id == before:
            break
        if step.label is not None and step.kind == "stop":
            stops.append(step)
    if not stops:
        return None
    attempts = {session_id}
    record = db.get(FactorySessionRecordRow, session_id)
    while record and record.continues and record.continues not in attempts:
        previous = db.get(FactorySessionRecordRow, record.continues)
        if previous is None or (previous.user_id, previous.project_id, previous.work_item_id, previous.flow_agent,
                                previous.attempt) != (item.owner_user_id, item.project_id, item.id, item.flow_step, record.attempt):
            break
        attempts.add(previous.session_id)
        record = previous
    answers = db.exec(select(AskRow.skill_step_id).where(
        AskRow.user_id == item.owner_user_id, AskRow.project_id == item.project_id, AskRow.work_item_id == item.id,
        col(AskRow.session_id).in_(attempts), AskRow.kind == "skill_stop", AskRow.source == "sidecar",
        AskRow.state == "answered", AskRow.decision == "continue_step", AskRow.answered_in == "inbox",
    )).all()
    answered = set(answers)
    return next((step for step in stops if step.id not in answered), None)


def submit(*, db: Session, item: WorkItem, session_id: str, harness: Harness, step: StageStep,
           summary: str) -> tuple[dict[str, str], Literal["event"] | None]:
    from cowork.factory.handoffs import HandoffError

    previous = db.exec(rows(db=db, item=item, session_id=session_id).where(
        AskRow.skill_step_id == step.id, col(AskRow.state).in_(("open", "answered")),
    ).limit(1)).first()
    if previous is not None:
        if previous.summary != summary:
            raise HandoffError("gate_open", hint="This stop already has a summary. Read skill_stop with work_item_get.")
        return {"gate_ask_id": previous.ask_id}, None
    ask = Ask(ask_id=str(uuid4()), kind="skill_stop", skill_step_id=step.id, summary=summary,
              answerable_in=["inbox"], session_id=session_id, work_item_id=item.id, harness=harness)
    if prepare_opening(ask=ask).summary != summary:
        raise HandoffError("invalid_argument", hint="Shorten the summary and remove sensitive text so the ask can show it in full.")
    report_agent_step(session=db, item=item, agent_step=step.id)
    opened, _ = record_opening_in_transaction(db=db, ask=ask, user_id=item.owner_user_id,
                                               project_id=item.project_id, source="sidecar")
    assert opened is not None
    return {"gate_ask_id": opened.ask_id}, "event"
