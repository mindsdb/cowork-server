"""A writer's numeric estimate and the wording its next plan ask will show."""

from datetime import UTC, datetime
from typing import Self

import sqlalchemy as sa
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlmodel import Session, select

from cowork.capability_tokens import SessionScope
from cowork.coding.redaction import MAX_SANITIZED_STRING_CHARS, redact_text
from cowork.factory import measurement_rollup_tables as tables
from cowork.factory.measurement_contracts import Duration, Estimate, EstimateBasis
from cowork.factory.models import FactorySessionRecordRow, FactoryWorkItemMember, FactoryWorkItemRow
from cowork.factory.work_item_contracts import CLOSED_WORK_ITEM_STATES, SourceLink
from cowork.factory.write_path import write_transaction


class EstimateInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    low_hours: Duration
    high_hours: Duration
    basis: EstimateBasis
    text: str = Field(
        min_length=1, max_length=MAX_SANITIZED_STRING_CHARS,
        description="The wording displayed with these hours on the plan.",
    )

    @model_validator(mode="after")
    def _valid_estimate(self) -> Self:
        if self.low_hours > self.high_hours:
            raise ValueError("Low hours must be at most high hours")
        if not self.text.strip() or "\x00" in self.text:
            raise ValueError("The estimate needs display text")
        self.text.encode("utf-8")
        return self


class EstimateRefusal(ValueError):
    """The caller's launch or its membership no longer permits the write."""


def _member(*, session: Session, session_id: str, scope: SessionScope) -> FactoryWorkItemMember | None:
    return session.exec(select(FactoryWorkItemMember).join(FactoryWorkItemRow).where(
        FactoryWorkItemMember.session_id == session_id, FactoryWorkItemMember.work_item_id == scope.work_item_id,
        FactoryWorkItemRow.owner_user_id == scope.user_id, FactoryWorkItemRow.project_id == scope.project_id,
    )).one_or_none()


def plan_estimate_text(*, session: Session, session_id: str, scope: SessionScope) -> str | None:
    """The wording the writer set before this plan was submitted, in its own project and item."""
    member = _member(session=session, session_id=session_id, scope=scope)
    return member.estimate_text if member is not None else None


def store_estimate(*, scope: SessionScope, session_id: str, args: EstimateInput) -> None:
    from cowork.factory.measurement_rollups import (
        ensure_work_item_rollup, rebuild_work_item_rollup, update_work_item_rollup,
    )
    from cowork.factory.session_launches import active_launch_in_transaction
    from cowork.factory.session_rows import read_session_row_in_transaction

    with write_transaction(db_uri=scope.db_uri) as session:
        launch = active_launch_in_transaction(session=session, session_id=session_id)
        if launch is None or launch.seq != scope.launch_seq:
            raise EstimateRefusal("unknown_session")
        member = _member(session=session, session_id=session_id, scope=scope)
        if member is None:
            raise EstimateRefusal("not_your_work_item")
        started_at = session.scalar(select(FactorySessionRecordRow.started_at).where(
            FactorySessionRecordRow.session_id == session_id, FactorySessionRecordRow.work_item_id == member.work_item_id,
            FactorySessionRecordRow.user_id == scope.user_id, FactorySessionRecordRow.project_id == scope.project_id,
        ))
        row = read_session_row_in_transaction(session=session, user_id=scope.user_id, project_id=scope.project_id,
                                              session_id=session_id)
        if started_at is None or row is None:
            raise EstimateRefusal("unknown_session")
        estimate = Estimate(
            session_id=session_id, work_item_id=member.work_item_id, low_hours=args.low_hours, high_hours=args.high_hours,
            basis=args.basis, by="agent", model=row.pick.model, effort=row.pick.effort, at=datetime.now(UTC),
        )
        runs = tables.runs
        run = session.execute(sa.select(runs.c.work_item_id, runs.c.estimates).filter_by(session_id=session_id)).one()
        if run.work_item_id is not None and run.work_item_id != member.work_item_id:
            raise EstimateRefusal("not_your_work_item")
        item = session.get(FactoryWorkItemRow, member.work_item_id)
        if item.state in CLOSED_WORK_ITEM_STATES:
            raise EstimateRefusal("not_open")
        member.estimate_text = redact_text(args.text)[:MAX_SANITIZED_STRING_CHARS]
        value = estimate.model_dump(mode="json")
        session.execute(sa.update(runs).filter_by(session_id=session_id).values(
            estimates=[*run.estimates, value], work_item_id=member.work_item_id,
        ))
        if run.work_item_id is None:
            # A hosted writer can join at spawn, after its launch created an unassigned run. Its earlier
            # turns now belong to this item too, so recount the contributions when attaching the run.
            ensure_work_item_rollup(
                session=session, work_item_id=item.id, work_kind=item.work_kind, started_at=started_at,
                sources=[SourceLink.model_validate(source) for source in item.sources],
            )
            rebuild_work_item_rollup(session=session, work_item_id=item.id)
        elif session.scalar(sa.select(tables.items.c.first_estimate).filter_by(work_item_id=member.work_item_id)) is None:
            update_work_item_rollup(session=session, work_item_id=member.work_item_id, values={"first_estimate": value})
