"""Which versions of a work item's User story hold the user's own word: the plan they signed off, and their own text.

Nothing here writes. ``library`` saves the page's versions, and the sign-off, the ticket card, ``work_item_get`` and
the snapshot all find the signed version with ``signed_story_versions``."""

from collections.abc import Collection
from datetime import datetime

from sqlalchemy import ColumnElement, and_, func, or_
from sqlmodel import Session, col, select

from cowork.factory.models import AskRow, FactoryWorkItemRow, PageVersionRow
from cowork.factory.work_item_contracts import WorkItem


def plan_signed_off() -> ColumnElement[bool]:
    """The condition that picks each sign-off of a Plan's draft that the user answered with Sign off or Stop here."""
    return and_(
        AskRow.kind == "sign_off", col(AskRow.handoff)["flow_agent"].as_string() == "start_work",
        AskRow.state == "answered", col(AskRow.decision).in_(("sign_off", "stop_here")), AskRow.summary != "",
    )


def newest_plan_sign_off(*, session: Session, item: WorkItem | FactoryWorkItemRow) -> AskRow | None:
    """The sign-off of the Plan's draft that the user signed off last (``plan_signed_off``), or None before any."""
    return session.exec(select(AskRow).where(
        AskRow.user_id == item.owner_user_id, AskRow.project_id == item.project_id, AskRow.work_item_id == item.id,
        plan_signed_off(),
    ).order_by(col(AskRow.opened_seq).desc()).limit(1)).first()


def signed_version_line(version: int) -> str:
    """The line that stands in place of the signed plan wherever a text names it: the version that holds it."""
    return f"The signed plan is version {version} of the User story."


def signed_story_versions(*, session: Session, work_item_ids: Collection[str]) -> dict[str, int]:
    """The version of its User story that holds the plan the user signed off last, by work item: the newest version
    whose ``save_id`` is the id of an answered Plan sign-off (``plan_signed_off``) of that work item. A work item with
    no such version is left out."""
    if not work_item_ids:
        return {}
    rows = session.exec(
        select(FactoryWorkItemRow.id, func.max(PageVersionRow.version))
        .join(PageVersionRow, col(PageVersionRow.page_id) == FactoryWorkItemRow.notes_page_id)
        .join(AskRow, and_(col(AskRow.ask_id) == PageVersionRow.save_id, col(AskRow.work_item_id) == FactoryWorkItemRow.id))
        .where(col(FactoryWorkItemRow.id).in_(work_item_ids), plan_signed_off())
        .group_by(col(FactoryWorkItemRow.id))
    ).all()
    return dict(rows)


def signed_story_version(*, session: Session, work_item_id: str) -> int | None:
    """``signed_story_versions`` for one work item, or None before a plan of it was signed off."""
    return signed_story_versions(session=session, work_item_ids=[work_item_id]).get(work_item_id)


def ticket_edit_saved(*, session: Session, work_item_id: str, page_id: str) -> bool:
    """Whether a version of the User story holds the text the user edited on a Linear ticket's card, which its
    approval saved under the card's own id (``linear_writes.answer_linear``)."""
    return session.exec(
        select(PageVersionRow.version).join(AskRow, col(AskRow.ask_id) == PageVersionRow.save_id).where(
            PageVersionRow.page_id == page_id, AskRow.work_item_id == work_item_id,
            col(AskRow.linear_write)["kind"].as_string() == "ticket",
        ).limit(1)
    ).first() is not None


def _user_wrote() -> ColumnElement[bool]:
    return col(PageVersionRow.actor)["kind"].as_string() == "user"


def newest_user_version(*, session: Session, page_id: str, signed: int | None = None) -> int | None:
    """The newest version of the page that the user wrote. With ``signed``, the version that holds the signed plan,
    it is that one until the user writes a later one, since their sign-off is their word on it."""
    query = select(func.max(PageVersionRow.version)).where(PageVersionRow.page_id == page_id)
    if signed is None:
        return session.exec(query.where(_user_wrote())).one()
    return session.exec(query.where(
        PageVersionRow.version >= signed, or_(PageVersionRow.version == signed, _user_wrote()),
    )).one()


def newest_edit_since(*, session: Session, page_id: str, at: datetime, signed: int | None) -> int | None:
    """The newest version of the page that the user or an outside edit of its file wrote after both ``at`` and the
    version ``signed``, which holds the last signed plan, or None when nobody but Cowork's agents wrote it since."""
    return session.exec(select(func.max(PageVersionRow.version)).where(
        PageVersionRow.page_id == page_id, PageVersionRow.created_at > at, PageVersionRow.version > (signed or 0),
        col(PageVersionRow.actor)["kind"].as_string().in_(("user", "external")),
    )).one()
