"""Which versions of a work item's User story hold the user's own word: the plan they signed off, and their own text.

Nothing here writes. ``library`` saves the page's versions, and the sign-off, the ticket card, ``work_item_get`` and
the snapshot all find the signed version with ``signed_story_versions``."""

from collections.abc import Collection
from datetime import datetime
from typing import NamedTuple

from sqlalchemy import ColumnElement, and_, func, or_
from sqlmodel import Session, col, select
from sqlmodel.sql.expression import SelectOfScalar

from cowork.factory.models import AskRow, FactoryWorkItemRow, PageVersionRow
from cowork.factory.work_item_contracts import WorkItem


class StoryUpdate(NamedTuple):
    """A User story as an agent changes it."""

    markdown: str
    #: How many lines of its State section, from its first line of text on, are the agent's own
    #: (``PageVersionRow.agent_state_lines``), or None when the change writes no State.
    agent_state_lines: int | None = None
    #: The user's own text under State, which stays there, or None when there is none.
    kept_user_text: str | None = None
    #: The whole text of each criterion that the change ticks and that the agent named by a beginning alone.
    ticked_in_full: tuple[str, ...] = ()


class AgentStateVersion(NamedTuple):
    """The version that holds the State text an agent wrote last, and how many of its lines are the agent's."""

    version: int
    lines: int


def plan_signed_off() -> ColumnElement[bool]:
    """The condition that picks each sign-off of a Plan's draft that the user answered with Sign off or Stop here."""
    return and_(
        AskRow.kind == "sign_off", col(AskRow.handoff)["flow_agent"].as_string() == "start_work",
        AskRow.state == "answered", col(AskRow.decision).in_(("sign_off", "stop_here")), AskRow.summary != "",
    )


def plan_sign_offs(*, item: WorkItem | FactoryWorkItemRow) -> SelectOfScalar[AskRow]:
    """The query of the work item's sign-offs of a Plan's draft (``plan_signed_off``), newest first."""
    return select(AskRow).where(
        AskRow.user_id == item.owner_user_id, AskRow.project_id == item.project_id, AskRow.work_item_id == item.id,
        plan_signed_off(),
    ).order_by(col(AskRow.opened_seq).desc())


def newest_plan_sign_off(*, session: Session, item: WorkItem | FactoryWorkItemRow) -> AskRow | None:
    """The sign-off of the Plan's draft that the user signed off last (``plan_signed_off``), or None before any."""
    return session.exec(plan_sign_offs(item=item).limit(1)).first()


def signed_version_line(version: int) -> str:
    """What an ask that a sign-off opens says in place of the plan: the version that holds the plan signed off last.
    A page keeps no such line, since the next sign-off makes it wrong."""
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


def newest_version_since(*, session: Session, page_id: str, at: datetime | None, signed: int | None) -> int | None:
    """The newest version of the page that anyone made after ``at`` and after the version ``signed``, which holds the
    last signed plan, or after the page's first version with none signed. None when nobody made one. With no ``at``, it
    counts from that version alone."""
    query = select(func.max(PageVersionRow.version)).where(
        PageVersionRow.page_id == page_id, PageVersionRow.version > (signed or 1),
    )
    return session.exec(query if at is None else query.where(PageVersionRow.created_at > at)).one()


def only_the_user_saved_since(*, session: Session, page_id: str, version: int) -> bool:
    """Whether every version of the page after ``version`` is the user's own save in Cowork. An edit of the file counts
    as another's, since anyone may have made it."""
    actors = session.exec(
        select(PageVersionRow.actor).where(PageVersionRow.page_id == page_id, PageVersionRow.version > version)
    )
    return all(actor["kind"] == "user" for actor in actors)


def agent_state_version(*, session: Session, page_id: str) -> AgentStateVersion | None:
    """The version that shows which lines under State in the User story's newest version are an agent's, or None when no
    agent wrote any there. It is the newest one with ``agent_state_lines`` that the newest version's text comes from: a
    restore holds the text of the version it restored, and any other version that of the one it was saved on, which is
    older than the one before it when the window opened the page before that one landed."""
    versions = {row.version: row for row in session.exec(select(
        PageVersionRow.version, PageVersionRow.agent_state_lines, PageVersionRow.restored_from, PageVersionRow.base_version,
    ).where(PageVersionRow.page_id == page_id))}
    at = max(versions, default=0)
    while (row := versions.pop(at, None)) is not None:
        if row.agent_state_lines is not None:
            return AgentStateVersion(version=row.version, lines=row.agent_state_lines)
        at = row.restored_from or row.base_version or row.version - 1
    return None
