"""Find Factory records from Cowork's search box: the signed-in desktop user's own, and in org mode the ones of every
project the caller sees. A message stays with the person whose agents exchanged it. No column a search reads holds the
words someone typed to an agent, except a work item's title."""

from typing import Annotated, Literal, get_args

from fastapi import APIRouter, Depends, Request
from pydantic import AwareDatetime, BaseModel, Field
from sqlalchemy import CTE, and_, case, func, or_, select, tuple_
from sqlalchemy.sql.elements import ColumnElement
from sqlmodel import Session

from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.access import Audience, caller_audience, readable
from cowork.factory.ask_records import NONBLOCKING_ASK_KINDS, AskKind, Harness
from cowork.factory.cloud import FactoryCaller, learn_callers_teams, run_factory_read
from cowork.factory.contract import LaunchMode
from cowork.factory.deleted_projects import deleted_project_coordinators
from cowork.factory.findings_document import findings_page_id, latest_contributors
from cowork.factory.launch_frame import SplitOwner, approved_split_parts
from cowork.factory.library import page_writer_name, project_labels
from cowork.factory.library_contracts import IMAGE_KIND, PageKind
from cowork.factory.library_listing import listed
from cowork.factory.dialect import json_seq, on_postgresql
from cowork.factory.library_text_index import contains, folded_needle, page_text_matches
from cowork.factory.mail import OUTSIDE_RECIPIENT_PREFIX, USER_RECIPIENT
from cowork.factory.measurement_contracts import Effort
from cowork.factory.models import (
    AskRow, FactorySessionRow, FactoryWorkItemMember, FactoryWorkItemRow, LibraryPageRow, MailMessage, PageVersionRow,
)
from cowork.factory.queued_starts import waiting_by_themselves
from cowork.factory.reply_waits import items_waiting_for_reply
from cowork.factory.session_state import SessionState, StateGroup, state_group
from cowork.factory.snapshot import handoffs_under_way
from cowork.factory.stage_steps import CUSTOMIZABLE_STAGES, FACTORY_STOPS, StageStep, default_steps
from cowork.factory.start_routes import start_owner
from cowork.factory.work_item_contracts import (
    CLOSED_WORK_ITEM_STATES, SHORT_WORK_ITEM_ID_CHARS, FlowAgent, ItemType, WorkItemState, WorkKind,
)
from cowork.factory.write_path import read_transaction

# The desktop mirrors the route and these four hit kinds.
FACTORY_SEARCH_PATH = "/api/v1/search/factory"
_GROUP_LIMIT = 25
# A session-close prompt still needs the user's answer while its agent keeps running.
SEARCH_BLOCKING_ASK_KINDS = frozenset(get_args(AskKind)) - NONBLOCKING_ASK_KINDS | {"session_close"}


class _Hit(BaseModel):
    id: str
    title: str
    project_id: str | None = None
    project_name: str | None = None


class WorkItemHit(_Hit):
    type: Literal["work_item"] = "work_item"
    item_type: ItemType
    state: WorkItemState
    work_kind: WorkKind | None
    flow_step: FlowAgent | None
    agent_step: str | None
    #: The label that the agent's skill or its kind's declares for ``agent_step``, or renames Factory's step to; None
    #: at a step under Factory's name, which the window holds.
    agent_step_label: str | None = None
    needs_you: bool
    running: bool
    created_at: AwareDatetime
    updated_at: AwareDatetime
    snoozed_until: AwareDatetime | None


class AgentHit(_Hit):
    type: Literal["agent"] = "agent"
    work_item_title: str | None
    harness: Harness
    #: Claude Code only: which Claude path the agent's stored pick runs on. None when the pick names none.
    launch_mode: LaunchMode | None
    model: str | None
    effort: Effort | None
    state: SessionState
    group: StateGroup


class PageHit(_Hit):
    type: Literal["page"] = "page"
    kind: PageKind
    #: An image's path relative to its Library folder, so the window can tell identical file names apart.
    path: str | None = Field(default=None, exclude_if=lambda value: value is None)
    writer: FlowAgent | None
    writer_name: str | None = None
    writer_is_user: bool = False
    work_item_title: str | None


class MessageHit(_Hit):
    type: Literal["message"] = "message"
    sender_id: str
    sender_name: str
    recipient_name: str | None
    #: ``claude_session`` when ``recipient_name`` names a Claude Code session Cowork doesn't host, which can hold any
    #: name, ``USER_RECIPIENT`` included. None for the user and for an agent, as in the message history's
    #: ``to_fallback`` (``mail_history``).
    recipient_fallback: Literal["claude_session"] | None = None
    work_item_title: str | None
    created_at: AwareDatetime


FactorySearchHit = Annotated[WorkItemHit | AgentHit | PageHit | MessageHit, Field(discriminator="type")]


class FactorySearchResponse(BaseModel):
    results: list[FactorySearchHit]


_items = FactoryWorkItemRow.__table__.c
_sessions = FactorySessionRow.__table__
_members = FactoryWorkItemMember.__table__
_RUNNING_STATES = tuple(state for state in get_args(SessionState) if state_group(state=state) in {"working", "needs_you"})
# An agent in these states waits on the user: on a trust or approval prompt in its terminal, or on a blocking ask.
_NEEDS_YOU_STATES = tuple(state for state in get_args(SessionState) if state_group(state=state) == "needs_you")


def _item_link(*, author: ColumnElement, project: ColumnElement, item_id: ColumnElement, include_membership: bool = False):
    # The stored ID is the work item's primary key. An agent whose projection names no work item takes its
    # membership row's.
    if include_membership:
        item_id = case((item_id.is_(None), _members.c.work_item_id), else_=item_id)
    return and_(_items.id == item_id, _items.owner_user_id == author, _items.project_id == project)


def _id_match(*, item_id: ColumnElement, needle: str) -> ColumnElement[bool]:
    """Whether ``needle`` is exactly the work item's full ID or its short ID. No other prefix matches, so a
    query such as ``3`` finds work items by their titles alone. No ID holds a NUL character, and PostgreSQL
    refuses one in a bound text value, so such a needle matches no ID. The answer for it is ``IS NULL`` on the ID,
    never true, and not a constant, which both databases refuse in the ORDER BY that ranks exact IDs first."""
    if "\x00" in needle:
        return item_id.is_(None)
    if len(needle) == SHORT_WORK_ITEM_ID_CHARS:
        return func.substr(item_id, 1, SHORT_WORK_ITEM_ID_CHARS) == needle
    return item_id == needle


def _declared_step_labels(*, session: Session, authors: dict[str, str], hits: list[WorkItemHit]) -> dict[str, str | None]:
    """The label of each hit's ``agent_step`` by the hit's id, from the steps that the launch of its current agent
    pinned. ``authors`` holds each hit's author by the hit's id. One read covers every hit, and none runs while each
    hit is at a step whose name nobody can change. The split plans of the agents in a part take one more read."""
    declared = {
        hit.id: hit for hit in hits if hit.flow_step in CUSTOMIZABLE_STAGES and hit.agent_step is not None
        and hit.agent_step not in FACTORY_STOPS
    }
    if not declared:
        return {}
    projection = _sessions.c.projection
    item_id = projection["work_item_id"].as_string()
    ask = AskRow.__table__.c
    part_label = select(ask.proposal["part_label"].as_string()).where(
        ask.launch_session_id == _sessions.c.session_id, ask.proposal["part_label"].as_string().is_not(None),
    ).limit(1).scalar_subquery()
    agents = session.execute(select(
        item_id.label("item_id"), _sessions.c.project_id, projection["flow_agent"].as_string().label("flow_agent"),
        projection["stage_steps"].label("stage_steps"), part_label.label("part_label"), _sessions.c.user_id,
    ).where(
        _sessions.c.user_id.in_(sorted(set(authors.values()))), item_id.in_(list(declared)),
    ).order_by(json_seq(projection["launch_seq"]).nulls_first())).all()
    in_parts = {agent.item_id for agent in agents if agent.stage_steps is None and agent.part_label is not None}
    split_parts = approved_split_parts(session=session, work_item_ids=in_parts) if in_parts else {}
    labels: dict[str, str | None] = {}
    for agent in agents:
        hit = declared[agent.item_id]
        if (agent.project_id, agent.flow_agent, agent.user_id) != (hit.project_id, hit.flow_step, authors[hit.id]):
            continue
        if agent.stage_steps is None and agent.part_label in split_parts.get(
            SplitOwner(agent.user_id, hit.project_id, hit.id), ()
        ):
            # A part of a split Build pins no steps, and the Build that owns the split reports them.
            continue
        steps = ([StageStep.model_validate(step) for step in agent.stage_steps] if agent.stage_steps
                 else default_steps(hit.flow_step, hit.work_kind))
        # A start clears the work item's step, so the newest launch that holds it is the one that reported it.
        labels.update({hit.id: step.label for step in steps if step.id == hit.agent_step})
    return labels


def _work_items(*, session: Session, owner: str, audience: Audience | None, needle: str) -> list[WorkItemHit]:
    """The work items whose title or ID matches. Another person's never needs ``owner``, and its snooze is that
    person's own."""
    item = _items
    ask = AskRow.__table__
    agent = _sessions.c
    flow_agent = agent.projection["flow_agent"].as_string()
    # A sub-session runs beside the stages: its own row in the side bar carries its ask, and its work item stays put.
    of_sub_session = func.coalesce(flow_agent, "") == "sub_session"
    # Inbox assigns an ask without an explicit item to its own agent's work item.
    ask_item_id = func.coalesce(ask.c.work_item_id, agent.projection["work_item_id"].as_string())
    waits = select(ask.c.project_id, ask_item_id).select_from(
        ask.outerjoin(_sessions, and_(
            agent.session_id == ask.c.session_id, agent.user_id == ask.c.user_id, agent.project_id == ask.c.project_id,
        ))
    ).where(
        ask.c.user_id == owner, ask.c.state == "open", ask_item_id.is_not(None),
        ask.c.kind.in_(SEARCH_BLOCKING_ASK_KINDS), ~of_sub_session,
        # A Start that waits by itself for its folder asks nothing of the person.
        ask.c.ask_id.not_in(waiting_by_themselves(session=session, owner=owner)),
    )
    blocking = tuple_(item.project_id, item.id).in_(waits)
    # Build account-scoped lists of projected and joined items, then match each work
    # item by project and ID without scanning its agents again.
    agent_state = agent.projection["state"].as_string()
    active = select(
        agent.project_id, agent.projection["work_item_id"].as_string().label("projected_id"),
        _members.c.work_item_id.label("joined_id"), agent_state.label("state"), agent.user_id,
        of_sub_session.label("sub_session"),
    ).select_from(_sessions.outerjoin(_members, _members.c.session_id == agent.session_id)).where(
        # The account filter is defense in depth: a launch already refuses another account's work item
        # (launches.approved_launch). The side bar's snapshot (snapshot.read_factory_state) scopes agents in org mode alone.
        readable(audience=audience, reader=owner, author=agent.user_id, project_id=agent.project_id),
        agent_state.in_(_RUNNING_STATES),
    ).cte("active_agents")
    needs_you_agents = select(active).where(
        active.c.user_id == owner, active.c.state.in_(_NEEDS_YOU_STATES), ~active.c.sub_session,
    ).cte("needs_you_agents")

    def has_agent(*, agents: CTE) -> ColumnElement[bool]:
        return or_(
            tuple_(item.project_id, item.id).in_(select(agents.c.project_id, agents.c.projected_id).where(agents.c.projected_id.is_not(None))),
            tuple_(item.project_id, item.id).in_(select(agents.c.project_id, agents.c.joined_id).where(agents.c.joined_id.is_not(None))),
        )

    # An open item needs the user while it holds a blocking ask or an agent that waits on the user, for a reply too,
    # other than a sub-session's.
    # cowork's src/renderer/cowork/factory/inbox/inboxModel.ts holds the side bar's copy of this rule in
    # buildEntries and workItemStanding: change both together.
    asks_in_reply = item.id.in_(items_waiting_for_reply(session=session, owner=owner))
    needs_you = item.state.not_in(CLOSED_WORK_ITEM_STATES) & (blocking | has_agent(agents=needs_you_agents) | asks_in_reply)
    exact_id = _id_match(item_id=item.id, needle=needle)
    query = select(
        item.id, item.owner_user_id, item.project_id, item.title, item.item_type, item.state, item.work_kind,
        item.flow_step, item.agent_step, item.created_at, item.updated_at, item.snoozed_until,
        needs_you.label("needs_you"), has_agent(agents=active).label("running"),
    ).where(readable(audience=audience, reader=owner, author=item.owner_user_id, project_id=item.project_id), or_(
        contains(session=session, field=item.title, needle=needle), exact_id,
    )).order_by(
        exact_id.desc(), item.updated_at.desc(), item.created_at.desc(), item.id.desc(),
    ).limit(_GROUP_LIMIT)
    rows = session.execute(query).mappings().all()
    hits = [WorkItemHit.model_validate(row) for row in rows]
    authors = {row["id"]: row["owner_user_id"] for row in rows}
    # An item between an answer and its next agent's launch or turn runs as the side bar shows it (buildEntries).
    under_way: set[str] = set()
    for author in sorted(set(authors.values())):
        under_way |= handoffs_under_way(session=session, owner_user_id=author)
    labels = _declared_step_labels(session=session, authors=authors, hits=hits)
    return [hit.model_copy(update={
        "running": hit.running or hit.id in under_way, "agent_step_label": labels.get(hit.id),
        "snoozed_until": hit.snoozed_until if authors[hit.id] == owner else None,
    }) for hit in hits]


def _agents(*, session: Session, owner: str, audience: Audience | None, needle: str) -> list[AgentHit]:
    agent = _sessions.c
    projection = agent.projection
    name = projection["name"].as_string()
    # SQLite sorts an agent with no signal time last in a descending order, and PostgreSQL first unless told.
    last_signal = projection["last_signal_at"].as_string().desc()
    if on_postgresql(session):
        last_signal = last_signal.nulls_last()
    hidden = [row.session_id for row in deleted_project_coordinators(session=session, owner=owner)]
    query = select(
        agent.session_id.label("id"), agent.project_id, name.label("title"), _items.title.label("work_item_title"),
        projection["harness"].as_string().label("harness"), projection["state"].as_string().label("state"),
        projection[("pick", "launch_mode")].as_string().label("launch_mode"),
        projection[("pick", "model")].as_string().label("model"), projection[("pick", "effort")].as_string().label("effort"),
    ).select_from(_sessions.outerjoin(_members, _members.c.session_id == agent.session_id).outerjoin(FactoryWorkItemRow.__table__, _item_link(
        author=agent.user_id, project=agent.project_id, item_id=projection["work_item_id"].as_string(),
        include_membership=True,
    ))).where(readable(
        audience=audience, reader=owner, author=agent.user_id, project_id=agent.project_id,
    ), agent.session_id.not_in(hidden), or_(
        contains(session=session, field=name, needle=needle),
        contains(session=session, field=_items.title, needle=needle),
        _id_match(item_id=_items.id, needle=needle),
    )).order_by(last_signal, agent.session_id).limit(_GROUP_LIMIT)
    return [AgentHit(**row, group=state_group(state=row["state"])) for row in session.execute(query).mappings()]


def _pages(*, session: Session, owner: str, audience: Audience | None, q: str) -> list[PageHit]:
    """The listed pages ``owner`` reads that match ``q`` by their title or the words of their current text
    (``page_text_matches``), newest first, with every image after every note, so images never take a note's place
    under the limit."""
    page = LibraryPageRow.__table__
    first_version = PageVersionRow.__table__.c
    user_authored = select(first_version.page_id).where(
        first_version.page_id == page.c.page_id, first_version.version == 1,
        first_version.actor["kind"].as_string() == "user", first_version.actor["id"].as_string() == owner,
    ).exists()
    query = select(
        page.c.page_id.label("id"), page.c.project_id, page.c.work_item_id, page.c.title, page.c.kind,
        case((page.c.kind == IMAGE_KIND, page.c.path)).label("path"),
        page.c.writer_flow_agent.label("writer"),
        page_writer_name().label("writer_name"), ((page.c.kind == "source") & user_authored).label("writer_is_user"),
        _items.title.label("work_item_title"), _items.line_key, _items.notes_page_id,
    ).select_from(page.outerjoin(FactoryWorkItemRow.__table__, _item_link(
        author=page.c.owner_user_id, project=page.c.project_id, item_id=page.c.work_item_id,
    ))).where(
        readable(audience=audience, reader=owner, author=page.c.owner_user_id, project_id=page.c.project_id), listed(), page.c.kind.not_in(("note", "resume")),
        page_text_matches(session=session, q=q),
    ).order_by(page.c.kind == IMAGE_KIND, page.c.updated_at.desc(), page.c.page_id).limit(_GROUP_LIMIT)
    rows = session.execute(query).mappings().all()
    contributors = latest_contributors(session=session, page_ids=[
        row["id"] for row in rows if row["kind"] == "findings" and row["work_item_id"]
        and row["id"] == findings_page_id(row["work_item_id"], line_key=row["line_key"], notes_page_id=row["notes_page_id"])
    ])
    hits = []
    for row in rows:
        hit = PageHit.model_validate(row)
        if contributor := contributors.get(hit.id):
            _, projection, _ = contributor
            hit.writer, hit.writer_name = projection.get("flow_agent"), projection.get("name")
        hits.append(hit)
    return hits


def _messages(*, session: Session, owner: str, audience: Audience | None, needle: str) -> list[MessageHit]:
    """The messages between ``owner``'s own agents, in the projects ``owner`` still sees."""
    mail = MailMessage.__table__
    sender = _sessions.alias("sender")
    recipient = _sessions.alias("recipient")
    # Only messages with an agent destination in the sender's own account and project
    # can open in Factory. Notices and messages from a Claude Code session Cowork doesn't host have no sending agent.
    # A message to such a session has one, and its recipient column holds that session's name.
    outside = mail.c.to_session.startswith(OUTSIDE_RECIPIENT_PREFIX, autoescape=True)
    query = select(
        mail.c.id, mail.c.project_id, mail.c.subject.label("title"), mail.c.created_at, sender.c.session_id.label("sender_id"),
        sender.c.projection["name"].as_string().label("sender_name"),
        case((mail.c.to_session == USER_RECIPIENT, USER_RECIPIENT),
             (outside, func.substr(mail.c.to_session, len(OUTSIDE_RECIPIENT_PREFIX) + 1)),
             else_=recipient.c.projection["name"].as_string()).label("recipient_name"),
        case((outside, "claude_session"), else_=None).label("recipient_fallback"),
        _items.title.label("work_item_title"),
    ).select_from(mail.join(sender, and_(
        sender.c.session_id == mail.c.from_session, sender.c.user_id == owner, sender.c.project_id == mail.c.project_id,
    )).outerjoin(recipient, and_(
        recipient.c.session_id == mail.c.to_session, recipient.c.user_id == owner, recipient.c.project_id == mail.c.project_id,
    )).outerjoin(_members, _members.c.session_id == sender.c.session_id).outerjoin(FactoryWorkItemRow.__table__, _item_link(
        author=sender.c.user_id, project=mail.c.project_id, item_id=sender.c.projection["work_item_id"].as_string(), include_membership=True,
    ))).where(
        mail.c.user_id == owner, readable(
            audience=audience, reader=owner, author=mail.c.user_id, project_id=mail.c.project_id,
        ), contains(session=session, field=mail.c.subject, needle=needle),
    ).order_by(mail.c.created_at.desc(), mail.c.id).limit(_GROUP_LIMIT)
    return [MessageHit.model_validate(row) for row in session.execute(query).mappings()]


router = APIRouter(dependencies=[Depends(require(FactoryCaller)), Depends(require(WindowProof))])


@router.get(FACTORY_SEARCH_PATH.removeprefix("/api/v1/search"), response_model=FactorySearchResponse)
async def search_factory(*, request: Request, q: str = "") -> FactorySearchResponse:
    owner = start_owner(request=request)
    if not q.strip():
        return FactorySearchResponse(results=[])
    await learn_callers_teams()
    return await run_factory_read(lambda: _search(owner=owner, q=q))


def _search(*, owner: str, q: str) -> FactorySearchResponse:
    with read_transaction(db_uri=get_app_settings().database.uri) as session:
        needle = folded_needle(session=session, text=q.strip())
        audience = caller_audience(session=session)
        results = [
            *_work_items(session=session, owner=owner, audience=audience, needle=needle),
            *_agents(session=session, owner=owner, audience=audience, needle=needle),
            *_pages(session=session, owner=owner, audience=audience, q=q),
            *_messages(session=session, owner=owner, audience=audience, needle=needle),
        ]
        names = project_labels(session=session, project_ids={hit.project_id for hit in results if hit.project_id})
        for hit in results:
            if hit.project_id is not None:
                hit.project_name = names.get(hit.project_id)
        return FactorySearchResponse(results=results)
