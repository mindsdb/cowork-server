"""The project coordinator's suggestion for a work item or a to-do: a kind of work, a model and a depth, with a reason.

The coordinator stores it with ``work_item_suggest`` (``cowork.factory.mcp_tools``) after the person's typed line asks
for it (``send_record_contracts.COORDINATOR_PREPARE_LINE`` and ``COORDINATOR_SUGGEST_LINE``), and in its first turn for
each open to-do that has none. It leaves out each pick that equals the kind's row. One row holds each work item's newest
suggestion, and it goes with its work item by its foreign key. Storing one opens no ask, marks nothing New, writes no
event, starts no agent and changes no kind, pick or mode: the window reads it in the snapshot
(``SnapshotWorkItem.suggestion``), and only the person's Start applies it.

With "Suggest each agent's picks" off (``cowork.factory.work_settings``) the sidecar still stores a suggestion and
serves it to ``work_item_get``, but serves none to the window, and a start records none. A start of a work item's first
agent with a suggestion records the picks the Start box or Start work's card opened on as the proposer's
``recommended`` (``suggested_recommendation``), so ``records.launch_pick`` tells whether the person took them.
"""

import logging
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import NamedTuple, get_args

from pydantic import BaseModel, ConfigDict, ValidationError
from sqlalchemy.exc import SQLAlchemyError
from sqlmodel import Session, col, select

from cowork.factory.ask_records import SuggestedPicks
from cowork.factory.contract import ClaudeStartEffort, CodexEffort, StartHarness
from cowork.factory.events import HarnessPick
from cowork.factory.kind_of_work import EngineStartEfforts, resolve_start_prefill
from cowork.factory.model_menu import model_menu
from cowork.factory.models import FactoryCoordinatorSuggestionRow
from cowork.factory.notifier import notifier_for
from cowork.factory.session_launches import active_agent_launch_in_transaction, agent_names
from cowork.factory.suggested_picks import suggested_pick
from cowork.factory.work_item_contracts import (
    CLOSED_WORK_ITEM_STATES, PR_FIX, CoordinatorSuggestion, Depth, WorkItem, WorkKind,
)
from cowork.factory.work_items import WorkItemNotFound, _owned_row
from cowork.factory.work_settings import work_settings_in_transaction
from cowork.factory.write_path import read_transaction, write_transaction

logger = logging.getLogger(__name__)

#: The efforts a depth picks from, lowest first: every effort a Start may record as recommended.
_EFFORTS: tuple[str, ...] = get_args(CodexEffort)


class WorkItemSuggestRefused(Exception):
    """A refusal the tool returns as it reads: ``wrong_agent``, ``not_found``, ``not_open``, or ``invalid_argument``
    with Cowork's own hint, never the caller's input."""


def _model_refusal(*, db_uri: str, owner: str, model: str) -> WorkItemSuggestRefused | None:
    menu = model_menu(db_uri=db_uri, owner=owner)
    if menu is None:
        return WorkItemSuggestRefused(
            "invalid_argument: Cowork doesn't know the default harness's model menu yet. Leave model out."
        )
    if model not in menu.models:
        listed = ", ".join(menu.models) or "none"
        return WorkItemSuggestRefused(
            "invalid_argument: the model isn't one the default harness's model menu lists. Pick one of "
            f"{listed}, or leave model out."
        )
    return None


def store_suggestion(
    *, db_uri: str, owner: str, project_id: str, session_id: str, work_item_id: str, work_kind: WorkKind | None,
    model: str | None, depth: Depth | None, reason: str,
) -> None:
    """Store the coordinator ``session_id``'s suggestion for the owner's work item or to-do in ``project_id``, in
    place of any older one, and ask the window to read the snapshot again.

    Raises ``WorkItemSuggestRefused``, with nothing stored: ``wrong_agent`` for a session that isn't the project's
    current coordinator, the session of its newest open coordinator launch; ``invalid_argument`` for a model the
    default harness's model menu doesn't list, for any model while no menu is known, for Fix my PR, which starts only
    from the Start box, and for a kind other than the one the work item already has; ``not_found`` for a work item
    that is gone or belongs to another project or owner; and ``not_open`` for one that is done, dropped or combined.
    The write reads the work item and the current coordinator, so the row is stored beside the facts it checked."""
    with write_transaction(db_uri=db_uri) as session:
        current = active_agent_launch_in_transaction(
            session=session, user_id=owner, project_id=project_id, flow_agent="coordinator",
        )
        if current is None or current.session_id != session_id:
            # A coordinator that a replacement took over from keeps running until it ends, and suggests nothing.
            raise WorkItemSuggestRefused("wrong_agent")
        if model is not None and (refused := _model_refusal(db_uri=db_uri, owner=owner, model=model)) is not None:
            raise refused
        if work_kind == PR_FIX:
            raise WorkItemSuggestRefused(
                "invalid_argument: Fix my PR starts only from the Start box, on the user's own PR. Suggest another kind."
            )
        try:
            item = _owned_row(session=session, owner_user_id=owner, work_item_id=work_item_id)
        except WorkItemNotFound:
            raise WorkItemSuggestRefused("not_found") from None
        if item.project_id != project_id:
            raise WorkItemSuggestRefused("not_found")
        if item.state in CLOSED_WORK_ITEM_STATES:
            raise WorkItemSuggestRefused("not_open")
        if work_kind is not None and item.work_kind is not None and work_kind != item.work_kind:
            raise WorkItemSuggestRefused(
                "invalid_argument: the work item already has a kind of work, which stays. Leave work_kind out."
            )
        fields = dict(
            work_kind=work_kind, model=model, depth=depth, reason=reason, session_id=session_id,
            stored_at=datetime.now(UTC),
        )
        stored = session.get(FactoryCoordinatorSuggestionRow, item.id)
        if stored is None:
            session.add(FactoryCoordinatorSuggestionRow(work_item_id=item.id, **fields))
        else:
            stored.sqlmodel_update(fields)
            session.add(stored)
    # No event: the suggestion changes nothing the event stream carries, so the window reads the snapshot again.
    notifier_for(db_uri=db_uri).publish_state_change()


def suggestions_in_transaction(
    *, session: Session, owner: str, items: Sequence[WorkItem],
) -> dict[str, CoordinatorSuggestion]:
    """The suggestion of each of the owner's ``items`` that holds one, by work item id, read in the caller's
    transaction, with one query for the rows and one name read per project."""
    by_id = {item.id: item for item in items if item.owner_user_id == owner}
    if not by_id:
        return {}
    rows = session.exec(select(FactoryCoordinatorSuggestionRow).where(
        col(FactoryCoordinatorSuggestionRow.work_item_id).in_(list(by_id)),
    )).all()
    sessions_by_project: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        sessions_by_project[by_id[row.work_item_id].project_id].add(row.session_id)
    names = {
        project_id: agent_names(session=session, user_id=owner, project_id=project_id, session_ids=session_ids)
        for project_id, session_ids in sessions_by_project.items()
    }
    return {
        row.work_item_id: CoordinatorSuggestion(
            work_kind=row.work_kind, model=row.model, depth=row.depth, reason=row.reason,
            # A coordinator whose records were deleted keeps its suggestions, named by their session.
            coordinator_name=names[by_id[row.work_item_id].project_id].get(row.session_id, row.session_id),
            stored_at=row.stored_at,
        )
        for row in rows
    }


def window_suggestions(*, session: Session, owner: str, items: Sequence[WorkItem]) -> dict[str, CoordinatorSuggestion]:
    """The suggestions the window shows: ``suggestions_in_transaction``'s, or none while "Suggest each agent's picks"
    is off. The setting is read only when an item holds a suggestion. A setting that can't be read shows none and
    logs a warning, as the snapshot's open plans do."""
    suggestions = suggestions_in_transaction(session=session, owner=owner, items=items)
    if not suggestions:
        return {}
    try:
        suggest = work_settings_in_transaction(session=session).suggest_picks
    except (ValidationError, SQLAlchemyError) as error:
        logger.warning(
            "The person's Factory work settings can't be read, so the work items show no coordinator suggestion",
            extra={"error_type": type(error).__name__},
        )
        return {}
    return suggestions if suggest else {}


class StartRecommendation(NamedTuple):
    """The model, effort and Ultracode a start's picks opened on with the coordinator's suggestion in place."""

    model: str | None
    effort: str | None
    ultracode: bool


def _offered(*, session: Session, harness: str, model: str | None) -> list[str]:
    """The efforts from ``low`` up that ``harness`` takes for ``model``, lowest first. A Codex engine model takes the
    levels its catalog advertises (``kind_of_work.EngineStartEfforts``)."""
    if harness == "claude_code":
        return list(get_args(ClaudeStartEffort))
    if harness == "codex_engine":
        engine = EngineStartEfforts(session)
        return [effort for effort in _EFFORTS if engine.offers(model, effort)]
    # A Codex tab offers every Codex effort, and Anton takes the levels its chosen model takes.
    return list(_EFFORTS)


def _depth_effort(*, depth: Depth | None, row_effort: str | None, offered: list[str]) -> str | None:
    """Lean: the lowest effort ``offered`` holds. Thorough, and no depth: the row's effort, or the highest offered
    below it; an effort below ``low`` counts as the lowest offered, and the harness's own default stays None."""
    if depth == "lean":
        return offered[0] if offered else None
    if row_effort is None or row_effort in offered:
        return row_effort
    if row_effort not in _EFFORTS:
        return offered[0] if offered else None
    below = [effort for effort in offered if _EFFORTS.index(effort) < _EFFORTS.index(row_effort)]
    return below[-1] if below else None


def suggested_recommendation(
    *, session: Session, db_uri: str, owner: str, work_item_id: str, opening: HarnessPick,
) -> StartRecommendation | None:
    """What a start of the work item's first agent opened on with the coordinator's suggestion in place, read in the
    start's write: ``opening`` is the kind's row the Start box or the card showed, and the suggestion lays its model,
    and the effort and Ultracode its depth maps to, over it (``suggested_picks.suggested_pick``). A model the default
    harness's menu listed runs on that harness. None when the work item holds no suggestion, or while "Suggest each
    agent's picks" is off; a setting that can't be read raises, as the Start's own reads do."""
    row = session.get(FactoryCoordinatorSuggestionRow, work_item_id)
    if row is None or not work_settings_in_transaction(session=session).suggest_picks:
        return None
    harness = opening.harness
    if row.model is not None and (menu := model_menu(db_uri=db_uri, owner=owner)) is not None:
        harness = menu.harness
    model = row.model if row.model is not None else (opening.model if harness == opening.harness else None)
    effort = _depth_effort(
        depth=row.depth, row_effort=opening.effort, offered=_offered(session=session, harness=harness, model=model),
    )
    ultracode = row.depth != "lean" and harness == "claude_code" and opening.ultracode
    pick = suggested_pick(
        prefill=opening,
        suggested=SuggestedPicks(
            harness=harness if harness != opening.harness else None, model=model, effort=effort, ultracode=ultracode,
        ),
        suggester_on_mindshub=False,
    )
    return StartRecommendation(model=pick.model, effort=pick.effort, ultracode=pick.ultracode)


def read_suggestion(*, db_uri: str, item: WorkItem) -> CoordinatorSuggestion | None:
    """The work item's suggestion, whatever "Suggest each agent's picks" says, for ``work_item_get``."""
    with read_transaction(db_uri=db_uri) as session:
        return suggestions_in_transaction(session=session, owner=item.owner_user_id, items=[item]).get(item.id)


class KindRowPicks(BaseModel):
    """The picks the Start box opens a kind of work's first agent on, as ``work_item_get`` gives them to the
    coordinator, so its suggestion leaves out each pick that equals them."""

    model_config = ConfigDict(extra="forbid")

    work_kind: WorkKind
    harness: StartHarness
    #: None for the harness's own model.
    model: str | None
    #: None for the harness's own effort.
    effort: str | None
    ultracode: bool


def read_kind_rows(*, db_uri: str, owner: str, project_id: str) -> list[KindRowPicks]:
    """For every kind of work, in ``WorkKind``'s order, the picks the Start box opens its first agent on in the
    project: the kind's row, the project's over the user's, or the defaults below it when the row is gone or can't
    start, read as the Start box's own prefill reads them (``kind_of_work.resolve_start_prefill``)."""
    with read_transaction(db_uri=db_uri) as session:
        rows = []
        for kind in get_args(WorkKind):
            pick = resolve_start_prefill(
                session=session, owner=owner, project_id=project_id, work_kind=kind, mode="manual",
            ).prefill
            rows.append(KindRowPicks(
                work_kind=kind, harness=pick.harness, model=pick.model, effort=pick.effort, ultracode=pick.ultracode,
            ))
        return rows
