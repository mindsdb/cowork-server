"""The project coordinator's suggestion for a work item or a to-do: a kind of work, a model and a depth, with a reason.

The coordinator stores it with ``work_item_suggest`` (``cowork.factory.mcp_tools``) after the person's typed line asks
for it (``send_record_contracts.COORDINATOR_PREPARE_LINE`` and ``COORDINATOR_SUGGEST_LINE``), and in its first turn for
each unstarted work item and open to-do that has none. It leaves out each pick that equals the kind's row. One row
holds each work item's newest suggestion, and it goes with its work item by its foreign key. Storing one opens no ask,
marks nothing New, writes no event, starts no agent and changes no kind, pick or mode: the window reads it in the
snapshot (``SnapshotWorkItem.suggestion``), and only the person's Start applies it.

The one exception is the repositories the coordinator picks for a work item or a to-do. They become its repositories
at once, so its card lists them and Plan gets folders only there, while the person hasn't changed the list: the list
still holds every repository a new work item takes, or the coordinator's previous pick (``_apply_pick``).

With "Suggest each agent's picks" off (``cowork.factory.work_settings``) the sidecar still stores a suggestion and
serves it to ``work_item_get``, but serves none to the window, and a start records none. The notes the coordinator
stores with it for Plan are no pick, so everyone reads them whatever the setting says (``coordinator_notes``). A start of a work item's first
agent with a suggestion records the picks the Start box or Plan's card opened on as the proposer's
``recommended`` (``suggested_recommendation``), so ``records.launch_pick`` tells whether the person took them.
"""

import logging
from collections import defaultdict
from collections.abc import Collection, Sequence
from datetime import UTC, datetime
from typing import NamedTuple, get_args

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from sqlalchemy.exc import SQLAlchemyError
from sqlmodel import Session, col, select

from cowork.factory.ask_records import Harness, Proposal
from cowork.factory.contract import StartHarness
from cowork.factory.events import HarnessPick
from cowork.factory.kind_of_work import resolve_start_prefill
from cowork.factory.kind_pick_contract import CODEX_START_EFFORTS
from cowork.factory.model_menu import model_levels, model_menu
from cowork.factory.models import AskRow, FactoryCoordinatorSuggestionRow, FactoryWorkItemRow
from cowork.factory.notifier import notifier_for
from cowork.factory.session_launches import active_agent_launch_in_transaction, agent_names
from cowork.factory.work_item_contracts import (
    CLOSED_WORK_ITEM_STATES, PR_FIX, CoordinatorSuggestion, Depth, RepositoriesFrom, RepositoriesOutcome, RepositorySelection,
    WorkItem, WorkItemPatch, WorkKind,
)
from cowork.factory.work_item_repositories import UnknownRepositoryName, branchable_repositories, resources_by_name
from cowork.factory.work_items import (
    RepositoriesFixed, WorkItemNotFound, _owned_row, get_work_item_in_transaction, patch_work_item_in_transaction,
)
from cowork.factory.work_settings import work_settings_in_transaction
from cowork.factory.write_path import read_transaction, write_transaction

logger = logging.getLogger(__name__)

#: Every effort a Start pick can name, lowest first, the order a depth reads a model's levels in.
_EFFORTS: tuple[str, ...] = CODEX_START_EFFORTS
#: The efforts a start's proposal keeps as recommended, its own field's type, which refuses a level below ``low``.
_RECOMMENDED_EFFORT: TypeAdapter[str | None] = TypeAdapter(Proposal.model_fields["recommended_effort"].annotation)


class WorkItemSuggestRefused(Exception):
    """A refusal the tool returns as it reads: ``wrong_agent``, ``not_found``, ``not_open``, or ``invalid_argument``
    with Cowork's own hint, never the caller's input."""


def _model_refusal(*, db_uri: str, owner: str, model: str) -> WorkItemSuggestRefused | None:
    menu = model_menu(db_uri=db_uri, owner=owner)
    if menu is None:
        return WorkItemSuggestRefused(
            "invalid_argument: Cowork doesn't know the default harness's model menu yet. Leave model out."
        )
    if model not in menu.ids:
        listed = ", ".join(menu.ids) or "none"
        return WorkItemSuggestRefused(
            "invalid_argument: the model isn't one the default harness's model menu lists. Pick one of "
            f"{listed}, or leave model out."
        )
    return None


class _AppliedPick(NamedTuple):
    outcome: RepositoriesOutcome
    #: Whether the work item's list changed. A pick the list already matches is applied and changes nothing.
    changed: bool


def store_suggestion(
    *, db_uri: str, owner: str, project_id: str, session_id: str, work_item_id: str, work_kind: WorkKind | None,
    model: str | None, depth: Depth | None, reason: str, repositories: list[str] | None = None,
    repositories_from: RepositoriesFrom | None = None, notes: str | None = None,
) -> RepositoriesOutcome | None:
    """Store the coordinator ``session_id``'s suggestion for the owner's work item or to-do in ``project_id``, in
    place of any older one, and ask the window to read the snapshot again. Answers what became of ``repositories``, or
    None for a suggestion that names none.

    Raises ``WorkItemSuggestRefused``, with nothing stored: ``wrong_agent`` for a session that isn't the project's
    current coordinator, the session of its newest open coordinator launch; ``invalid_argument`` for a model the
    default harness's model menu doesn't list, for any model while no menu is known, for Fix my PR, which starts only
    from the Start box, and for a kind other than the one the work item already has; ``not_found`` for a work item
    that is gone or belongs to another project or owner; and ``not_open`` for one that is done, dropped or combined.
    ``invalid_argument`` also names the project's repositories when ``repositories`` names one it lacks or none.
    The write reads the work item and the current coordinator, so the row is stored beside the facts it checked.
    ``repositories``, names as Project settings or owner/name give them, become the work item's or the to-do's own
    while the person hasn't changed its list (``_apply_pick``). Once the user clicked Start (``_started``) they are
    neither applied nor stored: the row keeps the older pick, which the list still holds, so a pick after a failed
    launch doesn't read that list as the person's. A repository no work item can take, such as one with no default
    branch, raises ``WorkItemRepositoryError`` with nothing stored."""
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
        picked = None if repositories is None else _picked_ids(session=session, project_id=project_id, names=repositories)
        previous = session.get(FactoryCoordinatorSuggestionRow, item.id)
        outcome: RepositoriesOutcome | None = None
        changed = False
        if picked is not None and _started(session=session, row=item):
            logger.info("The coordinator's repository pick isn't kept: the user started the work item",
                        extra={"work_item_id": item.id})
            outcome = "started"
            picked = previous.repositories if previous is not None else None
            repositories_from = previous.repositories_from if previous is not None else None
        elif picked is not None:
            outcome, changed = _apply_pick(session=session, owner=owner, row=item, picked=picked, previous=previous)
        # Merged on the work item's id, so a newer suggestion replaces every field of the older one.
        session.merge(FactoryCoordinatorSuggestionRow(
            work_item_id=item.id, work_kind=work_kind, model=model, depth=depth, reason=reason, session_id=session_id,
            stored_at=datetime.now(UTC), repositories=picked,
            repositories_from=repositories_from if picked is not None else None, notes=notes,
        ))
    if changed:
        # The pick changed the work item's repositories, which its event carries.
        notifier_for(db_uri=db_uri).publish()
    else:
        # No event: the suggestion changes nothing the event stream carries, so the window reads the snapshot again.
        notifier_for(db_uri=db_uri).publish_state_change()
    return outcome


def _picked_ids(*, session: Session, project_id: str, names: list[str]) -> list[str]:
    """The resource ids of the repositories ``names`` names, in their order. Raises ``WorkItemSuggestRefused``."""
    try:
        resources = resources_by_name(session=session, project_id=project_id, names=names)
    except UnknownRepositoryName as unknown:
        raise WorkItemSuggestRefused(f"invalid_argument: {unknown}") from None
    if not resources:
        raise WorkItemSuggestRefused(
            "invalid_argument: name at least one repository the work needs, or leave repositories out."
        )
    return [resource.id for resource in resources]


def _started(*, session: Session, row: FactoryWorkItemRow) -> bool:
    """Whether the user's Start of an agent on the work item stands, before or after its launch, so its agents work in
    the repositories its card showed. A launch that failed opens the card again (``ask_broker.reopen_launch_ask``),
    and then no Start stands."""
    return session.exec(select(AskRow.ask_id).where(
        AskRow.user_id == row.owner_user_id, AskRow.work_item_id == row.id, AskRow.kind == "next_agent",
        AskRow.state == "answered", col(AskRow.go_recorded_at).is_not(None),
    ).limit(1)).first() is not None


def _apply_pick(
    *, session: Session, owner: str, row: FactoryWorkItemRow, picked: list[str],
    previous: FactoryCoordinatorSuggestionRow | None,
) -> _AppliedPick:
    """Make ``picked`` the work item's or the to-do's repositories, and say what became of them. A pick doesn't apply to
    Fix my PR, which works in its PR's repository. It applies only while the person hasn't changed the list: the list
    still holds every repository a new work item takes, or the coordinator's previous pick. It applies only until a
    Start makes the work item's branch or a launch prepares its folders (``work_items.RepositoriesFixed``): once the
    branch exists in a repository, only the person takes one off."""
    if row.work_kind == PR_FIX:
        return _AppliedPick("fixed", False)
    held = get_work_item_in_transaction(session=session, owner_user_id=owner, work_item_id=row.id).repositories
    current = [repo.resource_id for repo in held]
    if current == picked:
        return _AppliedPick("applied", False)
    untouched = [resource.id for resource in branchable_repositories(session=session, project_id=row.project_id)]
    if current != untouched and (previous is None or current != previous.repositories):
        logger.info("The coordinator's repository pick waits: the person changed the work item's repositories",
                    extra={"work_item_id": row.id})
        return _AppliedPick("user_changed", False)
    try:
        if any(repo.branch_created_at for repo in held):
            raise RepositoriesFixed
        patch_work_item_in_transaction(
            session=session, owner_user_id=owner, work_item_id=row.id,
            patch=WorkItemPatch(repositories=[RepositorySelection(resource_id=resource_id) for resource_id in picked]),
        )
    except RepositoriesFixed:
        logger.info("The coordinator's repository pick waits: the work item's repositories are fixed",
                    extra={"work_item_id": row.id})
        return _AppliedPick("fixed", False)
    return _AppliedPick("applied", True)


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
            stored_at=row.stored_at, repositories=row.repositories, repositories_from=row.repositories_from,
        )
        for row in rows
    }


def window_suggestions(*, session: Session, owner: str, items: Sequence[WorkItem]) -> dict[str, CoordinatorSuggestion]:
    """The suggestions the window shows: ``suggestions_in_transaction``'s, or none while "Suggest each agent's picks"
    is off. The setting is read only when an item holds a suggestion. A setting that can't be read shows none and
    logs a warning, as the snapshot's open plans do, in a savepoint of its own (``plan_picks.suggests_picks``)."""
    suggestions = suggestions_in_transaction(session=session, owner=owner, items=items)
    if not suggestions:
        return {}
    try:
        with session.begin_nested():
            suggest = work_settings_in_transaction(session=session).suggest_picks
    except (ValidationError, SQLAlchemyError) as error:
        logger.warning(
            "The person's Factory work settings can't be read, so the work items show no coordinator suggestion",
            extra={"error_type": type(error).__name__},
        )
        return {}
    return suggestions if suggest else {}


class StartRecommendation(NamedTuple):
    """The harness, model, effort and Ultracode a start's picks opened on with the coordinator's suggestion in place."""

    #: The row's own harness, which the suggestion never moves.
    harness: Harness
    model: str | None
    effort: str | None
    ultracode: bool


def _depth_effort(*, depth: Depth | None, row_effort: str | None, levels: list[str]) -> str | None:
    """The effort ``depth`` runs the model at, from ``levels``, the model's levels lowest first. Lean: the lowest
    level from ``low`` up. Thorough, and no depth: the row's effort when the model takes it, or else the highest level
    it takes below it. None, the harness's own effort, where no level fits, as for a row on the harness's own
    effort."""
    if depth == "lean":
        return next((effort for effort in levels if _EFFORTS.index(effort) >= _EFFORTS.index("low")), None)
    if row_effort is None or row_effort in levels:
        return row_effort
    if row_effort not in _EFFORTS:
        return None
    below = [effort for effort in levels if _EFFORTS.index(effort) < _EFFORTS.index(row_effort)]
    return below[-1] if below else None


def _recordable_effort(effort: str | None) -> str | None:
    """``effort``, or None, the harness's own effort, for a level the start's proposal can't keep as recommended
    (``Proposal.recommended_effort``), such as ``minimal``."""
    try:
        return _RECOMMENDED_EFFORT.validate_python(effort)
    except ValidationError:
        return None


def suggested_recommendation(
    *, session: Session, db_uri: str, item: WorkItem, opening: HarnessPick | None, opening_kind: WorkKind | None,
) -> StartRecommendation | None:
    """What a start of the work item's first agent opened on with the coordinator's suggestion in place, read in the
    start's write. ``opening`` is the opening the Start box or the card showed, read for ``opening_kind``.

    The suggestion lays its picks over the row of the work item's kind, or of the suggested kind when the item has
    none: ``opening`` when it was read for that kind, and otherwise the kind's row as the Start box's prefill and
    ``work_item_get``'s ``kind_rows`` read it (``kind_of_work.resolve_start_prefill``). So a Start on the picks the
    card showed reads the same whether the card applied the suggested kind first or not. The suggestion never moves
    the row's harness: its model applies only to a row on the harness whose menu listed it, as the window's box
    applies it, and a row on another harness, or a start while no menu is known, keeps the row's model. A depth maps
    onto the levels the row's harness takes for the start's model (``model_menu.model_levels``, ``_depth_effort``),
    and the row's Ultracode stays only on a model that takes Xhigh, as the window launches it (``supportedStartPick``
    in cowork's StartPicks.tsx). An effort the proposal can't keep as recommended records the harness's own.
    None when the work item holds no suggestion, or while "Suggest each agent's picks" is off; a setting that can't
    be read raises, as the Start's own reads do."""
    row = session.get(FactoryCoordinatorSuggestionRow, item.id)
    if row is None or not work_settings_in_transaction(session=session).suggest_picks:
        return None
    kind = item.work_kind or row.work_kind
    if opening is None or opening_kind != kind:
        opening = resolve_start_prefill(
            session=session, owner=item.owner_user_id, project_id=item.project_id, work_kind=kind, mode=item.mode,
        ).prefill
    menu = model_menu(db_uri=db_uri, owner=item.owner_user_id)
    on_menu = menu is not None and menu.harness == opening.harness
    model = row.model if row.model is not None and on_menu else opening.model
    levels = model_levels(session=session, menu=menu, harness=opening.harness, model=model)
    effort = _depth_effort(depth=row.depth, row_effort=opening.effort, levels=levels)
    ultracode = (row.depth != "lean" and opening.harness == "claude_code" and opening.ultracode
                 and "xhigh" in levels)
    return StartRecommendation(
        harness=opening.harness, model=model, effort=_recordable_effort(effort), ultracode=ultracode,
    )


def coordinator_notes(*, session: Session, work_item_ids: Collection[str]) -> dict[str, str]:
    """The coordinator's newest notes on each of these work items, by work item id. They are no pick, so "Suggest each
    agent's picks" hides none of them. A work item with no notes is left out."""
    rows = session.exec(select(FactoryCoordinatorSuggestionRow.work_item_id, FactoryCoordinatorSuggestionRow.notes).where(
        col(FactoryCoordinatorSuggestionRow.work_item_id).in_(work_item_ids),
        col(FactoryCoordinatorSuggestionRow.notes).is_not(None),
    )).all() if work_item_ids else []
    return {work_item_id: notes for work_item_id, notes in rows if notes is not None}


class CoordinatorWords(NamedTuple):
    """What the coordinator stored about a work item."""

    suggestion: CoordinatorSuggestion | None
    notes: str | None


def read_coordinator_words(*, db_uri: str, item: WorkItem) -> CoordinatorWords:
    """The work item's suggestion and notes, whatever "Suggest each agent's picks" says, for ``work_item_get``."""
    with read_transaction(db_uri=db_uri) as session:
        return CoordinatorWords(
            suggestion=suggestions_in_transaction(session=session, owner=item.owner_user_id, items=[item]).get(item.id),
            notes=coordinator_notes(session=session, work_item_ids=[item.id]).get(item.id),
        )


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
