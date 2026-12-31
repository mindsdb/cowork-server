"""Store Factory work items and publish each committed change on the local event stream."""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Literal
from uuid import UUID

from sqlalchemy import exists
from sqlalchemy.sql.elements import ColumnElement
from sqlmodel import Session, col, delete, func, or_, select

from cowork.coding.project_models import RepositoryResource
from cowork.factory import measurement_rollup_tables as totals
from cowork.factory.branch_ownership import record_lifetime
from cowork.factory.branch_runs import last_branch_run
from cowork.factory.ask_broker import reopen_launch_ask
from cowork.factory.ask_records import NOT_IN_INBOX, Proposal
from cowork.factory.event_stream import append_in_transaction, commit_work_item_change
from cowork.factory.events import WorkItemChanged, WorkItemChanges, WorkItemCreated
from cowork.factory.findings_document import findings_page_id
from cowork.factory.first_start import reopen_for_kind
from cowork.factory.library import create_work_item_note, ensure_findings_page, publish_auto_log, publish_pending_page
from cowork.factory.models import (
    AskRow,
    FactoryCoordinatorSuggestionRow,
    FactoryEventRow,
    FactorySessionRow,
    FactoryWorkItemMember,
    FactoryWorkItemPrompt,
    FactoryWorkItemRepositoryRow,
    FactoryWorkItemRow,
    LibraryPageRow,
)
from cowork.factory.notifier import notifier_for
from cowork.factory.session_state import INACTIVE_SESSION_STATES
from cowork.factory.work_item_contracts import (
    CLOSED_WORK_ITEM_STATES,
    PR_FIX,
    FlowAgent,
    ItemType,
    Origin,
    RepositorySelection,
    SavedPrompt,
    SourceLink,
    WorkItem,
    WorkItemCreate,
    WorkItemMode,
    WorkItemPatch,
    WorkItemRepository,
    WorkItemState,
    WorkItemSummary,
    WorkKind,
    canonical_work_item_id,
    TitleFrom,
)
from cowork.factory.work_item_repositories import (
    WorkItemProjectNotFound, WorkItemRepositoryError, branchable_repositories, only_repository,
    project_repository_resources, repository_choices, resolve_work_item_repositories, tier_key,
)
from cowork.factory.write_path import read_transaction, startup_sessions, write_transaction


class WorkItemNotFound(LookupError):
    """The requested item is absent or outside the caller's scope."""


class WorkKindFixed(ValueError):
    """The first start fixed the kind the user picked."""


class RepositoriesFixed(ValueError):
    """The selection stays: a repository already has the work item's branch and the change does more than remove ones
    without it, a Start or an Allow once is making the branch, a launch is preparing the folders, or the work item is
    Fix my PR's."""


class PrFixNeedsStart(ValueError):
    """Only the Start box makes a Fix my PR work item, after it checks that the PR is the user's own."""


class BranchConflict(ValueError):
    """The work item already records a different branch."""


class RepositoriesChanged(ValueError):
    """A repository the branch was made in is no longer one of the work item's own."""


class SessionAlreadyJoined(ValueError):
    """A session already belongs to another work item."""


class WorkItemAlreadyStarted(ValueError):
    """A different session already started this work item."""


class NotADraftTodo(ValueError):
    """Start makes a work item of a to-do only while it is a Draft."""


class NoRepositoryLeft(ValueError):
    """Every repository of the work item left its Project, which has others the user can select."""

    def __init__(self) -> None:
        super().__init__("The project no longer has this work item's repositories. Select one to start an agent on it.")


class WorkItemClosed(ValueError):
    """The work item is done, dropped or combined, so it takes no reminder."""


def _owned_row(*, session: Session, owner_user_id: str, work_item_id: str) -> FactoryWorkItemRow:
    if canonical_work_item_id(work_item_id=work_item_id) is None:
        raise WorkItemNotFound
    row = session.get(FactoryWorkItemRow, work_item_id)
    if row is None or row.owner_user_id != owner_user_id:
        raise WorkItemNotFound
    return row


def owned_work_item_id(
    *, session: Session, owner_user_id: str, work_item_id: str, project_id: str | None = None,
) -> str | None:
    """``work_item_id`` when it names one of the owner's work items, in
    ``project_id`` when one is given, or None for any other text."""
    try:
        row = _owned_row(session=session, owner_user_id=owner_user_id, work_item_id=work_item_id)
    except WorkItemNotFound:
        return None
    if project_id is not None and row.project_id != project_id:
        return None
    return row.id


def stored_work_item_id(*, session: Session, work_item_id: str) -> str | None:
    """``work_item_id`` when it names a work item in the store, whichever
    account owns it, or None for any other text."""
    canonical = canonical_work_item_id(work_item_id=work_item_id)
    if canonical is None or session.get(FactoryWorkItemRow, canonical) is None:
        return None
    return canonical


class ListedWorkItem(WorkItem):
    """A work item as ``read_listed_work_items`` lists it."""

    #: The work item's repositories, or None when the read left them unread. An empty list means the work item has
    #: no repository.
    repositories: list[WorkItemRepository] | None


def _read_many[R: WorkItem](
    *, session: Session, rows: list[FactoryWorkItemRow], record: type[R], with_repositories: bool = True,
) -> list[R]:
    """Build each row's ``record`` with one query per child table, whatever the number of rows, and one read of each
    Project's repositories for their tier keys. Without ``with_repositories`` it reads no repository row and no
    Project, and each record's ``repositories`` is None, which only a ``ListedWorkItem`` takes."""
    ids = [row.id for row in rows]
    session_ids: dict[str, list[str]] = {row_id: [] for row_id in ids}
    for work_item_id, session_id in session.exec(
        select(FactoryWorkItemMember.work_item_id, FactoryWorkItemMember.session_id)
        .where(col(FactoryWorkItemMember.work_item_id).in_(ids))
        .order_by(col(FactoryWorkItemMember.id))
    ):
        session_ids[work_item_id].append(session_id)
    repositories: dict[str, list[FactoryWorkItemRepositoryRow]] = {row_id: [] for row_id in ids}
    if with_repositories:
        for repo in session.exec(
            select(FactoryWorkItemRepositoryRow)
            .where(col(FactoryWorkItemRepositoryRow.work_item_id).in_(ids))
            .order_by(col(FactoryWorkItemRepositoryRow.position))
        ):
            repositories[repo.work_item_id].append(repo)
    rollups = {
        key: {"outcome": outcome or "open", "finished_at": finished_at, "took_hours": took,
              "first_estimate_high_hours": high if took is not None else None}
        for key, outcome, finished_at, took, high in session.execute(
            select(totals.items.c.work_item_id, totals.items.c.outcome, totals.items.c.finished_at,
                   totals.items.c.took_hours, totals.items.c.first_estimate["high_hours"].as_float())
            .where(totals.items.c.work_item_id.in_(ids))
        )
    }
    resources = {project_id: _project_resources(session=session, project_id=project_id)
                 for project_id in {row.project_id for row in rows if repositories[row.id]}}
    prompts: dict[str, list[SavedPrompt]] = {row_id: [] for row_id in ids}
    for prompt, work_item_id, session_id in session.exec(
        select(FactoryWorkItemPrompt, FactoryWorkItemMember.work_item_id, FactoryWorkItemMember.session_id)
        .join(FactoryWorkItemMember, col(FactoryWorkItemPrompt.member_id) == col(FactoryWorkItemMember.id))
        .where(col(FactoryWorkItemMember.work_item_id).in_(ids))
        .order_by(col(FactoryWorkItemPrompt.id))
    ):
        prompts[work_item_id].append(SavedPrompt(text=prompt.text, session_id=session_id, saved_at=prompt.saved_at))
    return [
        record.model_validate({
            **row.model_dump(exclude={"first_session_id", "first_launch_id", "line_key",
                                     "cleanup_consent", "dropped_from", "undo_token", "merge_check_due", "lifecycle_receipt", "last_merge_prs", "title_from"}),
            "dropped_from": _dropped_from(row),
            "findings_page_id": (findings_page_id(row.id, line_key=row.line_key, notes_page_id=row.notes_page_id)
                                 if row.item_type == "work_item" else None),
            **rollups.get(row.id, {}),
            "session_ids": session_ids[row.id],
            "repositories": [
                {**repo.model_dump(exclude={"position", "work_item_id", "branch_retired_at", "branch_checkout", "branch_generation", "retired_tip", "retired_remote", "retired_remote_tip", "branch_ownership_intervals"}),
                 # The tier selected with the repository, while the Project's repository still names it.
                 "tier_key": repo.tier_key if repo.tier_key == tier_key(
                     resource=resources[row.project_id].get(repo.resource_id), repo=repo.repo) else None}
                for repo in repositories[row.id]
            ] if with_repositories else None,
            "prompts": prompts[row.id],
        })
        for row in rows
    ]


def _project_resources(*, session: Session, project_id: str) -> dict[str, RepositoryResource]:
    """The Project's repositories by resource id, or none for a Project this store no longer holds."""
    try:
        return project_repository_resources(session=session, project_id=project_id)
    except WorkItemProjectNotFound:
        return {}


def _read(*, session: Session, row: FactoryWorkItemRow) -> WorkItem:
    return _read_many(session=session, rows=[row], record=WorkItem)[0]


def _agent_runs() -> ColumnElement[bool]:
    """Whether an agent of the work item still runs, as the close's checks count its agents
    (``work_item_lifecycle._agents``): a session that joined the item, of its owner and Project, whose row names this
    item or none and whose state is not inactive (``INACTIVE_SESSION_STATES``)."""
    projection = col(FactorySessionRow.projection)
    named = projection["work_item_id"].as_string()
    return exists().where(
        col(FactoryWorkItemMember.work_item_id) == col(FactoryWorkItemRow.id),
        col(FactorySessionRow.session_id) == col(FactoryWorkItemMember.session_id),
        col(FactorySessionRow.user_id) == col(FactoryWorkItemRow.owner_user_id),
        col(FactorySessionRow.project_id) == col(FactoryWorkItemRow.project_id),
        or_(named.is_(None), named == col(FactoryWorkItemRow.id)),
        projection["state"].as_string().not_in(sorted(INACTIVE_SESSION_STATES)),
    )


def read_listed_work_items(
    *, session: Session, belongs: ColumnElement[bool], with_repositories: bool, with_dropped: bool, only: str | None = None,
) -> list[ListedWorkItem]:
    """The work items ``belongs`` picks, oldest first by creation time and then by ID, read in the caller's transaction.
    Without ``with_dropped`` it leaves out each work item whose ``closed_reason`` is ``dropped``, whose
    ``pending_close`` is null and none of whose agents still runs. A dropped item with a ``pending_close`` stays,
    since the window finishes that close from it, and so does one whose agent still runs, which the Inbox keeps In
    progress until the close ends that agent. Without ``with_repositories`` each record's ``repositories`` is None,
    since the read left them unread (``_read_many``). ``only`` reads the one work item with that ID."""
    query = select(FactoryWorkItemRow).where(belongs)
    if only is not None:
        query = query.where(FactoryWorkItemRow.id == only)
    if not with_dropped:
        # The close writes ``state`` and ``closed_reason`` together, and Reopen clears ``closed_reason``. The drop
        # clears ``pending_close`` and leaves its agents running until the close ends them.
        query = query.where(or_(
            col(FactoryWorkItemRow.closed_reason).is_(None),
            col(FactoryWorkItemRow.closed_reason) != "dropped",
            col(FactoryWorkItemRow.pending_close).is_not(None),
            _agent_runs(),
        ))
    rows = list(session.exec(query.order_by(col(FactoryWorkItemRow.created_at), col(FactoryWorkItemRow.id))))
    return _read_many(session=session, rows=rows, record=ListedWorkItem, with_repositories=with_repositories)


def _add_repositories(
    *, session: Session, row: FactoryWorkItemRow, repositories: list[WorkItemRepository]
) -> None:
    session.add_all([
        FactoryWorkItemRepositoryRow(work_item_id=row.id, position=position, **repo.model_dump())
        for position, repo in enumerate(repositories)
    ])


def create_work_item_in_transaction(
    *, session: Session, owner_user_id: str, project_id: str, item: WorkItemCreate, branch: str | None = None,
    item_type: ItemType = "work_item", flow_step: FlowAgent | None = "start_work", origin: Origin | None = None,
    mode: WorkItemMode = "manual", title_from: TitleFrom = "person", leave_out_unusable_repositories: bool = False,
) -> WorkItem:
    """``branch`` names an existing branch the work item takes at its first writer's start, as Fix my PR's PR head.
    A Fix my PR item needs it, and its kind is fixed from the start. A to-do is a Draft with no flow step, which
    keeps where it came from in ``origin``. ``mode`` is the mode the work item or the to-do starts in
    (``kind_of_work.starting_mode``). ``title_from`` says who the title came from.
    ``leave_out_unusable_repositories`` makes the item without a repository it can't take rather than refuse
    (``resolve_work_item_repositories``)."""
    if (item.work_kind == PR_FIX) != (branch is not None):
        raise PrFixNeedsStart
    repositories = resolve_work_item_repositories(
        session=session, project_id=project_id, selection=item.repositories,
        leave_out_unusable=leave_out_unusable_repositories,
    )
    # The Project resolver accepts UUID spellings the renderer can normalize.
    # Store its canonical id, as the launch scope does.
    canonical_project_id = str(UUID(project_id))
    now = datetime.now(UTC)
    row = FactoryWorkItemRow(
        owner_user_id=owner_user_id, project_id=canonical_project_id,
        title=item.title, title_from=title_from, work_kind=item.work_kind, work_kind_fixed=item.work_kind == PR_FIX, priority=item.priority,
        due=item.due, branch=branch,
        sources=[source.model_dump(mode="json") for source in item.sources],
        origin=origin.model_dump(mode="json") if origin is not None else None,
        item_type=item_type, state="draft", flow_step=flow_step, mode=mode,
        parts=[], prs=[], combined_from=[], created_at=now, updated_at=now,
    )
    session.add(row)
    session.flush()
    _add_repositories(session=session, row=row, repositories=repositories)
    create_work_item_note(session=session, row=row, text=item.text)
    record = _read(session=session, row=row)
    if record.item_type == "work_item":
        ensure_findings_page(session=session, item=record, at=now)
    append_in_transaction(session=session, event=WorkItemCreated(
        user_id=owner_user_id, project_id=record.project_id, work_item_id=record.id, data=record,
    ))
    return record


def start_todo_in_transaction(
    *, session: Session, owner_user_id: str, work_item_id: str, project_id: str, item: WorkItemCreate,
    branch: str | None = None, mode: WorkItemMode = "manual",
) -> WorkItem:
    """Make the owner's Draft to-do in ``project_id`` the work item ``item`` describes, in place: its kind of work,
    ``branch`` and ``mode``, and Start work as its flow step. The to-do keeps its title, note and comments, since
    ``item``'s title is the Start text's, and its sources come before the new ones. Where ``item`` names no
    repositories, it also keeps its own that a work item can still take (``branchable_repositories``), on their base
    branches. With none of those left, as for a to-do captured before the Project had a repository, it takes the
    Project's, as a new work item does. Where an agent of its kind may make a branch (``handoffs.may_make_branch``),
    it takes only a Project's single one (``only_repository``). Raises ``NoRepositorySelected`` with nothing written
    when such a Project has several, or ``WorkItemRepositoryError`` with what the person must fix when no work item can
    take any of them. Also raises ``WorkItemNotFound`` for an item another owner has or one in another Project, and
    ``NotADraftTodo``."""
    from cowork.factory.handoffs import may_make_branch

    if (item.work_kind == PR_FIX) != (branch is not None):
        raise PrFixNeedsStart

    def apply(db: Session, row: FactoryWorkItemRow) -> None:
        if row.project_id != str(UUID(project_id)):
            raise WorkItemNotFound
        if row.item_type != "todo" or row.state != "draft":
            raise NotADraftTodo
        selection = item.repositories
        if selection is None:
            takeable = {resource.id for resource in branchable_repositories(session=db, project_id=project_id)}
            selection = [
                RepositorySelection(resource_id=repo.resource_id, base_branch=repo.base_branch)
                for repo in _read(session=db, row=row).repositories if repo.resource_id in takeable
            ] or None
        if selection is None and may_make_branch(item.work_kind):
            choices = repository_choices(session=db, project_id=project_id)
            if choices.problems and not choices.usable:
                raise WorkItemRepositoryError(". ".join(choices.problems))
            repositories = only_repository(session=db, project_id=project_id)
        else:
            repositories = resolve_work_item_repositories(session=db, project_id=project_id, selection=selection)
        sources = {(source["provider"], source["ref"].casefold()): source for source in row.sources}
        for source in item.sources:
            sources.setdefault((source.provider, source.ref.casefold()), source.model_dump(mode="json"))
        row.item_type, row.flow_step, row.mode = "work_item", "start_work", mode
        row.work_kind, row.work_kind_fixed = item.work_kind, item.work_kind == PR_FIX
        row.branch, row.sources = branch, list(sources.values())
        db.exec(delete(FactoryWorkItemRepositoryRow).where(FactoryWorkItemRepositoryRow.work_item_id == row.id))
        _add_repositories(session=db, row=row, repositories=repositories)

    started = _change_in_transaction(session=session, owner_user_id=owner_user_id, work_item_id=work_item_id, apply=apply)
    ensure_findings_page(session=session, item=started, at=datetime.now(UTC))
    return started


def create_work_item(*, db_uri: str, owner_user_id: str, project_id: str, item: WorkItemCreate) -> WorkItem:
    with write_transaction(db_uri=db_uri) as session:
        created = create_work_item_in_transaction(
            session=session, owner_user_id=owner_user_id, project_id=project_id, item=item,
        )
    notifier_for(db_uri=db_uri).publish()
    assert created.notes_page_id is not None
    publish_pending_page(db_uri=db_uri, page_id=created.notes_page_id)
    if created.findings_page_id is not None:
        publish_pending_page(db_uri=db_uri, page_id=created.findings_page_id)
    return created


def get_work_item_in_transaction(*, session: Session, owner_user_id: str, work_item_id: str) -> WorkItem:
    row = _owned_row(session=session, owner_user_id=owner_user_id, work_item_id=work_item_id)
    return _read(session=session, row=row)


def adopt_existing_findings(*, db_uri: str) -> None:
    """Give older work items their shared page before pending Library files are published at startup."""
    with startup_sessions(db_uri=db_uri) as (reader, writer):
        with reader.begin():
            items = reader.exec(select(
                FactoryWorkItemRow.id, FactoryWorkItemRow.line_key, FactoryWorkItemRow.notes_page_id,
            ).where(FactoryWorkItemRow.item_type == "work_item")).all()
            existing = set(reader.exec(select(LibraryPageRow.page_id).where(LibraryPageRow.kind == "findings")))
        for item_id, line_key, note_id in items:
            if findings_page_id(item_id, line_key=line_key, notes_page_id=note_id) in existing:
                continue
            with writer.begin():
                row = writer.get(FactoryWorkItemRow, item_id)
                if row is not None and row.item_type == "work_item":
                    ensure_findings_page(session=writer, item=row, at=datetime.now(UTC))


def first_launch_id_in_transaction(*, session: Session, owner_user_id: str, work_item_id: str) -> str | None:
    """The launch id of the go that started the work item, which is that go's ask id; None for a Draft.
    Raises ``WorkItemNotFound``."""
    return _owned_row(session=session, owner_user_id=owner_user_id, work_item_id=work_item_id).first_launch_id


def get_work_item(*, db_uri: str, owner_user_id: str, work_item_id: str) -> WorkItem:
    with read_transaction(db_uri=db_uri) as session:
        return get_work_item_in_transaction(session=session, owner_user_id=owner_user_id, work_item_id=work_item_id)


def get_agent_work_item(
    *, db_uri: str, owner_user_id: str, project_id: str, work_item_id: str, session_id: str, coordinator: bool
) -> WorkItem:
    """The caller supplies the verified launch identity. Ordinary sessions must also have joined."""
    with read_transaction(db_uri=db_uri) as session:
        row = _owned_row(session=session, owner_user_id=owner_user_id, work_item_id=work_item_id)
        if row.project_id != project_id:
            raise WorkItemNotFound
        if not coordinator:
            joined = session.exec(select(FactoryWorkItemMember.id).where(
                FactoryWorkItemMember.work_item_id == row.id,
                FactoryWorkItemMember.session_id == session_id,
            )).first()
            if joined is None:
                raise WorkItemNotFound
        return _read(session=session, row=row)


def list_project_work_items(
    *, db_uri: str, owner_user_id: str, project_id: str, state: WorkItemState | None, limit: int,
) -> list[WorkItemSummary]:
    """The owner's work items in one project, newest first by creation time and
    then by ID, each with its count of open asks and whether the coordinator suggested for it."""
    with read_transaction(db_uri=db_uri) as session:
        query = select(FactoryWorkItemRow).where(
            FactoryWorkItemRow.owner_user_id == owner_user_id, FactoryWorkItemRow.project_id == project_id,
        )
        if state is not None:
            query = query.where(FactoryWorkItemRow.state == state)
        rows = session.exec(query.order_by(
            col(FactoryWorkItemRow.created_at).desc(), col(FactoryWorkItemRow.id).desc(),
        ).limit(limit)).all()
        ids = [row.id for row in rows]
        open_asks = dict(session.exec(
            select(AskRow.work_item_id, func.count()).where(
                AskRow.user_id == owner_user_id, AskRow.project_id == project_id, AskRow.state == "open", NOT_IN_INBOX,
                col(AskRow.work_item_id).in_(ids),
            ).group_by(col(AskRow.work_item_id))
        ).all())
        suggested = set(session.exec(select(FactoryCoordinatorSuggestionRow.work_item_id).where(
            col(FactoryCoordinatorSuggestionRow.work_item_id).in_(ids),
        )).all())
    return [
        WorkItemSummary(
            id=work_item_id, item_type=row.item_type, title=row.title, state=row.state, flow_step=row.flow_step,
            agent_step=row.agent_step, work_kind=row.work_kind, priority=row.priority,
            open_asks=open_asks.get(work_item_id, 0), suggested=work_item_id in suggested,
        )
        for row, work_item_id in zip(rows, ids, strict=True)
    ]


Apply = Callable[[Session, FactoryWorkItemRow], None]


def _changed(
    *, session: Session, owner_user_id: str, work_item_id: str, apply: Apply, reopens_card: bool = True,
) -> tuple[WorkItem, WorkItemChanged | None]:
    """Apply one change to the locked record, and the event that describes it, or None when nothing changed.
    ``reopens_card`` is False for the change a Start click itself makes, whose go stands on the card it answered."""
    row = _owned_row(session=session, owner_user_id=owner_user_id, work_item_id=work_item_id)
    before, title_was_from = _read(session=session, row=row), row.title_from
    apply(session, row)
    after = _read(session=session, row=row)
    if before == after:
        return before, None
    row.updated_at = datetime.now(UTC)
    after = after.model_copy(update={"updated_at": row.updated_at})
    if before.work_kind != after.work_kind:
        from cowork.factory.measurement_rollups import update_work_item_rollup

        update_work_item_rollup(session=session, work_item_id=after.id, values={"work_kind": after.work_kind})
        if after.state == "draft":
            # A Draft's first start opens again on the new kind, or on Start work when the kind was cleared.
            reopen_for_kind(session=session, item=after)
    elif reopens_card and before.repositories != after.repositories and after.state in ("draft", "in_progress"):
        # The first start opens again on the new repositories, so its card names the folders the first agent gets. A
        # work item whose first launch failed is In progress, and one whose first agent started has no such card left.
        reopen_for_kind(session=session, item=after, reason="repositories_changed")
    if before.state != after.state and after.state in CLOSED_WORK_ITEM_STATES:
        # The work is finished, so mark each MindsHub-served member's total due.
        from cowork.factory.mindshub_reads import mark_work_item_reads_due

        mark_work_item_reads_due(session=session, work_item_id=work_item_id)
    if (before.state in CLOSED_WORK_ITEM_STATES) != (after.state in CLOSED_WORK_ITEM_STATES):
        # A close starts the days its branches' cloud volumes stay, and a reopen or Undo clears the date.
        from cowork.factory.branch_volumes import update_delete_dates

        update_delete_dates(session=session, work_item_id=work_item_id, now=row.updated_at)
    old, new = before.model_dump(mode="json"), after.model_dump(mode="json")
    changes = {field: {"old": old[field], "new": value} for field, value in new.items() if old[field] != value}
    if "title" in changes and row.title_from == "source":
        changes["title_from"] = {"old": title_was_from, "new": row.title_from}
    return after, WorkItemChanged(
        user_id=owner_user_id, project_id=row.project_id, work_item_id=work_item_id,
        data=WorkItemChanges.model_validate(changes),
    )


def _change(*, db_uri: str, owner_user_id: str, work_item_id: str, apply: Apply) -> WorkItem:
    return commit_work_item_change(db_uri=db_uri, change=lambda session: _changed(
        session=session, owner_user_id=owner_user_id, work_item_id=work_item_id, apply=apply,
    ))


def _change_in_transaction(
    *, session: Session, owner_user_id: str, work_item_id: str, apply: Apply, reopens_card: bool = True,
) -> WorkItem:
    """Apply one change and append its event in the caller's write. The caller notifies after its commit."""
    record, event = _changed(
        session=session, owner_user_id=owner_user_id, work_item_id=work_item_id, apply=apply, reopens_card=reopens_card,
    )
    if event is not None:
        append_in_transaction(session=session, event=event)
    return record


def record_no_ticket_in_transaction(*, session: Session, owner_user_id: str, work_item_id: str) -> WorkItem:
    """Record the first choice and its activity event in the same transaction as the ticket answer."""
    def choose(db: Session, row: FactoryWorkItemRow) -> None:
        if row.no_ticket_at is None:
            row.no_ticket_by = owner_user_id
            row.no_ticket_at = datetime.now(UTC)

    return _change_in_transaction(session=session, owner_user_id=owner_user_id, work_item_id=work_item_id, apply=choose)


def add_linear_source_in_transaction(
    *, session: Session, owner_user_id: str, work_item_id: str, source: SourceLink,
) -> WorkItem:
    """Attach the created ticket and record the change in the provider receipt's write."""
    def attach(db: Session, row: FactoryWorkItemRow) -> None:
        if not any(link["provider"] == "linear" and link["ref"] == source.ref for link in row.sources):
            row.sources = [*row.sources, source.model_dump(mode="json")]

    return _change_in_transaction(session=session, owner_user_id=owner_user_id, work_item_id=work_item_id, apply=attach)


def _set_title(*, session: Session, row: FactoryWorkItemRow, title: str, title_from: TitleFrom) -> None:
    """The one place that changes a work item's title once it exists. Its note page takes the same title. File names
    stay as they were made."""
    row.title, row.title_from = title, title_from
    note = session.get(LibraryPageRow, row.notes_page_id) if row.notes_page_id is not None else None
    if note is not None:
        note.title = title


def take_ticket_title_in_transaction(
    *, session: Session, owner_user_id: str, work_item_id: str, title: str,
) -> WorkItem:
    """Title the work item after the ticket Plan created for it, in the write that records the ticket. A title a
    person gave stays."""
    def apply(db: Session, row: FactoryWorkItemRow) -> None:
        if row.title_from != "person":
            _set_title(session=db, row=row, title=title, title_from="source")

    return _change_in_transaction(session=session, owner_user_id=owner_user_id, work_item_id=work_item_id, apply=apply)


def settle_source_title_in_transaction(
    *, session: Session, owner_user_id: str, work_item_id: str, source: SourceLink, title: str | None,
) -> None:
    """Give the work item its first source's title, read after it was made. None keeps the title and ends the wait,
    since the source has none to give. Nothing changes when the work item closed, took another title or got another
    first source since the read."""
    def apply(db: Session, row: FactoryWorkItemRow) -> None:
        if (row.title_from != "text" or row.state in CLOSED_WORK_ITEM_STATES
                or not row.sources or SourceLink.model_validate(row.sources[0]) != source):
            return
        if title is None:
            row.title_from = "source"
        else:
            _set_title(session=db, row=row, title=title, title_from="source")

    _change_in_transaction(session=session, owner_user_id=owner_user_id, work_item_id=work_item_id, apply=apply)


def _snooze(until: datetime | None) -> Apply:
    def apply(db: Session, row: FactoryWorkItemRow) -> None:
        if until is not None and row.state in CLOSED_WORK_ITEM_STATES:
            raise WorkItemClosed
        row.snoozed_until = until

    return apply


def set_snooze(*, db_uri: str, owner_user_id: str, work_item_id: str, until: datetime | None) -> WorkItem:
    """Remind the user about the work item at ``until``, or clear the reminder with None. A closed work item takes
    no reminder (``WorkItemClosed``), and None always clears."""
    return _change(db_uri=db_uri, owner_user_id=owner_user_id, work_item_id=work_item_id, apply=_snooze(until))


def set_snooze_in_transaction(
    *, session: Session, owner_user_id: str, work_item_id: str, until: datetime | None,
) -> WorkItem:
    """``set_snooze`` in the caller's write: a reminder that came due, or a new ask that brings the item back."""
    return _change_in_transaction(
        session=session, owner_user_id=owner_user_id, work_item_id=work_item_id, apply=_snooze(until),
    )


def report_agent_step(*, session: Session, item: WorkItem, agent_step: str) -> WorkItem:
    """Publish a validated progress report in the same write that checked its caller."""
    def apply(db: Session, row: FactoryWorkItemRow) -> None:
        row.agent_step = agent_step

    return _change_in_transaction(session=session, owner_user_id=item.owner_user_id, work_item_id=item.id, apply=apply)


def set_agent_kind_pick(*, session: Session, item: WorkItem, work_kind: WorkKind) -> WorkItem:
    """Set an agent's pick of the kind on a work item that has none, in the caller's write. The pick stays open to
    the user's Change until the agent after Start work starts, and a kind already there stays."""
    def apply(db: Session, row: FactoryWorkItemRow) -> None:
        if row.work_kind is None:
            row.work_kind = work_kind

    return _change_in_transaction(session=session, owner_user_id=item.owner_user_id, work_item_id=item.id, apply=apply)


def record_part_branch(*, session: Session, item: WorkItem, label: str, branch: str) -> WorkItem:
    """Record the part's branch after every selected repository has its checkout."""
    def apply(db: Session, row: FactoryWorkItemRow) -> None:
        row.parts = [dict(part, branch=branch) if part["label"] == label else part for part in row.parts]

    return _change_in_transaction(session=session, owner_user_id=item.owner_user_id, work_item_id=item.id, apply=apply)


def patch_work_item(*, db_uri: str, owner_user_id: str, work_item_id: str, patch: WorkItemPatch) -> WorkItem:
    changed = _change(db_uri=db_uri, owner_user_id=owner_user_id, work_item_id=work_item_id, apply=_patch(patch=patch))
    if {"work_kind", "repositories"} & patch.model_fields_set:
        # A new kind or new repositories open the work item's waiting next-agent asks again, and a go Auto recorded
        # among them adds a line to the work item's decision log in the patch's write (``reopen_launch_ask``).
        publish_auto_log(db_uri=db_uri, owner_user_id=owner_user_id, work_item_id=work_item_id)
    return changed


def patch_work_item_in_transaction(
    *, session: Session, owner_user_id: str, work_item_id: str, patch: WorkItemPatch,
) -> WorkItem:
    """``patch_work_item`` in the caller's write, which notifies after its commit. It raises the same refusals."""
    return _change_in_transaction(
        session=session, owner_user_id=owner_user_id, work_item_id=work_item_id, apply=_patch(patch=patch),
    )


def _patch(*, patch: WorkItemPatch) -> Apply:
    def apply(session: Session, row: FactoryWorkItemRow) -> None:
        kind_changed = "work_kind" in patch.model_fields_set and row.work_kind != patch.work_kind
        draft = row.state == "draft" or _reopens_as_draft(row)
        if kind_changed and patch.work_kind is None and (row.work_kind_fixed or not draft):
            # Only a work item no agent has started goes back to having no kind, as an Undo of a coordinator's kind
            # row sends it. Once an agent starts, the kind decides the agents that follow.
            raise WorkKindFixed
        if kind_changed and (row.work_kind_fixed or (row.state in CLOSED_WORK_ITEM_STATES and not draft)
                             or (not draft and patch.work_kind == "pr_review")):
            # Close withdrew a started work item's waiting cards, so none could take a new kind, and PR review's
            # flow has no Start work, so a started work item can't become one.
            raise WorkKindFixed
        if "work_kind" in patch.model_fields_set and patch.work_kind == PR_FIX and row.work_kind != PR_FIX:
            raise PrFixNeedsStart
        if kind_changed and not draft:
            # The user's Change is their own pick, so it is fixed at once, as one from the Start box is at the
            # first start. A Draft's kind is fixed by that start, and a pick of the kind already there changes
            # nothing.
            row.work_kind_fixed = True
        if "repositories" in patch.model_fields_set:
            current = _read(session=session, row=row).repositories
            branched = any(repo.branch_created_at for repo in current)
            held = _held_selection(current=current, selection=patch.repositories or []) if branched else None
            repositories = held if held is not None else resolve_work_item_repositories(
                session=session, project_id=row.project_id, selection=patch.repositories,
            )
            if [_selected(repo) for repo in current] != [_selected(repo) for repo in repositories]:
                # Fix my PR works in its PR's repository alone. Once the branch exists somewhere, the person can only
                # take off a repository that has none, such as one whose remote doesn't answer.
                if row.work_kind == PR_FIX or (branched and not _only_removes_unbranched(current=current, selected=repositories)):
                    raise RepositoriesFixed
                run = last_branch_run(work_item_id=row.id)
                if run is not None and run.running:
                    # The run couldn't record its branches on another list, so its work would be undone.
                    raise RepositoriesFixed
                openings = _unused_openings(session=session, row=row)
                # A live hosted claim is already preparing these folders. A retried
                # edit can proceed when its process starts or its claim is cancelled.
                if any(gate.launch_session_id for gate in openings):
                    raise RepositoriesFixed
                if branched:
                    # The rest keep their rows, which record the branch, and their positions, which can leave a gap.
                    selected = {repo.resource_id for repo in repositories}
                    repositories = [repo for repo in current if repo.resource_id in selected]
                    session.exec(delete(FactoryWorkItemRepositoryRow).where(
                        FactoryWorkItemRepositoryRow.work_item_id == row.id,
                        col(FactoryWorkItemRepositoryRow.resource_id).not_in(selected),
                    ))
                else:
                    session.exec(
                        delete(FactoryWorkItemRepositoryRow).where(FactoryWorkItemRepositoryRow.work_item_id == row.id)
                    )
                    _add_repositories(session=session, row=row, repositories=repositories)
                _reopen_on_repositories(session=session, openings=openings, repositories=repositories)
        for field, value in patch.model_dump(exclude_unset=True, exclude={"repositories", "title"}).items():
            setattr(row, field, value)
        if patch.title is not None:
            _set_title(session=session, row=row, title=patch.title, title_from="person")
        if "priority" in patch.model_fields_set:
            from cowork.factory.linear_writes import refresh_ticket_priority_in_transaction

            refresh_ticket_priority_in_transaction(db=session, work_item_id=row.id, priority=row.priority)
        if kind_changed and not draft:
            from cowork.factory.handoffs import reopen_handoffs_for_kind

            # A Draft's first start reopens on the kind in ``_changed``. A started work item's waiting asks reopen
            # here for the new kind: a first start whose go hasn't launched, and each hand-off to a next agent.
            item = _read(session=session, row=row)
            reopen_for_kind(session=session, item=item)
            reopen_handoffs_for_kind(session=session, item=item)

    return apply


def leave_out_departed_repositories_in_transaction(*, session: Session, item: WorkItem) -> WorkItem:
    """Take the repositories the Project no longer holds off ``item``, in the write of the Start click that answers
    its first agent's card, so the agent starts on the rest. The card stays the one the click answered, and the caller
    puts the new list on it. Raises ``NoRepositoryLeft`` when none is left while the Project has one to pick."""
    try:
        resources = project_repository_resources(session=session, project_id=item.project_id)
    except WorkItemProjectNotFound:
        return item
    departed = [repo.resource_id for repo in item.repositories if repo.resource_id not in resources]
    if not departed:
        return item
    if len(departed) == len(item.repositories) and branchable_repositories(session=session, project_id=item.project_id):
        raise NoRepositoryLeft

    def apply(db: Session, row: FactoryWorkItemRow) -> None:
        db.exec(delete(FactoryWorkItemRepositoryRow).where(
            FactoryWorkItemRepositoryRow.work_item_id == row.id,
            col(FactoryWorkItemRepositoryRow.resource_id).in_(departed),
        ))

    return _change_in_transaction(
        session=session, owner_user_id=item.owner_user_id, work_item_id=item.id, apply=apply, reopens_card=False,
    )


def _unused_openings(*, session: Session, row: FactoryWorkItemRow) -> list[AskRow]:
    """The work item's hand-off openings whose go no agent used yet: open, or answered with Start."""
    return list(session.exec(select(AskRow).where(
        AskRow.work_item_id == row.id, AskRow.user_id == row.owner_user_id,
        AskRow.kind == "next_agent", col(AskRow.handoff).is_not(None), col(AskRow.go_used_at).is_(None),
        (AskRow.state == "open") | (AskRow.decision == "start"),
    )).all())


def _reopen_on_repositories(
    *, session: Session, openings: list[AskRow], repositories: list[WorkItemRepository],
) -> None:
    """Open each opening's card again on ``repositories``, so its Start prepares the folders the work item has now."""
    for gate in openings:
        if gate.proposal:
            proposal = Proposal.model_validate(gate.proposal).model_copy(update={"repositories": repositories})
            reopen_launch_ask(session=session, row=gate, reason="repositories_changed", proposal=proposal)


def add_repository_in_transaction(
    *, session: Session, owner_user_id: str, work_item_id: str, repository: WorkItemRepository,
) -> WorkItem:
    """Add ``repository`` after the work item's last repository, with the work item's changed event, in the caller's
    write, which notifies after its commit and publishes the work item's Auto decision log (``publish_auto_log``).

    A running agent's ``repository_add`` calls this on the person's Allow once (``cowork.factory.repository_asks``).
    That Allow is the person's own go, so it adds the repository even once the branch exists, which a PATCH refuses
    with ``RepositoriesFixed``. Each unused hand-off opening opens again on the new list, as after a PATCH, but one
    whose go a launch already claimed keeps its folders. Raises ``WorkItemClosed`` for a closed work item."""

    def apply(session: Session, row: FactoryWorkItemRow) -> None:
        if row.state in CLOSED_WORK_ITEM_STATES:
            raise WorkItemClosed
        last = session.exec(select(func.max(FactoryWorkItemRepositoryRow.position)).where(
            FactoryWorkItemRepositoryRow.work_item_id == row.id,
        )).one()
        session.add(FactoryWorkItemRepositoryRow(
            work_item_id=row.id, position=0 if last is None else last + 1, **repository.model_dump(),
        ))
        session.flush()
        openings = [gate for gate in _unused_openings(session=session, row=row) if not gate.launch_session_id]
        _reopen_on_repositories(session=session, openings=openings,
                                repositories=_read(session=session, row=row).repositories)

    return _change_in_transaction(
        session=session, owner_user_id=owner_user_id, work_item_id=work_item_id, apply=apply,
    )


def _dropped_from(row: FactoryWorkItemRow) -> Literal["draft", "in_progress"] | None:
    """The open state a dropped ``row`` left, which its Reopen gives back (``work_item_lifecycle._commit``), or None
    when ``row`` isn't dropped. A row that kept no ``dropped_from`` left In progress once it started, else a Draft."""
    if row.state != "dropped":
        return None
    if row.dropped_from in ("draft", "in_progress"):
        return row.dropped_from
    return "in_progress" if row.first_launch_id else "draft"


def _reopens_as_draft(row: FactoryWorkItemRow) -> bool:
    """Whether ``row`` is a dropped Draft, which Reopen returns to a Draft (``work_item_lifecycle._commit``). It takes
    a kind as a Draft does: Reopen restores its first start, whose go moves it to the kind the work item has then."""
    return _dropped_from(row) == "draft"


def _selected(repository: WorkItemRepository) -> tuple[str, str, str]:
    """What a selection sets: the repository and its base branch."""
    return repository.resource_id, repository.repo, repository.base_branch


def _held_selection(
    *, current: list[WorkItemRepository], selection: list[RepositorySelection],
) -> list[WorkItemRepository] | None:
    """The work item's own records of ``selection``, or None when it names a repository or a base the work item doesn't
    hold, or one twice. A list of held ones needs no look at the Project, which may have dropped one since: the
    person can then still take it off, or another one beside it."""
    held: dict[tuple[str, str | None], WorkItemRepository] = {(repo.resource_id, repo.base_branch): repo for repo in current}
    names = [(entry.resource_id, entry.base_branch) for entry in selection]
    if len(set(names)) != len(names) or not held.keys() >= set(names):
        return None
    return [held[name] for name in names]


def _only_removes_unbranched(*, current: list[WorkItemRepository], selected: list[WorkItemRepository]) -> bool:
    """Whether ``selected`` is ``current`` with nothing but repositories that have no recorded branch taken off: the
    rest in the same order, on the same bases. A retired branch is still recorded."""
    kept = {repo.resource_id for repo in selected}
    return (
        [_selected(repo) for repo in current if repo.resource_id in kept] == [_selected(repo) for repo in selected]
        and all(repo.branch_created_at is None for repo in current if repo.resource_id not in kept)
    )


def proposal_matches_checkouts(proposal: Proposal, item: WorkItem) -> bool:
    return proposal.branch == item.branch and [_selected(repo) for repo in proposal.repositories] == [
        _selected(repo) for repo in item.repositories
    ]


def retired_branch_tips(*, session: Session, work_item_id: str) -> dict[str, str | None]:
    return dict(session.exec(select(FactoryWorkItemRepositoryRow.resource_id, FactoryWorkItemRepositoryRow.retired_tip).where(
        FactoryWorkItemRepositoryRow.work_item_id == work_item_id,
        col(FactoryWorkItemRepositoryRow.branch_retired_at).is_not(None),
    )).all())


def record_branch(
    *, db_uri: str, owner_user_id: str, work_item_id: str, branch: str, created: dict[str, datetime],
    adopt: list[WorkItemRepository] | None = None, checkout_receipts: dict[str, str] | None = None,
    generations: dict[str, str | None] | None = None,
    after_record: Callable[[Session, WorkItem], None] | None = None,
) -> WorkItem:
    """Record the work item's branch and when it was made in each repository
    of ``created``, keyed by resource id, as one change. ``adopt`` first gives
    a work item with no repository the Project's only one, in the same change. Saves
    nothing when one of them is no longer a repository of the work item that
    still waits for its branch, as when a change of repositories landed just
    before the Start's run began (``branch_runs.branch_run``)."""
    def apply(session: Session, row: FactoryWorkItemRow) -> None:
        if row.branch is not None and row.branch != branch:
            raise BranchConflict
        if adopt is not None:
            available = resolve_work_item_repositories(session=session, project_id=row.project_id, selection=None)
            if _read(session=session, row=row).repositories or available != adopt:
                raise RepositoriesChanged
            _add_repositories(session=session, row=row, repositories=adopt)
            session.flush()
        row.branch = branch
        pending = {
            repository.resource_id: repository
            for repository in session.exec(select(FactoryWorkItemRepositoryRow).where(
                FactoryWorkItemRepositoryRow.work_item_id == row.id,
                (col(FactoryWorkItemRepositoryRow.branch_created_at).is_(None)
                 | col(FactoryWorkItemRepositoryRow.branch_retired_at).is_not(None)),
            ))
        }
        if not created.keys() <= pending.keys():
            raise RepositoriesChanged
        for resource_id, created_at in created.items():
            repo = pending[resource_id]
            repo.branch_created_at = repo.branch_created_at or created_at
            repo.branch_retired_at = None
            repo.branch_checkout = (checkout_receipts or {}).get(resource_id)
            repo.branch_generation = (generations or {}).get(resource_id)
            repo.retired_tip = repo.retired_remote = repo.retired_remote_tip = None
            record_lifetime(repo, branch, created_at, retiring=False)

    if after_record is not None:
        with write_transaction(db_uri=db_uri) as session:
            item = _change_in_transaction(session=session, owner_user_id=owner_user_id, work_item_id=work_item_id, apply=apply)
            after_record(session, item)
        notifier_for(db_uri=db_uri).publish()
        return item
    return _change(db_uri=db_uri, owner_user_id=owner_user_id, work_item_id=work_item_id, apply=apply)


def _membership(*, session: Session, row: FactoryWorkItemRow, session_id: str, join: bool) -> FactoryWorkItemMember:
    if not session_id:
        raise ValueError("a join requires a session id")
    member = session.exec(
        select(FactoryWorkItemMember).where(FactoryWorkItemMember.session_id == session_id)
    ).one_or_none()
    if member is not None:
        if member.work_item_id != row.id:
            raise SessionAlreadyJoined
        return member
    if not join:
        raise WorkItemNotFound
    member = FactoryWorkItemMember(work_item_id=row.id, session_id=session_id)
    session.add(member)
    return member


def _join(*, session_id: str) -> Apply:
    def join(session: Session, row: FactoryWorkItemRow) -> None:
        _membership(session=session, row=row, session_id=session_id, join=True)

    return join


def join_work_item(*, db_uri: str, owner_user_id: str, work_item_id: str, session_id: str) -> str:
    """Bind a session to the item and return the id to put on its launch and session records."""
    return _change(
        db_uri=db_uri, owner_user_id=owner_user_id, work_item_id=work_item_id, apply=_join(session_id=session_id),
    ).id


def _save_start_line(*, session: Session, member: FactoryWorkItemMember, launch_id: str, start_line: str) -> None:
    if not launch_id:
        raise ValueError("a start line must identify its launch")
    session.flush()  # A first start may have just joined its member in this transaction.
    previous = session.exec(select(FactoryWorkItemPrompt.id).where(
        FactoryWorkItemPrompt.member_id == member.id, FactoryWorkItemPrompt.launch_id == launch_id,
    )).first()
    if previous is None:
        session.add(FactoryWorkItemPrompt(
            member_id=member.id, launch_id=launch_id, text=start_line, saved_at=datetime.now(UTC),
        ))


def _save(*, session_id: str, launch_id: str, start_line: str) -> Apply:
    def save(session: Session, row: FactoryWorkItemRow) -> None:
        member = _membership(session=session, row=row, session_id=session_id, join=False)
        _save_start_line(session=session, member=member, launch_id=launch_id, start_line=start_line)

    return save


def save_start_line(
    *, db_uri: str, owner_user_id: str, work_item_id: str, session_id: str, launch_id: str, start_line: str,
) -> WorkItem:
    """Save the original line once per launch. A resumed session can have a new launch."""
    return _change(
        db_uri=db_uri, owner_user_id=owner_user_id, work_item_id=work_item_id,
        apply=_save(session_id=session_id, launch_id=launch_id, start_line=start_line),
    )


def _start(*, session_id: str, flow_step: FlowAgent, launch_id: str, start_line: str) -> Apply:
    def start(session: Session, row: FactoryWorkItemRow) -> None:
        if (row.first_session_id, row.first_launch_id) == (session_id, launch_id):
            return
        if row.state != "draft":
            raise WorkItemAlreadyStarted
        member = _membership(session=session, row=row, session_id=session_id, join=True)
        row.state = "in_progress"
        row.flow_step = flow_step
        row.agent_step = None
        row.work_kind_fixed = row.work_kind is not None
        row.first_session_id = session_id
        row.first_launch_id = launch_id
        _save_start_line(session=session, member=member, launch_id=launch_id, start_line=start_line)

    return start


def start_work_item(
    *, db_uri: str, owner_user_id: str, work_item_id: str, session_id: str, flow_step: FlowAgent,
    launch_id: str, start_line: str,
) -> WorkItem:
    """The first successful start joins its agent, fixes the user's choice, and saves the launch prompt."""
    return _change(
        db_uri=db_uri, owner_user_id=owner_user_id, work_item_id=work_item_id,
        apply=_start(session_id=session_id, flow_step=flow_step, launch_id=launch_id, start_line=start_line),
    )


def launch_work_item_in_transaction(
    *, session: Session, owner_user_id: str, work_item_id: str, session_id: str, flow_step: FlowAgent,
    launch_id: str, start_line: str, advance: bool = False,
) -> WorkItem:
    """Apply the membership and prompt as one observable work-item change. A start never changes the work item's
    mode, which only the person's switch sets (``WorkItemPatch.mode``)."""
    def apply(db: Session, row: FactoryWorkItemRow) -> None:
        if row.state == "draft":
            _start(session_id=session_id, flow_step=flow_step, launch_id=launch_id, start_line=start_line)(db, row)
        else:
            member = _membership(session=db, row=row, session_id=session_id, join=True)
            _save_start_line(session=db, member=member, launch_id=launch_id, start_line=start_line)
            if advance:
                row.flow_step = flow_step
                row.agent_step = None
                if row.work_kind is not None and flow_step != "start_work":
                    # The agent after Start work starts on the kind, so an agent's pick is fixed from here.
                    row.work_kind_fixed = True

    return _change_in_transaction(session=session, owner_user_id=owner_user_id, work_item_id=work_item_id, apply=apply)


def restore_failed_handoff(*, session: Session, owner: str, item_id: str, launch_seq: int, session_id: str) -> None:
    """Restore the progress that this launch replaced, using its committed work-item change."""
    change = session.exec(select(FactoryEventRow).where(
        FactoryEventRow.user_id == owner, FactoryEventRow.work_item_id == item_id,
        FactoryEventRow.kind == "work_item.changed", FactoryEventRow.seq < launch_seq,
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
    if change is None or session_id not in change.data.get("session_ids", {}).get("new", []):
        return

    def restore(db: Session, row: FactoryWorkItemRow) -> None:
        for field in ("flow_step", "agent_step", "mode", "work_kind_fixed"):
            if field in change.data:
                setattr(row, field, change.data[field]["old"])

    _change_in_transaction(session=session, owner_user_id=owner, work_item_id=item_id, apply=restore)
