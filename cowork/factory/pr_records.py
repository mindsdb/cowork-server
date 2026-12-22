"""Commit a work item's GitHub observations and their local projections in one transaction."""

import json
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from typing import NamedTuple

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql
from sqlalchemy.sql.elements import ColumnElement
from sqlalchemy.sql.selectable import TableValuedAlias
from sqlmodel import Session, col, select

from cowork.coding.project_models import CodeProject, RepositoryResource
from cowork.factory import measurement_rollup_tables as totals
from cowork.factory.connector_reads import FactoryConnectorRefusal, ProjectGitHubScope, project_github_repository
from cowork.factory.dialect import json_array_elements, json_type_of, on_postgresql
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.events import CIState, CIStateData, PRState, PRStateData
from cowork.factory.measurement_rollups import ensure_session_rollups, ensure_work_item_rollup, set_work_item_outcome
from cowork.factory.mindshub_reads import mark_read_due
from cowork.factory.models import (
    FactoryEventRow, FactoryPullRequestRow, FactorySessionRecordRow, FactorySessionRow, FactoryWorkItemRepositoryRow,
    FactoryWorkItemRow,
)
from cowork.factory.notifier import notifier_for
from cowork.factory.pr_attribution import BranchTarget, KeptBranchOwner, branch_targets
from cowork.factory.pr_provider import PRSnapshot
from cowork.factory.project_connections import connector_read_scope_in_session
from cowork.factory.session_state import SessionProjection
from cowork.factory.work_item_contracts import PullRequestRef, WorkItem
from cowork.factory.work_items import WorkItemNotFound, _change_in_transaction, _owned_row, _read
from cowork.factory.write_path import write_transaction
from cowork.services.projects import ProjectNotFoundError


def _repo_is(*, session: Session, column: ColumnElement, repo: str) -> ColumnElement:
    """True where ``column`` names ``repo`` in any letter case. SQLite compares with the ``NOCASE`` collation, and
    PostgreSQL, which has no ``NOCASE``, compares ``lower()`` of both sides, as its ``lower(repo)`` indexes do."""
    if on_postgresql(session):
        return sa.func.lower(column) == sa.func.lower(repo)
    return col(column).collate("NOCASE") == repo


def _pull_request_repo_is(*, session: Session, repo: str) -> ColumnElement:
    """True where ``FactoryPullRequestRow.repo`` names ``repo`` in any letter case. The column is ``NOCASE`` on
    SQLite, so a plain comparison folds case there; PostgreSQL compares ``lower()`` of both sides, which the
    unique index on the PR key's ``lower(repo)`` reads."""
    if on_postgresql(session):
        return sa.func.lower(FactoryPullRequestRow.repo) == sa.func.lower(repo)
    return FactoryPullRequestRow.repo == repo


def _pull_request_row(
    *, session: Session, owner_user_id: str, origin: str, repo: str, number: int,
) -> FactoryPullRequestRow | None:
    """The stored PR with this key, whose ``repo`` matches in any letter case. SQLite's ``NOCASE`` key column folds
    case in ``Session.get``; PostgreSQL queries ``lower(repo)``, whose unique index keeps the match to one row."""
    if not on_postgresql(session):
        return session.get(FactoryPullRequestRow, (owner_user_id, origin, repo, number))
    return session.exec(select(FactoryPullRequestRow).where(
        FactoryPullRequestRow.owner_user_id == owner_user_id, FactoryPullRequestRow.origin == origin,
        _pull_request_repo_is(session=session, repo=repo), FactoryPullRequestRow.number == number,
    )).first()


def _other_generations(*, session: Session, item: WorkItem, pr: PRSnapshot) -> list[datetime]:
    """A recreated branch belongs to its next item even before its Build confirms the checkout."""
    part = json_array_elements(session, FactoryWorkItemRow.parts)
    if on_postgresql(session):
        part_branch = part.c.value["branch"].astext
    else:
        part_branch = sa.func.json_extract(part.c.value, "$.branch")
    part_match = select(1).select_from(part).where(part_branch == pr.branch)
    legacy_match = select(1).where(
        FactorySessionRecordRow.work_item_id == FactoryWorkItemRow.id, FactorySessionRecordRow.user_id == item.owner_user_id,
        col(FactorySessionRecordRow.confirmed_worktrees).is_(None),
        _repo_is(session=session, column=FactorySessionRecordRow.repo, repo=pr.repo),
        FactorySessionRecordRow.branch == pr.branch,
    )
    repo = FactoryWorkItemRepositoryRow
    peers = session.exec(select(FactoryWorkItemRow).join(repo, col(repo.work_item_id) == FactoryWorkItemRow.id).where(
        _repo_is(session=session, column=repo.repo, repo=pr.repo),
        FactoryWorkItemRow.owner_user_id == item.owner_user_id,
        FactoryWorkItemRow.id != item.id,
        sa.or_(FactoryWorkItemRow.branch == pr.branch, part_match.exists(), legacy_match.exists()),
    )).unique().all()
    floors = []
    bindings = {}
    for peer in peers:
        if peer.project_id not in bindings:
            try:
                project, _ = connector_read_scope_in_session(session=session, project_id=peer.project_id)
            except ProjectNotFoundError:
                continue
            bindings[peer.project_id] = {
                resource.id: binding for resource in project.resources if isinstance(resource, RepositoryResource)
                if (binding := project_github_repository(row=resource)) is not None
            }
        other = _read(session=session, row=peer)
        matching = [r for r in other.repositories if r.repo.casefold() == pr.repo.casefold()
                    and (bound := bindings[peer.project_id].get(r.resource_id)) is not None
                    and (bound.origin, bound.repo.casefold()) == (pr.origin, pr.repo.casefold())]
        if not matching:
            continue
        sessions = branch_owners(session=session, item=other)
        for repository in matching:
            targets = branch_targets(item=other.model_copy(update={"repositories": [repository]}), sessions=sessions, db=session)
            if target := targets.get((pr.repo.casefold(), pr.branch)):
                if target.intervals:
                    floors.extend(start for start, _ in target.intervals)
                else:
                    floors.append(target.floor)
    return floors


def _reserved_elsewhere(*, session: Session, item: WorkItem, pr: PRSnapshot) -> bool:
    """Respect an explicit link even before its first successful poll creates a PR record."""
    links = json_array_elements(session, FactoryWorkItemRow.prs)
    if on_postgresql(session):
        # A JSONB comparison matches a JSON number only, as SQLite's json_extract does.
        link_repo = links.c.value["repo"].astext
        same_number = links.c.value["number"] == sa.literal(pr.number, type_=postgresql.JSONB)
    else:
        link_repo = sa.func.json_extract(links.c.value, "$.repo")
        same_number = sa.func.json_extract(links.c.value, "$.number") == pr.number
    others = (
        select(FactoryWorkItemRow.id, FactoryWorkItemRow.project_id).join(links, sa.true())
        .where(FactoryWorkItemRow.owner_user_id == item.owner_user_id,
               FactoryWorkItemRow.id != item.id,
               sa.func.lower(link_repo) == pr.repo.lower(),
               same_number)
    )
    for other_id, project_id in session.exec(others):
        origin = session.scalar(select(FactoryPullRequestRow.origin).where(
            FactoryPullRequestRow.work_item_id == other_id, _pull_request_repo_is(session=session, repo=pr.repo),
            FactoryPullRequestRow.number == pr.number,
        ))
        if origin is None:
            # Legacy links have no origin. Only an unambiguous, accessible binding
            # on the link's own Project can establish that it refers to another host.
            try:
                project, _ = connector_read_scope_in_session(session=session, project_id=project_id)
                bound, _ = ProjectGitHubScope(project=project).binding(repo=pr.repo)
            except (FactoryConnectorRefusal, ProjectNotFoundError):
                return True
            origin = bound.origin
        if origin == pr.origin:
            return True
    return False


class PROwner(NamedTuple):
    """The agent a PR's events name: its session and that session's harness."""

    session_id: str
    harness: str


@dataclass(frozen=True)
class PRCaller:
    """The session whose own ``pr_create_draft`` call opened or returned the observed PRs, and the PRs that call
    says must merge first. The call holds the work item's branch, so a PR it opens or returns that the item doesn't
    link yet joins the item under that session, with no comparison of GitHub's clock with the session's start
    (``BranchTarget.session_for``). An empty ``merge_after`` keeps what an existing link already holds."""

    session_id: str
    merge_after: tuple[str, ...] = ()


def branch_owners(*, session: Session, item: WorkItem) -> list[FactorySessionRecordRow | KeptBranchOwner]:
    """The sessions ``branch_targets`` reads for a work item: the item's session
    records, and every branch fact a records delete kept in a member's Agents
    row (``cowork.factory.records_delete``). A member that has a record again,
    reseeded or from a new launch, keeps its kept facts too, since that record
    starts after a pull request the agent opened before the delete.

    Such a record also ranks by the earliest start among it and its kept
    facts, as a record that no delete touched keeps its first start across
    relaunches (``records._relaunch``). So a reseed, which starts the record
    at the agent's newest launch, never lets the agent outrank another one
    that took the branch after the agent's first start.
    """
    records = list(session.exec(select(FactorySessionRecordRow).where(
        FactorySessionRecordRow.work_item_id == item.id, FactorySessionRecordRow.user_id == item.owner_user_id,
        FactorySessionRecordRow.project_id == item.project_id,
    )))
    rows = session.exec(select(FactorySessionRow).where(
        col(FactorySessionRow.session_id).in_(item.session_ids), FactorySessionRow.user_id == item.owner_user_id,
    ))
    kept = [owner for row in rows for owner in SessionProjection.model_validate(row.projection).kept_branch_owners]
    first_start: dict[str, datetime] = {}
    for owner in kept:
        first_start[owner.session_id] = min(owner.started_at, first_start.get(owner.session_id, owner.started_at))
    return [*(_ranked_by_first_start(record=record, first_start=first_start.get(record.session_id))
              for record in records), *kept]


def _ranked_by_first_start(
    *, record: FactorySessionRecordRow, first_start: datetime | None,
) -> FactorySessionRecordRow | KeptBranchOwner:
    """The record as ``branch_targets`` reads it, starting at ``first_start`` when the agent's kept facts start
    earlier than the record does (``branch_owners``). The stored record keeps its own start."""
    if first_start is None or first_start >= record.started_at:
        return record
    return KeptBranchOwner(
        session_id=record.session_id, user_id=record.user_id, project_id=record.project_id,
        work_item_id=record.work_item_id, started_at=first_start, repo=record.repo, branch=record.branch,
        confirmed_worktrees=record.confirmed_worktrees,
    )


def _deleted_records_owner(
    *, session: Session, item: WorkItem, ref: PullRequestRef, row: FactoryPullRequestRow | None,
) -> PROwner | None:
    """The owner of a PR whose agent's records were deleted, so it has no session record.

    The PR stays on the work item, and its agent stays a member of the item.
    The ref names the agent: the item's stored link, or the branch facts the
    delete kept (``branch_owners``). A PR row, once the PR has one, names the
    same session. The agent's Agents row, which a records delete keeps, names
    its harness; for a session with no Agents row, its kept ``pr.state`` and
    ``ci.state`` events do. None for a session the item doesn't list, or one
    neither names.
    """
    if ref.session_id not in item.session_ids or (row is not None and row.session_id != ref.session_id):
        return None
    stored = session.get(FactorySessionRow, ref.session_id)
    if stored is not None and stored.user_id == item.owner_user_id:
        return PROwner(session_id=ref.session_id, harness=SessionProjection.model_validate(stored.projection).harness)
    harness = session.scalar(select(FactoryEventRow.harness).where(
        FactoryEventRow.session_id == ref.session_id, FactoryEventRow.user_id == item.owner_user_id,
        FactoryEventRow.work_item_id == item.id, col(FactoryEventRow.kind).in_(("pr.state", "ci.state")),
        col(FactoryEventRow.harness).is_not(None),
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1))
    return None if harness is None else PROwner(session_id=ref.session_id, harness=harness)


def _apply_snapshot(
    *, session: Session, item: WorkItem, owner: PROwner, snapshot: PRSnapshot,
    row: FactoryPullRequestRow | None, ref: PullRequestRef,
) -> tuple[FactoryPullRequestRow, PullRequestRef, bool]:
    # A PR's updated_at and its head checks have independent clocks. A late
    # read of the previous head must never change the new head's CI.
    fresh = row is None or (
        snapshot.updated_at >= row.updated_at and (row.state != "merged" or snapshot.state == "merged")
    )
    changed_head = row is not None and fresh and row.head_sha != snapshot.head_sha
    pr_changed = row is None or (fresh and row.state != snapshot.state)
    if row is None:
        row = FactoryPullRequestRow(
            owner_user_id=item.owner_user_id, origin=snapshot.origin, repo=ref.repo, number=ref.number,
            work_item_id=item.id, session_id=owner.session_id, opened_at=snapshot.opened_at,
            failing_checks=[],
        )
        session.add(row)
    if fresh:
        row.state, row.updated_at, row.head_sha = snapshot.state, snapshot.updated_at, snapshot.head_sha
        row.closed_at, row.merged_at = snapshot.closed_at, snapshot.merged_at
    terminal = row.state in {"closed", "merged"}
    if changed_head or (pr_changed and terminal and snapshot.ci is None):
        # Preserve the last known result for display. A missing clock requests a follow-up
        # when this head or its terminal observation has not supplied a complete CI read.
        row.ci_updated_at = None
    ci_at = snapshot.ci_updated_at or snapshot.updated_at
    ci_changed = False
    if (
        snapshot.ci is not None and snapshot.head_sha == row.head_sha and (fresh or not terminal)
        and (row.ci_updated_at is None or ci_at >= row.ci_updated_at)
    ):
        checks = sorted(set(snapshot.failing_checks))
        ci_changed = (row.ci, row.failing_checks) != (snapshot.ci, checks)
        row.ci, row.failing_checks, row.ci_updated_at = snapshot.ci, checks, ci_at

    ci_cleared = ref.ci != "none" and row.ci == "none"
    ref = ref.model_copy(update={"state": row.state, "ci": row.ci or ref.ci})
    envelope = dict(user_id=item.owner_user_id, project_id=item.project_id, work_item_id=item.id,
                    session_id=owner.session_id, harness=owner.harness)
    identity = f"{snapshot.origin}/{ref.repo.casefold()}#{ref.number}"
    stored = False
    if pr_changed or ci_cleared:
        key = f"{identity}:{row.state}:{row.updated_at.isoformat()}"
        if ci_cleared and not pr_changed:
            # ci.state carries only check results. Publish the empty suite on the PR ref,
            # even if the PR's state and its second-resolution timestamp stayed the same.
            key += f":ci:none:{row.head_sha}:{ci_at.isoformat()}"
        event = PRState(
            **envelope, at=row.updated_at, source_event_id=key, data=PRStateData(
                repo=ref.repo, number=ref.number, branch=ref.branch, linked_by=ref.linked_by, state=ref.state, ci=ref.ci,
            ),
        )
        stored = append_in_transaction(session=session, event=event).stored
    if ci_changed and row.ci != "none":
        # Reruns can change which check failed without moving the PR's own timestamp.
        detail = json.dumps([row.head_sha, row.failing_checks], separators=(",", ":")).encode()
        key = f"{identity}:ci:{row.ci}:{ci_at.isoformat()}:{sha256(detail).hexdigest()}"
        event = CIState(
            **envelope, at=ci_at, source_event_id=key,
            data=CIStateData(repo=ref.repo, number=ref.number, state=row.ci, failing_checks=row.failing_checks),
        )
        stored = append_in_transaction(session=session, event=event).stored or stored
    return row, ref, stored


def _superseded(*, session: Session, item: WorkItem, rows: Sequence[FactoryPullRequestRow]) -> None:
    """Use GitHub's times and the item's recorded state at closure, including on a catch-up poll."""
    groups = defaultdict(list)
    for row in rows:
        groups[row.origin, row.repo.casefold()].append(row)
    if not any(len(group) > 1 and any(row.state == "closed" for row in group) for group in groups.values()):
        for row in rows:
            row.superseded_by = None
        return
    state_type = json_type_of(session, col(FactoryEventRow.data), "state")
    state_changes = session.exec(select(FactoryEventRow.at, FactoryEventRow.data).where(
        FactoryEventRow.user_id == item.owner_user_id, FactoryEventRow.project_id == item.project_id,
        FactoryEventRow.work_item_id == item.id, FactoryEventRow.kind == "work_item.changed",
        state_type == "object",
    ).order_by(col(FactoryEventRow.at), col(FactoryEventRow.seq))).all()
    for group in groups.values():
        ordered = sorted(group, key=lambda r: (r.opened_at, r.number))
        starts = [r.opened_at for r in ordered]
        for row in ordered:
            replacement = None
            if row.state == "closed" and row.closed_at is not None:
                index = bisect_right(starts, max(row.closed_at, row.opened_at))
                if index < len(ordered):
                    state = next((change["state"]["old"] for at, change in state_changes if at > row.closed_at), item.state)
                    if state in {"draft", "in_progress"}:
                        replacement = {"repo": ordered[index].repo, "number": ordered[index].number}
            row.superseded_by = replacement


def _project(
    *, session: Session, row: FactoryWorkItemRow, item: WorkItem, records: Sequence[FactoryPullRequestRow],
    refs: Sequence[PullRequestRef], members: dict[str, FactorySessionRecordRow], complete: bool,
) -> None:
    if not records:
        return
    links = [ref.model_dump(mode="json") for ref in refs]
    if row.prs != links:
        row.prs = links
        row.updated_at = datetime.now(UTC)
    ids = defaultdict(list)
    for ref in refs:
        ids[ref.session_id].append({"repo": ref.repo, "number": ref.number})
    for key in ids:
        ids[key].sort(key=lambda pr: (pr["repo"].casefold(), pr["number"]))
    effective = [record for record in records if record.superseded_by is None]
    finished = max((record.merged_at for record in effective if record.merged_at is not None), default=None)
    # An explicit link whose first read failed still participates. Its merge timestamp is unknown.
    missing = len(records) != len(refs)
    if any(ref.state in {"open", "draft"} for ref in refs):
        outcome, finished = "open", None
    elif missing or not complete:
        outcome, finished = None, None
    else:
        outcome = "merged" if finished is not None else "abandoned"
    for member in members.values():
        own_prs = ids[member.session_id]
        changed = outcome is not None and (member.outcome, member.outcome_source, member.finished_at) != (outcome, "pr", finished)
        if changed and outcome != "open":
            # The work is finished, so mark each MindsHub-served member's total due.
            mark_read_due(session=session, session_id=member.session_id)
        if own_prs != member.prs or changed:
            member.prs = own_prs
            if outcome is not None:
                member.outcome, member.outcome_source, member.finished_at = outcome, "pr", finished
            member.record_version += 1
    if outcome is not None:
        current = session.execute(select(totals.items.c.outcome, totals.items.c.finished_at)
                                  .where(totals.items.c.work_item_id == item.id)).first()
        if current is None:
            if members:
                first = min(members.values(), key=lambda member: member.started_at)
                ensure_session_rollups(session=session, session_id=first.session_id)
            ensure_work_item_rollup(session=session, work_item_id=item.id, work_kind=row.work_kind, started_at=row.created_at,
                                    sources=item.sources, awaiting_first_session=True)
        if current != (outcome, finished):
            set_work_item_outcome(session=session, work_item_id=item.id, outcome=outcome, finished_at=finished)
        last_merges = sorted([[record.origin, record.repo.casefold(), record.number] for record in effective
                              if record.merged_at == finished]) if outcome == "merged" else []
        new_merge = outcome == "merged" and row.last_merge_prs != last_merges
        if new_merge:
            # Reopen acknowledges this actual last merge. An unrelated PR opening and closing
            # unmerged must not turn the same historical merge into a new Close.
            row.last_merge_prs = last_merges
        if row.state == "in_progress" and (new_merge or (outcome != "merged" and (row.pending_close == "merge" or row.merge_check_due))):
            def mark_check(db: Session, work: FactoryWorkItemRow) -> None:
                # Only an actual finding presents a pending Close in the window.
                work.pending_close = None
                work.merge_check_due = new_merge
            _change_in_transaction(session=session, owner_user_id=item.owner_user_id, work_item_id=item.id, apply=mark_check)


def apply_pr_observations(
    *, db_uri: str, owner_user_id: str, project_id: str, work_item_id: str, observations: Sequence[PRSnapshot],
    expected_project: CodeProject | None = None, expected_targets: dict[tuple[str, str], BranchTarget] | None = None,
    complete: bool = True, caller: PRCaller | None = None,
) -> list[PullRequestRef]:
    """Recheck ownership after the network read; commit links, events and their outcome together. Returns the links
    this write applied an observation to, so a caller can tell which PRs it skipped."""
    if not observations and not complete:
        return []
    published = False
    applied: list[PullRequestRef] = []
    with write_transaction(db_uri=db_uri) as session:
        try:
            row = _owned_row(session=session, owner_user_id=owner_user_id, work_item_id=work_item_id)
        except WorkItemNotFound:
            return []
        if row.project_id != project_id:
            return []
        if expected_project is not None:
            try:
                current, _ = connector_read_scope_in_session(session=session, project_id=project_id)
            except ProjectNotFoundError:
                return []
            if (current.id, current.settings_revision) != (expected_project.id, expected_project.settings_revision):
                return []
        item = _read(session=session, row=row)
        members = {record.session_id: record for record in session.exec(select(FactorySessionRecordRow).where(
            FactorySessionRecordRow.work_item_id == item.id, FactorySessionRecordRow.user_id == owner_user_id,
            FactorySessionRecordRow.project_id == project_id,
            sa.or_(col(FactorySessionRecordRow.session_id).in_(item.session_ids), col(FactorySessionRecordRow.verified_launch_item).is_(True)),
        ))}
        targets = branch_targets(item=item, sessions=branch_owners(session=session, item=item), db=session)
        if expected_targets is not None and expected_targets != targets:
            # The item's selected resources, branch generation, or eligible owners changed
            # during I/O. The next poll will collect the observations for the current scope.
            return []
        records = {(r.repo.casefold(), r.number): r for r in session.exec(
            select(FactoryPullRequestRow).where(FactoryPullRequestRow.work_item_id == row.id)
        )}
        refs = {(ref.repo.casefold(), ref.number): ref for ref in item.prs}
        generations = {}
        for pr in observations:
            key = pr.repo.casefold(), pr.number
            record, ref = records.get(key), refs.get(key)
            if record is not None and (record.origin != pr.origin or record.opened_at != pr.opened_at):
                continue
            if record is None:
                canonical = _pull_request_row(session=session, owner_user_id=item.owner_user_id, origin=pr.origin,
                                              repo=pr.repo, number=pr.number)
                if canonical is not None or _reserved_elsewhere(session=session, item=item, pr=pr):
                    continue
            if ref is None:
                target = targets.get((key[0], pr.branch))
                if caller is not None:
                    session_id: str | None = caller.session_id
                else:
                    session_id = target.session_for(opened_at=pr.opened_at) if target is not None else None
                if session_id is None:
                    continue
                generation = target.generation_at(pr.opened_at) if target is not None else None
                if generation is not None:
                    # A later work item that took a branch of the same name owns what opened on it after it took it.
                    identity = pr.origin, key[0], pr.branch
                    if identity not in generations:
                        generations[identity] = _other_generations(session=session, item=item, pr=pr)
                    if any(generation <= floor <= pr.opened_at for floor in generations[identity]):
                        continue
                ref = PullRequestRef(repo=pr.repo, number=pr.number, branch=pr.branch, session_id=session_id,
                                     linked_by="branch", merge_after=list(caller.merge_after) if caller else [],
                                     state=pr.state, ci="none")
            elif caller is not None and caller.merge_after:
                ref = ref.model_copy(update={"merge_after": list(caller.merge_after)})
            member = members.get(ref.session_id) if ref.session_id in item.session_ids else None
            if member is not None:
                owner = PROwner(session_id=member.session_id, harness=member.agent)
            else:
                owner = _deleted_records_owner(session=session, item=item, ref=ref, row=record)
            if owner is None:
                continue
            record, ref, stored = _apply_snapshot(session=session, item=item, owner=owner, snapshot=pr, row=record, ref=ref)
            records[key], refs[key] = record, ref
            applied.append(ref)
            published |= stored
        rows = list(records.values())
        _superseded(session=session, item=item, rows=rows)
        _project(session=session, row=row, item=item, records=rows, refs=list(refs.values()), members=members,
                 complete=complete)
        merge_check_due = row.merge_check_due
    if published or merge_check_due:
        notifier_for(db_uri=db_uri).publish()
    if merge_check_due:
        # Git inspection runs after the PR outcome commits. A restart retries the durable check.
        from cowork.factory.work_item_lifecycle import check_merged_item
        check_merged_item(db_uri=db_uri, owner=owner_user_id, work_item_id=work_item_id)
    return applied
