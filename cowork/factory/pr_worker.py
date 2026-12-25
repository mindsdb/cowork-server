"""Discover and follow work-item PRs using the active desktop owner's Project connections."""

import asyncio
import logging
import threading
from collections import defaultdict
from contextlib import closing
from itertools import batched

from sqlalchemy import or_
from sqlmodel import col, select

from cowork.coding.integrations import DeveloperIntegrationService
from cowork.coding.project_models import CodeProject, RepositoryResource, repository_identity
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import LOCAL_SCOPE, tenant_scope_required
from cowork.factory.connector_reads import FactoryConnectorRefusal, ProjectRepository, project_github_repository
from cowork.factory.dialect import json_array_length
from cowork.factory.environment import factory_owner_user_id
from cowork.factory.models import FactoryPullRequestRow, FactoryWorkItemMember, FactoryWorkItemRow
from cowork.factory.pr_attribution import BranchTarget, branch_targets
from cowork.factory.pr_provider import FactoryPRProvider, PRSnapshot
from cowork.factory.pr_records import _pull_request_repo_is, apply_pr_observations, branch_owners
from cowork.factory.project_connections import connector_read_scope_in_session
from cowork.factory.source_titles import fill_source_titles_once
from cowork.factory.work_item_contracts import WorkItem
from cowork.factory.work_items import _read
from cowork.factory.write_path import read_transaction


logger = logging.getLogger(__name__)
_POLL_SECONDS = 600
_TERMINAL = {"closed", "merged"}


def _needs_ci(record: FactoryPullRequestRow) -> bool:
    return record.ci_updated_at is None or record.ci == "pending"


def _claimed_elsewhere(
    *, db_uri: str, item: WorkItem, candidates: dict[tuple[str, int], ProjectRepository],
    records: dict[tuple[str, int], FactoryPullRequestRow],
) -> set[tuple[str, int]]:
    by_repository: dict[ProjectRepository, list[int]] = defaultdict(list)
    for key, repository in candidates.items():
        if key not in records:
            by_repository[repository].append(key[1])
    claimed: set[tuple[str, int]] = set()
    if not by_repository:
        return claimed
    with read_transaction(db_uri=db_uri) as session:
        for repository, numbers in by_repository.items():
            for batch in batched(numbers, 500):
                matches = session.exec(select(FactoryPullRequestRow.number).where(
                    FactoryPullRequestRow.owner_user_id == item.owner_user_id,
                    FactoryPullRequestRow.work_item_id != item.id,
                    FactoryPullRequestRow.origin == repository.origin,
                    _pull_request_repo_is(session=session, repo=repository.repo),
                    col(FactoryPullRequestRow.number).in_(batch),
                ))
                claimed.update((repository.repo.casefold(), number) for number in matches)
    return claimed


def _observations(
    *, db_uri: str, item: WorkItem, project: CodeProject, branches: dict[tuple[str, str], BranchTarget],
    records: dict[tuple[str, int], FactoryPullRequestRow], provider: FactoryPRProvider, stop: threading.Event,
) -> tuple[list[PRSnapshot], bool]:
    resources = {r.id: r for r in project.resources if isinstance(r, RepositoryResource)}
    repositories: dict[str, ProjectRepository] = {}
    selected: dict[str, list[ProjectRepository]] = defaultdict(list)
    non_github = set()
    for entry in item.repositories:
        resource = resources.get(entry.resource_id)
        if resource is None or (resource.repository or "").casefold() != entry.repo.casefold():
            continue
        if resource.provider in {"gitlab", "bitbucket"} or (
            resource.source_url and repository_identity(resource.source_url)[0] in {"gitlab", "bitbucket"}
        ):
            non_github.add(resource.id)
            continue
        binding = project_github_repository(row=resource)
        if binding is not None and binding.repo.casefold() == entry.repo.casefold():
            repositories[resource.id] = binding
            selected[entry.repo.casefold()].append(binding)

    links = {(ref.repo.casefold(), ref.number): ref for ref in item.prs}
    to_read: dict[tuple[str, int], ProjectRepository] = {}
    complete = True
    for key, link in links.items():
        record = records.get(key)
        if record is not None and record.state == "merged" and not _needs_ci(record):
            continue
        origin = record.origin if record is not None else None
        candidates = [r for r in selected[key[0]] if origin is None or r.origin == origin]
        if len(candidates) == 1 and (record is not None or link.linked_by == "branch"):
            to_read[key] = candidates[0]
        else:
            # A pending manual link carries no host or resource identity.
            try:
                to_read[key], _ = provider.scope.binding(repo=link.repo, origin=origin)
            except FactoryConnectorRefusal:
                complete = False

    found: dict[tuple[str, int], PRSnapshot] = {}
    for target in branches.values():
        if stop.is_set():
            return [], False
        if target.resource_id in non_github:
            continue
        binding = repositories.get(target.resource_id)
        if binding is None:
            complete = False
            continue
        try:
            listed = provider.list_branch(repo=binding, branch=target.branch)
        except FactoryConnectorRefusal:
            complete = False
            logger.warning("Factory PR branch read unavailable for %s", item.id)
            continue
        for pr in listed:
            key = (pr.repo.casefold(), pr.number)
            if key in links:
                linked = to_read.get(key)
                if linked is None or linked.origin != pr.origin:
                    continue
            elif target.session_for(opened_at=pr.opened_at) is None:
                continue
            record = records.get(key)
            if record is not None and record.origin != pr.origin:
                continue
            if (
                record is not None and record.state == pr.state and pr.state in _TERMINAL
                and record.head_sha == pr.head_sha and not _needs_ci(record)
            ):
                # The listing already confirmed this closed PR stayed closed on its checked head.
                to_read.pop(key, None)
                continue
            found[key] = pr
            to_read.setdefault(key, binding)

    # Short local read, between HTTP calls. The writer checks ownership again before it commits.
    claimed = _claimed_elsewhere(db_uri=db_uri, item=item, candidates=to_read, records=records)
    for key, repository in to_read.items():
        if stop.is_set():
            return [], False
        if key in claimed:
            found.pop(key, None)
            continue
        record = records.get(key)
        checked_closed_head = (
            record.head_sha if record is not None and record.state == "closed" and not _needs_ci(record) else None
        )
        try:
            found[key] = provider.read_pr(repo=repository, number=key[1], checked_closed_head=checked_closed_head)
        except FactoryConnectorRefusal as error:
            complete = False
            if str(error) != "provider_unavailable":
                found.pop(key, None)
            logger.warning("Factory PR status read unavailable for %s", item.id)
    return list(found.values()), complete


def _poll_item(*, db_uri: str, owner: str, work_item_id: str, stop: threading.Event) -> None:
    with read_transaction(db_uri=db_uri) as session:
        row = session.get(FactoryWorkItemRow, work_item_id)
        if row is None or row.owner_user_id != owner:
            return
        item = _read(session=session, row=row)
        branches = branch_targets(item=item, sessions=branch_owners(session=session, item=item), db=session)
        if not branches and not item.prs:
            return
        project, _ = connector_read_scope_in_session(session=session, project_id=item.project_id)
        records = {
            (record.repo.casefold(), record.number): record for record in session.exec(select(FactoryPullRequestRow).where(
                FactoryPullRequestRow.work_item_id == work_item_id, FactoryPullRequestRow.owner_user_id == owner,
            ))
        }

    with closing(DeveloperIntegrationService(LOCAL_SCOPE)) as integrations:
        observations, complete = _observations(
            db_uri=db_uri, item=item, project=project, branches=branches, records=records, stop=stop,
            provider=FactoryPRProvider(project=project, integrations=integrations, stop=stop),
        )
    if (observations or (complete and records)) and not stop.is_set():
        apply_pr_observations(
            db_uri=db_uri, owner_user_id=owner, project_id=item.project_id, work_item_id=item.id,
            expected_project=project, expected_targets=branches, observations=observations, complete=complete,
        )


def _local_owner(*, db_uri: str) -> str | None:
    """The owner of the local store paired with the active vault, or None for any other store."""
    owner = factory_owner_user_id()
    if not owner or tenant_scope_required() or db_uri != get_app_settings().database.uri:
        return None
    return owner


def _follow_once(*, db_uri: str, stop: threading.Event) -> None:
    """One pass: the PRs, then the titles of the sources nobody could read before."""
    try:
        poll_prs_once(db_uri=db_uri, stop=stop)
    finally:
        owner = _local_owner(db_uri=db_uri)
        if owner is not None and not stop.is_set():
            fill_source_titles_once(db_uri=db_uri, owner=owner, stop=stop)


def poll_prs_once(*, db_uri: str, stop: threading.Event | None = None) -> None:
    """Poll the local store paired with the active vault, isolating items with unavailable Projects."""
    owner = _local_owner(db_uri=db_uri)
    if owner is None:
        return
    if stop is None:
        stop = threading.Event()
    with read_transaction(db_uri=db_uri) as session:
        ids = session.exec(select(FactoryWorkItemRow.id).where(
            FactoryWorkItemRow.owner_user_id == owner, FactoryWorkItemRow.item_type == "work_item",
            or_(col(FactoryWorkItemRow.id).in_(select(FactoryWorkItemMember.work_item_id)),
                json_array_length(session, FactoryWorkItemRow.prs) > 0),
        ).order_by(col(FactoryWorkItemRow.created_at), col(FactoryWorkItemRow.id))).all()
    for work_item_id in ids:
        if stop.is_set():
            break
        try:
            _poll_item(db_uri=db_uri, owner=owner, work_item_id=work_item_id, stop=stop)
        except Exception as exc:
            # The next cycle retries the item. Provider/validation error text can contain private input.
            logger.warning("Factory PR poll failed for %s (%s)", work_item_id, type(exc).__name__)


async def follow_work_item_prs(*, db_uri: str) -> None:
    """Run immediately, then every ten minutes without overlapping polls."""
    loop = asyncio.get_running_loop()
    stop = threading.Event()
    while True:
        started = loop.time()
        poll = asyncio.create_task(asyncio.to_thread(_follow_once, db_uri=db_uri, stop=stop))
        try:
            await asyncio.shield(poll)
        except asyncio.CancelledError:
            stop.set()
            await asyncio.gather(poll, return_exceptions=True)
            raise
        except Exception as exc:
            logger.warning("Factory PR poll unavailable (%s)", type(exc).__name__)
        await asyncio.sleep(max(0, started + _POLL_SECONDS - loop.time()))
