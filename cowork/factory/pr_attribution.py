"""Branches to poll and the session that held a worktree when its PR opened."""

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

from pydantic import AwareDatetime, BaseModel, ConfigDict
from sqlmodel import Session, select

from cowork.factory.models import FactorySessionRecordRow, FactoryWorkItemRepositoryRow
from cowork.factory.work_item_contracts import ConfirmedWorktree, WorkItem


class RecordBranchFacts(BaseModel):
    """The branch facts of a session record, as ``branch_targets`` reads them.

    ``confirmed_worktrees`` holds each repository and branch the launcher
    confirmed for the session. A record from before those confirmations
    holds None there, and owns only its own ``repo`` and ``branch`` pair.
    """

    model_config = ConfigDict(frozen=True)

    repo: str | None = None
    branch: str | None = None
    confirmed_worktrees: list[ConfirmedWorktree] | None = None


class KeptBranchOwner(RecordBranchFacts):
    """The branch facts of a session record that a records delete removed, with the record's start.

    ``cowork.factory.records_delete`` keeps them in the agent's Agents row, so
    a pull request the agent opened on its branch before the delete, which no
    poll saw yet, still finds its agent. That holds when the agent has a
    record again, a reseeded one or a new launch's, since that record starts
    later. The fields are the record's own, as ``branch_targets`` reads them.
    """

    session_id: str
    user_id: str
    project_id: str
    work_item_id: str
    started_at: AwareDatetime


@dataclass(frozen=True)
class _Owner:
    session_id: str
    started_at: datetime
    confirmed_at: datetime
    reclaimed: bool = False

    @property
    def precedence(self) -> datetime:
        return self.confirmed_at if self.reclaimed else self.started_at


@dataclass(frozen=True)
class BranchTarget:
    repo: str
    resource_id: str
    branch: str
    floor: datetime
    owners: frozenset[_Owner]
    intervals: tuple[tuple[datetime, datetime | None], ...] = ()

    def generation_at(self, opened_at: datetime) -> datetime | None:
        if not self.intervals:
            return self.floor if self.floor < opened_at else None
        return next((start for start, end in reversed(self.intervals)
                     if start < opened_at and (end is None or opened_at < end)), None)

    def session_for(self, *, opened_at: datetime) -> str | None:
        """Return the unique latest session eligible at the PR's opening."""
        generation = self.generation_at(opened_at)
        if generation is None:
            return None
        eligible = [
            owner for owner in self.owners
            if owner.started_at < opened_at and owner.confirmed_at <= opened_at
            and (not self.intervals or generation == self.intervals[0][0] or owner.confirmed_at >= generation)
        ]
        if not eligible:
            return None
        latest = max(owner.precedence for owner in eligible)
        sessions = {owner.session_id for owner in eligible if owner.precedence == latest}
        return sessions.pop() if len(sessions) == 1 else None


def branch_targets(
    *, item: WorkItem, sessions: Iterable[FactorySessionRecordRow | KeptBranchOwner], db: Session | None = None,
) -> dict[tuple[str, str], BranchTarget]:
    """Key targets by case-insensitive repository identity and exact branch.

    ``sessions`` holds the item's session records, and the branch facts a
    records delete kept for its agents. An agent can have both, and
    ``BranchTarget.session_for`` still finds one session for it."""
    owners: dict[tuple[str, str], list[_Owner]] = defaultdict(list)
    legacy_branches: dict[str, set[str]] = defaultdict(set)
    members = set(item.session_ids)
    for session in sessions:
        if session.session_id not in members:
            continue
        if (session.user_id, session.project_id, session.work_item_id) != (item.owner_user_id, item.project_id, item.id):
            continue
        if session.confirmed_worktrees is None:
            # Day-one sessions can prove ownership only of their own recorded pair.
            if session.repo and session.branch:
                repo = session.repo.casefold()
                legacy_branches[repo].add(session.branch)
                owners[repo, session.branch].append(_Owner(session.session_id, session.started_at, session.started_at))
            continue
        seen: set[tuple[str, str]] = set()
        for raw in session.confirmed_worktrees:
            worktree = ConfirmedWorktree.model_validate(raw)
            key = (worktree.repo.casefold(), worktree.branch)
            owners[key].append(_Owner(session.session_id, session.started_at, worktree.confirmed_at, reclaimed=key in seen))
            seen.add(key)

    part_repositories: dict[str, set[str]] = defaultdict(set)
    for part in item.parts:
        if part.branch:
            part_repositories[part.branch].update(part.repository_ids)

    windows = {}
    if db is not None:
        for entry in db.exec(select(FactoryWorkItemRepositoryRow).where(FactoryWorkItemRepositoryRow.work_item_id == item.id)):
            windows[entry.resource_id] = entry.branch_ownership_intervals or {}
    targets: dict[tuple[str, str], BranchTarget] = {}
    repo_counts = Counter(repository.repo.casefold() for repository in item.repositories)
    for repository in item.repositories:
        repo = repository.repo.casefold()
        # A record names its repo but cannot distinguish two Project resources with that name.
        if repo_counts[repo] != 1:
            continue
        branches = legacy_branches[repo].difference(part_repositories)
        branches.update(windows.get(repository.resource_id, {}))
        branches.update(branch for branch, ids in part_repositories.items() if repository.resource_id in ids)
        if item.branch:
            branches.add(item.branch)
        for branch in sorted(branches):
            branch_owners = owners[repo, branch]
            floor = repository.branch_created_at or min((owner.started_at for owner in branch_owners), default=None)
            raw = windows.get(repository.resource_id, {}).get(branch, [])
            intervals = tuple((datetime.fromisoformat(start) if start else floor, datetime.fromisoformat(end) if end else None)
                              for start, end in raw if start or floor)
            if intervals:
                floor = intervals[0][0]
            if floor is not None:
                targets[repo, branch] = BranchTarget(
                    repo=repository.repo, resource_id=repository.resource_id, branch=branch,
                    floor=floor, owners=frozenset(branch_owners), intervals=intervals,
                )
    return targets
