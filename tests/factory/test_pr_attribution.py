from datetime import UTC, datetime, timedelta

import pytest

from cowork.factory.models import FactorySessionRecordRow
from cowork.factory.pr_attribution import branch_targets
from cowork.factory.work_item_contracts import Part, WorkItem, WorkItemRepository


START = datetime(2026, 1, 1, tzinfo=UTC)
BRANCH = "work/Feature"
ITEM_ID = "3f9a1c2e-7b4d-4c1a-9e2f-5a6b7c8d9e0f"


def at(*, minute: int) -> datetime:
    return START + timedelta(minutes=minute)


def item(*, members=(), branch=BRANCH, floor=START, parts=()) -> WorkItem:
    return WorkItem(
        id=ITEM_ID, title="Feature", owner_user_id="owner", project_id="project",
        branch=branch, created_at=START, updated_at=START, parts=list(parts), session_ids=list(members),
        repositories=[
            WorkItemRepository(resource_id="a", repo="Org/Alpha", base_branch="main", branch_created_at=floor),
            WorkItemRepository(resource_id="b", repo="Org/Beta", base_branch="main", branch_created_at=floor),
        ],
    )


def session(
    *, name, minute=1, repo="org/alpha", branch=BRANCH, confirmed=None,
    work_item_id=ITEM_ID, owner="owner", project="project",
) -> FactorySessionRecordRow:
    return FactorySessionRecordRow(
        session_id=name, started_at=at(minute=minute), user_id=owner, project_id=project,
        work_item_id=work_item_id, repo=repo, branch=branch, confirmed_worktrees=confirmed,
    )


def worktree(*, repo, minute, branch=BRANCH):
    return {"repo": repo, "branch": branch, "confirmed_at": at(minute=minute).isoformat()}


def test_two_repository_build_to_review_handover_is_evaluated_at_pr_open():
    build = session(name="build", confirmed=[
        worktree(repo="org/alpha", minute=1), worktree(repo="ORG/BETA", minute=2),
    ])
    review = session(name="review", minute=5, confirmed=[
        worktree(repo="org/alpha", minute=5), worktree(repo="org/beta", minute=8),
    ])
    targets = branch_targets(item=item(members=["build", "review"]), sessions=[review, build])
    alpha, beta = targets["org/alpha", BRANCH], targets["org/beta", BRANCH]
    assert (beta.repo, beta.resource_id) == ("Org/Beta", "b")
    assert beta.session_for(opened_at=at(minute=1)) is None
    assert alpha.session_for(opened_at=at(minute=3)) == beta.session_for(opened_at=at(minute=3)) == "build"
    assert alpha.session_for(opened_at=at(minute=5)) == "build"  # A start must precede the opening.
    assert alpha.session_for(opened_at=at(minute=6)) == "review"
    assert beta.session_for(opened_at=at(minute=7)) == "build"
    assert beta.session_for(opened_at=at(minute=8)) == "review"


def test_resumed_build_owns_only_prs_opened_after_it_reclaimed_the_worktree():
    build = session(name="build", confirmed=[
        worktree(repo="org/alpha", minute=2), worktree(repo="org/alpha", minute=12),
    ])
    review = session(name="review", minute=5, confirmed=[worktree(repo="org/alpha", minute=7)])
    targets = branch_targets(item=item(members=["build", "review"]), sessions=[review, build])
    target = targets["org/alpha", BRANCH]
    assert target.session_for(opened_at=at(minute=3)) == "build"
    assert target.session_for(opened_at=at(minute=9)) == "review"
    assert target.session_for(opened_at=at(minute=12)) == "build"


def test_empty_assignments_and_unrelated_or_incomplete_legacy_records_prove_no_owner():
    rows = [
        session(name="failed-checkout", confirmed=[]),
        session(name="other-item", work_item_id="0be4d771-25c3-4f0e-8a6d-1c2b3a4f5e6d"),
        session(name="other-user", owner="another"),
        session(name="other-project", project="another"),
        session(name="detached", branch=None),
        session(name="missing-repo", repo=None),
    ]
    work_item = item(members=[row.session_id for row in rows] + ["build"])
    rows.append(session(name="unjoined-launch", confirmed=[worktree(repo="org/alpha", minute=2)]))
    target = branch_targets(item=work_item, sessions=rows)["org/alpha", BRANCH]
    assert target.session_for(opened_at=at(minute=3)) is None
    # A later poll can use a restored day-one scalar pair, on this repository alone.
    targets = branch_targets(item=work_item, sessions=[*rows, session(name="build")])
    assert targets["org/alpha", BRANCH].session_for(opened_at=at(minute=3)) == "build"
    assert targets["org/beta", BRANCH].session_for(opened_at=at(minute=3)) is None


def test_day_one_recorded_branches_have_their_own_earliest_session_floor():
    rows = [
        session(name="older", branch="work/old", minute=2),
        session(name="newer", branch="work/old", minute=7),
        session(name="other", repo="org/beta", branch="work/old", minute=10),
    ]
    targets = branch_targets(item=item(members=["older", "newer", "other"], branch=None, floor=None), sessions=reversed(rows))
    alpha, beta = targets["org/alpha", "work/old"], targets["org/beta", "work/old"]
    assert (alpha.floor, beta.floor) == (at(minute=2), at(minute=10))
    assert alpha.session_for(opened_at=at(minute=2)) is None
    assert alpha.session_for(opened_at=at(minute=3)) == "older"
    assert alpha.session_for(opened_at=at(minute=8)) == "newer"
    assert beta.session_for(opened_at=at(minute=8)) is None
    assert beta.session_for(opened_at=at(minute=11)) == "other"


def test_reused_branch_rejects_a_pr_before_or_at_the_repository_floor():
    target = branch_targets(item=item(members=["build"], floor=at(minute=4)), sessions=[session(name="build")])["org/alpha", BRANCH]
    assert target.floor == at(minute=4)
    assert target.session_for(opened_at=at(minute=3)) is None
    assert target.session_for(opened_at=at(minute=4)) is None
    assert target.session_for(opened_at=at(minute=5)) == "build"


def test_part_branch_only_uses_its_listed_repository_and_exact_head():
    part = Part(
        label="api", behavior="Add an API", repository_ids=["a"], low_hours=1, high_hours=2,
        branch="work/API", state="running",
    )
    rows = [
        session(name="part", confirmed=[worktree(repo="org/alpha", branch="work/API", minute=2)]),
        session(name="wrong-repo-legacy", repo="org/beta", branch="work/API"),
        session(name="wrong-case", confirmed=[worktree(repo="org/alpha", branch="work/api", minute=2)]),
    ]
    targets = branch_targets(item=item(members=[row.session_id for row in rows], parts=[part]), sessions=rows)
    assert set(targets) == {("org/alpha", "work/API"), ("org/alpha", BRANCH), ("org/beta", BRANCH)}
    assert targets["org/alpha", "work/API"].session_for(opened_at=at(minute=3)) == "part"


@pytest.mark.parametrize("reverse", [False, True])
def test_tied_latest_sessions_remain_pending_in_either_read_order(reverse):
    rows = [session(name="original"), session(name="review-one", minute=3), session(name="review-two", minute=3)]
    work_item = item(members=[row.session_id for row in rows])
    target = branch_targets(item=work_item, sessions=reversed(rows) if reverse else rows)["org/alpha", BRANCH]
    assert target.session_for(opened_at=at(minute=3)) == "original"
    assert target.session_for(opened_at=at(minute=4)) is None


def test_same_repo_name_on_two_resources_cannot_select_one_accounts_worktree():
    work_item = item()
    work_item.repositories.append(
        WorkItemRepository(resource_id="other", repo="org/ALPHA", base_branch="main", branch_created_at=START)
    )
    targets = branch_targets(item=work_item, sessions=[session(name="build")])
    assert set(targets) == {("org/beta", BRANCH)}
