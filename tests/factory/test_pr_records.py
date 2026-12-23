"""Recorded GitHub observations through the Factory event and measurement writers."""

from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
import sqlalchemy as sa
from alembic import command
from sqlmodel import Session, select

from cowork.coding.project_models import RepositoryResource
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.db.session import get_engine
from cowork.factory import events, pr_records
from cowork.factory.connection_rules import migration_engine
from cowork.factory.cost_line_contracts import WorkItemCost
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.lineage import factory_alembic_config, run_factory_migrations
from cowork.factory.measurement_rollup_tables import items as rollups
from cowork.factory.measurement_rollups import get_work_item_rollup
from cowork.factory.models import FactoryPullRequestRow, FactorySessionRecordRow, FactoryWorkItemRepositoryRow, FactoryWorkItemRow
from cowork.factory.pr_provider import PRSnapshot
from cowork.factory.pr_records import apply_pr_observations
from cowork.factory.records import confirm_session_worktrees, launch_pick, read_session_record
from cowork.factory.work_item_contracts import ConfirmedWorktree, PullRequestRef, WorkItemCreate
from cowork.factory.work_item_cost import build_cost_line
from cowork.factory.work_items import create_work_item, get_work_item, join_work_item
from cowork.factory.write_path import dispose_engines, read_transaction, write_transaction
from cowork.models.project import Project
from cowork.services.project_repositories import ProjectRepositoryService


START = datetime(2026, 12, 1, tzinfo=UTC)
REPO = "sample/app"
SECOND = "sample/tools"
BRANCH = "feature/item"


@pytest.fixture
def scope(factory_home, factory_work_item_project, add_work_item_project_resources):
    run_factory_migrations(db_uri=factory_home.db_uri)
    for repo in (REPO, SECOND):
        name = repo.split("/")[1]
        add_work_item_project_resources(RepositoryResource(
            id=name, name=name, source_url=f"https://github.com/{repo}.git", default_branch="main",
        ))
    args = dict(db_uri=factory_home.db_uri, owner_user_id="owner", project_id=factory_work_item_project)
    item = create_work_item(**args, item=WorkItemCreate(title="Track PRs"))
    with write_transaction(db_uri=factory_home.db_uri) as session:
        session.get(FactoryWorkItemRow, item.id).branch = BRANCH
    return {**args, "work_item_id": item.id}


def _launch(*, scope, who="build", at=START):
    join_work_item(db_uri=scope["db_uri"], owner_user_id=scope["owner_user_id"],
                   work_item_id=scope["work_item_id"], session_id=who)
    append_event(db_uri=scope["db_uri"], event=events.SessionLaunching(
        user_id=scope["owner_user_id"], project_id=scope["project_id"], work_item_id=scope["work_item_id"],
        session_id=who, harness="claude_code", source="launcher", at=at,
        data=events.SessionLaunchingData(name=who, flow_agent="build", started_by="user", mode="manual",
                                         launch=launch_pick(launched=events.HarnessPick(harness="claude_code", mode="manual"))),
    ))


def _confirm(*, scope, who="build", repos=(REPO, SECOND), at=START):
    with write_transaction(db_uri=scope["db_uri"]) as session:
        confirm_session_worktrees(
            session=session, owner_user_id=scope["owner_user_id"], project_id=scope["project_id"],
            work_item_id=scope["work_item_id"], session_id=who,
            assignments=[ConfirmedWorktree(repo=repo, branch=BRANCH, confirmed_at=at) for repo in repos],
        )


def _pr(*, repo=REPO, number=1, state="draft", minute=1, opened=1, ci="pending", head="aaa", **updates):
    at = START + timedelta(minutes=minute)
    return PRSnapshot(repo=repo, number=number, branch=BRANCH, head_sha=head, state=state,
                      opened_at=START + timedelta(minutes=opened), updated_at=at,
                      merged_at=at if state == "merged" else None, closed_at=at if state in {"closed", "merged"} else None,
                      ci=ci, failing_checks=("unit",) if ci == "failing" else (), **updates)


def _summary(*, scope):
    with read_transaction(db_uri=scope["db_uri"]) as session:
        item = get_work_item_rollup(session=session, work_item_id=scope["work_item_id"])
        return item.outcome, item.finished_at


def _events(*, scope):
    return [row for row in events_after(db_uri=scope["db_uri"], after=0) if row.source == "pr_worker"]


def test_confirmations_are_idempotent_and_scope_the_repo_and_its_time(scope):
    _launch(scope=scope)
    assert read_session_record(db_uri=scope["db_uri"], session_id="build").confirmed_worktrees == []
    apply_pr_observations(**scope, observations=[_pr()])
    assert _events(scope=scope) == []
    _confirm(scope=scope, repos=(REPO,), at=START + timedelta(minutes=2))
    _confirm(scope=scope, repos=(REPO,), at=START + timedelta(minutes=9))
    with pytest.raises(ValueError, match="selected repository"):
        _confirm(scope=scope, repos=("outside/other",))
    with pytest.raises(ValueError, match="session of the work item"):
        _confirm(scope={**scope, "owner_user_id": "other"})
    record = read_session_record(db_uri=scope["db_uri"], session_id="build")
    assert record.confirmed_worktrees == [ConfirmedWorktree(repo=REPO, branch=BRANCH, confirmed_at=START + timedelta(minutes=2))]
    apply_pr_observations(**scope, observations=[_pr(), _pr(repo=SECOND), _pr(number=2, minute=3, opened=3)])
    assert [(e.kind, e.data["number"]) for e in _events(scope=scope)] == [("pr.state", 2), ("ci.state", 2)]


def test_outcomes_across_repositories_restart_and_late_session(scope):
    _launch(scope=scope)
    _confirm(scope=scope)
    opened = _pr(ci="failing")
    merged = _pr(repo=SECOND, state="merged", minute=4, ci="passing")
    apply_pr_observations(**scope, observations=[opened, merged])
    assert _summary(scope=scope) == ("open", None)
    assert _events(scope=scope)[1].data["failing_checks"] == ["unit"]
    dispose_engines()
    apply_pr_observations(**scope, observations=[opened, merged])
    assert len(_events(scope=scope)) == 4
    # The PR timestamp is unchanged while another check completes.
    passing = opened.model_copy(update={"ci": "passing", "failing_checks": (),
                                        "ci_updated_at": START + timedelta(minutes=5)})
    apply_pr_observations(**scope, observations=[passing, opened])
    assert [row.data["state"] for row in _events(scope=scope) if row.kind == "ci.state"] == ["failing", "passing", "passing"]
    both = _pr(state="merged", minute=6, ci="passing")
    apply_pr_observations(**scope, observations=[both], complete=False)
    assert _summary(scope=scope) == ("open", None)
    apply_pr_observations(**scope, observations=[])
    assert _summary(scope=scope) == ("merged", both.merged_at)
    _launch(scope=scope, who="review", at=START + timedelta(minutes=7))
    for who, expected in (("review", []), ("build", [REPO, SECOND])):
        record = read_session_record(db_uri=scope["db_uri"], session_id=who)
        assert (record.outcome, record.outcome_source, [pr.repo for pr in record.prs]) == ("merged", "pr", expected)


def test_a_merge_the_worker_observes_saves_the_work_items_cost_line(scope):
    _launch(scope=scope)
    _confirm(scope=scope, repos=(REPO,))
    apply_pr_observations(**scope, observations=[_pr(state="merged", minute=4, ci="passing")])
    with read_transaction(db_uri=scope["db_uri"]) as session:
        saved = session.scalar(sa.select(rollups.c.cost_line).where(rollups.c.work_item_id == scope["work_item_id"]))
        assert WorkItemCost.model_validate(saved) == build_cost_line(session=session, work_item_id=scope["work_item_id"])
    line = WorkItemCost.model_validate(saved)
    assert (line.outcome, [(pr.repo, pr.number) for pr in line.prs]) == ("merged", [(REPO, 1)])


def test_supersession_uses_repository_and_github_times_independent_of_discovery_order(scope):
    _launch(scope=scope)
    _confirm(scope=scope)
    abandoned = _pr(state="closed", minute=4)
    other = _pr(repo=SECOND, state="closed", minute=4)
    replacement = _pr(number=3, opened=5, minute=7, state="merged")
    peer = _pr(number=2, opened=3, minute=8, state="closed")
    apply_pr_observations(**scope, observations=[other, abandoned, peer])
    assert _summary(scope=scope) == ("abandoned", None)
    apply_pr_observations(**scope, observations=[replacement])
    with read_transaction(db_uri=scope["db_uri"]) as session:
        for snap, expected in ((abandoned, {"repo": REPO, "number": 3}), (peer, None), (other, None)):
            row = session.get(FactoryPullRequestRow, ("owner", snap.origin, snap.repo, snap.number))
            assert row.superseded_by == expected
    assert _summary(scope=scope) == ("merged", replacement.merged_at)


def test_explicit_link_preserves_session_and_manual_branch_and_skips_a_changed_host(scope):
    _launch(scope=scope)
    _launch(scope=scope, who="review")
    explicit = PullRequestRef(repo="other/manual", branch="another", number=12, state="open", ci="none",
                              session_id="review", linked_by="user", merge_after=["sample/app#1"])
    with write_transaction(db_uri=scope["db_uri"]) as session:
        session.get(FactoryWorkItemRow, scope["work_item_id"]).prs = [explicit.model_dump()]
    snap = _pr(repo=explicit.repo, number=12, state="merged").model_copy(update={"branch": "another"})
    apply_pr_observations(**scope, observations=[snap])
    applied = get_work_item(**{key: val for key, val in scope.items() if key != "project_id"}).prs
    assert applied == [explicit.model_copy(update={"state": "merged", "ci": "pending"})]
    assert {row.session_id for row in _events(scope=scope)} == {"review"}
    apply_pr_observations(**scope, observations=[snap.model_copy(update={"origin": "https://git.example", "state": "draft"})])
    assert len(_events(scope=scope)) == 2
    assert _summary(scope=scope) == ("merged", snap.merged_at)


def test_failure_rolls_back_links_events_and_outcome_together(scope, monkeypatch):
    _launch(scope=scope)
    _confirm(scope=scope)
    real_append = pr_records.append_in_transaction

    def interrupt(**args):
        if args["event"].kind == "ci.state":
            raise RuntimeError("simulated interruption")
        return real_append(**args)

    with monkeypatch.context() as patch:
        patch.setattr(pr_records, "append_in_transaction", interrupt)
        with pytest.raises(RuntimeError, match="simulated"):
            apply_pr_observations(**scope, observations=[_pr()])
    assert not _events(scope=scope)
    assert _summary(scope=scope) == (None, None)
    apply_pr_observations(**scope, observations=[_pr()])
    assert len(_events(scope=scope)) == 2


def test_new_head_retains_last_complete_ci_until_its_own_checks_arrive(scope):
    _launch(scope=scope)
    _confirm(scope=scope)
    old = _pr(ci="failing")
    apply_pr_observations(**scope, observations=[old])
    new = _pr(head="bbb", state="merged", ci=None, minute=2)
    # A response read before merge may arrive later with the same second's updated_at.
    stale = old.model_copy(update={"updated_at": new.updated_at, "ci": "passing", "failing_checks": (),
                                   "ci_updated_at": new.updated_at + timedelta(hours=1)})
    apply_pr_observations(**scope, observations=[new, stale])
    with read_transaction(db_uri=scope["db_uri"]) as session:
        row = session.get(FactoryPullRequestRow, ("owner", new.origin, REPO, 1))
        assert (row.state, row.head_sha, row.ci, row.ci_updated_at) == ("merged", "bbb", "failing", None)
    apply_pr_observations(**scope, observations=[new.model_copy(update={"ci": "passing"})])
    assert [(e.kind, e.data["state"]) for e in _events(scope=scope)] == [
        ("pr.state", "draft"), ("ci.state", "failing"), ("pr.state", "merged"), ("ci.state", "passing"),
    ]


def test_late_premerge_snapshot_cannot_complete_the_terminal_ci_read_on_the_same_head(scope):
    _launch(scope=scope)
    _confirm(scope=scope)
    pending = _pr(ci="pending")
    merged = _pr(state="merged", ci=None, minute=2)
    apply_pr_observations(**scope, observations=[pending, merged, pending])
    with read_transaction(db_uri=scope["db_uri"]) as session:
        row = session.get(FactoryPullRequestRow, ("owner", merged.origin, REPO, 1))
        assert (row.state, row.ci, row.ci_updated_at) == ("merged", "pending", None)
    apply_pr_observations(**scope, observations=[merged.model_copy(update={"ci": "passing"})])
    assert [e.data["state"] for e in _events(scope=scope) if e.kind == "ci.state"] == ["pending", "passing"]


def test_cleared_checks_have_a_distinct_event_even_at_the_same_pr_timestamp(scope):
    _launch(scope=scope)
    _confirm(scope=scope)
    failing = _pr(ci="failing")
    apply_pr_observations(**scope, observations=[failing])
    cursor = _events(scope=scope)[-1].seq
    empty = _pr(head="bbb", ci="none")
    apply_pr_observations(**scope, observations=[empty])
    dispose_engines()
    apply_pr_observations(**scope, observations=[empty])
    later = events_after(db_uri=scope["db_uri"], after=cursor)
    assert [(e.kind, e.data["state"], e.data["ci"]) for e in later] == [("pr.state", "draft", "none")]


def test_another_items_unpolled_explicit_link_reserves_a_pr(scope):
    _launch(scope=scope)
    _confirm(scope=scope)
    args = {key: value for key, value in scope.items() if key != "work_item_id"}
    other = create_work_item(**args, item=WorkItemCreate(title="A prior link"))
    explicit = PullRequestRef(repo=REPO.upper(), number=2, branch=BRANCH, session_id="another",
                              linked_by="user", merge_after=[], state="draft", ci="none")
    with write_transaction(db_uri=scope["db_uri"]) as session:
        session.get(FactoryWorkItemRow, other.id).prs = [explicit.model_dump()]
    apply_pr_observations(**scope, observations=[_pr(number=2), _pr(number=3)])
    assert {e.data["number"] for e in _events(scope=scope)} == {3}


def _next_generation(*, scope, started, project_id=None):
    args = {key: value for key, value in scope.items() if key != "work_item_id"}
    if project_id is not None:
        args["project_id"] = project_id
    item = create_work_item(**args, item=WorkItemCreate(title="Reuse the work branch"))
    with write_transaction(db_uri=scope["db_uri"]) as session:
        item_id = item.id
        session.get(FactoryWorkItemRow, item_id).branch = BRANCH
        session.get(FactoryWorkItemRepositoryRow, (item_id, 0)).branch_created_at = started
    return {**args, "work_item_id": item.id}


def test_branch_recreation_scopes_ownership_before_either_worker_poll(scope):
    _launch(scope=scope)
    _confirm(scope=scope)
    later = START + timedelta(minutes=5)
    reused = _next_generation(scope=scope, started=later)
    with write_transaction(db_uri=scope["db_uri"]) as session:
        session.get(FactoryWorkItemRow, scope["work_item_id"]).state = "done"

    first = _pr(number=1, minute=4, opened=3, state="merged")
    boundary = _pr(number=2, minute=5, opened=5)
    new = _pr(number=3, minute=9, opened=9)
    # A new branch has been created but its taking session isn't confirmed yet.
    apply_pr_observations(**scope, observations=[first, boundary, new])
    assert _summary(scope=scope) == ("merged", first.merged_at)
    assert {e.data["number"] for e in _events(scope=scope)} == {1}
    _launch(scope=reused, who="new-build", at=later)
    _confirm(scope=reused, who="new-build", at=later + timedelta(minutes=2))
    apply_pr_observations(**reused, observations=[first, boundary, new])
    apply_pr_observations(**scope, observations=[new])
    assert {(e.work_item_id, e.data["number"], e.session_id) for e in _events(scope=scope)} == {
        (scope["work_item_id"], 1, "build"), (reused["work_item_id"], 3, "new-build"),
    }

    explicit = PullRequestRef(repo=REPO, number=4, branch=BRANCH, session_id="build",
                              linked_by="user", merge_after=[], state="draft", ci="none")
    with write_transaction(db_uri=scope["db_uri"]) as session:
        row = session.get(FactoryWorkItemRow, scope["work_item_id"])
        row.prs = [*row.prs, explicit.model_dump()]
    manually_linked = new.model_copy(update={"number": 4})
    apply_pr_observations(**reused, observations=[manually_linked])
    apply_pr_observations(**scope, observations=[manually_linked])
    assert {(e.work_item_id, e.session_id, e.data["linked_by"]) for e in _events(scope=scope)
            if e.kind == "pr.state" and e.data["number"] == 4} == {(scope["work_item_id"], "build", "user")}


def test_tied_work_item_generations_leave_the_pr_pending(scope):
    _launch(scope=scope)
    _confirm(scope=scope)
    tied = _next_generation(scope=scope, started=START)
    _launch(scope=tied, who="new")
    _confirm(scope=tied, who="new")
    for contender in (scope, tied):
        apply_pr_observations(**contender, observations=[_pr()])
    assert _events(scope=scope) == []


@pytest.fixture
def enterprise_scope(scope, factory_home):
    with Session(get_engine(scope["db_uri"])) as session:
        connection = [{"provider": "github", "name": "work"}]
        session.get(Project, UUID(scope["project_id"])).code_connections = connection
        project = Project(name="enterprise", path=str(factory_home.home / "projects" / "enterprise"),
                          code_connections=connection)
        session.add(project)
        session.commit()
        project_id = str(project.id)
        ProjectRepositoryService(ScopedSession(session, LOCAL_SCOPE)).add_resource(project, RepositoryResource(
            id="app", name="app", source_url=f"https://git.example/{REPO}.git", default_branch="main",
        ))
    return _next_generation(scope=scope, project_id=project_id, started=START + timedelta(minutes=2))


def test_branch_recreation_on_another_github_host_does_not_steal_a_pr(scope, enterprise_scope):
    _launch(scope=scope)
    _confirm(scope=scope)
    other = enterprise_scope
    _launch(scope=other, who="enterprise-build", at=START + timedelta(minutes=3))
    _confirm(scope=other, who="enterprise-build", repos=(REPO,), at=START + timedelta(minutes=3))
    public = _pr(number=7, minute=8, opened=8)
    enterprise = public.model_copy(update={"origin": "https://git.example"})
    apply_pr_observations(**scope, observations=[public])
    apply_pr_observations(**other, observations=[enterprise])
    assert {e.session_id for e in _events(scope=scope)} == {"build", "enterprise-build"}


def _explicit(*, scope, who, number):
    ref = PullRequestRef(repo=REPO, number=number, branch=BRANCH, session_id=who, linked_by="user",
                         merge_after=[], state="open", ci="none")
    with write_transaction(db_uri=scope["db_uri"]) as session:
        session.get(FactoryWorkItemRow, scope["work_item_id"]).prs = [ref.model_dump(mode="json")]


@pytest.mark.parametrize("enterprise_first", [False, True])
def test_unpolled_explicit_links_on_distinct_hosts_keep_both_owners(scope, enterprise_scope, enterprise_first):
    public = _pr(number=7, state="merged")
    enterprise = _pr(number=7, origin="https://git.example", state="closed")
    pending = [(scope, "build", public), (enterprise_scope, "enterprise-build", enterprise)]
    for target, who, pr in pending:
        _launch(scope=target, who=who)
        _explicit(scope=target, who=who, number=pr.number)
    for target, _, pr in reversed(pending) if enterprise_first else pending:
        apply_pr_observations(**target, observations=[pr])
    with read_transaction(db_uri=scope["db_uri"]) as session:
        for target, who, pr in pending:
            row = session.get(FactoryPullRequestRow, ("owner", pr.origin, REPO, 7))
            assert row is not None
            assert (row.work_item_id, row.session_id, row.state) == (target["work_item_id"], who, pr.state)
    assert {(e.session_id, e.data["linked_by"]) for e in _events(scope=scope) if e.kind == "pr.state"} == {
        ("build", "user"), ("enterprise-build", "user"),
    }


@pytest.mark.parametrize("binding", ["inaccessible", "ambiguous"])
def test_unpolled_explicit_link_with_unknown_origin_reserves_the_claim(scope, enterprise_scope, binding):
    _launch(scope=scope)
    _confirm(scope=scope)
    _launch(scope=enterprise_scope, who="enterprise-build")
    _explicit(scope=enterprise_scope, who="enterprise-build", number=7)
    with Session(get_engine(scope["db_uri"])) as session:
        project = session.get(Project, UUID(enterprise_scope["project_id"]))
        if binding == "inaccessible":
            project.code_connections = []
            session.commit()
        else:
            ProjectRepositoryService(ScopedSession(session, LOCAL_SCOPE)).add_resource(project, RepositoryResource(
                id="mirror", name="mirror", source_url=f"https://git-mirror.example/{REPO}.git", default_branch="main",
            ))
    # Opened before the competing branch generation, so only the unpolled explicit link reserves #7.
    apply_pr_observations(**scope, observations=[_pr(number=7), _pr(number=8)])
    assert {e.data["number"] for e in _events(scope=scope)} == {8}


@pytest.mark.sqlite_only  # It runs the SQLite lineage.
def test_upgrade_preserves_an_old_sessions_primary_repo_and_distinguishes_missing_confirmations(scope):
    _launch(scope=scope)
    engine = migration_engine(db_uri=scope["db_uri"])
    try:
        with engine.begin() as conn:
            config = factory_alembic_config()
            config.attributes["connection"] = conn
            command.downgrade(config, "863f40b5d671")
            conn.exec_driver_sql("UPDATE factory_session_records SET repo=?, branch=?", (REPO, BRANCH))
    finally:
        engine.dispose()
    run_factory_migrations(db_uri=scope["db_uri"])
    with read_transaction(db_uri=scope["db_uri"]) as session:
        row = session.get(FactorySessionRecordRow, "build")
        assert (row.repo, row.branch, row.confirmed_worktrees) == (REPO, BRANCH, None)
    # An upgrade after a downgrade gives the work item a new ID, which its session's record carries.
    assert row.work_item_id != scope["work_item_id"]
    scope = {**scope, "work_item_id": row.work_item_id}
    apply_pr_observations(**scope, observations=[_pr(), _pr(repo=SECOND)])
    assert {(e.data["repo"], e.session_id) for e in _events(scope=scope)} == {(REPO, "build")}


def test_pr_discovery_uses_retirement_windows_but_follows_an_existing_link(scope):
    _launch(scope=scope)
    _confirm(scope=scope, repos=(REPO,))
    apply_pr_observations(**scope, observations=[_pr(number=1, state="open")])
    with write_transaction(db_uri=scope["db_uri"]) as db:
        row = db.exec(select(FactoryWorkItemRepositoryRow).where(
            FactoryWorkItemRepositoryRow.work_item_id == scope["work_item_id"], FactoryWorkItemRepositoryRow.repo == REPO,
        )).one()
        row.branch_ownership_intervals = {BRANCH: [[None, (START + timedelta(minutes=3)).isoformat()]]}
    apply_pr_observations(**scope, observations=[_pr(number=1, state="merged", minute=5),
                                                _pr(number=2, opened=2, minute=5),
                                                _pr(number=3, opened=4, minute=5)])
    item = get_work_item(db_uri=scope["db_uri"], owner_user_id="owner", work_item_id=scope["work_item_id"])
    assert {(pr.number, pr.state) for pr in item.prs} == {(1, "merged"), (2, "draft")}
