"""The record of a branch's cloud volume: one kept volume per branch, one agent at a time, and a delete that nothing
takes back. The row exists only in org mode, so these run on a real PostgreSQL."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

import pytest
import sqlalchemy as sa
from pydantic import ValidationError
from sqlmodel import Session

from cowork.db.scoped import MissingTenantScopeError, TenantScope
from cowork.factory import branch_volumes as volumes
from cowork.factory import write_path
from cowork.factory.caller import working_as
from cowork.factory.models import FactoryBranchVolume, FactoryWorkItemRow
from cowork.factory.work_item_contracts import new_work_item_id
from cowork.factory.work_items import WorkItemClosed, WorkItemNotFound
from cowork.factory.write_path import write_transaction
from cowork.turnqueue.agent_pod_contract import AgentPodIds
from tests.factory import test_factory_cloud_organizations as organizations
from tests.factory.test_factory_cloud_organizations import ACME, ANA, BEN, GLOBEX

factory_cloud = organizations.factory_cloud

NOW = datetime(2027, 1, 5, 12, tzinfo=UTC)
BRANCH = "feat/eng-1-fix"
BUILD, REVIEW = "1a000000-0000-4000-8000-000000000001", "1a000000-0000-4000-8000-000000000002"


class Branch:
    """One work item in one organization, its project, and writes on its volumes."""

    def __init__(self, *, cloud: organizations.Cloud, organization=ACME) -> None:
        self.cloud, self.organization = cloud, organization
        self.project_id = cloud.project(organization=organization, owner=ANA, name=f"p{str(organization)[1]}")
        self.item_id = new_work_item_id()
        with self.write() as session:
            session.add(FactoryWorkItemRow(
                id=self.item_id, owner_user_id=str(ANA), project_id=self.project_id, title="Fix the login",
                item_type="work_item", state="in_progress", flow_step=None, agent_step=None, work_kind=None, mode="manual",
                priority=0, due=None, branch=BRANCH, notes_page_id=None, parts_requested=None, combined_into=None,
                closed_reason=None, snoozed_until=None, created_at=NOW, updated_at=NOW, sources=[], origin=None, parts=[],
                prs=[], combined_from=[],
            ))

    @contextmanager
    def write(self) -> Iterator[Session]:
        with working_as(TenantScope(org_mode=True, org_id=str(self.organization), user_id=str(ANA))):
            with write_transaction(db_uri=self.cloud.db_uri) as session:
                yield session

    def pod(self, agent: str = BUILD, *, user=ANA, organization=None) -> AgentPodIds:
        return AgentPodIds(agent_id=agent, organization_id=str(organization or self.organization), user_id=str(user),
                           project_id=self.project_id)

    def volume(self, *, branch: str = BRANCH, owner=ANA, item_id: str | None = None) -> FactoryBranchVolume:
        with self.write() as session:
            return self.get(session, branch=branch, owner=owner, item_id=item_id)

    def get(self, session: Session, *, branch: str = BRANCH, owner=ANA, item_id: str | None = None) -> FactoryBranchVolume:
        return volumes.volume_for_branch(
            session=session, owner_user_id=str(owner), work_item_id=item_id or self.item_id, branch=branch, now=NOW,
        )

    def change(self, function, **arguments) -> FactoryBranchVolume | None:
        with self.write() as session:
            return function(session=session, now=arguments.pop("now", NOW), **arguments)

    def started(self, *, agent: str = BUILD, holder: AgentPodIds | None = None) -> FactoryBranchVolume:
        """The branch's volume once ``agent`` has taken it from ``holder`` and its pod is ready."""
        volume_id, pod = self.volume().id, self.pod(agent)
        assert self.change(volumes.begin_hand_off, volume_id=volume_id, holder=holder, incoming=pod)
        assert self.change(volumes.take_over, volume_id=volume_id, incoming=pod, since=NOW)
        ready = self.change(volumes.record_start, volume_id=volume_id, holder=pod, zone="us-east-1a", since=NOW)
        assert ready is not None
        return ready

    def set(self, table: str, assignment: str) -> None:
        key = "id" if table == "factory_work_items" else "work_item_id"
        self.cloud.everything(f"UPDATE {table} SET {assignment} WHERE {key} = '{self.item_id}'")

    def deleted(self) -> FactoryBranchVolume:
        """The branch's volume once its closed work item's volume was deleted. The work item is open again after."""
        volume = self.volume()
        self.set("factory_work_items", "state = 'done'")
        self.set("factory_branch_volumes", f"delete_after = '{NOW.isoformat()}'")
        assert self.change(volumes.begin_delete, volume_id=volume.id)
        done = self.change(volumes.finish_delete, volume_id=volume.id)
        self.set("factory_work_items", "state = 'in_progress'")
        assert done is not None
        return done


@pytest.fixture
def branch(factory_cloud) -> Branch:
    return Branch(cloud=factory_cloud)


# --- The name ------------------------------------------------------------------


def test_the_name_is_pinned_and_each_part_changes_it():
    parts = dict(organization_id=str(ACME), work_item_id=BUILD, branch="feat/x", generation=1)

    # printf '["0a00…0a","1a00…01","feat/x",1]' | shasum -a 256
    assert volumes.volume_name(**parts) == "bv-7ac976a0321b53b8d1ccce42e695774664f8d727"
    others = [{"organization_id": str(GLOBEX)}, {"work_item_id": REVIEW}, {"branch": "feat-x"}, {"generation": 2}]
    names = {volumes.volume_name(**{**parts, **other}) for other in others} | {volumes.volume_name(**parts)}
    assert len(names) == 5


@pytest.mark.sqlite_only
def test_a_desktop_records_no_volume(factory_home):
    with write_transaction(db_uri=factory_home.db_uri) as session, pytest.raises(MissingTenantScopeError):
        volumes.volume_for_branch(session=session, owner_user_id="owner", work_item_id=BUILD, branch=BRANCH, now=NOW)


# --- One kept volume per branch --------------------------------------------------


@pytest.mark.postgres_service
def test_a_branch_keeps_one_volume_and_another_branch_gets_its_own(branch):
    first, again, other = branch.volume(), branch.volume(), branch.volume(branch="feat/other")

    assert (again.id, again.name) == (first.id, first.name)
    assert first.name == volumes.volume_name(
        organization_id=str(ACME), work_item_id=branch.item_id, branch=BRANCH, generation=1)
    assert (first.state, first.owner_user_id, first.project_id, first.zone) == ("kept", str(ANA), branch.project_id, None)
    assert volumes.pod_ids(volume=first, slot="holder") is None
    assert other.name != first.name


@pytest.mark.postgres_service
def test_two_organizations_share_no_volume(branch, factory_cloud):
    other = Branch(cloud=factory_cloud, organization=GLOBEX)
    mine, theirs = branch.volume(), other.volume()

    assert mine.name != theirs.name
    with pytest.raises(WorkItemNotFound):
        other.volume(item_id=branch.item_id)
    assert other.change(volumes.begin_hand_off, volume_id=mine.id, holder=None, incoming=other.pod()) is None
    assert other.change(volumes.finish_delete, volume_id=mine.id) is None
    assert sorted(factory_cloud.everything("SELECT org_id::text, name FROM factory_branch_volumes")) == [
        (str(ACME), mine.name), (str(GLOBEX), theirs.name)]


@pytest.mark.postgres_service
@pytest.mark.parametrize("state", ["done", "dropped", "combined"])
def test_a_closed_work_item_gets_no_volume_and_no_new_agent(branch, state):
    volume = branch.volume()
    branch.set("factory_work_items", f"state = '{state}'")

    with pytest.raises(WorkItemClosed):
        branch.volume()
    with pytest.raises(WorkItemClosed):
        branch.volume(branch="feat/other")
    with pytest.raises(WorkItemClosed):
        branch.change(volumes.begin_hand_off, volume_id=volume.id, holder=None, incoming=branch.pod())
    assert branch.cloud.count("factory_branch_volumes") == {"factory_branch_volumes": 1}


@pytest.mark.postgres_service
def test_only_the_author_gets_the_volume(branch):
    volume = branch.volume()

    with pytest.raises(WorkItemNotFound):
        branch.volume(owner=BEN)
    for other in (branch.pod(user=BEN), branch.pod(organization=GLOBEX)):
        with pytest.raises(volumes.VolumeNotForAgent):
            branch.change(volumes.begin_hand_off, volume_id=volume.id, holder=None, incoming=other)


@pytest.mark.postgres_service
@pytest.mark.parametrize("name", ["", "a" * 256, "feat/\x00x", "feat/\nx"], ids=["empty", "long", "nul", "newline"])
def test_a_branch_no_job_can_carry_is_not_recorded(branch, name):
    with pytest.raises(ValidationError):
        branch.volume(branch=name)
    assert branch.cloud.count("factory_branch_volumes") == {"factory_branch_volumes": 0}


# --- The hand-off ------------------------------------------------------------------


@pytest.mark.postgres_service
def test_a_first_start_then_a_hand_off_keep_the_ids_each_job_needs(branch):
    volume, build, review = branch.volume(), branch.pod(BUILD), branch.pod(REVIEW)
    assert volumes.mount_of(volume=volume).may_create is True

    begun = branch.change(volumes.begin_hand_off, volume_id=volume.id, holder=None, incoming=build)
    assert (begun.handoff_phase, begun.handoff_started_at) == ("stopping", NOW)
    assert (volumes.pod_ids(volume=begun, slot="holder"), volumes.pod_ids(volume=begun, slot="incoming")) == (None, build)
    taken = branch.change(volumes.take_over, volume_id=volume.id, incoming=build, since=NOW)
    # The start isn't confirmed, so a repeat of it may still create the volume.
    assert (taken.handoff_phase, volumes.mount_of(volume=taken).may_create) == ("starting", True)
    assert (volumes.pod_ids(volume=taken, slot="holder"), volumes.pod_ids(volume=taken, slot="incoming")) == (build, None)
    ready = branch.change(volumes.record_start, volume_id=volume.id, holder=build, zone="us-east-1a", since=NOW)
    assert (ready.handoff_phase, ready.handoff_started_at, ready.zone) == (None, None, "us-east-1a")
    assert (ready.first_started_at, volumes.mount_of(volume=ready).may_create) == (NOW, False)

    later = NOW + timedelta(hours=1)
    begun = branch.change(volumes.begin_hand_off, volume_id=volume.id, holder=build, incoming=review, now=later)
    # Until the old pod's stop answers, its ids are still there to stop it with.
    assert (volumes.pod_ids(volume=begun, slot="holder"), volumes.pod_ids(volume=begun, slot="incoming")) == (build, review)
    branch.change(volumes.take_over, volume_id=volume.id, incoming=review, since=later, now=later)
    ready = branch.change(volumes.record_start, volume_id=volume.id, holder=review, zone=None, since=later, now=later)
    assert volumes.pod_ids(volume=ready, slot="holder") == review
    assert (ready.first_started_at, ready.zone, ready.name) == (NOW, "us-east-1a", volume.name)


@pytest.mark.postgres_service
def test_a_change_from_another_holder_or_phase_changes_nothing(branch):
    build, review = branch.pod(BUILD), branch.pod(REVIEW)
    volume_id = branch.started(agent=BUILD).id
    before = branch.cloud.everything("SELECT * FROM factory_branch_volumes")

    refused = [
        (volumes.begin_hand_off, dict(holder=None, incoming=review)),
        (volumes.begin_hand_off, dict(holder=review, incoming=review)),
        # The same agent under another project is another pod.
        (volumes.begin_hand_off, dict(holder=build.model_copy(update={"project_id": REVIEW}), incoming=review)),
        (volumes.take_over, dict(incoming=review, since=NOW)),
        (volumes.record_start, dict(holder=build, zone="us-east-1b", since=NOW)),
        (volumes.begin_stop, dict(holder=review)),
        (volumes.release, dict(since=NOW)),
        (volumes.claim_stale, dict(since=NOW)),
        (volumes.finish_delete, {}),
    ]
    for function, arguments in refused:
        assert branch.change(function, volume_id=volume_id, **arguments) is None, (function.__name__, arguments)
    assert branch.cloud.everything("SELECT * FROM factory_branch_volumes") == before

    assert branch.change(volumes.begin_hand_off, volume_id=volume_id, holder=build, incoming=review)
    # A second hand-off or a stop can't take over one that is under way.
    assert branch.change(volumes.begin_hand_off, volume_id=volume_id, holder=build, incoming=build) is None
    assert branch.change(volumes.begin_stop, volume_id=volume_id, holder=build) is None


@pytest.mark.postgres_service
def test_a_server_that_lost_the_hand_off_changes_nothing(branch):
    volume_id, build = branch.volume().id, branch.pod()
    later = NOW + timedelta(minutes=5)
    branch.change(volumes.begin_hand_off, volume_id=volume_id, holder=None, incoming=build)
    with branch.write() as session:
        assert volumes.stale_hand_offs(session=session, before={"stopping": NOW, "starting": later}) == []
        (stale,) = volumes.stale_hand_offs(session=session, before={"stopping": later, "starting": NOW})
    assert stale == (volume_id, NOW)

    assert branch.change(volumes.claim_stale, volume_id=volume_id, since=NOW, now=later)

    assert branch.change(volumes.claim_stale, volume_id=volume_id, since=NOW, now=later) is None
    assert branch.change(volumes.take_over, volume_id=volume_id, incoming=build, since=NOW) is None
    assert branch.change(volumes.release, volume_id=volume_id, since=NOW) is None
    released = branch.change(volumes.release, volume_id=volume_id, since=later)
    assert (released.handoff_phase, volumes.pod_ids(volume=released, slot="incoming")) == (None, None)

    # The same agent starts again, and its first server's start answers late.
    branch.change(volumes.begin_hand_off, volume_id=volume_id, holder=None, incoming=build)
    branch.change(volumes.take_over, volume_id=volume_id, incoming=build, since=NOW, now=later)
    assert branch.change(volumes.record_start, volume_id=volume_id, holder=build, zone=None, since=NOW) is None
    assert branch.change(volumes.record_start, volume_id=volume_id, holder=build, zone=None, since=later)


@pytest.mark.postgres_service
def test_a_failed_start_releases_the_volume_for_the_next_agent(branch):
    volume_id, build = branch.volume().id, branch.pod()
    branch.change(volumes.begin_hand_off, volume_id=volume_id, holder=None, incoming=build)
    branch.change(volumes.take_over, volume_id=volume_id, incoming=build, since=NOW)

    released = branch.change(volumes.release, volume_id=volume_id, since=NOW)

    assert (volumes.pod_ids(volume=released, slot="holder"), released.handoff_phase) == (None, None)
    assert volumes.mount_of(volume=released).may_create is True
    assert branch.change(volumes.begin_hand_off, volume_id=volume_id, holder=None, incoming=branch.pod(REVIEW))


# --- The delete ---------------------------------------------------------------------


@pytest.mark.postgres_service
def test_a_volume_goes_only_once_it_is_due_its_work_item_is_closed_and_nobody_has_it(branch):
    volume_id = branch.started().id

    def begin(now=NOW):
        return branch.change(volumes.begin_delete, volume_id=volume_id, now=now)

    branch.set("factory_work_items", "state = 'done'")
    assert begin() is None  # no date
    branch.set("factory_branch_volumes", f"delete_after = '{NOW.isoformat()}'")
    assert begin(NOW - timedelta(seconds=1)) is None
    branch.set("factory_work_items", "state = 'in_progress'")
    assert begin() is None  # open again, though its date stayed
    branch.set("factory_work_items", "state = 'done'")
    assert begin() is None  # its holder's pod may still write to it

    assert branch.change(volumes.begin_stop, volume_id=volume_id, holder=branch.pod())
    assert begin() is None
    assert branch.change(volumes.release, volume_id=volume_id, since=NOW)
    assert begin().state == "deleting"
    assert begin() is None


@pytest.mark.postgres_service
def test_only_a_free_volume_is_given_up_as_lost(branch):
    first = branch.started()

    def give_up():
        return branch.change(volumes.give_up, volume_id=first.id)

    assert give_up() is None  # an agent has it
    assert branch.change(volumes.begin_stop, volume_id=first.id, holder=branch.pod())
    assert give_up() is None
    assert branch.change(volumes.release, volume_id=first.id, since=NOW)

    assert give_up().state == "deleting"
    second = branch.volume()
    assert (second.generation, volumes.mount_of(volume=second).may_create) == (2, True)
    assert give_up() is None  # and the new one stays
    assert branch.volume() == second


@pytest.mark.postgres_service
def test_a_volume_in_a_hand_off_is_not_deleted(branch):
    volume_id = branch.volume().id
    branch.change(volumes.begin_hand_off, volume_id=volume_id, holder=None, incoming=branch.pod())
    branch.set("factory_work_items", "state = 'done'")
    branch.set("factory_branch_volumes", f"delete_after = '{NOW.isoformat()}'")

    assert branch.change(volumes.begin_delete, volume_id=volume_id) is None


@pytest.mark.postgres_service
def test_an_open_work_item_of_a_deleted_project_loses_its_volume_when_due(branch):
    volume_id = branch.volume().id
    branch.set("factory_branch_volumes", f"delete_after = '{NOW.isoformat()}'")
    assert branch.change(volumes.begin_delete, volume_id=volume_id) is None

    path = f"/api/v1/projects/{branch.project_id}"
    assert branch.cloud.ask("DELETE", path, organization=ACME, person=ANA).status_code == 204

    assert branch.change(volumes.begin_delete, volume_id=volume_id).state == "deleting"


@pytest.mark.postgres_service
def test_a_reopened_branch_gets_a_new_volume_and_the_old_one_never_comes_back(branch):
    old = branch.deleted()

    new = branch.volume()

    assert (old.state, new.state, old.generation, new.generation) == ("deleted", "kept", 1, 2)
    assert new.name != old.name and new.id != old.id
    assert volumes.mount_of(volume=new).may_create is True
    for function, arguments in (
        (volumes.begin_hand_off, dict(holder=None, incoming=branch.pod())), (volumes.begin_delete, {}), (volumes.finish_delete, {}),
    ):
        assert branch.change(function, volume_id=old.id, **arguments) is None
    assert branch.volume().id == new.id


@pytest.mark.postgres_service
def test_the_record_outlives_its_work_item(branch):
    volume = branch.volume()

    branch.cloud.everything(f"DELETE FROM factory_work_items WHERE id = '{branch.item_id}'")

    assert branch.cloud.everything("SELECT id FROM factory_branch_volumes") == [(volume.id,)]


# --- Two servers at once, without the Factory's one write lock --------------------------


@pytest.fixture
def servers(branch):
    """Opens a write transaction that takes no lock but its own rows', as two servers would without the lock every
    Factory write waits on today."""
    engine = write_path._postgresql_engine(db_uri=branch.cloud.db_uri, begin=(), pool_size=2)

    works_for = write_path._WorksFor(organization=str(ACME), person=None)

    @contextmanager
    def transaction() -> Iterator[Session]:
        with write_path._session(engine=engine, works_for=works_for) as session, session.begin():
            yield session

    yield transaction
    engine.dispose()


def _while_open(*, servers, first, second):
    """What ``second`` answers when it starts inside ``first``'s open transaction and can end only after it."""
    began = threading.Event()

    def run():
        with servers() as session:
            session.connection()
            began.set()
            return second(session)

    with ThreadPoolExecutor(max_workers=1) as pool:
        with servers() as session:
            mine = first(session)
            session.flush()
            waiting = pool.submit(run)
            assert began.wait(10)
            with pytest.raises(TimeoutError):
                waiting.result(timeout=0.5)
        return mine, waiting


@pytest.mark.postgres_service
def test_two_servers_record_one_volume(branch, servers):
    first, second = _while_open(servers=servers, first=branch.get, second=branch.get)

    assert second.result(timeout=10).id == first.id


def _close(item_id: str):
    return lambda session: session.connection().execute(
        sa.update(FactoryWorkItemRow).where(FactoryWorkItemRow.id == item_id).values(state="done"))


@pytest.mark.postgres_service
def test_a_close_that_commits_first_refuses_the_volume(branch, servers):
    _, second = _while_open(servers=servers, first=_close(branch.item_id), second=branch.get)

    with pytest.raises(WorkItemClosed):
        second.result(timeout=10)
    assert branch.cloud.count("factory_branch_volumes") == {"factory_branch_volumes": 0}


@pytest.mark.postgres_service
def test_a_close_waits_for_a_volume_that_is_being_recorded(branch, servers):
    """So the close's own write finds the row, and can date its delete."""
    _, second = _while_open(servers=servers, first=branch.get, second=_close(branch.item_id))

    second.result(timeout=10)
    assert branch.cloud.count("factory_branch_volumes") == {"factory_branch_volumes": 1}


@pytest.mark.postgres_service
def test_one_of_two_agents_gets_the_volume(branch, servers):
    volume_id = branch.volume().id

    def claim(agent):
        return lambda session: volumes.begin_hand_off(
            session=session, volume_id=volume_id, holder=None, incoming=branch.pod(agent), now=NOW)

    first, second = _while_open(servers=servers, first=claim(BUILD), second=claim(REVIEW))

    assert first is not None and second.result(timeout=10) is None


def _set_state(branch: Branch, state: str):
    """A close or a reopen, as ``work_items._changed`` writes it."""
    def change(session: Session) -> None:
        session.get(FactoryWorkItemRow, branch.item_id).state = state
        volumes.update_delete_dates(session=session, work_item_id=branch.item_id, now=NOW)

    return change


@pytest.fixture
def due(branch) -> str:
    """The id of a closed work item's volume that nobody has, whose days are over."""
    volume_id = branch.volume().id
    with branch.write() as session:
        _set_state(branch, "done")(session)
    branch.set("factory_branch_volumes", f"delete_after = '{NOW.isoformat()}'")
    return volume_id


def _begin_delete(volume_id: str):
    return lambda session: volumes.begin_delete(session=session, volume_id=volume_id, now=NOW)


@pytest.mark.postgres_service
def test_a_reopen_that_commits_first_stops_the_delete(branch, servers, due):
    _, second = _while_open(servers=servers, first=_set_state(branch, "in_progress"), second=_begin_delete(due))

    assert second.result(timeout=10) is None
    volume = branch.volume()
    assert (volume.id, volume.state, volume.delete_after) == (due, "kept", None)


@pytest.mark.postgres_service
def test_a_reopen_and_a_new_close_that_commit_first_stop_the_delete(branch, servers, due):
    def reopen_and_close(session):
        for state in ("in_progress", "done"):
            _set_state(branch, state)(session)
            session.flush()

    _, second = _while_open(servers=servers, first=reopen_and_close, second=_begin_delete(due))

    assert second.result(timeout=10) is None
    assert branch.cloud.everything("SELECT state, delete_after FROM factory_branch_volumes") == [("kept", NOW + volumes.KEEP_FOR)]


@pytest.mark.postgres_service
def test_a_delete_that_commits_first_leaves_the_reopened_branch_a_new_volume(branch, servers, due):
    first, second = _while_open(servers=servers, first=_begin_delete(due), second=_set_state(branch, "in_progress"))

    second.result(timeout=10)
    assert first.state == "deleting"
    assert branch.cloud.everything("SELECT state, delete_after IS NULL FROM factory_branch_volumes") == [("deleting", False)]
    assert branch.volume().generation == 2


@pytest.mark.postgres_service
def test_a_close_dates_a_volume_that_was_being_recorded(branch, servers):
    _, second = _while_open(servers=servers, first=branch.get, second=_set_state(branch, "done"))

    second.result(timeout=10)
    assert branch.cloud.everything("SELECT delete_after FROM factory_branch_volumes") == [(NOW + volumes.KEEP_FOR,)]


@pytest.mark.postgres_service
def test_one_of_two_servers_takes_a_dead_hand_off(branch, servers):
    volume_id, later = branch.volume().id, NOW + timedelta(minutes=5)
    branch.change(volumes.begin_hand_off, volume_id=volume_id, holder=None, incoming=branch.pod())

    def claim(session):
        return volumes.claim_stale(session=session, volume_id=volume_id, since=NOW, now=later)

    first, second = _while_open(servers=servers, first=claim, second=claim)

    assert first is not None and second.result(timeout=10) is None
