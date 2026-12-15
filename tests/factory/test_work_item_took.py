"""Close snapshots the measured work, and the Done row and cost report read that snapshot."""

from datetime import timedelta

import pytest

from cowork.factory import measurement_rollup_tables as tables
from cowork.factory.cost_line_contracts import WorkItemCost
from cowork.factory.lifecycle_contracts import Confirmation
from cowork.factory.measurement_contracts import Estimate
from cowork.factory.measurement_rollups import get_work_item_rollup, recover_unassigned_runs
from cowork.factory.models import FactorySessionRecordRow, FactoryWorkItemMember, FactoryWorkItemRow
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_lifecycle import transition
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_work_item_cost import OWNER, START, store


def rollup(store, item):
    with read_transaction(db_uri=store.db_uri) as db:
        return get_work_item_rollup(session=db, work_item_id=item)


def seeded_estimates(store, item, agent, basis, *, high, minute, first):
    estimate = Estimate(session_id=agent, work_item_id=item, low_hours=high / 2, high_hours=high, by="agent",
                        basis=basis, model="opus", effort="high", at=START + timedelta(minutes=minute))
    latest = estimate.model_copy(update={"high_hours": high + 2, "at": estimate.at + timedelta(seconds=20)})
    with write_transaction(db_uri=store.db_uri) as db:
        db.execute(tables.runs.update().filter_by(session_id=agent).values(estimates=[
            estimate.model_dump(mode="json"), latest.model_dump(mode="json"),
        ]))
        if first:
            db.execute(tables.items.update().filter_by(work_item_id=item).values(first_estimate=estimate.model_dump(mode="json")))


def move(store, item, action, **choice):
    return transition(db_uri=store.db_uri, owner=OWNER, ids=[item], action=action, choice=Confirmation(**choice)).results[0]


def working_item(store):
    item = store.item()
    with write_transaction(db_uri=store.db_uri) as db:
        db.get(FactoryWorkItemRow, item).state = "in_progress"
    return item


@pytest.mark.parametrize("basis", ["build_after_go", "remaining", None])
def test_close_snapshot_uses_the_first_estimate_and_survives_retry(store, basis):
    item = working_item(store)
    for agent in ("build", "review"):
        store.agent(agent, item, agent)
        store.request(agent, "opus", 1)
    if basis:
        seeded_estimates(store, item, "build", basis, high=4, minute=1, first=True)

    assert rollup(store, item).took_hours is None
    closed = move(store, item, "done", operation_id="first-close")
    took = 2 / 3600
    assert closed.took_hours == took
    assert closed.first_estimate_high_hours == (4 if basis else None)
    snapshot, = read_factory_state(db_uri=store.db_uri, owner_user_id=OWNER).work_items
    assert (snapshot.took_hours, snapshot.first_estimate_high_hours) == (closed.took_hours, closed.first_estimate_high_hours)
    ratio = took / 4 if basis == "build_after_go" else None
    assert rollup(store, item).estimate_ratio == WorkItemCost.model_validate(store.saved(item)).estimate_ratio == ratio

    store.request("build", "opus", 1)
    assert move(store, item, "done", operation_id="first-close", replay_only=True).took_hours == took
    assert move(store, item, "reopen").took_hours is None
    assert rollup(store, item).estimate_ratio is None
    assert move(store, item, "done").took_hours == 3 / 3600


def test_deleting_an_estimating_run_replaces_the_first_estimate_and_the_saved_ratio(store):
    item = working_item(store)
    for agent, minute in [("build", 0), ("debug", 5)]:
        store.agent(agent, item, agent, minute=minute)
        store.request(agent, "opus", 1)
    seeded_estimates(store, item, "build", "build_after_go", high=4, minute=1, first=True)
    seeded_estimates(store, item, "debug", "build_after_go", high=8, minute=6, first=False)
    took = move(store, item, "done").took_hours
    store.drop_records(item, "build")
    retained = rollup(store, item)
    assert (retained.first_estimate.session_id, retained.first_estimate.high_hours) == ("debug", 8)
    assert retained.took_hours == took
    assert retained.estimate_ratio == WorkItemCost.model_validate(store.saved(item)).estimate_ratio == took / 8
    store.drop_records(item, "debug")
    assert rollup(store, item).first_estimate is None
    assert rollup(store, item).estimate_ratio is None
    assert WorkItemCost.model_validate(store.saved(item)).first_estimate is None


def test_startup_repairs_previously_detached_verified_or_joined_runs_once(store):
    item = working_item(store)
    for agent in ("reserved", "joined", "unjoined", "foreign"):
        store.agent(agent, None, "build")
        store.request(agent, "opus", 1)
    # Old builds wrote the claimed item id on every session record. A verified
    # handoff or matching membership and owner/project are the proof.
    with write_transaction(db_uri=store.db_uri) as db:
        for agent in ("reserved", "joined", "unjoined", "foreign"):
            record = db.get(FactorySessionRecordRow, agent)
            record.work_item_id = item
            record.verified_launch_item = agent in {"reserved", "foreign"}
            if agent == "foreign":
                record.user_id = "another-owner"
        db.add(FactoryWorkItemMember(work_item_id=item, session_id="joined"))
    for _ in range(2):
        recover_unassigned_runs(db_uri=store.db_uri)
        recovered = rollup(store, item)
        assert recovered.session_ids == ["joined", "reserved"]
        assert recovered.working_hours == 2 / 3600
        assert recovered.usd_priced == 2 and recovered.slices[0].requests == 2
    assert move(store, item, "done").took_hours == 2 / 3600
