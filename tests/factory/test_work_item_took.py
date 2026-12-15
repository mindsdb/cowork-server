"""Close snapshots the measured work, and the Done row and cost report read that snapshot."""

from datetime import timedelta

import pytest
from pydantic import TypeAdapter

from cowork.factory import measurement_rollup_tables as tables
from cowork.factory.cost_line_contracts import WorkItemCost
from cowork.factory.event_stream import append_event
from cowork.factory.events import FactoryEvent
from cowork.factory.lifecycle_contracts import Confirmation
from cowork.factory.measurement_contracts import Estimate, RequestInput
from cowork.factory.measurement_rollups import get_work_item_rollup, recover_unassigned_runs
from cowork.factory.measurement_writer import record_request
from cowork.factory.models import FactorySessionRecordRow, FactoryWorkItemMember, FactoryWorkItemRow
from cowork.factory.records_delete import delete_agent_records, delete_all_records
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_lifecycle import transition
from cowork.factory.work_items import get_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_session_records import _launch
from tests.factory.test_work_item_cost import OWNER, START, store


EVENT = TypeAdapter(FactoryEvent)


def emit(store, agent, event_kind, seconds, *, source="hook", **data):
    append_event(db_uri=store.db_uri, event=EVENT.validate_python({
        "project_id": store.project, "user_id": OWNER, "session_id": agent, "harness": "claude_code",
        "source": source, "kind": event_kind, "at": START + timedelta(seconds=seconds), "data": data,
    }))


def rollup(store, item):
    with read_transaction(db_uri=store.db_uri) as db:
        return get_work_item_rollup(session=db, work_item_id=item)


def seeded_estimates(store, item, agent, basis, *, high, minute, first):
    estimate = Estimate(session_id=agent, work_item_id=item, low_hours=high / 2, high_hours=high, by="agent",
                        basis=basis, model="opus", effort="high", at=START + timedelta(minutes=minute))
    latest = estimate.model_copy(update={"high_hours": high + 2, "at": estimate.at + timedelta(seconds=20)})
    with write_transaction(db_uri=store.db_uri) as db:
        db.execute(tables.estimates.insert(), [
            {"session_id": agent, "value": version.model_dump(mode="json")} for version in (estimate, latest)
        ])
        if first:
            db.execute(tables.items.update().filter_by(work_item_id=item).values(first_estimate=estimate.model_dump(mode="json")))


def move(store, item, action, **choice):
    return transition(db_uri=store.db_uri, owner=OWNER, ids=[item], action=action, choice=Confirmation(**choice)).results[0]


def working_item(store):
    item = store.item()
    with write_transaction(db_uri=store.db_uri) as db:
        db.get(FactoryWorkItemRow, item).state = "in_progress"
    return item


def assert_closed_measurement(store, item, took, ratio):
    retained = rollup(store, item)
    saved = WorkItemCost.model_validate(store.saved(item))
    detail = get_work_item(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=item)
    board = read_factory_state(db_uri=store.db_uri, owner_user_id=OWNER)
    done = next(row for row in board.work_items if row.id == item)
    assert done.state == "done"
    assert detail.took_hours == done.took_hours == retained.took_hours == saved.took_hours == took
    assert retained.estimate_ratio == saved.estimate_ratio == ratio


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


@pytest.mark.parametrize("grouped", [False, True])
def test_confirmed_close_freezes_open_turn_work_once_after_its_last_observation(store, grouped):
    item = store.item()
    _launch(store=store, project=store.project, session_id="live", work_item_id=item, at=START)
    seeded_estimates(store, item, "live", "build_after_go", high=4, minute=0, first=True)
    ids = [item]
    if grouped:
        sibling = working_item(store)
        store.agent("sibling", sibling, "build")
        store.request("sibling", "opus", 1)
        ids.append(sibling)

    emit(store, "live", "turn.started", 0, turn_index=0, opened_by="user")
    for seconds in (0, 5):
        began = START + timedelta(seconds=seconds)
        record_request(db_uri=store.db_uri, now=began, request=RequestInput(
            session_id="live", turn_index=0, request_id=f"r{seconds}", model="opus", began_at=began,
            route="claude_own_sign_in", source="otel", cost_usd="0.005",
        ))
    emit(store, "live", "ask.opened", 10, ask_id="wait", kind="permission", summary="Continue?", answerable_in=["inbox"])
    emit(store, "live", "ask.answered", 20, ask_id="wait", answered_in="inbox", decision="allow")
    assert rollup(store, item).working_hours == 5 / 3600

    args = dict(db_uri=store.db_uri, owner=OWNER, ids=ids, action="done")
    preview = transition(**args, choice=Confirmation(operation_id="close-live"))
    assert preview.needs_confirm and [agent.session_id for agent in preview.running_agents] == ["live"]
    emit(store, "live", "tool.used", 30, tool_name="Read", success=True)
    choice = Confirmation(operation_id="close-live", confirm=True, confirmation_token=preview.confirmation_token)
    closed = transition(**args, choice=choice)
    assert closed.closed
    expected = {item: 20 / 3600}
    if grouped:
        expected[sibling] = 1 / 3600
    assert {row.id: row.took_hours for row in closed.results} == expected
    for closed_item, hours in expected.items():
        saved = WorkItemCost.model_validate(store.saved(closed_item))
        assert rollup(store, closed_item).working_hours == saved.working_hours == hours
    assert_closed_measurement(store, item, 20 / 3600, 20 / 3600 / 4)

    # A request spanning Close can settle after the frozen snapshot was taken.
    began = START + timedelta(seconds=35)
    record_request(db_uri=store.db_uri, now=began, request=RequestInput(
        session_id="live", turn_index=0, request_id="after-close", model="opus", began_at=began,
        route="claude_own_sign_in", source="otel", cost_usd="0.005",
    ))
    saved = WorkItemCost.model_validate(store.saved(item))
    assert saved.working_hours == rollup(store, item).working_hours == 25 / 3600
    assert saved.took_hours == 20 / 3600
    emit(store, "live", "session.ended", 40, source="launcher", reason="end_agent")
    saved = WorkItemCost.model_validate(store.saved(item))
    assert saved.working_hours == rollup(store, item).working_hours == 30 / 3600
    replayed = transition(**args, choice=choice.model_copy(update={"replay_only": True}))
    assert {row.id: row.took_hours for row in replayed.results} == expected
    assert_closed_measurement(store, item, 20 / 3600, 20 / 3600 / 4)


@pytest.mark.parametrize("deleted", ["build", "debug"])
def test_deleting_a_run_retains_only_the_survivors_work_at_close(store, deleted):
    item = working_item(store)
    for agent, minute in [("build", 0), ("debug", 5)]:
        store.agent(agent, item, agent, minute=minute)
        store.request(agent, "opus", 1)
    seeded_estimates(store, item, "build", "build_after_go", high=4, minute=1, first=True)
    seeded_estimates(store, item, "debug", "build_after_go", high=8, minute=6, first=False)
    assert move(store, item, "done").took_hours == 2 / 3600
    survivor = "debug" if deleted == "build" else "build"
    store.request(survivor, "opus", 1)
    store.drop_records(item, deleted)
    retained = rollup(store, item)
    high = 8 if survivor == "debug" else 4
    assert (retained.first_estimate.session_id, retained.first_estimate.high_hours) == (survivor, high)
    assert retained.working_hours == 2 / 3600
    assert_closed_measurement(store, item, 1 / 3600, 1 / 3600 / high)
    store.drop_records(item, survivor)
    assert rollup(store, item).first_estimate is None
    assert_closed_measurement(store, item, None, None)
    assert WorkItemCost.model_validate(store.saved(item)).first_estimate is None


@pytest.mark.parametrize("erase_all", [False, True])
def test_erasing_the_only_contributor_clears_took_including_a_live_reseed(store, erase_all):
    item = store.item()
    _launch(store=store, project=store.project, session_id="one", work_item_id=item, at=START)
    store.request("one", "opus", 1)
    seeded_estimates(store, item, "one", "build_after_go", high=2, minute=0, first=True)
    if erase_all:
        args = dict(db_uri=store.db_uri, owner=OWNER, ids=[item], action="done")
        preview = transition(**args, choice=Confirmation())
        assert transition(**args, choice=Confirmation(confirm=True, confirmation_token=preview.confirmation_token)).closed
    else:
        emit(store, "one", "session.ended", 5, source="launcher", reason="end_agent")
        assert move(store, item, "done").state == "done"
    assert_closed_measurement(store, item, 1 / 3600, 1 / 3600 / 2)
    if erase_all:
        delete_all_records(db_uri=store.db_uri, user_id=OWNER)
        assert rollup(store, item).session_ids == ["one"]
    else:
        delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id="one")
        assert rollup(store, item).session_ids == []
    assert_closed_measurement(store, item, None, None)


def test_erasing_part_of_a_legacy_snapshot_with_unknown_contributions_clears_took(store):
    item = working_item(store)
    for agent in ("one", "two"):
        store.agent(agent, item, "build")
        store.request(agent, "opus", 1)
    seeded_estimates(store, item, "two", "build_after_go", high=2, minute=0, first=True)
    assert move(store, item, "done").took_hours == 2 / 3600
    # Prior versions froze only the item total, so no surviving run can prove its share.
    with write_transaction(db_uri=store.db_uri) as db:
        db.execute(tables.runs.update().filter_by(work_item_id=item).values(work_item_close_seconds=None))
    store.drop_records(item, "one")
    assert rollup(store, item).first_estimate.session_id == "two"
    assert_closed_measurement(store, item, None, None)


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
