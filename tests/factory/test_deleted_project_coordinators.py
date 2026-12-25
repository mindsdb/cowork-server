"""A deleted project's coordinator leaves the Agents list, the Inbox and search, never comes back, and is owed its end."""

from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
from sqlmodel import Session, SQLModel, select

from cowork.api.v1.endpoints import projects as project_routes
from cowork.db import session as db_session
from cowork.db.session import get_engine
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Ask, Grant
from cowork.factory.contract import (
    FACTORY_COORDINATOR_PATH, FACTORY_SIGNED_IN_HEADER, SESSION_END_PATH, STOP_NOW_PATH, STOP_READY_PATH,
)
from cowork.factory.coverage import NOTHING_ARRIVING_AFTER
from cowork.factory.deleted_projects import deleted_project_coordinators
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.events import SessionLaunching, SessionLaunchingData, TurnEnded, TurnEndedData, TurnStarted, TurnStartedData
from cowork.factory.models import AskRow, FactorySessionRow
from cowork.factory.notifier import StreamNotifier
from cowork.factory.search import FACTORY_SEARCH_PATH
from cowork.factory.session_rows import read_session_state
from cowork.factory.snapshot import _read_snapshot, read_factory_state
from cowork.factory.start_box import AgentProposal, propose_agent
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item
from cowork.factory.write_path import read_transaction
from cowork.models.project import Project
from tests.factory.test_coordinator import _start
from tests.factory.test_coordinator_replacement import reserve, reviewed_replacement
from tests.factory.test_hosted_tab_relaunch import (
    Agent, exited, launched, open_permission, relaunch, restorable, spawned, stop_now,
)
from tests.factory.test_launch_go import DESKTOP, OWNER, START_HEADERS, WINDOW, _client, check, store  # noqa: F401
from tests.factory.test_session_resume import preview


@pytest.fixture
async def window(store, monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    # The project delete runs on Cowork's own store and cascades through its tables.
    monkeypatch.setattr(db_session.settings.database, "uri", store.db_uri)
    SQLModel.metadata.create_all(get_engine(store.db_uri))
    async with _client() as client:
        yield client


@pytest.fixture
def state_changes(monkeypatch) -> list[StreamNotifier]:
    published = []
    monkeypatch.setattr(StreamNotifier, "publish_state_change", lambda self: published.append(self))
    return published


async def starting(client, *, project_id: str) -> Agent:
    """A coordinator whose process registered and ran no turn yet, so it still owes its start line."""
    opening = await client.post(FACTORY_COORDINATOR_PATH, headers=START_HEADERS, json=_start(project_id))
    assert opening.status_code == 201, opening.text
    session_id = str(uuid4())
    go = await check(client, session_id=session_id, ask_id=opening.json()["proposal_ask_id"])
    assert go.status_code == 200, go.text
    agent = Agent(session_id=session_id, launch_seq=go.json()["launch_seq"], conversation=str(uuid4()))
    await spawned(client=client, agent=agent)
    return agent


async def coordinator(client, store, *, project_id: str) -> Agent:
    agent = await starting(client, project_id=project_id)
    scope = dict(user_id=OWNER, project_id=project_id, session_id=agent.session_id, harness="claude_code", source="hook",
                 harness_session_id=agent.conversation)
    append_event(db_uri=store.db_uri, event=TurnStarted(**scope, data=TurnStartedData(turn_index=1, opened_by="user")))
    append_event(db_uri=store.db_uri, event=TurnEnded(**scope, data=TurnEndedData(turn_index=1, reason="stop")))
    return agent


async def delete_project(client, project_id: str):
    return await client.delete(f"/api/v1/projects/{project_id}", headers=WINDOW)


async def ready(client) -> dict:
    batch = await client.post(STOP_READY_PATH, headers=DESKTOP)
    assert batch.status_code == 200, batch.text
    return batch.json()


async def end(client, session_id: str) -> None:
    ended = await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP, json={})
    assert ended.status_code == 204, ended.text


def listed(store) -> set[str]:
    return {row.session_id for row in read_factory_state(db_uri=store.db_uri, owner_user_id=OWNER).sessions}


def open_asks(store) -> set[str]:
    return {ask.ask_id for ask in read_factory_state(db_uri=store.db_uri, owner_user_id=OWNER).open_asks}


async def found(client, query: str) -> set[str]:
    answer = await client.get(FACTORY_SEARCH_PATH, params={"q": query}, headers={**WINDOW, FACTORY_SIGNED_IN_HEADER: "1"})
    assert answer.status_code == 200, answer.text
    return {hit["id"] for hit in answer.json()["results"] if hit["type"] == "agent"}


def permission(store, *, session_id: str, project_id: str) -> str:
    ask_id = f"permission-{uuid4().hex[:8]}"
    opened = get_ask_broker(db_uri=store.db_uri).open(
        ask=Ask(ask_id=ask_id, kind="permission", session_id=session_id, harness="claude_code", summary="Run the tests",
                answerable_in=["inbox"], grant=Grant(type="command", command="pnpm test")),
        user_id=OWNER, project_id=project_id, source="hook", tool_name="Bash",
    )
    assert opened is not None
    return ask_id


async def test_a_deleted_projects_coordinator_leaves_every_list_and_its_end_is_owed_until_it_ends(
    window, store, add_factory_project, state_changes,
):
    other = add_factory_project(name="beta")
    gone = await coordinator(window, store, project_id=store.project_id)
    kept = await coordinator(window, store, project_id=other)
    assert {gone.session_id, kept.session_id} <= listed(store)
    assert {gone.session_id, kept.session_id} <= await found(window, "coord")
    assert "ending_coordinators" not in await ready(window)
    state_changes.clear()

    deleted = await delete_project(window, store.project_id)
    assert deleted.status_code == 204, deleted.text
    assert len(state_changes) == 1
    assert listed(store) & {gone.session_id, kept.session_id} == {kept.session_id}
    assert await found(window, "coord") & {gone.session_id, kept.session_id} == {kept.session_id}
    batch = await ready(window)
    assert (batch["ending_coordinators"], batch["pending"]) == ([gone.session_id], True)

    # Cowork quit before the end: the next start restores the other project's coordinator alone and still owes this end.
    for agent in (gone, kept):
        await exited(client=window, agent=agent, quitting=True)
    assert {tab["session_id"] for tab in await restorable(client=window)} == {kept.session_id}
    assert (await ready(window))["ending_coordinators"] == [gone.session_id]

    await end(window, gone.session_id)
    batch = await ready(window)
    assert "ending_coordinators" not in batch and batch["pending"] is False
    assert read_session_state(db_uri=store.db_uri, user_id=OWNER, project_id=store.project_id,
                              session_id=gone.session_id) == "done"
    # Its records stay, and an ended coordinator stays off the list.
    assert any(row.session_id == gone.session_id for row in events_after(db_uri=store.db_uri, after=0))
    assert listed(store) & {gone.session_id, kept.session_id} == {kept.session_id}


async def test_a_stopped_coordinator_whose_project_goes_ends_for_good_and_not_for_a_resume(window, store):
    gone = await coordinator(window, store, project_id=store.project_id)
    stopped = await window.post(STOP_NOW_PATH, headers=DESKTOP, json={"session_id": gone.session_id})
    assert [listed["session_id"] for listed in stopped.json()["stopped_coordinators"]] == [gone.session_id]
    assert (await delete_project(window, store.project_id)).status_code == 204
    batch = await ready(window)
    assert (batch["ending_coordinators"], "stopped_coordinators" in batch) == ([gone.session_id], False)
    await end(window, gone.session_id)
    assert (await ready(window))["pending"] is False


async def test_only_the_coordinators_cards_leave_the_inbox(window, store):
    worker = await launched(client=window, store=store)
    gone = await coordinator(window, store, project_id=store.project_id)
    coordinators_own = permission(store, session_id=gone.session_id, project_id=store.project_id)
    workers_own = open_permission(store=store, agent=worker)
    item = create_work_item(db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id,
                            item=WorkItemCreate(title="Fix the login test", work_kind="tests"))
    next_agent = propose_agent(
        db_uri=store.db_uri, owner=OWNER, project_id=store.project_id, proposed_by_session_id=gone.session_id,
        proposed_by_name="coord",
        proposal=AgentProposal(flow_agent="start_work", work_item_id=item.id, start_line="Work on the login test."),
    ).ask_id
    assert open_asks(store) == {coordinators_own, workers_own, next_agent}
    assert (await delete_project(window, store.project_id)).status_code == 204
    # The next-agent card it proposed belongs to the work item, which stays.
    assert open_asks(store) == {workers_own, next_agent}
    assert listed(store) == {worker.session_id}


async def test_a_replacement_still_starting_is_ended_with_its_project_and_leaves_no_card(window, store):
    body = await reviewed_replacement(window, store)
    new = await reserve(window, store, body)
    assert (await delete_project(window, store.project_id)).status_code == 204
    owed = (await ready(window))["ending_coordinators"]
    assert set(owed) == {body["target_session_id"], new.session_id}
    for session_id in owed:
        await end(window, session_id)
    assert "ending_coordinators" not in await ready(window)
    assert not listed(store) & set(owed)
    assert open_asks(store) == set()


@pytest.mark.parametrize("intent, stopped, refusal", [
    ("resume", True, "not_resumable"), ("reopen", False, "not_reopenable"),
])
async def test_no_click_brings_a_deleted_projects_coordinator_back(window, store, intent, stopped, refusal):
    agent = await coordinator(window, store, project_id=store.project_id)
    if stopped:
        await stop_now(client=window, agent=agent)
    else:
        await end(window, agent.session_id)
        await exited(client=window, agent=agent, quitting=False)
    assert (await delete_project(window, store.project_id)).status_code == 204
    refused = await relaunch(client=window, session_id=agent.session_id, intent=intent, seq=agent.launch_seq)
    assert (refused.status_code, refused.json()["detail"]) == (409, refusal)


@pytest.mark.parametrize("deleted, answer", [(False, (200, None)), (True, (409, "not_startable_again"))])
async def test_start_again_refuses_only_a_deleted_projects_coordinator(window, store, deleted, answer):
    agent = await starting(window, project_id=store.project_id)
    await exited(client=window, agent=agent, quitting=True)
    if deleted:
        assert (await delete_project(window, store.project_id)).status_code == 204
    again = await relaunch(client=window, session_id=agent.session_id, intent="start_again", seq=agent.launch_seq)
    assert (again.status_code, again.json().get("detail")) == answer


async def test_today_still_counts_a_deleted_projects_coordinator_whose_cost_is_unavailable(window, store):
    gone = await coordinator(window, store, project_id=store.project_id)
    # Its turn sent no request, so its cost reads unavailable once the turn ended that long ago.
    now = datetime.now(UTC) + 2 * NOTHING_ARRIVING_AFTER
    before = _read_snapshot(db_uri=store.db_uri, now=now, owner_user_id=OWNER)
    assert [(cost.session_id, cost.cost_unavailable) for cost in before.session_costs] == [(gone.session_id, True)]
    assert before.today.agents_without_cost == 1
    assert (await delete_project(window, store.project_id)).status_code == 204
    after = _read_snapshot(db_uri=store.db_uri, now=now, owner_user_id=OWNER)
    assert after.session_costs == []
    assert after.today.agents_without_cost == 1


async def test_an_agent_of_a_deleted_project_resumes_without_its_coordinator(window, store):
    worker = await launched(client=window, store=store)
    companion = await coordinator(window, store, project_id=store.project_id)
    for agent in (worker, companion):
        await stop_now(client=window, agent=agent)
    before = (await preview(client=window, session_id=worker.session_id)).json()
    assert before["coordinator"]["session_id"] == companion.session_id
    assert (await delete_project(window, store.project_id)).status_code == 204
    assert (await preview(client=window, session_id=worker.session_id)).json()["coordinator"] is None


async def test_a_refused_delete_publishes_nothing(window, state_changes):
    assert (await delete_project(window, str(uuid4()))).status_code == 404
    assert state_changes == []


async def test_a_failed_publish_leaves_the_delete_done(window, store, monkeypatch, caplog):
    def broken(self):
        raise RuntimeError("no stream")

    monkeypatch.setattr(StreamNotifier, "publish_state_change", broken)
    assert (await delete_project(window, store.project_id)).status_code == 204
    warnings = [record for record in caplog.records if record.name == project_routes.logger.name]
    assert [record.error_type for record in warnings] == ["RuntimeError"]


def launching(db_uri: str, *, project_id: str, session_id: str) -> None:
    append_event(db_uri=db_uri, event=SessionLaunching(
        user_id=OWNER, project_id=project_id, session_id=session_id, harness="claude_code", source="launcher",
        data=SessionLaunchingData(name=session_id, flow_agent="coordinator", mode="manual", launch_mode="own_login"),
    ))


def test_a_project_of_another_organization_and_an_id_no_project_could_have_keep_their_coordinators(store):
    with Session(get_engine(store.db_uri)) as session:
        project = Project(name="theirs", path=str(store.home / "theirs"), org_id="org-2")
        session.add(project)
        session.commit()
        elsewhere = str(project.id)
    launching(store.db_uri, project_id=elsewhere, session_id="elsewhere")
    launching(store.db_uri, project_id="alpha", session_id="no-uuid")
    launching(store.db_uri, project_id=str(uuid4()), session_id="orphan")
    assert listed(store) == {"elsewhere", "no-uuid"}
    with read_transaction(db_uri=store.db_uri) as session:
        assert [row.session_id for row in deleted_project_coordinators(session=session, owner=OWNER)] == ["orphan"]
        assert deleted_project_coordinators(session=session, owner="another-owner") == []


def test_a_store_with_no_projects_table_hides_nothing(store):
    launching(store.db_uri, project_id=str(uuid4()), session_id="unknown")
    assert listed(store) == set()
    with get_engine(store.db_uri).begin() as connection:
        connection.exec_driver_sql("DROP TABLE projects")
    assert listed(store) == {"unknown"}
