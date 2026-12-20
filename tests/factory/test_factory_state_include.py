"""``GET /api/v1/factory/state`` answers lean unless ``?include=`` names more: each work item's repositories and the
dropped work items."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import NamedTuple

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.engine import Engine

from cowork import app_secret
from cowork.factory import events as ev
from cowork.factory import work_item_lifecycle as lifecycle
from cowork.coding.project_models import RepositoryResource
from cowork.factory.event_stream import append_event
from cowork.factory.schemas import FACTORY_STATE_INCLUDES
from cowork.factory.models import FactorySessionRow, FactoryWorkItemRepositoryRow, FactoryWorkItemRow
from cowork.factory.session_state import INACTIVE_SESSION_STATES
from cowork.factory.work_item_cleanup import CleanupInventory, CleanupResult, CleanupTarget
from cowork.factory.work_item_close_ends import CLOSE_UNDO_GRACE
from cowork.factory.work_item_contracts import RepositorySelection, WorkItemCreate
from cowork.factory.work_items import create_work_item, get_work_item, join_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests._launch_handoff import PROOF
from tests.factory.test_session_end import Store, launch
from tests.factory.test_work_item_patch import work_item_api  # noqa: F401

pytestmark = pytest.mark.usefixtures("handoff_held")
STATE = "/api/v1/factory/state"
PROVED = {app_secret.WINDOW_PROOF_HEADER: PROOF}
REPOSITORY = {
    "resource_id": "remote", "base_branch": "staging", "repo": "example/repository", "branch_created_at": None,
    "tier_key": "github.com/example/repository",
}


class Items(NamedTuple):
    """The client and the IDs of the work items ``kept_and_dropped`` holds."""

    client: TestClient
    draft: str
    kept: str
    dropped: str
    done: str
    reopened: str


def _lifecycle_action(*, client, item_id: str, action: str) -> None:
    response = client.post(f"/api/v1/factory/work-items/{item_id}/{action}", headers=PROVED, json={})
    assert response.status_code == 200, response.text


@pytest.fixture
def kept_and_dropped(work_item_api, factory_home, factory_work_item_project, add_work_item_project_resources):  # noqa: F811
    """The client, an open work item, a dropped one, a done one, and one dropped and then reopened, each with the
    Project's one repository. The fixture's own draft, which has no repository, stays open too."""
    client, draft = work_item_api
    add_work_item_project_resources(RepositoryResource(
        id="remote", name="Server", source_url="https://github.com/example/repository", default_branch="staging",
    ))
    kept, dropped, done, reopened = (
        create_work_item(
            db_uri=factory_home.db_uri, owner_user_id="owner", project_id=factory_work_item_project,
            item=WorkItemCreate(title=title, repositories=[RepositorySelection(resource_id="remote")]),
        ).id
        for title in ("Kept", "Dropped", "Done", "Reopened")
    )
    # Done closes a work item in progress.
    with write_transaction(db_uri=factory_home.db_uri) as db:
        db.get(FactoryWorkItemRow, done).state = "in_progress"
    for item_id, action in ((dropped, "drop"), (done, "done"), (reopened, "drop"), (reopened, "reopen")):
        _lifecycle_action(client=client, item_id=item_id, action=action)
    closes = {item_id: get_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", work_item_id=item_id)
              for item_id in (dropped, done, reopened)}
    assert {item_id: (item.state, item.closed_reason) for item_id, item in closes.items()} == {
        dropped: ("dropped", "dropped"), done: ("done", "done"), reopened: ("draft", None),
    }
    return Items(client=client, draft=draft.id, kept=kept, dropped=dropped, done=done, reopened=reopened)


def _repositories(*, client, query: str = "") -> dict[str, list[dict] | None]:
    """Each work item's ``repositories`` in the state the route answers for ``query``, by work item ID."""
    response = client.get(STATE + query)
    assert response.status_code == 200, response.text
    return {item["id"]: item["repositories"] for item in response.json()["work_items"]}


def test_the_lean_state_leaves_out_dropped_work_items_and_every_repository(kept_and_dropped):
    """A done work item and a reopened one stay: only a dropped one leaves."""
    items = kept_and_dropped
    assert _repositories(client=items.client) == {
        items.draft: None, items.kept: None, items.done: None, items.reopened: None,
    }


def test_include_repositories_sends_each_open_work_items_repositories(kept_and_dropped):
    items = kept_and_dropped
    assert _repositories(client=items.client, query="?include=repositories") == {
        items.draft: [], items.kept: [REPOSITORY], items.done: [REPOSITORY], items.reopened: [REPOSITORY],
    }


def test_include_dropped_sends_the_dropped_work_item_without_its_repositories(kept_and_dropped):
    items = kept_and_dropped
    response = items.client.get(STATE + "?include=dropped")
    states = {item["id"]: (item["closed_reason"], item["repositories"]) for item in response.json()["work_items"]}
    assert states == {
        items.draft: (None, None), items.kept: (None, None), items.dropped: ("dropped", None),
        items.done: ("done", None), items.reopened: (None, None),
    }


@pytest.mark.parametrize("query", [
    "?include=repositories&include=dropped", "?include=dropped&include=repositories",
    "?include=dropped&include=repositories&include=dropped",
])
def test_both_includes_send_todays_full_state(kept_and_dropped, query):
    items = kept_and_dropped
    assert _repositories(client=items.client, query=query) == {
        items.draft: [], items.kept: [REPOSITORY], items.dropped: [REPOSITORY], items.done: [REPOSITORY],
        items.reopened: [REPOSITORY],
    }


@pytest.mark.parametrize(("query", "included"), [
    ("", []), ("?include=repositories", ["repositories"]), ("?include=dropped", ["dropped"]),
    ("?include=repositories&include=dropped", ["dropped", "repositories"]),
    ("?include=repositories&include=dropped&include=repositories", ["dropped", "repositories"]),
])
def test_included_names_the_parts_the_read_sent_sorted_and_once(kept_and_dropped, query, included):
    response = kept_and_dropped.client.get(STATE + query)
    assert response.status_code == 200, response.text
    assert response.json()["included"] == included


@pytest.mark.parametrize("query", ["?include=sessions", "?include=repositories&include=Dropped", "?include="])
def test_an_unknown_include_gets_422(kept_and_dropped, query):
    response = kept_and_dropped.client.get(STATE + query)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"][:2] == ["query", "include"]


def test_a_dropped_work_item_whose_cleanup_is_pending_stays_in_the_lean_state(
    kept_and_dropped, factory_home, monkeypatch,
):
    """The drop's cleanup leaves files it couldn't remove, so the close waits on the window with ``pending_close``
    ``cleanup``: the lean state still sends the item. Once a later close finishes the cleanup it leaves again."""
    client, draft, kept, dropped, done, reopened = kept_and_dropped
    with write_transaction(db_uri=factory_home.db_uri) as db:
        db.get(FactoryWorkItemRow, kept).state = "in_progress"
    target = CleanupTarget(resource_id="remote", repo="example/repository", branch="fix", paths=["scratch.txt"],
                           unpushed=False, tip="head", fingerprint="first")
    monkeypatch.setattr(lifecycle, "inspect_items",
                        lambda *, work_item_ids, **_: {key: CleanupInventory(targets=[target]) for key in work_item_ids})
    monkeypatch.setattr(lifecycle, "apply_item", lambda *, confirmed, **_: CleanupResult(
        status="changed", remaining=confirmed,
    ))
    url = f"/api/v1/factory/work-items/{kept}/drop"
    check = client.post(url, headers=PROVED, json={}).json()
    assert check["needs_confirm"], check
    confirmed = client.post(url, headers=PROVED, json={
        "confirm": True, "confirmation_token": check["confirmation_token"],
    }).json()
    assert confirmed["dropped"], confirmed
    # The removal runs once the close's Undo toast is over.
    lifecycle._pending(factory_home.db_uri, at=datetime.now(UTC) + CLOSE_UNDO_GRACE)
    assert get_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", work_item_id=kept).pending_close == (
        "cleanup"
    )
    response = client.get(STATE)
    states = {item["id"]: (item["closed_reason"], item["pending_close"]) for item in response.json()["work_items"]}
    assert states == {draft: (None, None), kept: ("dropped", "cleanup"), done: ("done", None), reopened: (None, None)}
    assert dropped not in states

    monkeypatch.setattr(lifecycle, "apply_item", lambda **_: CleanupResult(status="complete",
                                                                          remaining=CleanupInventory()))
    again = client.post(url, headers=PROVED, json={}).json()
    finished = client.post(url, headers=PROVED, json={
        "confirm": True, "confirmation_token": again["confirmation_token"],
    })
    assert finished.status_code == 200, finished.text
    lifecycle._pending(factory_home.db_uri, at=datetime.now(UTC) + CLOSE_UNDO_GRACE)
    assert get_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", work_item_id=kept).pending_close is None
    assert _repositories(client=client) == {draft: None, done: None, reopened: None}


def _lean_closes(*, client) -> dict[str, tuple[str | None, str | None]]:
    """Each work item's ``closed_reason`` and ``pending_close`` in the lean state, by work item ID."""
    response = client.get(STATE)
    assert response.status_code == 200, response.text
    return {item["id"]: (item["closed_reason"], item["pending_close"]) for item in response.json()["work_items"]}


def test_a_dropped_work_item_whose_agent_still_runs_stays_in_the_lean_state(work_item_api, factory_home):  # noqa: F811
    """The drop clears ``pending_close`` and leaves the item's agent running until the close ends it, so the lean
    state still sends the item, which the Inbox keeps In progress. Once its agent has ended, it leaves."""
    client, item = work_item_api
    uri = factory_home.db_uri
    with write_transaction(db_uri=uri) as db:
        db.get(FactoryWorkItemRow, item.id).state = "in_progress"
    store = Store(uri, item.project_id, item.id)
    agent_id, _ = launch(store)
    join_work_item(db_uri=uri, owner_user_id="owner", work_item_id=item.id, session_id=agent_id)
    url = f"/api/v1/factory/work-items/{item.id}/drop"
    check = client.post(url, headers=PROVED, json={}).json()
    assert check["needs_confirm"], check
    dropped = client.post(url, headers=PROVED, json={
        "confirm": True, "confirmation_token": check["confirmation_token"],
    }).json()
    assert dropped["dropped"] and [agent["session_id"] for agent in dropped["running_agents"]] == [agent_id]
    assert _lean_closes(client=client) == {item.id: ("dropped", None)}

    append_event(db_uri=uri, event=ev.SessionEnded(
        user_id="owner", project_id=item.project_id, session_id=agent_id, work_item_id=item.id,
        harness="claude_code", source="hook", data=ev.ReasonData(reason="exit"),
    ))
    with read_transaction(db_uri=uri) as db:
        assert db.get(FactorySessionRow, agent_id).projection["state"] in INACTIVE_SESSION_STATES
    assert _lean_closes(client=client) == {}


@contextmanager
def _statements() -> Iterator[list[str]]:
    """Every SQL statement any engine runs while the context is open."""
    statements: list[str] = []

    def record(_conn, _cursor, statement, *_args) -> None:
        statements.append(statement)

    event.listen(Engine, "before_cursor_execute", record)
    try:
        yield statements
    finally:
        event.remove(Engine, "before_cursor_execute", record)


@pytest.mark.parametrize(("query", "reads"), [
    ("", False), ("?include=dropped", False), ("?include=repositories", True),
])
def test_only_a_read_that_includes_repositories_queries_their_table(kept_and_dropped, query, reads):
    table = FactoryWorkItemRepositoryRow.__tablename__
    with _statements() as statements:
        response = kept_and_dropped.client.get(STATE + query)
    assert response.status_code == 200, response.text
    assert statements
    assert any(table in statement for statement in statements) is reads


def test_the_include_values_cowork_mirrors():
    assert FACTORY_STATE_INCLUDES == ("repositories", "dropped")
