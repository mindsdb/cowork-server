"""``GET /api/v1/factory/state`` answers lean unless ``?include=`` names more: each work item's repositories and the
dropped work items."""

from datetime import UTC, datetime

import pytest

from cowork import app_secret
from cowork.factory import work_item_lifecycle as lifecycle
from cowork.coding.project_models import RepositoryResource
from cowork.factory.schemas import FACTORY_STATE_INCLUDES
from cowork.factory.models import FactoryWorkItemRow
from cowork.factory.work_item_cleanup import CleanupInventory, CleanupResult, CleanupTarget
from cowork.factory.work_item_close_ends import CLOSE_UNDO_GRACE
from cowork.factory.work_item_contracts import RepositorySelection, WorkItemCreate
from cowork.factory.work_items import create_work_item, get_work_item
from cowork.factory.write_path import write_transaction
from tests._launch_handoff import PROOF
from tests.factory.test_work_item_patch import work_item_api  # noqa: F401

pytestmark = pytest.mark.usefixtures("handoff_held")
STATE = "/api/v1/factory/state"
PROVED = {app_secret.WINDOW_PROOF_HEADER: PROOF}
REPOSITORY = {
    "resource_id": "remote", "base_branch": "staging", "repo": "example/repository", "branch_created_at": None,
    "tier_key": "github.com/example/repository",
}


@pytest.fixture
def kept_and_dropped(work_item_api, factory_home, factory_work_item_project, add_work_item_project_resources):  # noqa: F811
    """The client, an open work item and a dropped one, each with the Project's one repository. The fixture's own
    draft, which has no repository, stays open too."""
    client, draft = work_item_api
    add_work_item_project_resources(RepositoryResource(
        id="remote", name="Server", source_url="https://github.com/example/repository", default_branch="staging",
    ))
    kept, dropped = (
        create_work_item(
            db_uri=factory_home.db_uri, owner_user_id="owner", project_id=factory_work_item_project,
            item=WorkItemCreate(title=title, repositories=[RepositorySelection(resource_id="remote")]),
        )
        for title in ("Kept", "Dropped")
    )
    response = client.post(f"/api/v1/factory/work-items/{dropped.id}/drop", headers=PROVED, json={})
    assert response.json()["dropped"], (response.status_code, response.json())
    return client, draft.id, kept.id, dropped.id


def _repositories(*, client, query: str = "") -> dict[str, list[dict] | None]:
    """Each work item's ``repositories`` in the state the route answers for ``query``, by work item ID."""
    response = client.get(STATE + query)
    assert response.status_code == 200, response.text
    return {item["id"]: item["repositories"] for item in response.json()["work_items"]}


def test_the_lean_state_leaves_out_dropped_work_items_and_every_repository(kept_and_dropped):
    client, draft, kept, _dropped = kept_and_dropped
    assert _repositories(client=client) == {draft: None, kept: None}


def test_include_repositories_sends_each_open_work_items_repositories(kept_and_dropped):
    client, draft, kept, _dropped = kept_and_dropped
    assert _repositories(client=client, query="?include=repositories") == {draft: [], kept: [REPOSITORY]}


def test_include_dropped_sends_the_dropped_work_item_without_its_repositories(kept_and_dropped):
    client, draft, kept, dropped = kept_and_dropped
    response = client.get(STATE + "?include=dropped")
    states = {item["id"]: (item["closed_reason"], item["repositories"]) for item in response.json()["work_items"]}
    assert states == {draft: (None, None), kept: (None, None), dropped: ("dropped", None)}


@pytest.mark.parametrize("query", [
    "?include=repositories&include=dropped", "?include=dropped&include=repositories",
    "?include=dropped&include=repositories&include=dropped",
])
def test_both_includes_send_todays_full_state(kept_and_dropped, query):
    client, draft, kept, dropped = kept_and_dropped
    assert _repositories(client=client, query=query) == {draft: [], kept: [REPOSITORY], dropped: [REPOSITORY]}


@pytest.mark.parametrize(("query", "included"), [
    ("", []), ("?include=repositories", ["repositories"]), ("?include=dropped", ["dropped"]),
    ("?include=repositories&include=dropped", ["dropped", "repositories"]),
    ("?include=repositories&include=dropped&include=repositories", ["dropped", "repositories"]),
])
def test_included_names_the_parts_the_read_sent_sorted_and_once(kept_and_dropped, query, included):
    client, *_ = kept_and_dropped
    response = client.get(STATE + query)
    assert response.status_code == 200, response.text
    assert response.json()["included"] == included


@pytest.mark.parametrize("query", ["?include=sessions", "?include=repositories&include=Dropped", "?include="])
def test_an_unknown_include_gets_422(kept_and_dropped, query):
    client, *_ = kept_and_dropped
    response = client.get(STATE + query)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"][:2] == ["query", "include"]


def test_a_dropped_work_item_whose_cleanup_is_pending_stays_in_the_lean_state(
    kept_and_dropped, factory_home, monkeypatch,
):
    """The drop's cleanup leaves files it couldn't remove, so the close waits on the window with ``pending_close``
    ``cleanup``: the lean state still sends the item. Once a later close finishes the cleanup it leaves again."""
    client, draft, kept, dropped = kept_and_dropped
    with write_transaction(db_uri=factory_home.db_uri) as db:
        db.get(FactoryWorkItemRow, kept).state = "in_progress"
    target = CleanupTarget(resource_id="remote", repo="example/repository", branch="fix", paths=["scratch.txt"],
                           unpushed=False, tip="head", fingerprint="first")
    monkeypatch.setattr(lifecycle, "inspect_item", lambda **_: CleanupInventory(targets=[target]))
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
    assert states == {draft: (None, None), kept: ("dropped", "cleanup")}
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
    assert _repositories(client=client) == {draft: None}


def test_the_include_values_cowork_mirrors():
    assert FACTORY_STATE_INCLUDES == ("repositories", "dropped")
