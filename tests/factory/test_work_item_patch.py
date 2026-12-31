"""Work item edits over the desktop API with the launcher's real proof check."""

from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from sqlmodel import select

from cowork import app_secret
from cowork.coding.project_models import RepositoryResource
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.contract import FACTORY_SIGNED_IN_HEADER
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import stream_position
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import FactoryEventRow, FactoryWorkItemRepositoryRow, FactoryWorkItemRow
from cowork.factory.work_item_contracts import (
    PR_FIX, RepositorySelection, WorkItemCreate, WorkItemRepository, new_work_item_id, short_work_item_id,
)
from cowork.factory.work_items import (
    add_repository_in_transaction, create_work_item, get_work_item, record_branch, record_no_ticket_in_transaction,
    set_agent_kind_pick, start_work_item,
)
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.server import create_app
from tests._launch_handoff import PROOF, TOKEN


@pytest.fixture
def work_item_api(factory_home, factory_work_item_project, monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "owner")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    run_factory_migrations(db_uri=factory_home.db_uri)
    item = create_work_item(
        db_uri=factory_home.db_uri, owner_user_id="owner", project_id=factory_work_item_project,
        item=WorkItemCreate(title="First title", work_kind="small_fix"),
    )
    # Tests drive the already migrated store without the application's startup jobs.
    client = TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 12345))
    client.headers["Authorization"] = f"Bearer {TOKEN}"
    client.headers[FACTORY_SIGNED_IN_HEADER] = "1"
    try:
        yield client, item
    finally:
        client.close()


@pytest.mark.usefixtures("handoff_held")
def test_no_ticket_survives_a_kind_change_and_a_restart_but_cannot_be_patched(work_item_api, factory_home):
    client, item = work_item_api
    path = f"/api/v1/factory/work-items/{item.id}"
    proof = {app_secret.WINDOW_PROOF_HEADER: PROOF}
    db_uri = factory_home.db_uri
    assert item.no_ticket_by is None and item.no_ticket_at is None
    for body in ({"no_ticket_by": "owner"}, {"no_ticket_at": "2026-12-20T12:00:00Z"}):
        assert client.patch(path, headers=proof, json=body).status_code == 422
    with write_transaction(db_uri=db_uri) as session:
        choice = record_no_ticket_in_transaction(session=session, owner_user_id="owner", work_item_id=item.id)
    assert choice.no_ticket_at is not None and choice.no_ticket_by == "owner"
    with write_transaction(db_uri=db_uri) as session:
        assert record_no_ticket_in_transaction(session=session, owner_user_id="owner", work_item_id=item.id) == choice
    changed = client.patch(path, headers=proof, json={"work_kind": "feature"})
    assert changed.status_code == 200 and changed.json()["work_kind"] == "feature"
    run_factory_migrations(db_uri=db_uri)
    reopened = get_work_item(db_uri=db_uri, owner_user_id="owner", work_item_id=item.id)
    assert (reopened.no_ticket_at, reopened.no_ticket_by) == (choice.no_ticket_at, "owner")
    with read_transaction(db_uri=db_uri) as session:
        events = session.exec(select(FactoryEventRow).where(
            FactoryEventRow.work_item_id == item.id, FactoryEventRow.kind == "work_item.changed",
        )).all()
        recorded, = [event for event in events if "no_ticket_at" in event.data]
        assert recorded.user_id == "owner"
        assert recorded.data["no_ticket_by"] == {"old": None, "new": "owner"}
        assert recorded.data["no_ticket_at"] == {"old": None, "new": choice.model_dump(mode="json")["no_ticket_at"]}


@pytest.mark.usefixtures("handoff_held")
def test_patch_updates_and_clears_only_requested_fields(work_item_api, add_work_item_project_resources):
    client, item = work_item_api
    path = f"/api/v1/factory/work-items/{item.id}"
    proof = {app_secret.WINDOW_PROOF_HEADER: PROOF}
    add_work_item_project_resources(RepositoryResource(
        id="remote", name="Server", source_url="https://github.com/example/repository", default_branch="staging",
    ))
    changes = {"title": "  New title  ", "priority": 2, "due": "2026-12-15", "work_kind": "tests"}
    selection = {"resource_id": "remote", "base_branch": "release"}
    response = client.patch(path, headers=proof, json={**changes, "repositories": [selection]})
    assert response.status_code == 200
    assert {field: response.json()[field] for field in changes} == changes
    assert response.json()["repositories"] == [{
        **selection, "repo": "example/repository", "branch_created_at": None,
        "tier_key": "github.com/example/repository",
    }]
    cleared = client.patch(path, headers=proof, json={"due": None})
    assert cleared.status_code == 200
    assert (cleared.json()["due"], cleared.json()["title"]) == (None, changes["title"])
    rejected = client.patch(path, headers=proof, json={
        "title": "Should not save", "repositories": [{**selection, "base_branch": ""}],
    })
    assert rejected.status_code == 422
    assert rejected.json()["detail"] == "Repository Server (remote) has an invalid base branch"
    assert client.patch(path, headers=proof, json={}).json() == cleared.json()


@pytest.mark.usefixtures("handoff_held")
def test_a_patch_that_selects_a_checkout_with_no_remote_names_the_repository(work_item_api, add_work_item_project_resources):
    client, item = work_item_api
    add_work_item_project_resources(RepositoryResource(
        id="scratch", name="Scratch", local_path="/checkout/scratch", computer_id="desktop",
    ))
    response = client.patch(
        f"/api/v1/factory/work-items/{item.id}", headers={app_secret.WINDOW_PROOF_HEADER: PROOF},
        json={"repositories": [{"resource_id": "scratch"}]},
    )
    assert (response.status_code, response.json()) == (422, {"detail": {
        "code": "repository_without_remote", "repository": "Scratch",
        "message": "Repository Scratch (scratch) is missing its remote repository identity",
    }})


def test_standalone_server_refuses_patch_with_a_configured_owner(work_item_api, factory_home):
    client, item = work_item_api
    assert app_secret.held_handoff() is None
    cursor = stream_position(db_uri=factory_home.db_uri)
    response = client.patch(f"/api/v1/factory/work-items/{item.id}", json={"title": "Different title"})
    assert (response.status_code, response.json()) == (401, {"detail": "signed_in_account_required"})
    assert get_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", work_item_id=item.id) == item
    assert stream_position(db_uri=factory_home.db_uri) == cursor


@pytest.mark.usefixtures("handoff_held")
@pytest.mark.parametrize("assertion", [None, "0"])
def test_lost_desktop_session_keeps_record_and_cursor_unchanged(work_item_api, factory_home, assertion):
    client, item = work_item_api
    del client.headers[FACTORY_SIGNED_IN_HEADER]
    if assertion is not None:
        client.headers[FACTORY_SIGNED_IN_HEADER] = assertion
    cursor = stream_position(db_uri=factory_home.db_uri)
    response = client.patch(
        f"/api/v1/factory/work-items/{item.id}", headers={app_secret.WINDOW_PROOF_HEADER: PROOF},
        json={"title": "Changed title"},
    )
    # The sidecar still holds its owner, so the request lacks only desktop main's assertion.
    assert (response.status_code, response.json()) == (401, {"detail": "factory_assertion_required"})
    assert get_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", work_item_id=item.id) == item
    assert stream_position(db_uri=factory_home.db_uri) == cursor


@pytest.mark.usefixtures("handoff_held")
def test_refused_patches_leave_the_work_item_and_cursor_unchanged(work_item_api, factory_home, monkeypatch):
    client, item = work_item_api
    path = f"/api/v1/factory/work-items/{item.id}"
    proof = {app_secret.WINDOW_PROOF_HEADER: PROOF}
    started = start_work_item(
        db_uri=factory_home.db_uri, owner_user_id="owner", work_item_id=item.id, session_id="start",
        flow_step="start_work", launch_id="first-launch", start_line="Read the work item.",
    )
    position = stream_position(db_uri=factory_home.db_uri)
    changes = {"title": "A different title"}
    for headers in ({}, {app_secret.WINDOW_PROOF_HEADER: "incorrect"}):
        denied = client.patch(path, headers=headers, json=changes)
        assert (denied.status_code, denied.headers["X-Cowork-Reason"]) == (403, "window_proof_required")
    for kind in ("docs", None):
        fixed = client.patch(path, headers=proof, json={**changes, "work_kind": kind})
        assert (fixed.status_code, fixed.json()) == (409, {"error": "work_kind_fixed"})
    for invalid in (
        {"work_kind": "fiction"}, {"priority": 12}, {"due": 0}, {"owner_user_id": "someone"},
        {"title": None}, {"title": ""}, {"title": "   "}, {"title": "\t\n"}, {"description": "x"},
        {"priority": None}, {"repositories": None},
    ):
        assert client.patch(path, headers=proof, json=invalid).status_code == 422
    assert client.patch(path, headers=proof, json={"repositories": [{"resource_id": "absent"}]}).status_code == 422
    # Only the canonical full ID names the work item: no number, short ID or other spelling.
    for other_id in ("wi_999", "wi_3", "3", short_work_item_id(item.id), item.id.upper(), new_work_item_id()):
        missing = client.patch(f"/api/v1/factory/work-items/{other_id}", headers=proof, json=changes)
        assert missing.status_code == 404, other_id
    with monkeypatch.context() as other:
        other.setenv(FACTORY_OWNER_USER_ID_VAR, "another-owner")
        assert client.patch(path, headers=proof, json=changes).status_code == 404
        other.setenv(FACTORY_OWNER_USER_ID_VAR, "")
        assert client.patch(path, headers=proof, json=changes).status_code == 401
    unchanged = client.patch(path, headers=proof, json={})
    assert (unchanged.status_code, unchanged.json()) == (200, started.model_dump(mode="json"))
    assert stream_position(db_uri=factory_home.db_uri) == position
    assert factory_home.rows(
        sql="SELECT version FROM page_versions WHERE page_id = ?", parameters=(item.notes_page_id,),
    ) == [(1,)]


@pytest.mark.usefixtures("handoff_held")
def test_null_clears_the_kind_until_an_agent_starts(work_item_api, factory_home):
    client, item = work_item_api
    path = f"/api/v1/factory/work-items/{item.id}"
    proof = {app_secret.WINDOW_PROOF_HEADER: PROOF}
    # A Draft's kind is open until its first start, so null takes it back to no kind, as an Undo sends it.
    for _ in range(2):
        cleared = client.patch(path, headers=proof, json={"work_kind": None})
        assert (cleared.status_code, cleared.json()["work_kind"], cleared.json()["work_kind_fixed"]) == (200, None, False)
    assert client.patch(path, headers=proof, json={"work_kind": "docs"}).json()["work_kind"] == "docs"
    # An absent work_kind leaves the kind as it is.
    assert client.patch(path, headers=proof, json={"title": "Second title"}).json()["work_kind"] == "docs"
    picked = create_work_item(
        db_uri=factory_home.db_uri, owner_user_id="owner", project_id=item.project_id,
        item=WorkItemCreate(title="Started with no kind"),
    )
    started = start_work_item(
        db_uri=factory_home.db_uri, owner_user_id="owner", work_item_id=picked.id, session_id="start",
        flow_step="start_work", launch_id="first-launch", start_line="Read the work item.",
    )
    assert (started.work_kind, started.work_kind_fixed) == (None, False)
    picked_path = f"/api/v1/factory/work-items/{picked.id}"
    # Null on a started work item with no kind changes nothing. Start work's pick stays open to a Change, but an
    # agent has started, so the kind never goes back to none.
    assert client.patch(picked_path, headers=proof, json={"work_kind": None}).status_code == 200
    with write_transaction(db_uri=factory_home.db_uri) as db:
        set_agent_kind_pick(session=db, item=started, work_kind="small_fix")
    refused = client.patch(picked_path, headers=proof, json={"work_kind": None})
    assert (refused.status_code, refused.json()) == (409, {"error": "work_kind_fixed"})
    assert get_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", work_item_id=picked.id).work_kind == "small_fix"


@pytest.mark.usefixtures("handoff_held")
def test_repositories_stay_fixed_once_a_repository_has_the_branch(
    work_item_api, factory_home, factory_work_item_project, add_work_item_project_resources,
):
    client, _ = work_item_api
    proof = {app_secret.WINDOW_PROOF_HEADER: PROOF}
    for name in ("server", "client"):
        add_work_item_project_resources(RepositoryResource(
            id=name, name=name, source_url=f"https://github.com/example/{name}", default_branch="staging",
        ))
    item = create_work_item(
        db_uri=factory_home.db_uri, owner_user_id="owner", project_id=factory_work_item_project,
        item=WorkItemCreate(title="Two repositories", work_kind="small_fix"),
    )
    path = f"/api/v1/factory/work-items/{item.id}"
    narrowed = client.patch(path, headers=proof, json={"repositories": [{"resource_id": "server"}]})
    assert narrowed.status_code == 200, narrowed.text
    record_branch(
        db_uri=factory_home.db_uri, owner_user_id="owner", work_item_id=item.id, branch="jdoe/wi-2-two-repositories",
        created={"server": datetime(2026, 12, 5, tzinfo=UTC)},
    )
    branched = get_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", work_item_id=item.id)
    position = stream_position(db_uri=factory_home.db_uri)
    for selection in ([{"resource_id": "server"}, {"resource_id": "client"}], [{"resource_id": "client"}], []):
        refused = client.patch(path, headers=proof, json={"title": "Not saved", "repositories": selection})
        assert (refused.status_code, refused.json()) == (409, {"error": "repositories_fixed"})
    assert get_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", work_item_id=item.id) == branched
    assert stream_position(db_uri=factory_home.db_uri) == position
    titled = client.patch(path, headers=proof, json={"title": "Still editable"})
    assert (titled.status_code, titled.json()["title"]) == (200, "Still editable")
    # The same selection, resent with another edit, changes nothing it fixes.
    resent = client.patch(path, headers=proof, json={"title": "Resent", "repositories": [{"resource_id": "server"}]})
    assert (resent.status_code, resent.json()["title"]) == (200, "Resent"), resent.text
    assert resent.json()["repositories"] == titled.json()["repositories"]
    based = client.patch(
        path, headers=proof, json={"repositories": [{"resource_id": "server", "base_branch": "main"}]},
    )
    assert (based.status_code, based.json()) == (409, {"error": "repositories_fixed"})


@pytest.fixture
def branched_item(work_item_api, factory_home, factory_work_item_project, add_work_item_project_resources, handoff_held):
    """A work item on ``server``, ``client`` and ``docs`` whose branch a Start recorded in ``client`` alone, with the
    PATCH of its repositories."""
    http, _ = work_item_api
    for name in ("server", "client", "docs", "extra"):
        add_work_item_project_resources(RepositoryResource(
            id=name, name=name, source_url=f"https://github.com/example/{name}", default_branch="staging",
        ))
    item = create_work_item(
        db_uri=factory_home.db_uri, owner_user_id="owner", project_id=factory_work_item_project,
        item=WorkItemCreate(title="Three repositories", work_kind="small_fix", repositories=[
            RepositorySelection(resource_id=name) for name in ("server", "client", "docs")
        ]),
    )
    record_branch(
        db_uri=factory_home.db_uri, owner_user_id="owner", work_item_id=item.id, branch="jdoe/wi-3-three-repositories",
        created={"client": datetime(2026, 12, 5, tzinfo=UTC)}, checkout_receipts={"client": "receipt"},
        generations={"client": "generation"},
    )

    def patch(*selection):
        return http.patch(f"/api/v1/factory/work-items/{item.id}", headers={app_secret.WINDOW_PROOF_HEADER: PROOF}, json={
            "repositories": [
                {"resource_id": entry} if isinstance(entry, str) else {"resource_id": entry[0], "base_branch": entry[1]}
                for entry in selection
            ],
        })

    return item.id, patch


def _repository_rows(home, work_item_id: str) -> list[dict]:
    with read_transaction(db_uri=home.db_uri) as session:
        return [row.model_dump() for row in session.exec(select(FactoryWorkItemRepositoryRow).where(
            FactoryWorkItemRepositoryRow.work_item_id == work_item_id,
        ).order_by(FactoryWorkItemRepositoryRow.position)).all()]


def test_a_repository_without_the_branch_comes_off_after_another_has_it(branched_item, factory_home):
    item_id, patch = branched_item
    before = {row["resource_id"]: row for row in _repository_rows(factory_home, item_id)}
    assert (before["client"]["branch_checkout"], before["client"]["branch_generation"]) == ("receipt", "generation")

    removed = patch("client", "docs")

    assert removed.status_code == 200, removed.text
    assert [entry["resource_id"] for entry in removed.json()["repositories"]] == ["client", "docs"]
    # The rows that stay are the rows that were there, with the branch each one records.
    assert _repository_rows(factory_home, item_id) == [before["client"], before["docs"]]
    # A repository an agent adds later still goes last.
    with write_transaction(db_uri=factory_home.db_uri) as session:
        added = add_repository_in_transaction(
            session=session, owner_user_id="owner", work_item_id=item_id,
            repository=WorkItemRepository(resource_id="extra", repo="example/extra", base_branch="staging"),
        )
    assert [entry.resource_id for entry in added.repositories] == ["client", "docs", "extra"]
    assert patch("client").status_code == 200
    assert _repository_rows(factory_home, item_id) == [before["client"]]


@pytest.mark.parametrize("gone", [("server", "docs"), ("client",)], ids=["two-without-the-branch", "the-branched-one"])
def test_a_repository_comes_off_after_the_project_dropped_one_that_stays(
    branched_item, factory_home, drop_work_item_project_resources, gone,
):
    """A removal names every repository that stays, on its base, and takes one off at a time."""
    item_id, patch = branched_item
    before = {row["resource_id"]: row for row in _repository_rows(factory_home, item_id)}
    drop_work_item_project_resources(*gone)

    for kept in (("client", "docs"), ("client",)):
        removed = patch(*((name, "staging") for name in kept))
        assert removed.status_code == 200, removed.text
        assert _repository_rows(factory_home, item_id) == [before[name] for name in kept]


@pytest.mark.parametrize("selection", [
    (("client", "staging"), ("elsewhere", "staging")), (("client", "staging"), ("client", "staging")),
], ids=["not-in-the-project", "twice"])
def test_a_list_the_work_item_does_not_hold_is_checked_against_the_project(branched_item, factory_home, selection):
    item_id, patch = branched_item
    before = _repository_rows(factory_home, item_id)
    assert patch(*selection).status_code == 422
    assert _repository_rows(factory_home, item_id) == before


@pytest.mark.parametrize("selection", [
    ("server", "client", "docs", "extra"),
    ("client", "extra"),
    ("server", ("client", "main"), "docs"),
    ("client", ("docs", "main")),
    ("client", "server", "docs"),
    ("docs", "client"),
    ("server", "docs"),
    (),
], ids=[
    "add", "swap", "changed-base", "remove-and-change-a-base", "reorder", "remove-and-reorder", "remove-the-branched-one",
    "empty",
])
def test_every_other_change_stays_refused_after_a_repository_has_the_branch(branched_item, factory_home, selection):
    item_id, patch = branched_item
    before = _repository_rows(factory_home, item_id)
    refused = patch(*selection)
    assert (refused.status_code, refused.json()) == (409, {"error": "repositories_fixed"})
    assert _repository_rows(factory_home, item_id) == before


def test_a_repository_whose_retired_branch_is_recorded_stays(branched_item, factory_home):
    item_id, patch = branched_item
    with write_transaction(db_uri=factory_home.db_uri) as session:
        for row in session.exec(select(FactoryWorkItemRepositoryRow).where(
            FactoryWorkItemRepositoryRow.work_item_id == item_id, FactoryWorkItemRepositoryRow.resource_id != "server",
        )).all():
            row.branch_created_at = datetime(2026, 12, 5, tzinfo=UTC)
            if row.resource_id == "docs":
                row.branch_retired_at = datetime(2026, 12, 6, tzinfo=UTC)
            session.add(row)
    assert (patch("server", "client").status_code, patch("server", "client").json()) == (409, {"error": "repositories_fixed"})
    assert patch("client", "docs").status_code == 200


def test_fix_my_pr_keeps_its_repositories_even_with_no_branch_recorded_in_one(branched_item, factory_home):
    item_id, patch = branched_item
    with write_transaction(db_uri=factory_home.db_uri) as session:
        row = session.get(FactoryWorkItemRow, item_id)
        row.work_kind, row.work_kind_fixed = PR_FIX, True
        session.add(row)
    refused = patch("client")
    assert (refused.status_code, refused.json()) == (409, {"error": "repositories_fixed"})
