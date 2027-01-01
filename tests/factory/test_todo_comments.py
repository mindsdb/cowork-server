"""The person's comments on a to-do, over the desktop API with the launcher's real proof check."""

import pytest
from fastapi.testclient import TestClient

from cowork import app_secret
from cowork.factory.contract import FACTORY_SIGNED_IN_HEADER
from cowork.factory.event_stream import events_after, stream_position
from cowork.factory.work_item_contracts import COMMENT_BODY_MAX_CHARS, WorkItemCreate, new_work_item_id
from cowork.factory.work_items import create_work_item
from cowork.factory.write_path import dispose_engines
from cowork.server import create_app
from tests._launch_handoff import PROOF, TOKEN
from tests.factory.test_work_item_patch import work_item_api  # noqa: F401 - the fixture


pytestmark = pytest.mark.usefixtures("handoff_held")
ITEMS = "/api/v1/factory/work-items"
PROVED = {app_secret.WINDOW_PROOF_HEADER: PROOF}


def _todo(client, project_id: str) -> dict:
    response = client.post(f"{ITEMS}/todos", headers=PROVED, json={"title": "Water the plants", "project_id": project_id})
    assert response.status_code == 201, response.text
    return response.json()


def test_comments_list_oldest_first_and_outlive_the_app(work_item_api, factory_home):
    client, item = work_item_api
    todo = _todo(client, item.project_id)
    path = f"{ITEMS}/{todo['id']}/comments"
    assert client.get(path).json() == {"comments": []}
    added = []
    before = stream_position(db_uri=factory_home.db_uri).last_seq
    for body in ("First", "Second, with more words", "Third"):
        response = client.post(path, headers=PROVED, json={"body": body})
        assert response.status_code == 201, response.text
        assert set(response.json()) == {"id", "work_item_id", "body", "created_at"}
        assert (response.json()["work_item_id"], response.json()["body"]) == (todo["id"], body)
        added.append(response.json())
    assert client.get(path).json() == {"comments": added}
    events = events_after(db_uri=factory_home.db_uri, after=before)
    assert [(row.kind, row.work_item_id, row.data, row.session_id) for row in events] == [
        ("work_item.comment_added", todo["id"], {"comment_id": comment["id"]}, None) for comment in added]
    # A new app on the same store reads the same comments.
    client.close()
    dispose_engines()
    fresh = TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 12345))
    fresh.headers["Authorization"] = f"Bearer {TOKEN}"
    fresh.headers[FACTORY_SIGNED_IN_HEADER] = "1"
    try:
        assert fresh.get(path).json() == {"comments": added}
    finally:
        fresh.close()


def test_only_a_todo_takes_a_comment(work_item_api, factory_home):
    client, item = work_item_api
    position = stream_position(db_uri=factory_home.db_uri)
    response = client.post(f"{ITEMS}/{item.id}/comments", headers=PROVED, json={"body": "Hello"})
    assert (response.status_code, response.json()) == (409, {"error": "not_a_todo"})
    assert client.get(f"{ITEMS}/{item.id}/comments").json() == {"comments": []}
    assert stream_position(db_uri=factory_home.db_uri) == position


def test_a_comment_needs_the_proof_and_a_body_within_its_limit(work_item_api, factory_home):
    client, item = work_item_api
    todo = _todo(client, item.project_id)
    path = f"{ITEMS}/{todo['id']}/comments"
    position = stream_position(db_uri=factory_home.db_uri)
    for headers in ({}, {app_secret.WINDOW_PROOF_HEADER: "incorrect"}):
        denied = client.post(path, headers=headers, json={"body": "Hello"})
        assert (denied.status_code, denied.headers["X-Cowork-Reason"]) == (403, "window_proof_required")
    for body in ({"body": ""}, {"body": " "}, {"body": "\n\t \u3000"}, {"body": "x" * (COMMENT_BODY_MAX_CHARS + 1)}, {},
                 {"body": "ok", "extra": 1}):
        assert client.post(path, headers=PROVED, json=body).status_code == 422
    assert client.get(path).json() == {"comments": []}
    assert stream_position(db_uri=factory_home.db_uri) == position
    assert client.post(path, headers=PROVED, json={"body": "x" * COMMENT_BODY_MAX_CHARS}).status_code == 201


def test_another_owners_or_an_unknown_work_item_has_no_comments_to_read_or_add(work_item_api, factory_home):
    client, item = work_item_api
    foreign = create_work_item(db_uri=factory_home.db_uri, owner_user_id="another", project_id=item.project_id,
                               item=WorkItemCreate(title="Other owner"))
    for other_id in (foreign.id, new_work_item_id(), "wi_1"):
        assert client.get(f"{ITEMS}/{other_id}/comments").status_code == 404
        posted = client.post(f"{ITEMS}/{other_id}/comments", headers=PROVED, json={"body": "Hello"})
        assert (posted.status_code, posted.json()) == (404, {"detail": "work_item_not_found"})


def test_reading_comments_needs_a_signed_in_account(work_item_api, monkeypatch):
    from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR

    client, item = work_item_api
    todo = _todo(client, item.project_id)
    monkeypatch.delenv(FACTORY_OWNER_USER_ID_VAR)
    response = client.get(f"{ITEMS}/{todo['id']}/comments")
    assert (response.status_code, response.json()) == (401, {"detail": "signed_in_account_required"})
