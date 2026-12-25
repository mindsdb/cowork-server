"""The Library view follows the owner, with a separate work-item choice per project."""

import pytest
from fastapi.testclient import TestClient

from cowork import app_secret
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.work_item_contracts import WorkItemCreate, new_work_item_id, short_work_item_id
from cowork.factory.work_items import create_work_item
from cowork.factory.write_path import dispose_engines
from cowork.server import create_app
from tests._launch_handoff import PROOF, TOKEN

URL = "/api/v1/factory/library/preferences"
DEFAULTS = {"unread_only": False, "kind_tab": "all", "work_item_id": None}


@pytest.fixture
def client(factory_home, monkeypatch, handoff_held):
    run_factory_migrations(db_uri=factory_home.db_uri)
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "alex")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    get_app_settings.cache_clear()

    def start() -> TestClient:
        return TestClient(
            create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 12345),
            # The window's requests: a PATCH also needs the window proof.
            headers={"Authorization": f"Bearer {TOKEN}", app_secret.WINDOW_PROOF_HEADER: PROOF},
        )

    return start


def _item(factory_home, project: str, *, owner: str = "alex") -> str:
    return create_work_item(db_uri=factory_home.db_uri, owner_user_id=owner, project_id=project,
                            item=WorkItemCreate(title="Filter on me")).id


def test_library_view_survives_restart_and_scopes_picks(
    client, factory_home, factory_work_item_project, add_factory_project, monkeypatch,
):
    project = {"project_id": factory_work_item_project}
    changed = {"unread_only": True, "kind_tab": "plans", "work_item_id": _item(factory_home, factory_work_item_project)}

    first = client()
    try:
        assert first.get(URL, params=project).json() == DEFAULTS
        partial = {"kind_tab": "plans"}
        assert first.patch(URL, params=project, json=partial).json() == DEFAULTS | partial
        assert first.patch(URL, params=project, json={"kind_tab": "images"}).json() == DEFAULTS | {"kind_tab": "images"}
        assert first.patch(URL, params=project, json=changed).json() == changed
    finally:
        first.close()
    dispose_engines()
    restarted = client()
    try:
        assert restarted.get(URL, params=project).json() == changed
        other_project = changed | {"work_item_id": None}
        assert restarted.get(URL, params={"project_id": add_factory_project(name="beta")}).json() == other_project
        monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "blair")
        assert restarted.get(URL, params=project).json() == DEFAULTS
        monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "alex")
        # An invalid tab must not partially change either selection.
        assert restarted.patch(URL, params=project, json={"kind_tab": "gone", "work_item_id": None}).status_code == 422
        assert restarted.get(URL, params=project).json() == changed
        assert restarted.patch(URL, params=project, json={"work_item_id": None}).json() == other_project
        monkeypatch.delenv(FACTORY_OWNER_USER_ID_VAR)
        assert restarted.get(URL, params=project).status_code == 401
    finally:
        restarted.close()


@pytest.mark.parametrize("stale", ["missing", "other_owner", "other_project", "wi_12", "short", "uppercase"])
def test_a_filter_on_no_work_item_of_the_owner_in_the_project_clears_it(
    client, factory_home, factory_work_item_project, add_factory_project, stale,
):
    """A window restored with an ID the store no longer holds, or never held in this project, clears the
    project's filter rather than saving that ID back; the view's other fields still change."""
    project = {"project_id": factory_work_item_project}
    own = _item(factory_home, factory_work_item_project)
    work_item_id = {
        "missing": new_work_item_id(),
        "other_owner": _item(factory_home, factory_work_item_project, owner="blair"),
        "other_project": _item(factory_home, add_factory_project(name="beta")),
        "wi_12": "wi_12",
        "short": short_work_item_id(own),
        "uppercase": own.upper(),
    }[stale]
    desktop = client()
    try:
        assert desktop.patch(URL, params=project, json={"work_item_id": own}).json() == DEFAULTS | {"work_item_id": own}
        cleared = desktop.patch(URL, params=project, json={"work_item_id": work_item_id, "unread_only": True}).json()
        assert cleared == DEFAULTS | {"unread_only": True}
        assert desktop.get(URL, params=project).json() == cleared
    finally:
        desktop.close()
