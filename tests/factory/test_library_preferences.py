"""The Library view follows the owner, with a separate work-item choice per project."""

from fastapi.testclient import TestClient

from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.write_path import dispose_engines
from cowork.server import create_app
from tests._launch_handoff import TOKEN


def test_library_view_survives_restart_and_scopes_picks(factory_home, monkeypatch, handoff_held):
    run_factory_migrations(db_uri=factory_home.db_uri)
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "alex")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    get_app_settings.cache_clear()
    url = "/api/v1/factory/library/preferences"
    project = {"project_id": "alpha"}
    defaults = {"unread_only": False, "kind_tab": "all", "work_item_id": None}
    changed = {"unread_only": True, "kind_tab": "plans", "work_item_id": "wi_12"}

    def client():
        return TestClient(
            create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 12345),
            headers={"Authorization": f"Bearer {TOKEN}"},
        )

    first = client()
    try:
        assert first.get(url, params=project).json() == defaults
        partial = {"kind_tab": "plans"}
        assert first.patch(url, params=project, json=partial).json() == defaults | partial
        assert first.patch(url, params=project, json=changed).json() == changed
    finally:
        first.close()
    dispose_engines()
    restarted = client()
    try:
        assert restarted.get(url, params=project).json() == changed
        other_project = changed | {"work_item_id": None}
        assert restarted.get(url, params={"project_id": "beta"}).json() == other_project
        monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "blair")
        assert restarted.get(url, params=project).json() == defaults
        monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "alex")
        # An invalid tab must not partially change either selection.
        assert restarted.patch(url, params=project, json={"kind_tab": "gone", "work_item_id": None}).status_code == 422
        assert restarted.get(url, params=project).json() == changed
        assert restarted.patch(url, params=project, json={"work_item_id": None}).json() == other_project
        monkeypatch.delenv(FACTORY_OWNER_USER_ID_VAR)
        assert restarted.get(url, params=project).status_code == 401
    finally:
        restarted.close()
