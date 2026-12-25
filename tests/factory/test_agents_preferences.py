"""The Agents list's saved view follows the signed-in owner across restarts."""

from typing import get_args

import pytest
from fastapi.testclient import TestClient

from cowork import app_secret
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.session_state import AgentHarness
from cowork.factory.work_item_contracts import WorkItemCreate, new_work_item_id, short_work_item_id
from cowork.factory.work_items import create_work_item
from cowork.factory.write_path import dispose_engines
from cowork.server import create_app
from tests._launch_handoff import PROOF, TOKEN

URL = "/api/v1/factory/agents/preferences"
DEFAULTS = {"work_item_id": None, "harness": None, "show_cost": False}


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


@pytest.fixture
def changed(factory_home, factory_work_item_project, client) -> dict:
    """Every field changed, the filter on one of the owner's work items."""
    return {"work_item_id": _item(factory_home, factory_work_item_project), "harness": "codex_engine", "show_cost": True}


def test_a_patch_changes_only_the_fields_it_names_and_survives_a_restart(client, changed, monkeypatch):
    first = client()
    try:
        assert first.get(URL).json() == DEFAULTS
        assert first.patch(URL, json={"show_cost": True}).json() == DEFAULTS | {"show_cost": True}
        assert first.patch(URL, json={"harness": "codex_engine"}).json() == DEFAULTS | {
            "show_cost": True, "harness": "codex_engine",
        }
        assert first.patch(URL, json={"work_item_id": changed["work_item_id"]}).json() == changed
    finally:
        first.close()
    dispose_engines()
    restarted = client()
    try:
        assert restarted.get(URL).json() == changed
        # A null puts one filter back to All and keeps the rest.
        assert restarted.patch(URL, json={"harness": None}).json() == changed | {"harness": None}
        assert restarted.patch(URL, json={}).json() == changed | {"harness": None}
        monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "blair")
        assert restarted.get(URL).json() == DEFAULTS
    finally:
        restarted.close()


@pytest.mark.parametrize("harness", get_args(AgentHarness))
def test_every_harness_an_agent_row_holds_saves_as_the_filter(client, harness):
    """The filter takes each harness a launch makes an agent row for, read
    from the reducer's own list, so a harness added there saves without a 422."""
    desktop = client()
    try:
        assert desktop.patch(URL, json={"harness": harness}).json() == DEFAULTS | {"harness": harness}
        assert desktop.get(URL).json() == DEFAULTS | {"harness": harness}
    finally:
        desktop.close()


@pytest.mark.parametrize("body", [
    {"sort": "name"},
    {"show_cost": True, "sort": "name"},
    {"show_cost": "yes"},
    {"work_item_id": ""},
], ids=["unknown-field", "unknown-beside-known", "string-toggle", "empty-work-item"])
def test_a_refused_patch_changes_nothing(client, changed, body):
    desktop = client()
    try:
        assert desktop.patch(URL, json=changed).status_code == 200
        assert desktop.patch(URL, json=body).status_code == 422
        assert desktop.get(URL).json() == changed
    finally:
        desktop.close()


@pytest.mark.parametrize("method", ["GET", "PATCH"])
def test_both_methods_need_a_signed_in_owner(client, monkeypatch, method):
    monkeypatch.delenv(FACTORY_OWNER_USER_ID_VAR)
    desktop = client()
    try:
        response = desktop.request(method, URL, json={"show_cost": True} if method == "PATCH" else None)
    finally:
        desktop.close()
    assert response.status_code == 401
    assert response.json() == {"detail": "signed_in_account_required"}


@pytest.mark.parametrize("stale", ["missing", "wi_12", "short", "uppercase"])
def test_a_filter_on_no_work_item_in_the_store_saves_as_all(client, changed, stale):
    """A window restored with an ID the store no longer holds, or never held, clears the filter rather than
    saving that ID back; the other fields the body names still change."""
    work_item_id = {
        "missing": new_work_item_id(),
        "wi_12": "wi_12",
        "short": short_work_item_id(changed["work_item_id"]),
        "uppercase": changed["work_item_id"].upper(),
    }[stale]
    desktop = client()
    try:
        assert desktop.patch(URL, json=changed).json() == changed
        cleared = desktop.patch(URL, json={"work_item_id": work_item_id, "show_cost": False}).json()
        assert cleared == changed | {"work_item_id": None, "show_cost": False}
        assert desktop.get(URL).json() == cleared
    finally:
        desktop.close()


def test_a_filter_on_another_accounts_work_item_is_kept(client, factory_home, factory_work_item_project):
    """The Agents list also shows the agents another account runs on this Mac, so a filter on that account's work
    item is saved as named, and the read-back returns it."""
    theirs = _item(factory_home, factory_work_item_project, owner="blair")
    desktop = client()
    try:
        assert desktop.patch(URL, json={"work_item_id": theirs}).json() == DEFAULTS | {"work_item_id": theirs}
        assert desktop.get(URL).json() == DEFAULTS | {"work_item_id": theirs}
    finally:
        desktop.close()


def test_a_filter_on_the_owners_work_item_in_another_project_is_kept(client, factory_home, add_factory_project):
    """The Agents view is saved per owner, not per project, so its filter takes a work item in any project."""
    work_item_id = _item(factory_home, add_factory_project(name="beta"))
    desktop = client()
    try:
        assert desktop.patch(URL, json={"work_item_id": work_item_id}).json() == DEFAULTS | {"work_item_id": work_item_id}
    finally:
        desktop.close()
