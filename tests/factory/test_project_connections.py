from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session

from cowork import app_secret
from cowork.coding.project_models import ProjectConnection, RepositoryResource
from cowork.coding.project_store import CodeProjectStore
from cowork.common.settings.app_settings import get_app_settings
from cowork.db import session as db_session
from cowork.db.session import get_engine
from cowork.factory.contract import FACTORY_SIGNED_IN_HEADER
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.project_connections import connector_read_scope
from cowork.factory.write_path import dispose_engines
from cowork.models.project import Project
from cowork.schemas.connectors import ConnectionSummaryResponse
from cowork.server import create_app
from cowork.services.connectors.connections import ConnectionsService
from tests._launch_handoff import PROOF, TOKEN


WORK = {"provider": "github", "name": "work"}
PERSONAL = {"provider": "github", "name": "personal"}
LINEAR = {"provider": "linear", "name": "issues"}
SECOND_LINEAR = {"provider": "linear", "name": "another-workspace"}
PROOF_HEADERS = {app_secret.WINDOW_PROOF_HEADER: PROOF, FACTORY_SIGNED_IN_HEADER: "1"}


@pytest.fixture
def project_api(
    factory_home,
    factory_work_item_project,
    add_work_item_project_resources,
    monkeypatch,
):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "owner")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    monkeypatch.setattr(db_session.settings.database, "uri", factory_home.db_uri)
    run_factory_migrations(db_uri=factory_home.db_uri)
    add_work_item_project_resources(
        RepositoryResource(
            id="app",
            name="App",
            source_url="https://github.com/demo/app",
            default_branch="main",
            connector_name="personal",
            use_connector_for_clone=True,
        ),
        RepositoryResource(
            id="other", name="Other", source_url="https://gitlab.com/demo/app"
        ),
    )
    with Session(get_engine(factory_home.db_uri)) as session:
        row = session.get(Project, UUID(factory_work_item_project))
        row.code_connections = [
            {**PERSONAL, "label": "Personal account"},
            {"provider": "slack", "name": "team"},
        ]
        session.commit()
    monkeypatch.setattr(
        ConnectionsService,
        "list",
        lambda self: [
            ConnectionSummaryResponse(engine=item["provider"], name=item["name"])
            for item in (WORK, PERSONAL, LINEAR, SECOND_LINEAR)
        ],
    )
    client = TestClient(
        create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 12345)
    )
    client.headers["Authorization"] = f"Bearer {TOKEN}"
    try:
        yield (
            client,
            f"/api/v1/factory/projects/{factory_work_item_project}/connections",
        )
    finally:
        client.close()


@pytest.mark.usefixtures("handoff_held")
def test_saved_scope_survives_restart_and_explicit_clear(
    project_api, factory_home, factory_work_item_project
):
    client, path = project_api
    existing = {
        "connections": [PERSONAL],
        "repository_connections": {"app": "personal"},
        "linear_team": None,
    }
    assert client.get(path).json() == existing
    update = {
        "connections": [PERSONAL, WORK, LINEAR],
        "repository_connections": {"app": "work"},
        "linear_team": "ENG",
    }
    saved = client.patch(path, json={**update, "expected_linear_connection": None}, headers=PROOF_HEADERS)
    assert saved.status_code == 200, saved.text
    assert saved.json() == update
    dispose_engines()
    assert client.get(path).json() == update
    project, team = connector_read_scope(
        db_uri=factory_home.db_uri, project_id=factory_work_item_project
    )
    assert team == "ENG"
    assert {(item.provider, item.name) for item in project.connections} == {
        ("slack", "team"),
        ("github", "personal"),
        ("github", "work"),
        ("linear", "issues"),
    }
    assert (
        next(item for item in project.connections if item.name == "personal").label
        == "Personal account"
    )
    repo = next(row for row in project.resources if row.id == "app")
    assert (repo.default_branch, repo.connector_name, repo.use_connector_for_clone) == (
        "main",
        "work",
        True,
    )
    cleared = client.patch(
        path, headers=PROOF_HEADERS, json={"repository_connections": {"app": None}}
    )
    assert cleared.json() == {**update, "repository_connections": {"app": None}}
    assert (
        client.patch(path, headers=PROOF_HEADERS, json={"linear_team": None, "expected_linear_connection": "issues"}).json()[
            "linear_team"
        ]
        is None
    )


@pytest.mark.usefixtures("handoff_held")
def test_linear_team_is_bound_to_its_connection(
    project_api, factory_home, factory_work_item_project
):
    client, path = project_api
    selected = client.patch(
        path,
        headers=PROOF_HEADERS,
        json={
            "connections": [PERSONAL, LINEAR],
            "expected_linear_connection": None,
            "linear_team": "ENG",
        },
    )
    assert selected.json()["linear_team"] == "ENG"
    store = CodeProjectStore(factory_home.home)
    def change_linear(account):
        def select(project):
            project.connections = [ProjectConnection(**item) for item in (PERSONAL, account)]
        store.update(factory_work_item_project, select)

    change_linear(SECOND_LINEAR)
    change_linear(LINEAR)
    assert client.get(path).json()["linear_team"] is None
    change_linear(SECOND_LINEAR)
    assert client.get(path).json()["linear_team"] is None
    scope, team = connector_read_scope(
        db_uri=factory_home.db_uri, project_id=factory_work_item_project
    )
    assert {connection.name for connection in scope.connections} == {
        "personal",
        "another-workspace",
    }
    assert team is None
    assert (
        client.patch(path, headers=PROOF_HEADERS, json={"linear_team": "ENG", "expected_linear_connection": "another-workspace"}).json()[
            "linear_team"
        ]
        == "ENG"
    )
    assert (
        client.patch(
            path, headers=PROOF_HEADERS, json={"connections": [PERSONAL, LINEAR], "expected_linear_connection": "another-workspace"}
        ).json()["linear_team"]
        is None
    )


@pytest.mark.usefixtures("handoff_held")
def test_missing_proof_or_invalid_selections_leave_scope_unchanged(project_api):
    client, path = project_api
    original = client.get(path).json()
    body = {
        "expected_linear_connection": None,
        "connections": [WORK, LINEAR],
        "repository_connections": {"app": "work"},
        "linear_team": "ENG",
    }
    denied = client.patch(path, json=body, headers={FACTORY_SIGNED_IN_HEADER: "1"})
    assert denied.status_code == 403
    assert (
        denied.headers["X-Cowork-Reason"]
        == denied.json()["detail"]
        == "window_proof_required"
    )
    assert (
        client.patch(
            path, json=body, headers={app_secret.WINDOW_PROOF_HEADER: PROOF}
        ).status_code
        == 401
    )
    assert client.get(path).json() == original
    for invalid in (
        {**body, "connections": [dict(WORK, name="missing"), LINEAR]},
        {**body, "connections": [WORK, WORK, LINEAR]},
        {**body, "repository_connections": {"other": "work"}},
        {**body, "repository_connections": {"app": "unattached"}},
        {**body, "connections": [WORK]},
        {"connections": [LINEAR], "expected_linear_connection": None},
    ):
        assert (
            client.patch(path, json=invalid, headers=PROOF_HEADERS).status_code == 422
        )
        assert client.get(path).json() == original
    assert (
        client.get(f"/api/v1/factory/projects/{uuid4()}/connections").status_code == 404
    )


def test_no_window_handoff_refuses_factory_settings_write(project_api):
    client, path = project_api
    response = client.patch(
        path, headers=PROOF_HEADERS, json={"repository_connections": {"app": None}}
    )
    assert response.status_code == 403
    assert response.headers["X-Cowork-Reason"] == "window_proof_required"


@pytest.mark.usefixtures("handoff_held")
def test_shared_deployment_refuses_local_settings(project_api, monkeypatch):
    client, path = project_api
    monkeypatch.setattr("cowork.db.scoped.tenant_scope_required", lambda: True)
    assert client.get(path).status_code == 403
    assert (
        client.patch(path, json={"connections": []}, headers=PROOF_HEADERS).status_code
        == 403
    )

@pytest.mark.usefixtures("handoff_held")
def test_code_removal_does_not_restore_a_team_when_the_account_returns(
    project_api, factory_home, factory_work_item_project,
):
    client, path = project_api
    payload = {"connections": [PERSONAL, LINEAR], "expected_linear_connection": None, "linear_team": "ENG"}
    assert client.patch(path, headers=PROOF_HEADERS, json=payload).status_code == 200
    store = CodeProjectStore(factory_home.home)
    store.delete(factory_work_item_project)
    store.update(factory_work_item_project, lambda project: project.connections.append(ProjectConnection(**LINEAR)))
    assert client.get(path).json()["linear_team"] is None


@pytest.mark.usefixtures("handoff_held")
def test_stale_or_missing_account_precondition_is_atomic(project_api):
    client, path = project_api
    selected = client.patch(path, headers=PROOF_HEADERS, json={
        "connections": [PERSONAL, SECOND_LINEAR], "linear_team": "OPS", "expected_linear_connection": None,
    })
    assert selected.status_code == 200
    for edit in ({"linear_team": "ENG"}, {"connections": [PERSONAL, LINEAR]}, {"linear_team": None}):
        for precondition in ({}, {"expected_linear_connection": None}, {"expected_linear_connection": "issues"}):
            response = client.patch(path, headers=PROOF_HEADERS, json={
                "repository_connections": {"app": None}, **edit, **precondition,
            })
            assert response.status_code == 409
            assert client.get(path).json() == selected.json()


@pytest.mark.usefixtures("handoff_held")
def test_rebinding_preserves_clone_preference_and_accepts_imported_resources(
    project_api, factory_home, factory_work_item_project,
):
    from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
    from cowork.services.project_repositories import ProjectRepositoryService

    client, path = project_api
    with Session(get_engine(factory_home.db_uri)) as session:
        project = session.get(Project, UUID(factory_work_item_project))
        resources = ProjectRepositoryService(ScopedSession(session, LOCAL_SCOPE))
        saved = resources.list_resources(project)
        for i in range(25):
            saved.append(RepositoryResource(id=f"manual-{i}", name=f"Manual {i}", source_url=f"https://github.com/org/repo-{i}"))
        resources.stage_resources(project, saved, importing=True)
        session.commit()
    assert client.patch(path, headers=PROOF_HEADERS, json={"repository_connections": {"app": None}}).status_code == 200
    unbound, _ = connector_read_scope(db_uri=factory_home.db_uri, project_id=factory_work_item_project)
    picked = next(resource for resource in unbound.resources if resource.id == "app")
    assert picked.connector_name is None and not picked.use_connector_for_clone
    bindings = dict.fromkeys(client.get(path).json()["repository_connections"], "personal")
    assert len(bindings) == 26
    assert client.patch(path, headers=PROOF_HEADERS, json={"repository_connections": bindings}).status_code == 200
    rebound, _ = connector_read_scope(db_uri=factory_home.db_uri, project_id=factory_work_item_project)
    assert {row.id for row in rebound.resources if row.use_connector_for_clone} == {"app"}


@pytest.mark.usefixtures("handoff_held")
def test_shared_repository_edits_can_resume_or_cancel_factory_clone_auth(project_api, factory_work_item_project):
    client, path = project_api
    repo = f"/api/v1/projects/{factory_work_item_project}/repositories/app"

    def assign(name):
        reply = client.patch(path, headers=PROOF_HEADERS, json={"repository_connections": {"app": name}})
        assert reply.status_code == 200, reply.text

    assign(None)
    branch = client.patch(repo, headers=PROOF_HEADERS, json={"default_branch": "staging"})
    assert branch.status_code == 200, branch.text
    assert branch.json()["resume_connector_for_clone"]
    rebound = client.patch(repo, headers=PROOF_HEADERS, json={"connector_name": "personal"})
    assert rebound.json()["use_connector_for_clone"] and "resume_connector_for_clone" not in rebound.json()

    assign(None)
    opted_out = client.patch(repo, headers=PROOF_HEADERS, json={"use_connector_for_clone": False})
    assert opted_out.status_code == 200 and "resume_connector_for_clone" not in opted_out.json()
    assign("personal")
    rows = client.get(repo.rsplit("/", 1)[0], headers=PROOF_HEADERS).json()
    assert not next(row for row in rows if row["id"] == "app")["use_connector_for_clone"]


@pytest.mark.usefixtures("handoff_held")
def test_code_settings_revision_protects_other_writers(project_api, factory_work_item_project):
    client, factory_path = project_api
    code_path = f"/api/v1/coding/projects/{factory_work_item_project}"

    def snapshot():
        response = client.get(code_path, headers=PROOF_HEADERS)
        assert response.status_code == 200, response.text
        return response.json()

    original = snapshot()
    saved = client.patch(factory_path, headers=PROOF_HEADERS, json={
        "connections": [PERSONAL, WORK], "repository_connections": {"app": "work"},
        "expected_linear_connection": None,
    })
    assert saved.status_code == 200, saved.text
    updated = snapshot()
    assert updated["settings_revision"] != original["settings_revision"]

    stale = client.patch(code_path, headers=PROOF_HEADERS, json={
        "name": "Stale form", "expected_settings_revision": original["settings_revision"],
        "resources": original["resources"], "connections": original["connections"],
    })
    assert stale.status_code == 409, stale.text
    assert stale.json()["detail"] == "Project settings changed. Reload the project and apply your changes again."
    assert stale.headers["X-MindsHub-Error-Code"] == "settings_changed"
    assert snapshot() == updated

    rename = client.patch(code_path, headers=PROOF_HEADERS, json={
        "name": "Renamed", "expected_settings_revision": updated["settings_revision"],
    })
    assert rename.status_code == 200, rename.text
    assert rename.json()["settings_revision"] != updated["settings_revision"]
    assert rename.json()["settings_revision"] == snapshot()["settings_revision"]
    legacy = client.patch(code_path, headers=PROOF_HEADERS, json={"name": "Older client"})
    assert legacy.status_code == 200 and legacy.json()["name"] == "Older client"


@pytest.mark.usefixtures("handoff_held")
def test_replacing_the_remote_discards_its_suspended_clone_preference(project_api, factory_work_item_project):
    client, path = project_api
    assert client.patch(path, headers=PROOF_HEADERS, json={"repository_connections": {"app": None}}).status_code == 200
    resource_path = f"/api/v1/projects/{factory_work_item_project}/repositories/app"
    changed = client.patch(resource_path, headers=PROOF_HEADERS, json={"source_url": "https://github.com/new-owner/app"})
    assert changed.status_code == 200 and "resume_connector_for_clone" not in changed.json()
    added = client.post(resource_path.rsplit("/", 1)[0], headers=PROOF_HEADERS, json={
        "id": "manual", "kind": "repository", "name": "Manually added", "source_url": "https://github.com/example/manual",
        "resume_connector_for_clone": True,
    })
    assert added.status_code == 201 and "resume_connector_for_clone" not in added.json()

@pytest.mark.usefixtures("handoff_held")
def test_reattaching_an_account_discards_a_dormant_team_from_an_older_store(
    project_api, factory_home, factory_work_item_project,
):
    from cowork.factory.models import FactoryProjectLinearTeam

    client, path = project_api
    # An older Code build could detach "issues" without deleting its Factory row.
    with Session(get_engine(factory_home.db_uri)) as session:
        session.add(FactoryProjectLinearTeam(project_id=UUID(factory_work_item_project),
                                             connection_name="issues", team_key="OLD"))
        session.commit()
    result = client.patch(path, headers=PROOF_HEADERS, json={
        "expected_linear_connection": None, "connections": [PERSONAL, LINEAR],
    })
    assert result.status_code == 200
    assert result.json()["linear_team"] is None
    assert client.get(path).json()["linear_team"] is None
