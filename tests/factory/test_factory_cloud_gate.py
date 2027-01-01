"""Who reaches each Factory route in org mode, asked of every route.

Builds the app as ``create_app()`` builds it and calls every Factory route (``_factory_routes``), with an empty body and
a placeholder for each path parameter. The database's fence is taken as active here
(tests/factory/test_factory_cloud_organizations.py proves it on PostgreSQL). No endpoint runs: a call the gate lets
through answers 418. The gate looks up the record a route with the rule ``AuthorWrites`` names, and none is stored here
(tests/factory/test_factory_cloud_audience.py stores some).
"""

from __future__ import annotations

import json
import logging
import re
import time
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from cowork.api.v1.endpoints.guards import LOCAL_REQUESTS_ONLY
from cowork.api.v1.permissions import AuthenticatedInOrgMode
from cowork.api.v1.route_walker import checked_routes, declared_permissions
from cowork.common.settings.app_settings import AppSettings, get_app_settings
from cowork.db.scoped import MissingTenantScopeError
from cowork.factory import cloud
from cowork.factory.caller import caller_scope
from cowork.factory.access import AuthorWrites
from cowork.factory.cloud import CLOUD_ROUTES, FactoryCaller
from cowork.factory.environment import factory_owner_user_id
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import FACTORY_METADATA
from cowork.factory.organization_schema import SHARED_TABLES
from cowork.server import create_app
from tests.test_window_proof_matrix import REACHED, _stop_before_the_endpoint

SERVED = UUID("5e4ed000-0000-4000-8000-000000000001")
UNSERVED = UUID("5e4ed000-0000-4000-8000-000000000002")
PERSON = UUID("5e4ed000-0000-4000-8000-0000000000aa")
CAPABILITIES = "/api/v1/capabilities"
SETTING = "COWORK_FACTORY_CLOUD_ORG_IDS"

#: Each Factory route org mode answers, with why it is safe for many organizations. A route's reads and writes of
#: cowork's own tables, its files and its process-wide state are what a reviewer checks before a line is added here.
OPEN = {
    ("GET", "/api/v1/factory/state"): "reads the Factory's own tables, for the projects the caller sees",
    ("POST", "/api/v1/factory/work-items/todos"): "checks the Project under the caller's scope; no file, no connector",
    ("DELETE", "/api/v1/factory/work-items/{work_item_id}"): "deletes only the caller's own to-do; no file",
    ("PATCH", "/api/v1/factory/work-items/{work_item_id}"): "edits only the caller's own work item; no file",
    ("GET", "/api/v1/factory/work-items/{work_item_id}/events"): "reads the store alone; no words typed by another person",
    ("GET", "/api/v1/factory/sessions/{session_id}/events"): "reads the store alone; no words typed by another person",
    ("GET", "/api/v1/search/factory"): "reads the store alone, for the projects the caller sees",
    ("POST", "/api/v1/factory/sessions/{session_id}/stop"): "records a stop its write checks; no process to end",
}
#: The routes whose author org mode answers as an unknown path, and which tell a teammate whose record it is.
NOT_SERVED = {
    ("POST", "/api/v1/factory/asks/{ask_id}/answer"),
    ("PUT", "/api/v1/factory/send-records/{record_id}"),
}
#: What an open route answers for a record that isn't there, before its endpoint runs.
NO_RECORD = {
    ("DELETE", "/api/v1/factory/work-items/{work_item_id}"): "work_item_not_found",
    ("PATCH", "/api/v1/factory/work-items/{work_item_id}"): "work_item_not_found",
}


def _headers(organization: UUID, person: UUID = PERSON) -> dict[str, str]:
    return {"X-User-Id": str(person), "X-Organization-Id": str(organization)}


@pytest.fixture
def org_mode(monkeypatch):
    """Org mode serving SERVED, over a database whose fence is active."""
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    monkeypatch.setenv("COWORK_IDENTITY_ENFORCE", "enforce")
    monkeypatch.setenv(SETTING, str(SERVED))
    monkeypatch.setattr(cloud, "unfenced_tables", lambda *, db_uri: [])
    monkeypatch.setattr(cloud, "_fenced", {})
    monkeypatch.setattr(cloud, "_logged_unfenced", set())
    get_app_settings.cache_clear()
    yield monkeypatch
    get_app_settings.cache_clear()


def _factory_routes(app) -> list:
    """Every route that names the Factory in its path or is defined in the Factory's package."""
    return [route for route in checked_routes(app)
            if "factory" in route.path or route.endpoint.__module__.startswith("cowork.factory")]


def _app(*, stop: bool = True):
    app = create_app()
    routes = _factory_routes(app)
    if stop:
        for route in routes:
            _stop_before_the_endpoint(route)
    calls = sorted((method, route.path) for route in routes for method in route.methods if method != "HEAD")
    return TestClient(app, raise_server_exceptions=False), calls


def _answers(client: TestClient, calls, headers) -> dict[tuple[str, str], tuple[int, bytes]]:
    answers = {}
    for method, path in calls:
        url = re.sub(r"\{[^}]+\}", str(uuid4()), path)
        body = {} if method == "GET" else {"json": {}}
        response = client.request(method, url, headers=headers, **body)
        answers[(method, path)] = (response.status_code, response.content)
    return answers


def test_every_factory_route_declares_the_gate_before_any_other_check():
    _, calls = _app(stop=False)
    routes = _factory_routes(create_app())

    assert len(calls) > 180
    # The search router asks who calls first, which the gate asks too.
    before = {route.path: declared_permissions(route) for route in routes}
    assert {path: found for path, found in before.items() if FactoryCaller not in found[:2]
            or found[0] not in (FactoryCaller, AuthenticatedInOrgMode)} == {}


def test_org_mode_opens_the_pinned_routes_and_no_other():
    _, calls = _app(stop=False)

    assert set(CLOUD_ROUTES) == set(OPEN) | NOT_SERVED
    assert set(CLOUD_ROUTES) <= set(calls)
    assert {call for call, rule in CLOUD_ROUTES.items() if isinstance(rule, AuthorWrites) and not rule.served} == NOT_SERVED


def test_a_served_organization_reaches_the_open_routes_and_finds_nothing_at_the_others(
    org_mode, factory_home, factory_work_item_project,
):
    run_factory_migrations(db_uri=factory_home.db_uri)
    client, calls = _app()
    answers = _answers(client, calls, _headers(SERVED))
    unknown = client.get("/api/v1/no-such-route", headers=_headers(SERVED))

    assert {call for call, (status, _) in answers.items() if status == REACHED} == set(OPEN) - set(NO_RECORD)
    assert {call: json.loads(answers[call][1])["detail"] for call in NO_RECORD} == NO_RECORD
    assert {answer for call, answer in answers.items() if call not in OPEN} == {(404, unknown.content)}


@pytest.mark.parametrize("served", [None, "", " , ", str(SERVED)])
def test_an_organization_the_setting_does_not_name_finds_no_factory(org_mode, served):
    if served is None:
        org_mode.delenv(SETTING)
    else:
        org_mode.setenv(SETTING, served)
    get_app_settings.cache_clear()
    client, calls = _app()
    unknown = client.get("/api/v1/no-such-route", headers=_headers(UNSERVED))

    assert set(_answers(client, calls, _headers(UNSERVED)).values()) == {(404, unknown.content)}
    assert client.get(CAPABILITIES, headers=_headers(UNSERVED)).json() == {"factory_cloud": False}


@pytest.mark.parametrize("organization", [SERVED, UNSERVED])
def test_a_malformed_request_gets_fastapis_answer_whoever_sends_it(org_mode, organization):
    """FastAPI matches the route and parses the body before the gate runs. So these show that this build has the
    route, and the same to an organization the Factory serves as to any other."""
    client, _ = _app()
    todos, state = "/api/v1/factory/work-items/todos", "/api/v1/factory/state"

    def status(method: str, path: str, **sent) -> int:
        headers = {**_headers(organization), "Content-Type": "application/json"}
        return client.request(method, path, headers=headers, follow_redirects=False, **sent).status_code

    assert status("POST", todos, content=b"{") == 422
    assert status("POST", todos, content=b"\xff\xfe\xfa") == 400
    assert status("PUT", state) == 405
    assert status("GET", f"{state}/") == 307
    assert status("GET", "/api/v1/no-such-route/") == 404


def test_only_the_log_says_why_the_gate_refused(org_mode, caplog):
    client, _ = _app()
    with caplog.at_level(logging.WARNING, logger="cowork.common.request_logging"):
        client.get("/api/v1/factory/state", headers=_headers(UNSERVED))
        client.get("/api/v1/factory/version", headers=_headers(SERVED))

    refused = [record.reason for record in caplog.records if getattr(record, "event", None) == "request_refused"]
    assert refused == ["factory_not_served", "factory_route_closed"]


@pytest.mark.parametrize("enforce", ["enforce", "audit"])
def test_a_caller_with_no_identity_is_told_only_that(org_mode, enforce):
    org_mode.setenv("COWORK_IDENTITY_ENFORCE", enforce)
    get_app_settings.cache_clear()
    client, calls = _app()

    assert {status for status, _ in _answers(client, calls, {}).values()} == {401}
    assert client.get(CAPABILITIES).status_code == 401


def test_the_capability_says_what_the_gate_does(org_mode):
    asked = []
    org_mode.setattr(cloud, "unfenced_tables", lambda *, db_uri: asked.append(db_uri) or [])
    client, _ = _app()
    client.get(CAPABILITIES, headers=_headers(SERVED))
    served = client.get(CAPABILITIES, headers=_headers(SERVED))

    assert (served.status_code, served.json()) == (200, {"factory_cloud": True})
    assert served.headers["cache-control"] == "no-store"
    assert client.get(CAPABILITIES, headers=_headers(UNSERVED)).json() == {"factory_cloud": False}
    # A database that holds the fence isn't asked on every request.
    assert len(asked) == 1


def test_a_fence_lost_while_the_server_runs_closes_the_factory_within_a_minute(org_mode):
    """An operator can give the server's role BYPASSRLS, or change a table, with no restart."""
    client, _ = _app()

    def served() -> bool:
        return client.get(CAPABILITIES, headers=_headers(SERVED)).json()["factory_cloud"]

    assert served()
    org_mode.setattr(cloud, "unfenced_tables", lambda *, db_uri: ["asks"])
    assert served()
    (db_uri,) = cloud._fenced
    cloud._fenced[db_uri] = time.monotonic() - 61
    assert not served()
    # The refusal isn't kept, and the next good answer holds again.
    org_mode.setattr(cloud, "unfenced_tables", lambda *, db_uri: [])
    assert served() and list(cloud._fenced) == [db_uri]


def test_a_database_that_does_not_hold_the_fence_closes_the_factory_and_says_so_once(org_mode, caplog):
    org_mode.setattr(cloud, "unfenced_tables", lambda *, db_uri: ["asks"])
    client, calls = _app()
    with caplog.at_level(logging.ERROR, logger="cowork.factory.cloud"):
        answers = _answers(client, sorted(OPEN), _headers(SERVED))
        capability = client.get(CAPABILITIES, headers=_headers(SERVED)).json()

    assert {status for status, _ in answers.values()} == {404}
    assert capability == {"factory_cloud": False}
    logged = [record for record in caplog.records if record.name == "cowork.factory.cloud"]
    assert [record.event for record in logged] == ["factory_fence_inactive"]

    # The fence is asked about again, so the Factory opens once an operator puts it right.
    org_mode.setattr(cloud, "unfenced_tables", lambda *, db_uri: [])
    assert client.get(CAPABILITIES, headers=_headers(SERVED)).json() == {"factory_cloud": True}


def test_a_sqlite_file_holds_no_fence(tmp_path):
    """It has no policies, so org mode on one keeps the Factory closed."""
    unfenced = cloud.unfenced_tables(db_uri=f"sqlite:///{tmp_path / 'cowork.db'}")

    assert set(unfenced) == set(FACTORY_METADATA.tables) - SHARED_TABLES


def test_a_database_that_cannot_answer_is_no_answer(org_mode):
    def unreachable(*, db_uri):
        raise ConnectionError

    org_mode.setattr(cloud, "unfenced_tables", unreachable)
    client, _ = _app()

    assert client.get(CAPABILITIES, headers=_headers(SERVED)).status_code == 500
    assert client.get("/api/v1/factory/state", headers=_headers(SERVED)).status_code == 500


def test_factory_code_with_no_caller_reads_no_table_of_coworks(org_mode):
    """LOCAL_SCOPE filters nothing, so falling back to it would show every organization's projects."""
    with pytest.raises(MissingTenantScopeError):
        caller_scope()
    assert factory_owner_user_id() is None


def test_the_desktop_keeps_its_own_check(monkeypatch):
    """Off org mode the setting does nothing: this computer reaches every route, and nobody else reaches one."""
    monkeypatch.setenv(SETTING, str(SERVED))
    get_app_settings.cache_clear()
    app = create_app()
    for route in _factory_routes(app):
        _stop_before_the_endpoint(route)
    here = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000))
    elsewhere = TestClient(app, base_url="http://127.0.0.1", client=("203.0.113.7", 50000))
    calls = [("GET", "/api/v1/factory/state"), ("DELETE", "/api/v1/factory/work-items/{work_item_id}")]

    assert {status for status, _ in _answers(here, calls, _headers(SERVED)).values()} == {REACHED}
    refused = {(status, json.loads(body)["detail"]) for status, body in _answers(elsewhere, calls, _headers(SERVED)).values()}
    assert refused == {(403, LOCAL_REQUESTS_ONLY)}
    assert here.get(CAPABILITIES).json() == {"factory_cloud": False}
    get_app_settings.cache_clear()


def test_the_setting_reads_a_comma_list_in_any_case_and_refuses_what_is_no_id(monkeypatch):
    monkeypatch.setenv(SETTING, f" {str(SERVED).upper()} ,, {UNSERVED}")
    assert AppSettings().factory_cloud_org_ids == {SERVED, UNSERVED}

    monkeypatch.setenv(SETTING, f"{SERVED},not-an-organization")
    with pytest.raises(ValidationError, match="factory_cloud_org_ids|COWORK_FACTORY_CLOUD_ORG_IDS"):
        AppSettings()
