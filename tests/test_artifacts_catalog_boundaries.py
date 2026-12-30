"""Request selectors choose server catalog entries before artifact I/O."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from fastapi import HTTPException

from cowork.db.scoped import LOCAL_SCOPE
from cowork.api.v1 import artifact_scope
from cowork.api.v1.endpoints import artifacts
from cowork.services import artifact_identity
from _async_stub import awaitable
from cowork.services.artifact_roots import ProjectRow, RootsPlan


def _stub_project_roots(monkeypatch, discover):
    """Answer the delete's roots read from ``discover(session, project_id)``,
    as a stub of the sync ``artifacts_sources_for_project`` would: the plan
    step sees the server's project id, and the roots step returns what
    ``discover`` gave for it."""
    found = {}

    def plan(session, project_id, **_kwargs):
        found["sources"] = discover(session, project_id)
        return RootsPlan(
            projects=(ProjectRow(id=project_id, name="project", path="/nowhere", external=False),)
        )

    def sources(_plan):
        return found["sources"]

    monkeypatch.setattr(artifacts, "plan_project_roots", plan)
    monkeypatch.setattr(artifacts, "readable_sources", sources)


async def test_project_route_basename_sanitizes_before_artifact_root_discovery(
    monkeypatch,
):
    request_id = uuid4()
    server_id = UUID(request_id.hex)
    trusted_source = SimpleNamespace(base="/server-owned/artifacts")
    seen = {}
    events = []

    class RequestProjectId:
        def __str__(self):
            events.append("selector")
            return str(request_id)

    real_basename = artifacts.os.path.basename

    def sanitize(project_ref):
        events.append("basename")
        return real_basename(project_ref)

    plan = RootsPlan(projects=(ProjectRow(id=server_id, name="project", path="/nowhere", external=False),))

    def plan_for(_scope, project_ref, *, listed):
        assert listed
        events.append("roots")
        seen["project_ref"] = project_ref
        return plan

    def sources_of(found_plan):
        assert found_plan is plan
        return [trusted_source]

    def list_from_roots(sources):
        events.append("sink")
        seen["card_sources"] = sources
        return []

    session = SimpleNamespace(scope=LOCAL_SCOPE)
    seen["session"] = session
    monkeypatch.setattr(artifacts.os.path, "basename", sanitize)
    monkeypatch.setattr(artifacts, "_scoped_project_plan", awaitable(plan_for))
    monkeypatch.setattr(artifacts, "readable_sources", sources_of)
    monkeypatch.setattr(artifacts, "_list_artifacts", list_from_roots)

    cards = await artifacts.list_artifacts(
        session.scope,
        project_id=RequestProjectId(),
        project_path=None,
    )

    assert cards == []
    assert seen["project_ref"] == str(request_id)
    assert seen["card_sources"] == [trusted_source]
    assert events == ["selector", "basename", "roots", "sink"]


async def test_desktop_route_selects_exact_source_from_complete_catalog(monkeypatch):
    other = SimpleNamespace(
        base=Path("/server-owned/other/.anton/artifacts"),
        project_id=None,
        project_name="other",
    )
    selected = SimpleNamespace(
        base=Path("/server-owned/project/.anton/artifacts"),
        project_id=None,
        project_name="project",
    )
    events = []

    def discover(*, scope):
        events.append(("roots", scope))
        return [other, selected]

    def list_from_roots(sources):
        events.append(("sink", sources))
        return []

    monkeypatch.setattr(artifacts, "_org_mode", lambda: False)
    monkeypatch.setattr(artifacts, "artifacts_sources_for_scan", discover)
    monkeypatch.setattr(artifacts, "_list_artifacts", list_from_roots)

    cards = await artifacts.list_artifacts(
        SimpleNamespace(scope=LOCAL_SCOPE).scope,
        project_id=None,
        project_path="/server-owned/project",
    )

    assert cards == []
    # The catalog is the caller's own scope's roots.
    assert events == [
        ("roots", LOCAL_SCOPE),
        ("sink", [selected]),
    ]


async def test_desktop_route_distinguishes_duplicate_project_basenames(monkeypatch):
    first = SimpleNamespace(
        base=Path("/root-a/project/.anton/artifacts"),
        project_id=None,
        project_name="project",
    )
    selected = SimpleNamespace(
        base=Path("/root-b/project/.anton/artifacts"),
        project_id=None,
        project_name="project",
    )
    seen = []

    monkeypatch.setattr(artifacts, "_org_mode", lambda: False)
    monkeypatch.setattr(
        artifacts, "artifacts_sources_for_scan", lambda *, scope: [first, selected]
    )

    def list_from_roots(sources):
        seen.append(sources)
        return []

    monkeypatch.setattr(artifacts, "_list_artifacts", list_from_roots)

    cards = await artifacts.list_artifacts(
        SimpleNamespace(scope=LOCAL_SCOPE).scope,
        project_id=None,
        project_path="/root-b/project",
    )

    assert cards == []
    assert seen == [[selected]]


async def test_desktop_route_rejects_unregistered_path_with_same_basename(
    monkeypatch,
):
    source = SimpleNamespace(
        base=Path("/server-owned/project/.anton/artifacts"),
        project_id=None,
        project_name="project",
    )
    monkeypatch.setattr(artifacts, "_org_mode", lambda: False)
    monkeypatch.setattr(artifacts, "artifacts_sources_for_scan", lambda *, scope: [source])
    monkeypatch.setattr(
        artifacts,
        "_list_artifacts",
        lambda _sources: pytest.fail("unregistered path reached artifact listing"),
    )

    cards = await artifacts.list_artifacts(
        SimpleNamespace(scope=LOCAL_SCOPE).scope,
        project_id=None,
        project_path="/attacker-controlled/project",
    )

    assert cards == []


def test_artifact_component_returns_the_basename_sanitizer_value(monkeypatch):
    class SanitizedName(str):
        pass

    clean = SanitizedName("artifacts")
    real_basename = artifact_identity.os.path.basename

    def basename(value):
        result = real_basename(value)
        return clean if result == clean else result

    monkeypatch.setattr(artifact_identity.os.path, "basename", basename)

    assert artifact_identity._component("artifacts") is clean
    with pytest.raises(ValueError, match="component is invalid"):
        artifact_identity._component("../artifacts")


async def test_project_path_leaf_sanitization_does_not_accept_a_prefixed_uuid(monkeypatch):
    def unexpected_catalog(*_args):
        raise AssertionError("path-like project value reached the catalog")

    monkeypatch.setattr(
        artifacts, "scoped_project_id_for_request", unexpected_catalog
    )

    with pytest.raises(HTTPException) as error:
        await artifacts._scoped_project_plan(LOCAL_SCOPE, f"nested/{uuid4()}")

    assert error.value.status_code == 400


async def test_legacy_delete_scans_only_roots_selected_by_the_server_catalog(
    monkeypatch,
):
    request_id = uuid4()
    server_id = UUID(request_id.hex)
    source = object()
    seen = {}

    monkeypatch.setattr(
        artifacts, "scoped_project_id_for_request", lambda *_args: server_id
    )

    def discover(_session, project_id):
        assert project_id is server_id
        return [source]

    class ScanReached(Exception):
        pass

    def scan(sources, folder_name):
        seen["sources"] = sources
        seen["folder_name"] = folder_name
        raise ScanReached

    _stub_project_roots(monkeypatch, discover)
    monkeypatch.setattr(artifacts, "_legacy_artifact_for_sources", scan)

    with pytest.raises(ScanReached):
        await artifacts.delete_artifact_for_request(
            SimpleNamespace(scope=LOCAL_SCOPE).scope, "legacy-report", project_id=str(request_id)
        )

    assert seen == {"sources": [source], "folder_name": "legacy-report"}


async def test_identity_delete_passes_catalog_project_and_canonical_artifact_ids(
    monkeypatch,
):
    request_project_id = uuid4()
    server_project_id = UUID(request_project_id.hex)
    artifact_id = uuid4()
    seen = {}

    monkeypatch.setattr(
        artifacts,
        "scoped_project_id_for_request",
        lambda *_args: server_project_id,
    )
    _stub_project_roots(monkeypatch, lambda *_args: [])

    class ResolutionReached(Exception):
        pass

    def resolve(_session, project_ref, requested_artifact_id, *, hide_owner_only=True, for_return=False):
        assert not for_return
        seen["project_ref"] = project_ref
        seen["artifact_id"] = requested_artifact_id
        raise ResolutionReached

    monkeypatch.setattr(artifact_scope, "review_artifact_for_request", awaitable(resolve))

    with pytest.raises(ResolutionReached):
        await artifacts.delete_artifact_for_request(
            SimpleNamespace(scope=LOCAL_SCOPE).scope, str(artifact_id), project_id=str(request_project_id)
        )

    assert seen == {
        "project_ref": str(server_project_id),
        "artifact_id": artifact_id.hex,
    }


pytestmark = pytest.mark.usefixtures("granted_product_permissions")
