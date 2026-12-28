"""A new doc is in the artifacts list, and its slug resolves, as soon as it is
made: by a person through POST /docs/, or by the agent's create_doc before its
turn ends. In org tenancy both read the held-root and sort-time rows, so the
rows are written with the doc."""
from __future__ import annotations

import asyncio
import json
import logging
from functools import partial
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from cowork.db.scoped import TenantScope
from cowork.docs import listing
from cowork.docs.remote import start_remote_doc_tools
from cowork.docs.tools import run_doc_tool
from cowork.services import artifact_autopublish as ap
from cowork.services.held_artifact_roots import HeldRoot
from cowork.turnqueue.share_tools import WebShareBackend
from test_org_list_scaling import (  # noqa: F401  (fixtures)
    ALICE,
    _alices_conversation,
    _bulk_paths,
    _headers,
    _project_id,
    _project_root_artifact,
    client,
    held_roots,
    org,
)
from tests._artifact_rows import held_roots_of, no_self_heals_left, sort_times_of  # noqa: F401  (a fixture)

pytestmark = pytest.mark.usefixtures("granted_product_permissions")

CALL = "htool:" + "ab" * 16


@pytest.fixture(params=["person", "agent"])
def make_doc(request, client, org):  # noqa: F811
    """Makes a doc in a project and returns its slug."""

    def by_person(project_path: Path) -> str:
        response = client.post(
            "/api/v1/docs/",
            json={"projectId": str(_project_id(org, project_path)), "title": "Plan", "markdown": "Lead."},
            headers=_headers(org, ALICE),
        )
        assert response.status_code == 200, response.text
        return response.json()["slug"]

    def by_agent(project_path: Path) -> str:
        """The turn that makes it is still running."""
        tools = start_remote_doc_tools(
            scope=_scope(org), correlation_id="corr", conversation_id=str(_alices_conversation(org, project_path)),
            turn_index=1, artifacts_base=_shared_root(project_path), project_id=str(_project_id(org, project_path)),
            project_name=project_path.name, creator=ALICE, files=None,
        )
        made = asyncio.run(run_doc_tool(
            tools.context, "create_doc", {"title": "Plan", "markdown": "Lead."}, _no_step,
            on_written=partial(tools.writes.written, CALL),
        ))
        assert made.ok, made.text
        return made.touched_slug

    return {"person": by_person, "agent": by_agent}[request.param]


async def _no_step(_text: str) -> None:
    return None


def _scope(org_id: str) -> TenantScope:
    return TenantScope(org_mode=True, org_id=org_id, user_id=ALICE)


def _project(api, org_id: str) -> Path:
    [path] = _bulk_paths(api, org_id, 0, 1)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _shared_root(project_path: Path) -> Path:
    return project_path / ".anton" / "artifacts"


def _listed(api, org_id: str, query: str = "") -> set[str]:
    response = api.get(f"/api/v1/artifacts/{query}", headers=_headers(org_id, ALICE))
    assert response.status_code == 200, response.text
    return {card["slug"] for card in response.json()}


def _id_by_slug(org_id: str, project_path: Path, slug: str) -> str:
    """The lookup share_artifact makes for the slug the agent passed."""
    backend = WebShareBackend(
        scope=_scope(org_id), project_id=str(_project_id(org_id, project_path)), principal=None, bearer_token="",
    )
    return asyncio.run(backend._artifact_id(slug))


def _stored_id(project_path: Path, slug: str) -> str:
    return UUID(json.loads((_shared_root(project_path) / slug / "metadata.json").read_text())["id"]).hex


def _location_checks() -> set[tuple[Path, str]]:
    return {(heal.artifacts_base, heal.project_id) for heal in ap._self_heals_requested}


@pytest.mark.parametrize("holds_artifact", [False, True], ids=["new-project", "project-with-an-artifact"])
def test_a_new_doc_is_listed_and_found_by_slug_at_once(client, org, held_roots, make_doc, holds_artifact):  # noqa: F811
    path = _project(client, org)
    others = set()
    if holds_artifact:
        _project_root_artifact(org, path, ALICE, "page")
        others = {"page"}
    held_roots()

    slug = make_doc(path)

    assert _id_by_slug(org, path, slug) == _stored_id(path, slug)
    assert _listed(client, org, f"?project_id={_project_id(org, path)}") == others | {slug}
    assert _listed(client, org) == others | {slug}
    # The time after the last write of metadata.json, the turn's provenance included.
    written = (_shared_root(path) / slug / "metadata.json").stat().st_mtime
    assert sort_times_of(org)[_project_id(org, path), None, slug] == written
    assert _location_checks() == set()


@pytest.mark.parametrize("failing", ["hold_root", "record_sort_times"])
def test_a_failed_record_keeps_the_doc_and_asks_for_the_projects_check(
    client, org, held_roots, make_doc, failing, monkeypatch, caplog,  # noqa: F811
):
    path = _project(client, org)
    held_roots()
    project_id = _project_id(org, path)

    def fail(*_args, **_kwargs):
        raise RuntimeError("the database is away")

    with monkeypatch.context() as patched, caplog.at_level(logging.ERROR, logger=listing.__name__):
        patched.setattr(listing, failing, fail)
        slug = make_doc(path)

    [record] = [r for r in caplog.records if getattr(r, "event", None) == "new_doc_not_listed"]
    assert record.levelno == logging.ERROR
    assert (record.project_id, record.artifact_slug) == (str(project_id), slug)
    assert _location_checks() == {(_shared_root(path), str(project_id))}

    async def run_checks() -> None:
        await asyncio.gather(*ap.start_due_self_heals())

    asyncio.run(run_checks())
    assert held_roots_of(org) == {HeldRoot(project_id, None)}
    assert _listed(client, org) == {slug}


@pytest.mark.parametrize("unreadable", [True, False], ids=["read-error", "no-id-found"])
def test_a_doc_with_no_time_still_holds_the_root_and_asks_for_the_check(
    client, org, held_roots, make_doc, unreadable, monkeypatch,  # noqa: F811
):
    from cowork.services.artifact_sort_times import SortTimesRead

    path = _project(client, org)
    held_roots()
    monkeypatch.setattr(
        listing, "id_holder_times",
        lambda *, base, slugs: SortTimesRead(times={}, unreadable=frozenset(slugs if unreadable else ())),
    )
    slug = make_doc(path)

    assert _id_by_slug(org, path, slug) == _stored_id(path, slug)
    assert sort_times_of(org) == {}
    assert _location_checks() == {(_shared_root(path), str(_project_id(org, path)))}


def test_nothing_is_recorded_outside_org_tenancy(tmp_path, monkeypatch):
    monkeypatch.setattr(listing, "id_holder_times", lambda **_kw: pytest.fail("read a folder's time"))
    listing.record_new_doc(
        scope=TenantScope(org_mode=False), project_id=str(uuid4()), artifacts_base=tmp_path, slug="plan",
    )
