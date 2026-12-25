"""Read marks belong to the version opened in the window; background reads stay read-only."""

from datetime import UTC, datetime

import pytest

from cowork import app_secret
from cowork.factory import library, library_routes
from cowork.factory.dialect import is_postgresql_uri
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.library_contracts import PageActor
from cowork.factory.models import LibraryPageRow, PageVersionRow
from cowork.factory.notifier import notifier_for
from cowork.factory.write_path import write_transaction
from tests._launch_handoff import PROOF

PAGES = "/api/v1/factory/library/pages"
WINDOW = {app_secret.WINDOW_PROOF_HEADER: PROOF}


def test_read_page_reports_the_watcher_status_of_its_own_folder(factory_home, write_report, library_api, monkeypatch):
    """A page's detail asks the watcher for the stop of the folder that holds
    that page, by its project and its page id."""
    local = write_report(project="alpha")
    linked = write_report(project="beta")
    hidden = write_report(owner="other-owner", project="beta")
    stopped = library_routes.WatcherStopStatus(entries=10001, largest_folder="findings")
    lookups = []

    def status(*, db_uri, owner, project_id, page_id):
        assert db_uri == factory_home.db_uri
        assert owner == "owner"
        lookups.append((project_id, page_id))
        return stopped if page_id == linked.page_id else None

    monkeypatch.setattr(library_routes, "watcher_status", status)
    assert library_api.get(f"{PAGES}/{local.page_id}").json()["watcher_stopped"] is None
    assert library_api.get(f"{PAGES}/{linked.page_id}").json()["watcher_stopped"] == stopped.model_dump()
    assert library_api.get(f"{PAGES}/{hidden.page_id}").status_code == 404
    assert lookups == [("alpha", local.page_id), ("beta", linked.page_id)]


@pytest.mark.usefixtures("handoff_held")
def test_marks_are_versioned_idempotent_and_refresh_only_after_a_change(
    factory_home, write_report, library_api, monkeypatch,
):
    initial = write_report()
    page_url = f"{PAGES}/{initial.page_id}"
    first = library_api.get(page_url).json()
    assert first["read_at"] is None
    assert library_api.get(PAGES).json()["pages"][0]["read_at"] is None

    # A stream awakened by a mark can already read the committed value.
    changes = []
    notify = notifier_for(db_uri=factory_home.db_uri)
    monkeypatch.setattr(notify, "publish_state_change", lambda: changes.append(
        library.get_page(db_uri=factory_home.db_uri, owner_user_id="owner", page_id=initial.page_id).read_at
    ))
    display = {"version": first["version"]}
    assert library_api.post(f"{page_url}/read", json=display, headers=WINDOW).status_code == 204
    read = library_api.get(page_url).json()
    assert read["read_at"] and read["updated_at"] == first["updated_at"]
    assert library_api.post(f"{page_url}/read", json=display, headers=WINDOW).status_code == 204
    assert library_api.get(page_url).json()["read_at"] == read["read_at"]

    newer = write_report(base_version=initial.version)
    assert library_api.post(f"{page_url}/read", json=display, headers=WINDOW).status_code == 204
    assert library_api.get(page_url).json()["read_at"] is None
    assert library_api.post(f"{page_url}/read", json={"version": newer.version}, headers=WINDOW).status_code == 204
    assert library_api.post(f"{page_url}/unread", headers=WINDOW).status_code == 204
    assert library_api.post(f"{page_url}/unread", headers=WINDOW).status_code == 204
    assert library_api.get(page_url).json()["read_at"] is None
    assert [timestamp is not None for timestamp in changes] == [True, True, False]


@pytest.mark.usefixtures("handoff_held")
def test_mark_routes_require_proof_and_the_page_owner(library_api, write_report, monkeypatch):
    page = write_report()
    url = f"{PAGES}/{page.page_id}"
    for verb, body in (("read", {"version": 1}), ("unread", None)):
        before = library_api.get(url).json()["read_at"]
        for headers in ({}, {app_secret.WINDOW_PROOF_HEADER: "incorrect"}):
            rejected = library_api.post(f"{url}/{verb}", json=body, headers=headers)
            assert (rejected.status_code, rejected.headers["X-Cowork-Reason"]) == (403, "window_proof_required")
        with monkeypatch.context() as other:
            other.setenv(FACTORY_OWNER_USER_ID_VAR, "other-owner")
            assert library_api.post(f"{url}/{verb}", json=body, headers=WINDOW).status_code == 404
        assert library_api.get(url).json()["read_at"] == before
        assert library_api.post(f"{url}/{verb}", json=body, headers=WINDOW).status_code == 204
    # A page with a version was never shown at version 0, which only an image has, so nothing changes.
    assert library_api.post(f"{url}/read", json={"version": 0}, headers=WINDOW).status_code == 204
    assert library_api.get(url).json()["read_at"] is None
    for version in (-1, True, None):
        assert library_api.post(f"{url}/read", json={"version": version}, headers=WINDOW).status_code == 422
    assert library_api.get(url).json()["read_at"] is None


def test_standalone_window_cannot_mark_even_when_an_owner_is_configured(library_api, write_report):
    page = write_report()
    assert app_secret.held_handoff() is None
    url = f"{PAGES}/{page.page_id}"
    for verb, body in (("read", {"version": 1}), ("unread", None)):
        rejected = library_api.post(f"{url}/{verb}", json=body)
        assert (rejected.status_code, rejected.headers["X-Cowork-Reason"]) == (403, "window_proof_required")
    assert library_api.get(url).json()["read_at"] is None


@pytest.mark.parametrize(("actor", "restored_from"), [("user", None), ("external", None), ("session", 1)])
def test_personal_external_and_restored_versions_preserve_the_read_mark(factory_home, write_report, actor, restored_from):
    created = write_report(asked="Why did the test fail?")
    db_uri = factory_home.db_uri
    library.set_page_read_state(db_uri=db_uri, owner_user_id="owner", page_id=created.page_id, opened_version=1)
    with write_transaction(db_uri=db_uri) as session:
        page = session.get(LibraryPageRow, created.page_id)
        original = page.read_at
        answered_at = page.updated_at
        library._save_version(
            session=session, page=page, actor=PageActor(kind=actor, id="writer"), body=b"another version",
            base_version=1, restored_from=restored_from, at=datetime.now(UTC),
        )
        session.flush()
        assert session.get(PageVersionRow, (created.page_id, 2)).restored_from == restored_from
    assert original is not None
    detail = library.get_page(db_uri=db_uri, owner_user_id="owner", page_id=created.page_id)
    assert detail.read_at == original
    assert detail.answered_at == answered_at < detail.updated_at


def test_older_page_with_blank_request_has_no_answer_byline(factory_home, write_report, library_api):
    blank = " \t\n "
    created = write_report(asked=blank)
    with write_transaction(db_uri=factory_home.db_uri) as session:
        page = session.get(LibraryPageRow, created.page_id)
        assert page.asked is None
        page.asked = blank
    for row in (library_api.get(PAGES).json()["pages"][0], library_api.get(f"{PAGES}/{created.page_id}").json()):
        assert row["asked"] is None
        assert row["answered_at"] is None


def test_search_matches_literal_titles_and_current_text_within_the_list_scope(factory_home, library_api, write_report):
    title_hit = write_report("Straße diagram", "look here")
    body_hit = write_report("Another finding", "No longer current")
    write_report("Another finding", "The STRASSE logged 15%_ this time", base_version=body_hit.version)
    near = write_report("An ordinary road", "15xA")
    write_report("Other project on the STRASSE", project="beta")
    write_report("Other owner's STRASSE", owner="someone-else")

    def matches(q):
        response = library_api.get(PAGES, params={"project_id": "alpha", "q": q})
        assert response.status_code == 200
        rows = response.json()["pages"]
        assert all("body_markdown" not in row and row["read_at"] is None for row in rows)
        return {row["page_id"] for row in rows}

    # PostgreSQL folds with lower(), which leaves ß as it is, so there "strasse" misses "Straße".
    folds_eszett = not is_postgresql_uri(factory_home.db_uri)
    assert matches("strasse") == ({title_hit.page_id, body_hit.page_id} if folds_eszett else {body_hit.page_id})
    assert matches("STRAßE") == {title_hit.page_id}
    # LIKE's wildcards hold no word, so they match the head's text as typed, and only the head's.
    assert matches("%_") == {body_hit.page_id}
    assert matches("logged 15") == {body_hit.page_id}
    assert matches("15") == {body_hit.page_id, near.page_id}
    assert matches("no longer current") == set()
    assert matches("  ") == {title_hit.page_id, body_hit.page_id, near.page_id}


def test_search_intersects_kinds_work_item_and_read_state(factory_home, library_api, write_report):
    plan = write_report("Plan", "retry next", kind="plan")
    design = write_report("Design", "retry once", kind="design")
    read_plan = write_report("Prior plan", "already retried", kind="plan")
    library.set_page_read_state(db_uri=factory_home.db_uri, owner_user_id="owner",
                                page_id=read_plan.page_id, opened_version=1)
    write_report("Same item, different kind", "retry")
    write_report("Different item", "retry", kind="plan", work_item_id="wi_13")
    write_report("No match", "ordinary text", kind="plan")
    query = {"project_id": "alpha", "work_item_id": "wi_12", "kind": ["plan", "design"], "q": "retr"}

    def search(*, unread_only):
        response = library_api.get(PAGES, params={**query, "unread_only": unread_only})
        assert response.status_code == 200
        return {row["page_id"] for row in response.json()["pages"]}

    assert search(unread_only=False) == {plan.page_id, design.page_id, read_plan.page_id}
    assert search(unread_only=True) == {plan.page_id, design.page_id}
