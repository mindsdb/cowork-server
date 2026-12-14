"""One selection, one commit and one Undo, including a retry after the reply is lost."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from alembic import command

from cowork import app_secret
from cowork.factory.ask_records import Ask, ask_row
from cowork.factory.connection_rules import migration_engine
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event
from cowork.factory.events import HarnessPick, SessionLaunching, SessionLaunchingData
from cowork.factory.library_contracts import reminder_timestamp
from cowork.factory.lineage import factory_alembic_config
from cowork.factory.models import LibraryActionReceipt, LibraryPageRow
from cowork.factory.notifier import notifier_for
from cowork.factory.records import launch_pick
from cowork.factory.write_path import write_transaction
from tests._launch_handoff import PROOF

PAGES = "/api/v1/factory/library/pages"
ACTIONS = f"{PAGES}/actions"
WINDOW = {app_secret.WINDOW_PROOF_HEADER: PROOF}


def _request(*, action, pages, until=None):
    body = {
        "request_id": str(uuid4()), "project_id": "alpha", "action": action,
        "pages": [{"page_id": page.page_id, "head_version": page.version} for page in pages],
    }
    if until is not None:
        body["until"] = until.isoformat()
    return body


def _apply(*, client, body):
    response = client.post(ACTIONS, json=body, headers=WINDOW)
    assert response.status_code == 200, response.text
    return response.json()


def _undo(*, client, body):
    response = client.post(f"{ACTIONS}/{body['request_id']}/undo", json={"project_id": body["project_id"]}, headers=WINDOW)
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.usefixtures("handoff_held")
def test_mark_read_preserves_prior_marks_and_newer_versions_and_replays_once(factory_home, write_report, library_api, monkeypatch):
    first, second, third = [write_report(title=str(index)) for index in range(3)]
    second_path = f"{PAGES}/{second.page_id}"
    assert library_api.post(f"{second_path}/read", json={"version": 1}, headers=WINDOW).status_code == 204
    already_read = library_api.get(second_path).json()["read_at"]
    body = _request(action="mark_read", pages=[first, second, third])
    changes = []
    monkeypatch.setattr(notifier_for(db_uri=factory_home.db_uri), "publish_state_change", lambda: changes.append(
        factory_home.rows(sql="SELECT COUNT(*) FROM library_pages WHERE read_at IS NOT NULL")[0][0]
    ))
    result = _apply(client=library_api, body=body)
    assert result == {"action_id": body["request_id"], "changed_page_ids": [first.page_id, third.page_id]}
    assert _apply(client=library_api, body=body) == result
    assert changes == [3]
    assert library_api.post(ACTIONS, headers=WINDOW, json={**body, "action": "trash"}).status_code == 409
    newer = write_report(title="2", markdown="Updated", base_version=third.version)
    assert newer.page_id == third.page_id
    third_path = f"{PAGES}/{third.page_id}"
    assert library_api.post(f"{third_path}/read", json={"version": newer.version}, headers=WINDOW).status_code == 204
    restored = _undo(client=library_api, body=body)
    assert restored["changed_page_ids"] == [first.page_id]
    assert _undo(client=library_api, body=body) == restored
    assert library_api.get(second_path).json()["read_at"] == already_read
    assert library_api.get(third_path).json()["read_at"] is not None
    assert _apply(client=library_api, body=body) == result
    assert library_api.get(f"{PAGES}/{first.page_id}").json()["read_at"] is None


@pytest.mark.usefixtures("handoff_held")
def test_undo_mark_read_after_user_restores_a_version(write_report, library_api):
    page = write_report()
    path = f"{PAGES}/{page.page_id}"
    action = _request(action="mark_read", pages=[page])
    _apply(client=library_api, body=action)
    response = library_api.post(
        f"{path}/versions/1/restore", headers=WINDOW, json={"base_version": 1, "restore_id": str(uuid4())}
    )
    assert response.status_code == 201, response.text
    assert library_api.get(path).json()["read_at"] is not None
    assert _undo(client=library_api, body=action)["changed_page_ids"] == [page.page_id]
    detail = library_api.get(path).json()
    assert (detail["head_version"], detail["read_at"]) == (2, None)


@pytest.mark.usefixtures("handoff_held")
@pytest.mark.parametrize("action", ["mark_read", "remind", "trash"])
def test_concurrent_trash_only_skips_the_page_already_moved(write_report, library_api, action):
    first, second = write_report(title="First"), write_report(title="Second")
    until = datetime.now(UTC) + timedelta(days=2) if action == "remind" else None
    body = _request(action=action, pages=[first, second], until=until)
    first_path = f"{PAGES}/{first.page_id}"
    assert library_api.delete(first_path, headers=WINDOW).status_code == 204
    assert _apply(client=library_api, body=body)["changed_page_ids"] == [second.page_id]
    assert _undo(client=library_api, body=body)["changed_page_ids"] == [second.page_id]
    assert library_api.get(first_path).status_code == 404


@pytest.mark.usefixtures("handoff_held")
def test_expired_action_and_undo_cannot_retrash_a_restored_page(factory_home, write_report, library_api):
    page, other = write_report(title="First"), write_report(title="Second")
    path = f"{PAGES}/{page.page_id}"
    body = _request(action="trash", pages=[page])
    _apply(client=library_api, body=body)
    assert library_api.post(f"{path}/restore", headers=WINDOW).status_code == 204
    with write_transaction(db_uri=factory_home.db_uri) as session:
        receipt = session.get(LibraryActionReceipt, ("owner", body["request_id"]))
        receipt.created_at -= timedelta(hours=25)

    undo_url = f"{ACTIONS}/{body['request_id']}/undo"
    for compacted in (False, True):
        if compacted:
            _apply(client=library_api, body=_request(action="mark_read", pages=[other]))
            assert factory_home.rows(sql="SELECT request_id FROM library_action_keys") == [(body["request_id"],)]
            assert factory_home.rows(sql="SELECT COUNT(*) FROM library_action_receipts") == [(1,)]
        for url, payload in ((ACTIONS, body), (undo_url, {"project_id": "alpha"})):
            response = library_api.post(url, json=payload, headers=WINDOW)
            assert (response.status_code, response.json()["detail"]) == (410, "action_expired")
        assert library_api.post(undo_url, json={"project_id": "other"}, headers=WINDOW).status_code == 404
        assert library_api.get(path).status_code == 200


@pytest.mark.usefixtures("handoff_held")
def test_reminder_undo_restores_the_old_time_and_keeps_a_later_choice(write_report, library_api):
    first, second, third = [write_report(title=str(index)) for index in range(3)]
    day = datetime.now(UTC) + timedelta(days=1)
    week = day + timedelta(days=6)
    earlier = _request(action="remind", pages=[first], until=day)
    _apply(client=library_api, body=earlier)
    bulk = _request(action="remind", pages=[first, second, third], until=week)
    assert _apply(client=library_api, body=bulk)["changed_page_ids"] == [first.page_id, second.page_id, third.page_id]
    # A different action returns the third page and then chooses the original deadline again.
    _apply(client=library_api, body=_request(action="remind_now", pages=[third]))
    later = _request(action="remind", pages=[third], until=week)
    _apply(client=library_api, body=later)
    assert _undo(client=library_api, body=bulk)["changed_page_ids"] == [first.page_id, second.page_id]

    def deadline(page):
        reminder = library_api.get(f"{PAGES}/{page.page_id}").json()["remind_later"]
        return None if reminder is None else datetime.fromisoformat(reminder["until"])

    assert [deadline(page) for page in (first, second, third)] == [day, None, week]
    assert _undo(client=library_api, body=earlier)["changed_page_ids"] == [first.page_id]
    assert deadline(first) is None


@pytest.mark.usefixtures("handoff_held")
def test_bulk_reminder_undo_returns_a_page_after_its_writer_saves_again(write_report, library_api):
    first, second = [write_report(title=title) for title in ("First", "Second")]
    path = f"{PAGES}/{first.page_id}"
    assert library_api.post(f"{path}/read", json={"version": first.version}, headers=WINDOW).status_code == 204
    bulk = _request(action="remind", pages=[first, second], until=datetime.now(UTC) + timedelta(days=1))
    applied = _apply(client=library_api, body=bulk)
    newer = write_report(title="First", markdown="New findings", base_version=first.version)
    assert newer.page_id == first.page_id
    undone = _undo(client=library_api, body=bulk)
    assert undone["changed_page_ids"] == [first.page_id, second.page_id]
    assert _apply(client=library_api, body=bulk) == applied
    assert _undo(client=library_api, body=bulk) == undone
    page = library_api.get(path).json()
    assert (page["remind_later"], page["read_at"], page["version"]) == (None, None, newer.version)


@pytest.mark.usefixtures("handoff_held")
@pytest.mark.parametrize("writer_updates", [False, True])
def test_remind_now_restores_a_read_mark_only_if_undo_still_owns_it(write_report, library_api, writer_updates):
    page = write_report()
    path = f"{PAGES}/{page.page_id}"
    until = datetime.now(UTC) + timedelta(days=1)
    assert library_api.post(f"{path}/read", json={"version": 1}, headers=WINDOW).status_code == 204
    read_at = library_api.get(path).json()["read_at"]
    _apply(client=library_api, body=_request(action="remind", pages=[page], until=until))
    now = _request(action="remind_now", pages=[page])
    assert _apply(client=library_api, body=now)["changed_page_ids"] == [page.page_id]
    detail = library_api.get(path).json()
    assert detail["read_at"] is None and detail["remind_later"] is None
    if writer_updates:
        write_report(markdown="New findings", base_version=page.version)
    _undo(client=library_api, body=now)
    detail = library_api.get(path).json()
    assert detail["read_at"] == (None if writer_updates else read_at)
    assert datetime.fromisoformat(detail["remind_later"]["until"]) == until


@pytest.mark.usefixtures("handoff_held")
def test_trash_skips_protected_pages_and_pending_restore_publishes(factory_home, write_report, library_api):
    first, second, state = [write_report(title=title) for title in ("first", "second", "State")]
    with write_transaction(db_uri=factory_home.db_uri) as session:
        session.get(LibraryPageRow, state.page_id).kind = "state"
        session.get(LibraryPageRow, second.page_id).pending_version = second.version
    body = _request(action="trash", pages=[first, state, second])
    assert _apply(client=library_api, body=body)["changed_page_ids"] == [first.page_id, second.page_id]
    assert factory_home.rows(sql="SELECT page_id FROM library_pages WHERE trashed_at IS NULL") == [(state.page_id,)]
    # An individual restore and subsequent delete is a new action, even on the same version.
    assert library_api.post(f"{PAGES}/{first.page_id}/restore", headers=WINDOW).status_code == 204
    assert library_api.delete(f"{PAGES}/{first.page_id}", headers=WINDOW).status_code == 204
    assert _undo(client=library_api, body=body)["changed_page_ids"] == [second.page_id]
    assert factory_home.rows(sql="SELECT page_id FROM library_pages WHERE trashed_at IS NOT NULL") == [(first.page_id,)]
    assert factory_home.rows(sql="SELECT pending_version FROM library_pages WHERE page_id = ?", parameters=(second.page_id,)) == [(None,)]


@pytest.mark.usefixtures("handoff_held")
@pytest.mark.parametrize("action", ["remind", "remind_now", "mark_read", "trash"])
def test_writes_require_window_proof_and_both_owner_and_project(factory_home, write_report, library_api, monkeypatch, action):
    pages = [write_report(), write_report(title="Other")]
    until = datetime.now(UTC) + timedelta(hours=1) if action == "remind" else None
    body = _request(action=action, pages=pages, until=until)
    for headers in ({}, {app_secret.WINDOW_PROOF_HEADER: "incorrect"}):
        denied = library_api.post(ACTIONS, headers=headers, json=body)
        assert (denied.status_code, denied.headers["X-Cowork-Reason"]) == (403, "window_proof_required")
    for other in (write_report(project="other-project"), write_report(owner="other-owner")):
        mixed = _request(action=action, pages=[pages[0], other], until=until)
        assert library_api.post(ACTIONS, headers=WINDOW, json=mixed).status_code == 404
    assert factory_home.rows(sql="SELECT page_id FROM library_pages WHERE read_at IS NOT NULL OR remind_later IS NOT NULL OR trashed_at IS NOT NULL") == []
    assert factory_home.rows(sql="SELECT * FROM library_action_receipts") == []

    _apply(client=library_api, body=body)
    url = f"{ACTIONS}/{body['request_id']}/undo"
    denied = library_api.post(url, json={"project_id": "alpha"})
    assert (denied.status_code, denied.headers["X-Cowork-Reason"]) == (403, "window_proof_required")
    assert library_api.post(url, headers=WINDOW, json={"project_id": "other"}).status_code == 404
    with monkeypatch.context() as patch:
        patch.setenv(FACTORY_OWNER_USER_ID_VAR, "other-owner")
        assert library_api.post(url, headers=WINDOW, json={"project_id": "alpha"}).status_code == 404


def test_standalone_window_cannot_apply_or_undo_a_library_action(write_report, library_api):
    body = _request(action="trash", pages=[write_report()])
    for url, payload in ((ACTIONS, body), (f"{ACTIONS}/{body['request_id']}/undo", {"project_id": "alpha"})):
        response = library_api.post(url, headers=WINDOW, json=payload)
        assert (response.status_code, response.headers["X-Cowork-Reason"]) == (403, "window_proof_required")


@pytest.mark.usefixtures("handoff_held")
def test_downgrade_keeps_pages_readable_by_the_previous_sidecar(factory_home, write_report, library_api):
    first = write_report()
    until = datetime.now(UTC) + timedelta(days=1)
    _apply(client=library_api, body=_request(action="remind", pages=[first], until=until))
    ask = Ask(ask_id="update-ask", kind="next_agent", summary="Update page", answerable_in=["inbox"])
    with write_transaction(db_uri=factory_home.db_uri) as session:
        row = ask_row(ask=ask, source="sidecar", user_id="owner", project_id="alpha")
        row.update_page_id = first.page_id
        session.add(row)
    pick = HarnessPick(harness="claude_code", launch_mode="own_login", mode="manual")
    append_event(db_uri=factory_home.db_uri, event=SessionLaunching(
        user_id="owner", project_id="alpha", session_id="updater", harness="claude_code", source="launcher",
        data=SessionLaunchingData(name="Update", flow_agent="start_work", mode="manual", launch=launch_pick(launched=pick),
                                 started_by="library_update", update_page_id=first.page_id),
    ))
    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as connection:
            saved = connection.exec_driver_sql("SELECT json_extract(remind_later, '$.until') FROM library_pages").scalar_one()
            assert saved == reminder_timestamp(at=until)
            config = factory_alembic_config()
            config.attributes["connection"] = connection
            connection.exec_driver_sql(
                "INSERT INTO factory_user_default_picks (owner_user_id,harness,model,effort,ultracode) "
                "VALUES ('owner','codex','chosen','high',0)"
            )
            connection.exec_driver_sql(
                "INSERT INTO factory_worktrees (owner_user_id,session_id,position,kind,path,created_at,project_id) "
                "VALUES ('owner','coord',0,'project_folder','/tmp/project',CURRENT_TIMESTAMP,'project')"
            )
            command.downgrade(config, "9c3e5f1a2b7d")
            assert connection.exec_driver_sql("SELECT version_num FROM alembic_version_factory").scalar_one() == "9c3e5f1a2b7d"
            assert connection.exec_driver_sql("SELECT update_page_id FROM asks WHERE ask_id = 'update-ask'").scalar_one() == first.page_id
            assert connection.exec_driver_sql(
                "SELECT update_page_id FROM factory_session_records WHERE session_id='updater' AND started_by='library_update'"
            ).scalar_one() == first.page_id
            assert connection.exec_driver_sql("SELECT page_id, remind_later FROM library_pages").all() == [(first.page_id, None)]
            assert connection.exec_driver_sql("SELECT version FROM page_versions").all() == [(first.version,)]
            assert connection.exec_driver_sql("SELECT model, effort FROM factory_user_default_picks").all() == [("chosen", "high")]
            assert connection.exec_driver_sql("SELECT session_id, project_id FROM factory_worktrees").all() == [("coord", "project")]
            assert "reminder_action_id" not in {row[1] for row in connection.exec_driver_sql("PRAGMA table_info(library_pages)")}
            command.upgrade(config, "heads")
            assert connection.exec_driver_sql("SELECT count(*) FROM library_action_receipts").scalar_one() == 0
    finally:
        engine.dispose()


@pytest.mark.usefixtures("handoff_held")
def test_invalid_actions_leave_neither_changes_nor_receipts(factory_home, write_report, library_api):
    page = write_report()
    remind = _request(action="remind", pages=[page], until=datetime.now(UTC) + timedelta(hours=1))
    for body in [
        {**remind, "pages": []}, {**remind, "pages": remind["pages"] * 2}, {**remind, "action": "trash"},
        {**remind, "until": None}, {**remind, "until": "2030-02-01T18:00:00"},
        {**remind, "until": (datetime.now(UTC) - timedelta(days=1)).isoformat()},
        {**remind, "pages": [{"page_id": page.page_id, "head_version": True}]},
    ]:
        response = library_api.post(ACTIONS, headers=WINDOW, json=body)
        assert response.status_code == 422, response.text
    assert factory_home.rows(sql="SELECT remind_later, trashed_at FROM library_pages") == [(None, None)]
    assert factory_home.rows(sql="SELECT count(*) FROM library_action_receipts") == [(0,)]
