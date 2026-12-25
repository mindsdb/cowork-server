"""Persisted reminders affect Library membership and expire while open or after a quit."""

import asyncio
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from cowork import app_secret
from cowork.factory import library_reminders, start
from cowork.factory.library import get_page, set_page_read_state
from cowork.factory.library_contracts import reminder_timestamp
from cowork.factory.models import LibraryPageRow
from cowork.factory.notifier import notifier_for
from cowork.factory.write_path import write_transaction
from tests._launch_handoff import PROOF

PAGES = "/api/v1/factory/library/pages"


@pytest.mark.usefixtures("handoff_held")
def test_reminded_pages_hide_from_filtered_search_but_remain_reachable_by_address(
    factory_home, write_report, library_api, monkeypatch,
):
    future = datetime.now(UTC) + timedelta(days=3)
    waiting = write_report("Before the meeting", "the review notes")
    listed = write_report("Notes for today", "the review notes")
    db_uri = factory_home.db_uri
    set_page_read_state(db_uri=db_uri, owner_user_id="owner", page_id=waiting.page_id, opened_version=1)
    response = library_api.post(PAGES + "/actions", headers={app_secret.WINDOW_PROOF_HEADER: PROOF}, json={
        "request_id": str(uuid4()), "project_id": "alpha", "action": "remind", "until": future.isoformat(),
        "pages": [{"page_id": waiting.page_id, "head_version": 1}],
    })
    assert response.status_code == 200, response.text
    matches = {"project_id": "alpha", "kind": "findings", "work_item_id": "wi_12", "q": "review notes"}

    def ids(**params):
        response = library_api.get(PAGES, params={**matches, **params})
        assert response.status_code == 200
        return {page["page_id"] for page in response.json()["pages"]}

    assert ids() == {listed.page_id}
    assert ids(include_reminded=True) == {waiting.page_id, listed.page_id}
    detail = library_api.get(f"{PAGES}/{waiting.page_id}").json()
    assert datetime.fromisoformat(detail["remind_later"]["until"]) == future
    assert detail["read_at"] is not None and detail["head_version"] == 1

    changes = []
    monkeypatch.setattr(notifier_for(db_uri=db_uri), "publish_state_change", lambda: changes.append(ids(unread_only=True)))
    assert library_reminders.expire_due_reminders(db_uri=db_uri, now=future - timedelta(microseconds=1)) == 0
    assert library_reminders.expire_due_reminders(db_uri=db_uri, now=future) == 1
    assert library_reminders.expire_due_reminders(db_uri=db_uri, now=future) == 0
    assert changes == [{listed.page_id, waiting.page_id}]
    assert get_page(db_uri=db_uri, owner_user_id="owner", page_id=waiting.page_id).remind_later is None


def test_startup_settles_overdue_pages_and_leaves_future_and_trashed_pages_alone(factory_home, write_report):
    now = datetime.now(UTC)
    db_uri = factory_home.db_uri
    rows = {label: write_report(label).page_id for label in ("overdue", "tomorrow", "trashed")}
    with write_transaction(db_uri=db_uri) as session:
        for label, page_id in rows.items():
            page = session.get(LibraryPageRow, page_id)
            page.read_at = now
            due = now + (timedelta(days=1) if label == "tomorrow" else -timedelta(minutes=1))
            page.remind_later = {"until": reminder_timestamp(at=due)}
            page.reminder_action_id = str(uuid4())
            if label == "trashed":
                page.trashed_at = now
    # On SQLite the desktop start runs the settle step. The desktop start skips a
    # PostgreSQL store, where org mode's reminder watcher runs the same step, so the
    # PostgreSQL run calls the step directly.
    if factory_home.database is not None:
        start.after_public_migrations(db_uri=db_uri)
    else:
        library_reminders.expire_reminders_at_start(db_uri=db_uri)
    with write_transaction(db_uri=db_uri) as session:
        overdue, future, trashed = [session.get(LibraryPageRow, page_id) for page_id in rows.values()]
        assert (overdue.remind_later, overdue.reminder_action_id, overdue.read_at) == (None, None, None)
        assert future.remind_later and future.read_at and future.trashed_at is None
        assert trashed.remind_later and trashed.read_at and trashed.trashed_at


async def test_live_worker_retries_and_checks_again_within_a_minute(monkeypatch):
    attempts = []
    waits = []

    def expire(*, db_uri):
        attempts.append(db_uri)
        if len(attempts) == 1:
            raise RuntimeError("transient failure")

    async def wait(delay):
        waits.append(delay)
        if len(waits) == 2:
            raise asyncio.CancelledError

    monkeypatch.setattr(library_reminders, "expire_due_reminders", expire)
    monkeypatch.setattr(library_reminders.asyncio, "sleep", wait)
    with pytest.raises(asyncio.CancelledError):
        await library_reminders.watch_library_reminders(db_uri="store")
    assert attempts == ["store", "store"]
    assert all(0 < delay < 60 for delay in waits)
