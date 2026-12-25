"""The page an agent saved last ranks by the agent's own ``library_write`` saves
(``session_launches.latest_page_ids_in_transaction``), which both an Agents
row's ``latest_page`` and ``session_list``'s ``latest_findings_page_id`` read.

A later save of the agent's older page by the user or by another agent leaves
the agent's latest page as it is, an update agent's save of its granted page
counts for that agent, and two saves in one instant rank in the order they
were made.
"""

import itertools
import uuid
from datetime import UTC, datetime

import pytest
from sqlalchemy import event

from cowork.factory import events, library
from cowork.factory.event_stream import append_event
from cowork.factory.library_contracts import ANALYSIS_KINDS
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.records import launch_pick
from cowork.factory.schemas import LatestPage
from cowork.factory.session_launches import latest_page_ids_in_transaction
from cowork.factory.session_rows import read_session_rows
from cowork.factory.snapshot import _latest_pages
from cowork.factory.write_path import read_transaction

OWNER = "owner"
PROJECT = "alpha"
WRITER = "start-12"
UPDATER = "update-7"


@pytest.fixture
def store(factory_home):
    run_factory_migrations(db_uri=factory_home.db_uri)
    return factory_home


def _launch(store, *, session_id: str, name: str, work_item_id: str, flow_agent="start_work", **data) -> None:
    append_event(db_uri=store.db_uri, event=events.SessionLaunching(
        user_id=OWNER, project_id=PROJECT, session_id=session_id, work_item_id=work_item_id, harness="claude_code",
        source="launcher", data=events.SessionLaunchingData(name=name, flow_agent=flow_agent, mode="manual", **data),
    ))


def _launch_updater(store, *, page_id: str) -> None:
    """Start ``UPDATER``, a Review agent started to update ``page_id`` from its own work item."""
    pick = events.HarnessPick(harness="claude_code", launch_mode="own_login", mode="manual")
    _launch(store, session_id=UPDATER, name="review-7", work_item_id="wi_7", flow_agent="review",
            launch=launch_pick(launched=pick), started_by="library_update", update_page_id=page_id)


def _write(store, *, session_id=WRITER, title: str, kind="findings", **version) -> str:
    """Save a version with ``library_write`` as ``session_id``, and answer the page's id."""
    work_item_id = "wi_7" if session_id == UPDATER else "wi_12"
    return library.write_page(
        db_uri=store.db_uri, owner_user_id=OWNER, project_id=PROJECT, session_id=session_id, flow_agent="start_work",
        harness="claude_code", work_item_id=work_item_id, kind=kind, title=title, markdown=f"# {title}\n", **version,
    ).page_id


def _save_as_user(store, *, page_id: str, base_version: int) -> None:
    library.save_page_version(
        db_uri=store.db_uri, owner_user_id=OWNER, page_id=page_id, base_version=base_version,
        markdown="# Edited in the window\n", summary=None, save_id=str(uuid.uuid4()),
    )


def _latest(store, *session_ids: str, kinds=ANALYSIS_KINDS) -> dict[str, str]:
    with read_transaction(db_uri=store.db_uri) as session:
        return latest_page_ids_in_transaction(
            session=session, user_id=OWNER, project_id=PROJECT, session_ids=session_ids, kinds=kinds,
        )


def test_a_save_of_the_writers_older_page_by_the_user_or_an_update_agent_leaves_its_newest_save(store):
    older = _write(store, title="Clock test")
    newer = _write(store, title="Clock plan", kind="plan")
    assert _latest(store, WRITER) == {WRITER: newer}

    _save_as_user(store, page_id=older, base_version=1)
    assert _latest(store, WRITER) == {WRITER: newer}

    _launch_updater(store, page_id=older)
    _write(store, session_id=UPDATER, title="Clock test", page_id=older, base_version=2)
    assert _latest(store, WRITER, UPDATER) == {WRITER: newer, UPDATER: older}
    # session_list reads findings only: the writer's newest findings save is the older page.
    assert _latest(store, WRITER, UPDATER, kinds=("findings",)) == {WRITER: older, UPDATER: older}


def test_an_update_agents_newest_save_counts_whether_or_not_it_wrote_the_page(store):
    granted = _write(store, title="Clock test")
    _launch_updater(store, page_id=granted)
    own = _write(store, session_id=UPDATER, title="Review notes")
    assert _latest(store, UPDATER) == {UPDATER: own}

    _write(store, session_id=UPDATER, title="Clock test", page_id=granted, base_version=1)
    assert _latest(store, UPDATER) == {UPDATER: granted}

    _write(store, session_id=UPDATER, title="Review notes", page_id=own, base_version=1)
    assert _latest(store, UPDATER) == {UPDATER: own}


def test_an_archived_page_never_counts(store):
    older = _write(store, title="Clock test")
    newer = _write(store, title="Clock plan", kind="plan")
    _launch_updater(store, page_id=older)
    _write(store, session_id=UPDATER, title="Clock test", page_id=older, base_version=1)

    library.trash_page(db_uri=store.db_uri, owner_user_id=OWNER, page_id=newer)
    assert _latest(store, WRITER, UPDATER) == {WRITER: older, UPDATER: older}

    library.trash_page(db_uri=store.db_uri, owner_user_id=OWNER, page_id=older)
    assert _latest(store, WRITER, UPDATER) == {}


def test_a_resume_card_never_counts(store):
    library.write_resume_card(
        db_uri=store.db_uri, owner_user_id=OWNER, project_id=PROJECT, session_id=WRITER, flow_agent="start_work",
        harness="claude_code", work_item_id="wi_12", markdown="# Where I stopped\n",
    )
    assert _latest(store, WRITER) == {}

    page = _write(store, title="Clock test")
    library.write_resume_card(
        db_uri=store.db_uri, owner_user_id=OWNER, project_id=PROJECT, session_id=WRITER, flow_agent="start_work",
        harness="claude_code", work_item_id="wi_12", markdown="# Where I stopped, later\n",
    )
    assert _latest(store, WRITER) == {WRITER: page}


def test_two_saves_in_one_instant_rank_in_the_order_they_were_made(store, monkeypatch):
    instant = datetime(2026, 12, 14, 15, 0, 0, tzinfo=UTC)

    class OneInstant(datetime):
        @classmethod
        def now(cls, tz=None):
            return instant

    # Page ids rise in save order, so the first page also has the lower id and only the save order names the second.
    ids = itertools.count(1)
    monkeypatch.setattr(library, "datetime", OneInstant)
    monkeypatch.setattr(library, "uuid4", lambda: uuid.UUID(int=next(ids)))

    first = _write(store, title="Clock test")
    second = _write(store, title="Clock plan", kind="plan")
    assert first < second
    assert _latest(store, WRITER) == {WRITER: second}

    _write(store, title="Clock test", page_id=first, base_version=1)
    assert _latest(store, WRITER) == {WRITER: first}


def test_the_snapshot_reads_a_projects_pages_in_one_query_and_their_titles_in_one(store):
    _launch(store, session_id=WRITER, name="start-work-12", work_item_id="wi_12")
    _launch(store, session_id="review-3", name="review-3", work_item_id="wi_3", flow_agent="review")
    page = _write(store, title="Clock test")
    _launch_updater(store, page_id=page)
    _write(store, session_id=UPDATER, title="Clock test", page_id=page, base_version=1)
    statements: list[str] = []

    def record(_conn, _cursor, statement, _parameters, _context, _executemany):
        statements.append(statement)

    with read_transaction(db_uri=store.db_uri) as session:
        rows = read_session_rows(session=session)
        connection = session.connection()
        event.listen(connection, "before_cursor_execute", record)
        try:
            pages = _latest_pages(session=session, owner_user_id=OWNER, rows=rows)
        finally:
            event.remove(connection, "before_cursor_execute", record)

    assert {row.session_id for row in rows} == {WRITER, "review-3", UPDATER}
    # The writer, the update agent and an agent that saved nothing take one ranking query, and the titles one more.
    saved = LatestPage(page_id=page, title="Clock test")
    assert pages == {WRITER: saved, UPDATER: saved}
    assert len(statements) == 2, statements
