"""The agent page reads both directions without consuming an agent's mail."""

from datetime import UTC, datetime

from sqlalchemy import event

from cowork.factory import events
from cowork.factory.event_stream import append_event
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.mail_history import PAGE_SIZE, read_history
from cowork.factory.models import MailMessage
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.tray_setup import OWNER, PROJECT, WRITER, launch


def test_owner_can_inspect_both_directions_without_marking_mail_read(factory_home, library_api):
    db_uri = factory_home.db_uri
    run_factory_migrations(db_uri=db_uri)
    launch(db_uri=db_uri)
    launch(db_uri=db_uri, session_id="other-owner-agent", owner="someone_else")
    now = datetime.now(UTC)
    with write_transaction(db_uri=db_uri) as db:
        for mail_id, origin, destination, kind, project, owner in (
            ("1", "review", WRITER, "mail", PROJECT, OWNER),
            ("2", WRITER, "review", "mail", PROJECT, OWNER),
            ("3", None, WRITER, "peer_message", PROJECT, OWNER),
            ("4", None, WRITER, "notice", PROJECT, OWNER),
            ("5", "review", "other", "mail", PROJECT, OWNER),
            ("6", "review", WRITER, "mail", "other-project", OWNER),
            ("7", "review", WRITER, "mail", PROJECT, "other-owner"),
            ("8", WRITER, "user", "mail", PROJECT, OWNER),
        ):
            db.add(MailMessage(id=mail_id, user_id=owner, project_id=project, from_session=origin,
                               to_session=destination, kind=kind, subject=mail_id, body="test", created_at=now))
    route = "/api/v1/factory/sessions/{}/messages"
    answer = library_api.get(route.format(WRITER))
    assert answer.status_code == 200, answer.text
    messages = answer.json()["messages"]
    assert [row["id"] for row in messages] == ["1", "2", "3"]
    assert messages[2]["from_session"] is None and messages[2]["from_fallback"] == "claude_session"
    assert messages[2]["from_name"] == "another Claude Code session"
    with read_transaction(db_uri=db_uri) as db:
        assert db.get(MailMessage, "1").read_at is None
        assert db.get(MailMessage, "1").announced_at is None
    for agent in ("other-owner-agent", "missing"):
        assert library_api.get(route.format(agent)).status_code == 404


def test_pages_share_no_rows_and_conditional_refresh_observes_receipts(factory_home, library_api):
    db_uri = factory_home.db_uri
    run_factory_migrations(db_uri=db_uri)
    launch(db_uri=db_uri)
    now = datetime.now(UTC)
    with write_transaction(db_uri=db_uri) as db:
        for i in range(PAGE_SIZE + 1):
            db.add(MailMessage(id=f"page-{i:03}", user_id=OWNER, project_id=PROJECT, from_session="review",
                               to_session=WRITER, kind="mail", subject="test", body="a" * 4096, created_at=now))
    route = f"/api/v1/factory/sessions/{WRITER}/messages"
    page = library_api.get(route).json()
    assert len(page["messages"]) == PAGE_SIZE and page["messages"][0]["id"] == page["next_cursor"]
    check = library_api.get(route, params={"revision": page["revision"]}).json()
    assert check["unchanged"] and check["messages"] == []
    older = library_api.get(route, params={"before": page["next_cursor"]}).json()
    assert [row["id"] for row in older["messages"]] == ["page-000"] and older["next_cursor"] is None
    with write_transaction(db_uri=db_uri) as db:
        db.get(MailMessage, "page-000").read_at = now
    older = library_api.get(route, params={"before": page["next_cursor"], "revision": older["revision"]}).json()
    assert not older["unchanged"] and older["messages"][0]["read_at"]


def test_mixed_directions_and_self_mail_page_by_index_even_when_every_timestamp_matches(factory_home):
    uri = factory_home.db_uri
    run_factory_migrations(db_uri=uri)
    launch(db_uri=uri)
    now = datetime.now(UTC)
    ids = [f"peer-{i:03}" for i in range(PAGE_SIZE * 3 + 5)]
    pairs = [("review", WRITER), (WRITER, "review"), (WRITER, WRITER), (None, WRITER)]
    with write_transaction(db_uri=uri) as db:
        for index, mail_id in enumerate(ids):
            sender, recipient = pairs[index % len(pairs)]
            db.add(MailMessage(id=mail_id, user_id=OWNER, project_id=PROJECT, from_session=sender, to_session=recipient,
                               kind="mail" if sender else "peer_message", subject="", body="message", created_at=now))
    for reason in ("no_wait", "loop_stopped"):
        append_event(db_uri=uri, event=events.MailWakeBlocked(
            user_id=OWNER, project_id=PROJECT, session_id=WRITER, harness="claude_code", source="sidecar",
            source_event_id=events.mail_blocked_source_id(ids[-1], reason),
            data=events.MailWakeBlockedData(mail_id=ids[-1], to_session_id=WRITER, reason=reason),
        ))
    with read_transaction(db_uri=uri) as db:
        engine = db.get_bind()
    statements = []

    def capture(conn, cursor, sql, params, context, many):
        if "ORDER BY factory_mail.created_at" in sql or "factory_events.source_event_id IN" in sql:
            statements.append((sql, params))

    before = None
    for end in range(len(ids), 0, -PAGE_SIZE):
        event.listen(engine, "before_cursor_execute", capture)
        try:
            page = read_history(db_uri=uri, owner=OWNER, session_id=WRITER, before=before)
        finally:
            event.remove(engine, "before_cursor_execute", capture)
        assert [row.id for row in page.messages] == ids[max(0, end - PAGE_SIZE):end]
        if before is None:
            assert page.messages[-1].wake_blocked_reason == "loop_stopped"
        assert page.next_cursor == (ids[end - PAGE_SIZE] if end > PAGE_SIZE else None)
        plans = [[row[-1] for row in factory_home.rows(sql="EXPLAIN QUERY PLAN " + sql, parameters=params)]
                 for sql, params in statements]
        assert len(plans) == 3, plans
        for (sql, params), plan, direction in zip(statements, plans, ("incoming", "outgoing")):
            assert "LIMIT" in sql and PAGE_SIZE + 1 in params
            assert len(plan) == 1 and f"ix_factory_mail_history_{direction}" in plan[0], plan
            if before is not None:
                assert "created_at" in plan[0], plan
        assert any("ux_factory_events_dedupe" in step and "source_event_id=?" in step for step in plans[-1]), plans[-1]
        assert all("SCAN factory_events" not in step and "TEMP B-TREE" not in step for step in plans[-1]), plans[-1]
        statements.clear()
        before = page.next_cursor


def test_retained_messages_after_records_delete_are_visible_only_to_the_owner(factory_home, library_api):
    from cowork.factory.records_delete import delete_agent_records
    from tests.factory.tray_setup import exit_writer, ready_writer

    db_uri = factory_home.db_uri
    run_factory_migrations(db_uri=db_uri)
    seq = ready_writer(db_uri=db_uri)
    with write_transaction(db_uri=db_uri) as db:
        db.add(MailMessage(id="retained", user_id=OWNER, project_id=PROJECT, from_session="review",
                           to_session=WRITER, kind="mail", subject="done", body="retained", created_at=datetime.now(UTC)))
    exit_writer(db_uri=db_uri, seq=seq, exit_code=0)
    delete_agent_records(db_uri=db_uri, user_id=OWNER, session_id=WRITER)
    assert read_history(db_uri=db_uri, owner=OWNER, session_id=WRITER).messages[0].id == "retained"
    assert read_history(db_uri=db_uri, owner="someone_else", session_id=WRITER) is None
