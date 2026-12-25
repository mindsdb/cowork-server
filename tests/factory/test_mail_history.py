"""The agent page reads both directions without consuming an agent's mail."""

from datetime import UTC, datetime, timedelta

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
        assert len(plans) == 4, plans
        for (sql, params), plan, direction in zip(statements, plans, ("incoming", "outgoing", "original")):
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


def test_upgrade_forwards_older_unread_peer_mail_to_the_last_confirmed_recipient(factory_home, empty_factory_database):
    from alembic import command
    from cowork.factory.connection_rules import migration_engine
    from cowork.factory.lineage import factory_alembic_config
    from cowork.factory.models import AskRow, FactoryEventRow, FactorySessionRow
    from cowork.factory.session_rows import read_session_rows
    from cowork.factory.session_state import reduce_session

    now = datetime.now(UTC)
    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as conn:
            config = factory_alembic_config()
            config.attributes["connection"] = conn
            command.upgrade(config, "4d72b9ea6f31")
            # The newest click has reserved a fourth session but has yet to confirm it.
            for old, new, used in (("b", "c", now), ("a", "b", now), ("c", "reserved", None)):
                conn.execute(AskRow.__table__.insert().values(
                    ask_id=f"go-{new}", kind="next_agent", state="answered", user_id=OWNER, project_id=PROJECT,
                    source="sidecar", summary="Continue", note_continuation={
                        "replacement_ask_id": f"review-{old}", "target_session_id": old,
                    }, launch_session_id=new, go_used_at=used, opened_at=now,
                    questions=[], parts=[], secret=False, messages_unchecked=False, rules=[], changes=[], files=[],
                    answerable_in=["inbox"],
                ))
            for session_id in ("a", "b", "c"):
                projection = reduce_session(None, FactoryEventRow(
                    kind="session.launching", source="launcher", session_id=session_id, user_id=OWNER,
                    project_id=PROJECT, harness="claude_code", seq=1, at=now, received_at=now,
                    data={"name": "coordinator", "flow_agent": "coordinator", "mode": "manual", "launch_mode": "own_login"},
                ))
                conn.execute(FactorySessionRow.__table__.insert().values(
                    session_id=session_id, user_id=OWNER, project_id=PROJECT,
                    projection=projection.model_dump(mode="json", exclude_computed_fields=True) | {"unread_mail": 0},
                ))
            for mail_id, owner, project, receiver, kind, read, announced in (
                ("already-read", OWNER, PROJECT, "a", "mail", now, None),
                ("announced", OWNER, PROJECT, "a", "mail", None, now),
                ("held-peer", OWNER, PROJECT, "b", "peer_message", None, None),
                ("notice", OWNER, PROJECT, "a", "notice", None, None),
                ("other-owner", "other", PROJECT, "a", "mail", None, None),
                ("other-project", OWNER, "other", "b", "mail", None, None),
            ):
                conn.exec_driver_sql("""
                    INSERT INTO factory_mail (id, user_id, project_id, from_session, to_session, kind, subject, body,
                                              read_at, announced_at, created_at) VALUES (?, ?, ?, 'peer', ?, ?, '', '', ?, ?, CURRENT_TIMESTAMP)
                """, (mail_id, owner, project, receiver, kind, read.isoformat() if read else None,
                      announced.isoformat() if announced else None))
            command.upgrade(config, "937ea2d4569c")
            assert conn.exec_driver_sql("""
                SELECT id, to_session, original_to_session, prior_wake_session FROM factory_mail ORDER BY id
            """).all() == [
                ("already-read", "a", None, None), ("announced", "c", "a", "a"), ("held-peer", "c", "b", None),
                ("notice", "a", None, None), ("other-owner", "a", None, None), ("other-project", "b", None, None),
            ]
        with read_transaction(db_uri=factory_home.db_uri) as db:
            assert {row.session_id: row.unread_mail for row in read_session_rows(session=db)} == {"a": 0, "b": 0, "c": 2}
        with engine.begin() as conn:
            config.attributes["connection"] = conn
            command.downgrade(config, "4d72b9ea6f31")
            assert conn.exec_driver_sql("""
                SELECT id, to_session FROM factory_mail WHERE id IN ('announced', 'held-peer') ORDER BY id
            """).all() == [("announced", "a"), ("held-peer", "b")]
    finally:
        engine.dispose()


def test_only_a_mail_opened_turn_from_the_wake_on_answers_a_message(factory_home):
    """A message is answered when the first turn that mail opened for its wake recipient, at or after the wake,
    ends. A mail-opened turn before the wake and a turn the user opened leave it unanswered, and a later end of
    the same turn keeps the first."""
    uri = factory_home.db_uri
    run_factory_migrations(db_uri=uri)
    base = datetime.now(UTC) - timedelta(minutes=5)
    recipients = ("answered-agent", "early-agent", "user-agent")
    for session_id in (WRITER, *recipients):
        launch(db_uri=uri, session_id=session_id, at=base - timedelta(minutes=1))

    def turn(*, session_id, index, opened_by, started, ended):
        envelope = dict(user_id=OWNER, project_id=PROJECT, session_id=session_id, harness="claude_code")
        append_event(db_uri=uri, event=events.TurnStarted(
            **envelope, source="sidecar" if opened_by == "mail" else "hook", at=base + timedelta(seconds=started),
            data=events.TurnStartedData(turn_index=index, opened_by=opened_by),
        ))
        for second in ended:
            append_event(db_uri=uri, event=events.TurnEnded(
                **envelope, source="hook", at=base + timedelta(seconds=second),
                data=events.TurnEndedData(turn_index=index, reason="stop"),
            ))

    with write_transaction(db_uri=uri) as db:
        for mail_id, recipient, announced in (
            ("answered", "answered-agent", 0), ("early", "early-agent", 2), ("user", "user-agent", 2),
        ):
            db.add(MailMessage(id=mail_id, user_id=OWNER, project_id=PROJECT, from_session=WRITER, to_session=recipient,
                               kind="mail", subject=mail_id, body="test", created_at=base,
                               announced_at=base + timedelta(seconds=announced)))
        db.add(MailMessage(id="unwoken", user_id=OWNER, project_id=PROJECT, from_session="answered-agent",
                           to_session=WRITER, kind="mail", subject="unwoken", body="test", created_at=base))
    # The wake's own turn starts with it; a second end of the same turn comes later.
    turn(session_id="answered-agent", index=1, opened_by="mail", started=0, ended=(5, 6))
    turn(session_id="early-agent", index=1, opened_by="mail", started=1, ended=(1.5,))
    turn(session_id="user-agent", index=1, opened_by="user", started=3, ended=(4,))

    history = read_history(db_uri=uri, owner=OWNER, session_id=WRITER)
    assert {message.id: message.answered_at for message in history.messages} == {
        "answered": base + timedelta(seconds=5), "early": None, "user": None, "unwoken": None,
    }


def test_a_message_to_an_outside_session_shows_its_name_and_a_refresh_sees_its_delivery_change(factory_home):
    uri = factory_home.db_uri
    run_factory_migrations(db_uri=uri)
    launch(db_uri=uri)
    now = datetime.now(UTC)
    with write_transaction(db_uri=uri) as db:
        db.add(MailMessage(id="mail", user_id=OWNER, project_id=PROJECT, from_session="review", to_session=WRITER,
                           kind="mail", subject="", body="to an agent", created_at=now))
        db.add(MailMessage(id="peer", user_id=OWNER, project_id=PROJECT, from_session=WRITER, to_session="claude_session:Docs site",
                           kind="peer_message", subject="", body="outside", created_at=now, peer_msg_id="m1", delivery="sent"))
    history = read_history(db_uri=uri, owner=OWNER, session_id=WRITER)
    assert [(row.id, row.to_name, row.to_fallback, row.from_fallback, row.delivery) for row in history.messages] == [
        ("mail", history.messages[0].to_name, None, None, None), ("peer", "Docs site", "claude_session", None, "sent")]
    assert history.messages[1].to_session == "claude_session:Docs site"
    assert read_history(db_uri=uri, owner=OWNER, session_id=WRITER, revision=history.revision).unchanged
    with write_transaction(db_uri=uri) as db:
        db.get(MailMessage, "peer").delivery = "held"
    refreshed = read_history(db_uri=uri, owner=OWNER, session_id=WRITER, revision=history.revision)
    assert not refreshed.unchanged and refreshed.messages[1].delivery == "held"
