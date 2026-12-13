"""The agent page reads both directions without consuming an agent's mail."""

from datetime import UTC, datetime

from cowork.factory.lineage import run_factory_migrations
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
        ):
            db.add(MailMessage(id=mail_id, user_id=owner, project_id=project, from_session=origin,
                               to_session=destination, kind=kind, subject=mail_id, body="test", created_at=now))
    route = "/api/v1/factory/sessions/{}/messages"
    answer = library_api.get(route.format(WRITER))
    assert answer.status_code == 200, answer.text
    messages = answer.json()["messages"]
    assert [row["id"] for row in messages] == ["1", "2", "3"]
    assert messages[2]["from_name"] == "another Claude Code session"
    with read_transaction(db_uri=db_uri) as db:
        assert db.get(MailMessage, "1").read_at is None
        assert db.get(MailMessage, "1").announced_at is None
    for agent in ("other-owner-agent", "missing"):
        assert library_api.get(route.format(agent)).status_code == 404
