"""Stop in org mode, over the hosted API on a real PostgreSQL: who may stop Ana's agent, and what the stop leaves.

The people and their places are the audience tests' (``test_factory_cloud_audience``): Ana is the agent's author, Cam
owns the project, Ben sees it, Dee doesn't, and Eve is an organization admin.
"""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest

from cowork.factory import events
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Ask, Grant, Handoff
from cowork.factory.event_stream import append_event
from cowork.factory.models import MailMessage
from cowork.factory.session_resume import ResumeError, preview_resume
from cowork.factory.write_path import write_transaction
from tests.factory import test_factory_cloud_audience as audience
from tests.factory import test_factory_cloud_organizations as organizations
from tests.factory.test_factory_cloud_audience import AGENT, DEE, EVE, EVERYONE, FACTORY, Crew, Work
from tests.factory.test_factory_cloud_organizations import ACME, ANA, BEN, CAM, GLOBEX

pytestmark = pytest.mark.postgres_service
factory_cloud = organizations.factory_cloud
crew = audience.crew

ADMIN = "manage-organization"


def stop(crew: Crew, person: UUID, *, agent: str = AGENT, organization: UUID = ACME, roles: str = "", launch: int | None = None):
    headers = {} if launch is None else {"X-Cowork-Launch-Seq": str(launch)}
    return crew.cloud.client.post(f"{FACTORY}/sessions/{agent}/stop", headers={
        "X-User-Id": str(person), "X-Organization-Id": str(organization), "X-User-Roles": roles, **headers,
    })


def row(crew: Crew, person: UUID = ANA, *, agent: str = AGENT) -> dict:
    return next(one for one in crew.get(EVERYONE, person).json()["sessions"] if one["session_id"] == agent)


def stops(crew: Crew) -> list[tuple]:
    return [tuple(event) for event in crew.cloud.everything(
        "SELECT kind, user_id, source, data ->> 'stopped_by' FROM factory_events WHERE kind IN ('stop.requested', 'stop.updated', 'stopped') ORDER BY seq")]


PERMISSION = dict(kind="permission", summary="Run it?", grant=Grant(type="command", command="make test"))


def ask(crew: Crew, work: Work, **fields) -> None:
    base = dict(harness="claude_code", session_id=work.agent, work_item_id=work.item, answerable_in=["inbox"],
                opened_at=datetime.now(UTC), ask_id=str(uuid4()))
    with crew.acts(ANA):
        opened = get_ask_broker(db_uri=crew.cloud.db_uri).open(
            ask=Ask(**base | fields), user_id=str(ANA), project_id=work.project, source="mcp",
            tool_name="Bash" if fields["kind"] == "permission" else None)
    assert opened is not None


@pytest.mark.parametrize(("person", "roles"), [(CAM, ""), (EVE, ADMIN)], ids=["the project's owner", "an admin who sees it"])
def test_someone_who_may_stop_it_does_and_the_author_is_told(crew, person, roles):
    work = crew.work(crew.project(viewers=(BEN, EVE)))
    ask(crew, work, **PERMISSION)
    assert row(crew)["state"] == "needs_you"

    assert stop(crew, person, roles=roles).status_code == 204

    stopped = row(crew)
    assert (stopped["state"], stopped["action_code"]) == ("stopped", "resume")
    # The stop is on the author's own record, and names who made it.
    assert stops(crew) == [("stop.requested", str(ANA), "sidecar", str(person)), ("stopped", str(ANA), "sidecar", str(person))]
    history = crew.get(f"{FACTORY}/work-items/{work.item}/events", BEN).json()["items"]
    assert [event["data"]["stopped_by"] for event in history if event["kind"] == "stopped"] == [str(person)]
    (note,) = crew.get(f"{FACTORY}/state", ANA).json()["unread"]
    assert (note["unread_reason"], note["unread_params"]["stopped_by"]) == ("stopped_by", str(person))
    assert crew.get(EVERYONE, person).json()["unread"] == []
    # It gives nobody a right to send to the agent.
    send = crew.cloud.ask("PUT", f"{FACTORY}/send-records/rec_{'0' * 32}", organization=ACME, person=person, roles=roles,
                          state="queued", session_id=work.agent, box="chat", text="Go on")
    assert (send.status_code, send.json()) == (403, {"detail": "not_author"})


def test_the_stop_files_nothing_under_the_person_who_made_it(crew):
    work = crew.work(crew.project())
    ask(crew, work, **PERMISSION)
    assert stop(crew, CAM).status_code == 204

    columns = crew.cloud.everything(
        "SELECT table_name, column_name FROM information_schema.columns WHERE table_schema = current_schema()"
        " AND column_name IN ('user_id', 'owner_user_id')"
        " AND table_name IN (SELECT relname FROM pg_class WHERE relforcerowsecurity)")
    assert len(columns) > 20
    assert [table for table, column in columns if crew.cloud.everything(
        f"SELECT 1 FROM {table} WHERE {column} = '{CAM}'")] == []


def test_the_stop_closes_what_waits_on_the_agent_and_keeps_its_sign_off(crew):
    work = crew.work(crew.project())
    ask(crew, work, ask_id="sign-off", kind="sign_off", summary="Sign off the build", handoff=Handoff(
        kind="sign_off", flow_agent="build", report_written=True))
    ask(crew, work, ask_id="permission", **PERMISSION)
    assert stop(crew, CAM).status_code == 204

    states = dict(tuple(one) for one in crew.cloud.everything("SELECT ask_id, state FROM asks"))
    assert states == {
        "sign-off": "open", "permission": "withdrawn", f"{AGENT}-question": "withdrawn", f"{AGENT}-next": "open",
        f"{AGENT}-rule": "open",
    }
    # So its author, and nobody else, brings it back.
    with crew.acts(ANA):
        assert preview_resume(db_uri=crew.cloud.db_uri, owner=str(ANA), session_id=work.agent).agent is not None
    with crew.acts(CAM), pytest.raises(ResumeError, match="session_not_found"):
        preview_resume(db_uri=crew.cloud.db_uri, owner=str(CAM), session_id=work.agent)


def test_its_author_stops_it_as_their_own(crew):
    crew.work(crew.project())
    assert stop(crew, ANA).status_code == 204

    assert row(crew)["state"] == "stopped"
    assert stops(crew) == [("stop.requested", str(ANA), "window", None), ("stopped", str(ANA), "window", None)]
    assert "stopped_by" not in str(crew.get(f"{FACTORY}/state", ANA).json()["unread"])


@pytest.mark.parametrize(("person", "organization", "roles", "answer"), [
    (BEN, ACME, "", (403, "not_author")),
    (DEE, ACME, "", (404, "session_not_found")),
    # An admin sees a project the way the organization's other members do.
    (EVE, ACME, ADMIN, (404, "session_not_found")),
    (CAM, GLOBEX, ADMIN, (404, "session_not_found")),
], ids=["a teammate", "a stranger", "an admin who can't see it", "another organization's admin"])
def test_nobody_else_stops_it(crew, person, organization, roles, answer):
    crew.work(crew.project())
    refused = stop(crew, person, organization=organization, roles=roles)

    assert (refused.status_code, refused.json()["detail"]) == answer
    assert (row(crew)["state"], stops(crew)) == ("needs_you", [])


def test_an_author_the_project_is_no_longer_shared_with_stops_nothing_there(crew):
    crew.work(project := crew.project())
    crew.narrow(project, BEN)

    assert stop(crew, ANA).status_code == 404
    assert stop(crew, CAM).status_code == 204


def test_a_second_stop_changes_nothing(crew):
    crew.work(crew.project(viewers=(BEN, EVE)))
    assert stop(crew, CAM).status_code == 204
    first = stops(crew)

    assert stop(crew, EVE, roles=ADMIN).status_code == 204
    assert stops(crew) == first


def test_the_stop_is_for_the_launch_the_page_shows(crew):
    work = crew.work(crew.project())
    (first,) = crew.cloud.everything("SELECT seq FROM factory_events WHERE kind = 'session.launching'")
    scope = dict(user_id=str(ANA), project_id=work.project, work_item_id=work.item, session_id=work.agent, harness="claude_code")
    launching = events.SessionLaunchingData(name="plan the login", mode="manual", flow_agent="start_work", launch_mode="own_login")
    with crew.acts(ANA):
        second = append_event(db_uri=crew.cloud.db_uri, event=events.SessionLaunching(**scope, source="launcher", data=launching)).row.seq

    assert [stop(crew, CAM, launch=launch).status_code for launch in (first[0], None)] == [412, 428]
    # The new launch has run no turn yet.
    starting = stop(crew, CAM, launch=second)
    assert (starting.status_code, starting.json()) == (409, {"detail": "agent_starting"})
    assert stops(crew) == []


def test_a_held_message_leaves_the_note_that_says_who_stopped_it(crew):
    work = crew.work(crew.project())
    with crew.acts(ANA), write_transaction(db_uri=crew.cloud.db_uri) as session:
        session.add(MailMessage(id="m1", user_id=str(ANA), project_id=work.project, from_session=str(uuid4()),
                                to_session=work.agent, subject="s", body="b", kind="mail", created_at=datetime.now(UTC)))
    assert stop(crew, CAM).status_code == 204

    assert crew.cloud.everything("SELECT count(*) FROM factory_events WHERE kind = 'mail.wake_blocked'") == [(1,)]
    (note,) = crew.get(f"{FACTORY}/state", ANA).json()["unread"]
    assert note["unread_reason"] == "stopped_by"


def test_a_stopped_coordinator_reads_stopped_at_once(crew):
    """On the desktop its row reads "stopping" until desktop main ends its process. Here there is none."""
    project, agent = crew.project(), str(uuid4())
    scope = dict(user_id=str(ANA), project_id=project, session_id=agent, harness="claude_code")
    with crew.acts(ANA):
        for event in (
            events.SessionLaunching(**scope, source="launcher", data=events.SessionLaunchingData(
                name="coordinate", mode="manual", flow_agent="coordinator", launch_mode="own_login")),
            events.TurnStarted(**scope, source="hook", harness_session_id="c", data=events.TurnStartedData(
                turn_index=1, prompt="Plan the week", opened_by="user")),
        ):
            append_event(db_uri=crew.cloud.db_uri, event=event)
    assert stop(crew, CAM, agent=agent).status_code == 204

    assert row(crew, agent=agent)["state"] == "stopped"
