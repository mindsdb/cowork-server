"""A sub-session's report: the one line a press of "Report to {agent}" sends, and the one message it lets through."""

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from cowork.factory import anton_events, anton_ticket_line, events, sub_session_reports
from cowork.factory.contract import FACTORY_SEND_RECORD_PATH, SESSION_SUB_SESSION_REPORT_PATH
from cowork.factory.inbox_new import _waits_for_nothing
from cowork.factory.models import FactorySessionRow
from cowork.factory.records_delete import delete_agent_records
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_sub_sessions
from tests.factory.test_branch_worktrees import api, body  # noqa: F401
from tests.factory.test_launch_go import OWNER
from tests.factory.test_start_box import START
from tests.factory.test_sub_sessions import TYPING, _event, _launch, _press, _projection, _runs_on, _start

build = test_sub_sessions.build


@pytest.fixture
async def session(build):  # noqa: F811
    session_id, *_ = await _launch(build, (await _start(build, build.session_id)).json())
    return session_id


def _mail(world, session_id: str, mail_id: str, *, to: str | None = None) -> None:
    _event(world, session_id, events.MailSent,
           events.MailSentData(mail_id=mail_id, to_session_id=to or world.session_id), source="mcp")


def _turn(world, session_id: str, index: int, *, prompt: str | None = None, source: str = "hook") -> None:
    _event(world, session_id, events.TurnStarted,
           events.TurnStartedData(turn_index=index, opened_by="user", prompt=prompt), source=source)


def _turn_ends(world, session_id: str, index: int, *, source: str = "hook") -> None:
    _event(world, session_id, events.TurnEnded, events.TurnEndedData(turn_index=index, reason="stop"), source=source)


def _findings(world, session_id: str) -> None:
    _event(world, session_id, events.ReportWritten,
           events.ReportWrittenData(page_id="page-1", report_kind="findings"), source="mcp")


async def _moves(world, session_id: str, record_id: str, **fields):
    moved = await world.client.put(FACTORY_SEND_RECORD_PATH.format(record_id=record_id), headers=TYPING, json={
        "session_id": session_id, "box": "sub_session_report", **fields,
    })
    assert moved.status_code == 200, moved.text


async def _typed(world, session_id: str, record_id: str) -> None:
    await _moves(world, session_id, record_id, state="written", entered_at=datetime.now(UTC).isoformat())


def _waits(world, session_id: str) -> bool:
    with read_transaction(db_uri=world.db_uri) as db:
        return not _waits_for_nothing(session=db, session_id=session_id, work_item_id=world.item_id)


async def test_the_mail_of_the_turn_its_line_opens_is_the_report(build, session):  # noqa: F811
    assert _projection(build, session).sub_session_report is None
    record_id, pressed = await _press(build, session)
    assert pressed.status_code == 200, pressed.text
    parent_name = _projection(build, build.session_id).name
    line = pressed.json()["record"]["text"]
    assert line.startswith(f"Send Build your report now, in one message to {parent_name} with mail_send: ")
    asked = _projection(build, session).sub_session_report
    assert (asked.to, asked.arrived_at) == ("parent", None) and asked.asked_at is not None
    # Desktop main writes the queued record again each second. The press counts once.
    await _press(build, session, record_id=record_id)
    assert _projection(build, session).sub_session_report == asked

    await _typed(build, session, record_id)
    _turn(build, session, 1, prompt=line)
    _mail(build, session, "mail_1", to="another")
    assert _projection(build, session).sub_session_report.arrived_at is None and _waits(build, session)
    _mail(build, session, "mail_2")
    row = _projection(build, session)
    assert row.sub_session_report.arrived_at is not None and row.asked_reports == ["mail_2"]
    # The window shows it as Done, so the Inbox doesn't say that it needs the person.
    assert not _waits(build, session)
    _mail(build, session, "mail_3")
    assert _projection(build, session).asked_reports == ["mail_2"]


async def test_mail_sent_while_the_line_waits_is_not_the_report(build, session):  # noqa: F811
    _turn(build, session, 1)
    record_id, _ = await _press(build, session)
    _mail(build, session, "mail_1")
    row = _projection(build, session)
    assert (row.sub_session_report.arrived_at, row.asked_reports) == (None, [])
    # Typed into the running turn, the line reaches the agent there.
    await _typed(build, session, record_id)
    _mail(build, session, "mail_2")
    assert _projection(build, session).asked_reports == ["mail_2"]


@pytest.mark.parametrize("ending", [
    {"state": "removed", "reason": "removed_by_user"}, {"state": "removed", "reason": "restarted"}, {"state": "tab_gone"},
])
async def test_a_line_that_never_goes_takes_the_press_back(build, session, ending):  # noqa: F811
    _mail(build, session, "mail_1")
    before = _projection(build, session).sub_session_report
    record_id, _ = await _press(build, session)
    await _moves(build, session, record_id, **ending)
    assert _projection(build, session).sub_session_report == before
    _turn(build, session, 1)
    _mail(build, session, "mail_2")
    assert _projection(build, session).asked_reports == []


async def test_the_exception_ends_with_the_lines_turn(build, session):  # noqa: F811
    record_id, pressed = await _press(build, session)
    await _typed(build, session, record_id)
    _turn(build, session, 1, prompt=pressed.json()["record"]["text"])
    _turn_ends(build, session, 1)
    _mail(build, session, "mail_1")
    row = _projection(build, session)
    # It did report, but in a turn the press didn't open.
    assert row.sub_session_report.arrived_at is not None and row.asked_reports == []


async def test_a_line_typed_as_a_turn_ends_opens_the_next_one(build, session):  # noqa: F811
    _turn(build, session, 1)
    record_id, pressed = await _press(build, session)
    await _typed(build, session, record_id)
    _turn_ends(build, session, 1)
    _turn(build, session, 2, prompt=pressed.json()["record"]["text"])
    _mail(build, session, "mail_1")
    assert _projection(build, session).asked_reports == ["mail_1"]


async def test_a_second_press_keeps_the_first_reports_exception(build, session):  # noqa: F811
    for index in (1, 2):
        record_id, pressed = await _press(build, session)
        assert _projection(build, session).sub_session_report.arrived_at is None
        await _typed(build, session, record_id)
        _turn(build, session, index, prompt=pressed.json()["record"]["text"])
        _mail(build, session, f"mail_{index}")
        _turn_ends(build, session, index)
    assert _projection(build, session).asked_reports == ["mail_1", "mail_2"]


async def test_the_persons_next_turn_makes_it_wait_on_them_again(build, session):  # noqa: F811
    _turn(build, session, 1)
    _mail(build, session, "mail_1")
    _turn_ends(build, session, 1)
    assert not _waits(build, session)
    _turn(build, session, 2, prompt="Also check the retry limit.")
    assert _projection(build, session).sub_session_report is None and _waits(build, session)


async def test_with_its_parent_ended_the_report_goes_to_its_findings_section(build, session):  # noqa: F811
    _event(build, build.session_id, events.SessionEnded, events.ReasonData(reason="end_agent"), source="launcher")
    record_id, pressed = await _press(build, session)
    assert pressed.json()["record"]["text"].startswith("Build has ended. Write your report in your own section")
    assert _projection(build, session).sub_session_report.to == "findings"
    await _typed(build, session, record_id)
    _turn(build, session, 1, prompt=pressed.json()["record"]["text"])
    _findings(build, session)
    assert _projection(build, session).sub_session_report.arrived_at is not None


async def test_a_report_the_parent_no_longer_takes_arrives_in_the_findings(build, session):  # noqa: F811
    _findings(build, session)
    assert _projection(build, session).sub_session_report is None
    record_id, pressed = await _press(build, session)
    await _typed(build, session, record_id)
    _turn(build, session, 1, prompt=pressed.json()["record"]["text"])
    _event(build, build.session_id, events.SessionEnded, events.ReasonData(reason="end_agent"), source="launcher")
    _findings(build, session)
    report = _projection(build, session).sub_session_report
    assert report.to == "findings" and report.arrived_at is not None


async def test_a_records_delete_takes_a_waiting_press_back(build, session):  # noqa: F811
    _event(build, session, events.SessionEnded, events.ReasonData(reason="end_agent"), source="launcher")
    with write_transaction(db_uri=build.db_uri) as db:
        row = db.get(FactorySessionRow, session)
        row.projection = {**row.projection, "report_ask": {"line": "a line", "stage": "waiting"},
                          "sub_session_report": {"asked_at": datetime.now(UTC).isoformat(), "to": "parent"}}
    _event(build, session, events.SubSessionReportLine, events.SubSessionReportLineData(state="dropped"), source="sidecar")
    row = _projection(build, session)
    assert (row.sub_session_report, row.report_ask) == (None, None)
    delete_agent_records(db_uri=build.db_uri, user_id=OWNER, session_id=session)


async def _engine_press(world, session_id: str, monkeypatch, *, give):
    _runs_on(world, session_id, "codex_engine")
    monkeypatch.setattr(sub_session_reports, "desktop_engine", lambda *, db_uri: ("code", "key"))
    monkeypatch.setattr(sub_session_reports, "give_line", give)
    return await world.client.post(SESSION_SUB_SESSION_REPORT_PATH.format(session_id=session_id), headers=START)


async def test_an_engine_sub_session_takes_the_line_through_code(build, session, monkeypatch):  # noqa: F811
    given = []

    def give(**call) -> bool:
        given.append((call["session_id"], call["text"]))
        # Code can start the turn before it answers.
        _turn(build, session, 1, source="engine")
        return True

    assert (await _engine_press(build, session, monkeypatch, give=give)).status_code == 204
    (to, line), = given
    assert to == session and "mail_send" in line
    _mail(build, session, "mail_1")
    assert _projection(build, session).asked_reports == ["mail_1"]


async def test_a_line_code_refuses_takes_the_press_back(build, session, monkeypatch):  # noqa: F811
    def refuse(**_) -> bool:
        raise sub_session_reports._refused("queue_full")

    refused = await _engine_press(build, session, monkeypatch, give=refuse)
    assert (refused.status_code, refused.json()) == (409, {"reason": "queue_full"})
    assert _projection(build, session).sub_session_report is None
    _turn(build, session, 1, source="engine")
    _mail(build, session, "mail_1")
    assert _projection(build, session).asked_reports == []


@pytest.mark.parametrize("outcome", ["sent", "busy", "changed", "failed"])
async def test_an_anton_sub_session_takes_the_line_in_its_chat(build, session, monkeypatch, outcome):  # noqa: F811
    _runs_on(build, session, "anton")
    seq = _projection(build, session).launch_seq
    monkeypatch.setattr(anton_events, "read_anton_launch", lambda **_: SimpleNamespace(launch_seq=seq))
    deliveries = []

    async def send(*, read, settle, agent_warmup, starting):
        deliveries.append(read())
        if outcome == "sent":
            starting()
        if outcome == "failed":
            starting()
            raise RuntimeError("the turn did not start")
        return outcome != "busy"

    monkeypatch.setattr(anton_ticket_line, "send_when_free", send)
    path = SESSION_SUB_SESSION_REPORT_PATH.format(session_id=session)
    assert (await build.client.post(path, headers=START)).status_code == 204
    while sub_session_reports._sending:
        await next(iter(sub_session_reports._sending))
    delivery, = deliveries
    assert delivery.session_id == session and "mail_send" in delivery.line
    assert (_projection(build, session).sub_session_report is not None) is (outcome == "sent")
    _turn(build, session, 1, source="anton_stream")
    _mail(build, session, "mail_1")
    assert _projection(build, session).asked_reports == (["mail_1"] if outcome == "sent" else [])


async def test_a_stopped_anton_sub_session_takes_no_line(build, session):  # noqa: F811
    _runs_on(build, session, "anton")
    with write_transaction(db_uri=build.db_uri) as db:
        row = db.get(FactorySessionRow, session)
        row.projection = {**row.projection, "state": "stopped"}
    stopped = await build.client.post(SESSION_SUB_SESSION_REPORT_PATH.format(session_id=session), headers=START)
    assert (stopped.status_code, stopped.json()) == (409, {"reason": "agent_stopped"})
    assert _projection(build, session).sub_session_report is None
