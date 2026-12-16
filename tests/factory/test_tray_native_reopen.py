"""A Proposed send's ended Codex · MindsHub or Anton writer reopens at the user's Send from its Chat composer.

The user's Reopen records the go, and the composer's Send (``FACTORY_TRAY_REOPEN_PATH``) uses it: the writer's new
launch moves its row out of Ended, and the send goes as a send to a running writer does, through the engine's new
turn or the window's chat queue. A writer that runs again, as after another send's reopen, takes the send as a Retry
does. Without a recorded go, and for a hosted tab's send, the Send reopens nothing.
"""

import errno
import json
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from sqlmodel import col, select

from cowork.coding.skill_layers import SkillUnavailable, pinned_manifest
from cowork.coding.store import CodingStore
from cowork.factory import anton_launch, library, engine_plan_go, engine_wrap_up, events, launches as factory_launches, tray
from cowork.factory.contract import FACTORY_TRAY_NOTES_PATH, ERROR_CODE_HEADER, FACTORY_TRAY_REOPEN_PATH, FACTORY_TRAY_SENDS_PATH
from cowork.factory.launches import hosted_skill_runtime
from cowork.factory.event_stream import append_event
from cowork.factory.input_contracts import EngineSubmission
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import (
    AskRow, EngineAdapterWindow, FactoryEventRow, FactoryHostedTab, FactorySessionRow, FactoryWorkItemRow, FactoryWorktree, LibraryTraySendRow,
)
from cowork.factory.snapshot import read_factory_state
from cowork.factory.tray_contracts import TrayRetry
from cowork.factory.tray_native import reopening_send
from cowork.factory.tray_reopen import ReopenRefused, record_reopen_launch_in_transaction
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item, get_work_item, join_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_engine_events import launch as launch_engine, task as engine_task
from tests.factory.test_engine_wrap_up import CREDENTIALS, FakeCode
from tests.factory.tray_setup import FIRST, MAIN, OWNER, PROJECT, WINDOW, WRITER, add_note, launch, send, set_state, spawn, write


@pytest.fixture
def page(*, factory_home, library_api, handoff_held):
    run_factory_migrations(db_uri=factory_home.db_uri)
    return write(db_uri=factory_home.db_uri).page_id


@pytest.fixture
def code(monkeypatch):
    """Code's service with no turn running, as End agent left the writer's task."""
    fake = FakeCode()
    fake.turn_running = False
    monkeypatch.setattr(engine_plan_go, "desktop_code_service", lambda **_: fake)
    monkeypatch.setattr(engine_wrap_up, "desktop_code_service", lambda **_: fake)
    monkeypatch.setattr(engine_wrap_up, "desktop_credentials", lambda: CREDENTIALS)
    return fake


@pytest.fixture
def anton_installed(monkeypatch):
    monkeypatch.setattr(anton_launch, "installed_anton_version", lambda: "9.0.0")


def end(*, db_uri: str, harness: str) -> None:
    """End agent ends the writer."""
    append_event(db_uri=db_uri, event=events.SessionEnded(
        user_id=OWNER, project_id=PROJECT, work_item_id="wi_12", session_id=WRITER, harness=harness,
        source="launcher", data=events.ReasonData(reason=events.END_AGENT_REASON),
    ))


def ended(*, db_uri: str, harness: str) -> None:
    """The writer launched, then End agent ended it."""
    launch(db_uri=db_uri, harness=harness)
    end(db_uri=db_uri, harness=harness)


def proposed(*, client, page: str, harness: str) -> dict:
    note = add_note(client=client, page_id=page)
    answer = send(client=client, page_id=page, notes=[note]).json()
    assert (answer["delivered"], answer["harness"]) == ("proposed", harness)
    return answer


def deleted(*, db_uri: str, harness: str) -> None:
    """The user deletes the ended writer's Code task or Anton chat."""
    if harness == "anton":
        append_event(db_uri=db_uri, event=events.SessionEnded(
            user_id=OWNER, project_id=PROJECT, work_item_id="wi_12", session_id=WRITER, harness=harness,
            harness_session_id=WRITER, source="anton_stream", source_event_id=f"{WRITER}:deleted",
            data=events.ReasonData(reason=events.CHAT_DELETED_REASON),
        ))
        return
    append_event(db_uri=db_uri, event=events.SessionEnded(
        user_id=OWNER, project_id=PROJECT, work_item_id="wi_12", session_id=WRITER, harness=harness, source="engine",
        data=events.ReasonData(reason="deleted"),
    ))


def give_go(*, client, db_uri: str, ask_id: str):
    with read_transaction(db_uri=db_uri) as db:
        opened_seq = db.get(AskRow, ask_id).opened_seq
    return client.post(f"/api/v1/factory/asks/{ask_id}/answer", headers=WINDOW,
                       json={"decision": "reopen", "opened_seq": opened_seq})


def composer_send(*, client, send_id: str, attempt_id: str | None = None):
    return client.post(FACTORY_TRAY_REOPEN_PATH.replace("{send_id}", send_id), headers=MAIN,
                       json={"attempt_id": attempt_id or "ra_" + uuid4().hex})


def launches(*, db_uri: str) -> list[FactoryEventRow]:
    with read_transaction(db_uri=db_uri) as db:
        return list(db.exec(select(FactoryEventRow).where(
            FactoryEventRow.session_id == WRITER, FactoryEventRow.kind == "session.launching",
        ).order_by(col(FactoryEventRow.seq))))


def stored(*, db_uri: str, send_id: str) -> LibraryTraySendRow:
    with read_transaction(db_uri=db_uri) as db:
        return db.get(LibraryTraySendRow, send_id)


def row_state(*, db_uri: str) -> str:
    (row,) = [row for row in read_factory_state(db_uri=db_uri).sessions if row.session_id == WRITER]
    return row.state


def assert_waiting_for_send(*, db_uri: str, answer: dict) -> None:
    """The user's Reopen has recorded the go. Only Send in the composer can use it."""
    assert len(launches(db_uri=db_uri)) == 1
    assert row_state(db_uri=db_uri) == "done"
    assert stored(db_uri=db_uri, send_id=answer["send_id"]).state == "proposed"
    with read_transaction(db_uri=db_uri) as db:
        ask = db.get(AskRow, answer["reopen"]["ask_id"])
        assert ask.go_recorded_at is not None and ask.go_used_at is None


def test_an_ended_engine_writer_reopens_at_the_composers_send_and_takes_the_notes_as_a_turn(
    *, factory_home, library_api, page, code,
):
    db_uri = factory_home.db_uri
    ended(db_uri=db_uri, harness="codex_engine")
    answer = proposed(client=library_api, page=page, harness="codex_engine")
    assert give_go(client=library_api, db_uri=db_uri, ask_id=answer["reopen"]["ask_id"]).status_code == 200
    assert_waiting_for_send(db_uri=db_uri, answer=answer)
    assert code.turns == []
    attempt_id = "ra_" + uuid4().hex
    reopened = composer_send(client=library_api, send_id=answer["send_id"], attempt_id=attempt_id)
    assert reopened.status_code == 200, reopened.text
    assert reopened.json()["delivered"] == "started"

    first, reopen = launches(db_uri=db_uri)
    assert (first.data.get("relaunch"), reopen.data["relaunch"]) == (None, "reopen")
    assert row_state(db_uri=db_uri) != "done"
    with read_transaction(db_uri=db_uri) as db:
        assert db.get(AskRow, answer["reopen"]["ask_id"]).go_used_at is not None
    (turn,) = code.turns
    recipient, prompt, _, submission = turn
    delivered = stored(db_uri=db_uri, send_id=answer["send_id"])
    assert (recipient, submission.tray_send_id, submission.launch_seq) == (WRITER, answer["send_id"], reopen.seq)
    assert prompt == "".join(part["text"] for part in delivered.parts)
    assert delivered.state == "read" and delivered.check_due_at is None
    # Code checks the launch, writer and send before using the user's reopen.
    assert reopening_send(db_uri=db_uri, session_id=WRITER, submission=submission)
    other = EngineSubmission(launch_seq=reopen.seq, spans=[], tray_send_id="snd_" + uuid4().hex)
    assert not reopening_send(db_uri=db_uri, session_id=WRITER, submission=other)
    earlier = submission.model_copy(update={"launch_seq": first.seq})
    assert not reopening_send(db_uri=db_uri, session_id=WRITER, submission=earlier)

    # A repeated Send with the same attempt reads the dispatch, and a new one finds the send gone from Proposed.
    replay = composer_send(client=library_api, send_id=answer["send_id"], attempt_id=attempt_id)
    assert (replay.status_code, replay.json()["delivered"]) == (200, "already_dispatched")
    again = composer_send(client=library_api, send_id=answer["send_id"])
    assert (again.status_code, again.json()["detail"]) == (409, "reopen_unavailable")
    assert len(code.turns) == 1 and len(launches(db_uri=db_uri)) == 2

    # A later launch that no reopen recorded, as after End agent and the user's Resume, lets no send past Code.
    end(db_uri=db_uri, harness="codex_engine")
    later = launch(db_uri=db_uri, harness="codex_engine")
    assert not reopening_send(db_uri=db_uri, session_id=WRITER,
                              submission=submission.model_copy(update={"launch_seq": later}))


def test_an_engine_reopen_sends_both_passages_on_the_lines_the_reader_found_again(
    *, factory_home, library_api, page, code,
):
    db_uri = factory_home.db_uri
    ended(db_uri=db_uri, harness="codex_engine")
    notes = [
        add_note(client=library_api, page_id=page),
        add_note(client=library_api, page_id=page, quote="The cause is the NTP poll.", note="How often?"),
    ]
    answer = send(client=library_api, page_id=page, notes=notes).json()
    assert answer["delivered"] == "proposed"
    assert give_go(client=library_api, db_uri=db_uri, ask_id=answer["reopen"]["ask_id"]).status_code == 200
    write(db_uri=db_uri, base_version=1,
          markdown="# Clock test\n\nA new line.\n\nThe clock drifts.\n\nThe cause is the NTP poll.\n")
    reopened = library_api.post(FACTORY_TRAY_REOPEN_PATH.replace("{send_id}", answer["send_id"]), headers=MAIN,
                                json={"attempt_id": "ra_" + uuid4().hex, "notes": [
                                    {"note_id": note["note_id"], "resolved_version": 2, "line": line}
                                    for note, line in zip(notes, (5, 7), strict=True)
                                ]})
    assert (reopened.status_code, reopened.json()["delivered"]) == (200, "started"), reopened.text
    ((recipient, prompt, _, submission),) = code.turns
    assert (recipient, submission.tray_send_id) == (WRITER, answer["send_id"])
    assert f"library:{page}#L5" in prompt and f"library:{page}#L7" in prompt
    assert f"library:{page}#L3" not in prompt


@pytest.mark.parametrize("harness", ["codex_engine", "anton"])
def test_a_native_reopen_pins_the_skills_end_removed_and_its_launch_names_them(
    *, factory_home, library_api, page, code, anton_installed, harness,
):
    """End agent removed the writer's skill snapshot, which the engine's saved skill roots and an Anton turn read, so
    the reopen pins its agent's skills again, and its launch records the bundle an Anton turn verifies."""
    db_uri = factory_home.db_uri
    ended(db_uri=db_uri, harness=harness)
    snapshot = hosted_skill_runtime().snapshots / WRITER
    assert not snapshot.exists()
    answer = proposed(client=library_api, page=page, harness=harness)
    assert give_go(client=library_api, db_uri=db_uri, ask_id=answer["reopen"]["ask_id"]).status_code == 200
    assert composer_send(client=library_api, send_id=answer["send_id"]).status_code == 200
    _, digest = pinned_manifest(snapshot)
    assert launches(db_uri=db_uri)[-1].skill_bundle_digest == digest


@pytest.mark.parametrize("harness", ["codex_engine", "anton"])
@pytest.mark.parametrize("reason", ["skill_unavailable", "team_sources_unreadable"])
def test_a_native_reopen_refuses_at_send_when_its_skills_cannot_be_pinned(
    *, factory_home, library_api, page, code, anton_installed, monkeypatch, harness, reason,
):
    db_uri = factory_home.db_uri
    ended(db_uri=db_uri, harness=harness)
    answer = proposed(client=library_api, page=page, harness=harness)
    assert give_go(client=library_api, db_uri=db_uri, ask_id=answer["reopen"]["ask_id"]).status_code == 200
    snapshot = hosted_skill_runtime().snapshots / WRITER

    def unavailable(**_):
        # Even a pin that left a partial snapshot must clean it up.
        snapshot.mkdir(parents=True, exist_ok=True)
        if reason == "team_sources_unreadable":
            raise factory_launches.TeamSourcesUnreadable()
        raise SkillUnavailable(name="build", layer="yours")

    monkeypatch.setattr(factory_launches, "launch_plugin_skills", unavailable)
    refused = composer_send(client=library_api, send_id=answer["send_id"])
    assert (refused.status_code, refused.headers[ERROR_CODE_HEADER], refused.json()["detail"]) == (409, reason, reason)
    assert_waiting_for_send(db_uri=db_uri, answer=answer)
    assert code.turns == []
    assert not snapshot.exists()


def test_a_full_disk_during_a_reopen_pin_stays_a_server_error(*, factory_home, library_api, page, code, monkeypatch):
    db_uri = factory_home.db_uri
    ended(db_uri=db_uri, harness="codex_engine")
    answer = proposed(client=library_api, page=page, harness="codex_engine")
    assert give_go(client=library_api, db_uri=db_uri, ask_id=answer["reopen"]["ask_id"]).status_code == 200

    def full(**_):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(factory_launches, "launch_plugin_skills", full)
    with pytest.raises(OSError) as failure:
        tray.retry_send(db_uri=db_uri, owner_user_id=OWNER, send_id=answer["send_id"], reopen=True,
                        retry=TrayRetry(attempt_id="ra_" + uuid4().hex))
    assert failure.value.errno == errno.ENOSPC
    assert_waiting_for_send(db_uri=db_uri, answer=answer)
    assert code.turns == []


def test_a_reopen_refused_after_pinning_removes_its_unused_snapshot(
    *, factory_home, library_api, page, code, monkeypatch,
):
    db_uri = factory_home.db_uri
    ended(db_uri=db_uri, harness="codex_engine")
    answer = proposed(client=library_api, page=page, harness="codex_engine")
    assert give_go(client=library_api, db_uri=db_uri, ask_id=answer["reopen"]["ask_id"]).status_code == 200
    snapshot = hosted_skill_runtime().snapshots / WRITER

    def refused(**_):
        assert snapshot.is_dir()
        raise ReopenRefused("reopen_unavailable")

    monkeypatch.setattr(tray, "claim_reopen_go", refused)
    response = composer_send(client=library_api, send_id=answer["send_id"])
    assert (response.status_code, response.json()["detail"]) == (409, "reopen_unavailable")
    assert_waiting_for_send(db_uri=db_uri, answer=answer)
    assert not snapshot.exists()
    assert code.turns == []


def test_a_second_sends_reopen_goes_to_the_engine_writer_the_first_ones_reopen_brought_back(
    *, factory_home, library_api, page, code,
):
    db_uri = factory_home.db_uri
    ended(db_uri=db_uri, harness="codex_engine")
    first = proposed(client=library_api, page=page, harness="codex_engine")
    second = proposed(client=library_api, page=page, harness="codex_engine")
    for answer in (first, second):
        assert give_go(client=library_api, db_uri=db_uri, ask_id=answer["reopen"]["ask_id"]).status_code == 200
    assert composer_send(client=library_api, send_id=first["send_id"]).json()["delivered"] == "started"
    reopen = launches(db_uri=db_uri)[-1]
    # An approved reopen lets Code accept later sends on the same launch.
    waiting = EngineSubmission(launch_seq=reopen.seq, spans=[], tray_send_id=second["send_id"])
    assert reopening_send(db_uri=db_uri, session_id=WRITER, submission=waiting)
    # The running writer's skills stay as its reopen pinned them.
    snapshot = hosted_skill_runtime().snapshots / WRITER
    pinned = {path.relative_to(snapshot): path.stat().st_mtime_ns for path in snapshot.rglob("*")}

    delivered = composer_send(client=library_api, send_id=second["send_id"])
    assert delivered.status_code == 200, delivered.text
    assert delivered.json()["delivered"] in ("started", "queued")
    assert len(launches(db_uri=db_uri)) == 2
    with read_transaction(db_uri=db_uri) as db:
        assert db.get(AskRow, second["reopen"]["ask_id"]).go_used_at is not None
    assert stored(db_uri=db_uri, send_id=second["send_id"]).state != "proposed"
    assert {path.relative_to(snapshot): path.stat().st_mtime_ns for path in snapshot.rglob("*")} == pinned


def test_the_composers_send_reopens_nothing_without_the_users_go(*, factory_home, library_api, page, code):
    db_uri = factory_home.db_uri
    ended(db_uri=db_uri, harness="codex_engine")
    answer = proposed(client=library_api, page=page, harness="codex_engine")
    refused = composer_send(client=library_api, send_id=answer["send_id"])
    assert (refused.status_code, refused.json()["detail"]) == (409, "reopen_unavailable")
    assert len(launches(db_uri=db_uri)) == 1
    assert (stored(db_uri=db_uri, send_id=answer["send_id"]).state, row_state(db_uri=db_uri)) == ("proposed", "done")
    assert code.turns == []
    assert not (hosted_skill_runtime().snapshots / WRITER).exists()


def test_an_ended_anton_writer_reopens_with_the_send_queued_for_its_chat(
    *, factory_home, library_api, page, anton_installed,
):
    db_uri = factory_home.db_uri
    ended(db_uri=db_uri, harness="anton")
    answer = proposed(client=library_api, page=page, harness="anton")
    assert give_go(client=library_api, db_uri=db_uri, ask_id=answer["reopen"]["ask_id"]).status_code == 200
    assert_waiting_for_send(db_uri=db_uri, answer=answer)
    attempt_id = "ra_" + uuid4().hex
    reopened = composer_send(client=library_api, send_id=answer["send_id"], attempt_id=attempt_id)
    assert reopened.status_code == 200, reopened.text
    handoff = reopened.json()
    assert (handoff["delivered"], handoff["anton_attempt_id"], handoff["conversation_id"]) == (
        "queued", attempt_id, WRITER,
    )
    assert "".join(part["text"] for part in handoff["parts"]).startswith(answer["send_id"] + ":")
    assert launches(db_uri=db_uri)[-1].data["relaunch"] == "reopen"
    assert row_state(db_uri=db_uri) != "done"
    waiting = stored(db_uri=db_uri, send_id=answer["send_id"])
    assert (waiting.state, waiting.release_attempt_id) == ("next_step", attempt_id)
    # Anton uses its normal handoff queue deadline, never a hosted reopen's submit check.
    from cowork.factory.tray_joins import QUEUED_CHECK

    assert waiting.check_due_at == waiting.entered_at + QUEUED_CHECK
    # The window lost that answer: the same Send gives its chat queue the same handoff again.
    replay = composer_send(client=library_api, send_id=answer["send_id"], attempt_id=attempt_id)
    assert replay.status_code == 200 and replay.json() == handoff


def test_an_anton_go_waits_for_an_anton_that_can_run_it(*, factory_home, library_api, page, monkeypatch):
    db_uri = factory_home.db_uri
    ended(db_uri=db_uri, harness="anton")
    answer = proposed(client=library_api, page=page, harness="anton")

    def too_old() -> str:
        raise anton_launch.AntonTooOld(problem="too_old", installed="0.1.0")

    monkeypatch.setattr(anton_launch, "installed_anton_version", too_old)
    refused = give_go(client=library_api, db_uri=db_uri, ask_id=answer["reopen"]["ask_id"])
    assert (refused.status_code, refused.json()) == (409, {"detail": "anton_too_old"})
    with read_transaction(db_uri=db_uri) as db:
        assert db.get(AskRow, answer["reopen"]["ask_id"]).state == "open"


@pytest.mark.parametrize(("harness", "line"), [("codex_engine", "task_deleted"), ("anton", "chat_deleted")])
def test_a_writer_whose_task_or_chat_was_deleted_offers_no_reopen(
    *, factory_home, library_api, page, code, anton_installed, harness, line,
):
    """A deleted Code task or Anton chat can't come back, so a reopen would record a launch for nothing."""
    db_uri = factory_home.db_uri
    ended(db_uri=db_uri, harness=harness)
    earlier = proposed(client=library_api, page=page, harness=harness)
    deleted(db_uri=db_uri, harness=harness)
    with read_transaction(db_uri=db_uri) as db:
        assert db.get(FactorySessionRow, WRITER).projection["line_code"] == line
    # A send after the deletion is held, and its notes stay in the tray.
    held = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)]).json()
    assert (held["delivered"], held["reason"], held.get("reopen")) == ("held", "tab_gone", None)
    with read_transaction(db_uri=db_uri) as db:
        reopen_asks = db.exec(select(AskRow.ask_id).where(AskRow.kind == "writer_reopen")).all()
    assert reopen_asks == [earlier["reopen"]["ask_id"]]
    # The send made before it turns its Reopen off, and neither its go nor the composer's Send reopens the writer.
    listed = library_api.get(FACTORY_TRAY_SENDS_PATH, params={"page_id": page}, headers=WINDOW).json()["sends"]
    (row,) = [row for row in listed if row["send_id"] == earlier["send_id"]]
    assert row["reopen"]["off"] == line
    refused = give_go(client=library_api, db_uri=db_uri, ask_id=earlier["reopen"]["ask_id"])
    assert (refused.status_code, refused.json()) == (409, {"reason": "moved_on"})
    with write_transaction(db_uri=db_uri) as db:
        ask = db.get(AskRow, earlier["reopen"]["ask_id"])
        ask.state, ask.decision, ask.go_by, ask.go_recorded_at = "answered", "reopen", "click", datetime.now(UTC)
        db.add(ask)
    unavailable = composer_send(client=library_api, send_id=earlier["send_id"])
    assert (unavailable.status_code, unavailable.json()["detail"]) == (409, "reopen_unavailable")
    assert len(launches(db_uri=db_uri)) == 1
    assert (stored(db_uri=db_uri, send_id=earlier["send_id"]).state, row_state(db_uri=db_uri)) == ("proposed", "done")


def coordinator_launch(*, db_uri: str, session_id: str) -> None:
    """The launch of a Codex · MindsHub coordinator of the project."""
    append_event(db_uri=db_uri, event=events.SessionLaunching(
        user_id=OWNER, project_id=PROJECT, session_id=session_id, harness="codex_engine", source="launcher",
        data=events.SessionLaunchingData(name="coord-alpha", mode="manual", flow_agent="coordinator"),
    ))


def test_a_coordinator_a_later_one_took_over_from_reopens_nothing_at_the_composers_send(
    *, factory_home, library_api, page, code,
):
    """The user's Reopen recorded the go before a later coordinator took over, so the composer's Send reaches the
    go's claim, which refuses it: a reopen would run a second coordinator beside the current one."""
    db_uri = factory_home.db_uri
    coordinator_launch(db_uri=db_uri, session_id=WRITER)
    append_event(db_uri=db_uri, event=events.SessionEnded(
        user_id=OWNER, project_id=PROJECT, session_id=WRITER, harness="codex_engine", source="launcher",
        data=events.ReasonData(reason=events.END_AGENT_REASON),
    ))
    answer = proposed(client=library_api, page=page, harness="codex_engine")
    ask_id = answer["reopen"]["ask_id"]
    assert give_go(client=library_api, db_uri=db_uri, ask_id=ask_id).status_code == 200
    coordinator_launch(db_uri=db_uri, session_id=str(uuid4()))
    refused = composer_send(client=library_api, send_id=answer["send_id"])
    assert (refused.status_code, refused.json()["detail"]) == (409, "reopen_unavailable")
    with read_transaction(db_uri=db_uri) as db:
        assert db.get(AskRow, ask_id).go_used_at is None
    assert len(launches(db_uri=db_uri)) == 1
    assert (stored(db_uri=db_uri, send_id=answer["send_id"]).state, row_state(db_uri=db_uri)) == ("proposed", "done")
    assert code.turns == []


def test_a_hosted_writers_send_reopens_only_through_desktop_main(*, factory_home, library_api, page):
    db_uri = factory_home.db_uri
    seq = launch(db_uri=db_uri, harness="codex_tab")
    spawn(db_uri=db_uri, expected_seq=seq)
    with write_transaction(db_uri=db_uri) as db:
        tab = db.get(FactoryHostedTab, WRITER)
        tab.pid, tab.closed_at = None, datetime.now(UTC)
        db.add(tab)
    end(db_uri=db_uri, harness="codex_tab")
    answer = proposed(client=library_api, page=page, harness="codex_tab")
    assert give_go(client=library_api, db_uri=db_uri, ask_id=answer["reopen"]["ask_id"]).status_code == 200
    refused = composer_send(client=library_api, send_id=answer["send_id"])
    assert (refused.status_code, refused.json()["detail"]) == (409, "reopen_unavailable")
    assert len(launches(db_uri=db_uri)) == 1


def test_an_engine_reopen_launch_opens_the_engines_next_event_window(*, factory_home, factory_work_item_project):
    """The reopened turn's Code events map onto the new launch (``engine_events.record_engine_boundary``)."""
    db_uri = factory_home.db_uri
    run_factory_migrations(db_uri=db_uri)
    agent = engine_task(code=CodingStore(factory_home.home / "coding"), project=factory_work_item_project)
    scope = launch_engine(db=factory_home, task=agent)
    append_event(db_uri=db_uri, event=events.SessionEnded(
        **scope, source="launcher", data=events.ReasonData(reason=events.END_AGENT_REASON),
    ))
    now = datetime.now(UTC)
    with write_transaction(db_uri=db_uri) as db:
        page = write(db_uri=db_uri, session_id=agent.id, owner="user", project=factory_work_item_project)
        send_row = LibraryTraySendRow(
            send_id="snd_" + uuid4().hex, owner_user_id="user", project_id=factory_work_item_project,
            page_id=page.page_id, session_id=agent.id, agent_name="Engine", harness="codex_engine", state="proposed",
            inline=True, note_count=1, parts=[], spans=[], created_at=now, updated_at=now,
        )
        db.add(send_row)
        db.flush()
        record_reopen_launch_in_transaction(session=db, send=send_row)
    with read_transaction(db_uri=db_uri) as db:
        first, reopen = db.exec(select(FactoryEventRow).where(
            FactoryEventRow.session_id == agent.id, FactoryEventRow.kind == "session.launching",
        ).order_by(col(FactoryEventRow.seq))).all()
        windows = {window.launch_seq: window for window in db.exec(select(EngineAdapterWindow).where(
            EngineAdapterWindow.session_id == agent.id))}
    assert reopen.data["relaunch"] == "reopen"
    assert windows[first.seq].through_seq is not None and windows[reopen.seq].through_seq is None
    (row,) = [row for row in read_factory_state(db_uri=db_uri).sessions if row.session_id == agent.id]
    assert row.state == "starting"


def test_the_composer_shows_the_message_that_send_will_deliver(factory_home, library_api, page, code):
    from cowork.factory.contract import FACTORY_TRAY_SEND_PATH
    from cowork.factory.models import LibraryTraySendNoteRow

    db_uri = factory_home.db_uri
    ended(db_uri=db_uri, harness="codex_engine")
    notes = [add_note(client=library_api, page_id=page, note=word) for word in ("Keep this", "Removed note")]
    result = library_api.post(FACTORY_TRAY_SEND_PATH, headers=MAIN, json={
        "page_id": page, "to": "writer", "summary": "Check the clock", "intent": "start_line",
        "notes": [{"note_id": note["note_id"], "resolved_version": 1, "line": 3, "number": i}
                  for i, note in enumerate(notes, start=1)],
    })
    assert result.status_code == 200, result.text
    answer = result.json()

    def preview():
        listed = library_api.get(FACTORY_TRAY_SENDS_PATH, params={"page_id": page}, headers=WINDOW)
        return listed.json()["sends"][0]["reopen_message"]

    assert "Removed note" in preview()
    with write_transaction(db_uri=db_uri) as db:
        db.delete(db.exec(select(LibraryTraySendNoteRow).where(
            LibraryTraySendNoteRow.note_id == notes[1]["note_id"],
        )).one())
    message = preview()
    assert "Keep this" in message and "Check the clock" in message and "Removed note" not in message
    assert give_go(client=library_api, db_uri=db_uri, ask_id=answer["reopen"]["ask_id"]).status_code == 200
    assert composer_send(client=library_api, send_id=answer["send_id"]).status_code == 200
    assert code.turns[0][1] == message


def test_another_send_runs_on_the_reopen_launch_after_a_failed_delivery(factory_home, library_api, page, code, monkeypatch):
    db_uri = factory_home.db_uri
    ended(db_uri=db_uri, harness="codex_engine")
    answer = proposed(client=library_api, page=page, harness="codex_engine")
    assert give_go(client=library_api, db_uri=db_uri, ask_id=answer["reopen"]["ask_id"]).status_code == 200

    def fail(*args, **kwargs):
        raise OSError("Code unavailable")

    with monkeypatch.context() as outage:
        outage.setattr(code, "queue_turn", fail)
        failed = composer_send(client=library_api, send_id=answer["send_id"])
        assert failed.json()["detail"] == "engine_unavailable"
    note = add_note(client=library_api, page_id=page)
    again = send(client=library_api, page_id=page, notes=[note]).json()
    assert again["delivered"] == "started"
    submission = code.turns[0][-1]
    assert submission.tray_send_id == again["send_id"]
    assert reopening_send(db_uri=db_uri, session_id=WRITER, submission=submission)


def test_an_ended_engine_never_records_a_launch_without_the_skill_pin(factory_home, library_api, page, code, monkeypatch):
    db_uri = factory_home.db_uri
    ended(db_uri=db_uri, harness="codex_engine")
    answer = proposed(client=library_api, page=page, harness="codex_engine")
    assert give_go(client=library_api, db_uri=db_uri, ask_id=answer["reopen"]["ask_id"]).status_code == 200
    monkeypatch.setattr(tray, "pin_reopen_skills", lambda **_: None)
    refused = composer_send(client=library_api, send_id=answer["send_id"])
    assert (refused.status_code, refused.json()["detail"]) == (409, "skill_unavailable")
    assert_waiting_for_send(db_uri=db_uri, answer=answer)
    assert not code.turns


def stopped_reader(factory_home, project, harness, flow_agent, *, exited=False):
    db_uri = factory_home.db_uri
    run_factory_migrations(db_uri=db_uri)
    item = create_work_item(db_uri=db_uri, owner_user_id=OWNER, project_id=project,
                            item=WorkItemCreate(title="Review the clock", work_kind="pr_review" if flow_agent == "pr_review" else "general"))
    with write_transaction(db_uri=db_uri) as db:
        db.get(FactoryWorkItemRow, item.id).state = "in_progress"
    join_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=item.id, session_id=WRITER)
    scope = dict(user_id=OWNER, project_id=project, work_item_id=item.id, session_id=WRITER, harness=harness)
    append_event(db_uri=db_uri, event=events.SessionLaunching(
        **scope, source="launcher", data=events.SessionLaunchingData(name="Writer", mode="manual", flow_agent=flow_agent),
    ))
    # A saved page can belong to a different item. Only its writer's lifecycle grants Reopen.
    page = library.write_page(db_uri=db_uri, owner_user_id=OWNER, project_id=project, session_id=WRITER,
                              harness=harness, flow_agent=flow_agent, work_item_id=None, kind="findings",
                              title="Clock", markdown=FIRST).page_id
    set_state(db_uri=db_uri, state="stopped")
    if exited:
        append_event(db_uri=db_uri, event=events.SessionEnded(
            **scope, source="launcher", data=events.ReasonData(reason=events.END_AGENT_REASON),
        ))
    return item.id, page


@pytest.mark.parametrize(("harness", "flow_agent"), [("anton", "answer"), ("codex_engine", "pr_review")])
@pytest.mark.parametrize("exited", [False, True], ids=["stop-with-open-launch", "stop-after-exit"])
def test_note_after_close_needs_go_and_uses_original_native_conversation(
    factory_home, factory_work_item_project, library_api, handoff_held, code, anton_installed, harness, flow_agent, exited,
):
    db_uri = factory_home.db_uri
    item_id, page = stopped_reader(factory_home, factory_work_item_project, harness, flow_agent, exited=exited)
    closed = library_api.post(f"/api/v1/factory/work-items/{item_id}/done", headers=WINDOW)
    assert closed.status_code == 200, closed.text
    assert closed.json()["closed"]
    before = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=item_id)
    listed = library_api.get(FACTORY_TRAY_NOTES_PATH, params={"page_id": page}).json()["writer"]
    assert listed["closed_item_reopen"]
    proposed_send = proposed(client=library_api, page=page, harness=harness)
    send_id = proposed_send["send_id"]
    assert proposed_send["reopen"]["off"] is None
    assert composer_send(client=library_api, send_id=send_id).status_code == 409
    assert len(launches(db_uri=db_uri)) == 1 and not code.turns
    go = give_go(client=library_api, db_uri=db_uri, ask_id=proposed_send["reopen"]["ask_id"])
    assert go.status_code == 200, go.text
    assert len(launches(db_uri=db_uri)) == 1 and not code.turns
    attempt = "ra_" + uuid4().hex
    accepted = composer_send(client=library_api, send_id=send_id, attempt_id=attempt)
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["delivered"] == ("queued" if harness == "anton" else "started")
    assert accepted.json()["session_id"] == WRITER
    assert composer_send(client=library_api, send_id=send_id, attempt_id=attempt).status_code == 200
    first, reopened = launches(db_uri=db_uri)
    assert reopened.work_item_id == first.work_item_id == item_id and reopened.data["reopen_send_id"] == send_id
    assert row_state(db_uri=db_uri) != "stopped"
    if harness == "anton":
        from cowork.factory.tray_anton import ready_conversation
        assert ready_conversation(db_uri=db_uri, owner=OWNER, send_id=send_id, attempt_id=attempt) == WRITER
    else:
        assert [turn[0] for turn in code.turns] == [WRITER]
    after = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=item_id)
    assert (after.state, after.outcome, after.finished_at) == ("done", before.outcome, before.finished_at)


def test_reopened_engine_runtime_resumes_the_writer_thread_and_can_use_its_library_tools(
    factory_home, factory_work_item_project, library_api, handoff_held, code, monkeypatch,
):
    from cowork import capability_tokens
    from cowork.factory.credentials import MCP_PATH, MCP_TOKEN_HEADER
    from cowork.factory.hooks import create_hook_app
    from fastapi.testclient import TestClient
    from tests.factory.test_factory_engine_mcp import LocalEngine, _manager, _read_bundle, _task
    from tests.support.coding.service_fakes import CREDS

    db_uri = factory_home.db_uri
    item_id, page = stopped_reader(factory_home, factory_work_item_project, "codex_engine", "pr_review")
    engine = LocalEngine()
    manager = _manager(store=factory_home, engine=engine)
    task = _task(session_id=WRITER, project_id=factory_work_item_project)
    with read_transaction(db_uri=db_uri) as db:
        graph = factory_launches.checked_skill_graph(
            work_kind="pr_review", flow_agent="pr_review", harness="codex_engine",
            layers=factory_launches.dependency_layers(session=db, project_id=factory_work_item_project),
        )
    skills = hosted_skill_runtime().resolve(WRITER, None, factory_graph=graph)
    task.skill_roots, task.resolved_skills = skills.roots, skills.items
    bundle = factory_home.home / "factory" / "sessions" / task.id / "tokens.json"

    with TestClient(create_hook_app(db_uri=db_uri), base_url="http://127.0.0.1", client=("127.0.0.1", 12345)) as mcp:
        def call(name, **arguments):
            reply = mcp.post(MCP_PATH, headers={MCP_TOKEN_HEADER: _read_bundle(bundle)["mcp"]}, json={
                "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments},
            }).json()["result"]
            assert not reply["isError"], reply["content"][0]["text"]
            return json.loads(reply["content"][0]["text"])

        try:
            first = manager.open_for_turn(task, CREDS)
            assert manager.open_for_turn(task, CREDS) is first
            original = _read_bundle(bundle)["mcp"]
            assert call("work_item_get", work_item_id=item_id)["id"] == item_id
            assert library_api.post(f"/api/v1/factory/work-items/{item_id}/done", headers=WINDOW).status_code == 200
            send = proposed(client=library_api, page=page, harness="codex_engine")
            assert give_go(client=library_api, db_uri=db_uri, ask_id=send["reopen"]["ask_id"]).status_code == 200
            assert composer_send(client=library_api, send_id=send["send_id"]).status_code == 200
            _, launch = launches(db_uri=db_uri)

            with monkeypatch.context() as live_terminal:
                live_terminal.setattr(manager, "terminal_is_running", lambda _: True)
                with pytest.raises(RuntimeError, match="running task terminal"):
                    manager.open_for_turn(task, CREDS)
            assert not first.is_closed
            assert manager.open(task, CREDS) is first  # Inspecting the task does not restart its runtime.

            current = manager.open_for_turn(task, CREDS)
            assert first.is_closed and current is not first
            assert engine.existing_ids == [None, first.session_id]
            assert manager.open_for_turn(task, CREDS) is current
            assert capability_tokens.lookup(token=original, db_uri=db_uri) is None
            scoped = capability_tokens.lookup(token=_read_bundle(bundle)["mcp"], db_uri=db_uri)
            assert scoped.scope.launch_seq == launch.seq
            assert call("work_item_get", work_item_id=item_id)["state"] == "done"
            revised = call("library_write", page_id=page, base_version=1, title="Clock", kind="findings",
                           markdown=FIRST + "\nThe passage was reviewed.")
            assert (revised["page_id"], revised["version"]) == (page, 2)
        finally:
            manager.close_all()


@pytest.mark.parametrize("item_state", ["in_progress", "dropped", "combined"])
def test_a_stopped_anton_writer_without_a_done_item_never_dispatches_chat(
    factory_home, factory_work_item_project, handoff_held, library_api, item_state,
):
    uri = factory_home.db_uri
    item_id, page = stopped_reader(factory_home, factory_work_item_project, "anton", "answer")
    with write_transaction(db_uri=uri) as db:
        db.get(FactoryWorkItemRow, item_id).state = item_state
    note = add_note(client=library_api, page_id=page)
    response = send(client=library_api, page_id=page, notes=[note])
    assert response.status_code == 200
    answer = response.json()
    assert not answer.get("anton_attempt_id") and not answer["parts"]
    if item_state == "in_progress":
        assert (answer["delivered"], answer["reason"]) == ("held", "stopped")
    else:
        assert (answer["delivered"], answer["reopen"]["off"]) == ("proposed", "work_item_closed")
        assert give_go(client=library_api, db_uri=uri, ask_id=answer["reopen"]["ask_id"]).status_code == 409
    assert row_state(db_uri=uri) == "stopped" and len(launches(db_uri=uri)) == 1


@pytest.mark.parametrize("when", ["proposal", "go", "launch"])
def test_unavailable_reader_checkout_keeps_the_notes_and_go_unused(
    factory_home, factory_work_item_project, handoff_held, library_api, tmp_path, when, anton_installed,
):
    uri = factory_home.db_uri
    item_id, page = stopped_reader(factory_home, factory_work_item_project, "anton", "answer")
    assert library_api.post(f"/api/v1/factory/work-items/{item_id}/done", headers=WINDOW).json()["closed"]
    folder = tmp_path / "project"
    folder.mkdir()
    now = datetime.now(UTC)
    with write_transaction(db_uri=uri) as db:
        db.add(FactoryWorktree(owner_user_id=OWNER, session_id=WRITER, work_item_id=item_id, position=0,
                               kind="project_folder", path=str(folder), removed_at=now if when == "proposal" else None,
                               created_at=now, prepared_at=now))
    answer = proposed(client=library_api, page=page, harness="anton")
    ask_id = answer["reopen"]["ask_id"]
    if when == "proposal":
        assert answer["reopen"]["off"] == "checkout_unavailable"
    else:
        assert answer["reopen"]["off"] is None
        if when == "launch":
            assert give_go(client=library_api, db_uri=uri, ask_id=ask_id).status_code == 200
        folder.rename(tmp_path / "moved-project")
        refused = (composer_send(client=library_api, send_id=answer["send_id"]) if when == "launch"
                   else give_go(client=library_api, db_uri=uri, ask_id=ask_id))
        assert (refused.status_code, refused.json()["detail"]) == (409, "checkout_unavailable")
    row, = library_api.get(FACTORY_TRAY_SENDS_PATH, params={"page_id": page}, headers=WINDOW).json()["sends"]
    assert row["state"] == "proposed" and row["reopen"]["off"] == "checkout_unavailable"
    with read_transaction(db_uri=uri) as db:
        assert db.get(AskRow, ask_id).go_used_at is None
    assert len(launches(db_uri=uri)) == 1
