"""An explicit private-chat handoff races a take-back, a new turn and a lost window."""
import asyncio
from datetime import UTC, datetime, timedelta
from importlib import import_module

import pytest
from starlette.responses import JSONResponse

from cowork import app_secret
from cowork.factory import tray
from cowork.factory.contract import (
    FACTORY_SIGNED_IN_HEADER, FACTORY_TRAY_ANTON_RESPONSE_PATH, FACTORY_TRAY_ATTEMPT_HEADER,
    FACTORY_TRAY_DELIVERY_PATH, FACTORY_TRAY_TAKE_BACK_PATH,
)
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import FactorySessionRow, LibraryTraySendRow
from cowork.factory.tray_checks import settle_due_sends
from cowork.factory.tray_joins import QUEUED_CHECK
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.streaming import TurnInProgress
from cowork.streaming.buffer import FileStreamBuffer
from cowork.streaming.registry import RunRegistry, TurnLifecycle, mark_question_saved
from tests._fakes import opens
from tests.factory.tray_setup import MAIN, OWNER, WINDOW, WRITER, add_note, launch, send, set_state, write, written


@pytest.fixture
def handoff(factory_home, factory_work_item_project, handoff_held, library_api):
    uri = factory_home.db_uri
    run_factory_migrations(db_uri=uri)
    page = write(db_uri=uri, project=factory_work_item_project)
    launch(db_uri=uri, project=factory_work_item_project, harness="anton")
    note = add_note(client=library_api, page_id=page.page_id)
    result = send(client=library_api, page_id=page.page_id, notes=[note])
    result.raise_for_status()
    answer = result.json()
    headers = {**WINDOW, FACTORY_TRAY_ATTEMPT_HEADER: answer["anton_attempt_id"]}
    body = {"input": "".join(part["text"] for part in answer["parts"]), "stream": True, "conversation": WRITER,
            "harness": "anton", "project_id": factory_work_item_project}
    return answer["send_id"], headers, body


def _stored(uri, send_id):
    with read_transaction(db_uri=uri) as db:
        return db.get(LibraryTraySendRow, send_id)


def test_admission_needs_the_signed_window_live_attempt_and_original_recipient(handoff, library_api, monkeypatch):
    send_id, headers, body = handoff

    async def unexpected(*args, **kwargs):
        pytest.fail("A declined handoff reached chat admission")

    monkeypatch.setattr(import_module("cowork.api.v1.endpoints.responses"), "_respond", unexpected)
    url = FACTORY_TRAY_ANTON_RESPONSE_PATH
    for missing, status in [(app_secret.WINDOW_PROOF_HEADER, 403), (FACTORY_SIGNED_IN_HEADER, 401)]:
        without = {key: value for key, value in headers.items() if key != missing}
        assert library_api.post(url, headers=without, json=body).status_code == status
    assert library_api.get(url, params={"send_id": send_id}, headers=headers).json() == {"ready": True}
    assert library_api.post(url, headers={**headers, FACTORY_TRAY_ATTEMPT_HEADER: "ra_" + "0" * 32},
                            json=body).status_code == 409
    for change in [{"input": body["input"] + " changed"}, {"conversation": "dfed0584-86c0-4598-8874-52a72915e20c"}]:
        assert library_api.post(url, json={**body, **change}, headers=headers).status_code == 409
    assert library_api.post(FACTORY_TRAY_TAKE_BACK_PATH.format(send_id=send_id), headers=WINDOW).is_success
    assert library_api.get(url, params={"send_id": send_id}, headers=headers).status_code == 409
    assert library_api.post(url, headers=headers, json=body).status_code == 409


def test_admission_wins_before_a_take_back_and_retry_after_a_busy_turn(handoff, library_api, factory_home, monkeypatch, tmp_path):
    send_id, headers, body = handoff
    uri = factory_home.db_uri
    started = []
    requests = []

    async def accept(_body, _request, _principal, *, tray_input=None, before_start=None):
        requests.append(tray_input)
        if tray_input is None:
            return JSONResponse({"normal_chat": True})
        with pytest.raises(tray.TrayError) as refused:
            tray.take_back_send(db_uri=uri, owner_user_id=OWNER, send_id=send_id)
        assert refused.value.code == "delivery_pending"
        assert tray_input.send_id == send_id and tray_input.attempt_id == headers[FACTORY_TRAY_ATTEMPT_HEADER]
        if len(requests) == 2:
            raise TurnInProgress(conversation_id=WRITER, turn_id=1)
        lifecycle = TurnLifecycle(tray_input=tray_input, before_start=before_start)
        finish = asyncio.Event()

        async def produce(buffer):
            started.append(lifecycle.tray_input)
            await mark_question_saved(lifecycle=lifecycle, conversation_id=WRITER)
            await finish.wait()
            await buffer.close("completed")

        run = await RunRegistry().start(
            conversation_id=WRITER, turn_id=1, open_buffer=opens(FileStreamBuffer(tmp_path / "accepted.jsonl")),
            produce=produce, lifecycle=lifecycle,
        )
        try:
            # The launcher's saved-question wait works while this admitted tray turn still answers.
            async with asyncio.timeout(5):
                assert await run.wait_for_saved_question()
            assert lifecycle.question_or_end.is_set() and run.is_running and started == [tray_input]
        finally:
            finish.set()
            await run.task
        return JSONResponse({"started": True})

    monkeypatch.setattr(import_module("cowork.api.v1.endpoints.responses"), "_respond", accept)
    # An ordinary user's message can quote their sent notes without becoming a tray submission.
    assert library_api.post("/api/v1/responses/", json=body, headers=WINDOW).json() == {"normal_chat": True}
    url = FACTORY_TRAY_ANTON_RESPONSE_PATH
    assert library_api.post(url, json=body, headers=headers).status_code == 409
    assert _stored(uri, send_id).state == "next_step"
    assert library_api.post(url, json=body, headers=headers).json() == {"started": True}
    assert library_api.post(url, json=body, headers=headers).status_code == 409
    assert len(started) == 1
    receipt = FACTORY_TRAY_DELIVERY_PATH.format(send_id=send_id)
    report = {**written(), "recipient_session_id": WRITER}
    library_api.post(receipt, headers=MAIN, json={**report, "anton_attempt_id": "ra_" + "0" * 32}).raise_for_status()
    assert _stored(uri, send_id).state == "sending"
    library_api.post(receipt, headers=MAIN, json={**report, "anton_attempt_id": headers[FACTORY_TRAY_ATTEMPT_HEADER]}).raise_for_status()
    assert _stored(uri, send_id).state == "typed"


def test_slow_chat_setup_cannot_start_a_turn_for_a_returned_attempt(handoff, factory_home, library_api, monkeypatch, tmp_path):
    send_id, headers, body = handoff
    uri = factory_home.db_uri

    async def delayed(_body, _request, _principal, *, tray_input, before_start):
        with write_transaction(db_uri=uri) as db:
            row = db.get(LibraryTraySendRow, send_id)
            row.updated_at -= tray.TRAY_SENDING_TIMEOUT + timedelta(seconds=1)
            db.add(row)
        tray.list_sends(db_uri=uri, owner_user_id=OWNER, page_id=None, open_only=True)
        async def produce(_buffer):
            pytest.fail("An expired claim started its producer")

        handle = await RunRegistry().start(
            conversation_id=WRITER, turn_id=0, open_buffer=opens(FileStreamBuffer(tmp_path / "turn.jsonl")),
            produce=produce, lifecycle=TurnLifecycle(tray_input=tray_input, before_start=before_start),
        )
        await handle.task

    monkeypatch.setattr(import_module("cowork.api.v1.endpoints.responses"), "_respond", delayed)
    assert library_api.post(FACTORY_TRAY_ANTON_RESPONSE_PATH, headers=headers, json=body).status_code == 409
    assert _stored(uri, send_id).state == "returned"


@pytest.mark.parametrize("legacy", [False, True])
def test_an_idle_handoff_recovers_after_the_send_reply_or_window_is_lost(handoff, factory_home, legacy):
    send_id, _, _ = handoff
    uri = factory_home.db_uri
    now = datetime.now(UTC)
    row = _stored(uri, send_id)
    assert row.check_due_at is not None
    if legacy:
        with write_transaction(db_uri=uri) as db:
            row = db.get(LibraryTraySendRow, send_id)
            row.check_due_at, row.release_attempt_id = None, None
            db.add(row)
    assert settle_due_sends(db_uri=uri, now=now + QUEUED_CHECK / 2) == 0
    assert settle_due_sends(db_uri=uri, now=now + QUEUED_CHECK + timedelta(seconds=1)) == 1
    row = _stored(uri, send_id)
    assert (row.state, row.reason) == ("needs_attention", "queued_too_long")


def test_a_live_turn_keeps_its_queue_and_a_human_question_holds_admission(handoff, library_api, factory_home):
    uri = factory_home.db_uri
    send_id, headers, body = handoff
    with write_transaction(db_uri=uri) as db:
        session = db.get(FactorySessionRow, WRITER)
        session.projection = {**session.projection, "state": "working", "turn_index": 1}
        db.add(session)
    assert settle_due_sends(db_uri=uri, now=datetime.now(UTC) + timedelta(hours=2)) == 0
    set_state(db_uri=uri, state="needs_you", blocking=True)
    url = FACTORY_TRAY_ANTON_RESPONSE_PATH
    assert library_api.get(url, params={"send_id": send_id}, headers=headers).json() == {"ready": False}
    assert library_api.post(url, json=body, headers=headers).status_code == 409
    assert _stored(uri, send_id).state == "next_step"


def test_stop_after_queue_but_before_private_chat_admission(handoff, factory_home, library_api, monkeypatch):
    send_id, headers, body = handoff
    set_state(db_uri=factory_home.db_uri, state="stopped")

    async def unexpected(*args, **kwargs):
        pytest.fail("A user-stopped agent must await approval before the private chat starts")

    monkeypatch.setattr(import_module("cowork.api.v1.endpoints.responses"), "_respond", unexpected)
    refused = library_api.post(FACTORY_TRAY_ANTON_RESPONSE_PATH, headers=headers, json=body)
    assert (refused.status_code, refused.json()["detail"]) == (409, "tray_handoff_changed")
    assert _stored(factory_home.db_uri, send_id).state == "next_step"
