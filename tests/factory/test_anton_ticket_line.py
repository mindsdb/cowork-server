"""Anton Plan resumes its original private chat exactly once after signing the ticket draft."""

from unittest.mock import AsyncMock, Mock
from uuid import UUID, uuid4

from sqlmodel import Session

from cowork.db.session import get_engine
from cowork.factory import handoff_answers, launch_routes
from cowork.factory.anton_ticket_line import send_anton_ticket_lines
from cowork.factory.contract import GO_CHECK_PATH
from cowork.factory.models import AskRow
from cowork.factory.work_items import get_work_item
from cowork.factory.write_path import write_transaction
from cowork.handlers.responses import ResponsesHandler
from cowork.models.message import Message
from cowork.schemas.responses import Role
from tests.factory.test_anton_launch import _go, _opening, api, app_store, body, starts  # noqa: F401
from tests.factory.test_engine_launch import _prepare
from tests.factory.test_handoff_answers import _answer, _submit_draft
from tests.factory.test_launch_go import DESKTOP, OWNER


async def test_sign_off_resumes_the_original_anton_plan_and_a_restart_recognizes_the_saved_question(
    api, app_store, body, starts, factory_home, monkeypatch,
):
    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    uri = factory_home.db_uri
    session_id = str(uuid4())
    monkeypatch.setattr(launch_routes, "start_anton_turn", AsyncMock())
    # Connection availability has its own hand-off tests. This fixture supplies a Plan that can offer a ticket.
    monkeypatch.setattr(handoff_answers, "_offers_ticket", lambda **_: True)
    received = []

    async def handle(handler, request):
        assert handler.adopt_missing_conversation is False and handler.interactive
        assert request.conversation == session_id and request.harness == "anton"
        await handler.before_start()
        with Session(get_engine(uri)) as db:
            db.add(Message(conversation_id=UUID(session_id), content=request.input, role=Role.user))
            db.commit()
        received.append(request.input)
        handler.last_run_handle = Mock(wait_for_saved_question=AsyncMock(return_value=True))

    monkeypatch.setattr(ResponsesHandler, "handle", handle)
    async with api as client:
        receipt = await _opening(client, body, starts)
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        response = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt, session_id))
        assert response.status_code == 200, response.text
        item = get_work_item(db_uri=uri, owner_user_id=OWNER, work_item_id=receipt["id"])
        gate = _submit_draft(db_uri=uri, item=item, sid=session_id, draft="Title\n\nScope and checks.")
        await send_anton_ticket_lines(db_uri=uri, owner=OWNER)
        assert received == []
        signed = await _answer(client, gate, "sign_off")
        assert signed.status_code == 200, signed.text
        assert len(received) == 1 and "linear_issue_create" in received[0]
        await send_anton_ticket_lines(db_uri=uri, owner=OWNER, ask_id=gate.ask_id)
        # The app exited after the chat saved the message but before its handler recorded the receipt.
        with write_transaction(db_uri=uri) as db:
            row = db.get(AskRow, gate.ask_id)
            assert row.go_used_at is not None
            row.go_used_at = None
            db.add(row)
        await send_anton_ticket_lines(db_uri=uri, owner=OWNER)
        assert len(received) == 1
