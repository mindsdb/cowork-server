"""The wrap-up turn on the production hook socket: a prompt of Stop's fixed text opens a turn with ``opened_by``
"wrap_up" only while desktop main holds or used the grant to type it."""

import sys
from uuid import uuid4

import pytest

from cowork.factory import events
from cowork.factory.contract import WRAP_UP_TEXT
from cowork.factory.event_stream import append_event
from tests.factory.test_claude_hook_integration import launch, payload, post, register, rows
from tests.factory.test_factory_hooks_transport import sidecar  # noqa: F401  (fixture)

pytestmark = pytest.mark.skipif(sys.platform not in {"darwin", "linux"}, reason="Unix desktop socket")


def _stop_event(home, session_id, data) -> None:
    kind = events.StopRequested if isinstance(data, events.StopRequestedData) else events.StopUpdated
    scope = dict(user_id="owner", project_id="project", work_item_id="item", session_id=session_id, harness="claude_code")
    append_event(db_uri=home.db_uri, event=kind(**scope, source="sidecar", data=data))


def _openers(home, session_id) -> list[str]:
    return [data["opened_by"] for kind, _, data in rows(home=home, session_id=session_id) if kind == "turn.started"]


async def test_the_typed_wrap_up_text_opens_a_wrap_up_turn(sidecar, factory_home):
    session_id = str(uuid4())
    launch(home=factory_home, session_id=session_id, mode="own_login")
    async with sidecar() as server:
        await register(server=server, session_id=session_id)
        await post(server=server, hook=payload("SessionStart", source="startup"))
        await post(server=server, hook=payload("UserPromptSubmit", prompt="Run sleep 30"))
        _stop_event(factory_home, session_id, events.StopRequestedData(attempt_id="wrap", how="wrap_up"))
        await post(server=server, hook=payload("Stop", last_assistant_message="done"))
        for outcome in ("claimed", "authorized", "dispatched"):
            _stop_event(factory_home, session_id, events.StopUpdatedData(attempt_id="wrap", outcome=outcome))
        await post(server=server, hook=payload("UserPromptSubmit", prompt=WRAP_UP_TEXT))
        assert _openers(factory_home, session_id) == ["user", "wrap_up"]


async def test_the_same_text_typed_with_no_wrap_up_opens_a_user_turn(sidecar, factory_home):
    session_id = str(uuid4())
    launch(home=factory_home, session_id=session_id, mode="own_login")
    async with sidecar() as server:
        await register(server=server, session_id=session_id)
        await post(server=server, hook=payload("SessionStart", source="startup"))
        await post(server=server, hook=payload("UserPromptSubmit", prompt=WRAP_UP_TEXT))
        assert _openers(factory_home, session_id) == ["user"]
