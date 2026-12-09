"""POST /api/v1/responses/answer hands each accepted answer to the answer
hooks (turn_observers.register_answer_hook).

- ``X-Cowork-Answer-Source: inbox`` records the Inbox; anything else, or no
  header, records the agent's tab.
- The note carries the typed text's length, never the text, and the values
  as sent. Nothing the route logs carries the text either.
- Only an accepted answer is noted, once.
- A second answer after anton closed the question gets 409, not 404.
"""
from __future__ import annotations

import asyncio
import logging

import pytest
from fastapi.testclient import TestClient

from anton.core.interaction.elicit import AskOption, AskRequest
from cowork.common.settings.app_settings import get_app_settings
from cowork.server import create_app
from cowork.streaming.answers import broker
from cowork.streaming.registry import RunHandle, registry
from cowork.streaming.turn_observers import ANSWER_SOURCE_HEADER, AnswerNote, register_answer_hook

from _turn_hooks import isolated_hooks

CID = "conv-answer-source"
QID = "ask:1"

# What a person might type into the free-form box: the text the note and
# the logs must never hold.
_TYPED = "Use the replica at db-7.internal, password is hunter2"

_REQUEST = AskRequest(
    prompt="Which database?",
    options=(AskOption(value="pg", label="postgres"), AskOption(value="my", label="mysql")),
    select="many",
)


@pytest.fixture(autouse=True)
def _clean_globals():
    with isolated_hooks():
        yield
    broker.reset()
    registry.reset()
    get_app_settings.cache_clear()


@pytest.fixture()
async def run():
    """An in-flight run for CID with one open question."""

    async def _forever():
        await asyncio.sleep(3600)

    handle = RunHandle(conversation_id=CID, turn_id=1, buffer=None, task=asyncio.create_task(_forever()))
    registry._by_cid[CID] = handle
    broker.open(CID, QID, _REQUEST, timeout_s=300)
    yield handle
    handle.task.cancel()


@pytest.fixture()
def notes() -> list[AnswerNote]:
    seen: list[AnswerNote] = []
    register_answer_hook(hook=seen.append)
    return seen


@pytest.fixture()
def client():
    return TestClient(create_app())


def _post(client, *, headers: dict | None = None, **body):
    return client.post(
        "/api/v1/responses/answer",
        json={"conversation_id": CID, "question_id": QID, **body},
        headers=headers or {},
    )


async def test_an_answer_from_the_inbox_is_noted_as_the_inbox(client, run, notes):
    resp = _post(client, values=["pg"], headers={ANSWER_SOURCE_HEADER: "inbox"})
    assert resp.status_code == 200, resp.text
    assert notes == [AnswerNote(
        conversation_id=CID, question_id=QID, answered_in="inbox", answer_chars=None, values=["pg"],
    )]


@pytest.mark.parametrize("headers", [{}, {ANSWER_SOURCE_HEADER: "tab"}, {ANSWER_SOURCE_HEADER: "elsewhere"}])
async def test_an_answer_from_anywhere_else_is_noted_as_the_tab(client, run, notes, headers):
    assert _post(client, values=["pg", "my"], headers=headers).status_code == 200
    ((note),) = notes
    assert (note.answered_in, note.values) == ("tab", ["pg", "my"])


async def test_a_typed_answer_is_noted_by_its_length_only(client, run, notes, caplog):
    with caplog.at_level(logging.DEBUG):
        resp = _post(client, values=["pg"], text=f"  {_TYPED}  ", headers={ANSWER_SOURCE_HEADER: "inbox"})
    assert resp.status_code == 200, resp.text

    ((note),) = notes
    assert note.answer_chars == len(_TYPED)
    assert _TYPED not in note.model_dump_json()
    assert "hunter2" not in note.model_dump_json()
    assert not [record for record in caplog.records if "hunter2" in record.getMessage()]


async def test_a_skip_is_noted_with_no_values_and_no_text(client, run, notes):
    assert _post(client, skipped=True).status_code == 200
    ((note),) = notes
    assert (note.values, note.answer_chars) == ([], None)


async def test_only_the_accepted_answer_is_noted_once(client, run, notes):
    assert _post(client, values=["sqlite"]).status_code == 400  # never offered
    assert _post(client, values=["pg"]).status_code == 200
    assert _post(client, values=["my"]).status_code == 409
    assert len(notes) == 1 and notes[0].values == ["pg"]


async def test_no_note_for_a_question_that_does_not_exist(client, run, notes):
    resp = client.post(
        "/api/v1/responses/answer",
        json={"conversation_id": CID, "question_id": "ask:nope", "values": ["pg"]},
    )
    assert resp.status_code == 404
    assert notes == []


async def test_a_failing_hook_leaves_the_answer_accepted(client, run):
    def broken(note: AnswerNote) -> None:
        raise RuntimeError("hook down")

    register_answer_hook(hook=broken)
    resp = _post(client, values=["pg"])
    assert resp.status_code == 200
    assert resp.json() == {"accepted": True}


async def test_a_second_answer_after_the_question_closed_is_409(client, run):
    assert _post(client, values=["pg"]).status_code == 200
    broker.close(CID, QID)  # anton's elicit() closes the question once it has the answer

    second = _post(client, values=["my"])
    assert second.status_code == 409
    assert second.json() == {"accepted": False, "status": "already_answered"}
