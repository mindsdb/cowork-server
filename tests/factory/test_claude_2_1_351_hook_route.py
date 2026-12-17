"""Claude Code 2.1.351's recording of two parallel Reads, the newer answered first, replayed over the sidecar's own
hook route and answered through the window's answer route.

``fixtures/claude_2_1_351/two_reads_newer_first.jsonl`` holds each hook's input as Claude Code sent it, in the format
``test_claude_2_1_337_recordings`` reads, and its README says how the probe recorded it. Claude Code fired both
PermissionRequest hooks before either answer. It ran the newer call as soon as that call's hook printed its allow,
while the older call's hook still held, and it ran the older call only when its own hook printed its allow, 27 seconds
later. The replay posts each recorded hook to the Unix listener in the recorded order and holds both PermissionRequest
calls open. It answers each ask from the window at the point in the recording where the probe answered, and writes the
transcript as Claude Code had written it at each hook. The listener stamps each hook with its own clock, so every transcript line after an answer
moves to just after that answer's ``sent_at``.
"""

import asyncio
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import NamedTuple

import httpx
import pytest
from sqlmodel import select

from cowork.factory.ask_records import HookMatch, OpenAsk
from cowork.factory.claude_permission_asks import id_digest
from cowork.factory.credentials import HOOKS_PATH
from cowork.factory.models import AskRow
from cowork.factory.write_path import read_transaction
from tests.factory.test_claude_2_1_337_recordings import SESSION, RecordedHook, Replay, _body, asks
from tests.factory.test_claude_2_1_351_recordings import FIXTURES
from tests.factory.test_factory_hooks_transport import BEARER, HASHES, WINDOW, _open_asks, sidecar  # noqa: F401

pytestmark = pytest.mark.skipif(sys.platform not in {"darwin", "linux"}, reason="Unix desktop socket")


class RouteReplay(Replay):
    """The recording's hooks posted to the sidecar's hook route, and its answers sent through the window's route."""

    def __init__(self, home, tmp_path: Path, run: str, server) -> None:
        super().__init__(home, tmp_path, run, folder=FIXTURES, version="2.1.351")
        self.server = server

    async def post(self, hook: RecordedHook) -> httpx.Response:
        """Post ``hook`` to the hook route with the transcript Claude Code had written when it fired the hook."""
        self._write_transcript(hook.t)
        return await self.server.hooks.post(HOOKS_PATH, json={**hook.body, "transcript_path": str(self.transcript)})

    async def answer(self, hook: RecordedHook, ask_id: str) -> None:
        """Answer the ask ``hook`` opened from the window, with the body that gives the decision its hook printed."""
        assert hook.decision is not None and hook.t_decided is not None
        response = await self.server.api.post(f"/api/v1/factory/asks/{ask_id}/answer", headers=WINDOW, json=_body(
            hook.body["tool_name"], hook.decision, hook.body["tool_input"]))
        assert response.status_code == 200, response.text
        sent_at = datetime.fromisoformat(response.json()["sent_at"])
        # The person answered now, so what Claude Code wrote after the recorded answer comes after this one.
        self.delays.append((hook.t_decided, sent_at - (self.start + timedelta(seconds=hook.t_decided))
                            + timedelta(milliseconds=5)))


class HookAskRow(NamedTuple):
    """One hook ask of the replayed agent, as its row stands."""

    ask_id: str
    state: str
    sent: bool
    #: The digest of the tool call whose report the sidecar bound to the ask (``HookMatch.reported_tool_id``).
    reported: str | None


def _rows(home) -> list[HookAskRow]:
    with read_transaction(db_uri=home.db_uri) as session:
        rows = session.exec(select(AskRow).where(AskRow.session_id == SESSION, AskRow.source == "hook")
                            .order_by(AskRow.opened_seq)).all()
        return [HookAskRow(row.ask_id, row.state, row.sent_at is not None,
                           HookMatch.model_validate(row.hook_match).reported_tool_id) for row in rows]


async def _open(server, count: int) -> list[OpenAsk]:
    return [OpenAsk.model_validate(ask) for ask in await _open_asks(server, count)]


async def _still_held(call: asyncio.Task) -> bool:
    """Whether the hook call stays unanswered for a moment longer."""
    done, _ = await asyncio.wait({call}, timeout=0.2)
    return not done


async def test_the_newer_of_two_parallel_reads_answered_first_gets_its_allow_and_its_own_report(
    sidecar, factory_home, tmp_path,
):
    async with sidecar() as server, asyncio.timeout(30):
        replay = RouteReplay(factory_home, tmp_path, "two_reads_newer_first", server)
        # Cowork's launch registers no PreToolUse hook, so the sidecar never receives one.
        posted = [hook for hook in replay.hooks if hook.event != "PreToolUse"]
        assert [hook.event for hook in posted] == [
            "SessionStart", "UserPromptSubmit", "PermissionRequest", "PermissionRequest", "Notification",
            "Notification", "PostToolUse", "PostToolUse", "Stop", "SessionEnd",
        ]
        started, prompted, older, newer, *notices, newer_report, older_report, stop, ended = posted
        assert [hook.body["tool_input"] for hook in (older, newer, newer_report, older_report)] == [
            {"file_path": "/probe/outside/alpha/SKILL.md"}, {"file_path": "/probe/outside/beta/SKILL.md"},
            {"file_path": "/probe/outside/beta/SKILL.md"}, {"file_path": "/probe/outside/alpha/SKILL.md"},
        ]
        # What the recording shows: both requests fired before either answer, and the newer call ran on its own allow
        # while the older one still waited for its hook.
        assert newer.t < newer.t_decided < newer_report.t < older.t_decided < older_report.t
        newer_call_id, older_call_id = (
            id_digest(report.body["tool_use_id"]) for report in (newer_report, older_report))

        registered = await server.api.put(f"/api/v1/factory/sessions/{SESSION}/tokens", headers=BEARER, json=HASHES)
        assert registered.status_code == 204, registered.text
        for hook in (started, prompted):
            assert (await replay.post(hook)).json() == {}
        async with asyncio.TaskGroup() as group:
            older_call = group.create_task(replay.post(older))
            older_ask, = await _open(server, 1)
            newer_call = group.create_task(replay.post(newer))
            newer_ask = next(ask for ask in await _open(server, 2) if ask.ask_id != older_ask.ask_id)
            for hook in notices:
                assert (await replay.post(hook)).json() == {}
            # Neither dialog holds the other in the Inbox.
            assert [(ask.ask_id, ask.queue_blocked, ask.queue_blocked_by) for ask in await _open(server, 2)] == [
                (older_ask.ask_id, False, None), (newer_ask.ask_id, False, None),
            ]

            # The window answers the newer ask first, and only its hook call returns, with the allow its hook printed.
            await replay.answer(newer, newer_ask.ask_id)
            allowed = (await newer_call).json()["hookSpecificOutput"]
            assert (allowed["hookEventName"], allowed["decision"]) == ("PermissionRequest", newer.decision)
            assert await _still_held(older_call)

            # Claude Code ran the newer call at once. Its report binds the newer ask, and the older ask keeps none.
            assert (await replay.post(newer_report)).json() == {}
            assert _rows(factory_home) == [
                HookAskRow(older_ask.ask_id, "open", sent=False, reported=None),
                # Claude Code writes the call's result after its PostToolUse returns, so the ask waits for a later hook.
                HookAskRow(newer_ask.ask_id, "open", sent=True, reported=newer_call_id),
            ]
            assert await _still_held(older_call)
            assert [(ask.ask_id, ask.queue_blocked) for ask in await _open(server, 2)] == [
                (older_ask.ask_id, False), (newer_ask.ask_id, False),
            ]

            # The window answers the older ask, and its hook call returns its own allow.
            await replay.answer(older, older_ask.ask_id)
            allowed = (await older_call).json()["hookSpecificOutput"]
            assert (allowed["hookEventName"], allowed["decision"]) == ("PermissionRequest", older.decision)

        # The older call's report binds the older ask. The transcript now holds the newer call's result, which
        # settles the newer ask as the Inbox's answer.
        assert (await replay.post(older_report)).json() == {}
        assert _rows(factory_home) == [
            HookAskRow(older_ask.ask_id, "open", sent=True, reported=older_call_id),
            HookAskRow(newer_ask.ask_id, "answered", sent=True, reported=newer_call_id),
        ]
        # The turn's end reads the older call's result.
        assert (await replay.post(stop)).json() == {}
        assert await _open_asks(server, 0) == []
        assert (await replay.post(ended)).json() == {}

    assert [(ask.ask_id, ask.state, ask.answered_in, ask.decision, ask.answered_at == ask.sent_at)
            for ask in asks(factory_home)] == [
        (older_ask.ask_id, "answered", "inbox", "allow_once", True),
        (newer_ask.ask_id, "answered", "inbox", "allow_once", True),
    ]
