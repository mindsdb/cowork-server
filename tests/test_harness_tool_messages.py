"""`tool_messages` is opt-in: only the cowork UI renders a tool's message to
the user. Channel bots and the non-streaming API get only the answer text."""
from __future__ import annotations

import asyncio
import inspect
from types import SimpleNamespace

import cowork.services.artifact_autopublish as autopublish
import cowork.services.task_objects as task_objects
from cowork.handlers.responses import ResponsesHandler
from cowork.harnesses.anton_harness import harness


class _FakeSession:
    async def turn_stream(self, user_input, *, turn_id=None):
        return
        yield  # noqa: marks this an async generator


def test_stream_response_forwards_the_flag_and_defaults_it_off(monkeypatch):
    monkeypatch.setattr(task_objects, "snapshot_artifact_state", lambda *_a, **_k: (set(), {}))
    monkeypatch.setattr(task_objects, "cards_for_slugs", lambda *_a, **_k: [])

    async def _no_autopublish(*_a, **_k):
        return set()

    monkeypatch.setattr(autopublish, "autopublish_project_artifacts", _no_autopublish)
    received = []

    async def _fake_build(self, conversation, **kwargs):
        received.append((kwargs["tool_messages"], kwargs["browser_step_lines"]))
        return harness.BuiltChatSession(session=_FakeSession(), turn_scratch_dir=None, seed_info=None, learns=True)

    monkeypatch.setattr(harness.AntonHarness, "_build_chat_session", _fake_build)
    conversation = SimpleNamespace(
        id="conv-1", project_id="proj-1", project=SimpleNamespace(path="/tmp", name="tmp")
    )

    async def _drain(**extra):
        return [
            event
            async for event in harness.AntonHarness().stream_response(
                conversation=conversation, input=[{"type": "text", "text": "hi"}], **extra,
            )
        ]

    asyncio.run(_drain())
    asyncio.run(_drain(tool_messages=True))
    asyncio.run(_drain(browser_step_lines=True))
    assert received == [(False, False), (True, False), (False, True)]


def test_only_the_ui_turn_opts_in():
    assert "tool_messages=True" in inspect.getsource(ResponsesHandler._run_turn)
    assert "tool_messages" not in inspect.getsource(ResponsesHandler.handle)


def test_the_session_builder_degrades_on_an_older_anton():
    source = inspect.getsource(harness.AntonHarness._build_turn_session)
    assert "**supported_kwargs(ChatSessionConfig, tool_messages=tool_messages)" in source


def test_the_session_builder_passes_the_inline_visuals_setting():
    """ENG-4904: the agent setting decides; an older anton drops the field."""
    from cowork.common.settings.user_settings import UserSettings

    source = inspect.getsource(harness.AntonHarness._build_turn_session)
    assert "**supported_kwargs(ChatSessionConfig, inline_visuals=user.inline_visuals is not False)" in source
    assert UserSettings.model_fields["inline_visuals"].default is True


def test_the_session_builder_passes_the_suggest_next_steps_setting():
    """ENG-5349: on by default in Cowork; an older anton drops the field."""
    from cowork.common.settings.user_settings import UserSettings

    source = inspect.getsource(harness.AntonHarness._build_turn_session)
    assert "**supported_kwargs(ChatSessionConfig, proactive_mode=user.proactive_mode is not False)" in source
    assert UserSettings.model_fields["proactive_mode"].default is True


def test_the_session_builder_tells_anton_where_the_person_is():
    """ENG-5349: read only with the setting on; an older anton drops the field."""
    source = inspect.getsource(harness.AntonHarness._build_turn_session)
    assert "if user.proactive_mode is not False:" in source
    assert "connectors_total=len(vault_connections), plan=await desktop_plan()" in source
    assert "**supported_kwargs(ChatSessionConfig, user_progress=progress or None)" in source


def test_browser_step_lines_come_from_the_request_and_reach_both_paths():
    from cowork.schemas.responses import ResponsesRequest
    from cowork.turnqueue import producer

    assert ResponsesRequest.model_fields["browser_step_lines"].default is False
    assert "self.browser_step_lines = request.browser_step_lines" in inspect.getsource(ResponsesHandler.handle)
    for path in (ResponsesHandler._run_turn, ResponsesHandler._run_remote_turn):
        assert "browser_step_lines=self.browser_step_lines" in inspect.getsource(path)
    assert '"browser_step_lines": browser_step_lines' in inspect.getsource(producer.stream_remote_replies)
    source = inspect.getsource(harness.AntonHarness._build_turn_session)
    assert "**supported_kwargs(ChatSessionConfig, browser_step_lines=browser_step_lines)" in source
