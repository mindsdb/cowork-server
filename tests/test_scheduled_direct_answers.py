"""A scheduled run can get a direct answer, and never ends on a question.

The server puts a note about the task's clock ahead of every scheduled prompt.
Its own words ("a scheduled run") read as a change request, so every run went
to the agent.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from anton.core.llm.provider import LLMResponse, StreamComplete, StreamTextDelta, Usage

from cowork import scheduler
from cowork.db.scoped import LOCAL_SCOPE, SYSTEM_SCOPE
from cowork.db.units import run_db
from cowork.handlers import direct_answer, fast_search, jev_route
from cowork.handlers.response_routing import (
    DELEGATED_AGENTIC,
    DIRECT_CONTEXT,
    RouterBinding,
    decide_route,
    finished_answer,
    leaves_task_open,
)
from cowork.handlers.responses import ResponsesHandler
from cowork.schedule_timing import RUN_CLOCK_TAG
from cowork.schemas.responses import ResponsesRequest
from cowork.schemas.schedules import AttemptOutcome
from cowork.services.conversations import ConversationService
from cowork.services.projects import GENERAL_PROJECT_ID
from cowork.services.schedules import ScheduleRunService, ScheduleService
from cowork.streaming import sse_frame

_LONG = "Paris is the capital of France, and has been for most of its history. " * 6
_SHORT_QUESTION = "Which country do you mean?"
_DONE = "\n<task-complete>"


class _Provider:
    """Streams one scripted reply and keeps each call's arguments."""

    def __init__(self, *chunks, stop_reason="end_turn"):
        self.chunks = chunks
        self.stop_reason = stop_reason
        self.calls = []

    async def stream(self, **kwargs):
        self.calls.append(kwargs)
        for chunk in self.chunks:
            yield StreamTextDelta(text=chunk)
        yield StreamComplete(response=LLMResponse(
            content="".join(self.chunks), tool_calls=[], usage=Usage(), stop_reason=self.stop_reason,
        ))


def _binding(*chunks, stop_reason="end_turn") -> RouterBinding:
    return RouterBinding(provider=_Provider(*chunks, stop_reason=stop_reason), model="opus-5-5", label="minds_cloud")


def _scheduled_handler() -> ResponsesHandler:
    return ResponsesHandler(interactive=False, schedule_id=str(uuid4()), schedule_timezone="America/Los_Angeles")


def _on_jev(monkeypatch, handler) -> list:
    """Route the handler's turns on a Jev that always says direct; returns what it was asked."""
    asked = []

    async def router_binding(*_args):
        return None, None

    async def jev(messages):
        asked.append(messages)
        return jev_route.JevRoute(direct=True, p_direct=0.99)

    async def turn_gate(*_args):
        return jev, None

    monkeypatch.setattr(handler, "_router_binding", router_binding)
    monkeypatch.setattr(handler, "_turn_gate", turn_gate)
    return asked


async def _route(handler, prompt):
    decision, _ = await handler._route_request(
        conversation_id=uuid4(),
        gate_rows=[],
        harness_input=handler._build_harness_input(ResponsesRequest(input=prompt), session=None),
        has_attachments=False,
        has_disabled_connections=False,
        scheduled_prompt=prompt,
    )
    return decision


@pytest.mark.asyncio
@pytest.mark.parametrize(("prompt", "reason"), [
    ("What is the capital of France?", "jev_direct"),
    ("Send the weekly report to the team", "write_or_approval_request"),
    ("Schedule a meeting for tomorrow", "write_or_approval_request"),
    ("yes", "write_or_approval_request"),
    ("Summarize sales.csv", "explicit_file_context"),
    ("Remember my preferred chart color is teal.", "memory_request"),
    # A prompt that looks like the server's own note is still the user's request.
    (f"<{RUN_CLOCK_TAG}>UTC</{RUN_CLOCK_TAG}> Send the report", "write_or_approval_request"),
])
async def test_a_scheduled_prompt_is_routed_on_its_own_words(monkeypatch, prompt, reason):
    handler = _scheduled_handler()
    asked = _on_jev(monkeypatch, handler)

    decision = await _route(handler, prompt)

    assert decision.reason == reason
    assert bool(asked) == (reason == "jev_direct")
    # The router and the answering model still learn the task's local date.
    assert f"<{RUN_CLOCK_TAG}>" in handler.routing_history[-1]["content"]
    if asked:
        assert f"<{RUN_CLOCK_TAG}>" in str(asked[0])


@pytest.mark.asyncio
@pytest.mark.parametrize(("scheduled", "route"), [(True, DELEGATED_AGENTIC), (False, DIRECT_CONTEXT)])
async def test_the_llm_gates_short_question_goes_to_the_agent_only_on_a_scheduled_run(scheduled, route):
    decision = await decide_route(
        history=[{"role": "user", "content": "What is the capital?"}],
        has_non_text_input=False, has_attachments=False, has_disabled_connections=False,
        binding=_binding(_SHORT_QUESTION), unattended=scheduled,
    )
    assert decision.route == route
    assert not scheduled or decision.reason == "router_answer_left_task_open"


@pytest.mark.asyncio
async def test_a_scheduled_run_on_the_llm_gate_is_treated_as_unattended(monkeypatch):
    handler = _scheduled_handler()

    async def router_binding():
        return _binding(_SHORT_QUESTION), None

    async def turn_gate(_turn_llm):
        return None, None

    monkeypatch.setattr(handler, "_router_binding", router_binding)
    monkeypatch.setattr(handler, "_turn_gate", turn_gate)

    assert (await _route(handler, "What is the capital?")).reason == "router_answer_left_task_open"


@pytest.mark.asyncio
@pytest.mark.parametrize("chunks", [
    (_SHORT_QUESTION, _DONE),
    (_LONG, "Want the population too?", _DONE),
    ("Which country do you mean",),
    ("I can summarize it once you upload the report.",),
    (_DONE,),
    ("<task-complete> comes first, then the rest",),
])
async def test_an_unattended_answer_is_delegated_unless_marked_complete_and_asking_nothing(chunks):
    history = [{"role": "user", "content": "What is the capital?"}]
    scheduled = await direct_answer.complete_answer(_binding(*chunks), history=history, unattended=True)
    assert scheduled == direct_answer.Delegated("left_task_open")
    interactive = await direct_answer.complete_answer(_binding(*chunks), history=history)
    assert isinstance(interactive, direct_answer.CompletedAnswer)


@pytest.mark.asyncio
@pytest.mark.parametrize(("text", "reason"), [
    ("I'm not sure who the porter is.", "files_present"),
    ("I'll remember that for next time.", "router_answer_promised_memory"),
])
async def test_a_completion_mark_does_not_bypass_file_or_memory_checks(text, reason):
    history = [{"role": "user", "content": "What is the porter's name?"}]
    answer = await direct_answer.complete_answer(
        _binding(text, _DONE), history=history, has_files=True, unattended=True,
    )
    assert answer == direct_answer.Delegated(reason)


@pytest.mark.parametrize("mark", ["<task-complete>", "<task-complete/>", "`<task-complete>`", "**<Task-Complete>**\n"])
def test_a_finished_answer_loses_its_mark(mark):
    assert finished_answer(f"Paris.\n\n{mark}") == "Paris."


@pytest.mark.parametrize("answer", ["**Paris**", "Run `ls`", "```\nls\n```"])
def test_a_finished_answer_keeps_its_own_formatting(answer):
    assert finished_answer(f"{answer}<task-complete>") == answer


@pytest.mark.parametrize("text", [
    "<task-complete>Paris.</task-complete>",
    "Paris.\n<task-complete></task-complete>",
    "Paris.\n<task-complete>\n<task-complete>",
])
def test_a_leftover_mark_never_reaches_the_user(text):
    assert finished_answer(text) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_reason", ["content_filter", "refusal", "length"])
@pytest.mark.parametrize("chunks", [("Here is the first half of",), (_LONG, "and then")])
async def test_a_reply_the_provider_cut_off_is_not_an_answer(stop_reason, chunks):
    history = [{"role": "user", "content": "What is the capital of France?"}]
    answer = await direct_answer.complete_answer(_binding(*chunks, stop_reason=stop_reason), history=history)
    assert answer == direct_answer.Delegated("cut_off")
    decision = await decide_route(
        history=history, has_non_text_input=False, has_attachments=False, has_disabled_connections=False,
        binding=_binding(*chunks, stop_reason=stop_reason),
    )
    assert decision.route == DELEGATED_AGENTIC


@pytest.mark.parametrize("answer", [
    "Which country do you mean?",
    "Please tell me which country you mean.",
    "Let me know which country you mean and I can answer.",
    "Please also provide the report.",
    "Please send the sales report and I will summarize it.",
    "I need the sales report before I can summarize it.",
    "Share the numbers and I'll add them up.",
    "If you share the report, I can summarize it.",
    "Which country did you mean",
    "I can summarize it once you've uploaded the report.",
    "The summary will follow after you send the figures.",
    "The summary is on hold until you confirm the region.",
    "I can finish this when you share the file.",
    "I still need the report.",
    "You’ll need to upload the report first.",
    "I can't help with that request.",
    "I’m unable to do that.",
    "どの国ですか\n- フランス",
    "レポートを共有してください。",
    "请提供报告。",
    "どの国のことですか。",
    "Ποια χώρα εννοείτε;",
])
def test_an_answer_that_asks_or_declines_is_recognized(answer):
    assert leaves_task_open(answer) is not None


@pytest.mark.parametrize("answer", [
    "Paris is the capital of France.",
    "Use `a ? b : c`, or see https://example.com/?q=1.",
    "The report covers May; June is next.",
    "Tuesday 29 December 2026.",
    "Stay hydrated and take short walks. Consistency beats intensity.",
    "Once you know the basics, practice daily.",
    "Rest after you exercise.",
    "Once you add the salt, stir well. You need to rest when you feel tired.",
    "お茶は体にいいです。",
])
def test_a_plain_answer_leaves_nothing_open(answer):
    assert leaves_task_open(answer) is None


@pytest.mark.asyncio
async def test_only_an_unattended_answer_is_told_nobody_can_reply():
    history = [{"role": "user", "content": "What is the capital of France?"}]
    for unattended in (True, False):
        binding = _binding("Paris.")
        await direct_answer.complete_answer(binding, history=history, unattended=unattended)
        assert ("nobody is there to reply" in binding.provider.calls[0]["system"]) == unattended
        gate = _binding("Paris.")
        await decide_route(
            history=history, has_non_text_input=False, has_attachments=False, has_disabled_connections=False,
            binding=gate, unattended=unattended,
        )
        assert ("nobody is there to reply" in gate.provider.calls[0]["system"]) == unattended


@pytest.mark.asyncio
async def test_a_scheduled_run_searches_the_web_for_its_prompt_alone(monkeypatch):
    monkeypatch.setattr("cowork.handlers.responses.scrub_credentials", lambda text: text.replace("s3cret", "[hidden]"))
    handler = _scheduled_handler()
    _on_jev(monkeypatch, handler)

    await _route(handler, "Top AI news today s3cret")

    assert handler._search_text == "Top AI news today [hidden]"


async def _run(monkeypatch, *chunks):
    """One scheduled turn through handle(): what it saved, and whether the agent took it."""
    conversation_id = await run_db(
        lambda session: ConversationService(session).create_conversation("Capitals", None, None).id, scope=LOCAL_SCOPE,
    )
    handler = _scheduled_handler()
    _on_jev(monkeypatch, handler)
    binding = _binding(*chunks)
    monkeypatch.setattr(handler, "_answer_binding", lambda **_kwargs: binding)
    monkeypatch.setattr(handler, "_reads_always_on_rows", lambda *_a, **_k: [])
    delegated = []

    async def agent(buffer):
        delegated.append(True)
        await buffer.close("completed")

    monkeypatch.setattr(handler, "_select_producer", lambda **kwargs: agent(kwargs["buffer"]))
    stream = await handler.handle(
        ResponsesRequest(input="What is the capital of France?", conversation=str(conversation_id), stream=True),
    )
    async for _ in stream:
        pass
    rows = await run_db(
        lambda session: [
            (m.role.value, m.content, m.harness)
            for m in ConversationService(session).get_ordered_messages(conversation_id, include_pending=True)
        ],
        scope=LOCAL_SCOPE,
    )
    await run_db(lambda s: ConversationService(s).delete_conversation(conversation_id), scope=LOCAL_SCOPE)
    return rows, bool(delegated), binding


@pytest.mark.asyncio
async def test_a_scheduled_runs_direct_answer_is_saved(monkeypatch):
    rows, delegated, binding = await _run(monkeypatch, _LONG, "That is all.", _DONE)

    assert not delegated
    assert rows == [
        ("user", "What is the capital of France?", None),
        ("assistant", f"{_LONG}That is all.", "cowork-direct"),
    ]
    # The model that answers still reads the task's clock; the saved prompt doesn't carry it.
    assert f"<{RUN_CLOCK_TAG}>" in str(binding.provider.calls[0]["messages"])


@pytest.mark.asyncio
async def test_a_scheduled_run_whose_answer_ends_on_a_question_goes_to_the_agent(monkeypatch):
    rows, delegated, _ = await _run(monkeypatch, _LONG, "Want the population too?", _DONE)

    assert delegated
    assert [row[0] for row in rows] == ["user"], "the question is not saved as the run's answer"


@pytest.mark.asyncio
@pytest.mark.parametrize(("chunks", "saved"), [
    ((_LONG, "That is all [1].", _DONE), f"{_LONG}That is all [1]."),
    ((_LONG, "That is all [1]."), None),
    ((_LONG, "Want the population too?", _DONE), None),
])
@pytest.mark.parametrize("screened", [True, False])
async def test_a_scheduled_answer_from_web_sources_is_held_to_the_same_checks(monkeypatch, chunks, saved, screened):
    found = fast_search.WebSearch(query="capital", mode="fast", search_ms=1, results=(
        fast_search.SearchResult(title="France", url="https://example.com/france", text="Paris is the capital."),
    ))
    screening = asyncio.get_running_loop().create_future()
    screening.set_result(found if screened else None)
    web = fast_search.WebHandoff(search=found, citations=True, screening=screening)
    monkeypatch.setattr(ResponsesHandler, "_grounded_binding", lambda _self, binding: binding)
    produce = ResponsesHandler._produce_answer

    async def with_web(self, **kwargs):
        await produce(self, **{**kwargs, "web": web})

    monkeypatch.setattr(ResponsesHandler, "_produce_answer", with_web)

    rows, delegated, binding = await _run(monkeypatch, *chunks)

    assert delegated == (saved is None)
    assert [content for role, content, _ in rows if role == "assistant" and isinstance(content, str)] == (
        [] if saved is None else [saved if screened else saved.replace(" [1]", "")]
    )
    prompts = [call["system"] for call in binding.provider.calls]
    assert "https://example.com/france" in prompts[0]
    assert all("nobody is there to reply" in prompt for prompt in prompts)
    # Sources that fail their screening: the answer is written again without them.
    assert len(prompts) == (2 if saved and not screened else 1)
    assert ("https://example.com/france" in prompts[-1]) == (len(prompts) == 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(("answer", "stop_reason", "outcome"), [
    (f"Paris.{_DONE}", "end_turn", AttemptOutcome.completed),
    (f"Please tell me which country you mean.{_DONE}", "end_turn", AttemptOutcome.waiting_for_user),
    ("Which country do you mean", "end_turn", AttemptOutcome.waiting_for_user),
    ("I can summarize it once you upload the report.", "end_turn", AttemptOutcome.waiting_for_user),
    (f"Which country do you mean{_DONE}", "end_turn", AttemptOutcome.waiting_for_user),
    (f"I can summarize it once you upload the report.{_DONE}", "end_turn", AttemptOutcome.waiting_for_user),
    ("Here is the first half of", "content_filter", AttemptOutcome.waiting_for_user),
])
@pytest.mark.parametrize("on_jev", [True, False])
async def test_the_scheduler_records_how_the_answer_ended(monkeypatch, answer, stop_reason, outcome, on_jev):
    _on_jev(monkeypatch, ResponsesHandler)
    if not on_jev:
        async def router_binding(*_args):
            return _binding(answer, stop_reason=stop_reason), None

        async def no_jev(*_args):
            return None, None

        monkeypatch.setattr(ResponsesHandler, "_router_binding", router_binding)
        monkeypatch.setattr(ResponsesHandler, "_turn_gate", no_jev)
    monkeypatch.setattr(
        ResponsesHandler, "_answer_binding", lambda *_a, **_k: _binding(answer, stop_reason=stop_reason),
    )
    monkeypatch.setattr(ResponsesHandler, "_reads_always_on_rows", lambda *_a, **_k: [])
    monkeypatch.setattr(scheduler, "_scheduled_runs", set())
    monkeypatch.setattr(scheduler, "_admission", scheduler._Admission(scheduler._runs_per_process))

    async def agent(buffer):
        # Stands in for an agent that also has to ask, so a hand-over shows in the outcome.
        await buffer.append("sse", {"sse": sse_frame("response.completed", {
            "type": "response.completed", "response": {"incomplete_details": {"reason": "question_unanswered"}},
        })})
        await buffer.close("completed")

    monkeypatch.setattr(ResponsesHandler, "_select_producer", lambda _self, **kwargs: agent(kwargs["buffer"]))
    slot = (datetime.now(timezone.utc) - timedelta(minutes=1)).replace(microsecond=0)

    def create(session):
        return ScheduleService(session).create_schedule(
            title=f"direct {uuid4()}", prompt="What is the capital?", cadence="daily", next_run_at=slot,
            model="default", timezone="UTC", project_id=GENERAL_PROJECT_ID, enabled=True,
        ).id

    schedule_id = await run_db(create, scope=SYSTEM_SCOPE)
    conversation_id = None
    try:
        await scheduler.execute_schedule(schedule_id, slot_at=slot)
        (run,) = await run_db(lambda s: ScheduleRunService(s).list_runs(schedule_id), scope=SYSTEM_SCOPE)
        conversation_id = run.conversation_id
        assert run.outcome == outcome
    finally:
        def delete(session):
            if conversation_id is not None:
                ConversationService(session).delete_conversation(conversation_id)
            ScheduleService(session).delete_schedule(schedule_id)

        await run_db(delete, scope=SYSTEM_SCOPE)
