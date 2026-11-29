"""A request to open, go to or show a page goes to the agent.

Only the agent has the shared browser. A router answer to "open this page"
reads the page with a fetch the person never sees, or says it can't, so the
browser panel never opens. No code check settles a page request: Jev's route
question and the LLM gate's prompt each send it to the agent, and a router
answer that says it can't open a page is dropped.
"""

import pytest

from cowork.handlers.jev_route import JevRoute
from cowork.handlers.response_routing import DELEGATED_AGENTIC, DIRECT_CONTEXT
from tests.test_response_routing import _gate_spy, _jev_answers, _no_gate, _route_turn

PAGE_REQUESTS = [
    "Open https://checkip.amazonaws.com and tell me the IP address it shows.",
    "Open https://mindshub.ai and tell me what the page says",
    "Abre https://mindshub.ai y dime qué dice",
    "go to example.com",
    "Can you navigate to www.wikipedia.org?",
    "open localhost:3000",
    "show me this page",
    "Pull up the pricing page on stripe.com",
    "Visit news.ycombinator.com and list the top story",
    "Take me to the website for the Louisville Zoo",
    "Open the first link on that page",
    "Open a new tab",
]

# A scam text or a log line that quotes an address, or a page word in another
# sense, is no page request.
QUOTES_AN_ADDRESS = [
    "I got a text saying 'Your parcel is held, see https://parcel-help.example.top'. Is it a scam?",
    "My logs show GET https://api.example.com/v1/users returned 403. What does a 403 mean?",
    "I want to visit all the sites in Rome in two days. Which ones matter most?",
]


@pytest.mark.asyncio
@pytest.mark.parametrize("jev_error", [None, "http_403"], ids=["llm_gate", "jev_fallback"])
@pytest.mark.parametrize("prompt", PAGE_REQUESTS)
async def test_the_llm_gate_decides_a_page_request(monkeypatch, jev_error, prompt):
    """Where the LLM gate decides (on providers with no decision model, and
    when Jev refuses or fails without running out its time), no code check
    settles a page request before the gate's model: the model is asked, and
    its delegate call is the route."""
    seen = _gate_spy(monkeypatch, answer=None)
    jev = _jev_answers(error=jev_error) if jev_error else None
    decision = await _route_turn(prompt, jev=jev)
    assert seen == [[{"role": "user", "content": prompt}]]
    assert (decision.route, decision.reason) == (DELEGATED_AGENTIC, "router_declined_direct_response")


@pytest.mark.asyncio
@pytest.mark.parametrize("jev_error", [None, "http_403"], ids=["llm_gate", "jev_fallback"])
@pytest.mark.parametrize("prompt", QUOTES_AN_ADDRESS)
async def test_the_llm_gate_answers_a_chat_that_only_quotes_an_address(monkeypatch, jev_error, prompt):
    """The gate's model is asked, and its direct answer stands."""
    seen = _gate_spy(monkeypatch)
    jev = _jev_answers(error=jev_error) if jev_error else None
    decision = await _route_turn(prompt, jev=jev)
    assert seen == [[{"role": "user", "content": prompt}]]
    assert (decision.route, decision.reason, decision.text) == (DIRECT_CONTEXT, "router_direct_response", "Hello!")


def _jev_spy(*, route: JevRoute, asked: list[list[dict]]):
    """A Jev that answers ``route`` and records each history it is asked with."""

    async def ask(messages):
        asked.append(messages)
        return route

    return ask


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", PAGE_REQUESTS)
async def test_jev_decides_a_page_request(monkeypatch, prompt):
    """No code check runs before Jev: Jev is asked, and its answer is the
    route."""
    _no_gate(monkeypatch)
    asked: list[list[dict]] = []
    jev = _jev_spy(route=JevRoute(direct=False, p_direct=0.02, needs_search=False), asked=asked)
    decision = await _route_turn(prompt, jev=jev)
    assert asked
    assert (decision.route, decision.reason) == (DELEGATED_AGENTIC, "jev_needs_agent")


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", QUOTES_AN_ADDRESS)
async def test_jev_answers_a_chat_that_only_quotes_an_address(monkeypatch, prompt):
    _no_gate(monkeypatch)
    asked: list[list[dict]] = []
    jev = _jev_spy(route=JevRoute(direct=True, p_direct=0.97, needs_search=False), asked=asked)
    decision = await _route_turn(prompt, jev=jev)
    assert asked
    assert (decision.route, decision.reason) == (DIRECT_CONTEXT, "jev_direct")


@pytest.mark.asyncio
async def test_a_greeting_still_gets_a_direct_answer_on_jev(monkeypatch):
    _no_gate(monkeypatch)
    decision = await _route_turn("Hi", jev=_jev_answers(direct=True, p_direct=0.95, needs_search=False))
    assert (decision.route, decision.reason) == (DIRECT_CONTEXT, "jev_direct")


@pytest.mark.asyncio
async def test_a_greeting_still_gets_a_direct_answer_on_the_llm_gate(monkeypatch):
    seen = _gate_spy(monkeypatch)
    decision = await _route_turn("Hi")
    assert decision.reason == "router_direct_response" and seen


@pytest.mark.asyncio
async def test_a_change_word_keeps_its_own_reason_beside_a_page_request(monkeypatch):
    _no_gate(monkeypatch)
    decision = await _route_turn("Open example.com and submit the form")
    assert decision.reason == "write_or_approval_request"


def test_every_router_hands_page_requests_to_the_agent():
    """No code check names page requests, so each router's prompt sends them
    to the agent: Jev's route question on MindsHub, the LLM gate's prompt on
    other providers and on Jev's fallback, and the direct answer's prompt
    after Jev routes a turn direct. The direct answer can read the page with
    a fetch the person never sees. The LLM gate can answer from what it
    knows, or say it can't open the page. So each prompt names page requests
    as work for the agent. The next test reads the gate's sentence. The direct
    answer keeps page requests in its delegate list: on mindshub_air and
    sonnet, the list catches every page request, where a sentence of their own
    misses one on sonnet. On mindshub_air the list also sends fewer other
    questions to the agent."""
    from cowork.handlers import direct_answer, jev_route

    page = "any request to open, go to or show a web page or site"
    answer = " ".join(direct_answer._SYSTEM_PROMPT.split())
    needs_agent = jev_route.ROUTE_QUESTION["criteria"]["needs_agent"]
    assert page in answer
    assert page in needs_agent


def test_the_llm_gate_prompt_gives_page_requests_their_own_sentence():
    """The gate's prompt names page requests in a sentence of their own, with
    the reason and "in any language". Listed beside the change requests, the
    same words make a small gate model (mindshub_air) send how-to questions
    about tabs and links to the agent. Without the sentence,
    claude-haiku-4-5 answers "Open Gmail" and Korean or Chinese page requests
    itself."""
    from cowork.handlers import response_routing

    gate = " ".join(response_routing._SYSTEM_PROMPT.split())
    assert (
        "Only the full agent has the browser the user watches, so delegate any request, "
        "in any language, for you to open, go to or show a particular web page or site, "
        "or to open the browser."
    ) in gate
    assert (
        "Delegate any request to change, send, confirm or approve something, and any reply "
        "to a question asked earlier in this conversation."
    ) in gate
    assert "web page or site, and any reply" not in gate
