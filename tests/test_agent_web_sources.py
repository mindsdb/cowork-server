"""The agent's own web search results under its steps (ENG-6076, contract 5b):
anton's ``StreamWebSources`` in process, a pod's ``web_sources`` step line on
the remote path, and the ``response.web_sources`` updates they become."""
from __future__ import annotations

import inspect
import json
from dataclasses import dataclass, field

import pytest

from anton.core.llm.provider import StreamTextDelta
from cowork.handlers import fast_search
from cowork.harnesses.anton_harness import web_sources
from cowork.harnesses.anton_harness.stream_formatter import format_responses_stream
from cowork.harnesses.anton_harness.web_sources import TurnSources, WebSourcesStep
from cowork.turnqueue.producer import step_stream_events


@dataclass(frozen=True)
class FakeStreamWebSources:
    """The shape anton's StreamWebSources has (contract 5a)."""

    tool_use_id: str | None
    query: str | None
    sources: list = field(default_factory=list)
    cited_urls: list = field(default_factory=list)


@pytest.fixture
def anton_event(monkeypatch):
    """Stands in for an anton that has the event."""
    monkeypatch.setattr(web_sources, "WEB_SOURCE_EVENTS", (WebSourcesStep, FakeStreamWebSources))
    return FakeStreamWebSources


@pytest.fixture(autouse=True)
def _no_icon_fetches(monkeypatch):
    from cowork.services import favicons

    monkeypatch.setattr(favicons, "_cache", favicons.OrderedDict())
    monkeypatch.setattr(favicons, "warm", lambda hosts, budget_seconds: None)


def _start(tool_id: str):
    from anton.core.llm.provider import StreamToolUseStart

    return StreamToolUseStart(id=tool_id, name="scratchpad")


async def _events(*items):
    for item in items:
        yield item


async def _updates(*items, sources: TurnSources | None):
    recorded: list[dict] = []
    frames = [c async for c in format_responses_stream(
        _events(*items), model="m", event_sink=lambda _t, data: recorded.append(data),
        **({"web_sources": sources} if sources is not None else {}),
    )]
    sent = [json.loads(f.split("data: ", 1)[1]) for f in frames if f.startswith("event: response.web_sources\n")]
    saved = [e for e in recorded if e.get("type") == "response.web_sources"]
    return sent, saved


_HITS = [
    {"url": "https://www.nasa.gov/first-flight", "title": "First flight", "snippet": "The first powered flight.",
     "published_date": "2023-05-01"},
    {"url": "https://airandspace.si.edu/wright", "title": "Wright", "snippet": "Kitty Hawk, 1903."},
]


@pytest.mark.asyncio
async def test_an_in_process_search_becomes_an_agent_step_update(anton_event):
    event = anton_event(
        tool_use_id="toolu_1", query="first flight", sources=_HITS, cited_urls=["https://www.nasa.gov/first-flight"],
    )

    sent, saved = await _updates(StreamTextDelta(text="Looking."), _start("toolu_1"), event, sources=TurnSources())

    (update,) = sent
    assert update["origin"] == "agent_step"
    assert (update["tool_use_id"], update["query"]) == ("toolu_1", "first flight")
    assert [(s["n"], s["site"], s["title"]) for s in update["sources"]] == [
        (1, "nasa.gov", "First flight"), (2, "airandspace.si.edu", "Wright"),
    ]
    assert update["sources"][0]["quote"] == "The first powered flight."
    assert update["cited_urls"] == ["https://www.nasa.gov/first-flight"]
    # Saved with the turn, so a reload rebuilds the step's sources.
    assert saved == [update]


@pytest.mark.asyncio
async def test_a_pods_web_sources_line_crosses_to_the_same_update():
    (event,) = step_stream_events({
        "step": "web_sources", "tool_use_id": "toolu_9", "query": "q",
        "sources": [*_HITS, {"url": "javascript:alert(1)", "title": "x"}, "junk"],
        "cited_urls": ["https://airandspace.si.edu/wright", 42, "ftp://x"],
    })

    sent, saved = await _updates(_start("toolu_9"), event, sources=TurnSources())

    assert isinstance(event, WebSourcesStep)
    assert sent[0]["tool_use_id"] == "toolu_9"
    (update,) = sent
    assert [s["url"] for s in update["sources"]] == [h["url"] for h in _HITS]
    assert update["cited_urls"] == ["https://airandspace.si.edu/wright"]
    assert saved == [update]


def test_a_pod_line_without_a_usable_source_is_dropped():
    assert step_stream_events({"step": "web_sources", "sources": [{"url": "nope"}]}) == []


def test_a_pod_line_is_capped():
    many = [{"url": f"https://s{n}.example/", "snippet": "x" * 1000} for n in range(30)]

    (event,) = step_stream_events({"step": "web_sources", "sources": many})

    assert len(event.sources) == 10
    assert all(len(s["snippet"]) <= 300 for s in event.sources)


@pytest.mark.asyncio
async def test_sources_are_numbered_across_the_turn_after_the_servers_own_search(anton_event):
    pre = fast_search.WebSearch(
        query="q", mode="fast", search_ms=1,
        results=(
            fast_search.SearchResult(title="a", url="https://airandspace.si.edu/wright"),
            fast_search.SearchResult(title="b", url="https://b.example/"),
        ),
    )
    turn = TurnSources(pre)
    first = anton_event(tool_use_id="t1", query="q1", sources=_HITS)
    second = anton_event(tool_use_id="t2", query="q2", sources=[
        {"url": "https://c.example/", "title": "c"}, {"url": "https://www.nasa.gov/first-flight", "title": "again"},
    ])

    sent, _ = await _updates(first, second, sources=turn)

    # The pre-search's URL keeps its number; new ones continue after it.
    assert [(s["url"], s["n"]) for s in sent[0]["sources"]] == [
        ("https://www.nasa.gov/first-flight", 3), ("https://airandspace.si.edu/wright", 1),
    ]
    assert [(s["url"], s["n"]) for s in sent[1]["sources"]] == [
        ("https://c.example/", 4), ("https://www.nasa.gov/first-flight", 3),
    ]


@pytest.mark.asyncio
async def test_a_client_that_does_not_show_sources_gets_no_update(anton_event):
    sent, saved = await _updates(anton_event(tool_use_id=None, query=None, sources=_HITS), sources=None)

    assert sent == [] and saved == []


@pytest.mark.asyncio
async def test_without_the_event_in_anton_nothing_changes():
    """The pinned anton has no StreamWebSources: the placeholder matches no event."""
    assert web_sources._AntonWebSources not in (StreamTextDelta,)
    sent, _ = await _updates(StreamTextDelta(text="Hi."), sources=TurnSources())

    assert sent == []


@pytest.mark.asyncio
async def test_an_update_carries_only_icons_already_cached(anton_event):
    from cowork.services import favicons

    favicons._remember("nasa.gov", "data:image/png;base64,AA==")
    warmed = []
    import cowork.services.favicons as module

    module.warm = lambda hosts, budget_seconds: warmed.append(list(hosts))  # restored by the autouse fixture

    sent, _ = await _updates(anton_event(tool_use_id="t", query="q", sources=[
        {"url": "https://nasa.gov/x", "title": "n"}, {"url": "https://other.example/", "title": "o"},
    ]), sources=TurnSources())

    sources = sent[0]["sources"]
    assert sources[0]["icon"] == "data:image/png;base64,AA=="
    assert "icon" not in sources[1]
    # The missing one is fetched in the background, for later events.
    assert warmed == [["other.example"]]


def test_the_producers_pass_the_turns_sources_only_to_a_client_that_shows_them():
    from cowork.handlers import responses

    handler = responses.ResponsesHandler()
    assert handler._formatter_sources(None) == {}
    handler._shows_sources = True
    (turn,) = handler._formatter_sources(None).values()
    assert isinstance(turn, TurnSources)
    # Every agent producer hands them to its formatter.
    for producer in (responses.ResponsesHandler._run_turn, responses.ResponsesHandler._run_remote_turn,
                     responses.ResponsesHandler._collect):
        assert "**self._formatter_sources(web)" in inspect.getsource(producer)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_id", ["srvtoolu_01AbC", "ws_68ab12", "toolu_never_started"])
async def test_an_id_no_step_has_goes_out_as_null(anton_event, provider_id):
    """A native search inside a model call carries the provider's own id: the
    app attaches its sources to the running step instead."""
    event = anton_event(tool_use_id=provider_id, query="q", sources=_HITS)

    sent, saved = await _updates(_start("toolu_1"), event, sources=TurnSources())

    assert sent[0]["tool_use_id"] is None
    assert saved[0]["tool_use_id"] is None


def test_the_pod_line_reader_matches_antons_wire_fields():
    """anton#1040's pod line (anton.cloud_turn.contract, web_sources_wire):
    tool_use_id, query, sources [{url, title, snippet, published_date}], cited_urls."""
    (event,) = step_stream_events({
        "step": "web_sources", "tool_use_id": "toolu_1", "query": "q",
        "sources": [{"url": "https://a.example/", "title": "A", "snippet": "s", "published_date": "2026-01-02"}],
        "cited_urls": ["https://a.example/"],
    })

    assert (event.tool_use_id, event.query, event.cited_urls) == ("toolu_1", "q", ("https://a.example/",))
    assert event.sources[0]["title"] == "A" and event.sources[0]["published_date"] == "2026-01-02"
