"""The agent's own web search results, shown under its steps (ENG-6076).

anton reports each search the agent makes (a native search inside a model
call, its fallback ``web_search`` tool, a scratchpad cell's ``web_search()``)
as ``StreamWebSources`` in process, and as a ``web_sources`` step line from a
cloud pod (`WebSourcesStep`). The formatter turns each into one
``response.web_sources`` event with ``origin: "agent_step"``
(`TurnSources.update_event`): the sources numbered across the whole turn,
after any the server's own search found before the agent ran, a URL seen
before keeping its number. Saved with the turn's other events, so a reload
rebuilds the steps and the sources footer.

Only a client that shows sources gets it (``client_features``): the caller
passes no `TurnSources` otherwise, and the formatter drops the update. An
anton that predates the event never sends it, so nothing changes there.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

try:
    from anton.core.llm.provider import StreamWebSources as _AntonWebSources
except ImportError:  # an anton that predates ENG-6076 never sends it

    class _AntonWebSources:  # type: ignore[no-redef]
        """Placeholder; never instantiated."""


#: anton's caps, applied again to what a pod sends.
MAX_SOURCES = 10
_SNIPPET_CHARS = 300
_TEXT_CHARS = 300
_MAX_CITED = 50
_MAX_URL_CHARS = 2048
#: Site icons in one event, at most (as on the server's own search's event).
_MAX_ICONS = 5
#: How long a background icon fetch for these sources may take.
_ICON_WARM_SECONDS = 0.4


@dataclass(frozen=True)
class WebSourcesStep:
    """A cloud pod's ``web_sources`` step line, rebuilt by the turn producer."""

    tool_use_id: str | None = None
    query: str | None = None
    sources: tuple[dict, ...] = ()
    cited_urls: tuple[str, ...] = field(default_factory=tuple)


WEB_SOURCE_EVENTS = (WebSourcesStep, _AntonWebSources)


def _web_url(value: Any) -> str | None:
    if not isinstance(value, str) or len(value) > _MAX_URL_CHARS:
        return None
    parts = urlsplit(value)
    return value if parts.scheme in ("http", "https") and parts.hostname else None


def _text(value: Any, limit: int) -> str:
    return " ".join(value.split())[:limit] if isinstance(value, str) else ""


def clean_sources(raw: Any) -> tuple[dict, ...]:
    """The well-formed sources of an event or a wire line, capped; anything else is dropped."""
    sources = []
    for item in raw if isinstance(raw, (list, tuple)) else []:
        item = item if isinstance(item, dict) else getattr(item, "__dict__", {})
        url = _web_url(item.get("url"))
        if url is None:
            continue
        date = item.get("published_date")
        sources.append({
            "url": url,
            "title": _text(item.get("title"), 200),
            "snippet": _text(item.get("snippet"), _SNIPPET_CHARS),
            "text": _text(item.get("text"), _TEXT_CHARS),
            "published_date": date if isinstance(date, str) and date else None,
        })
        if len(sources) >= MAX_SOURCES:
            break
    return tuple(sources)


def clean_cited(raw: Any) -> tuple[str, ...]:
    return tuple(url for url in (_web_url(u) for u in (raw if isinstance(raw, (list, tuple)) else [])) if url)[:_MAX_CITED]


def step_from_wire(data: dict) -> WebSourcesStep | None:
    """A pod's ``web_sources`` line as an event, or None when it carries no usable source."""
    sources = clean_sources(data.get("sources"))
    if not sources:
        return None
    tool_use_id = data.get("tool_use_id")
    query = data.get("query")
    return WebSourcesStep(
        tool_use_id=tool_use_id if isinstance(tool_use_id, str) and tool_use_id else None,
        query=_text(query, 2000) or None,
        sources=sources,
        cited_urls=clean_cited(data.get("cited_urls")),
    )


class TurnSources:
    """One turn's sources, numbered across the turn: those the server's own
    search found (`seed`) first, then each new URL the agent's searches find."""

    def __init__(self, seed=None) -> None:
        self._numbers: dict[str, int] = {}
        for result in getattr(seed, "results", ()) or ():
            self._numbers.setdefault(result.url, len(self._numbers) + 1)

    def number(self, url: str) -> int:
        return self._numbers.setdefault(url, len(self._numbers) + 1)

    def update_event(self, event, *, step_ids: set[str] | frozenset[str] = frozenset()) -> dict | None:
        """The ``response.web_sources`` payload for one agent search, or None
        when it carries no usable source. A source's ``icon`` is there only
        when the site's icon is cached: the stream never waits for one, and
        the rest are fetched in the background for later events.

        ``tool_use_id`` is kept only when it names a step this turn started
        (``step_ids``). A native search inside a model call carries the
        provider's own id (``srvtoolu_…``, ``ws_…``), which no step has: it
        goes out as null, and the app attaches it to the running step."""
        from cowork.handlers.fast_search import SearchResult, _quote, _site, display_title
        from cowork.services import favicons

        sources = clean_sources(getattr(event, "sources", None))
        if not sources:
            return None
        tool_use_id = getattr(event, "tool_use_id", None)
        query = getattr(event, "query", None)
        payload_sources = []
        missing: list[str] = []
        for source in sources:
            host = (urlsplit(source["url"]).hostname or "").lower()
            result = SearchResult(
                title=source["title"], url=source["url"], snippet=source["snippet"], text=source["text"],
            )
            entry = {
                "n": self.number(source["url"]),
                "url": source["url"],
                "site": _site(source["url"]),
                "title": display_title(result),
                "quote": _quote(result),
                "published_date": source["published_date"],
            }
            icon = favicons.cached_icon(host)
            if icon is not None and sum("icon" in s for s in payload_sources) < _MAX_ICONS:
                entry["icon"] = icon
            else:
                missing.append(host)
            payload_sources.append(entry)
        if missing:
            try:
                favicons.warm(missing, budget_seconds=_ICON_WARM_SECONDS)
            except RuntimeError:  # no running loop: nothing to warm on
                pass
        return {
            "type": "response.web_sources",
            "origin": "agent_step",
            "tool_use_id": tool_use_id if isinstance(tool_use_id, str) and tool_use_id in step_ids else None,
            "query": _text(query, 2000) or None,
            "sources": payload_sources,
            "cited_urls": list(clean_cited(getattr(event, "cited_urls", None))),
        }
