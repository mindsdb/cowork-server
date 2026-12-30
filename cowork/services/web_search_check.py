"""Settings' check of the organization's own web search provider (ENG-6076).

One tiny search on the provider and key Settings is about to save, or has
saved, so the person learns now whether anton's fallback ``web_search`` tool
will work. The answer says ok or names what went wrong in a few words; it
never carries the key or the provider's own error text, which can echo it.

On the hosted server the request goes out through the connectors' vetted
egress (``egress.PublicAddressTransport``: https, public addresses only), as
every request to an address an organization chose does. A desktop may name a
search endpoint on its own machine.
"""
from __future__ import annotations

import time

import httpx

WEB_SEARCH_PROVIDERS = ("exa", "brave")
_EXA_BASE_URL = "https://api.exa.ai"
_BRAVE_URL = "https://api.search.brave.com/res/v1/web/search"
_TIMEOUT_SECONDS = 10.0
_QUERY = "weather"


def _hosted() -> bool:
    from cowork.common.settings.app_settings import get_app_settings

    return get_app_settings().tenancy_mode == "org"


def _client() -> httpx.AsyncClient:
    if _hosted():
        from cowork.services.connectors.egress import PublicAddressTransport

        return httpx.AsyncClient(transport=PublicAddressTransport(), follow_redirects=False, trust_env=False)
    return httpx.AsyncClient(follow_redirects=False)


def _error_for(status: int) -> str:
    if status in (401, 403):
        return "The search provider refused the API key."
    if status == 402:
        return "The search provider's account has no credit left."
    if status == 429:
        return "The search provider is rate limiting this key; try again in a moment."
    if status == 404:
        return "Nothing answers search requests at that address."
    return f"The search provider answered {status}."


async def check_web_search(*, provider: str, base_url: str, api_key: str) -> dict:
    """``{"ok", "error", "ms"}`` for one search of ``provider`` (``exa`` on
    ``base_url`` when set, else Exa's own; ``brave``). Never raises."""
    started = time.monotonic()

    def answer(error: str | None) -> dict:
        return {"ok": error is None, "error": error, "ms": round((time.monotonic() - started) * 1000)}

    try:
        async with _client() as client:
            if provider == "exa":
                response = await client.post(
                    f"{(base_url or _EXA_BASE_URL).rstrip('/')}/search",
                    headers={"x-api-key": api_key, "Content-Type": "application/json"},
                    json={"query": _QUERY, "numResults": 1},
                    timeout=_TIMEOUT_SECONDS,
                )
            else:
                response = await client.get(
                    _BRAVE_URL, params={"q": _QUERY, "count": 1},
                    headers={"X-Subscription-Token": api_key, "Accept": "application/json"},
                    timeout=_TIMEOUT_SECONDS,
                )
    except httpx.TimeoutException:
        return answer("The search provider didn't answer in time.")
    except Exception:
        # The class only: a transport error's text can carry the request.
        return answer("Couldn't reach the search provider at that address.")
    if response.status_code != 200:
        return answer(_error_for(response.status_code))
    try:
        body = response.json()
    except ValueError:
        return answer("The search provider's answer wasn't search results.")
    results = body.get("results") if provider == "exa" else (body.get("web") or {}).get("results")
    if not isinstance(results, list):
        return answer("The search provider's answer wasn't search results.")
    return answer(None)
