from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path

from cowork.common.settings.app_settings import OAuthSettings
from cowork.services.connectors.teams import client as teams_client
from cowork.services.connectors.teams.bot import TeamsSettings
from cowork.schemas.connectors import (
    ConnectorMetadataResponse,
    ConnectorSpecResponse,
    MatchCandidate,
    MatchResponse,
)


_NOT_API_CATEGORIES = frozenset({"database", "vector-db"})


def _takes_api_key(c: dict) -> bool:
    """Whether a raw spec connects with a typed key or token.

    True when its category is not a database kind and one of its form methods
    is not an OAuth launch and asks for a secret or password field.
    """
    if c.get("category") in _NOT_API_CATEGORIES:
        return False
    form = c.get("form")
    methods = form.get("methods") if isinstance(form, dict) else None
    for method in methods or []:
        if not isinstance(method, dict) or method.get("submit_action") == "oauth_launch":
            continue
        for field in method.get("fields") or []:
            if isinstance(field, dict) and (field.get("secret") or field.get("type") == "password"):
                return True
    return False


# The Microsoft Teams (Bot) connector: listed only where the Teams bot is set up, which is only a
# self-hosted Cowork, and never offered to the agent as a data source.
TEAMS_BOT_CONNECTOR = "microsoft_teams_bot"


def _teams_bot_listed() -> bool:
    return teams_client.teams_available() and not TeamsSettings().missing()


def connector_metadata(c: dict) -> ConnectorMetadataResponse:
    """Return a raw connector spec's directory entry, defaults filled in."""
    return ConnectorMetadataResponse(
        id=c.get("id"),
        label=c.get("label", c.get("id", "")),
        description=c.get("description", ""),
        category=c.get("category", "other"),
        logo=c.get("logo"),
        logo_url=c.get("logo_url"),
        logo_color=c.get("logo_color"),
        aliases=c.get("aliases", []),
        featured=c.get("featured", False),
        notice=c.get("notice"),
        custom=c.get("custom", False),
        needs_rebuild=c.get("needs_rebuild", False),
        api_key=_takes_api_key(c),
        bot=c.get("bot", False),
    )


def _slack_form(form: dict, *, mcp_enabled: bool) -> dict:
    """Slack's form with one of its two sign-ins shown under the same label:
    the `mcp` method when Slack's MCP is switched on, else the REST method
    (`browser_oauth_builtin`), which Slack allows for a distributed app.
    The bring-your-own-app `oauth` method stays hidden either way."""
    shown, hidden = ("mcp", "browser_oauth_builtin") if mcp_enabled else ("browser_oauth_builtin", "mcp")
    methods = []
    for method in form.get("methods") or []:
        if isinstance(method, dict) and method.get("id") == shown:
            method = {**method, "hidden": False, "recommended": True}
        elif isinstance(method, dict) and method.get("id") in (hidden, "oauth"):
            method = {**method, "hidden": True, "recommended": False}
        methods.append(method)
    return {**form, "methods": methods}


def served_form(connector: dict) -> dict:
    """A connector's form as clients should show it: the raw spec's, except
    Slack's, where the switch picks which of its two sign-ins is shown."""
    form = connector.get("form") or {}
    if connector.get("id") == "slack":
        form = _slack_form(form, mcp_enabled=OAuthSettings().slack_connector_enabled)
    return form


class ConnectorSpecRegistry:
    def __init__(self, specs_dir: Path | None = None):
        self._specs_dir = specs_dir or Path(__file__).parent
        self._cache: dict[str, dict] | None = None

    def _load_all(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        if not self._specs_dir.is_dir():
            return out
        for path in sorted(self._specs_dir.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(data, dict):
                continue
            cid = data.get("id") or path.stem
            data["id"] = cid
            out[cid] = data
        return out

    def get_connectors(self) -> dict[str, dict]:
        if self._cache is None:
            self._cache = self._load_all()
            # Decided once per load: the Teams settings come from the environment. Dropping it from
            # the cache, rather than returning a filtered copy, keeps additions to the cache in it.
            if not _teams_bot_listed():
                self._cache.pop(TEAMS_BOT_CONNECTOR, None)
        return self._cache

    def _data_connectors(self) -> list[dict]:
        """The connectors the agent may offer to connect: every one but the bot, which holds no data."""
        return [c for cid, c in self.get_connectors().items() if cid != TEAMS_BOT_CONNECTOR]

    def get_connector(self, connector_id: str) -> ConnectorSpecResponse | None:
        c = self.get_connectors().get(connector_id)
        if c is None:
            return None
        return self._to_connector_spec_response(c)

    def usage_notes_for(self, engines: Iterable[str]) -> dict[str, str]:
        """engine -> `usage_notes` for those of `engines` whose spec declares
        non-blank notes. Reads the raw spec dicts: the notes are deliberately
        left out of ConnectorSpecResponse built by get_connector()."""
        specs = self.get_connectors()
        notes: dict[str, str] = {}
        for engine in engines:
            text = (specs.get(engine) or {}).get("usage_notes")
            if isinstance(text, str) and text.strip():
                notes[engine] = text
        return notes

    def turn_notes_for(self, engines: Iterable[str]) -> dict[str, str]:
        """engine -> the notes an agent turn gets: usage_notes_for here, since a
        built-in's notes already cover its fields. ConnectorCatalog adds to it."""
        return self.usage_notes_for(engines)

    def mcp_engines(self) -> frozenset[str]:
        """Engines whose spec offers an ``mcp`` connect method."""
        return frozenset(
            engine
            for engine, spec in self.get_connectors().items()
            if any(
                isinstance(method, dict) and method.get("id") == "mcp"
                for method in ((spec.get("form") or {}).get("methods") or [])
            )
        )

    def list_connectors(self) -> list[ConnectorMetadataResponse]:
        items = [connector_metadata(c) for c in self.get_connectors().values()]
        items.sort(key=lambda x: (x.label or "").lower())
        return items

    def _to_connector_spec_response(self, c: dict) -> ConnectorSpecResponse:
        form = served_form(c)
        return ConnectorSpecResponse(
            id=c.get("id"),
            label=c.get("label", c.get("id", "")),
            description=c.get("description", ""),
            category=c.get("category", "other"),
            logo=c.get("logo"),
            logo_url=c.get("logo_url"),
            logo_color=c.get("logo_color"),
            aliases=c.get("aliases", []),
            featured=c.get("featured", False),
            notice=c.get("notice"),
            custom=c.get("custom", False),
            needs_rebuild=c.get("needs_rebuild", False),
            api_key=_takes_api_key(c),
            bot=c.get("bot", False),
            keywords=c.get("keywords", []),
            form=form,
            check=c.get("check"),
            auth_summary=c.get("auth_summary"),
        )

    def reload(self) -> None:
        self._cache = None

    @staticmethod
    def _normalize(s: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()

    def _exact_match(self, query: str) -> str | None:
        nq = self._normalize(query)
        if not nq:
            return None
        for c in self._data_connectors():
            if self._normalize(c.get("id", "")) == nq:
                return c["id"]
            for alias in c.get("aliases", []):
                if self._normalize(alias) == nq:
                    return c["id"]
        return None

    def _token_score(self, query: str, c: dict) -> float:
        q_tokens = set(self._normalize(query).split())
        if not q_tokens:
            return 0.0

        label_tokens = set(self._normalize(c.get("label", "")).split())
        alias_tokens: set[str] = set()
        for alias in c.get("aliases", []):
            alias_tokens.update(self._normalize(alias).split())
        keyword_tokens = set(self._normalize(" ".join(c.get("keywords", []))).split())
        desc_tokens = set(self._normalize(c.get("description", "")).split())

        score = 0.0
        score += 3.0 * len(q_tokens & label_tokens)
        score += 2.5 * len(q_tokens & alias_tokens)
        score += 1.0 * len(q_tokens & keyword_tokens)
        score += 0.4 * len(q_tokens & desc_tokens)
        return score

    def match_connector(self, query: str, max_candidates: int = 3) -> MatchResponse:
        exact_id = self._exact_match(query)
        if exact_id:
            return MatchResponse(
                candidates=[MatchCandidate(id=exact_id, confidence=1.0)],
                needs_clarification=False,
                stage="exact",
            )

        scored: list[tuple[float, str]] = []
        for c in self._data_connectors():
            s = self._token_score(query, c)
            if s > 0:
                scored.append((s, c["id"]))
        scored.sort(reverse=True)

        if not scored:
            return MatchResponse(
                candidates=[],
                needs_clarification=True,
                stage="no-match",
                question="I don't recognise that one — try the search box?",
            )

        top_score = scored[0][0]
        runner_up = scored[1][0] if len(scored) > 1 else 0.0

        if runner_up == 0.0 or top_score >= runner_up * 2:
            return MatchResponse(
                candidates=[MatchCandidate(id=scored[0][1], confidence=0.85)],
                needs_clarification=False,
                stage="scored-single",
            )

        n = min(max_candidates, len(scored))
        return MatchResponse(
            candidates=[
                MatchCandidate(id=cid, confidence=round(s / top_score, 3))
                for s, cid in scored[:n]
            ],
            needs_clarification=True,
            stage="scored-multi",
            question="Which one did you mean?",
        )


registry = ConnectorSpecRegistry()