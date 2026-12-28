"""Connector specs a scope can see: the static registry plus its custom connectors.

Built per request (or per tool call) from a ScopedSession, so every reader that
needs "is this a connector?" answers the same way for built-in and custom ids.
"""
from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

from anton.utils.datasources import scrub_output

from cowork.db.scoped import ScopedSession, tenant_scope_required
from cowork.models.custom_connector import CustomConnector
from cowork.schemas.connectors import ConnectorSpecResponse
from cowork.services.connectors.custom_connect import auth_summary, parse_stored
from cowork.services.connectors.custom_connectors import has_test_requests, scope_definitions, scope_is_one_persons
from cowork.services.connectors.custom_mcp import is_custom_mcp
from cowork.services.connectors.specs._registry import ConnectorSpecRegistry, registry

logger = logging.getLogger(__name__)

_FIELD_DESCRIPTION_MAX = 200


def _field_lines(form: dict[str, Any] | None) -> str:
    """Return one line per described field of a stored custom form.

    Args:
        form: The connector's stored form, fields at the top or per method.

    Returns:
        A short section naming each field by the end of the environment
        variable the agent sees (anton writes ``<prefix>__<FIELD>``) with its
        description, scrubbed and then cut to _FIELD_DESCRIPTION_MAX; "" when
        no field has one.
        A name used by several methods keeps the first description found,
        whichever method the saved connection used.
    """
    form = form or {}
    fields = list(form.get("fields") or [])
    for method in form.get("methods") or []:
        if isinstance(method, dict):
            fields += method.get("fields") or []
    lines: list[str] = []
    seen: set[str] = set()
    for field in fields:
        if not isinstance(field, dict):
            continue
        name, text = field.get("name"), field.get("description")
        if not isinstance(name, str) or name in seen or not isinstance(text, str) or not text.strip():
            continue
        seen.add(name)
        # Scrub before the cut: a credential cut short no longer looks like one.
        text = " ".join(scrub_output(text).split())[:_FIELD_DESCRIPTION_MAX]
        lines.append(f"- `__{name.upper()}`: {text}")
    if not lines:
        return ""
    return "What each field holds, by the end of its environment variable name:\n" + "\n".join(lines)


def custom_connector_spec(row: CustomConnector) -> dict[str, Any]:
    """Return a stored custom connector in the registry's raw spec shape.

    Args:
        row: The stored definition.

    Returns:
        A dict shaped like a registry JSON spec, flagged ``custom: True``, so
        the registry's listing, lookup and matching code reads it unchanged.
    """
    return {
        "id": row.connector_id,
        "label": row.label,
        "description": row.description,
        "category": row.category or "other",
        "logo_color": row.logo_color,
        "aliases": [],
        "keywords": [],
        "featured": row.featured,
        "custom": True,
        # Saved before connection tests existed: a single-user install shows
        # the member the rebuild text instead of a form that cannot pass.
        "needs_rebuild": not tenant_scope_required() and not has_test_requests(dict(row.spec)),
        "usage_notes": row.usage_notes,
        "form": dict(row.spec),
        "check": {"path": template.path} if (template := parse_stored(row)) else None,
        "auth_summary": auth_summary(template.auth) if template else None,
    }


class ConnectorCatalog(ConnectorSpecRegistry):
    """The static registry merged with one scope's custom connectors.

    Reuses the registry's listing, lookup and matching over the merged set.
    A built-in id always wins: a custom row whose id a later release added to
    the registry is skipped and logged rather than shadowing the built-in.
    """

    def __init__(self, session: ScopedSession) -> None:
        """Bind the catalog to a scoped session.

        Args:
            session: The request's or tool call's tenant-scoped session.
        """
        super().__init__()
        self._session = session
        self._base = registry

    def _custom_rows(self) -> list[CustomConnector]:
        """The scope's stored definitions."""
        return list(self._session.exec(scope_definitions(self._session)).all())

    def get_connector(self, connector_id: str) -> ConnectorSpecResponse | None:
        """Return one connector's spec, the built-in one when the id is both.

        Args:
            connector_id: The connector id to look up.

        Returns:
            The base registry's spec when it has the id, else this scope's
            custom spec, else None.
        """
        return self._base.get_connector(connector_id) or super().get_connector(connector_id)

    def usage_notes_for(self, engines: Iterable[str]) -> dict[str, str]:
        """Return engine -> usage notes for the turn context and the probe.

        A custom connector's notes are model-written and, there, read with the
        caller's credentials in reach, so they are used only in one person's
        scope (scope_is_one_persons) and pass anton's output scrubber first.
        Otherwise only the built-ins' notes. An org-mode member's own notes
        reach their own cloud turns through member_turn_templates instead.
        """
        wanted = list(engines)
        notes = self._base.usage_notes_for(wanted)
        if not scope_is_one_persons(self._session.scope):
            return notes
        for engine, text in super().usage_notes_for(wanted).items():
            notes.setdefault(engine, scrub_output(text))
        return notes

    def turn_notes_for(self, engines: Iterable[str]) -> dict[str, str]:
        """Return engine -> usage notes for an agent turn: usage_notes_for,
        plus, for a custom connector in one person's scope, what each
        described field holds.

        The probe keeps reading usage_notes_for, so a stored connector without
        notes still lets a resubmitted form's own notes stand in there.
        The field lines are model-written like the notes and pass the same
        scrubber; the stored notes come first and are never cut.
        """
        wanted = list(engines)
        notes = self.usage_notes_for(wanted)
        if not scope_is_one_persons(self._session.scope):
            return notes
        specs = self.get_connectors()
        for engine in wanted:
            spec = specs.get(engine) or {}
            if not spec.get("custom"):
                continue
            fields = _field_lines(spec.get("form"))
            if not fields:
                continue
            text = notes.get(engine)
            notes[engine] = f"{text}\n\n{scrub_output(fields)}" if text else scrub_output(fields)
        return notes

    def get_connectors(self) -> dict[str, dict]:
        """Return built-in and custom specs keyed by connector id.

        Returns:
            The registry's specs plus this scope's custom ones, computed once
            per catalog instance. Outside one person's scope a custom spec is
            served without its usage notes, rows stored before that rule
            included.
        """
        if self._cache is None:
            merged = dict(self._base.get_connectors())
            own = scope_is_one_persons(self._session.scope)
            for row in self._custom_rows():
                if is_custom_mcp(row.connector_id):
                    logger.warning("a custom connector row uses the reserved id %r; it is not served", row.connector_id)
                    continue
                if row.connector_id in merged:
                    logger.warning(
                        "custom connector %r shares an id with a built-in connector; "
                        "the built-in one is served",
                        row.connector_id,
                    )
                    continue
                spec = custom_connector_spec(row)
                if not own:
                    spec["usage_notes"] = None
                merged[row.connector_id] = spec
            self._cache = merged
        return self._cache
