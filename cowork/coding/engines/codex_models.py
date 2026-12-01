from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

logger = logging.getLogger(__name__)

# httpx timeouts apply per network operation, so a trickled body could hold
# startup open indefinitely. The deadline bounds the whole fetch, retry
# included; the shorter per-operation timeout bounds how far one read can
# overrun it. The proxy can sit out a rate limit before answering, so a read
# gets longer than a typical Retry-After.
_FETCH_DEADLINE_SECONDS = 20.0
_FETCH_OPERATION_TIMEOUT_SECONDS = 10.0
# Without a catalog, Approve for me falls back to asking the person, so a
# failure that may pass is worth one more try.
_FETCH_ATTEMPTS = 2


def _is_transient(exc: Exception) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return isinstance(exc, httpx.TransportError)


def _fetch_with_retry(endpoint: str, token: str, client_version: str) -> object:
    deadline = time.monotonic() + _FETCH_DEADLINE_SECONDS
    for _ in range(_FETCH_ATTEMPTS - 1):
        try:
            return _fetch_models(endpoint, token, client_version, deadline)
        except httpx.HTTPError as exc:
            if not _is_transient(exc) or time.monotonic() >= deadline:
                raise
            logger.info("Retrying the Codex model catalog after %s", type(exc).__name__)
    return _fetch_models(endpoint, token, client_version, deadline)


def _fetch_models(endpoint: str, token: str, client_version: str, deadline: float) -> object:
    with httpx.Client(timeout=_FETCH_OPERATION_TIMEOUT_SECONDS) as client:
        with client.stream(
            "GET",
            f"{endpoint.rstrip('/')}/models",
            headers={
                "Authorization": f"Bearer {token}",
                "originator": "codex_mindshub_cowork",
            },
            params={"client_version": client_version},
        ) as response:
            response.raise_for_status()
            body = bytearray()
            for chunk in response.iter_bytes():
                if time.monotonic() > deadline:
                    raise httpx.ReadTimeout("Model catalog fetch exceeded its deadline", request=response.request)
                body += chunk
    return json.loads(body)


def _is_served(row: dict) -> bool:
    return row.get("visibility") == "list" or "context_window" in row


@contextmanager
def model_catalog(
    endpoint: str,
    token: str,
    client_version: str,
    model: str,
) -> Iterator[Path | None]:
    """Load native metadata through the scoped proxy for one app-server lifetime.

    Yields None when the selected model has no usable row, so Codex starts on
    its bundled fallback metadata as it did before the catalog existed. Older
    gateways list only moving aliases, and pinned versions must keep working.
    """
    try:
        payload = _fetch_with_retry(endpoint, token, client_version)
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning(
            "Codex model catalog unavailable; using fallback metadata for %s: %s", model, exc,
            extra={"event": "codex_catalog_unavailable", "model": model, "error_type": type(exc).__name__,
                   "error": str(exc)[:300]},
        )
        yield None
        return

    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, list) or any(
        not isinstance(row, dict) or not isinstance(row.get("slug"), str) for row in models
    ):
        logger.warning("MindsHub returned no native Codex model catalog; using fallback metadata for %s", model)
        yield None
        return
    # A hidden row is either a pinned version, kept out of the picker but
    # served, or an override for a bundled model MindsHub does not serve. Only
    # the served kind carries a context window.
    if not any(row["slug"] == model and _is_served(row) for row in models):
        logger.warning("Codex model catalog has no served row for %s; using fallback metadata", model)
        yield None
        return
    for row in models:
        row.setdefault("supports_parallel_tool_calls", False)
        # Codex's approval reviewer defaults to a model MindsHub does not
        # serve. Review with the task's own model unless the gateway names one.
        if _is_served(row) and row.get("auto_review_model_override") is None:
            row["auto_review_model_override"] = row["slug"]

    with TemporaryDirectory(prefix="cowork-codex-models-") as directory:
        path = Path(directory) / "models.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        yield path
