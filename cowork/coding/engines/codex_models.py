from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Iterator
from typing import TypeGuard
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import httpx

logger = logging.getLogger(__name__)

# httpx timeouts apply per network operation, so a trickled body could hold
# startup open indefinitely. The deadline bounds the whole fetch; the shorter
# per-operation timeout bounds how far one read can overrun it.
_FETCH_DEADLINE_SECONDS = 15.0
_FETCH_OPERATION_TIMEOUT_SECONDS = 5.0


def _fetch_models(endpoint: str, token: str, client_version: str) -> object:
    deadline = time.monotonic() + _FETCH_DEADLINE_SECONDS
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


def _is_catalog(payload: object) -> TypeGuard[dict]:
    models = payload.get("models") if isinstance(payload, dict) else None
    return isinstance(models, list) and all(
        isinstance(row, dict) and isinstance(row.get("slug"), str) for row in models
    )


def _saved_path(saved_dir: Path, client_version: str) -> Path:
    # Each row carries Codex's agent prompt for one client version.
    return saved_dir / f"model-catalog-{re.sub(r'[^A-Za-z0-9._-]', '_', client_version)}.json"


def _save(path: Path, payload: object) -> None:
    try:
        with NamedTemporaryFile(
            dir=path.parent, suffix=".tmp", mode="w", encoding="utf-8", delete_on_close=False,
        ) as staged:
            json.dump(payload, staged)
            staged.close()
            Path(staged.name).replace(path)
    except OSError as exc:
        logger.warning("Could not save the Codex model catalog: %s", exc)


def _load_saved(path: Path) -> dict | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if _is_catalog(payload) else None


@contextmanager
def model_catalog(
    endpoint: str,
    token: str,
    client_version: str,
    model: str,
    saved_dir: Path | None = None,
) -> Iterator[Path | None]:
    """Load native metadata through the scoped proxy for one app-server lifetime.

    The last catalog that loaded is kept in ``saved_dir`` and stands in when a
    fetch fails, so one slow or refused request doesn't cost a task its
    metadata and its approval reviewer.

    Yields None when the selected model has no usable row, so Codex starts on
    its bundled fallback metadata as it did before the catalog existed. Older
    gateways list only moving aliases, and pinned versions must keep working.
    """
    saved = _saved_path(saved_dir, client_version) if saved_dir else None
    try:
        payload = _fetch_models(endpoint, token, client_version)
        if not _is_catalog(payload):
            raise ValueError("MindsHub returned no native Codex model catalog")
    except (httpx.HTTPError, ValueError) as exc:
        payload = _load_saved(saved) if saved else None
        logger.warning(
            "Codex model catalog unavailable for %s (%s: %s); %s",
            model, type(exc).__name__, exc,
            "using the last one that loaded" if payload is not None else "using fallback metadata",
            extra={"event": "codex_catalog_unavailable", "model": model, "error_type": type(exc).__name__,
                   "saved_catalog": payload is not None},
        )
        if payload is None:
            yield None
            return
    else:
        if saved:
            _save(saved, payload)

    models = payload["models"]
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
