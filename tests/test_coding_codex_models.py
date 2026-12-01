from __future__ import annotations

import itertools
import json
import os
import stat
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import NamedTuple

import httpx
import pytest

from cowork.coding.contracts import PermissionMode
from cowork.coding.engines import codex, codex_config, codex_models
from cowork.coding.engines.base import EngineCredentials, EngineSessionConfig


@pytest.fixture
def catalog() -> dict:
    return {"models": [{
        "slug": "fable",
        "visibility": "list",
        "context_window": 200000,
        "base_instructions": "Version-matched upstream instructions",
        "supported_reasoning_levels": [{"effort": "high", "description": "High"}],
    }]}


def mock_catalog(monkeypatch, payload, status=200, content=None):
    requests = []

    def respond(request):
        requests.append(request)
        if content is not None:
            return httpx.Response(status, content=content)
        return httpx.Response(status, json=payload)

    client_class = httpx.Client
    monkeypatch.setattr(
        codex_models.httpx, "Client",
        lambda **kwargs: client_class(transport=httpx.MockTransport(respond), **kwargs),
    )
    return requests


def test_catalog_uses_scoped_proxy_and_preserves_metadata(monkeypatch, catalog):
    requests = mock_catalog(monkeypatch, catalog)
    with codex_models.model_catalog("https://gateway/inference/", "scoped-token", "0.147.0", "fable") as path:
        loaded = json.loads(path.read_text())
        expected = {
            **catalog["models"][0],
            "supports_parallel_tool_calls": False,
            "auto_review_model_override": "fable",
        }
        assert loaded == {"models": [expected]}
        assert path.parent.stat().st_mode & 0o077 == 0
        request = requests[0]
        assert str(request.url) == "https://gateway/inference/models?client_version=0.147.0"
        assert request.headers["Authorization"] == "Bearer scoped-token"
        assert request.headers["originator"] == "codex_mindshub_cowork"
    assert not path.exists()


def test_catalog_preserves_explicit_parallel_tool_support(monkeypatch, catalog):
    catalog["models"][0]["supports_parallel_tool_calls"] = True
    mock_catalog(monkeypatch, catalog)
    with codex_models.model_catalog("http://proxy", "token", "0.147.0", "fable") as path:
        assert json.loads(path.read_text())["models"][0]["supports_parallel_tool_calls"] is True


def test_catalog_reviews_approvals_with_a_served_model(monkeypatch, catalog):
    # Codex's default reviewer model rides along as a hidden row MindsHub does
    # not serve, so a review that used it would fail and deny every request.
    catalog["models"].append({"slug": "codex-auto-review", "visibility": "hide"})
    mock_catalog(monkeypatch, catalog)
    with codex_models.model_catalog("http://proxy", "token", "0.147.0", "fable") as path:
        served, unserved = json.loads(path.read_text())["models"]
    assert served["auto_review_model_override"] == "fable"
    assert "auto_review_model_override" not in unserved


def test_catalog_keeps_the_reviewer_model_the_gateway_names(monkeypatch, catalog):
    catalog["models"][0]["auto_review_model_override"] = "fable-small"
    mock_catalog(monkeypatch, catalog)
    with codex_models.model_catalog("http://proxy", "token", "0.147.0", "fable") as path:
        assert json.loads(path.read_text())["models"][0]["auto_review_model_override"] == "fable-small"


@pytest.mark.parametrize("payload", [
    {"data": [{"id": "fable"}]},
    {"models": []},
    {"models": [None]},
    {"models": [{"slug": "other", "visibility": "list"}]},
    {"models": [{"slug": "fable", "visibility": "hide"}]},
    {"models": [{"slug": "fable"}]},
])
def test_catalog_falls_back_without_a_served_row(monkeypatch, payload):
    mock_catalog(monkeypatch, payload)
    with codex_models.model_catalog("http://proxy", "token", "0.147.0", "fable") as path:
        assert path is None


def test_catalog_runs_a_pinned_version_from_its_hidden_row(monkeypatch, catalog):
    # Pins stay out of the picker but are served, so their row has a window.
    catalog["models"][0].update(slug="fable-5-1", visibility="hide")
    mock_catalog(monkeypatch, catalog)
    with codex_models.model_catalog("http://proxy", "token", "0.147.0", "fable-5-1") as path:
        assert path is not None


@pytest.mark.parametrize("status", [401, 403, 500])
def test_catalog_falls_back_on_fetch_failure(monkeypatch, status):
    mock_catalog(monkeypatch, {"error": "upstream error"}, status)
    with codex_models.model_catalog("http://proxy", "token", "0.147.0", "fable") as path:
        assert path is None


def mock_responses(monkeypatch, *responses):
    """Answer each catalog request with the next response, or raise it."""
    queue = list(responses)
    client_class = httpx.Client

    def respond(request):
        response = queue.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(
        codex_models.httpx, "Client",
        lambda **kwargs: client_class(transport=httpx.MockTransport(respond), **kwargs),
    )


def _rows(path: Path) -> list[str]:
    return [row["slug"] for row in json.loads(path.read_text())["models"]]


@pytest.mark.parametrize("failure", [
    httpx.Response(500, json={"error": "upstream error"}),
    httpx.Response(429, json={"error": "slow down"}),
    httpx.ReadTimeout("Timed out"),
    httpx.Response(200, content=b"not JSON"),
    httpx.Response(200, json={"data": []}),
])
def test_catalog_falls_back_to_the_last_one_that_loaded(monkeypatch, tmp_path, catalog, failure):
    mock_responses(monkeypatch, httpx.Response(200, json=catalog), failure)
    with codex_models.model_catalog("http://proxy", "token", "0.147.0", "fable", saved_dir=tmp_path) as path:
        assert path is not None
    with codex_models.model_catalog("http://proxy", "token", "0.147.0", "fable", saved_dir=tmp_path) as path:
        assert path is not None
        assert _rows(path) == ["fable"]
        assert json.loads(path.read_text())["models"][0]["auto_review_model_override"] == "fable"


def test_overlapping_catalog_saves_publish_each_writers_own_data(monkeypatch, tmp_path, catalog):
    path = tmp_path / "catalog.json"
    other_catalog = {"models": [{"slug": "another-model"}]}
    replace = os.replace

    def finish_other_save_first(source, target):
        monkeypatch.setattr(os, "replace", replace)
        codex_models._save(path, other_catalog)
        assert codex_models._load_saved(path) == other_catalog
        return replace(source, target)

    monkeypatch.setattr(os, "replace", finish_other_save_first)
    codex_models._save(path, catalog)
    assert codex_models._load_saved(path) == catalog
    assert list(tmp_path.iterdir()) == [path]


def test_a_newer_catalog_replaces_the_saved_one(monkeypatch, tmp_path, catalog):
    newer = json.loads(json.dumps(catalog))
    newer["models"].append({**catalog["models"][0], "slug": "fable-2"})
    mock_responses(
        monkeypatch,
        httpx.Response(200, json=catalog),
        httpx.Response(200, json=newer),
        httpx.Response(500, json={}),
    )
    for _ in range(3):
        with codex_models.model_catalog("http://proxy", "token", "0.147.0", "fable", saved_dir=tmp_path) as path:
            rows = _rows(path)
    assert rows == ["fable", "fable-2"]


def test_a_saved_catalog_serves_only_its_own_client_version(monkeypatch, tmp_path, catalog):
    # Every row carries the agent prompt of the Codex version that fetched it.
    mock_responses(monkeypatch, httpx.Response(200, json=catalog), httpx.Response(500, json={}))
    with codex_models.model_catalog("http://proxy", "token", "0.147.0", "fable", saved_dir=tmp_path):
        pass
    with codex_models.model_catalog("http://proxy", "token", "0.148.0", "fable", saved_dir=tmp_path) as path:
        assert path is None


@pytest.mark.parametrize("bad", [{"models": [{"no": "slug"}]}, "not a catalog"])
def test_an_unusable_saved_catalog_is_ignored(monkeypatch, tmp_path, bad):
    (tmp_path / "model-catalog-0.147.0.json").write_text(json.dumps(bad))
    mock_responses(monkeypatch, httpx.Response(500, json={}))
    with codex_models.model_catalog("http://proxy", "token", "0.147.0", "fable", saved_dir=tmp_path) as path:
        assert path is None


def test_catalog_files_are_isolated_and_removed_on_failure(monkeypatch, catalog):
    mock_catalog(monkeypatch, catalog)
    with codex_models.model_catalog("http://proxy", "token", "0.147.0", "fable") as first:
        with pytest.raises(RuntimeError, match="startup failed"):
            with codex_models.model_catalog("http://proxy", "token", "0.147.0", "fable") as second:
                assert first != second
                raise RuntimeError("startup failed")
        assert first.exists()
        assert not second.exists()
    assert not first.exists()


@pytest.mark.parametrize("failure", ["timeout", "invalid_json"])
def test_catalog_falls_back_on_transport_and_json_errors(monkeypatch, failure):
    def respond(request):
        if failure == "timeout":
            raise httpx.ReadTimeout("Timed out", request=request)
        return httpx.Response(200, content=b"not JSON")

    client = httpx.Client(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(codex_models.httpx, "Client", lambda **kwargs: client)
    with codex_models.model_catalog("http://proxy", "token", "0.147.0", "fable") as path:
        assert path is None


def test_catalog_deadline_bounds_a_trickled_response(monkeypatch, catalog):
    # Each chunk arrives within the per-operation timeout but advances the clock.
    clock = itertools.count(step=10)
    monkeypatch.setattr(codex_models.time, "monotonic", lambda: next(clock))
    body = json.dumps(catalog).encode()
    chunks = []

    def trickle():
        for byte in body:
            chunks.append(byte)
            yield bytes([byte])

    mock_catalog(monkeypatch, catalog, content=trickle())
    with codex_models.model_catalog("http://proxy", "token", "0.147.0", "fable") as path:
        assert path is None
    assert len(chunks) < len(body)


@dataclass
class _FakeCodexConfig:
    cwd: str
    env: dict
    config_overrides: tuple
    client_name: str
    client_title: str
    client_version: str = "0.147.0"


def _install_fake_codex_sdk(*, monkeypatch, client: type) -> None:
    """Stand in for the Codex SDK with ``client``, and turn off the steps of a
    session start that need a real app-server."""
    sdk = ModuleType("openai_codex.client")
    sdk.CodexConfig = _FakeCodexConfig
    sdk.CodexClient = client
    monkeypatch.setitem(sys.modules, "openai_codex.client", sdk)
    monkeypatch.setattr(codex.CodexEngineSession, "_register_skill_roots", lambda self: None)
    monkeypatch.setattr(codex.CodexEngineSession, "_route_global_notifications", lambda self: None)
    monkeypatch.setattr(codex.CodexEngineSession, "_app_server_pid", lambda self: None)
    monkeypatch.setattr(codex, "terminate_descendants", lambda pid: None)


class _FakeCodexStart(NamedTuple):
    session: codex.CodexEngineSession
    #: The config overrides of each app-server start, parsed.
    started: list[dict]
    #: The params of each thread_start.
    thread_params: list[dict]


def _start_fake_codex_session(*, monkeypatch, tmp_path: Path) -> _FakeCodexStart:
    """Start a local workspace session on the fake Codex SDK, and record what
    it asks the app-server for."""
    started: list[dict] = []
    thread_params: list[dict] = []

    class FakeClient:
        def __init__(self, config, approval_handler):
            self.config = config

        def start(self):
            started.append(tomllib.loads("\n".join(self.config.config_overrides)))

        def initialize(self):
            pass

        def thread_start(self, params):
            thread_params.append(params)
            return SimpleNamespace(thread=SimpleNamespace(id="thread"))

        def close(self):
            pass

    _install_fake_codex_sdk(monkeypatch=monkeypatch, client=FakeClient)
    session = codex.CodexEngineSession(
        cowork_root=tmp_path, workspace=tmp_path,
        config=EngineSessionConfig(
            model="fable", permission_mode=PermissionMode.workspace, inference_api_key="session-inference-token",
        ),
        credentials=EngineCredentials(minds_url="https://upstream", minds_api_key="real-secret"),
        existing_session_id=None, approval_handler=lambda *args: {},
    )
    return _FakeCodexStart(session=session, started=started, thread_params=thread_params)


@pytest.mark.parametrize("existing_session_id", [None, "existing-thread"])
@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("failure", [None, "start", "initialize", "thread"])
def test_session_loads_catalog_before_start_and_cleans_up(
    monkeypatch, tmp_path, catalog, existing_session_id, remote, failure,
):
    requests = mock_catalog(monkeypatch, catalog)
    calls = []
    paths = []

    class FakeClient:
        def __init__(self, config, approval_handler):
            self.config = config

        def start(self):
            overrides = tomllib.loads("\n".join(self.config.config_overrides))
            path = Path(overrides["model_catalog_json"])
            paths.append(path)
            assert json.loads(path.read_text())["models"][0]["slug"] == "fable"
            assert overrides["model_auto_compact_token_limit"] == codex_config.auto_compact_token_limit()
            assert "real-secret" not in str(self.config)
            calls.append("start")
            if failure == "start":
                raise RuntimeError("startup failed")

        def initialize(self):
            if failure == "initialize":
                raise RuntimeError("startup failed")

        def thread_start(self, params):
            assert params["approvalsReviewer"] == "auto_review"
            calls.append("thread_start")
            if failure == "thread":
                raise RuntimeError("startup failed")
            return SimpleNamespace(thread=SimpleNamespace(id="thread"))

        def thread_resume(self, session_id, params):
            assert session_id == existing_session_id
            assert params["approvalsReviewer"] == "auto_review"
            calls.append("thread_resume")
            if failure == "thread":
                raise RuntimeError("startup failed")
            return SimpleNamespace(thread=SimpleNamespace(id=session_id))

        def close(self):
            assert paths[0].exists()
            calls.append("close")

    _install_fake_codex_sdk(monkeypatch=monkeypatch, client=FakeClient)
    # A local session's key is the inference capability token
    # RuntimeManager.open_locked mints for it; a remote one's is the lease's.
    config = EngineSessionConfig(
        model="fable", permission_mode=PermissionMode.workspace,
        inference_base_url="https://gateway/inference" if remote else "",
        inference_api_key="scoped-token" if remote else "session-inference-token",
    )

    def open_session():
        return codex.CodexEngineSession(
            cowork_root=tmp_path, workspace=tmp_path, config=config,
            credentials=EngineCredentials(minds_url="https://upstream", minds_api_key="real-secret"),
            existing_session_id=existing_session_id, approval_handler=lambda *args: {},
        )

    if failure:
        with pytest.raises(RuntimeError, match="startup failed"):
            open_session()
    else:
        session = open_session()
        assert paths[0].exists()
        assert calls == ["start", "thread_resume" if existing_session_id else "thread_start"]
        session.close()
        session.close()
    assert calls[-1] == "close"
    assert not paths[0].exists()
    token = "scoped-token" if remote else "session-inference-token"
    assert requests[0].headers["Authorization"] == f"Bearer {token}"
    assert requests[0].url.host == ("gateway" if remote else "127.0.0.1")


def test_session_starts_on_fallback_metadata_for_unlisted_model(monkeypatch, tmp_path, catalog):
    catalog["models"][0]["slug"] = "fable-alias"
    mock_catalog(monkeypatch, catalog)
    start = _start_fake_codex_session(monkeypatch=monkeypatch, tmp_path=tmp_path)
    assert "model_catalog_json" not in start.started[0]
    # Only the catalog points the reviewer at a served model, so without it an
    # Approve for me task asks the person rather than failing every review.
    assert start.thread_params[0]["approvalsReviewer"] == "user"
    assert start.session._approvals_reviewer == "user"
    start.session.close()


def test_session_tells_the_person_once_that_approvals_come_to_them(monkeypatch, tmp_path):
    mock_catalog(monkeypatch, {"error": "upstream error"}, 500)
    session = _start_fake_codex_session(monkeypatch=monkeypatch, tmp_path=tmp_path).session
    monkeypatch.setattr(session._client, "next_turn_notification", lambda turn_id: SimpleNamespace(
        method="turn/completed", payload={"turn": {"id": turn_id, "status": "completed"}},
    ), raising=False)
    monkeypatch.setattr(session._client, "unregister_turn_notifications", lambda turn_id: None, raising=False)
    monkeypatch.setattr(session, "_reap_turn_commands", lambda: None)

    def notices(turn_id):
        return [event.turn_id for event in session.events(turn_id) if event.title == "Approvals will come to you"]

    assert notices("turn-1") == ["turn-1"]
    assert notices("turn-2") == []
    session.close()


def test_session_keeps_the_reviewer_on_a_saved_catalog(monkeypatch, tmp_path, catalog):
    mock_responses(monkeypatch, httpx.Response(200, json=catalog), httpx.Response(503, json={}))
    first = _start_fake_codex_session(monkeypatch=monkeypatch, tmp_path=tmp_path)
    first.session.close()
    second = _start_fake_codex_session(monkeypatch=monkeypatch, tmp_path=tmp_path)
    assert "model_catalog_json" in second.started[0]
    assert second.thread_params[0]["approvalsReviewer"] == "auto_review"
    assert not second.session._reviewer_notice_pending
    second.session.close()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
@pytest.mark.parametrize("left_by_an_earlier_start", [False, True])
def test_a_session_start_leaves_codex_home_open_to_this_user_alone(
    monkeypatch, tmp_path, catalog, left_by_an_earlier_start,
):
    """Codex's shell snapshot under codex-home records the session's
    inference token, so each start leaves the home 0700: a new one, and one
    an earlier start created with the default mode."""
    mock_catalog(monkeypatch, catalog)
    home = codex_config.persistent_home(tmp_path)
    if left_by_an_earlier_start:
        home.mkdir()
        home.chmod(0o755)
    start = _start_fake_codex_session(monkeypatch=monkeypatch, tmp_path=tmp_path)
    try:
        assert start.session._config_path.parent == home
        assert stat.S_IMODE(home.stat().st_mode) == 0o700
    finally:
        start.session.close()
