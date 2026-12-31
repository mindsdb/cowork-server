"""POST .../quick-edits (ENG-4227): the viewer's chat bar edits a draft directly.

anton's router and quick editor are faked with the contract's signatures
(``route_request(message, *, files, kind, base_url, api_key, ...)`` and
``run_quick_edit(folder, message, *, kind, llm, checker, history,
on_progress)``); the revision journal, the preview check broker and the route
are the real ones, on a real artifact folder.
"""

from __future__ import annotations

import asyncio
import base64
import json
import sys
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, SQLModel, create_engine

from _async_stub import awaitable
from cowork.api.v1.endpoints import artifact_quick_edit as quick_ep
from cowork.api.v1.endpoints import artifact_workspace as workspace_ep
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession, TenantScope
from cowork.preview_policy import preview_policy
from cowork.services import quick_edit as quick_edit_service
from cowork.services.artifact_identity import ensure_full_id
from cowork.services.artifact_metadata import ArtifactMetadata
from cowork.services.artifact_revisions import (
    create_agent_repair,
    current_source,
    list_revisions,
    record_quick_edit,
)
from cowork.services.quick_edit import AntonQuickEdit, Decisions, QuickEditBackend
from cowork.streaming.preview_checks import CHECK_ID_PREFIX, preview_checks

CONVERSATION = "33333333-3333-4333-8333-333333333333"
ORIGINAL = "<!doctype html><h1>Sales</h1>\n"
EDITED = "<!doctype html><h1 style=\"color:blue\">Sales</h1>\n"


_real_decisions_for_scope = quick_edit_service.decisions_for_scope
_real_resolve_backend = quick_edit_service.resolve_backend


# ── fakes for anton's API ────────────────────────────────────────────────


@dataclass
class RouteDecision:
    route: str
    confidence: float
    reason: str = "jev"
    ms: int = 12


@dataclass
class CheckResult:
    status: str
    channel: str = "preview"
    findings: list = field(default_factory=list)
    screenshot_b64: str | None = "aGVsbG8="
    ms: int = 0
    note: str = ""


@dataclass
class QuickEditResult:
    status: str
    changed: list[str]
    summary: str
    escalate_reason: str | None = None
    check: CheckResult | None = None
    rounds: int = 0
    llm_calls: int = 1
    ms: int = 5


class FakePreviewChecker:
    """anton's checker chain ending in the preview: asks the host's
    ``preview_checker(slug, timeout_s)`` and reads the answer."""

    def __init__(self, preview_checker, slug):
        self.ask = preview_checker
        self.slug = slug

    async def check(self, ws, changed):
        answer = await self.ask(self.slug, 10)
        if answer is None:
            return CheckResult("unverified", note="no open preview answered the check")
        return CheckResult(answer["status"], findings=[
            SimpleNamespace(kind=e["type"], message=e["message"], source=e.get("file") or None)
            for e in answer.get("errors") or []
        ])


@dataclass
class FakeAnton:
    """Records calls; ``edit`` decides what run_quick_edit does."""

    route: RouteDecision = field(default_factory=lambda: RouteDecision("edit", 0.93))
    edit: object = None
    # What answer_request does; None: this anton has no quick reply.
    answer: object = None
    route_calls: list = field(default_factory=list)
    edit_calls: list = field(default_factory=list)
    answer_calls: list = field(default_factory=list)

    async def route_request(self, message, *, files, kind, base_url, api_key, model="jev-1.13.0", timeout_s=3.0,
                            http=None, name="", description="", data="", history=None,
                            outline="", recent_changes=None, chat=None, allow_reply=False):
        self.route_calls.append(dict(message=message, files=files, kind=kind, base_url=base_url, api_key=api_key,
                                     model=model, name=name, description=description, data=data, history=history,
                                     outline=outline, recent_changes=recent_changes, chat=chat,
                                     allow_reply=allow_reply))
        return self.route

    async def answer_request(self, message, *, llm, name="", description="", data="", outline="",
                             recent_changes=None, history=None, chat=None, max_chars=1200,
                             role="planning", timeout_s=30.0):
        context = {k: v for k, v in dict(
            name=name, description=description, data=data, outline=outline,
            recent_changes=recent_changes, history=history, chat=chat, role=role, timeout_s=timeout_s,
        ).items() if v is not None}
        self.answer_calls.append(dict(message=message, llm=llm, **context))
        return await self.answer(message)

    async def run_quick_edit(self, folder, message, *, kind, llm, checker, history=None, on_progress=None, max_fix_rounds=2,
                             multi_file=None):
        self.edit_calls.append(dict(folder=folder, message=message, kind=kind, llm=llm, history=history,
                                    multi_file=multi_file))
        return await self.edit(folder, checker, on_progress)

    def api(self) -> AntonQuickEdit:
        checkers = SimpleNamespace(select_checker=lambda kind, *, slug, preview_checker: FakePreviewChecker(preview_checker, slug))
        workspace_cls = lambda folder, *, kind: SimpleNamespace(  # noqa: E731
            map=lambda: [SimpleNamespace(path=p.name, bytes=p.stat().st_size) for p in sorted(Path(folder).iterdir()) if p.is_file()]
        )
        return AntonQuickEdit(
            route_request=self.route_request,
            run_quick_edit=self.run_quick_edit,
            checkers=checkers,
            workspace_cls=workspace_cls,
            # anton's rule: a decisions model only on MindsHub here.
            describe_artifact=lambda folder: {
                "name": "Sales", "description": "Revenue by region", "data": "{rows: [...]}",
                "outline": "h1 Sales; section#unicorns (3 svg unicorns)",
            },
            route_extras=quick_edit_service.ROUTE_EXTRAS,
            decisions_available=lambda settings: settings.planning_provider == "minds-cloud",
            decisions_config=lambda settings: (
                ("https://hub.example/v1", settings.minds_api_key, "jev-1.13.0")
                if settings.planning_provider == "minds-cloud" else None
            ),
            answer_request=self.answer_request if self.answer is not None else None,
        )


async def answer_the_check(status="passed", errors=None):
    """The viewer: answer the first preview check that opens, as the web's
    POST /api/v1/artifacts/checks/{check_id} does."""
    for _ in range(500):
        for check_id in list(preview_checks._pending):
            preview_checks.submit(check_id, {"status": status, "errors": errors or [], "ms": 7})
            return
        await asyncio.sleep(0.01)


# ── fixtures ──────────────────────────────────────────────────────────────


@pytest.fixture
def artifact(tmp_path):
    folder = tmp_path / "sales-dashboard"
    folder.mkdir()
    metadata = {
        "id": "a1b2c3d4",
        "slug": "sales-dashboard",
        "createdAt": "2026-11-12T12:00:00+00:00",
        "name": "Sales",
        "type": "html-app",
        "primary": "index.html",
    }
    (folder / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (folder / "index.html").write_text(ORIGINAL, encoding="utf-8")
    artifact_id, metadata = ensure_full_id(folder, ArtifactMetadata.model_validate(metadata))
    return folder, metadata, artifact_id


# The real ZDR check; the autouse fixture stubs it off for every other test.
_REAL_ZDR_BLOCKS = quick_edit_service.zdr_blocks


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(quick_edit_service, "zdr_blocks", awaitable(lambda *_a, **_k: False))
    yield
    preview_checks.reset()
    quick_edit_service.quick_edit_locks.reset()
    get_app_settings.cache_clear()


@pytest.fixture
def client(monkeypatch):
    from cowork.server import create_app

    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    # No `with`: the app's startup (migrations) is not what these test.
    yield TestClient(create_app())


@pytest.fixture
def fake_anton(monkeypatch, artifact):
    folder, metadata, _ = artifact
    anton = FakeAnton()
    monkeypatch.setattr(quick_edit_service, "anton_quick_edit", lambda: anton.api())
    monkeypatch.setattr(
        quick_edit_service,
        "resolve_backend",
        awaitable(lambda *_a, **_k: QuickEditBackend(llm="the-llm", route_base_url="https://hub.example/v1", route_api_key="k")),
    )
    monkeypatch.setattr(
        quick_edit_service, "decisions_for_scope",
        awaitable(lambda anton, scope: ("the-user", Decisions(available=True, model="jev-1.13.0"))),
    )
    monkeypatch.setattr(quick_ep, "_owner_workspace", awaitable(lambda *_a: (None, folder, metadata, {"canEdit": True})))
    monkeypatch.setattr(
        workspace_ep, "_owner_workspace",
        awaitable(lambda *_a: (SimpleNamespace(project_id=None), folder, metadata, {"canEdit": True})),
    )
    monkeypatch.setattr(workspace_ep, "_sync_live_artifact", awaitable(lambda *_a, **_k: None))
    return anton


def events_of(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines() if not line.startswith(":"))
        if "event" in lines:
            out.append((lines["event"], json.loads(lines["data"])))
    return out


def post(client, artifact_id, **body):
    body.setdefault("message", "Make the title blue")
    return client.post(f"/api/v1/artifacts/workspace/project/{artifact_id}/quick-edits", json=body)


# ── happy path ────────────────────────────────────────────────────────────


def test_an_applied_edit_streams_route_progress_check_and_saves_one_revision(client, fake_anton, artifact):
    folder, metadata, artifact_id = artifact
    initial = current_source(folder, metadata, artifact_id)["revision"]

    async def edit(folder, checker, on_progress):
        on_progress({"stage": "reading"})
        (folder / "index.html").write_text(EDITED, encoding="utf-8")
        on_progress({"stage": "checking"})
        web = asyncio.ensure_future(answer_the_check("passed"))
        check = await checker.check(None, ["index.html"])
        await web
        return QuickEditResult("applied", ["index.html"], "Made the title blue.", check=check)

    fake_anton.edit = edit
    response = post(
        client, artifact_id,
        expectedRevisionId=initial["id"],
        history=[{"role": "user", "text": "Add a title"}, {"role": "assistant", "text": "Added."}],
    )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    events = events_of(response.text)
    names = [name for name, _ in events]
    assert names == ["route", "progress", "progress", "check_request", "done"]
    assert events[0][1] == {"route": "edit", "confidence": 0.93, "ms": events[0][1]["ms"], "reason": "jev"}
    assert [data["stage"] for name, data in events if name == "progress"] == ["reading", "checking"]
    check_request = events[3][1]
    assert check_request["check_id"].startswith(CHECK_ID_PREFIX)
    assert check_request["artifact_slug"] == folder.name
    assert check_request["timeout_s"] == 10

    done = events[-1][1]
    revisions = list_revisions(folder)
    assert len(revisions) == 2
    assert done["status"] == "applied"
    assert done["summary"] == "Made the title blue."
    assert done["revisionId"] == revisions[0]["id"]
    assert done["previousRevisionId"] == initial["id"]
    assert done["changed"] == ["index.html"]
    assert done["check"]["status"] == "passed"
    assert "screenshot_b64" not in done["check"]
    assert revisions[0]["summary"] == "Quick edit: Made the title blue."
    assert revisions[0]["baseRevisionId"] == initial["id"]

    # The router saw the message and the artifact's files; the editor got the
    # bar's thread and the caller's LLM.
    assert fake_anton.route_calls[0]["files"] == ["index.html", "metadata.json"]
    assert fake_anton.route_calls[0]["kind"] == "html-app"
    assert fake_anton.edit_calls[0]["llm"] == "the-llm"
    assert fake_anton.edit_calls[0]["history"][0] == {"role": "user", "text": "Add a title"}

    # Undo is the existing restore route.
    undo = client.post(
        f"/api/v1/artifacts/workspace/project/{artifact_id}/revisions/{done['previousRevisionId']}/restore",
        json={"expectedRevisionId": done["revisionId"]},
    )
    assert undo.status_code == 200, undo.text
    assert (folder / "index.html").read_text(encoding="utf-8") == ORIGINAL
    # The lock and the check are gone.
    assert not quick_edit_service.quick_edit_locks._held
    assert not preview_checks._pending


@pytest.mark.parametrize("on", [False, True])
def test_the_multi_file_switch_reaches_the_quick_editor(client, fake_anton, artifact, monkeypatch, on):
    """COWORK_MULTI_FILE_ARTIFACTS (ENG-5509) goes to anton's run_quick_edit
    as ``multi_file``; off, the keyword isn't sent at all."""
    folder, metadata, artifact_id = artifact
    initial = current_source(folder, metadata, artifact_id)["revision"]
    monkeypatch.setenv("COWORK_MULTI_FILE_ARTIFACTS", "true" if on else "false")
    get_app_settings.cache_clear()

    async def edit(folder, checker, on_progress):
        return QuickEditResult("no_change", [], "Nothing to change.")

    fake_anton.edit = edit
    response = post(client, artifact_id, expectedRevisionId=initial["id"])

    assert response.status_code == 200, response.text
    assert fake_anton.edit_calls[0]["multi_file"] is (True if on else None)


def test_the_editor_and_its_checks_get_the_preview_policy(client, fake_anton, artifact, monkeypatch):
    """An anton without the keyword gets none, which every other test here covers."""
    _folder, _metadata, artifact_id = artifact
    parser = ModuleType("anton.core.artifacts.preview_policy")
    parser.parse_preview_policy = lambda value: ("parsed", value)
    monkeypatch.setitem(sys.modules, "anton.core.artifacts.preview_policy", parser)
    got = {}

    async def run_quick_edit(folder, message, *, preview_policy=None, **_):
        got["editor"] = preview_policy
        return QuickEditResult("no_change", [], "Nothing to change.")

    def select_checker(kind, *, slug, preview_checker, preview_policy=None):
        got["checks"] = preview_policy
        return FakePreviewChecker(preview_checker, slug)

    api = replace(
        fake_anton.api(), run_quick_edit=run_quick_edit, checkers=SimpleNamespace(select_checker=select_checker),
    )
    monkeypatch.setattr(quick_edit_service, "anton_quick_edit", lambda: api)
    response = post(client, artifact_id)

    assert response.status_code == 200, response.text
    assert got == {"editor": ("parsed", preview_policy()), "checks": ("parsed", preview_policy())}


def test_the_editors_checks_get_the_desktops_page_checker(client, fake_anton, artifact, monkeypatch):
    _folder, _metadata, artifact_id = artifact
    got = []

    def select_checker(kind, *, slug, preview_checker, page_checker=None):
        got.append(page_checker)
        return FakePreviewChecker(preview_checker, slug)

    monkeypatch.setattr(
        quick_ep, "page_checker_kwargs",
        lambda target: {"page_checker": "the app's browser"} if target is select_checker else {},
    )
    api = replace(fake_anton.api(), checkers=SimpleNamespace(select_checker=select_checker))
    monkeypatch.setattr(quick_edit_service, "anton_quick_edit", lambda: api)
    response = post(client, artifact_id)

    assert response.status_code == 200, response.text
    assert got == ["the app's browser"]


def test_a_failed_preview_answer_reaches_done_with_its_findings(client, fake_anton, artifact):
    _folder, _metadata, artifact_id = artifact

    async def edit(folder, checker, on_progress):
        (folder / "index.html").write_text(EDITED, encoding="utf-8")
        web = asyncio.ensure_future(answer_the_check("failed", [{"type": "error", "message": "x is undefined", "file": "index.html", "line": 3, "url": ""}]))
        check = await checker.check(None, ["index.html"])
        await web
        return QuickEditResult("applied", ["index.html"], "Made the title blue.", check=check)

    fake_anton.edit = edit
    done = events_of(post(client, artifact_id).text)[-1][1]
    assert done["check"]["status"] == "failed"
    assert done["check"]["findings"] == [{"kind": "error", "message": "x is undefined", "source": "index.html"}]


def test_an_applied_edit_joins_the_artifacts_conversation_group(client, fake_anton, artifact, monkeypatch):
    folder, _metadata, artifact_id = artifact
    recorded = []

    async def record(scope, **kw):
        recorded.append(kw)
        return True

    monkeypatch.setattr(quick_edit_service, "record_quick_edit_in_conversation", record)

    async def edit(folder, checker, on_progress):
        (folder / "index.html").write_text(EDITED, encoding="utf-8")
        return QuickEditResult("applied", ["index.html"], "Made the title blue.")

    fake_anton.edit = edit
    done = events_of(post(client, artifact_id, conversationId=CONVERSATION).text)[-1][1]
    assert done["status"] == "applied"
    assert len(recorded) == 1
    kw = recorded[0]
    assert str(kw["conversation_id"]) == CONVERSATION
    assert (kw["artifact_id"], kw["artifact_slug"], kw["artifact_title"]) == (artifact_id, folder.name, "Sales")
    entry = kw["edit"]
    assert entry["editId"] == done["editId"] and entry["revisionId"] == done["revisionId"]
    assert (entry["request"], entry["summary"], entry["changed"], entry["undone"]) == (
        "Make the title blue", "Made the title blue.", ["index.html"], False,
    )
    assert entry["at"].endswith("+00:00")


# ── the other outcomes ───────────────────────────────────────────────────


def test_the_agent_route_ends_the_stream_without_editing(client, fake_anton, artifact):
    folder, _metadata, artifact_id = artifact
    fake_anton.route = RouteDecision("agent", 0.97)
    fake_anton.edit = None  # would raise if called

    events = events_of(post(client, artifact_id, conversationId=CONVERSATION).text)

    assert [name for name, _ in events] == ["route", "done"]
    assert events[0][1]["route"] == "agent"
    assert events[1][1] == {
        "status": "agent", "summary": "", "revisionId": None, "previousRevisionId": None,
        "changed": [], "check": None, "editId": None, "undoable": False, "published": None, "ms": events[1][1]["ms"],
    }
    assert fake_anton.edit_calls == []
    assert (folder / "index.html").read_text(encoding="utf-8") == ORIGINAL


def test_force_route_skips_the_router(client, fake_anton, artifact):
    _folder, _metadata, artifact_id = artifact
    events = events_of(post(client, artifact_id, forceRoute="agent").text)
    assert events[0][1]["route"] == "agent" and events[0][1]["confidence"] == 1.0
    assert fake_anton.route_calls == []


def test_without_a_decision_endpoint_the_message_goes_to_the_agent(client, fake_anton, artifact, monkeypatch):
    _folder, _metadata, artifact_id = artifact
    monkeypatch.setattr(quick_edit_service, "resolve_backend", awaitable(lambda *_a, **_k: QuickEditBackend(llm="the-llm")))
    events = events_of(post(client, artifact_id).text)
    assert events[0][1]["route"] == "agent"
    assert events[0][1]["reason"] == "no_decisions_model"
    assert events[-1][1]["status"] == "agent"
    assert fake_anton.route_calls == []


@pytest.mark.parametrize("force", [None, "edit"])
def test_no_decisions_model_goes_straight_to_the_chat(client, fake_anton, artifact, monkeypatch, force):
    """A person on their own OpenAI or Anthropic keys has no decisions model:
    neither Jev, nor the LLM, nor the editor runs, even with the edit forced."""
    folder, _metadata, artifact_id = artifact
    monkeypatch.setattr(
        quick_edit_service, "decisions_for_scope", awaitable(lambda anton, scope: (None, Decisions(False))),
    )
    backends = []
    monkeypatch.setattr(quick_edit_service, "resolve_backend", awaitable(lambda *a: backends.append(a)))
    fake_anton.edit = None

    events = events_of(post(client, artifact_id, **({"forceRoute": force} if force else {})).text)

    assert events[0] == ("route", {"route": "agent", "confidence": 1.0, "ms": 0, "reason": "no_decisions_model"})
    assert [name for name, _ in events] == ["route", "done"]
    assert events[1][1]["status"] == "agent"
    assert fake_anton.route_calls == [] and fake_anton.edit_calls == [] and backends == []
    assert (folder / "index.html").read_text(encoding="utf-8") == ORIGINAL


def test_zdr_sends_the_message_to_the_chat_without_asking_jev(client, fake_anton, artifact, monkeypatch):
    """Under ZDR MindsHub refuses Jev, so neither Jev nor the editor runs."""
    folder, _metadata, artifact_id = artifact
    asked = []

    async def zdr_blocks(decisions, **kwargs):
        asked.append(kwargs["org_bearer"])
        return True

    monkeypatch.setattr(quick_edit_service, "zdr_blocks", zdr_blocks)
    fake_anton.edit = None

    events = events_of(client.post(
        f"/api/v1/artifacts/workspace/project/{artifact_id}/quick-edits",
        json={"message": "Make the title blue"}, headers={"Authorization": "Bearer caller-token"},
    ).text)

    assert events[0] == ("route", {"route": "agent", "confidence": 1.0, "ms": 0, "reason": "zdr_on"})
    assert [name for name, _ in events] == ["route", "done"]
    assert fake_anton.route_calls == [] and fake_anton.edit_calls == []
    assert asked == ["caller-token"]
    assert (folder / "index.html").read_text(encoding="utf-8") == ORIGINAL


@pytest.mark.parametrize(("decisions", "read", "blocked"), [
    (Decisions(True, model="jev"), True, True),
    (Decisions(True, model="jev", base_url="https://api.mindshub.ai/v1", api_key="k"), True, True),
    (Decisions(True, model="jev", base_url="https://api.mindshub.ai/v1", api_key="k"), False, False),
    (Decisions(True, model="jev", base_url="https://api.mindshub.ai/v1", api_key="k"), RuntimeError("down"), True),
    (Decisions(True, model="own", base_url="https://own.example/v1", api_key="k"), True, False),
    (Decisions(False), True, False),
])
async def test_zdr_blocks_only_jev_on_mindshub(monkeypatch, decisions, read, blocked):
    from cowork.services import mindshub_zdr

    async def zdr_on_for(**kwargs):
        if isinstance(read, Exception):
            raise read
        return read

    monkeypatch.setattr(mindshub_zdr, "zdr_on_for", zdr_on_for)
    assert await _REAL_ZDR_BLOCKS(decisions, scope=LOCAL_SCOPE, user=None) is blocked


@pytest.mark.parametrize(("decisions", "zdr_on", "reason"), [
    (Decisions(False), False, "no_decisions_model"),
    (Decisions(True, model="jev"), True, "zdr_on"),
    (Decisions(True, model="jev"), False, None),
])
async def test_decisions_to_ask_says_why_the_decisions_model_cant_be_asked(monkeypatch, decisions, zdr_on, reason):
    """The one resolution the bar and the voice call's operator share."""
    seen = []

    async def zdr_blocks(decisions, **kwargs):
        seen.append(kwargs["org_bearer"])
        return zdr_on

    monkeypatch.setattr(quick_edit_service, "decisions_for_scope", awaitable(lambda a, s: ("user", decisions)))
    monkeypatch.setattr(quick_edit_service, "zdr_blocks", zdr_blocks)

    user, got, blocked = await quick_edit_service.decisions_to_ask(None, LOCAL_SCOPE, org_bearer="caller")

    assert (user, got, blocked) == ("user", decisions, reason)
    assert seen == ([] if not decisions.available else ["caller"])


def test_an_organization_that_turned_jev_off_has_no_decisions():
    from cowork.common.settings.user_settings import Provider, UserSettings

    user = UserSettings(planning_provider=Provider.MINDS_CLOUD, minds_api_key="k", jev_decisions_enabled=False)
    assert quick_edit_service.decisions_for(FakeAnton().api(), user).available is False


def test_on_mindshub_the_router_gets_anton_s_decisions_model(client, fake_anton, artifact):
    _folder, _metadata, artifact_id = artifact
    fake_anton.route = RouteDecision("agent", 0.6, reason="uncertain")
    events = events_of(post(client, artifact_id, history=[{"role": "user", "text": "Add a title"}]).text)
    call = fake_anton.route_calls[0]
    assert call["model"] == "jev-1.13.0"
    # The artifact's context (anton's describe_artifact) and the bar's thread.
    assert (call["name"], call["description"], call["data"]) == ("Sales", "Revenue by region", "{rows: [...]}")
    assert call["history"] == [{"role": "user", "text": "Add a title"}]
    assert events[0][1]["reason"] == "uncertain"


@pytest.mark.parametrize(
    "provider,key,expected",
    [("minds_cloud", "minds_api_key", True), ("anthropic", "anthropic_api_key", False), ("openai", "openai_api_key", False)],
)
def test_decisions_are_read_from_anton_settings_built_like_a_turn(provider, key, expected):
    from cowork.common.settings.user_settings import Provider, UserSettings

    user = UserSettings(planning_provider=Provider(provider), **{key: "k"})
    decisions = quick_edit_service.decisions_for(FakeAnton().api(), user)
    assert decisions.available is expected
    assert decisions.model == ("jev-1.13.0" if expected else None)


def test_an_anton_without_the_decisions_check_has_no_decisions():
    from cowork.common.settings.user_settings import Provider, UserSettings

    api = FakeAnton().api()
    bare = AntonQuickEdit(route_request=api.route_request, run_quick_edit=api.run_quick_edit, checkers=None, workspace_cls=None)
    user = UserSettings(planning_provider=Provider.MINDS_CLOUD, minds_api_key="k")
    assert quick_edit_service.decisions_for(bare, user).available is False
    assert quick_edit_service.decisions_for(None, user).available is False


@pytest.mark.parametrize("status", ["escalate", "failed", "noop"])
def test_an_edit_that_did_not_apply_saves_no_revision(client, fake_anton, artifact, status):
    folder, metadata, artifact_id = artifact
    current_source(folder, metadata, artifact_id)

    async def edit(folder, checker, on_progress):
        # anton restores the folder on escalate and failed; noop wrote nothing.
        return QuickEditResult(status, [], "This needs the sales data.", escalate_reason="needs data" if status == "escalate" else None)

    fake_anton.edit = edit
    done = events_of(post(client, artifact_id).text)[-1][1]

    assert done["status"] == status
    assert done["summary"] == "This needs the sales data."
    assert done["revisionId"] is None and done["previousRevisionId"] is None
    assert len(list_revisions(folder)) == 1
    assert (folder / "index.html").read_text(encoding="utf-8") == ORIGINAL


def test_an_edit_past_its_time_is_cancelled_and_reported_failed(client, fake_anton, artifact, monkeypatch):
    folder, _metadata, artifact_id = artifact
    monkeypatch.setattr(quick_ep, "EDIT_TIMEOUT_S", 0.2)
    cancelled = []

    async def edit(folder, checker, on_progress):
        (folder / "index.html").write_text(EDITED, encoding="utf-8")
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            (folder / "index.html").write_text(ORIGINAL, encoding="utf-8")  # anton restores
            cancelled.append(True)
            raise

    fake_anton.edit = edit
    done = events_of(post(client, artifact_id).text)[-1][1]
    assert done["status"] == "failed"
    assert cancelled == [True]
    assert (folder / "index.html").read_text(encoding="utf-8") == ORIGINAL


def test_an_editor_crash_is_an_error_event(client, fake_anton, artifact):
    _folder, _metadata, artifact_id = artifact

    async def edit(folder, checker, on_progress):
        raise RuntimeError("provider exploded with a secret in it")

    fake_anton.edit = edit
    events = events_of(post(client, artifact_id).text)
    assert events[-1][0] == "error"
    assert "secret" not in events[-1][1]["message"]
    assert not quick_edit_service.quick_edit_locks._held


# ── refusals before the stream ───────────────────────────────────────────


def test_a_second_quick_edit_on_the_same_artifact_is_409(client, fake_anton, artifact):
    _folder, _metadata, artifact_id = artifact
    assert quick_edit_service.quick_edit_locks.acquire(quick_ep._lock_key(LOCAL_SCOPE, artifact_id))
    response = post(client, artifact_id)
    assert response.status_code == 409
    assert response.json()["detail"]["reason"] == "quick_edit_running"


def test_a_pending_agent_repair_is_409(client, fake_anton, artifact):
    folder, metadata, artifact_id = artifact
    head = current_source(folder, metadata, artifact_id)["revision"]["id"]
    repair = create_agent_repair(
        folder, metadata, artifact_id, expected_revision_id=head, comment_thread_id="thread-1",
        selector=None, thread=[{"text": "Fix"}], conversation_id=CONVERSATION,
    )["repair"]

    response = post(client, artifact_id, expectedRevisionId=head)

    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["reason"] == "repair_pending"
    assert detail["repairId"] == repair["id"]
    assert detail["commentThreadId"] == "thread-1"
    # Refused before anything ran, and the lock is free again.
    assert fake_anton.route_calls == []
    assert not quick_edit_service.quick_edit_locks._held


def test_a_stale_revision_is_409_in_the_draft_puts_shape(client, fake_anton, artifact):
    folder, metadata, artifact_id = artifact
    head = current_source(folder, metadata, artifact_id)["revision"]
    response = post(client, artifact_id, expectedRevisionId="not-the-head")
    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["currentRevision"]["id"] == head["id"]
    assert set(detail) == {"message", "currentRevision"}
    assert fake_anton.route_calls == []
    assert not quick_edit_service.quick_edit_locks._held


def test_without_anton_support_the_route_is_501_and_the_capability_false(client, artifact, monkeypatch):
    # An anton without the quick editor: hide its modules from the import, so
    # this holds whichever anton is installed.
    import sys

    folder, metadata, artifact_id = artifact
    monkeypatch.setattr(quick_ep, "_owner_workspace", awaitable(lambda *_a: (None, folder, metadata, {"canEdit": True})))
    monkeypatch.setitem(sys.modules, "anton.core.artifact_editor.quick", None)
    monkeypatch.setitem(sys.modules, "anton.core.artifact_editor.router", None)
    assert quick_edit_service.anton_quick_edit() is None

    response = post(client, artifact_id)

    assert response.status_code == 501
    assert quick_edit_service.quick_edit_available() is False


def test_the_setting_turns_quick_edits_off(client, fake_anton, artifact, monkeypatch):
    _folder, _metadata, artifact_id = artifact
    monkeypatch.setenv("COWORK_QUICK_EDIT_ENABLED", "false")
    get_app_settings.cache_clear()
    assert post(client, artifact_id).status_code == 501
    assert quick_edit_service.quick_edit_available() is False


async def test_the_capability_follows_the_agent_permissions_and_support(monkeypatch):
    async def allowed(scope, permission):
        return True

    monkeypatch.setattr(workspace_ep, "has_product_permission", allowed)
    caps = {"canEdit": True, "canAddressWithAgent": True, "canResolveComments": True}
    monkeypatch.setattr(workspace_ep, "quick_edit_available", lambda: True)
    monkeypatch.setattr(workspace_ep, "direct_edit_available", awaitable(lambda scope, **_: True))
    current = await workspace_ep._current_capabilities(LOCAL_SCOPE, caps)
    assert (current["canQuickEdit"], current["quickEditDirect"]) == (True, True)
    # No decisions model: the bar still shows, as a shortcut into the chat.
    monkeypatch.setattr(workspace_ep, "direct_edit_available", awaitable(lambda scope, **_: False))
    current = await workspace_ep._current_capabilities(LOCAL_SCOPE, caps)
    assert (current["canQuickEdit"], current["quickEditDirect"]) == (True, False)
    monkeypatch.setattr(workspace_ep, "quick_edit_available", lambda: False)
    assert (await workspace_ep._current_capabilities(LOCAL_SCOPE, caps))["canQuickEdit"] is False
    monkeypatch.setattr(workspace_ep, "quick_edit_available", lambda: True)
    reviewer = {"canEdit": False, "canAddressWithAgent": False, "canResolveComments": False}
    assert (await workspace_ep._current_capabilities(LOCAL_SCOPE, reviewer))["canQuickEdit"] is False


@pytest.mark.parametrize(("blocked", "direct"), [(False, True), (True, False)])
async def test_under_zdr_the_bar_does_not_offer_direct_edits(monkeypatch, blocked, direct):
    """Under ZDR MindsHub refuses Jev, so the bar sends messages straight to the chat."""
    monkeypatch.setattr(quick_edit_service, "anton_quick_edit", lambda: FakeAnton().api())
    monkeypatch.setattr(
        quick_edit_service, "decisions_for_scope",
        awaitable(lambda anton, scope: ("the-user", Decisions(available=True, model="jev"))),
    )
    asked = []

    async def zdr_blocks(decisions, **kwargs):
        asked.append((kwargs["user"], kwargs["org_bearer"]))
        return blocked

    monkeypatch.setattr(quick_edit_service, "zdr_blocks", zdr_blocks)
    assert await quick_edit_service.direct_edit_available(LOCAL_SCOPE, org_bearer="caller-token") is direct
    assert asked == [("the-user", "caller-token")]


async def test_the_capability_reads_zdr_as_the_caller(monkeypatch):
    async def allowed(scope, permission):
        return True

    monkeypatch.setattr(workspace_ep, "has_product_permission", allowed)
    monkeypatch.setattr(workspace_ep, "quick_edit_available", lambda: True)
    asked = []

    async def direct(scope, *, org_bearer=""):
        asked.append(org_bearer)
        return False

    monkeypatch.setattr(workspace_ep, "direct_edit_available", direct)
    caps = {"canEdit": True, "canAddressWithAgent": True, "canResolveComments": True}
    current = await workspace_ep._current_capabilities(LOCAL_SCOPE, caps, org_bearer="caller-token")
    assert current["quickEditDirect"] is False
    assert asked == ["caller-token"]


async def test_permissions_are_checked_in_the_agent_repair_order(monkeypatch):
    from cowork.services import product_permissions as permissions

    calls = []

    async def allowed(scope, permission):
        calls.append(permission)
        return permission == "artifact.manage"

    monkeypatch.setattr(permissions, "has_product_permission", allowed)
    org = TenantScope(org_mode=True, org_id="org", user_id="user")
    with pytest.raises(permissions.ProductPermissionDenied):
        await quick_ep.quick_edit_artifact(
            "project", "artifact", quick_ep._QuickEditBody(message="x"), SimpleNamespace(), org,
        )
    assert calls == ["artifact.manage", "product.execute"]


# ── the client going away ────────────────────────────────────────────────


async def test_a_client_that_goes_away_cancels_the_edit_and_frees_the_artifact(artifact, monkeypatch):
    folder, metadata, artifact_id = artifact
    started = asyncio.Event()
    restored = []

    async def edit(folder, checker, on_progress):
        (folder / "index.html").write_text(EDITED, encoding="utf-8")
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            (folder / "index.html").write_text(ORIGINAL, encoding="utf-8")  # anton restores
            restored.append(True)
            raise

    anton = FakeAnton(edit=edit)
    monkeypatch.setattr(quick_ep, "_DISCONNECT_POLL_S", 0.05)
    monkeypatch.setattr(quick_edit_service, "decisions_for_scope", awaitable(lambda a, s: (None, Decisions(True))))
    key = quick_ep._lock_key(LOCAL_SCOPE, artifact_id)
    assert quick_edit_service.quick_edit_locks.acquire(key)
    run = quick_ep.QuickEditRun(
        anton=anton.api(), scope=LOCAL_SCOPE, folder=folder, metadata=metadata, artifact_id=artifact_id,
        body=quick_ep._QuickEditBody(message="Make the title blue"), source_path="index.html",
        base_revision_id="rev", started=0.0, lock_key=key,
        resolve_backend=awaitable(lambda *_a, **_k: QuickEditBackend(llm="llm", route_base_url="https://h/v1", route_api_key="k")),
    )

    class Request:
        async def is_disconnected(self):
            return started.is_set()

    frames = [frame async for frame in quick_ep.quick_edit_events(run, Request())]

    assert [name for name, _ in events_of("".join(frames))] == ["route"]
    assert restored == [True]
    assert (folder / "index.html").read_text(encoding="utf-8") == ORIGINAL
    assert not quick_edit_service.quick_edit_locks.held(key)
    assert len(list_revisions(folder)) == 0


async def test_a_closed_response_body_cancels_the_edit_too(artifact, monkeypatch):
    """Starlette closes the body generator when the send fails."""
    folder, metadata, artifact_id = artifact
    monkeypatch.setattr(quick_edit_service, "decisions_for_scope", awaitable(lambda a, s: (None, Decisions(True))))
    restored = []

    async def edit(folder, checker, on_progress):
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            restored.append(True)
            raise

    key = quick_ep._lock_key(LOCAL_SCOPE, artifact_id)
    quick_edit_service.quick_edit_locks.acquire(key)
    run = quick_ep.QuickEditRun(
        anton=FakeAnton(edit=edit).api(), scope=LOCAL_SCOPE, folder=folder, metadata=metadata,
        artifact_id=artifact_id, body=quick_ep._QuickEditBody(message="x"), source_path="index.html",
        base_revision_id="rev", started=0.0, lock_key=key,
        resolve_backend=awaitable(lambda *_a, **_k: QuickEditBackend(llm="llm", route_base_url="https://h/v1", route_api_key="k")),
    )

    class Request:
        async def is_disconnected(self):
            return False

    body = quick_ep.quick_edit_events(run, Request())
    assert (await body.__anext__()).startswith("event: route")
    await asyncio.sleep(0.05)
    await body.aclose()
    assert restored == [True]
    assert not quick_edit_service.quick_edit_locks.held(key)


# ── the preview check answer, authorized against the quick edit's owner ──


@pytest.mark.parametrize(
    "org,user,expected",
    [
        ("6ba7b810-9dad-11d1-80b4-00c04fd430c8", "11111111-1111-1111-1111-111111111111", 200),
        ("6ba7b810-9dad-11d1-80b4-00c04fd430c8", "22222222-2222-2222-2222-222222222222", 404),
        ("0f7f0b6a-3f0f-4c58-9e0c-6dbb3ac0f0a1", "11111111-1111-1111-1111-111111111111", 404),
    ],
)
async def test_a_quick_edit_check_is_answered_only_by_its_owner(monkeypatch, org, user, expected):
    """No turn holds a quick edit's check: the existing answer endpoint
    authorizes it against the request that opened it."""
    from cowork.server import create_app
    from cowork.streaming.turn_index import TurnOwner

    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    monkeypatch.setenv("COWORK_IDENTITY_ENFORCE", "audit")
    get_app_settings.cache_clear()
    owner = TurnOwner(org_id="6ba7b810-9dad-11d1-80b4-00c04fd430c8", user_id="11111111-1111-1111-1111-111111111111")
    check_id, future = preview_checks.open("quick-edit:abc", owner=owner)

    response = TestClient(create_app()).post(
        f"/api/v1/artifacts/checks/{check_id}",
        json={"status": "passed"},
        headers={"X-Organization-Id": org, "X-User-Id": user},
    )

    assert response.status_code == expected, response.text
    assert future.done() is (expected == 200)


def test_the_owner_rule_matches_turns(monkeypatch):
    from cowork.api.v1.endpoints.responses import _owner_matches
    from cowork.streaming.turn_index import TurnOwner

    owner = TurnOwner(org_id="org-1", user_id="user-1")
    assert _owner_matches(owner, TenantScope(org_mode=True, org_id="org-1", user_id="user-1"))
    assert not _owner_matches(owner, TenantScope(org_mode=True, org_id="org-1", user_id="user-2"))
    assert not _owner_matches(owner, TenantScope(org_mode=True, org_id="org-2", user_id="user-1"))


async def test_the_broker_files_a_quick_edit_check_under_its_owner():
    from cowork.streaming.turn_index import TurnOwner

    owner = TurnOwner(org_id="o", user_id="u")
    check_id, _future = preview_checks.open("quick-edit:abc", owner=owner)
    assert preview_checks.conversation_of(check_id) == "quick-edit:abc"
    assert preview_checks.owner_of(check_id) == owner
    turn_check, _ = preview_checks.open("conv-1")
    assert preview_checks.owner_of(turn_check) is None


# ── the revision journal ─────────────────────────────────────────────────


def test_a_viewer_capture_of_the_edit_is_relabelled_not_duplicated(artifact):
    folder, metadata, artifact_id = artifact
    base = current_source(folder, metadata, artifact_id)["revision"]["id"]
    (folder / "index.html").write_text(EDITED, encoding="utf-8")
    # The viewer reloaded mid-edit: its read captured the write.
    captured = current_source(folder, metadata, artifact_id)["revision"]
    assert captured["summary"] == "Captured current draft"

    recorded = record_quick_edit(
        folder, metadata, artifact_id, rel_path="index.html", base_revision_id=base, summary="Blue title",
    )

    assert recorded["id"] == captured["id"]
    assert recorded["summary"] == "Quick edit: Blue title"
    assert recorded["actor"]["kind"] == "agent"
    assert len(list_revisions(folder)) == 2


def test_an_edit_that_left_the_source_alone_records_nothing(artifact):
    folder, metadata, artifact_id = artifact
    base = current_source(folder, metadata, artifact_id)["revision"]["id"]
    assert record_quick_edit(
        folder, metadata, artifact_id, rel_path="index.html", base_revision_id=base, summary="Styles only",
    ) is None
    assert len(list_revisions(folder)) == 1


# ── the conversation note ────────────────────────────────────────────────


@pytest.fixture
def db(tmp_path):
    from cowork.models.conversation import Conversation
    from cowork.models.project import Project

    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    SQLModel.metadata.create_all(engine)
    with Session(engine) as raw:
        session = ScopedSession(raw, LOCAL_SCOPE)
        project = Project(name="P", path=str(tmp_path / "p"))
        session.add(project)
        session.commit()
        session.refresh(project)
        conversation = Conversation(project_id=project.id, topic="t")
        session.add(conversation)
        session.commit()
        session.refresh(conversation)
        yield session, conversation


def _edit(n, edit_id=None, changed=("index.html",)):
    return quick_edit_service.quick_edit_entry(
        edit_id=edit_id or f"{n:032x}", request=f"change {n}", summary=f"Changed {n}.",
        changed=list(changed), revision_id=f"rev-{n}", model="sonnet",
    )


def _save(session, conversation, edit, artifact_id="art-1", slug="sales"):
    return quick_edit_service._save_group_edit(
        session, conversation_id=conversation.id, artifact_id=artifact_id, artifact_slug=slug,
        artifact_title="Sales", edit=edit,
    )


def _items(session, conversation):
    from cowork.services.conversations import ConversationService

    return ConversationService(session).get_messages(conversation.id)


def _group(item):
    return next(e for e in item["events"] if e.get("type") == quick_edit_service.QUICK_EDIT_GROUP_EVENT)


def test_consecutive_edits_are_one_group_message(db):
    session, conversation = db
    for n in (1, 2, 3):
        assert _save(session, conversation, _edit(n, changed=("index.html", "app.js") if n == 2 else ("index.html",)))

    items = _items(session, conversation)
    assert len(items) == 1
    item = items[0]
    assert (item["role"], item["harness"]) == ("assistant", quick_edit_service.QUICK_EDIT_HARNESS)
    group = _group(item)
    assert group["kind"] == "quick_edit_group"
    assert (group["artifactId"], group["artifactSlug"], group["artifactTitle"]) == ("art-1", "sales", "Sales")
    assert [e["request"] for e in group["edits"]] == ["change 1", "change 2", "change 3"]
    assert set(group["edits"][0]) == {"editId", "request", "summary", "changed", "revisionId", "at", "model", "undone"}
    assert item["content"] == (
        "Changes made directly in the viewer of artifact `sales`:\n"
        '1. Asked: "change 1" → Changed 1. (index.html)\n'
        '2. Asked: "change 2" → Changed 2. (index.html, app.js)\n'
        '3. Asked: "change 3" → Changed 3. (index.html)\n'
        "These are draft changes; nothing was published."
    )


def test_a_message_in_between_starts_a_new_group(db):
    from cowork.services.conversations import ConversationService

    session, conversation = db
    _save(session, conversation, _edit(1))
    ConversationService(session).save_user_message(conversation.id, "Now analyse Q3")
    _save(session, conversation, _edit(2))

    items = _items(session, conversation)
    assert [i["role"] for i in items] == ["assistant", "user", "assistant"]
    assert [len(_group(i)["edits"]) for i in (items[0], items[2])] == [1, 1]


def test_another_artifact_starts_a_new_group(db):
    session, conversation = db
    _save(session, conversation, _edit(1))
    _save(session, conversation, _edit(2), artifact_id="art-2", slug="costs")
    _save(session, conversation, _edit(3), artifact_id="art-2", slug="costs")

    items = _items(session, conversation)
    assert [(_group(i)["artifactId"], len(_group(i)["edits"])) for i in items] == [("art-1", 1), ("art-2", 2)]


def test_undo_marks_the_edit_and_rebuilds_the_text(db):
    session, conversation = db
    _save(session, conversation, _edit(1))
    _save(session, conversation, _edit(2))

    assert quick_edit_service._mark_undone(session, conversation_id=conversation.id, edit_id=f"{1:032x}")
    item = _items(session, conversation)[0]
    assert [e["undone"] for e in _group(item)["edits"]] == [True, False]
    assert '1. Asked: "change 1" → Changed 1. (index.html) (undone)' in item["content"]
    assert not quick_edit_service._mark_undone(session, conversation_id=conversation.id, edit_id="f" * 32)


def test_the_group_text_is_what_the_agent_replays(db):
    from cowork.services.conversations import ConversationService

    session, conversation = db
    _save(session, conversation, _edit(1))
    replay = ConversationService(session).get_replay_history(conversation.id, event_roles=("thinking",))
    assert [m.content for m in replay.messages][0].startswith("Changes made directly in the viewer of artifact `sales`:")
    # The structured event is for the app; it never reaches the model.
    assert replay.events == []


def test_no_group_is_written_while_a_turn_runs(db):
    from cowork.services.conversations import ConversationService

    session, conversation = db
    service = ConversationService(session)
    service.save_user_message(conversation.id, "Analyse sales", pending=True)
    assert not _save(session, conversation, _edit(1))
    assert len(service.get_ordered_messages(conversation.id, include_pending=True)) == 1


def test_no_group_in_a_conversation_the_caller_does_not_own(db):
    session, _conversation = db
    with pytest.raises(ValueError):
        quick_edit_service._save_group_edit(
            session, conversation_id=uuid.uuid4(), artifact_id="a", artifact_slug="s", artifact_title="", edit=_edit(1),
        )


def test_undo_over_http_marks_the_conversation_group(client, fake_anton, artifact, monkeypatch):
    folder, _metadata, artifact_id = artifact
    marked = []

    async def mark(scope, *, conversation_id, edit_id):
        marked.append((str(conversation_id), edit_id))
        return True

    monkeypatch.setattr(quick_edit_service, "record_quick_edit_in_conversation", awaitable(lambda *a, **k: True))
    monkeypatch.setattr(quick_edit_service, "record_undo_in_conversation", mark)

    async def edit(folder, checker, on_progress):
        (folder / "index.html").write_text(EDITED, encoding="utf-8")
        return QuickEditResult("applied", ["index.html"], "Made the title blue.")

    fake_anton.edit = edit
    done = events_of(post(client, artifact_id, conversationId=CONVERSATION).text)[-1][1]
    response = client.post(
        f"/api/v1/artifacts/workspace/project/{artifact_id}/quick-edits/{done['editId']}/undo",
        json={"expectedRevisionId": done["revisionId"]},
    )
    assert response.status_code == 200, response.text
    assert "conversationId" not in response.json()
    assert marked == [(CONVERSATION, done["editId"])]


# ── undo: every file the edit changed ────────────────────────────────────


def _multi_file_edit(folder, checker, on_progress):
    """A fullstack-style edit: the tracked page, a script, and a new file."""

    async def edit(*_a):
        (folder / "index.html").write_text(EDITED, encoding="utf-8")
        (folder / "app.js").write_text("render('blue');\n", encoding="utf-8")
        (folder / "lib").mkdir(exist_ok=True)
        (folder / "lib" / "theme.js").write_text("export const blue = 1;\n", encoding="utf-8")
        return QuickEditResult("applied", ["index.html", "app.js", "lib/theme.js"], "Made it blue.")

    return edit


@pytest.fixture
def fullstack(artifact):
    folder, metadata, artifact_id = artifact
    (folder / "app.js").write_text("render('black');\n", encoding="utf-8")
    return folder, metadata, artifact_id


def _apply(client, fake_anton, folder, artifact_id):
    async def edit(f, checker, on_progress):
        return await _multi_file_edit(f, checker, on_progress)()

    fake_anton.edit = edit
    return events_of(post(client, artifact_id).text)[-1][1]


def undo(client, artifact_id, edit_id, **body):
    return client.post(f"/api/v1/artifacts/workspace/project/{artifact_id}/quick-edits/{edit_id}/undo", json=body)


def test_undo_restores_every_file_and_removes_created_ones(client, fake_anton, fullstack):
    folder, metadata, artifact_id = fullstack
    done = _apply(client, fake_anton, folder, artifact_id)
    assert done["undoable"] is True and len(done["editId"]) == 32
    assert (folder / "app.js").read_text() == "render('blue');\n"

    response = undo(client, artifact_id, done["editId"], expectedRevisionId=done["revisionId"])

    assert response.status_code == 200, response.text
    body = response.json()
    assert sorted(body["restored"]) == ["app.js", "index.html"]
    assert body["removed"] == ["lib/theme.js"]
    assert body["revision"]["summary"] == "Undid quick edit"
    assert (folder / "index.html").read_text() == ORIGINAL
    assert (folder / "app.js").read_text() == "render('black');\n"
    assert not (folder / "lib" / "theme.js").exists()
    assert list_revisions(folder)[0]["id"] == body["revision"]["id"]
    # Once only.
    again = undo(client, artifact_id, done["editId"], expectedRevisionId=body["revision"]["id"])
    assert again.status_code == 409 and again.json()["detail"]["reason"] == "already_undone"


def test_undo_of_an_edit_that_left_the_source_alone_records_no_revision(client, fake_anton, fullstack, monkeypatch):
    """Without the bundle (an anton before ENG-5509) a script-only edit and
    its undo leave the page's history alone."""
    from cowork.services import artifact_bundle

    monkeypatch.setattr(artifact_bundle, "bundle_api", lambda: None)
    folder, metadata, artifact_id = fullstack

    async def edit(f, checker, on_progress):
        (f / "app.js").write_text("render('blue');\n", encoding="utf-8")
        return QuickEditResult("applied", ["app.js"], "Script only.")

    fake_anton.edit = edit
    done = events_of(post(client, artifact_id).text)[-1][1]
    assert done["revisionId"] is None and done["undoable"] is True
    revisions = len(list_revisions(folder))

    response = undo(client, artifact_id, done["editId"])

    assert response.status_code == 200, response.text
    assert response.json()["revision"] is None
    assert (folder / "app.js").read_text() == "render('black');\n"
    assert len(list_revisions(folder)) == revisions


def test_a_script_only_edit_of_a_multi_file_page_and_its_undo_are_revisions(client, fake_anton, fullstack):
    """ENG-5509: the page's bundle is versioned, so changing only its script
    is a revision, and so is putting it back."""
    from tests.support.anton_bundle import require_bundle

    require_bundle()
    folder, metadata, artifact_id = fullstack
    initial = current_source(folder, metadata, artifact_id)["revision"]

    async def edit(f, checker, on_progress):
        (f / "app.js").write_text("render('blue');\n", encoding="utf-8")
        return QuickEditResult("applied", ["app.js"], "Script only.")

    fake_anton.edit = edit
    done = events_of(post(client, artifact_id).text)[-1][1]
    assert done["revisionId"] is not None and done["previousRevisionId"] == initial["id"]

    response = undo(client, artifact_id, done["editId"], expectedRevisionId=done["revisionId"])

    assert response.status_code == 200, response.text
    restored = response.json()["revision"]
    assert restored["summary"] == "Undid quick edit"
    assert restored["bundleHash"] == initial["bundleHash"]
    assert (folder / "app.js").read_text() == "render('black');\n"


def test_undo_refuses_when_a_file_changed_since_and_changes_nothing(client, fake_anton, fullstack):
    folder, metadata, artifact_id = fullstack
    done = _apply(client, fake_anton, folder, artifact_id)
    (folder / "app.js").write_text("render('green');\n", encoding="utf-8")  # a later edit
    # The head the viewer shows now: on a multi-file page (ENG-5509) the
    # later script edit is a revision of its own.
    head = current_source(folder, metadata, artifact_id)["revision"]

    response = undo(client, artifact_id, done["editId"], expectedRevisionId=head["id"])

    assert response.status_code == 409
    assert response.json()["detail"]["reason"] == "files_changed"
    assert response.json()["detail"]["paths"] == ["app.js"]
    assert (folder / "index.html").read_text() == EDITED
    assert (folder / "lib" / "theme.js").exists()


def test_undo_with_a_stale_head_is_409(client, fake_anton, fullstack):
    folder, metadata, artifact_id = fullstack
    done = _apply(client, fake_anton, folder, artifact_id)
    response = undo(client, artifact_id, done["editId"], expectedRevisionId="stale")
    assert response.status_code == 409
    assert set(response.json()["detail"]) == {"message", "currentRevision"}
    assert (folder / "app.js").read_text() == "render('blue');\n"


def test_undo_of_an_unknown_edit_is_404(client, fake_anton, fullstack):
    _folder, _metadata, artifact_id = fullstack
    assert undo(client, artifact_id, "0" * 32).status_code == 404
    assert undo(client, artifact_id, "../../etc").status_code == 404


def test_undo_is_refused_while_a_quick_edit_runs(client, fake_anton, fullstack):
    _folder, _metadata, artifact_id = fullstack
    quick_edit_service.quick_edit_locks.acquire(quick_ep._lock_key(LOCAL_SCOPE, artifact_id))
    response = undo(client, artifact_id, "0" * 32)
    assert response.status_code == 409 and response.json()["detail"]["reason"] == "quick_edit_running"


def test_undo_failing_midway_puts_back_what_it_changed(fullstack, monkeypatch):
    """All or nothing: a write that fails rolls back the files already restored."""
    from cowork.services import artifact_quick_edits as undo_store

    folder, metadata, artifact_id = fullstack
    paths = ["index.html", "app.js"]
    before = undo_store.capture(folder, paths)
    (folder / "index.html").write_text(EDITED, encoding="utf-8")
    (folder / "app.js").write_text("render('blue');\n", encoding="utf-8")
    edit_id = undo_store.new_edit_id()
    assert undo_store.save_undo(
        folder, edit_id=edit_id, before=before, changed=paths, source_path="index.html",
        revision_id=None, previous_revision_id=None,
    ) == paths

    real_write = undo_store._write
    calls = []

    def flaky(root, rel_path, file):
        calls.append(rel_path)
        if len(calls) == 2:
            raise OSError("disk full")
        real_write(root, rel_path, file)

    monkeypatch.setattr(undo_store, "_write", flaky)
    with pytest.raises(OSError):
        undo_store.undo(folder, metadata, artifact_id, edit_id, expected_revision_id=None, actor_id=None)
    assert (folder / "index.html").read_text() == EDITED
    assert (folder / "app.js").read_text() == "render('blue');\n"


def test_only_the_last_ten_undos_are_kept(artifact):
    from cowork.services import artifact_quick_edits as undo_store

    folder, _metadata, _artifact_id = artifact
    ids = []
    for i in range(12):
        before = undo_store.capture(folder, ["index.html"])
        (folder / "index.html").write_text(f"v{i}\n", encoding="utf-8")
        edit_id = undo_store.new_edit_id()
        undo_store.save_undo(folder, edit_id=edit_id, before=before, changed=["index.html"],
                             source_path="index.html", revision_id=None, previous_revision_id=None)
        ids.append(edit_id)
    kept = {r["id"] for r in undo_store._records(folder)}
    assert kept == set(ids[2:])
    blobs = list((folder / ".revisions" / "quick-edits" / "blobs").iterdir())
    assert len(blobs) == 10


def test_a_link_planted_in_the_artifact_is_never_followed(fullstack, tmp_path):
    from cowork.services import artifact_quick_edits as undo_store

    folder, _metadata, _artifact_id = fullstack
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    (folder / "link.js").symlink_to(outside)
    assert undo_store.capture(folder, ["index.html", "link.js"]) is None


def test_ambient_mindshub_config_does_not_make_a_byok_user_look_like_mindshub(monkeypatch):
    """AntonSettings reads ANTON_* and ~/.anton/.env; only what the person
    configured may decide whether the bar can edit directly."""
    from cowork.common.settings.user_settings import Provider, UserSettings

    monkeypatch.setenv("ANTON_MINDS_API_KEY", "left-over")
    monkeypatch.setenv("ANTON_OPENAI_BASE_URL", "https://api.mindshub.ai/v1")

    def mindshub_rule(settings):  # anton's: a MindsHub base URL and a key
        return bool(settings.minds_api_key) and "mindshub" in (settings.openai_base_url or "")

    api = FakeAnton().api()
    api = AntonQuickEdit(
        route_request=api.route_request, run_quick_edit=api.run_quick_edit, checkers=None, workspace_cls=None,
        decisions_available=mindshub_rule,
        decisions_config=lambda s: ("https://api.mindshub.ai/v1", s.minds_api_key, "jev-1.13.0") if mindshub_rule(s) else None,
    )
    byok = UserSettings(planning_provider=Provider.ANTHROPIC, anthropic_api_key="k")
    assert quick_edit_service.decisions_for(api, byok).available is False
    hub = UserSettings(planning_provider=Provider.OPENAI_COMPATIBLE, openai_base_url="https://api.mindshub.ai/v1", minds_api_key="mk")
    assert quick_edit_service.decisions_for(api, hub).available is True


def _anton_rule_api(anton: FakeAnton) -> AntonQuickEdit:
    """anton's decisions rule (anton.core.llm.jev): ANTON_DECISIONS_MODEL, a
    MindsHub host, and a key; the installed anton predates it."""
    import os
    from urllib.parse import urlparse

    def config(settings):
        model = os.environ.get("ANTON_DECISIONS_MODEL")
        base = (settings.openai_base_url or "").rstrip("/")
        if not model or urlparse(base).hostname != "api.mindshub.ai":
            return None
        key = settings.minds_api_key or settings.openai_api_key
        return (base, key, model) if key else None

    api = anton.api()
    return AntonQuickEdit(
        route_request=api.route_request, run_quick_edit=api.run_quick_edit, checkers=api.checkers,
        workspace_cls=api.workspace_cls, decisions_available=lambda s: config(s) is not None, decisions_config=config,
    )


@pytest.mark.parametrize("host,direct", [("https://api.mindshub.ai/v1", True), ("https://llm.example.com/v1", False)])
def test_openai_compatible_on_mindshub_is_direct_and_elsewhere_goes_to_the_chat(
    client, fake_anton, artifact, monkeypatch, host, direct,
):
    """A self-hosted deployment pointed straight at MindsHub as an
    openai-compatible provider: anton's decisions_config alone decides."""
    from cowork.common.settings.user_settings import Provider, UserSettings

    _folder, _metadata, artifact_id = artifact
    monkeypatch.setenv("ANTON_DECISIONS_MODEL", "jev-1.13.0")
    user = UserSettings(planning_provider=Provider.OPENAI_COMPATIBLE, openai_base_url=host, openai_api_key="ok")
    api = _anton_rule_api(fake_anton)
    monkeypatch.setattr(quick_edit_service, "anton_quick_edit", lambda: api)
    monkeypatch.setattr(quick_edit_service, "load_user_settings", awaitable(lambda scope: user))
    # The real decisions_for_scope and resolve_backend: only the LLM build is stubbed.
    monkeypatch.setattr(quick_edit_service, "decisions_for_scope", _real_decisions_for_scope)
    monkeypatch.setattr(quick_edit_service, "resolve_backend", _real_resolve_backend)
    monkeypatch.setattr("cowork.services.providers.build_llm_client", lambda **_k: "the-llm")
    fake_anton.route = RouteDecision("agent", 0.9)

    async def allowed(scope, permission):
        return True

    monkeypatch.setattr(workspace_ep, "has_product_permission", allowed)
    caps = asyncio.run(workspace_ep._current_capabilities(
        LOCAL_SCOPE, {"canEdit": True, "canAddressWithAgent": True, "canResolveComments": True},
    ))
    assert caps["canQuickEdit"] is True
    assert caps["quickEditDirect"] is direct

    events = events_of(post(client, artifact_id).text)
    if direct:
        assert fake_anton.route_calls[0]["base_url"] == "https://api.mindshub.ai/v1"
        assert fake_anton.route_calls[0]["api_key"] == "ok"
        assert fake_anton.route_calls[0]["model"] == "jev-1.13.0"
        assert events[0][1]["reason"] == "jev"
    else:
        assert fake_anton.route_calls == []
        assert events[0][1]["reason"] == "no_decisions_model"


# ── the bar's model picker ───────────────────────────────────────────────

CATALOG = {
    "recommendedModels": {"minds-cloud": ["sonnet", "mini", "locked", "two-level"]},
    "modelEfforts": {
        "sonnet": {"efforts": ["low", "medium", "high"], "default": "high"},
        "two-level": {"efforts": ["low", "high"], "default": "low"},
    },
    "modelEnabled": {"locked": False},
}


@pytest.fixture
def picker(monkeypatch, fake_anton):
    """The composer's catalog (GET /settings/recommended-models) for a
    MindsHub person, and a backend that records the model it was built with."""
    from cowork.api.v1.endpoints import settings as settings_ep
    from cowork.common.settings.user_settings import Provider, UserSettings

    user = UserSettings(planning_provider=Provider.MINDS_CLOUD, minds_api_key="k", planning_model="sonnet")
    monkeypatch.setattr(settings_ep, "recommended_models", awaitable(lambda request, scope: CATALOG))
    monkeypatch.setattr(quick_edit_service, "load_user_settings", awaitable(lambda scope: user))
    built = []

    def backend(scope, user=None, decisions=None, *, model=None, reasoning_effort=None):
        built.append({"model": model, "effort": reasoning_effort})
        return QuickEditBackend(llm="the-llm", route_base_url="https://hub.example/v1", route_api_key="k")

    monkeypatch.setattr(quick_edit_service, "resolve_backend", awaitable(backend))
    fake_anton.route = RouteDecision("agent", 0.9)
    return built


@pytest.mark.parametrize(
    "body,expected",
    [
        ({"model": "sonnet"}, {"model": "sonnet", "effort": "medium"}),  # medium by default
        ({"model": "sonnet", "reasoningEffort": "low"}, {"model": "sonnet", "effort": "low"}),
        ({"model": "mini", "reasoningEffort": "high"}, {"model": "mini", "effort": None}),  # no effort levels: ignored
        ({"model": "mini"}, {"model": "mini", "effort": None}),
        ({"model": "two-level"}, {"model": "two-level", "effort": "low"}),  # no medium: its own default
        ({}, {"model": None, "effort": "medium"}),  # the person's default model, which takes effort
    ],
)
def test_the_bar_s_model_and_effort_reach_the_editor_s_llm(client, artifact, picker, body, expected):
    _folder, _metadata, artifact_id = artifact
    response = post(client, artifact_id, **body)
    assert response.status_code == 200, response.text
    assert picker == [expected]


@pytest.mark.parametrize(
    "body",
    [
        {"model": "locked"},  # the catalog marks it unavailable (admin restriction, wallet)
        {"model": "gpt-from-nowhere"},  # not offered to this person
        {"model": "two-level", "reasoningEffort": "medium"},  # a level the model doesn't take
        {"model": "sonnet", "reasoningEffort": "extreme"},
    ],
)
def test_a_model_the_composer_would_not_offer_is_422(client, artifact, picker, fake_anton, body):
    _folder, _metadata, artifact_id = artifact
    response = post(client, artifact_id, **body)
    assert response.status_code == 422, response.text
    assert picker == [] and fake_anton.route_calls == []
    assert not quick_edit_service.quick_edit_locks._held


async def test_the_pick_goes_through_build_llm_client_like_a_turn(monkeypatch):
    from cowork.common.settings.user_settings import Provider, UserSettings

    calls = []
    monkeypatch.setattr("cowork.services.providers.build_llm_client", lambda **kw: calls.append(kw) or "llm")
    user = UserSettings(planning_provider=Provider.ANTHROPIC, anthropic_api_key="k")
    backend = await quick_edit_service.resolve_backend(LOCAL_SCOPE, user, None, model="claude-x", reasoning_effort="medium")
    assert backend.llm == "llm"
    assert calls == [{"effort_override": "medium", "model_override": "claude-x", "settings": user}]


def test_the_paged_messages_api_carries_the_group_too(db):
    from cowork.services.conversations import ConversationService

    session, conversation = db
    _save(session, conversation, _edit(1))
    _save(session, conversation, _edit(2))
    page = ConversationService(session).get_messages_page(conversation.id, limit=10).model_dump(by_alias=True)
    items = page["items"]
    assert len(items) == 1 and items[0]["harness"] == quick_edit_service.QUICK_EDIT_HARNESS
    group = next(e for e in items[0]["events"] if e["type"] == "response.quick_edit_group")
    assert [e["editId"] for e in group["edits"]] == [f"{1:032x}", f"{2:032x}"]



# ── more context for the router ──────────────────────────────────────────


def test_the_router_gets_the_outline_and_the_artifact_s_recent_changes(client, fake_anton, artifact):
    folder, metadata, artifact_id = artifact
    # Two earlier quick edits on this artifact.
    for n, summary in ((1, "Added unicorns."), (2, "Made the unicorns pink.")):
        async def edit(f, checker, on_progress, n=n, summary=summary):
            (f / "index.html").write_text(f"<h1>v{n}</h1>", encoding="utf-8")
            return QuickEditResult("applied", ["index.html"], summary)

        fake_anton.edit = edit
        fake_anton.route = RouteDecision("edit", 0.95)
        assert events_of(post(client, artifact_id).text)[-1][1]["status"] == "applied"

    fake_anton.route = RouteDecision("agent", 0.6, reason="uncertain")
    post(client, artifact_id, message="make the unicorns poop rainbow",
         history=[{"role": "user", "text": "make them pink"}, {"role": "assistant", "text": "Made the unicorns pink."}])
    call = fake_anton.route_calls[-1]
    assert call["outline"] == "h1 Sales; section#unicorns (3 svg unicorns)"
    assert call["recent_changes"] == ["Quick edit: Added unicorns.", "Quick edit: Made the unicorns pink."]
    assert call["history"][-1] == {"role": "assistant", "text": "Made the unicorns pink."}
    # No conversation given: no chat.
    assert call["chat"] is None


def test_an_anton_without_the_new_context_gets_none_of_it(client, fake_anton, artifact, monkeypatch):
    _folder, _metadata, artifact_id = artifact
    api = fake_anton.api()

    async def old_route_request(message, *, files, kind, base_url, api_key, model="jev-1.13.0",
                                timeout_s=3.0, http=None, name="", description="", data="", history=None):
        fake_anton.route_calls.append({"name": name, "data": data})
        return RouteDecision("agent", 0.6)

    old = AntonQuickEdit(
        route_request=old_route_request, run_quick_edit=api.run_quick_edit, checkers=api.checkers,
        workspace_cls=api.workspace_cls, describe_artifact=api.describe_artifact,
        route_extras=frozenset({"name", "description", "data", "history"}),
        decisions_available=api.decisions_available, decisions_config=api.decisions_config,
    )
    monkeypatch.setattr(quick_edit_service, "anton_quick_edit", lambda: old)
    response = post(client, artifact_id, conversationId=CONVERSATION)
    assert response.status_code == 200 and fake_anton.route_calls == [{"name": "Sales", "data": "{rows: [...]}"}]


def test_the_router_chat_is_the_conversation_s_last_text_messages(db):
    from cowork.services.conversations import ConversationService

    session, conversation = db
    service = ConversationService(session)
    service.save_user_message(conversation.id, "old question")
    service.save_assistant_turn(conversation.id, "old answer", [])
    service.save_user_message(conversation.id, "add unicorns to the sales page")
    service.save_assistant_turn(
        conversation.id, "I added three unicorns. " + "x" * 600, [],
        tool_rows=[
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "edit_artifact", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "Edited"}]},
        ],
    )
    _save(session, conversation, _edit(1))  # a quick-edit group record
    service.save_user_message(conversation.id, [{"type": "input_text", "text": "thanks"}])

    chat = quick_edit_service.router_chat(session, conversation_id=conversation.id)

    assert [c["role"] for c in chat] == ["assistant", "user", "assistant", "user"]
    assert chat[0]["text"] == "old answer"
    assert chat[1]["text"] == "add unicorns to the sales page"
    assert chat[2]["text"].startswith("I added three unicorns.") and len(chat[2]["text"]) == 300
    assert chat[3]["text"] == "thanks"
    assert quick_edit_service.router_chat(session, conversation_id=uuid.uuid4()) == []


def test_a_jev_402_is_logged_with_mindshub_s_reason_and_goes_to_the_agent(client, fake_anton, artifact, monkeypatch, caplog):
    """anton's real router against a MindsHub that answers 402 wallet_empty:
    the route is agent (router_error), and the log says why."""
    import logging

    import httpx2

    from anton.core.artifact_editor.router import route_request

    _folder, _metadata, artifact_id = artifact
    api = fake_anton.api()
    real = AntonQuickEdit(
        route_request=route_request, run_quick_edit=api.run_quick_edit, checkers=api.checkers,
        workspace_cls=api.workspace_cls, describe_artifact=api.describe_artifact,
        route_extras=quick_edit_service.ROUTE_EXTRAS,
        decisions_available=api.decisions_available, decisions_config=api.decisions_config,
    )
    monkeypatch.setattr(quick_edit_service, "anton_quick_edit", lambda: real)
    asked = []

    def mindshub(request):
        asked.append(json.loads(request.content))
        return httpx2.Response(402, json={"error": {"code": "wallet_empty", "message": "no free decision allowance left"}})

    original = quick_ep._jev_client
    monkeypatch.setattr(quick_ep, "_jev_client", lambda refusals: original(refusals, transport=httpx2.MockTransport(mindshub)))
    fake_anton.edit = None

    with caplog.at_level(logging.WARNING, logger=quick_ep.logger.name):
        events = events_of(post(client, artifact_id).text)

    assert [name for name, _ in events] == ["route", "done"]
    assert events[0][1]["route"] == "agent" and events[0][1]["reason"] == "router_error"
    assert events[1][1]["status"] == "agent"
    assert asked and asked[0]["state"]["artifact"]["outline"].startswith("h1 Sales")
    assert "HTTP 402 (wallet_empty: no free decision allowance left)" in caplog.text


def test_a_pinned_desktops_quick_edit_decisions_bill_its_turn_key(monkeypatch):
    from datetime import datetime, timedelta, timezone

    from cowork.common.settings import runtime_credential
    from cowork.common.settings.user_settings import Provider, UserSettings

    monkeypatch.setattr(runtime_credential, "_minds_credential", "session-jwt")
    monkeypatch.setattr(runtime_credential, "_organization_id", "org-a")
    monkeypatch.setattr(
        runtime_credential,
        "_inference_key",
        runtime_credential.InferenceKey(
            value="mdb_turn_a",
            organization_id="org-a",
            instance_id="desktop-1",
            expires_at=datetime.now(timezone.utc) + timedelta(minutes=30),
        ),
    )
    user = UserSettings(planning_provider=Provider.MINDS_CLOUD, minds_api_key="session-jwt")
    decisions = quick_edit_service.decisions_for(FakeAnton().api(), user)

    assert decisions.api_key == "mdb_turn_a"


# ── images pasted into the bar (ENG-4410) ─────────────────────────────────

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
PNG_B64 = base64.b64encode(PNG).decode()


def test_the_bar_s_images_reach_the_editor_s_model_with_the_request(client, fake_anton, artifact):
    _folder, _metadata, artifact_id = artifact

    async def edit(folder, checker, on_progress):
        return QuickEditResult("noop", [], "Nothing to change.")

    fake_anton.edit = edit
    response = post(client, artifact_id, images=[{"name": "shot.png", "data": PNG_B64}])

    assert response.status_code == 200, response.text
    llm = fake_anton.edit_calls[0]["llm"]
    assert isinstance(llm, quick_edit_service.RequestImagesLLM)
    assert llm._llm == "the-llm"
    assert llm._images == [(PNG_B64, "image/png")]
    # The router reads the text alone.
    assert fake_anton.route_calls[0]["message"] == "Make the title blue"


def test_without_images_the_editor_gets_the_llm_itself(client, fake_anton, artifact):
    _folder, _metadata, artifact_id = artifact

    async def edit(folder, checker, on_progress):
        return QuickEditResult("noop", [], "Nothing to change.")

    fake_anton.edit = edit
    post(client, artifact_id)

    assert fake_anton.edit_calls[0]["llm"] == "the-llm"


@pytest.mark.parametrize("images", [
    [{"data": base64.b64encode(b"<svg onload=alert(1)>").decode()}],
    [{"data": "not base64!"}],
    [{"data": PNG_B64}] * 5,
])
def test_an_image_the_editor_would_not_take_is_422_before_anything_runs(client, fake_anton, artifact, images):
    _folder, _metadata, artifact_id = artifact

    response = post(client, artifact_id, images=images)

    assert response.status_code == 422
    assert fake_anton.route_calls == [] and fake_anton.edit_calls == []
    assert not quick_edit_service.quick_edit_locks._held


class _StreamingLLM:
    """Records the messages of each streamed call; refuses images when asked."""

    planning_model = "m"

    def __init__(self, refuse_images=False):
        self.calls = []
        self.refuse_images = refuse_images

    async def plan_stream(self, *, system, messages, tools=None, max_tokens=None):
        self.calls.append(messages)
        if self.refuse_images and any(
            isinstance(b, dict) and b.get("type") == "image"
            for m in messages if isinstance(m.get("content"), list) for b in m["content"]
        ):
            from anton.core.llm.provider import ContentValidationError

            raise ContentValidationError("this model takes no images")
        yield "event"


async def _drain(stream):
    return [event async for event in stream]


async def test_the_images_follow_the_request_in_a_copy_of_its_message():
    inner = _StreamingLLM()
    llm = quick_edit_service.with_request_images(inner, request="Make the title blue", images=[(PNG_B64, "image/png")])
    messages = [
        {"role": "user", "content": "intro"},
        {"role": "user", "content": [{"type": "tool_result", "content": "x"},
                                     {"type": "text", "text": "Request:\nMake the title blue"}]},
    ]

    assert await _drain(llm.plan_stream(system="s", messages=messages, max_tokens=10)) == ["event"]

    sent = inner.calls[0]
    assert sent[0] == messages[0]
    assert [b["type"] for b in sent[1]["content"]] == ["tool_result", "text", "image"]
    assert sent[1]["content"][2]["source"] == {"type": "base64", "media_type": "image/png", "data": PNG_B64}
    # The editor's own conversation is left as it was.
    assert [b["type"] for b in messages[1]["content"]] == ["tool_result", "text"]
    # Everything else is the wrapped client's.
    assert llm.planning_model == "m"


async def test_a_model_that_takes_no_images_edits_on_the_text_alone():
    inner = _StreamingLLM(refuse_images=True)
    llm = quick_edit_service.with_request_images(inner, request="Do it", images=[(PNG_B64, "image/png")])
    messages = [{"role": "user", "content": "Do it"}]

    assert await _drain(llm.plan_stream(system="s", messages=messages)) == ["event"]
    assert await _drain(llm.plan_stream(system="s", messages=messages)) == ["event"]

    assert len(inner.calls) == 3
    assert inner.calls[1] == messages and inner.calls[2] == messages


# ── a quick reply in the bar (ENG-4455) ──────────────────────────────────


def test_a_reply_route_answers_in_the_bar_and_changes_nothing(client, fake_anton, artifact):
    folder, _metadata, artifact_id = artifact
    fake_anton.route = RouteDecision("reply", 0.91)
    fake_anton.edit = None  # would raise if called

    async def answer(message):
        # A reply holds no lock: the artifact is free for an edit meanwhile.
        assert not quick_edit_service.quick_edit_locks._held
        return "  It shows revenue by region.  "

    fake_anton.answer = answer
    history = [{"role": "user", "text": "hi"}, {"role": "assistant", "text": "Hello!"}]

    events = events_of(post(client, artifact_id, message="What does this show?", history=history, allowReply=True).text)

    assert [name for name, _ in events] == ["route", "done"]
    assert events[0][1]["route"] == "reply"
    assert events[1][1] == {
        "status": "reply", "summary": "It shows revenue by region.", "revisionId": None,
        "previousRevisionId": None, "changed": [], "check": None, "editId": None, "undoable": False, "published": None,
        "ms": events[1][1]["ms"],
    }
    assert fake_anton.route_calls[0]["allow_reply"] is True
    call = fake_anton.answer_calls[0]
    # The editor's LLM, and the context the router got.
    assert call["message"] == "What does this show?" and call["llm"] == "the-llm"
    assert call["name"] == "Sales" and call["outline"] == "h1 Sales; section#unicorns (3 svg unicorns)"
    assert call["history"] == history and call["recent_changes"] == []
    assert "model" not in call and "chat" not in call
    # anton's own time limit; the editor's (default) role.
    assert call["timeout_s"] == quick_ep.REPLY_TIMEOUT_S and call["role"] == "planning"
    assert fake_anton.edit_calls == []
    assert (folder / "index.html").read_text(encoding="utf-8") == ORIGINAL
    assert len(list_revisions(folder, rel_path="index.html")) <= 1


def test_an_app_that_does_not_ask_for_replies_never_gets_one(client, fake_anton, artifact):
    """An app without the bar's reply would read one as a failure: without
    ``allowReply`` the router is not offered it, and a stray reply is the agent's."""
    _folder, _metadata, artifact_id = artifact
    fake_anton.route = RouteDecision("reply", 0.95)

    events = events_of(post(client, artifact_id, message="hi").text)

    assert fake_anton.route_calls[0]["allow_reply"] is False
    assert events[0][1]["route"] == "agent"
    assert events[-1][1]["status"] == "agent"
    assert fake_anton.answer_calls == []


@pytest.mark.parametrize("outcome", ["", "raise"])
def test_a_reply_that_comes_back_empty_or_fails_goes_to_the_agent(client, fake_anton, artifact, outcome):
    _folder, _metadata, artifact_id = artifact
    fake_anton.route = RouteDecision("reply", 0.9)

    async def answer(message):
        if outcome == "raise":
            raise RuntimeError("model down")
        return outcome

    fake_anton.answer = answer

    events = events_of(post(client, artifact_id, message="How many regions?", allowReply=True).text)

    assert [name for name, _ in events] == ["route", "done"]
    assert events[1][1]["status"] == "agent" and events[1][1]["summary"] == ""


def test_an_anton_that_cannot_reply_is_never_asked_to(client, fake_anton, artifact):
    """No answer_request: no allow_reply, and a stray reply route is the agent's."""
    _folder, _metadata, artifact_id = artifact
    fake_anton.route = RouteDecision("reply", 0.9)

    events = events_of(post(client, artifact_id, message="hi").text)

    assert fake_anton.route_calls[0]["allow_reply"] is False
    assert events[0][1]["route"] == "agent" and events[1][1]["status"] == "agent"


def test_an_anton_whose_router_takes_no_allow_reply_is_never_asked_to(client, fake_anton, artifact, monkeypatch):
    _folder, _metadata, artifact_id = artifact

    async def answer(message):
        return "Hello!"

    fake_anton.answer = answer
    api = fake_anton.api()
    older = AntonQuickEdit(
        route_request=api.route_request, run_quick_edit=api.run_quick_edit, checkers=api.checkers,
        workspace_cls=api.workspace_cls, describe_artifact=api.describe_artifact,
        route_extras=quick_edit_service.ROUTE_EXTRAS - {"allow_reply"},
        decisions_available=api.decisions_available, decisions_config=api.decisions_config,
        answer_request=api.answer_request,
    )
    monkeypatch.setattr(quick_edit_service, "anton_quick_edit", lambda: older)
    fake_anton.route = RouteDecision("agent", 0.9)

    events = events_of(post(client, artifact_id, message="hi").text)

    assert fake_anton.route_calls[0]["allow_reply"] is False
    assert events[-1][1]["status"] == "agent" and fake_anton.answer_calls == []


def test_the_quick_reply_is_detected_from_the_installed_anton(monkeypatch):
    import anton.core.artifact_editor.router as router

    async def answer_request(message, *, llm, **context):
        return ""

    async def route_request(message, *, files, kind, base_url, api_key, allow_reply=False):
        return None

    monkeypatch.setitem(sys.modules, "anton.core.artifact_editor.reply", None)
    api = quick_edit_service.anton_quick_edit()
    assert api is not None and api.answer_request is None and not api.can_reply

    monkeypatch.setitem(sys.modules, "anton.core.artifact_editor.reply", SimpleNamespace(answer_request=answer_request))
    monkeypatch.setattr(router, "route_request", route_request)
    api = quick_edit_service.anton_quick_edit()
    assert api.answer_request is answer_request and "allow_reply" in api.route_extras and api.can_reply


def test_a_full_stack_app_whose_primary_names_nothing_can_be_edited(client, fake_anton, artifact):
    # Registered as a page ("index.html"), built as a full-stack app: its page
    # is static/index.html. The edit runs on that page, not "source not found".
    folder, _metadata, artifact_id = artifact
    (folder / "index.html").unlink()
    (folder / "static").mkdir()
    (folder / "static" / "index.html").write_text(ORIGINAL, encoding="utf-8")
    (folder / "backend.py").write_text("def handler(*a): return {}\n", encoding="utf-8")

    async def edit(f, checker, on_progress):
        (f / "static" / "index.html").write_text(EDITED, encoding="utf-8")
        return QuickEditResult("applied", ["static/index.html"], "Made it blue.")

    fake_anton.edit = edit
    response = post(client, artifact_id)
    assert response.status_code == 200, response.text
    assert events_of(response.text)[-1][1].get("revisionId")
    assert (folder / "static" / "index.html").read_text() == EDITED


# ── a published artifact's page follows the edit, as after a save ────────


def _published(folder):
    (folder / ".published.json").write_text(json.dumps({
        "index.html": {"report_id": "rid", "url": "https://view.example/a/x/", "published": True},
    }), encoding="utf-8")


@pytest.fixture
def org_mode(monkeypatch):
    monkeypatch.setattr(quick_ep, "_follows_edits", lambda scope: True)


def test_desktop_publishes_nothing_on_its_own(client, fake_anton, artifact, monkeypatch):
    # The review of the change offers Publish this change (ENG-4409).
    folder, _metadata, artifact_id = artifact
    _published(folder)
    synced = []
    monkeypatch.setattr(workspace_ep, "_sync_live_artifact", awaitable(lambda *a, **k: synced.append(a) or True))

    async def edit(f, checker, on_progress):
        (f / "index.html").write_text(EDITED, encoding="utf-8")
        return QuickEditResult("applied", ["index.html"], "Made it blue.")

    fake_anton.edit = edit
    done = events_of(post(client, artifact_id).text)[-1][1]
    assert done["status"] == "applied" and done["published"] is None
    assert synced == []


def test_an_applied_edit_republishes_a_published_artifact(client, fake_anton, artifact, monkeypatch, org_mode):
    folder, _metadata, artifact_id = artifact
    _published(folder)
    synced = []

    async def sync(scope, f, *, project_id=None):
        synced.append(f)
        return True

    monkeypatch.setattr(workspace_ep, "_sync_live_artifact", sync)

    async def edit(f, checker, on_progress):
        (f / "index.html").write_text(EDITED, encoding="utf-8")
        return QuickEditResult("applied", ["index.html"], "Made it blue.")

    fake_anton.edit = edit
    events = events_of(post(client, artifact_id).text)
    assert ("progress", {"stage": "publishing"}) in events
    done = events[-1][1]
    assert done["status"] == "applied" and done["published"] is True
    assert synced == [folder]


def test_an_edit_that_changed_nothing_publishes_nothing(client, fake_anton, artifact, monkeypatch, org_mode):
    _folder, _metadata, artifact_id = artifact
    synced = []
    monkeypatch.setattr(workspace_ep, "_sync_live_artifact", awaitable(lambda *a, **k: synced.append(a) or True))

    async def edit(f, checker, on_progress):
        return QuickEditResult("noop", [], "Nothing to change.")

    fake_anton.edit = edit
    done = events_of(post(client, artifact_id).text)[-1][1]
    assert done["published"] is None
    assert synced == []


def test_a_draft_reports_nothing_published_and_never_says_publishing(client, fake_anton, artifact, monkeypatch, org_mode):
    _folder, _metadata, artifact_id = artifact
    synced = []
    monkeypatch.setattr(workspace_ep, "_sync_live_artifact", awaitable(lambda *a, **k: synced.append(a) or True))

    async def edit(f, checker, on_progress):
        (f / "index.html").write_text(EDITED, encoding="utf-8")
        return QuickEditResult("applied", ["index.html"], "Made it blue.")

    fake_anton.edit = edit
    events = events_of(post(client, artifact_id).text)
    assert ("progress", {"stage": "publishing"}) not in events
    assert events[-1][1]["status"] == "applied" and events[-1][1]["published"] is None
    assert synced == []


def test_undo_republishes_the_published_page(client, fake_anton, fullstack, monkeypatch, org_mode):
    folder, _metadata, artifact_id = fullstack
    done = _apply(client, fake_anton, folder, artifact_id)
    synced = []

    async def sync(scope, f, *, project_id=None):
        synced.append(f)
        return True

    monkeypatch.setattr(workspace_ep, "_sync_live_artifact", sync)
    response = undo(client, artifact_id, done["editId"], expectedRevisionId=done["revisionId"])
    assert response.status_code == 200, response.text
    assert response.json()["published"] is True
    assert synced == [folder]


async def test_a_zdr_orgs_minted_quick_edit_runs_on_a_model_zdr_allows(monkeypatch):
    from cowork.common.settings.app_settings import MINDS_FREE_MODEL, TurnQueueSettings
    from cowork.common.settings.user_settings import Provider, UserSettings
    from cowork.turnqueue import producer

    mints = []

    async def mint(**kwargs):
        mints.append(kwargs)
        return {"provider": "minds-cloud", "api_key": "k", "base_url": "http://minds", "coding_model": "kimi"}

    monkeypatch.setattr(producer, "mint_llm_block", mint)
    settings = UserSettings(
        coding_provider=Provider.ANTHROPIC, coding_model="claude-haiku-4-5-20251001",
        minds_model_enabled=json.dumps({MINDS_FREE_MODEL: False, "kimi": True}),
        minds_model_zdr_blocked=json.dumps([MINDS_FREE_MODEL]),
    )
    scope = TenantScope(org_id="org-1", user_id="user-1")
    backend = await quick_edit_service._minted_backend(
        scope, settings, TurnQueueSettings(), SimpleNamespace(available=False),
    )
    await backend.close()

    assert mints[0]["coding_model"] == "kimi"
    assert mints[0]["zdr_blocked"] == {MINDS_FREE_MODEL}


# ── time-scoped changes (ENG-6072) ───────────────────────────────────────


def test_a_time_anchor_reaches_anton_as_a_scope_line_and_as_data(client, fake_anton, artifact, monkeypatch):
    """No sidecar on a page: the times alone. The anchor goes to anton's
    router and editor where they take ``anchor``, and done carries the scope."""
    _folder, _metadata, artifact_id = artifact
    got = {}

    async def route_request(message, *, anchor=None, **_):
        got["route"] = (message, anchor)
        return RouteDecision("edit", 0.9)

    async def run_quick_edit(folder, message, *, anchor=None, **_):
        got["edit"] = (message, anchor)
        return QuickEditResult("noop", [], "Nothing to change.")

    api = replace(fake_anton.api(), route_request=route_request, run_quick_edit=run_quick_edit)
    monkeypatch.setattr(quick_edit_service, "anton_quick_edit", lambda: api)
    response = post(client, artifact_id, message="Slow the caption down", anchor={"kind": "time", "start": 12.4, "end": 15})

    assert response.status_code == 200, response.text
    anchor = {"kind": "time", "start": 12.4, "end": 15.0, "scenes": []}
    assert got["route"] == ("At 0:12–0:15\nSlow the caption down", anchor)
    assert got["edit"] == ("At 0:12–0:15\nSlow the caption down", anchor)
    assert events_of(response.text)[-1][1]["scope"] == {
        "anchor": {"kind": "time", "start": 12.4, "end": 15.0},
        "scenes": [],
        "line": "At 0:12–0:15",
        "message": "At 0:12–0:15\nSlow the caption down",
    }


def test_an_anton_without_the_anchor_keyword_still_gets_the_scope_line(client, fake_anton, artifact, monkeypatch):
    _folder, _metadata, artifact_id = artifact

    async def edit(folder, checker, on_progress):
        return QuickEditResult("noop", [], "Nothing to change.")

    fake_anton.edit = edit
    # As anton_quick_edit finds it: a router whose signature has no `anchor`.
    api = replace(fake_anton.api(), route_extras=quick_edit_service.ROUTE_EXTRAS - {"anchor"})
    monkeypatch.setattr(quick_edit_service, "anton_quick_edit", lambda: api)
    response = post(client, artifact_id, message="Brighter", anchor={"kind": "time", "start": 3})

    assert response.status_code == 200, response.text
    assert fake_anton.route_calls[0]["message"] == "At 0:03\nBrighter"
    assert fake_anton.edit_calls[0]["message"] == "At 0:03\nBrighter"


def test_without_an_anchor_nothing_changes(client, fake_anton, artifact):
    _folder, _metadata, artifact_id = artifact

    async def edit(folder, checker, on_progress):
        return QuickEditResult("noop", [], "Nothing to change.")

    fake_anton.edit = edit
    response = post(client, artifact_id, message="Brighter")
    assert fake_anton.route_calls[0]["message"] == "Brighter"
    assert "scope" not in events_of(response.text)[-1][1]


@pytest.mark.parametrize(
    "anchor",
    [
        {"kind": "time", "start": -1},
        {"kind": "time", "start": 8, "end": 2},
        {"kind": "time"},
        {"kind": "region", "start": 1},
        {"kind": "time", "start": "soon"},
    ],
)
def test_a_bad_anchor_is_a_422_before_anything_runs(client, fake_anton, artifact, anchor):
    _folder, _metadata, artifact_id = artifact
    response = post(client, artifact_id, anchor=anchor)
    assert response.status_code == 422
    assert fake_anton.route_calls == [] and fake_anton.edit_calls == []
    assert not quick_edit_service.quick_edit_locks._held


def test_a_full_length_message_keeps_its_scope_line_whole(client, fake_anton, artifact, monkeypatch):
    """The cap is the message's: the server's scope line goes on top of it,
    so a message at the cap is neither refused nor cut."""
    _folder, _metadata, artifact_id = artifact
    got = {}

    async def route_request(message, *, anchor=None, **_):
        got["route"] = message
        return RouteDecision("edit", 0.9)

    async def run_quick_edit(folder, message, *, anchor=None, **_):
        return QuickEditResult("noop", [], "Nothing to change.")

    api = replace(fake_anton.api(), route_request=route_request, run_quick_edit=run_quick_edit)
    monkeypatch.setattr(quick_edit_service, "anton_quick_edit", lambda: api)
    full = "x" * quick_ep.MAX_MESSAGE_CHARS
    response = post(client, artifact_id, message=full, anchor={"kind": "time", "start": 3, "variant": "v" * 64})

    assert response.status_code == 200, response.text
    line = "At 0:03 in the " + "v" * 64 + " version"
    assert got["route"] == f"{line}\n{full}"
    assert len(got["route"]) <= quick_ep.MAX_SCOPED_MESSAGE_CHARS
    # The scoped message echoed back as history fits the history cap.
    again = post(client, artifact_id, message="More", history=[{"role": "user", "text": got["route"]}])
    assert again.status_code == 200, again.text
    assert not quick_edit_service.quick_edit_locks._held


def test_a_message_past_its_cap_is_still_a_422(client, fake_anton, artifact):
    _folder, _metadata, artifact_id = artifact
    response = post(client, artifact_id, message="x" * (quick_ep.MAX_MESSAGE_CHARS + 1), anchor={"kind": "time", "start": 3})
    assert response.status_code == 422
    assert fake_anton.route_calls == []


@pytest.fixture
def video_artifact(tmp_path, monkeypatch, fake_anton):
    """A promo video artifact with its sidecar, found through a real source so
    the sidecar is read the pinned way."""
    from draft_host_support import make_artifact

    sidecar = {"scenes": [
        {"id": "intro", "start": 0, "end": 4, "label": "Acme intro"},
        {"id": "features", "start": 4, "end": 16, "label": "Features"},
    ], "variants": [
        {"name": "default", "file": "promo.mp4", "aspect": "16:9", "language": "en"},
        {"name": "vertical", "file": "promo-9x16.mp4", "aspect": "9:16", "language": "en"},
    ]}
    source, folder, metadata = make_artifact(
        tmp_path, files={"promo.mp4": "", "promo.video.json": json.dumps(sidecar)},
        metadata={"type": "video", "primary": "promo.mp4"},
    )
    (folder / "promo.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42" * 300_000)
    monkeypatch.setattr(quick_ep, "_owner_workspace", awaitable(lambda *_a: (source, folder, metadata, {"canEdit": True})))
    return folder


def test_a_video_goes_to_the_agent_with_its_scene_named(client, fake_anton, video_artifact):
    response = post(
        client, ARTIFACT_ID, message="This caption is too fast",
        anchor={"kind": "time", "start": 12.4, "end": 15.0}, expectedRevisionId="anything",
    )

    assert response.status_code == 200, response.text
    events = events_of(response.text)
    assert [name for name, _ in events] == ["route", "done"]
    assert events[0][1] == {"route": "agent", "confidence": 1.0, "ms": 0, "reason": "video_not_editable"}
    done = events[1][1]
    assert done["status"] == "agent"
    assert done["scope"] == {
        "anchor": {"kind": "time", "start": 12.4, "end": 15.0},
        "scenes": [{"id": "features", "start": 4.0, "end": 16.0, "label": "Features"}],
        "line": "At 0:12–0:15 (scene: Features)",
        "message": "At 0:12–0:15 (scene: Features)\nThis caption is too fast",
    }
    # Neither Jev nor the editor ran, and no revision of the video was kept.
    assert fake_anton.route_calls == [] and fake_anton.edit_calls == []
    assert not (video_artifact / ".revisions").exists()
    assert not quick_edit_service.quick_edit_locks._held


@pytest.mark.parametrize("variant", ["vertical", "9:16", "promo-9x16.mp4"])
def test_a_variant_anchor_names_the_version_on_screen(client, fake_anton, video_artifact, variant):
    response = post(
        client, ARTIFACT_ID, message="Move the logo up",
        anchor={"kind": "time", "start": 12.4, "end": 15.0, "variant": variant},
    )

    assert response.status_code == 200, response.text
    scope = events_of(response.text)[-1][1]["scope"]
    assert scope["line"] == "At 0:12–0:15 in the 9:16 version (scene: Features)"
    assert scope["anchor"] == {"kind": "time", "start": 12.4, "end": 15.0, "variant": variant}
    assert scope["variant"] == {"name": "vertical", "file": "promo-9x16.mp4", "aspect": "9:16", "language": "en"}
    assert scope["message"] == "At 0:12–0:15 in the 9:16 version (scene: Features)\nMove the logo up"


def test_a_variant_the_sidecar_does_not_list_is_a_422(client, fake_anton, video_artifact):
    response = post(client, ARTIFACT_ID, message="x", anchor={"kind": "time", "start": 1, "variant": "square"})
    assert response.status_code == 422
    assert "square" in response.json()["detail"] and "vertical" in response.json()["detail"]
    assert not quick_edit_service.quick_edit_locks._held


@pytest.mark.parametrize("variant", ["", "   ", 7, "a" * 65, "two\nlines"])
def test_a_malformed_variant_is_a_422(client, fake_anton, artifact, variant):
    _folder, _metadata, artifact_id = artifact
    response = post(client, artifact_id, message="x", anchor={"kind": "time", "start": 1, "variant": variant})
    assert response.status_code == 422


def test_inserting_a_clip_is_the_anchor_plus_the_clients_message(client, fake_anton, video_artifact):
    """Insert clip is message-only: the client names the clip in the message,
    and a long one keeps both the scope line and every character of it."""
    message = (
        "Insert the clip from artifact 0f1e2d3c4b5a69788796a5b4c3d2e1f0, file clip.mp4, at this point. "
        + "Keep the music under it. " * 140
    )[: quick_ep.MAX_MESSAGE_CHARS]
    response = post(client, ARTIFACT_ID, message=message, anchor={"kind": "time", "start": 4, "variant": "default"})

    assert response.status_code == 200, response.text
    scope = events_of(response.text)[-1][1]["scope"]
    assert scope["line"] == "At 0:04 in the 16:9 version (scene: Features)"
    assert scope["message"] == f"{scope['line']}\n{message}"


def test_a_whole_video_change_goes_to_the_agent_unscoped(client, fake_anton, video_artifact):
    response = post(client, ARTIFACT_ID, message="Make it more corporate", forceRoute="edit")
    done = events_of(response.text)[-1][1]
    assert done["status"] == "agent"
    assert "scope" not in done


ARTIFACT_ID = "0123456789abcdef0123456789abcdef"


def _with_audio(folder, audio):
    sidecar = json.loads((folder / "promo.video.json").read_text())
    (folder / "promo.video.json").write_text(json.dumps({**sidecar, "audio": audio}))


def test_a_track_anchor_names_the_track_and_whole_means_the_whole_video(client, fake_anton, video_artifact):
    _with_audio(video_artifact, {"music": {"file": "promo.music.mp3"}, "voiceover": {"file": "promo.voice.mp3"}})

    whole = post(client, ARTIFACT_ID, message="Calmer", anchor={"kind": "time", "start": 0, "track": "music"})
    ranged = post(
        client, ARTIFACT_ID, message="Slower", anchor={"kind": "time", "start": 12.4, "end": 20, "track": "voice"},
    )

    assert whole.status_code == 200, whole.text
    scope = events_of(whole.text)[-1][1]["scope"]
    assert scope["line"] == "Music, whole video" and scope["scenes"] == []
    assert scope["message"] == "Music, whole video\nCalmer"
    assert events_of(ranged.text)[-1][1]["scope"]["line"] == "Voice-over, 0:12–0:20 (scene: Features)"


def test_a_track_the_sidecar_does_not_list_is_a_422(client, fake_anton, video_artifact):
    _with_audio(video_artifact, {"music": {"file": "promo.music.mp3"}})
    response = post(client, ARTIFACT_ID, message="x", anchor={"kind": "time", "start": 1, "track": "voice"})
    assert response.status_code == 422 and "voice-over" in response.json()["detail"]
    # An older sidecar names no tracks, so says nothing either way.
    _with_audio(video_artifact, None)
    assert post(client, ARTIFACT_ID, message="x", anchor={"kind": "time", "start": 1, "track": "sfx"}).status_code == 200


def test_an_unknown_track_is_a_422(client, fake_anton, video_artifact):
    response = post(client, ARTIFACT_ID, message="x", anchor={"kind": "time", "start": 1, "track": "drums"})
    assert response.status_code == 422
