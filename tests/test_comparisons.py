"""Model comparisons: two sides of one task, each an ordinary conversation in a
hidden sandbox project, contained until the user continues with one."""
from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cowork.api.v1.endpoints import comparisons as comparisons_ep
from cowork.api.v1.endpoints import projects as projects_ep
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.db.session import get_open_session
from cowork.models.comparison import ComparisonSide
from cowork.models.conversation import Conversation
from cowork.models.project import Project
from cowork.services.projects import COMPARISON_SANDBOX_PREFIX, ProjectService


class _StubHarness:
    id = "stub"

    def __init__(self):
        self.calls: list[dict] = []

    def stream_response(self, **kwargs):
        self.calls.append(kwargs)
        return None

    async def formatter(self, stream, model, event_sink, **_kwargs):
        event_sink(
            "response.output_text.delta",
            {"type": "response.output_text.delta", "delta": "ok"},
        )
        if False:
            yield


@pytest.fixture()
def harness():
    return _StubHarness()


@pytest.fixture()
def client(harness):
    """Yield a fresh feature client under the fake harness and close it after use."""
    with patch("cowork.handlers.responses.get_harness", return_value=harness):
        app = FastAPI()
        app.include_router(projects_ep.router, prefix="/api/v1/projects")
        app.include_router(comparisons_ep.router, prefix="/api/v1/comparisons")
        test_client = TestClient(app)
        try:
            yield test_client
        finally:
            test_client.close()


@pytest.fixture()
def canonical_client(harness):
    """Build and close a full-server client while the fake harness is installed."""
    from cowork.server import create_app

    with patch("cowork.handlers.responses.get_harness", return_value=harness):
        test_client = TestClient(create_app())
        try:
            yield test_client
        finally:
            test_client.close()


def _create(client, *, title="Build a sales dashboard", source_project_id=None, sides=None):
    body = {
        "title": title,
        "sides": sides or [
            {"model": "kimi", "reasoningEffort": None},
            {"model": "qwen", "reasoningEffort": "xhigh"},
        ],
    }
    if source_project_id is not None:
        body["sourceProjectId"] = str(source_project_id)
    return client.post("/api/v1/comparisons/", json=body)


def _project(project_id) -> Project:
    session = get_open_session()
    try:
        return session.get(Project, UUID(str(project_id)))
    finally:
        session.close()


def _conversation(conversation_id) -> Conversation | None:
    session = get_open_session()
    try:
        return session.get(Conversation, UUID(str(conversation_id)))
    finally:
        session.close()


def _handle(*, running: bool):
    """A real RunHandle, so `is_running` has the shape production code sees."""
    from cowork.streaming.registry import RunHandle

    return RunHandle(
        conversation_id="c", turn_id=0, buffer=None,
        task=SimpleNamespace(done=lambda: not running),
    )


def _real_project(client, name: str) -> dict:
    r = client.post("/api/v1/projects/", json={"name": name})
    assert r.status_code == 201, r.text
    return r.json()


def test_create_makes_two_sides_each_in_its_own_sandbox(canonical_client):
    r = _create(canonical_client)
    assert r.status_code == 201, r.text
    body = r.json()
    assert [s["label"] for s in body["sides"]] == ["a", "b"]
    assert body["verdict"] is None

    a, b = body["sides"]
    assert a["projectId"] != b["projectId"]
    for side, model, effort in ((a, "kimi", None), (b, "qwen", "xhigh")):
        assert side["model"] == model
        assert side["reasoningEffort"] == effort
        assert side["turnCount"] == 0
        project = _project(side["projectId"])
        assert project.name.startswith(COMPARISON_SANDBOX_PREFIX)
        assert Path(project.path).is_dir()
        conversation = _conversation(side["conversationId"])
        assert conversation.project_id == project.id
        assert conversation.model == model
        assert conversation.reasoning_effort == effort
        # Pinned to Anton: the model pick only drives the Anton harness.
        assert conversation.harness == "anton"


def test_both_sandboxes_read_the_same_to_the_agent(client):
    # The harness writes the project's label into the system prompt; the two
    # sides' prompts must differ by nothing but the model.
    body = _create(client, title="Same label").json()
    labels = {_project(s["projectId"]).display_name for s in body["sides"]}
    assert labels == {"Same label"}


def test_create_rejects_anything_but_two_sides(canonical_client):
    r = canonical_client.post(
        "/api/v1/comparisons/",
        json={"title": "x", "sides": [{"model": "kimi"}]},
    )
    assert r.status_code == 422


def test_create_rejects_a_sandbox_as_the_source(client):
    first = _create(client).json()
    r = _create(client, source_project_id=first["sides"][0]["projectId"])
    assert r.status_code == 400, r.text


def test_create_from_an_unknown_project_is_404(client):
    r = _create(client, source_project_id=uuid4())
    assert r.status_code == 404, r.text


def test_sandboxes_and_their_tasks_are_hidden_from_lists(canonical_client):
    body = _create(canonical_client, title="hidden-from-lists").json()
    project_ids = {s["projectId"] for s in body["sides"]}
    conversation_ids = {s["conversationId"] for s in body["sides"]}

    listed = {p["id"] for p in canonical_client.get("/api/v1/projects/").json()}
    assert not project_ids & listed

    all_tasks = canonical_client.get("/api/v1/conversations/", params={"project": "all", "limit": 500}).json()
    assert not conversation_ids & {c["id"] for c in all_tasks["conversations"]}

    results = canonical_client.get("/api/v1/search", params={"q": "hidden-from-lists"}).json()["results"]
    assert not conversation_ids & {r["id"] for r in results}

    # Still reachable directly: the Compare screen opens each side.
    side = body["sides"][0]
    assert canonical_client.get(f"/api/v1/conversations/{side['conversationId']}").status_code == 200
    in_project = canonical_client.get("/api/v1/conversations/", params={"project_id": side["projectId"]}).json()
    assert side["conversationId"] in {c["id"] for c in in_project["conversations"]}


def test_a_project_whose_name_only_resembles_the_prefix_stays_listed(canonical_client):
    # `_` is a LIKE wildcard. Unescaped, the cross-project filter would also
    # hide a real project named `acomparison-...`.
    project = _real_project(canonical_client, "acomparison-quarterly")
    r = canonical_client.post("/api/v1/conversations/", json={"title": "kept", "projectId": project["id"]})
    assert r.status_code == 201, r.text
    all_tasks = canonical_client.get("/api/v1/conversations/", params={"project": "all", "limit": 500}).json()
    assert r.json()["id"] in {c["id"] for c in all_tasks["conversations"]}


def test_sandbox_artifacts_are_hidden_from_the_unfiltered_list_only(canonical_client):
    body = _create(canonical_client).json()
    side = body["sides"][0]
    slug = f"side-dashboard-{uuid4().hex[:8]}"
    folder = Path(_project(side["projectId"]).path) / ".anton" / "artifacts" / slug
    folder.mkdir(parents=True)
    (folder / "index.html").write_text("<h1>side</h1>")
    (folder / "metadata.json").write_text('{"type": "html-app", "primary": "index.html"}')

    def titles(cards):
        return {card.get("title") for card in cards}

    own = canonical_client.get("/api/v1/artifacts/", params={"project_id": side["projectId"]}).json()
    assert slug in titles(own)
    everything = canonical_client.get("/api/v1/artifacts/").json()
    assert slug not in titles(everything)


def _seed_source(root: Path) -> None:
    (root / "data").mkdir(parents=True, exist_ok=True)
    (root / "data" / "sales.csv").write_text("region,total\nwest,10\n")
    (root / "notes.md").write_text("# notes")
    (root / ".anton" / "memory").mkdir(parents=True, exist_ok=True)
    (root / ".anton" / "anton.md").write_text("Always use EUR.")
    (root / ".anton" / "memory" / "rules.md").write_text("- prefer bar charts")
    (root / ".anton" / "artifacts" / "live-report").mkdir(parents=True, exist_ok=True)
    (root / ".anton" / "artifacts" / "live-report" / ".published.json").write_text("{}")
    (root / ".anton" / "episodes").mkdir(parents=True, exist_ok=True)
    (root / ".anton" / "episodes" / "e.jsonl").write_text("{}")


def test_create_from_a_project_copies_its_files_into_both_sides(client, tmp_path):
    source = _real_project(client, "copy-source")
    root = Path(source["path"])
    _seed_source(root)
    outside = tmp_path / "outside.txt"
    outside.write_text("not yours")
    os.symlink(outside, root / "link.txt")

    body = _create(client, source_project_id=source["id"]).json()
    assert body["sourceProjectLabel"] == "copy-source"
    for side in body["sides"]:
        dest = Path(_project(side["projectId"]).path)
        assert (dest / "data" / "sales.csv").read_text() == "region,total\nwest,10\n"
        assert (dest / "notes.md").is_file()
        assert (dest / ".anton" / "anton.md").read_text() == "Always use EUR."
        assert (dest / ".anton" / "memory" / "rules.md").is_file()
        # Artifacts carry publish records and ids; episodes are history.
        assert not (dest / ".anton" / "artifacts" / "live-report").exists()
        assert not (dest / ".anton" / "episodes").exists()
        # A link is never followed.
        assert not (dest / "link.txt").exists()
    # The source is untouched.
    assert (root / ".anton" / "artifacts" / "live-report" / ".published.json").is_file()


@pytest.fixture()
def hosted(tmp_path, monkeypatch):
    """An org-mode session on its own in-memory database, as a hosted member."""
    monkeypatch.setenv("COWORK_HOME", str(tmp_path))
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setenv("COWORK_SHARED_DIR", str(tmp_path))
    from cowork.common.settings.app_settings import get_app_settings

    get_app_settings.cache_clear()
    from sqlalchemy.pool import StaticPool
    from sqlmodel import Session, SQLModel, create_engine

    from cowork.db.scoped import TenantScope

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine)
    org = "6ba7b810-9dad-11d1-80b4-00c04fd430c8"
    session = ScopedSession(Session(engine), TenantScope(True, org, "alice"))
    try:
        yield SimpleNamespace(session=session, org=org)
    finally:
        session.close()
        get_app_settings.cache_clear()


def test_a_hosted_side_reads_the_source_projects_files_from_its_own_workspace(hosted, tmp_path):
    from cowork.services.comparisons import ComparisonService, SideSpec
    from cowork.services.files import stage_project_instructions

    source_root = tmp_path / "source"
    _seed_source(source_root)
    source = Project(name="source", path=str(source_root))
    hosted.session.add(source)
    hosted.session.commit()

    comparison = ComparisonService(hosted.session).create_comparison(
        title="t", sides=[SideSpec("kimi"), SideSpec("qwen")], source_project_id=source.id
    )

    for side in comparison.sides:
        sandbox = Path(hosted.session.get(Project, side.project_id).path)
        # A hosted turn sees only this folder.
        workspace = sandbox / "conversations" / str(side.conversation_id)
        assert (workspace / "data" / "sales.csv").read_text() == "region,total\nwest,10\n"
        assert (workspace / "notes.md").is_file()
        assert not (sandbox / "data").exists()
        # Instructions stay at the root, where each turn stages them from.
        assert stage_project_instructions(sandbox, side.conversation_id)
        assert (workspace / ".anton" / "anton.md").read_text() == "Always use EUR."
        assert (sandbox / ".anton" / "memory" / "rules.md").is_file()
        assert not (workspace / ".anton" / "memory").exists()
    # A hosted carry moves the workspace whole, so nothing is hashed or kept.
    assert comparison.copied_files is None


def test_a_desktop_comparison_keeps_one_manifest_and_the_history_list_does_not_load_it(client):
    import sqlalchemy as sa

    from cowork.models.comparison import Comparison
    from cowork.services.comparisons import ComparisonService

    source = _real_project(client, "manifest-source")
    _seed_source(Path(source["path"]))
    body = _create(client, source_project_id=source["id"]).json()

    session = get_open_session()
    try:
        comparison = session.get(Comparison, UUID(body["id"]))
        assert set(comparison.copied_files) == {"data/sales.csv", "notes.md"}
        session.expunge_all()
        listed = [c for c in ComparisonService(ScopedSession(session, LOCAL_SCOPE)).list_comparisons(limit=200) if c.id == comparison.id]
        assert "copied_files" in sa.inspect(listed[0]).unloaded
    finally:
        session.close()


@pytest.mark.parametrize("folder", ["conversations", "Conversations"])
def test_copy_skips_member_workspaces_only_on_a_hosted_deployment(tmp_path, folder):
    from cowork.services.comparisons import copy_project_files

    src = tmp_path / "src"
    (src / folder / "someone-else").mkdir(parents=True)
    (src / folder / "someone-else" / "private.txt").write_text("private")
    for org_mode, expected in ((True, False), (False, True)):
        dest = tmp_path / f"dest-{org_mode}"
        dest.mkdir()
        copy_project_files(src, dest, org_mode=org_mode)
        assert (dest / folder / "someone-else" / "private.txt").exists() is expected


def test_copy_does_not_descend_through_a_linked_directory(tmp_path):
    from cowork.services.comparisons import copy_project_files

    other = tmp_path / "other-org"
    other.mkdir()
    (other / "secret.txt").write_text("secret")
    src = tmp_path / "src"
    src.mkdir()
    os.symlink(other, src / "planted")
    dest = tmp_path / "dest"
    dest.mkdir()
    assert copy_project_files(src, dest, org_mode=True) == 0
    assert not (dest / "planted").exists()


def test_a_project_too_big_to_copy_is_refused_and_leaves_nothing_behind(client, monkeypatch):
    from cowork.services import comparisons

    source = _real_project(client, "too-big")
    root = Path(source["path"])
    for i in range(3):
        (root / f"f{i}.txt").write_text("x")
    monkeypatch.setattr(comparisons, "_COPY_MAX_FILES", 2)

    before = {p.name for p in ProjectService(ScopedSession(get_open_session(), LOCAL_SCOPE)).list_projects()}
    r = _create(client, source_project_id=source["id"])
    assert r.status_code == 413, r.text
    after = {p.name for p in ProjectService(ScopedSession(get_open_session(), LOCAL_SCOPE)).list_projects()}
    assert after == before


def test_copy_budget_counts_bytes_as_read(tmp_path, monkeypatch):
    from cowork.services import comparisons

    src = tmp_path / "src"
    src.mkdir()
    (src / "big.bin").write_bytes(b"x" * 10)
    dest = tmp_path / "dest"
    dest.mkdir()
    monkeypatch.setattr(comparisons, "_COPY_MAX_BYTES", 9)
    with pytest.raises(comparisons.ProjectTooLargeToCopyError):
        comparisons.copy_project_files(src, dest, org_mode=False)


def test_verdicts_are_kept_per_turn_and_the_latest_is_the_verdict(canonical_client):
    cid = _create(canonical_client).json()["id"]
    r = canonical_client.put(f"/api/v1/comparisons/{cid}/verdicts/0", json={"winner": "a"})
    assert r.status_code == 200, r.text
    assert r.json()["verdict"] == "a"

    r = canonical_client.put(f"/api/v1/comparisons/{cid}/verdicts/1", json={"winner": "b"})
    assert r.json()["verdict"] == "b"
    # Changing an earlier turn's verdict rewrites that turn, not the latest.
    r = canonical_client.put(f"/api/v1/comparisons/{cid}/verdicts/0", json={"winner": "tie"})
    body = r.json()
    assert [(v["turnIndex"], v["winner"]) for v in body["verdicts"]] == [(0, "tie"), (1, "b")]
    assert body["verdict"] == "b"


def test_verdict_rejects_an_unknown_winner(canonical_client):
    cid = _create(canonical_client).json()["id"]
    r = canonical_client.put(f"/api/v1/comparisons/{cid}/verdicts/0", json={"winner": "both"})
    assert r.status_code == 422


def test_verdict_rejects_a_negative_turn(client):
    cid = _create(client).json()["id"]
    r = client.put(f"/api/v1/comparisons/{cid}/verdicts/-1", json={"winner": "a"})
    assert r.status_code == 400


def test_list_and_get(canonical_client):
    cid = _create(canonical_client, title="listed one").json()["id"]
    listed = canonical_client.get("/api/v1/comparisons/").json()["comparisons"]
    assert cid in {c["id"] for c in listed}
    assert canonical_client.get(f"/api/v1/comparisons/{cid}").json()["title"] == "listed one"
    assert canonical_client.get(f"/api/v1/comparisons/{uuid4()}").status_code == 404


def test_continue_moves_the_side_into_a_real_project(canonical_client):
    body = _create(canonical_client).json()
    side_a = body["sides"][0]
    project = _real_project(canonical_client, "continue-target")

    r = canonical_client.post(
        f"/api/v1/comparisons/{body['id']}/sides/a/continue", json={"projectId": project["id"]}
    )
    assert r.status_code == 200, r.text
    assert r.json() == {"conversationId": side_a["conversationId"], "projectId": project["id"], "carriedAll": True}
    assert str(_conversation(side_a["conversationId"]).project_id) == project["id"]

    after = canonical_client.get(f"/api/v1/comparisons/{body['id']}").json()
    continued = after["sides"][0]
    assert continued["continuedAt"] is not None
    assert continued["continuedTurnCount"] == 0
    # It is an ordinary task now: listed across projects again.
    all_tasks = canonical_client.get("/api/v1/conversations/", params={"project": "all", "limit": 500}).json()
    assert side_a["conversationId"] in {c["id"] for c in all_tasks["conversations"]}

    again = canonical_client.post(
        f"/api/v1/comparisons/{body['id']}/sides/a/continue", json={"projectId": project["id"]}
    )
    assert again.status_code == 409


def test_continue_refuses_a_sandbox_as_the_destination(client):
    body = _create(client).json()
    r = client.post(
        f"/api/v1/comparisons/{body['id']}/sides/a/continue",
        json={"projectId": body["sides"][1]["projectId"]},
    )
    assert r.status_code == 400, r.text


def test_continue_refuses_while_the_side_is_running(client):
    body = _create(client).json()
    project = _real_project(client, "busy-target")
    running = _handle(running=True)
    with patch("cowork.streaming.registry.registry.get", return_value=running):
        r = client.post(
            f"/api/v1/comparisons/{body['id']}/sides/a/continue", json={"projectId": project["id"]}
        )
    assert r.status_code == 409


def test_continue_rejects_an_unknown_side(canonical_client):
    body = _create(canonical_client).json()
    project = _real_project(canonical_client, "side-c-target")
    r = canonical_client.post(
        f"/api/v1/comparisons/{body['id']}/sides/c/continue", json={"projectId": project["id"]}
    )
    assert r.status_code == 422


def test_delete_removes_the_sandboxes_but_not_a_continued_task(canonical_client):
    body = _create(canonical_client).json()
    a, b = body["sides"]
    project = _real_project(canonical_client, "delete-target")
    # Something the side wrote outside its artifacts.
    (Path(_project(a["projectId"]).path) / "analysis.csv").write_text("region,total\n")
    canonical_client.post(
        f"/api/v1/comparisons/{body['id']}/sides/a/continue",
        json={"projectId": project["id"], "modelLabel": "Kimi"},
    )
    b_path = Path(_project(b["projectId"]).path)

    assert canonical_client.delete(f"/api/v1/comparisons/{body['id']}").status_code == 204
    assert canonical_client.get(f"/api/v1/comparisons/{body['id']}").status_code == 404
    assert _project(b["projectId"]) is None
    assert not b_path.exists()
    assert _conversation(b["conversationId"]) is None
    # The continued side lives on as a task, with its work in its project.
    assert _conversation(a["conversationId"]) is not None
    carried = Path(project["path"]) / "Build a sales dashboard (Kimi)" / "analysis.csv"
    assert carried.read_text() == "region,total\n"


def test_continue_brings_what_the_side_made_or_changed_into_the_project(client, tmp_path):
    source = _real_project(client, "carry-source")
    _seed_source(Path(source["path"]))
    body = _create(client, source_project_id=source["id"]).json()
    a = body["sides"][0]
    sandbox = Path(_project(a["projectId"]).path)
    (sandbox / "notes.md").write_text("# notes, edited by the side")
    (sandbox / "scripts").mkdir()
    (sandbox / "scripts" / "clean.py").write_text("print('clean')")
    outside = tmp_path / "secret.txt"
    outside.write_text("not the side's")
    os.symlink(outside, sandbox / "linked.txt")
    target = _real_project(client, "carry-target")
    (Path(target["path"]) / "notes.md").write_text("# the project's own notes")

    r = client.post(
        f"/api/v1/comparisons/{body['id']}/sides/a/continue",
        json={"projectId": target["id"], "modelLabel": "Claude Opus 5.5"},
    )

    assert r.status_code == 200, r.text
    folder = Path(target["path"]) / "Build a sales dashboard (Claude Opus 5.5)"
    assert (folder / "notes.md").read_text() == "# notes, edited by the side"
    assert (folder / "scripts" / "clean.py").read_text() == "print('clean')"
    # An unchanged copy of the source isn't brought back, and a link is never followed.
    assert not (folder / "data").exists()
    assert not (folder / "linked.txt").exists()
    assert not (folder / ".anton").exists()
    # The project's own files are untouched.
    assert (Path(target["path"]) / "notes.md").read_text() == "# the project's own notes"
    # Everything the task needs is in its project, so the sandbox goes.
    assert _project(a["projectId"]) is None
    assert not sandbox.exists()


def _make_artifact(project_root: Path, slug: str, conversation_id: str) -> Path:
    import json

    folder = project_root / ".anton" / "artifacts" / slug
    folder.mkdir(parents=True)
    (folder / "metadata.json").write_text(json.dumps({"provenance": [{"conversation": conversation_id}]}))
    (folder / "index.html").write_text("<h1>report</h1>")
    return folder


def test_an_artifact_that_cannot_be_moved_keeps_the_sandbox_and_a_retry_moves_it(client, monkeypatch):
    from cowork.services import artifact_move

    body = _create(client).json()
    a = body["sides"][0]
    sandbox = Path(_project(a["projectId"]).path)
    _make_artifact(sandbox, "report", a["conversationId"])
    target = _real_project(client, "artifact-target")
    url = f"/api/v1/comparisons/{body['id']}/sides/a/continue"
    real_move = artifact_move.dir_rename

    def refuse(source, source_name, *_destination):
        raise PermissionError(13, "Permission denied", source_name)

    monkeypatch.setattr(artifact_move, "dir_rename", refuse)
    first = client.post(url, json={"projectId": target["id"]})

    assert first.status_code == 200, first.text
    assert first.json()["carriedAll"] is False
    assert (sandbox / ".anton" / "artifacts" / "report" / "index.html").is_file()
    assert _project(a["projectId"]) is not None
    assert client.get(f"/api/v1/comparisons/{body['id']}").json()["sides"][0]["carryIncomplete"] is True

    monkeypatch.setattr(artifact_move, "dir_rename", real_move)
    again = client.post(url, json={"projectId": target["id"]})

    assert again.json()["carriedAll"] is True
    assert (Path(target["path"]) / ".anton" / "artifacts" / "report" / "index.html").is_file()
    assert _project(a["projectId"]) is None
    assert client.get(f"/api/v1/comparisons/{body['id']}").json()["sides"][0]["carryIncomplete"] is False


@pytest.mark.parametrize("replacement", ["file", "link", "blocked-root"])
def test_an_indexed_refusal_keeps_the_row_and_sandbox_until_retry(client, tmp_path, replacement):
    from cowork.models.task_object import TaskObject
    from cowork.services.task_objects import TaskObjectService

    body = _create(client).json()
    side = body["sides"][0]
    conversation_id = UUID(side["conversationId"])
    project_id = UUID(side["projectId"])
    sandbox = Path(_project(project_id).path)
    folder = _make_artifact(sandbox, "report", str(conversation_id))
    target = _real_project(client, "retry-index")
    url = f"/api/v1/comparisons/{body['id']}/sides/a/continue"

    with get_open_session() as raw:
        session = ScopedSession(raw, LOCAL_SCOPE)
        TaskObjectService(session).index_artifact(conversation_id, project_id, "report")

    def indexed_project():
        with get_open_session() as raw:
            session = ScopedSession(raw, LOCAL_SCOPE)
            row = session.exec(session.select(TaskObject).where(TaskObject.conversation_id == conversation_id)).one()
            return row.project_id

    displaced = folder.parent if replacement == "blocked-root" else folder
    saved = tmp_path / "saved"
    displaced.rename(saved)
    if replacement == "link":
        displaced.symlink_to(saved, target_is_directory=True)
    else:
        displaced.write_text("blocked")

    first = client.post(url, json={"projectId": target["id"]})
    assert first.status_code == 200, first.text
    assert first.json()["carriedAll"] is False
    assert _project(project_id) is not None
    assert indexed_project() == project_id

    displaced.unlink()
    saved.rename(displaced)
    # An unindexed link beside it must not block cleanup on retry.
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    (folder.parent / "unrelated").symlink_to(unrelated, target_is_directory=True)
    again = client.post(url, json={"projectId": target["id"]})
    assert again.status_code == 200, again.text
    assert again.json()["carriedAll"] is True
    assert indexed_project() == UUID(target["id"])
    assert _project(project_id) is None
    assert (Path(target["path"]) / ".anton" / "artifacts" / "report" / "index.html").is_file()
    assert unrelated.is_dir()


def _hosted_continue_with_artifact(hosted, tmp_path, *, indexed: bool):
    """A hosted side whose sandbox holds one artifact the move will skip:
    indexed to the side with no owner row (a failed owner write at turn end),
    or never indexed (org mode does not scan the disk)."""
    from cowork.services.comparisons import ComparisonService, SideSpec
    from cowork.services.task_objects import TaskObjectService

    service = ComparisonService(hosted.session)
    comparison = service.create_comparison(title="t", sides=[SideSpec("kimi"), SideSpec("qwen")])
    side = comparison.sides[0]
    sandbox = Path(hosted.session.get(Project, side.project_id).path)
    folder = _make_artifact(sandbox, "report", str(side.conversation_id))
    if indexed:
        TaskObjectService(hosted.session).index_artifact(side.conversation_id, side.project_id, "report")
    destination_root = tmp_path / "projects" / "real"
    destination_root.mkdir(parents=True)
    destination = Project(name="real", path=str(destination_root))
    hosted.session.add(destination)
    hosted.session.commit()
    continued = service.continue_side(comparison.id, "a", destination.id)
    return service, comparison, side, sandbox, folder, continued


@pytest.mark.parametrize("indexed", [True, False], ids=["indexed-without-owner", "never-indexed"])
def test_a_hosted_continue_keeps_an_artifact_the_move_skipped(hosted, tmp_path, indexed):
    service, comparison, side, sandbox, folder, continued = _hosted_continue_with_artifact(
        hosted, tmp_path, indexed=indexed
    )

    assert continued.carried_all is False
    assert (folder / "index.html").read_text() == "<h1>report</h1>"
    assert hosted.session.get(Project, side.project_id) is not None
    # The screen offers the rest for as long as the sandbox holds it.
    assert service.continued_sides([service.get_comparison(comparison.id)])[side.id].carry_incomplete is True


def test_a_desktop_continue_keeps_an_artifact_it_could_not_index(client):
    body = _create(client).json()
    a = body["sides"][0]
    sandbox = Path(_project(a["projectId"]).path)
    folder = sandbox / ".anton" / "artifacts" / "report"
    folder.mkdir(parents=True)
    # No provenance: nothing ties it to the side, so it is never indexed or moved.
    (folder / "index.html").write_text("<h1>report</h1>")
    target = _real_project(client, "unindexed-target")

    r = client.post(f"/api/v1/comparisons/{body['id']}/sides/a/continue", json={"projectId": target["id"]})

    assert r.status_code == 200, r.text
    assert r.json()["carriedAll"] is False
    assert (folder / "index.html").is_file()
    assert _project(a["projectId"]) is not None
    assert client.get(f"/api/v1/comparisons/{body['id']}").json()["sides"][0]["carryIncomplete"] is True


def test_a_hosted_continue_keeps_the_sandbox_when_its_artifacts_cannot_be_read(hosted, tmp_path):
    from cowork.services.comparisons import ComparisonService, SideSpec

    service = ComparisonService(hosted.session)
    comparison = service.create_comparison(title="t", sides=[SideSpec("kimi"), SideSpec("qwen")])
    side = comparison.sides[0]
    sandbox = Path(hosted.session.get(Project, side.project_id).path)
    folder = _make_artifact(sandbox, "report", str(side.conversation_id))
    artifacts = folder.parent
    destination_root = tmp_path / "projects" / "real"
    destination_root.mkdir(parents=True)
    destination = Project(name="real", path=str(destination_root))
    hosted.session.add(destination)
    hosted.session.commit()
    artifacts.chmod(0)
    try:
        continued = service.continue_side(comparison.id, "a", destination.id)
    finally:
        artifacts.chmod(0o755)

    assert continued.carried_all is False
    assert (folder / "index.html").is_file()


def test_a_link_in_the_artifacts_folder_does_not_keep_the_sandbox(client, tmp_path):
    body = _create(client).json()
    a = body["sides"][0]
    sandbox = Path(_project(a["projectId"]).path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (sandbox / ".anton" / "artifacts").mkdir(parents=True)
    (sandbox / ".anton" / "artifacts" / "planted").symlink_to(elsewhere, target_is_directory=True)
    target = _real_project(client, "link-target")

    r = client.post(f"/api/v1/comparisons/{body['id']}/sides/a/continue", json={"projectId": target["id"]})

    assert r.json()["carriedAll"] is True
    assert _project(a["projectId"]) is None
    # Removing the sandbox removed the link, not what it pointed at.
    assert elsewhere.is_dir()


def test_a_sandbox_with_only_an_artifacts_lock_folder_is_still_removed(client):
    body = _create(client).json()
    a = body["sides"][0]
    sandbox = Path(_project(a["projectId"]).path)
    (sandbox / ".anton" / "artifacts" / ".locks").mkdir(parents=True)
    target = _real_project(client, "locks-target")

    r = client.post(f"/api/v1/comparisons/{body['id']}/sides/a/continue", json={"projectId": target["id"]})

    assert r.json()["carriedAll"] is True
    assert _project(a["projectId"]) is None


def test_continue_with_nothing_new_makes_no_folder(client):
    source = _real_project(client, "untouched-source")
    _seed_source(Path(source["path"]))
    body = _create(client, source_project_id=source["id"]).json()
    target = _real_project(client, "untouched-target")

    client.post(f"/api/v1/comparisons/{body['id']}/sides/a/continue", json={"projectId": target["id"]})

    assert sorted(p.name for p in Path(target["path"]).iterdir() if not p.name.startswith(".")) == []


def test_continue_keeps_the_sandbox_when_the_work_cannot_all_be_carried(client, monkeypatch):
    from cowork.services import comparisons

    body = _create(client).json()
    a = body["sides"][0]
    sandbox = Path(_project(a["projectId"]).path)
    for i in range(3):
        (sandbox / f"out{i}.csv").write_text("x")
    monkeypatch.setattr(comparisons, "_COPY_MAX_FILES", 1)
    target = _real_project(client, "partial-target")

    r = client.post(f"/api/v1/comparisons/{body['id']}/sides/a/continue", json={"projectId": target["id"]})

    assert r.status_code == 200, r.text
    assert (sandbox / "out2.csv").is_file()
    assert _project(a["projectId"]) is not None
    assert client.delete(f"/api/v1/comparisons/{body['id']}").status_code == 204
    # Still kept after the comparison is deleted: it holds work the project doesn't have.
    assert (sandbox / "out2.csv").is_file()


def test_a_file_that_cannot_be_copied_keeps_the_sandbox(tmp_path):
    from cowork.services.comparisons import copy_side_changes

    sandbox, destination = tmp_path / "s", tmp_path / "d"
    sandbox.mkdir()
    destination.mkdir()
    (sandbox / "ok.txt").write_text("ok")
    unreadable = sandbox / "locked.txt"
    unreadable.write_text("x")
    unreadable.chmod(0)
    try:
        result = copy_side_changes(sandbox, destination, "Run (Kimi)", copied={})
    finally:
        unreadable.chmod(0o644)

    assert (result.files, result.complete) == (1, False)


def test_a_desktop_side_brings_back_a_folder_named_conversations(client):
    body = _create(client).json()
    a = body["sides"][0]
    sandbox = Path(_project(a["projectId"]).path)
    # Only a hosted project keeps task workspaces in `conversations/`; on the
    # desktop that name is the user's.
    (sandbox / "conversations").mkdir()
    (sandbox / "conversations" / "interview.md").write_text("notes")
    target = _real_project(client, "conversations-target")

    r = client.post(
        f"/api/v1/comparisons/{body['id']}/sides/a/continue", json={"projectId": target["id"], "modelLabel": "Kimi"}
    )

    assert r.status_code == 200, r.text
    carried = Path(target["path"]) / "Build a sales dashboard (Kimi)" / "conversations" / "interview.md"
    assert carried.read_text() == "notes"


def test_a_folder_that_cannot_be_read_keeps_the_sandbox(tmp_path):
    from cowork.services.comparisons import copy_side_changes

    sandbox, destination = tmp_path / "s", tmp_path / "d"
    (sandbox / "locked").mkdir(parents=True)
    destination.mkdir()
    (sandbox / "locked" / "results.csv").write_text("x")
    (sandbox / "ok.txt").write_text("ok")
    (sandbox / "locked").chmod(0)
    try:
        result = copy_side_changes(sandbox, destination, "Run (Kimi)", copied={})
    finally:
        (sandbox / "locked").chmod(0o755)

    assert (result.files, result.complete) == (1, False)


def test_a_folder_deeper_than_the_walk_keeps_the_sandbox(tmp_path, monkeypatch):
    from cowork.services import comparisons

    sandbox, destination = tmp_path / "s", tmp_path / "d"
    (sandbox / "a" / "b").mkdir(parents=True)
    destination.mkdir()
    (sandbox / "a" / "b" / "deep.txt").write_text("x")
    monkeypatch.setattr(comparisons, "_COPY_MAX_DEPTH", 1)

    assert comparisons.copy_side_changes(sandbox, destination, "Run (Kimi)", copied={}).complete is False


def test_a_copy_cut_short_leaves_no_partial_file_in_the_project(tmp_path, monkeypatch):
    from cowork.services import comparisons

    sandbox, destination = tmp_path / "s", tmp_path / "d"
    sandbox.mkdir()
    destination.mkdir()
    (sandbox / "big.csv").write_text("0123456789")
    monkeypatch.setattr(comparisons, "_COPY_CHUNK", 2)
    monkeypatch.setattr(comparisons, "_COPY_MAX_BYTES", 5)

    result = comparisons.copy_side_changes(sandbox, destination, "Run (Kimi)", copied={})

    assert result.complete is False
    assert list((destination / "Run (Kimi)").iterdir()) == []


def test_a_partial_carry_says_so_and_a_retry_finishes_it_in_the_same_folder(client, monkeypatch):
    from cowork.services import comparisons

    body = _create(client).json()
    a = body["sides"][0]
    sandbox = Path(_project(a["projectId"]).path)
    for i in range(3):
        (sandbox / f"out{i}.csv").write_text(f"x{i}")
    target = _real_project(client, "retry-target")
    url = f"/api/v1/comparisons/{body['id']}/sides/a/continue"
    request = {"projectId": target["id"], "modelLabel": "Kimi"}

    monkeypatch.setattr(comparisons, "_COPY_MAX_FILES", 1)
    first = client.post(url, json=request)
    assert first.status_code == 200, first.text
    assert first.json()["carriedAll"] is False
    assert _project(a["projectId"]) is not None

    monkeypatch.setattr(comparisons, "_COPY_MAX_FILES", 2000)
    again = client.post(url, json=request)

    assert again.status_code == 200, again.text
    assert again.json() == {"conversationId": a["conversationId"], "projectId": target["id"], "carriedAll": True}
    folders = [p.name for p in Path(target["path"]).iterdir() if not p.name.startswith(".")]
    assert folders == ["Build a sales dashboard (Kimi)"]
    folder = Path(target["path"]) / folders[0]
    assert sorted(p.read_text() for p in folder.iterdir()) == ["x0", "x1", "x2"]
    # Everything is in the project now, so the sandbox goes, and the side is done.
    assert _project(a["projectId"]) is None
    assert client.post(url, json=request).status_code == 409


def test_a_retry_never_overwrites_a_carried_file_the_user_has_since_changed(client, monkeypatch):
    from cowork.services import comparisons

    body = _create(client).json()
    a = body["sides"][0]
    sandbox = Path(_project(a["projectId"]).path)
    (sandbox / "a.csv").write_text("side")
    (sandbox / "b.csv").write_text("side")
    target = _real_project(client, "edited-target")
    url = f"/api/v1/comparisons/{body['id']}/sides/a/continue"
    request = {"projectId": target["id"], "modelLabel": "Kimi"}
    monkeypatch.setattr(comparisons, "_COPY_MAX_FILES", 1)
    assert client.post(url, json=request).json()["carriedAll"] is False
    folder = Path(target["path"]) / "Build a sales dashboard (Kimi)"
    (folder / "a.csv").write_text("edited in the project")
    monkeypatch.setattr(comparisons, "_COPY_MAX_FILES", 2000)

    again = client.post(url, json=request)

    # The user's copy wins and counts as carried, so an edit can't keep every
    # retry incomplete and the sandbox around for good.
    assert again.json()["carriedAll"] is True
    assert (folder / "a.csv").read_text() == "edited in the project"
    assert (folder / "b.csv").read_text() == "side"
    assert _project(a["projectId"]) is None


def test_a_partly_carried_side_says_so_and_where_a_retry_goes(client, monkeypatch):
    from cowork.services import comparisons

    body = _create(client).json()
    sandbox = Path(_project(body["sides"][0]["projectId"]).path)
    for i in range(2):
        (sandbox / f"out{i}.csv").write_text(f"x{i}")
    target = _real_project(client, "flag-target")
    url = f"/api/v1/comparisons/{body['id']}/sides/a/continue"

    def sides():
        [listed] = [c["sides"] for c in client.get("/api/v1/comparisons/?limit=200").json()["comparisons"] if c["id"] == body["id"]]
        fetched = client.get(f"/api/v1/comparisons/{body['id']}").json()["sides"]
        assert listed == fetched
        return {s["label"]: (s["carryIncomplete"], s["continuedProjectId"]) for s in fetched}

    assert sides() == {"a": (False, None), "b": (False, None)}
    monkeypatch.setattr(comparisons, "_COPY_MAX_FILES", 1)
    client.post(url, json={"projectId": target["id"]})
    # Read back as stored, not from the Continue response, so it holds after a reload.
    assert sides() == {"a": (True, target["id"]), "b": (False, None)}

    monkeypatch.setattr(comparisons, "_COPY_MAX_FILES", 2000)
    assert client.post(url, json={"projectId": target["id"]}).json()["carriedAll"] is True
    assert sides() == {"a": (False, target["id"]), "b": (False, None)}


def test_the_history_reads_continued_sides_in_one_query_per_table_however_many(client):
    from sqlalchemy import event

    for i in range(3):
        body = _create(client, title=f"page {i}").json()
        target = _real_project(client, f"page-target-{i}")
        client.post(f"/api/v1/comparisons/{body['id']}/sides/a/continue", json={"projectId": target["id"]})
    session = get_open_session()
    engine = session.get_bind()
    session.close()
    statements: list[str] = []

    def record(conn, cursor, statement, *args):
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", record)
    try:
        page = client.get("/api/v1/comparisons/?limit=200").json()["comparisons"]
    finally:
        event.remove(engine, "before_cursor_execute", record)

    assert sum(1 for c in page for side in c["sides"] if side["continuedAt"]) >= 3
    assert sum(1 for s in statements if "FROM projects" in s) == 1
    assert sum(1 for s in statements if "FROM conversations" in s) == 1


def test_a_fully_carried_side_is_not_marked_incomplete(client):
    body = _create(client).json()
    (Path(_project(body["sides"][0]["projectId"]).path) / "out.csv").write_text("x")
    target = _real_project(client, "complete-target")

    client.post(f"/api/v1/comparisons/{body['id']}/sides/a/continue", json={"projectId": target["id"]})

    side = client.get(f"/api/v1/comparisons/{body['id']}").json()["sides"][0]
    assert (side["carryIncomplete"], side["continuedProjectId"]) == (False, target["id"])


def test_a_file_that_appears_while_its_copy_is_written_is_never_replaced(tmp_path, monkeypatch):
    from cowork.services import comparisons

    sandbox, destination = tmp_path / "s", tmp_path / "d"
    sandbox.mkdir()
    destination.mkdir()
    (sandbox / "report.md").write_text("from the side")
    real_copy = comparisons._copy_file

    def copy_then_race(src, dst, name, budget, **kwargs):
        real_copy(src, dst, name, budget, **kwargs)
        # A sync client or editor writes the same name between the check and the publish.
        (destination / "Run (Kimi)" / name).write_text("written meanwhile")

    monkeypatch.setattr(comparisons, "_copy_file", copy_then_race)

    result = comparisons.copy_side_changes(sandbox, destination, "Run (Kimi)", copied={})

    folder = destination / "Run (Kimi)"
    assert (folder / "report.md").read_text() == "written meanwhile"
    assert sorted(p.name for p in folder.iterdir()) == ["report.md"]
    assert result.complete is True


# EINVAL and EACCES: how Windows reports a FAT/exFAT drive or a network share.
@pytest.mark.parametrize("errno_name", ["EXDEV", "EPERM", "ENOTSUP", "EINVAL", "EACCES"])
def test_without_hard_links_a_file_is_still_carried_and_never_replaces_one(tmp_path, monkeypatch, errno_name):
    import errno

    from cowork.services import comparisons

    sandbox, destination = tmp_path / "s", tmp_path / "d"
    sandbox.mkdir()
    destination.mkdir()
    (sandbox / "new.md").write_text("new")
    (sandbox / "raced.md").write_text("from the side")

    def no_links(*args, **kwargs):
        raise OSError(getattr(errno, errno_name), "no hard links here")

    monkeypatch.setattr(comparisons.os, "link", no_links)
    real_copy = comparisons._copy_file

    def copy_then_race(src, dst, name, budget, **kwargs):
        real_copy(src, dst, name, budget, **kwargs)
        if name == "raced.md":
            (destination / "Run (Kimi)" / name).write_text("written meanwhile")

    monkeypatch.setattr(comparisons, "_copy_file", copy_then_race)

    result = comparisons.copy_side_changes(sandbox, destination, "Run (Kimi)", copied={})

    folder = destination / "Run (Kimi)"
    assert (folder / "new.md").read_text() == "new"
    assert (folder / "raced.md").read_text() == "written meanwhile"
    assert sorted(p.name for p in folder.iterdir()) == ["new.md", "raced.md"]
    assert result.complete is True


def test_an_entry_that_cannot_be_stat_ed_keeps_the_sandbox(tmp_path, monkeypatch):
    from cowork.services import comparisons

    sandbox, destination = tmp_path / "s", tmp_path / "d"
    sandbox.mkdir()
    destination.mkdir()
    (sandbox / "ok.txt").write_text("ok")
    (sandbox / "vanishing.txt").write_text("x")
    real_lstat = comparisons.dir_lstat

    def lstat(directory, name):
        if name == "vanishing.txt":
            raise PermissionError(name)
        return real_lstat(directory, name)

    monkeypatch.setattr(comparisons, "dir_lstat", lstat)

    result = comparisons.copy_side_changes(sandbox, destination, "Run (Kimi)", copied={})

    assert (result.files, result.complete) == (1, False)


def test_a_folder_whose_listing_fails_keeps_the_sandbox(tmp_path, monkeypatch):
    from cowork.services import comparisons

    sandbox, destination = tmp_path / "s", tmp_path / "d"
    (sandbox / "sub").mkdir(parents=True)
    destination.mkdir()
    (sandbox / "sub" / "inner.txt").write_text("x")
    (sandbox / "ok.txt").write_text("ok")
    real_scandir = comparisons.dir_scandir

    def scandir(directory):
        if directory.path.name == "sub":
            raise OSError("listing failed")
        return real_scandir(directory)

    monkeypatch.setattr(comparisons, "dir_scandir", scandir)

    result = comparisons.copy_side_changes(sandbox, destination, "Run (Kimi)", copied={})

    assert (result.files, result.complete) == (1, False)


def test_a_hosted_workspace_that_is_a_link_is_not_followed(tmp_path):
    from cowork.services.comparisons import _carry_side_work

    side = SimpleNamespace(conversation_id=uuid4())
    sandbox, destination, elsewhere = tmp_path / "sandbox", tmp_path / "project", tmp_path / "elsewhere"
    (sandbox / "conversations").mkdir(parents=True)
    elsewhere.mkdir()
    (elsewhere / "secret.txt").write_text("not the side's")
    (sandbox / "conversations" / str(side.conversation_id)).symlink_to(elsewhere)
    destination.mkdir()

    assert _carry_side_work(side, sandbox=sandbox, destination=destination, folder_name="x", org_mode=True) is False
    assert not (destination / "conversations").exists()
    assert (elsewhere / "secret.txt").read_text() == "not the side's"


def test_a_hosted_sandbox_whose_conversations_folder_is_a_link_is_not_followed(tmp_path):
    from cowork.services.comparisons import _carry_side_work

    side = SimpleNamespace(conversation_id=uuid4())
    sandbox, destination, elsewhere = tmp_path / "sandbox", tmp_path / "project", tmp_path / "elsewhere"
    sandbox.mkdir()
    destination.mkdir()
    (elsewhere / str(side.conversation_id)).mkdir(parents=True)
    (elsewhere / str(side.conversation_id) / "secret.txt").write_text("not the side's")
    (sandbox / "conversations").symlink_to(elsewhere)

    assert _carry_side_work(side, sandbox=sandbox, destination=destination, folder_name="x", org_mode=True) is False
    assert (elsewhere / str(side.conversation_id) / "secret.txt").read_text() == "not the side's"
    assert not (destination / "conversations" / str(side.conversation_id)).exists()


def test_a_hosted_project_whose_conversations_folder_is_a_link_is_not_followed(tmp_path):
    from cowork.services.comparisons import _carry_side_work

    side = SimpleNamespace(conversation_id=uuid4())
    sandbox, destination, elsewhere = tmp_path / "sandbox", tmp_path / "project", tmp_path / "elsewhere"
    (sandbox / "conversations" / str(side.conversation_id)).mkdir(parents=True)
    (sandbox / "conversations" / str(side.conversation_id) / "report.md").write_text("the side's")
    destination.mkdir()
    elsewhere.mkdir()
    (destination / "conversations").symlink_to(elsewhere)

    assert _carry_side_work(side, sandbox=sandbox, destination=destination, folder_name="x", org_mode=True) is False
    assert list(elsewhere.iterdir()) == []
    assert (sandbox / "conversations" / str(side.conversation_id) / "report.md").is_file()


def test_a_carried_folder_swapped_for_a_link_before_it_is_opened_is_not_followed(tmp_path, monkeypatch):
    import shutil

    from cowork.services import comparisons

    sandbox, destination, elsewhere = tmp_path / "s", tmp_path / "d", tmp_path / "elsewhere"
    sandbox.mkdir()
    destination.mkdir()
    elsewhere.mkdir()
    (sandbox / "out.csv").write_text("x")
    real_budget = comparisons._CopyBudget

    def swap_then_budget(*args, **kwargs):
        # Between the folder being made and its open, something replaces it.
        shutil.rmtree(destination / "F")
        (destination / "F").symlink_to(elsewhere)
        return real_budget(*args, **kwargs)

    monkeypatch.setattr(comparisons, "_CopyBudget", swap_then_budget)

    with pytest.raises(OSError):
        comparisons.copy_side_changes(sandbox, destination, "F", copied={})
    assert list(elsewhere.iterdir()) == []


def test_a_hosted_workspace_already_in_the_project_is_merged_without_overwriting(tmp_path):
    from cowork.services.comparisons import _carry_side_work

    side = SimpleNamespace(conversation_id=uuid4())
    sandbox, destination = tmp_path / "sandbox", tmp_path / "project"
    workspace = sandbox / "conversations" / str(side.conversation_id)
    (workspace / "out").mkdir(parents=True)
    (workspace / "out" / "chart.png").write_bytes(b"side")
    (workspace / "notes.md").write_text("side")
    target = destination / "conversations" / str(side.conversation_id)
    target.mkdir(parents=True)
    # The task ran in the project after a partial carry, so its workspace exists there.
    (target / "notes.md").write_text("written in the project")

    for _ in range(2):  # the same on every retry
        assert _carry_side_work(side, sandbox=sandbox, destination=destination, folder_name="x", org_mode=True) is True
    assert (target / "notes.md").read_text() == "written in the project"
    assert (target / "out" / "chart.png").read_bytes() == b"side"


@pytest.mark.parametrize("operation", ["_copy_file", "dir_lstat", "dir_link"])
def test_a_failed_workspace_merge_does_not_win_over_a_source_edit_on_retry(hosted, monkeypatch, operation):
    import errno

    from cowork.services import comparisons
    from cowork.services.conversations import ConversationService
    from cowork.services.project_give_back import give_back_conversation

    projects = ProjectService(hosted.session)
    source = projects.create_project("team")
    dest = projects.create_project("personal-team")
    task = ConversationService(hosted.session).create_conversation(topic="report", project_id=source.id)
    workspace = Path(source.path) / "conversations" / str(task.id)
    target = Path(dest.path) / "conversations" / str(task.id)
    (workspace / "out").mkdir(parents=True)
    target.mkdir(parents=True)
    (workspace / "keep.md").write_text("source")
    (target / "keep.md").write_text("recipient")
    first = workspace / "out" / "a.csv"
    first.write_text("before")
    (workspace / "out" / "b.csv").write_text("second")
    actual = getattr(comparisons, operation)

    def fail_second(*args, **kwargs):
        if "b.csv" in args:
            if operation != "dir_lstat":
                assert (target / "out" / "a.csv").read_text() == "before"
            raise OSError(errno.EIO, "file store unavailable")
        return actual(*args, **kwargs)

    with monkeypatch.context() as patcher:
        patcher.setattr(comparisons, operation, fail_second)
        with pytest.raises(OSError, match="file store unavailable"):
            give_back_conversation(projects, task, source, dest)

    assert task.project_id == source.id
    assert not (target / "out").exists()
    assert (target / "keep.md").read_text() == "recipient"
    first.write_text("edited")
    give_back_conversation(projects, task, source, dest)
    assert task.project_id == dest.id
    assert projects.delete_project(source.id)
    assert not workspace.exists()
    assert (target / "out" / "a.csv").read_text() == "edited"
    assert (target / "out" / "b.csv").read_text() == "second"
    assert (target / "keep.md").read_text() == "recipient"


def test_a_failed_workspace_merge_leaves_a_recipient_edit_in_place(tmp_path, monkeypatch):
    from cowork.services import comparisons

    sandbox, destination = tmp_path / "sandbox", tmp_path / "project"
    workspace = sandbox / "conversations" / "task"
    target = destination / "conversations" / "task"
    workspace.mkdir(parents=True)
    target.mkdir(parents=True)
    (workspace / "a").write_text("first")
    (workspace / "b").write_text("second")
    actual = comparisons._copy_file

    def edit_then_fail(src, dst, name, *args, **kwargs):
        if name == "b":
            (target / "a").write_text("saved by recipient")
            raise OSError("copy failed")
        return actual(src, dst, name, *args, **kwargs)

    monkeypatch.setattr(comparisons, "_copy_file", edit_then_fail)
    assert not comparisons._carry_hosted_workspace("task", sandbox=sandbox, destination=destination)
    assert (target / "a").read_text() == "saved by recipient"
    assert (workspace / "a").read_text() == "first"


def test_a_missing_destination_during_workspace_rename_keeps_the_sandbox(tmp_path, monkeypatch):
    from cowork.services import comparisons

    sandbox, destination = tmp_path / "sandbox", tmp_path / "project"
    workspace = sandbox / "conversations" / "task"
    workspace.mkdir(parents=True)
    destination.mkdir()

    def destination_gone(*args):
        raise FileNotFoundError("destination gone")

    monkeypatch.setattr(comparisons, "dir_rename", destination_gone)
    assert not comparisons._carry_hosted_workspace("task", sandbox=sandbox, destination=destination)
    assert workspace.is_dir()


def test_a_hosted_merge_brings_the_sides_agent_state_but_not_its_scratchpad_environments(tmp_path):
    from cowork.services.comparisons import _carry_side_work

    side = SimpleNamespace(conversation_id=uuid4())
    sandbox, destination = tmp_path / "sandbox", tmp_path / "project"
    workspace = sandbox / "conversations" / str(side.conversation_id)
    (workspace / ".anton" / "episodes").mkdir(parents=True)
    (workspace / ".anton" / "episodes" / "1.jsonl").write_text("side episode")
    (workspace / ".anton" / "anton.md").write_text("side instructions")
    (workspace / ".anton" / "scratchpad-venvs" / "sales" / "bin").mkdir(parents=True)
    (workspace / ".anton" / "scratchpad-venvs" / "sales" / "bin" / "python").write_text("venv")
    (workspace / "notes.md").write_text("side")
    target = destination / "conversations" / str(side.conversation_id)
    (target / ".anton").mkdir(parents=True)
    (target / ".anton" / "anton.md").write_text("edited in the project")

    assert _carry_side_work(side, sandbox=sandbox, destination=destination, folder_name="x", org_mode=True) is True
    assert (target / ".anton" / "episodes" / "1.jsonl").read_text() == "side episode"
    assert (target / ".anton" / "anton.md").read_text() == "edited in the project"
    assert (target / "notes.md").read_text() == "side"
    assert not (target / ".anton" / "scratchpad-venvs").exists()


def test_a_desktop_carry_still_leaves_the_projects_agent_state_out(tmp_path):
    from cowork.services.comparisons import copy_side_changes

    sandbox, destination = tmp_path / "s", tmp_path / "d"
    (sandbox / ".anton" / "episodes").mkdir(parents=True)
    (sandbox / ".anton" / "episodes" / "1.jsonl").write_text("episode")
    (sandbox / "report.md").write_text("work")
    destination.mkdir()

    result = copy_side_changes(sandbox, destination, "Run (Kimi)", copied={})

    assert result.complete is True
    assert sorted(p.name for p in (destination / "Run (Kimi)").iterdir()) == ["report.md"]


@pytest.mark.parametrize("kind", ["link", "file"])
def test_a_hosted_target_that_is_not_a_folder_is_left_alone(tmp_path, kind):
    from cowork.services.comparisons import _carry_side_work

    side = SimpleNamespace(conversation_id=uuid4())
    sandbox, destination, elsewhere = tmp_path / "sandbox", tmp_path / "project", tmp_path / "elsewhere"
    workspace = sandbox / "conversations" / str(side.conversation_id)
    workspace.mkdir(parents=True)
    (workspace / "notes.md").write_text("side")
    (destination / "conversations").mkdir(parents=True)
    elsewhere.mkdir()
    target = destination / "conversations" / str(side.conversation_id)
    if kind == "link":
        target.symlink_to(elsewhere)
    else:
        target.write_text("not a folder")

    assert _carry_side_work(side, sandbox=sandbox, destination=destination, folder_name="x", org_mode=True) is False
    assert [p.name for p in (destination / "conversations").iterdir()] == [str(side.conversation_id)]
    assert list(elsewhere.iterdir()) == []
    assert (workspace / "notes.md").read_text() == "side"


def test_a_hosted_side_with_no_workspace_has_nothing_to_carry(tmp_path):
    from cowork.services.comparisons import _carry_side_work

    side = SimpleNamespace(conversation_id=uuid4())
    (tmp_path / "sandbox").mkdir()
    (tmp_path / "project").mkdir()

    assert _carry_side_work(
        side, sandbox=tmp_path / "sandbox", destination=tmp_path / "project", folder_name="x", org_mode=True
    ) is True


def test_a_side_whose_kept_sandbox_is_gone_stops_offering_the_rest(client, monkeypatch):
    from cowork.services import comparisons

    body = _create(client).json()
    a = body["sides"][0]
    sandbox = Path(_project(a["projectId"]).path)
    for i in range(2):
        (sandbox / f"out{i}.csv").write_text("x")
    target = _real_project(client, "gone-target")
    url = f"/api/v1/comparisons/{body['id']}/sides/a/continue"
    monkeypatch.setattr(comparisons, "_COPY_MAX_FILES", 1)
    client.post(url, json={"projectId": target["id"]})
    session = get_open_session()
    try:
        ProjectService(ScopedSession(session, LOCAL_SCOPE)).delete_project(UUID(a["projectId"]))
    finally:
        session.close()

    assert client.post(url, json={"projectId": target["id"]}).status_code == 409
    assert client.get(f"/api/v1/comparisons/{body['id']}").json()["sides"][0]["carryIncomplete"] is False


def test_a_hosted_merge_that_cannot_copy_everything_keeps_the_sandbox(tmp_path):
    from cowork.services.comparisons import _carry_side_work

    side = SimpleNamespace(conversation_id=uuid4())
    sandbox, destination = tmp_path / "sandbox", tmp_path / "project"
    workspace = sandbox / "conversations" / str(side.conversation_id)
    workspace.mkdir(parents=True)
    locked = workspace / "locked.csv"
    locked.write_text("x")
    (destination / "conversations" / str(side.conversation_id)).mkdir(parents=True)
    locked.chmod(0)
    try:
        carried = _carry_side_work(side, sandbox=sandbox, destination=destination, folder_name="x", org_mode=True)
    finally:
        locked.chmod(0o644)

    assert carried is False


def test_an_unreadable_side_file_is_not_carried_by_a_same_named_project_file(tmp_path):
    from cowork.services.comparisons import copy_side_changes

    sandbox, destination = tmp_path / "s", tmp_path / "d"
    sandbox.mkdir()
    (destination / "Run (Kimi)").mkdir(parents=True)
    (destination / "Run (Kimi)" / "report.md").write_text("the user's")
    unreadable = sandbox / "report.md"
    unreadable.write_text("the side's")
    unreadable.chmod(0)
    try:
        result = copy_side_changes(sandbox, destination, "Run (Kimi)", copied={}, into="Run (Kimi)")
    finally:
        unreadable.chmod(0o644)

    # The side's version could not be read, so it can't be shown to be there.
    assert result.complete is False
    assert (destination / "Run (Kimi)" / "report.md").read_text() == "the user's"


def test_a_digest_never_reads_through_a_link(tmp_path):
    from cowork.common.paths import pinned_dir
    from cowork.services.comparisons import _file_digest

    (tmp_path / "real.txt").write_text("x")
    (tmp_path / "link.txt").symlink_to(tmp_path / "real.txt")

    with pinned_dir(tmp_path) as d:
        assert _file_digest(d, "real.txt") is not None
        assert _file_digest(d, "link.txt") is None


def test_a_file_copy_never_reads_through_a_link(tmp_path):
    from cowork.common.paths import pinned_dir
    from cowork.services.comparisons import _copy_file, _CopyBudget

    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    (tmp_path / "outside.txt").write_text("outside")
    (src / "link.txt").symlink_to(tmp_path / "outside.txt")
    budget = _CopyBudget()

    with pinned_dir(src) as s, pinned_dir(dst) as d:
        _copy_file(s, d, "link.txt", budget)

    assert (budget.files, list(dst.iterdir())) == (0, [])


def test_a_retry_into_a_different_project_is_refused(client, monkeypatch):
    from cowork.services import comparisons

    body = _create(client).json()
    sandbox = Path(_project(body["sides"][0]["projectId"]).path)
    for i in range(2):
        (sandbox / f"out{i}.csv").write_text("x")
    first, other = _real_project(client, "first-target"), _real_project(client, "other-target")
    url = f"/api/v1/comparisons/{body['id']}/sides/a/continue"
    monkeypatch.setattr(comparisons, "_COPY_MAX_FILES", 1)
    client.post(url, json={"projectId": first["id"]})

    assert client.post(url, json={"projectId": other["id"]}).status_code == 409


def test_a_long_model_name_is_shortened_rather_than_refused():
    from cowork.schemas.comparisons import ComparisonContinueRequest

    body = ComparisonContinueRequest.model_validate({"projectId": str(uuid4()), "modelLabel": "x" * 5000})

    assert body.model_label == "x" * 80


def test_a_long_model_name_still_continues(client):
    body = _create(client).json()
    (Path(_project(body["sides"][0]["projectId"]).path) / "out.csv").write_text("x")
    target = _real_project(client, "long-label-target")
    label = "Claude Opus 5.5 (1M context) " * 5

    r = client.post(
        f"/api/v1/comparisons/{body['id']}/sides/a/continue", json={"projectId": target["id"], "modelLabel": label}
    )

    assert r.status_code == 200, r.text
    [folder] = [p.name for p in Path(target["path"]).iterdir() if not p.name.startswith(".")]
    assert folder == "Build a sales dashboard (Claude Opus 5.5 (1M context) Claude Opus)"


def test_a_hosted_side_takes_its_whole_workspace_along(tmp_path):
    from cowork.services.comparisons import _carry_side_work

    side = SimpleNamespace(conversation_id=uuid4())
    sandbox, destination = tmp_path / "sandbox", tmp_path / "project"
    workspace = sandbox / "conversations" / str(side.conversation_id)
    workspace.mkdir(parents=True)
    (workspace / "session.pkl").write_bytes(b"state")
    destination.mkdir()

    assert _carry_side_work(side, sandbox=sandbox, destination=destination, folder_name="x", org_mode=True)
    assert (destination / "conversations" / str(side.conversation_id) / "session.pkl").read_bytes() == b"state"
    assert not workspace.exists()


def test_the_carried_folder_is_named_for_the_comparison_and_side():
    from cowork.services.comparisons import _carried_folder_name

    assert _carried_folder_name("Build a dashboard\nfrom sales", "Claude Opus 5.5") == "Build a dashboard (Claude Opus 5.5)"
    # Only ever one path component.
    assert _carried_folder_name("../../etc/passwd", "a/b:c") == "etc passwd (a b c)"
    assert _carried_folder_name("", "") == "Comparison"


def test_a_second_carry_into_the_same_project_gets_its_own_folder(tmp_path):
    from cowork.services.comparisons import copy_side_changes

    sandbox, destination = tmp_path / "s", tmp_path / "d"
    sandbox.mkdir()
    destination.mkdir()
    (sandbox / "a.txt").write_text("a")
    (destination / "Run (Kimi)").mkdir()

    result = copy_side_changes(sandbox, destination, "Run (Kimi)", copied={})
    assert (result.folder, result.files, result.complete) == ("Run (Kimi) 2", 1, True)
    assert (destination / "Run (Kimi) 2" / "a.txt").read_text() == "a"


def test_delete_stops_the_sandboxes_backends_and_forgets_their_pads(client):
    from unittest.mock import MagicMock

    from cowork.services import artifacts, scratchpad_runtime

    body = _create(client).json()
    a, b = body["sides"]
    elsewhere = _real_project(client, "unrelated")
    sandbox_paths = [_project(side["projectId"]).path for side in (a, b)]
    procs = {}
    for path in [*sandbox_paths, elsewhere["path"]]:
        scratchpad_runtime._pads.setdefault(scratchpad_runtime._resolve_workspace(path), {})["dash"] = (
            scratchpad_runtime._CachedPad(object(), None)
        )
        procs[path] = MagicMock(returncode=None)
        artifacts._LAUNCHED_BACKENDS[str(Path(path).resolve())] = {"dash": {"proc": procs[path]}}
    try:
        assert client.delete(f"/api/v1/comparisons/{body['id']}").status_code == 204

        for path in sandbox_paths:
            assert scratchpad_runtime.get("dash", workspace_path=path) is None
            procs[path].terminate.assert_called_once()
        # Another project's preview is untouched.
        assert scratchpad_runtime.get("dash", workspace_path=elsewhere["path"]) is not None
        procs[elsewhere["path"]].terminate.assert_not_called()
    finally:
        scratchpad_runtime._pads.clear()
        artifacts._LAUNCHED_BACKENDS.clear()


def test_delete_refuses_while_a_side_is_running(client):
    body = _create(client).json()
    running = _handle(running=True)
    with patch("cowork.streaming.registry.registry.get", return_value=running):
        assert client.delete(f"/api/v1/comparisons/{body['id']}").status_code == 409
    assert client.get(f"/api/v1/comparisons/{body['id']}").status_code == 200


@pytest.fixture()
def shared_redis(monkeypatch):
    """One Redis shared by the replicas, and no local run handle: a turn in it
    was started by the other replica, which this process's registry can't see."""
    import fakeredis.aioredis

    from cowork.streaming import buffer as buffer_mod
    from cowork.streaming import turn_claim, turn_index
    from cowork.streaming.registry import registry

    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    for mod in (turn_claim, turn_index, buffer_mod):
        monkeypatch.setattr(mod, "get_redis", lambda: redis)
    monkeypatch.setattr("cowork.api.v1.endpoints.responses.get_redis", lambda: redis)
    monkeypatch.setenv("COWORK_STREAM_BACKEND", "redis")
    registry.reset()
    yield redis
    registry.reset()


def _running_elsewhere(conversation_id: str, *, finished: bool = False, turn_id: int = 1) -> None:
    """A turn another replica runs: recorded in the shared index, its buffer open."""
    import asyncio

    from cowork.streaming import turn_index
    from cowork.streaming.buffer import RedisStreamBuffer

    async def record():
        await turn_index.record_turn(
            conversation_id, turn_id=turn_id, correlation_id="corr-elsewhere", org_id=None, user_id=None,
        )
        buf = RedisStreamBuffer(conversation_id=conversation_id, turn_id=turn_id)
        await buf.append("sse", {"sse": "event: response.output_text.delta\ndata: {}\n\n"})
        if finished:
            await buf.close("completed")

    asyncio.run(record())


def test_continue_refuses_while_another_replica_runs_the_side(client, shared_redis):
    body = _create(client).json()
    a = body["sides"][0]
    project = _real_project(client, "busy-elsewhere")
    _running_elsewhere(a["conversationId"])

    r = client.post(f"/api/v1/comparisons/{body['id']}/sides/a/continue", json={"projectId": project["id"]})

    assert r.status_code == 409, r.text
    assert _project(a["projectId"]) is not None
    assert client.get(f"/api/v1/comparisons/{body['id']}").json()["sides"][0]["continuedAt"] is None


def test_delete_refuses_while_another_replica_runs_a_side(client, shared_redis):
    body = _create(client).json()
    b = body["sides"][1]
    _running_elsewhere(b["conversationId"])

    assert client.delete(f"/api/v1/comparisons/{body['id']}").status_code == 409
    assert client.get(f"/api/v1/comparisons/{body['id']}").status_code == 200
    assert _project(b["projectId"]) is not None


def test_a_turn_another_replica_finished_does_not_hold_continue_or_delete(client, shared_redis):
    body = _create(client).json()
    a = body["sides"][0]
    project = _real_project(client, "finished-elsewhere")
    _running_elsewhere(a["conversationId"], finished=True)

    r = client.post(f"/api/v1/comparisons/{body['id']}/sides/a/continue", json={"projectId": project["id"]})
    assert r.status_code == 200, r.text
    assert client.delete(f"/api/v1/comparisons/{body['id']}").status_code == 204


def test_retrying_a_partial_carry_refuses_while_the_task_runs_on_another_replica(client, shared_redis, monkeypatch):
    from cowork.services import artifact_move

    body = _create(client).json()
    a = body["sides"][0]
    sandbox = Path(_project(a["projectId"]).path)
    _make_artifact(sandbox, "report", a["conversationId"])
    target = _real_project(client, "retry-elsewhere")
    url = f"/api/v1/comparisons/{body['id']}/sides/a/continue"
    real_move = artifact_move.dir_rename

    def refuse(source, source_name, *_destination):
        raise PermissionError(13, "Permission denied", source_name)

    monkeypatch.setattr(artifact_move, "dir_rename", refuse)
    assert client.post(url, json={"projectId": target["id"]}).json()["carriedAll"] is False
    monkeypatch.setattr(artifact_move, "dir_rename", real_move)
    _running_elsewhere(a["conversationId"])

    r = client.post(url, json={"projectId": target["id"]})

    assert r.status_code == 409, r.text
    assert (sandbox / ".anton" / "artifacts" / "report" / "index.html").is_file()


def _finished_here(conversation_id: str, tmp_path: Path) -> None:
    """A turn this replica ran to the end, through the registry every turn
    starts on. Its handle stays registered once the turn is over."""
    import asyncio

    from cowork.streaming.buffer import FileStreamBuffer
    from cowork.streaming.registry import registry

    async def run():
        async def open_buffer():
            return FileStreamBuffer(tmp_path / f"{conversation_id}.jsonl")

        async def produce(buffer):
            await buffer.close("completed")

        handle = await registry.start(
            conversation_id=conversation_id, turn_id=1, open_buffer=open_buffer, produce=produce,
        )
        await handle.task

    asyncio.run(run())
    handle = registry.get(conversation_id)
    assert handle is not None and not handle.is_running


def test_a_turn_this_replica_finished_does_not_hide_one_the_other_replica_runs(client, shared_redis, tmp_path):
    """This replica served turn 1 and keeps its finished handle; the other
    replica runs turn 2. The finished handle is not an answer about turn 2."""
    body = _create(client).json()
    a, b = body["sides"]
    for side in (a, b):
        _finished_here(side["conversationId"], tmp_path)
        _running_elsewhere(side["conversationId"], turn_id=2)
    project = _real_project(client, "served-here-first")

    r = client.post(f"/api/v1/comparisons/{body['id']}/sides/a/continue", json={"projectId": project["id"]})
    assert r.status_code == 409, r.text
    assert client.delete(f"/api/v1/comparisons/{body['id']}").status_code == 409
    assert _project(a["projectId"]) is not None
    assert _project(b["projectId"]) is not None


def test_retrying_a_carry_refuses_when_only_this_replica_finished_its_turn(client, shared_redis, monkeypatch, tmp_path):
    from cowork.services import artifact_move

    body = _create(client).json()
    a = body["sides"][0]
    sandbox = Path(_project(a["projectId"]).path)
    _make_artifact(sandbox, "report", a["conversationId"])
    target = _real_project(client, "retry-served-here")
    url = f"/api/v1/comparisons/{body['id']}/sides/a/continue"
    real_move = artifact_move.dir_rename

    def refuse(source, source_name, *_destination):
        raise PermissionError(13, "Permission denied", source_name)

    monkeypatch.setattr(artifact_move, "dir_rename", refuse)
    assert client.post(url, json={"projectId": target["id"]}).json()["carriedAll"] is False
    monkeypatch.setattr(artifact_move, "dir_rename", real_move)
    _finished_here(a["conversationId"], tmp_path)
    _running_elsewhere(a["conversationId"], turn_id=2)

    assert client.post(url, json={"projectId": target["id"]}).status_code == 409
    assert (sandbox / ".anton" / "artifacts" / "report" / "index.html").is_file()


def test_a_finished_turn_on_both_replicas_does_not_hold_continue(client, shared_redis, tmp_path):
    body = _create(client).json()
    a = body["sides"][0]
    _finished_here(a["conversationId"], tmp_path)
    _running_elsewhere(a["conversationId"], turn_id=1, finished=True)
    project = _real_project(client, "finished-everywhere")

    r = client.post(f"/api/v1/comparisons/{body['id']}/sides/a/continue", json={"projectId": project["id"]})
    assert r.status_code == 200, r.text


def test_continue_and_delete_refuse_when_they_cannot_tell_whether_a_side_is_running(client, shared_redis, monkeypatch):
    from cowork.streaming import turn_index

    body = _create(client).json()
    a = body["sides"][0]
    project = _real_project(client, "unknown-liveness")

    async def unreachable(conversation_id):
        raise ConnectionError("redis is down")

    monkeypatch.setattr(turn_index, "get_turn", unreachable)
    monkeypatch.setattr("cowork.api.v1.endpoints.responses.get_turn", unreachable)

    r = client.post(f"/api/v1/comparisons/{body['id']}/sides/a/continue", json={"projectId": project["id"]})
    assert r.status_code == 503, r.text
    assert client.delete(f"/api/v1/comparisons/{body['id']}").status_code == 503
    assert _project(a["projectId"]) is not None
    assert client.get(f"/api/v1/comparisons/{body['id']}").status_code == 200


def _turn(client, conversation_id, **extra):
    return client.post(
        "/api/v1/responses/",
        json={"input": "hello", "stream": False, "conversation": conversation_id, **extra},
    )


def test_a_side_turn_runs_on_the_sides_model_whatever_the_client_sends(canonical_client, harness):
    side = _create(canonical_client).json()["sides"][1]
    blocked = [{"engine": "slack", "name": "team"}]
    with patch("cowork.handlers.responses.blocked_connections", AsyncMock(return_value=blocked)):
        r = _turn(
            canonical_client,
            side["conversationId"],
            model="something-else",
            reasoning_effort="low",
            disabled_connections=[{"engine": "postgres", "name": "warehouse"}],
        )
    assert r.status_code == 200, r.text
    call = harness.calls[0]
    assert call["model"] == "qwen"
    assert call["reasoning_effort"] == "xhigh"
    # The client's own pick stays off, and the messaging connector joins it.
    assert call["disabled_connections"] == [
        {"engine": "postgres", "name": "warehouse"},
        {"engine": "slack", "name": "team"},
    ]
    assert call["trace_metadata"]["response_route_reason"] == "comparison_side"


def test_a_side_turn_leaves_the_sides_saved_model_and_effort_alone(canonical_client, harness):
    side = _create(canonical_client).json()["sides"][1]
    before = _conversation(side["conversationId"])

    with patch("cowork.handlers.responses.blocked_connections", AsyncMock(return_value=[])):
        r = _turn(canonical_client, side["conversationId"], model="something-else", reasoning_effort="low")
        assert r.status_code == 200, r.text
        r = _turn(canonical_client, side["conversationId"], reset_picks=["model", "reasoning_effort"])
        assert r.status_code == 200, r.text

    after = _conversation(side["conversationId"])
    assert (after.model, after.reasoning_effort) == (before.model, before.reasoning_effort)
    assert after.reasoning_effort != "low"
    assert after.model is not None


def test_a_side_turn_fails_closed_when_connections_cannot_be_listed(canonical_client, harness):
    side = _create(canonical_client).json()["sides"][0]
    with patch(
        "cowork.handlers.responses.blocked_connections", AsyncMock(side_effect=RuntimeError("auth down"))
    ):
        r = _turn(canonical_client, side["conversationId"])
    assert r.status_code == 503
    assert harness.calls == []


def test_an_ordinary_turn_is_untouched(canonical_client, harness):
    project = _real_project(canonical_client, "ordinary")
    conv = canonical_client.post("/api/v1/conversations/", json={"title": "t", "projectId": project["id"]}).json()
    lister = AsyncMock(return_value=[{"engine": "slack", "name": "team"}])
    with patch("cowork.handlers.responses.blocked_connections", lister):
        r = _turn(canonical_client, conv["id"], model="picked", reasoning_effort="low")
    assert r.status_code == 200, r.text
    call = harness.calls[0]
    assert call["model"] == "picked"
    assert call["reasoning_effort"] == "low"
    assert call["disabled_connections"] is None
    assert call["trace_metadata"]["response_route_reason"] != "comparison_side"
    lister.assert_not_called()


def test_a_continued_side_is_an_ordinary_task(canonical_client, harness):
    body = _create(canonical_client).json()
    project = _real_project(canonical_client, "continued-turns")
    canonical_client.post(f"/api/v1/comparisons/{body['id']}/sides/a/continue", json={"projectId": project["id"]})
    with patch("cowork.handlers.responses.blocked_connections", AsyncMock(return_value=[])) as lister:
        r = _turn(canonical_client, body["sides"][0]["conversationId"], model="now-mine")
    assert r.status_code == 200, r.text
    assert harness.calls[0]["model"] == "now-mine"
    lister.assert_not_called()


def test_ineligible_reason_puts_a_side_first():
    from cowork.handlers.response_routing import ineligible_reason

    assert ineligible_reason(
        has_non_text_input=True, has_attachments=True, has_disabled_connections=True, is_comparison_side=True
    ) == "comparison_side"
    assert ineligible_reason(
        has_non_text_input=False, has_attachments=False, has_disabled_connections=False
    ) is None


def test_blocked_connections_are_the_messaging_ones(monkeypatch):
    from cowork.services import comparisons
    from cowork.services.connectors import connections

    listed = [
        SimpleNamespace(engine="slack", name="team"),
        SimpleNamespace(engine="gmail", name="me"),
        SimpleNamespace(engine="postgres", name="warehouse"),
        SimpleNamespace(engine="hubspot", name="crm"),
        SimpleNamespace(engine="google_calendar", name="work"),
        SimpleNamespace(engine="pagerduty", name="oncall"),
        SimpleNamespace(engine="doordash", name="lunch"),
        SimpleNamespace(engine="shippo", name="labels"),
        SimpleNamespace(engine="google_analytics_4", name="site"),
        SimpleNamespace(engine="my-custom-thing", name="x"),
    ]
    monkeypatch.setattr(connections.ConnectionsService, "list", lambda self: listed)
    import asyncio

    blocked = [item["engine"] for item in asyncio.run(comparisons.blocked_connections(LOCAL_SCOPE))]
    # Reaching people, acting in the world, and anything the catalog can't vouch for.
    assert blocked == ["slack", "gmail", "google_calendar", "pagerduty", "doordash", "shippo", "my-custom-thing"]


NEWLY_BLOCKED = [
    # Deploy targets and other connectors that act on production.
    "netlify", "vercel", "render", "fly_io", "heroku", "cloudflare", "digitalocean", "circleci", "launchdarkly",
    # The books, charges and refunds, and ad spend.
    "quickbooks", "xero", "netsuite", "stripe", "chargebee", "google_ads", "meta_ads",
    # Pushing data out to other tools.
    "census", "hightouch", "segment", "rudderstack",
]
# Data sources a comparison is run on, and what deliberately stays on.
STAYS_ON = ["postgres", "snowflake", "google_drive", "sharepoint", "notion", "confluence", "jira", "github", "hubspot", "aws"]


@pytest.mark.parametrize("engine", NEWLY_BLOCKED + STAYS_ON)
def test_a_side_cannot_publish_deploy_spend_or_push_data_out(monkeypatch, engine):
    import asyncio

    from cowork.services import comparisons
    from cowork.services.connectors import connections

    monkeypatch.setattr(
        connections.ConnectionsService, "list", lambda self: [SimpleNamespace(engine=engine, name="c")]
    )
    blocked = [item["engine"] for item in asyncio.run(comparisons.blocked_connections(LOCAL_SCOPE))]
    assert blocked == ([engine] if engine in NEWLY_BLOCKED else [])


def test_blocked_connections_read_auths_list_on_a_hosted_deployment(monkeypatch):
    import asyncio

    from cowork.db.scoped import TenantScope
    from cowork.services import comparisons

    lister = AsyncMock(return_value=[{"engine": "outlook", "name": "o"}, {"engine": "snowflake", "name": "s"}])
    monkeypatch.setattr("cowork.turnqueue.auth_keys.list_active_connections", lister)
    scope = TenantScope(org_mode=True, org_id="org-1", user_id="user-1")
    assert asyncio.run(comparisons.blocked_connections(scope)) == [{"engine": "outlook", "name": "o"}]
    assert lister.await_args.kwargs["org_id"] == "org-1"
    assert lister.await_args.kwargs["user_id"] == "user-1"


def test_every_blocked_category_exists_in_the_catalog():
    # A renamed category would silently turn a messaging connector back on.
    from cowork.services.comparisons import BLOCKED_CONNECTOR_CATEGORIES
    from cowork.services.connectors.specs._registry import registry

    categories = {spec.category for spec in registry.list_connectors()}
    assert BLOCKED_CONNECTOR_CATEGORIES <= categories


def test_every_blocked_engine_exists_in_the_catalog():
    # A renamed engine would silently turn a connector that reaches people back on.
    from cowork.services.comparisons import BLOCKED_CONNECTOR_ENGINES
    from cowork.services.connectors.specs._registry import registry

    assert all(registry.get_connector(engine) is not None for engine in BLOCKED_CONNECTOR_ENGINES)


@contextmanager
def _project_row(tmp_path: Path, name: str):
    path = tmp_path / "projects" / name
    path.mkdir(parents=True)
    with get_open_session() as db:
        project = Project(name=name, path=str(path))
        db.add(project)
        db.commit()
        db.refresh(project)
        db.expunge(project)
    try:
        yield project
    finally:
        with get_open_session() as db:
            row = db.get(Project, project.id)
            if row is not None:
                db.delete(row)
                db.commit()


@pytest.mark.parametrize(
    ("name", "writes"),
    [(f"{COMPARISON_SANDBOX_PREFIX}{'a' * 32}", False), ("reports", True)],
    ids=["side", "ordinary"],
)
async def test_a_side_reads_memory_in_process_but_never_writes_it(monkeypatch, tmp_path, name, writes):
    from tests._turns import built_turn

    with _project_row(tmp_path, name) as project:
        async with built_turn(monkeypatch=monkeypatch, tmp_path=tmp_path, scope=None, project=project) as turn:
            assert turn.config.cortex.mode == ("autopilot" if writes else "off")
            assert turn.config.background_memory is writes
            # Reading is unchanged: the side still gets the person's memory.
            assert turn.learns is True


def test_a_side_never_writes_memory_remotely(canonical_client, monkeypatch):
    # This turn saves memory, which is off by default.
    monkeypatch.setenv("MEMORY_MODE", "autopilot")
    from cowork.handlers.responses import ResponsesHandler

    side = _create(canonical_client).json()["sides"][0]
    project = _real_project(canonical_client, "remote-memory")
    conv = canonical_client.post("/api/v1/conversations/", json={"title": "t", "projectId": project["id"]}).json()
    session = ScopedSession(get_open_session(), LOCAL_SCOPE)
    with patch("cowork.handlers.responses.apply_turn_memory", return_value=1) as apply:
        ResponsesHandler._persist_turn_memory(session, UUID(side["conversationId"]), [{"x": 1}], None, side["projectId"])
        apply.assert_not_called()
        ResponsesHandler._persist_turn_memory(session, UUID(conv["id"]), [{"x": 1}], None, project["id"])
        apply.assert_called_once()


def test_publishing_from_a_side_is_refused_before_anything_else(tmp_path):
    from cowork.services.publish import ComparisonPublishRefused, publish_artifact

    base = tmp_path / f"{COMPARISON_SANDBOX_PREFIX}abc" / ".anton" / "artifacts"
    with pytest.raises(ComparisonPublishRefused) as excinfo:
        publish_artifact(base / "report", artifacts_base=base, api_key="", publish_url="https://x")
    # The agent tool treats an "api key" message as "go configure a key".
    assert "api key" not in str(excinfo.value).lower()

    ordinary = tmp_path / "reports" / ".anton" / "artifacts"
    with pytest.raises(ValueError, match="requires an API key"):
        publish_artifact(ordinary / "report", artifacts_base=ordinary, api_key="", publish_url="https://x")


def test_autopublish_skips_a_side(tmp_path, monkeypatch):
    import asyncio

    from cowork.db.scoped import TenantScope
    from cowork.services import artifact_autopublish

    monkeypatch.setattr(artifact_autopublish, "_is_enabled", lambda scope: True)
    candidates = []
    monkeypatch.setattr(
        artifact_autopublish, "_candidate_slugs", lambda *, artifacts_base: candidates.append(artifacts_base) or [],
    )
    scope = TenantScope(org_mode=True, org_id="org-1", user_id="user-1")

    side_base = tmp_path / f"{COMPARISON_SANDBOX_PREFIX}abc" / ".anton" / "artifacts"
    assert asyncio.run(artifact_autopublish.autopublish_project_artifacts(side_base, scope, touched=set(), project_id="p-side")) == set()
    assert candidates == []

    ordinary = tmp_path / "reports" / ".anton" / "artifacts"
    monkeypatch.setattr(artifact_autopublish, "_publish_url", lambda scope: "https://x")
    monkeypatch.setattr(artifact_autopublish, "_active_workspace_id", lambda scope: None)
    asyncio.run(artifact_autopublish.autopublish_project_artifacts(ordinary, scope, touched=set(), project_id="p-real"))
    assert candidates == [ordinary]


def test_a_comparison_is_invisible_to_another_member(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_HOME", str(tmp_path))
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setenv("COWORK_SHARED_DIR", str(tmp_path))
    from cowork.common.settings.app_settings import get_app_settings

    get_app_settings.cache_clear()
    try:
        from sqlalchemy.pool import StaticPool
        from sqlmodel import Session, SQLModel, create_engine

        from cowork.db.scoped import TenantScope
        from cowork.services.comparisons import ComparisonNotFoundError, ComparisonService, SideSpec

        engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        SQLModel.metadata.create_all(engine)
        org = "6ba7b810-9dad-11d1-80b4-00c04fd430c8"
        alice = ComparisonService(ScopedSession(Session(engine), TenantScope(True, org, "alice")))
        bob = ComparisonService(ScopedSession(Session(engine), TenantScope(True, org, "bob")))

        comparison = alice.create_comparison(title="mine", sides=[SideSpec("kimi"), SideSpec("qwen")])
        assert comparison.org_id == org and comparison.created_by == "alice"
        assert all(side.org_id == org and side.created_by == "alice" for side in comparison.sides)
        assert bob.list_comparisons() == []
        with pytest.raises(ComparisonNotFoundError):
            bob.get_comparison(comparison.id)
        with pytest.raises(ComparisonNotFoundError):
            bob.delete_comparison(comparison.id)
        assert [c.id for c in alice.list_comparisons()] == [comparison.id]
    finally:
        get_app_settings.cache_clear()




def test_sandboxes_are_hidden_from_search_and_memories(canonical_client):
    body = _create(canonical_client).json()
    side = body["sides"][0]
    sandbox = _project(side["projectId"])
    folder = Path(sandbox.path) / ".anton" / "artifacts" / "searchable-side"
    folder.mkdir(parents=True)
    (folder / "index.html").write_text("<h1>x</h1>")
    (folder / "metadata.json").write_text('{"type": "html-app", "primary": "index.html"}')

    # Search scores projects on name and path, so query the sandbox's own name.
    results = canonical_client.get("/api/v1/search", params={"q": sandbox.name}).json()["results"]
    assert sandbox.name not in {r["id"] for r in results if r["type"] == "project"}
    results = canonical_client.get("/api/v1/search", params={"q": "searchable-side"}).json()["results"]
    assert not [r for r in results if r["type"] == "artifact"]

    memories = canonical_client.get("/api/v1/memory/").json()
    listed = {m.get("projectId") or m.get("project_id") for m in memories}
    assert side["projectId"] not in listed
    # Asked for by id, a side's memory still answers.
    own = canonical_client.get("/api/v1/memory/", params={"project_id": side["projectId"]}).json()
    assert side["projectId"] in {m.get("projectId") or m.get("project_id") for m in own}


def test_a_side_turn_runs_on_anton_whatever_the_client_picks(harness):
    from cowork.harnesses.base import _registry, register
    from cowork.server import create_app

    @register
    class _Other:
        id = "other"
        label = "Other"

    asked: list[str] = []
    try:
        with patch(
            "cowork.handlers.responses.get_harness",
            side_effect=lambda name: asked.append(name) or harness,
        ), patch("cowork.handlers.responses.blocked_connections", AsyncMock(return_value=[])):
            client = TestClient(create_app())
            side = _create(client).json()["sides"][0]
            r = _turn(client, side["conversationId"], harness="other")
    finally:
        _registry.pop("other", None)
    assert r.status_code == 200, r.text
    assert asked == ["anton"]



def test_delete_never_removes_a_project_that_is_not_a_sandbox(client):
    body = _create(client).json()
    real = _real_project(client, "must-survive")
    session = get_open_session()
    try:
        from sqlmodel import select

        side = session.exec(
            select(ComparisonSide).where(ComparisonSide.conversation_id == UUID(body["sides"][0]["conversationId"]))
        ).one()
        side.project_id = UUID(real["id"])
        session.add(side)
        session.commit()
    finally:
        session.close()
    assert client.delete(f"/api/v1/comparisons/{body['id']}").status_code == 204
    assert _project(real["id"]) is not None


def test_a_continued_side_shows_the_turns_it_was_compared_on(client):
    from cowork.models.message import Message

    body = _create(client).json()
    conversation_id = UUID(body["sides"][0]["conversationId"])
    session = get_open_session()
    try:
        session.add(Message(conversation_id=conversation_id, role="user", content="q", seq=1))
        # A tool call as a turn really stores it: the call on an assistant row,
        # its result on a USER row. Neither is returned by the transcript API.
        session.add(Message(conversation_id=conversation_id, role="assistant",
                            content=[{"type": "tool_use", "id": "t1", "name": "web_search", "input": {}}], seq=2))
        session.add(Message(conversation_id=conversation_id, role="user",
                            content=[{"type": "tool_result", "tool_use_id": "t1", "content": "found"}], seq=3))
        session.add(Message(conversation_id=conversation_id, role="assistant", content="a", seq=4))
        session.commit()
    finally:
        session.close()
    project = _real_project(client, "count-target")
    client.post(f"/api/v1/comparisons/{body['id']}/sides/a/continue", json={"projectId": project["id"]})

    session = get_open_session()
    try:
        session.add(Message(conversation_id=conversation_id, role="user", content="later", seq=5))
        session.commit()
    finally:
        session.close()
    side = client.get(f"/api/v1/comparisons/{body['id']}").json()["sides"][0]
    assert side["continuedTurnCount"] == 1
    assert side["turnCount"] == 1


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFOs")
def test_copy_skips_a_fifo_swapped_in_after_the_check(tmp_path, monkeypatch):
    from cowork.services import comparisons

    src = tmp_path / "src"
    src.mkdir()
    os.mkfifo(src / "pipe")
    dest = tmp_path / "dest"
    dest.mkdir()
    real_lstat = comparisons.dir_lstat
    regular = os.stat(tmp_path)  # any stat; mode replaced below

    def lying_lstat(d, name):
        st = real_lstat(d, name)
        if name == "pipe":
            import stat as st_mod

            return os.stat_result((st_mod.S_IFREG | 0o644,) + tuple(regular)[1:])
        return st

    monkeypatch.setattr(comparisons, "dir_lstat", lying_lstat)
    assert comparisons.copy_project_files(src, dest, org_mode=False) == 0
    assert not (dest / "pipe").exists()


def test_the_migration_builds_what_the_models_declare(tmp_path, monkeypatch):
    import sqlite3

    from sqlalchemy import create_engine
    from sqlmodel import SQLModel

    from cowork.common.settings.app_settings import get_app_settings
    from cowork.db.migrations import run_schema_migrations

    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()
    try:
        db_path = tmp_path / "migrated.db"
        uri = f"sqlite:///{db_path}"
        run_schema_migrations(create_engine(uri), uri)
        with sqlite3.connect(db_path) as connection:
            for table in ("comparisons", "comparison_sides", "comparison_verdicts"):
                migrated = {row[1]: (row[3] == 1) for row in connection.execute(f"pragma table_info({table})")}
                declared = {c.name: (not c.nullable) for c in SQLModel.metadata.tables[table].columns}
                assert migrated == declared, table
                indexes = {row[1] for row in connection.execute(f"pragma index_list({table})") if not row[1].startswith("sqlite_autoindex")}
                declared_indexes = {i.name for i in SQLModel.metadata.tables[table].indexes}
                assert indexes == declared_indexes, table
    finally:
        get_app_settings.cache_clear()


def test_copy_refuses_a_directory_swapped_for_a_link_after_the_check(tmp_path, monkeypatch):
    import stat as st_mod

    from cowork.services import comparisons

    other = tmp_path / "other-org"
    other.mkdir()
    (other / "secret.txt").write_text("secret")
    src = tmp_path / "src"
    src.mkdir()
    os.symlink(other, src / "planted")
    dest = tmp_path / "dest"
    dest.mkdir()
    real_lstat = comparisons.dir_lstat

    def lying_lstat(d, name):
        st = real_lstat(d, name)
        if name == "planted":
            return os.stat_result((st_mod.S_IFDIR | 0o755,) + tuple(st)[1:])
        return st

    monkeypatch.setattr(comparisons, "dir_lstat", lying_lstat)
    comparisons.copy_project_files(src, dest, org_mode=True)
    assert not (dest / "planted" / "secret.txt").exists()


def test_a_failed_cleanup_does_not_hide_why_create_failed(client, monkeypatch):
    from cowork.services import comparisons

    source = _real_project(client, "cleanup-fails")
    for i in range(3):
        (Path(source["path"]) / f"f{i}.txt").write_text("x")
    monkeypatch.setattr(comparisons, "_COPY_MAX_FILES", 2)

    def refuse(self, project_id, **kwargs):
        raise RuntimeError("disk gone")

    monkeypatch.setattr(ProjectService, "delete_project", refuse)
    r = _create(client, source_project_id=source["id"])
    assert r.status_code == 413, r.text


def test_a_continue_that_fails_part_way_can_be_retried(client):
    body = _create(client).json()
    project = _real_project(client, "retry-target")
    url = f"/api/v1/comparisons/{body['id']}/sides/a/continue"
    with patch(
        "cowork.services.conversations.ConversationService.update_conversation",
        side_effect=RuntimeError("db blip"),
    ):
        with pytest.raises(RuntimeError):
            client.post(url, json={"projectId": project["id"]})
    r = client.post(url, json={"projectId": project["id"]})
    assert r.status_code == 200, r.text
    assert str(_conversation(body["sides"][0]["conversationId"]).project_id) == project["id"]


def test_a_finished_turn_does_not_block_continue_or_delete(client):
    # The registry keeps a handle after its turn ends, so "there is a handle"
    # must not read as "a turn is running".
    body = _create(client).json()
    project = _real_project(client, "finished-target")
    with patch("cowork.streaming.registry.registry.get", return_value=_handle(running=False)):
        r = client.post(
            f"/api/v1/comparisons/{body['id']}/sides/a/continue", json={"projectId": project["id"]}
        )
        assert r.status_code == 200, r.text
        assert client.delete(f"/api/v1/comparisons/{body['id']}").status_code == 204


# Every resource personal (the default), and projects left shared while
# conversations stay personal. Connections stay shared there too: private
# connections require personal projects.
@pytest.mark.parametrize(
    "personal_resources",
    [None, "conversations,files,skills,schedules,pins,memory,settings"],
    ids=["all-personal", "projects-shared"],
)
def test_one_persons_comparisons_are_not_anothers(
    personal_deployment, monkeypatch, tmp_path, harness, personal_resources
):
    """A comparison is one person's task, its title their first prompt: the
    person who made it lists, reads, judges and deletes it, and nobody else
    sees or changes it, even where the sandbox projects are shared."""
    from sqlalchemy import delete, or_
    from sqlmodel import select

    from cowork.common.settings.app_settings import get_app_settings
    from cowork.models.comparison import Comparison, ComparisonVerdict
    from cowork.server import create_app
    from tests._live_apps import A, B, BEARER_TOKEN, PARTITION_A, PARTITION_B
    from tests.support.db_rows import delete_conversations, delete_projects

    monkeypatch.setenv("COWORK_SHARED_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("COWORK_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("COWORK_AUTH_TOKEN", BEARER_TOKEN)
    monkeypatch.setenv("COWORK_IDENTITY_ENFORCE", "audit")
    if personal_resources is not None:
        monkeypatch.setenv("COWORK_PERSONAL_RESOURCES", personal_resources)
    get_app_settings.cache_clear()
    try:
        with patch("cowork.handlers.responses.get_harness", return_value=harness):
            client = TestClient(create_app())
            created = client.post(
                "/api/v1/comparisons/",
                json={"title": "Alice's", "sides": [{"model": "kimi"}, {"model": "qwen"}]},
                headers=A,
            )
            assert created.status_code == 201, created.text
            comparison_id = created.json()["id"]

            def listed(headers):
                body = client.get("/api/v1/comparisons/", headers=headers).json()
                return [item["id"] for item in body["comparisons"]]

            assert comparison_id not in listed(B)
            assert client.get(f"/api/v1/comparisons/{comparison_id}", headers=B).status_code == 404
            verdict = f"/api/v1/comparisons/{comparison_id}/verdicts/0"
            assert client.put(verdict, json={"winner": "a"}, headers=B).status_code == 404
            assert client.delete(f"/api/v1/comparisons/{comparison_id}", headers=B).status_code == 404
            assert comparison_id in listed(A)
            assert client.get(f"/api/v1/comparisons/{comparison_id}", headers=A).status_code == 200
            assert client.put(verdict, json={"winner": "b"}, headers=A).json()["verdict"] == "b"
            assert client.delete(f"/api/v1/comparisons/{comparison_id}", headers=A).status_code == 204
            assert comparison_id not in listed(A)
    finally:
        partitions = [PARTITION_A, PARTITION_B]
        with get_open_session() as db:
            for model in (ComparisonVerdict, ComparisonSide, Comparison):
                db.exec(delete(model).where(model.org_id.in_(partitions)))
            delete_conversations(
                db, conversation_ids=db.exec(select(Conversation.id).where(Conversation.org_id.in_(partitions))).all()
            )
            # Shared sandbox projects carry no partition.
            doomed = select(Project.id).where(
                or_(Project.org_id.in_(partitions), Project.name.startswith(COMPARISON_SANDBOX_PREFIX))
            )
            delete_projects(db, project_ids=db.exec(doomed).all())
            db.commit()
        get_app_settings.cache_clear()


def test_a_desktop_side_gets_copies_of_skills_never_links(client):
    """A link would lead a side's code into the person's own skill store, and
    the desktop has no code sandbox: a side gets copies, a skill made later
    never links into a sandbox, and Continue leaves the copies behind."""
    from cowork.services.skills import SkillService

    skills = SkillService(LOCAL_SCOPE)
    skill = skills.create_skill("Pallet maths", "Count in pallets of 40 cases.")
    later = None
    try:
        body = _create(client).json()
        later = skills.create_skill("Made later", "Not for the sandbox.")
        for side in body["sides"]:
            root = Path(_project(side["projectId"]).path) / "skills"
            copy = root / skill.name
            assert copy.is_dir() and not copy.is_symlink()
            assert "pallets of 40" in "".join(p.read_text() for p in copy.rglob("*") if p.is_file())
            for path in [root, *root.rglob("*")]:
                assert not path.is_symlink(), path
                assert path.resolve().is_relative_to(root.resolve()), path
            assert not os.path.lexists(root / later.name)

        project = _real_project(client, "skills-continue-target")
        r = client.post(f"/api/v1/comparisons/{body['id']}/sides/a/continue", json={"projectId": project["id"]})
        assert r.status_code == 200, r.text
        assert r.json()["carriedAll"] is True
        # The project keeps its own link to the store; no copy of the skill is
        # carried in with the side's work.
        carried = [p for p in Path(project["path"]).rglob(skill.name) if not p.is_symlink()]
        assert carried == []
    finally:
        for made in (skill, later):
            if made is not None:
                skills.delete_skill(made.name)


@pytest.mark.parametrize("sandboxed", [True, False], ids=["comparison-side", "ordinary-project"])
def test_a_sides_backend_gets_no_blocked_connectors_credentials(tmp_path, monkeypatch, sandboxed):
    """metadata.json is the agent's to write, so a side could declare a
    connection its turn is kept from. Its backend gets the data sources it
    declared, never a blocked connector's credentials."""
    import asyncio
    import json as json_module

    from cowork.services import artifacts

    root = tmp_path / (f"{COMPARISON_SANDBOX_PREFIX}{'d' * 24}" if sandboxed else "reports")
    folder = root / ".anton" / "artifacts" / "dash"
    folder.mkdir(parents=True)
    (folder / "metadata.json").write_text(json_module.dumps({
        "slug": "dash", "type": "fullstack-stateless-app",
        "datasources": [{"engine": "postgres", "name": "warehouse"}, {"engine": "slack", "name": "team"}],
    }))
    secrets_by_engine = {"postgres": {"DS_PG_URL": "pg"}, "slack": {"DS_SLACK_TOKEN": "xoxb"}}
    vault = SimpleNamespace(env_for=lambda engine, name: secrets_by_engine.get(engine))
    monkeypatch.setattr("cowork.services.connectors.persist.turn_vault_for_scope", lambda scope: vault)
    seen: dict = {}

    async def fake_launch(*, slug, artifact_folder, scratchpad_pool, tracked_backends, ds_env, health_timeout):
        seen.update(ds_env)
        return {"port": 5000, "pid": 1}

    monkeypatch.setattr("anton.core.artifacts.backend_launcher.launch_artifact_backend", fake_launch)
    monkeypatch.setattr(artifacts, "_LAUNCHED_BACKENDS", {})
    asyncio.run(artifacts._launch_backend_locked(folder, project_root=root, scope=LOCAL_SCOPE))

    assert seen["DS_PG_URL"] == "pg"
    assert ("DS_SLACK_TOKEN" in seen) is (not sandboxed)


@pytest.mark.parametrize("carried_all", [True, False], ids=["full-carry", "partial-carry"])
def test_continue_releases_the_sandboxs_runtime_only_with_the_sandbox(client, monkeypatch, carried_all):
    """Continue removes the sandbox once everything is carried, and with it
    stops its backends and forgets its pads. A partial carry keeps the
    sandbox, so its runtime stays too."""
    from unittest.mock import MagicMock

    from cowork.services import artifacts, comparisons, scratchpad_runtime

    body = _create(client).json()
    a = body["sides"][0]
    sandbox = Path(_project(a["projectId"]).path)
    if not carried_all:
        for i in range(3):
            (sandbox / f"out{i}.csv").write_text("x")
        monkeypatch.setattr(comparisons, "_COPY_MAX_FILES", 1)
    workspace = scratchpad_runtime._resolve_workspace(str(sandbox))
    scratchpad_runtime._pads.setdefault(workspace, {})["dash"] = scratchpad_runtime._CachedPad(object(), None)
    proc = MagicMock(returncode=None)
    artifacts._LAUNCHED_BACKENDS[str(sandbox.resolve())] = {"dash": {"proc": proc}}
    try:
        target = _real_project(client, f"release-target-{carried_all}")
        r = client.post(f"/api/v1/comparisons/{body['id']}/sides/a/continue", json={"projectId": target["id"]})
        assert r.status_code == 200, r.text
        assert r.json()["carriedAll"] is carried_all

        assert sandbox.exists() is (not carried_all)
        assert (scratchpad_runtime.get("dash", workspace_path=str(sandbox)) is None) is carried_all
        assert proc.terminate.called is carried_all
    finally:
        scratchpad_runtime._pads.clear()
        artifacts._LAUNCHED_BACKENDS.clear()


_ORG_MEMBER = {"X-User-Id": "6e7d2a1f-3c8b-4d4e-9f0a-1b2c3d4e5f61", "X-Organization-Id": "5d6c1f0e-2b7a-4c3d-8e9f-0a1b2c3d4e50"}


def test_an_org_members_comparison_works_on_the_file_store_off_the_default_threads(org_deployment):
    """Create copies the source project into each side's sandbox, continue
    moves a side's work into a project, and delete removes the sandboxes:
    file store work, which in org tenancy the blocking guard fails when it
    runs on anyio's default threads. Each runs as a unit on the file store's
    threads (run_efs_unit)."""
    from cowork.server import create_app

    client = TestClient(create_app())
    source = client.post("/api/v1/projects/", json={"name": f"org-source-{uuid4().hex[:8]}"}, headers=_ORG_MEMBER)
    assert source.status_code == 201, source.text
    target = client.post("/api/v1/projects/", json={"name": f"org-target-{uuid4().hex[:8]}"}, headers=_ORG_MEMBER)
    assert target.status_code == 201, target.text

    created = client.post(
        "/api/v1/comparisons/",
        json={
            "title": "Org comparison",
            "sides": [{"model": "kimi", "reasoningEffort": None}, {"model": "qwen", "reasoningEffort": None}],
            "sourceProjectId": source.json()["id"],
        },
        headers=_ORG_MEMBER,
    )
    assert created.status_code == 201, created.text
    comparison = created.json()

    continued = client.post(
        f"/api/v1/comparisons/{comparison['id']}/sides/a/continue",
        json={"projectId": target.json()["id"]},
        headers=_ORG_MEMBER,
    )
    assert continued.status_code == 200, continued.text

    deleted = client.delete(f"/api/v1/comparisons/{comparison['id']}", headers=_ORG_MEMBER)
    assert deleted.status_code == 204, deleted.text
    assert client.get(f"/api/v1/comparisons/{comparison['id']}", headers=_ORG_MEMBER).status_code == 404
