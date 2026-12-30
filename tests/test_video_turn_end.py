"""A cloud turn that makes a promo video (ENG-6072): the pod stages a mixed
artifact whose primary is an MP4, beside a web copy, a poster and the
video's sidecar. The turn end adopts it into the project's shared root,
records it and cards it before the stream's last frame, so the artifacts
list the client loads on `response.completed`, the project's or the unscoped
one, already holds it."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

import cowork.handlers.responses as responses_mod
from cowork.db.scoped import TenantScope
from cowork.handlers.responses import ResponsesHandler, _RemoteArtifactsDir
from cowork.services import product_permissions
from cowork.services.artifact_roots import project_artifacts_base
from cowork.turnqueue.producer import RemoteWorkspace
from test_org_list_scaling import (  # noqa: F401  (fixtures)
    ALICE,
    _alices_conversation,
    _bulk_paths,
    _headers,
    _project_id,
    client,
    held_roots,
    org,
)
from test_responses_remote_backend import (
    _no_workspace_or_memory_units,
    _remote_handler,
    _units_on_the_test_database,
)
from tests._staging import metadata, stage

pytestmark = pytest.mark.usefixtures("cleanup_tmp_projects")

SLUG = "launch-promo-video-eb3120b7"
FILES = {
    "launch-promo.mp4": b"\x00\x00\x00\x18ftypisom" + b"\x00" * 4096,
    "launch-promo-web.mp4": b"\x00\x00\x00\x18ftypisom" + b"\x00" * 512,
    "poster.png": b"\x89PNG\r\n\x1a\n" + b"\x00" * 64,
    "launch-promo.video.json": json.dumps({"scenes": [{"start": 0, "end": 4, "name": "Intro"}]}).encode(),
}


class _ListingBuffer:
    """The turn's frames; when `response.completed` goes out, the artifacts
    list the client loads then."""

    def __init__(self, listed):
        self.frames: list[str] = []
        self.listed_at_completion: list[str] | None = None
        self.is_closed = False
        self._listed = listed

    async def append(self, kind, record):
        frame = record["sse"]
        if '"response.completed"' in frame:
            self.listed_at_completion = self._listed()
        self.frames.append(frame)

    async def close(self, reason):
        self.frames.append(f"CLOSE:{reason}")
        self.is_closed = True


@pytest.mark.parametrize("touched", [None, []], ids=["no-list", "pod-list"])
async def test_a_staged_promo_video_is_listed_before_the_turn_completes(
    client, org, held_roots, monkeypatch, touched,  # noqa: F811
):
    [path] = _bulk_paths(client, org, 0, 1)
    held_roots()
    project_id = _project_id(org, path)
    conversation_id = _alices_conversation(org, path)
    scope = TenantScope(org_mode=True, org_id=org, user_id=ALICE)
    base = project_artifacts_base(str(path))
    base.mkdir(parents=True, exist_ok=True)

    handler = _remote_handler(monkeypatch, {})
    handler.mindshub_bearer = ""
    _units_on_the_test_database(monkeypatch, scope=scope)
    _no_workspace_or_memory_units(monkeypatch)
    monkeypatch.setattr(ResponsesHandler, "_remote_artifacts_context", staticmethod(lambda *_: _RemoteArtifactsDir(
        base=base, project_id=str(project_id), project_name=Path(path).name, creator=ALICE, project_path=Path(path),
    )))
    monkeypatch.setattr(ResponsesHandler, "_remote_workspace", staticmethod(
        lambda *_: RemoteWorkspace(project_id=str(project_id), workspace_rel_path="projects/p"),
    ))
    monkeypatch.setattr(product_permissions, "has_product_permission", AsyncMock(return_value=True))

    async def replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        stage(Path(path), conversation_id, SLUG, FILES, meta=metadata(
            SLUG, name="Launch promo", conversation=str(conversation_id), type="mixed", primary="launch-promo.mp4",
        ))
        yield "turn_delta", {"text": "Your promo is ready."}
        yield "turn_completed", {} if touched is None else {"artifacts_touched": touched}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", replies)

    def listed() -> dict[str, list[str]]:
        """The project's list and the unscoped one, which a chat whose task
        has no resolved project loads."""
        lists = {}
        for name, url in (("project", f"/api/v1/artifacts/?project_id={project_id}"), ("all", "/api/v1/artifacts/")):
            response = client.get(url, headers=_headers(org, ALICE))
            assert response.status_code == 200, response.text
            lists[name] = [card["slug"] for card in response.json()]
        return lists

    buffer = _ListingBuffer(listed)
    await handler._produce_remote(
        conv_id=conversation_id, input_text="make a promo", original_content="make a promo",
        model="anton", harness_id="anton", buffer=buffer,
    )

    assert buffer.frames[-1] == "CLOSE:completed"
    created = [frame for frame in buffer.frames if '"response.artifact_created"' in frame]
    assert created and SLUG in created[0]
    completed_at = next(i for i, frame in enumerate(buffer.frames) if '"response.completed"' in frame)
    assert buffer.frames.index(created[0]) < completed_at
    assert buffer.listed_at_completion == {"project": [SLUG], "all": [SLUG]}
    # Every file came across; the turn end's revision store sits beside them.
    adopted = {p.name for p in (base / SLUG).iterdir() if not p.name.startswith(".")}
    assert adopted == {*FILES, "metadata.json"}
