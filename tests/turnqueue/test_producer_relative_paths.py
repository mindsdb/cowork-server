"""The job payload must carry org-relative paths and no file blobs.

cowork-server sees the shared tree at <root>/<org_id>; the worker pod mounts
its own org's access point AT <root>. The two sit at different depths, so an
absolute path built on one side names nothing on the other.
"""
import json

import pytest

from cowork.turnqueue import producer as prod
from cowork.turnqueue.producer import RemoteWorkspace


class _StopEnqueue(Exception):
    pass


class _FakeRedis:
    def __init__(self, captured):
        self._captured = captured

    async def delete(self, *_a):
        return None

    async def sadd(self, *_a):
        return None

    async def xrevrange(self, *_a, **_k):
        return []

    async def xadd(self, _stream, fields):
        self._captured["payload"] = json.loads(fields["payload"])
        raise _StopEnqueue


@pytest.fixture
def captured(monkeypatch):
    box: dict = {}
    monkeypatch.setattr(prod, "get_redis", lambda: _FakeRedis(box))

    async def _fake_llm(**_kw):
        return prod.TurnLlm(block={"provider": "minds-cloud", "api_key": "k", "base_url": "u"},
                            turn_key_id=None, ttl_seconds=1200)

    monkeypatch.setattr(prod, "mint_turn_llm", _fake_llm)
    return box


async def _enqueue(**kwargs):
    base = dict(
        conversation_id="conv-1", org_id="org-1", user_id="user-1",
        input_text="hi", model="m", memory_writable=True,
    )
    base.update(kwargs)
    gen = prod.stream_remote_replies(**base)
    with pytest.raises(_StopEnqueue):
        async for _ in gen:
            pass


@pytest.mark.asyncio
async def test_workspace_path_is_org_relative(captured):
    await _enqueue(workspace=RemoteWorkspace(project_id="proj-1", workspace_rel_path="projects/proj"))
    params = captured["payload"]["params"]
    assert params["workspace_path"] == "projects/proj"
    assert not params["workspace_path"].startswith("/")


@pytest.mark.asyncio
async def test_project_id_travels_on_the_job(captured):
    await _enqueue(workspace=RemoteWorkspace(project_id="proj-1", workspace_rel_path="projects/general"))
    assert captured["payload"]["project_id"] == "proj-1"


@pytest.mark.asyncio
async def test_only_project_memory_is_shipped_in_anton_job_params(captured):
    """Global memory is already mounted per user; the conversation workspace
    cannot reach its project-level sibling, so Anton receives exactly that tier."""
    project_memory = {
        "rules": "Always cite the source.",
        "lessons": "Retries need idempotency.",
    }
    await _enqueue(
        workspace=RemoteWorkspace(project_id="proj-1", workspace_rel_path="projects/general"),
        memory={
            "global": {"rules": "private preference"},
            "project": project_memory,
        },
    )
    params = captured["payload"]["params"]
    # No skills were passed: the block is still there, empty, since the pod
    # recalls only what it names.
    assert params["skills"] == {}
    assert params["memory"] == {"project": project_memory}


@pytest.mark.asyncio
async def test_empty_or_global_only_memory_is_omitted(captured):
    await _enqueue(memory={"global": {"rules": "private preference"}})
    assert "memory" not in captured["payload"]["params"]


@pytest.mark.asyncio
async def test_a_leading_slash_is_stripped_rather_than_shipped(captured):
    """Defence in depth: a caller passing an absolute-looking path must not put
    one on the wire, because the pod would join it under its own root."""
    await _enqueue(workspace=RemoteWorkspace(project_id="proj-1", workspace_rel_path="/projects/proj"))
    assert captured["payload"]["params"]["workspace_path"] == "projects/proj"


@pytest.mark.asyncio
async def test_an_unresolved_workspace_runs_as_the_default_project(captured):
    """A conversation whose project could not be read runs in the org's
    default project, with no project on the job."""
    await _enqueue(workspace=None)
    assert captured["payload"]["params"]["workspace_path"] == "projects/general"
    assert captured["payload"]["project_id"] is None


pytestmark = pytest.mark.usefixtures("granted_product_permissions")
