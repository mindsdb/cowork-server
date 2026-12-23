from __future__ import annotations

import json

import pytest
from fastapi import HTTPException

from cowork.api.v1.endpoints import artifact_workspace as workspace
from cowork.db.scoped import TenantScope
from cowork.services.artifact_metadata import ArtifactMetadata
from cowork.services.artifacts import ProjectArtifacts
from _async_stub import awaitable

ARTIFACT_ID = "11111111111111111111111111111111"
ORG_SCOPE = TenantScope(org_mode=True, org_id="org-1", user_id="user-1")


@pytest.fixture
def artifact(tmp_path, monkeypatch):
    base = tmp_path / "artifacts"
    folder = base / "report"
    folder.mkdir(parents=True)
    (folder / "report.html").write_text("<html></html>", encoding="utf-8")
    meta = {"id": ARTIFACT_ID, "slug": "report", "name": "Old", "type": "html-app", "primary": "report.html"}
    (folder / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    source = ProjectArtifacts(base=base, project_id="project-1", project_name="project",
                              trusted_anchor=base.parent, root_parts=(base.name,))
    monkeypatch.setattr(workspace, "_owner_workspace",
                        awaitable(lambda *_a: (source, folder, ArtifactMetadata.model_validate(meta), {})))
    monkeypatch.setattr(workspace, "require_product_permission", awaitable(lambda *_a: None))
    synced = []

    async def fake_sync(scope, live_folder, **kwargs):
        synced.append((live_folder, kwargs))
        return "updated"

    monkeypatch.setattr("cowork.services.artifact_rename.sync_link_title", fake_sync)
    return folder, synced


def _name(folder):
    return json.loads((folder / "metadata.json").read_text(encoding="utf-8"))["name"]


@pytest.mark.asyncio
async def test_rename_writes_the_name_and_syncs_the_link(artifact):
    folder, synced = artifact
    result = await workspace.rename_artifact(
        "project-1", ARTIFACT_ID, workspace._RenameBody(name="  New\n name "), ORG_SCOPE,
    )
    assert result == {"name": "New name", "linkTitle": "updated"}
    assert _name(folder) == "New name"
    assert synced == [(folder, {"project_id": "project-1"})]


@pytest.mark.asyncio
async def test_renaming_to_the_same_name_still_syncs_the_link(artifact):
    folder, synced = artifact
    await workspace.rename_artifact("project-1", ARTIFACT_ID, workspace._RenameBody(name="Old"), ORG_SCOPE)
    assert len(synced) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["", "   ", "x" * 201])
async def test_a_blank_or_long_name_is_a_422_with_a_text_detail(artifact, name):
    folder, synced = artifact
    with pytest.raises(HTTPException) as exc:
        await workspace.rename_artifact("project-1", ARTIFACT_ID, workspace._RenameBody(name=name), ORG_SCOPE)
    assert exc.value.status_code == 422
    assert isinstance(exc.value.detail, str)
    assert _name(folder) == "Old" and synced == []


@pytest.mark.asyncio
async def test_a_doc_is_a_409(artifact, monkeypatch):
    folder, synced = artifact
    monkeypatch.setattr("cowork.docs.store.is_doc_folder", lambda _f: True)
    with pytest.raises(HTTPException) as exc:
        await workspace.rename_artifact("project-1", ARTIFACT_ID, workspace._RenameBody(name="New"), ORG_SCOPE)
    assert exc.value.status_code == 409
    assert _name(folder) == "Old" and synced == []


@pytest.mark.asyncio
async def test_capabilities_offer_rename_exactly_when_edit_is_offered(monkeypatch):
    base = {"canEdit": True, "canAddressWithAgent": True, "canResolveComments": True}
    monkeypatch.setattr(workspace, "has_product_permission", awaitable(lambda _s, perm: perm != "artifact.manage"))
    narrowed = await workspace._current_capabilities(ORG_SCOPE, base)
    assert narrowed["canEdit"] is False and narrowed["canRename"] is False

    monkeypatch.setattr(workspace, "has_product_permission", awaitable(lambda *_a: True))
    monkeypatch.setattr(workspace, "quick_edit_available", lambda: False)
    allowed = await workspace._current_capabilities(ORG_SCOPE, base)
    assert allowed["canRename"] is True

    refused = await workspace._current_capabilities(ORG_SCOPE, {**base, "canEdit": False})
    assert refused["canRename"] is False


@pytest.mark.asyncio
async def test_rename_needs_artifact_manage(artifact, monkeypatch):
    folder, synced = artifact

    async def denied(_scope, perm):
        raise HTTPException(status_code=403, detail=f"missing {perm}")

    monkeypatch.setattr(workspace, "require_product_permission", denied)
    with pytest.raises(HTTPException) as exc:
        await workspace.rename_artifact("project-1", ARTIFACT_ID, workspace._RenameBody(name="New"), ORG_SCOPE)
    assert exc.value.status_code == 403
    assert _name(folder) == "Old" and synced == []


@pytest.mark.asyncio
async def test_rename_of_another_members_artifact_is_refused(artifact, monkeypatch):
    folder, synced = artifact

    async def not_owner(*_a):
        raise HTTPException(status_code=403, detail="Only the owner can change this artifact")

    monkeypatch.setattr(workspace, "_owner_workspace", not_owner)
    with pytest.raises(HTTPException) as exc:
        await workspace.rename_artifact("project-1", ARTIFACT_ID, workspace._RenameBody(name="New"), ORG_SCOPE)
    assert exc.value.status_code == 403
    assert _name(folder) == "Old" and synced == []


@pytest.mark.asyncio
async def test_rename_keeps_a_key_written_after_the_artifact_was_resolved(artifact):
    folder, _synced = artifact
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    meta["provenance"] = [{"conversation": "c-1"}]
    (folder / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    await workspace.rename_artifact("project-1", ARTIFACT_ID, workspace._RenameBody(name="New"), ORG_SCOPE)
    assert json.loads((folder / "metadata.json").read_text(encoding="utf-8"))["provenance"] == [{"conversation": "c-1"}]


@pytest.mark.asyncio
async def test_unreadable_metadata_is_a_409_not_a_500(artifact):
    folder, synced = artifact
    (folder / "metadata.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(HTTPException) as exc:
        await workspace.rename_artifact("project-1", ARTIFACT_ID, workspace._RenameBody(name="New"), ORG_SCOPE)
    assert exc.value.status_code == 409 and synced == []


@pytest.mark.asyncio
async def test_a_failing_link_sync_still_reports_the_saved_name(artifact, monkeypatch):
    folder, _synced = artifact

    async def broken(*_a, **_kw):
        raise RuntimeError("boom")

    monkeypatch.setattr("cowork.services.artifact_rename.sync_link_title", broken)
    result = await workspace.rename_artifact("project-1", ARTIFACT_ID, workspace._RenameBody(name="New"), ORG_SCOPE)
    assert result == {"name": "New", "linkTitle": "failed"}
    assert _name(folder) == "New"
