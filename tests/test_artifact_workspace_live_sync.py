"""Live artifact source edits keep their stable browser URL current (ENG-2380)."""
from __future__ import annotations

import json
import os
import threading
import time

import pytest

from cowork.api.v1.endpoints import artifact_workspace as workspace
from cowork.db.scoped import LOCAL_SCOPE, TenantScope
from cowork.services import artifact_locks
from cowork.services.artifact_metadata import ArtifactMetadata
from cowork.services.artifact_revisions import INLINE_PAGE_FILES, current_source
from cowork.services.artifacts import ProjectArtifacts
from _async_stub import awaitable


ARTIFACT_ID = "11111111111111111111111111111111"
ORG_SCOPE = TenantScope(org_mode=True, org_id="org-1", user_id="user-1")


class _Session:
    def __init__(self, scope=ORG_SCOPE):
        self.scope = scope


@pytest.fixture
def artifact(tmp_path):
    folder = tmp_path / "artifacts" / "report"
    folder.mkdir(parents=True)
    (folder / "report.html").write_text("<html>before</html>", encoding="utf-8")
    metadata = {"slug": "report", "type": "html-app", "primary": "report.html"}
    (folder / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return folder, ArtifactMetadata.model_validate(metadata)


def _source_for(folder):
    """The route resolves a requested source path through this object's anchor."""
    base = folder.parent
    return ProjectArtifacts(
        base=base,
        project_id=None,
        project_name="project",
        trusted_anchor=base.parent,
        root_parts=(base.name,),
    )


def _publish(folder, access):
    (folder / ".published.json").write_text(
        json.dumps({
            "report.html": {
                "report_id": "report-1",
                "url": "https://view.example/report-1",
                "published": True,
                **access,
            }
        }),
        encoding="utf-8",
    )


@pytest.mark.asyncio
async def test_manual_save_synchronizes_an_existing_live_artifact(artifact, monkeypatch):
    folder, metadata = artifact
    source = current_source(folder, metadata, ARTIFACT_ID)
    synced = []

    monkeypatch.setattr(
        workspace,
        "_owner_workspace",
        awaitable(lambda *_args: (_source_for(folder), folder, metadata, {})),
    )

    async def fake_sync(session, live_folder, **_kwargs):
        synced.append((session, live_folder))
        return True

    monkeypatch.setattr(workspace, "_sync_live_artifact", fake_sync)
    session = ORG_SCOPE

    saved = await workspace.update_artifact_source(
        "project-1",
        ARTIFACT_ID,
        workspace._SourceUpdateBody(
            content="<html>after</html>",
            expectedRevisionId=source["revision"]["id"],
            path="report.html",
        ),
        session,
    )

    assert saved["content"] == "<html>after</html>"
    assert synced == [(session, folder)]


@pytest.mark.asyncio
async def test_noop_save_does_not_create_a_live_version(artifact, monkeypatch):
    folder, metadata = artifact
    source = current_source(folder, metadata, ARTIFACT_ID)
    monkeypatch.setattr(
        workspace,
        "_owner_workspace",
        awaitable(lambda *_args: (_source_for(folder), folder, metadata, {})),
    )

    async def unexpected_sync(*_args):
        raise AssertionError("unchanged source must not be re-published")

    monkeypatch.setattr(workspace, "_sync_live_artifact", unexpected_sync)

    saved = await workspace.update_artifact_source(
        "project-1",
        ARTIFACT_ID,
        workspace._SourceUpdateBody(
            content=source["content"],
            expectedRevisionId=source["revision"]["id"],
            path="report.html",
        ),
        ORG_SCOPE,
    )

    assert saved["revision"]["id"] == source["revision"]["id"]


@pytest.mark.asyncio
async def test_restore_synchronizes_an_existing_live_artifact(artifact, monkeypatch):
    folder, metadata = artifact
    initial = current_source(folder, metadata, ARTIFACT_ID)
    edited = workspace.save_source(
        folder,
        metadata,
        ARTIFACT_ID,
        content="<html>after</html>",
        expected_revision_id=initial["revision"]["id"],
        rel_path="report.html",
    )
    synced = []
    monkeypatch.setattr(
        workspace,
        "_owner_workspace",
        awaitable(lambda *_args: (_source_for(folder), folder, metadata, {})),
    )

    async def fake_sync(session, live_folder, **_kwargs):
        synced.append((session, live_folder))
        return True

    monkeypatch.setattr(workspace, "_sync_live_artifact", fake_sync)
    session = ORG_SCOPE

    restored = await workspace.restore_artifact_revision(
        "project-1",
        ARTIFACT_ID,
        initial["revision"]["id"],
        workspace._RestoreBody(expectedRevisionId=edited["revision"]["id"]),
        session,
    )

    assert restored["content"] == "<html>before</html>"
    assert synced == [(session, folder)]


def test_owner_publish_context_threads_the_active_workspace(artifact, monkeypatch):
    """The manual/live-sync publish path must bind its key to the caller's picked
    workspace too, not just the autopublish reconciler — the live-editing route and
    the explicit Publish button both go through this context builder."""
    import cowork.services.artifact_autopublish as autopublish

    folder, _metadata = artifact
    monkeypatch.setattr(autopublish, "_active_workspace_id", lambda scope: "ws-1")
    monkeypatch.setattr(autopublish, "_publish_url", lambda scope: "https://api.staging.example")

    _base, publish_url, key = workspace._owner_publish_context(ORG_SCOPE, folder)

    assert publish_url == "https://api.staging.example"
    assert key._workspace_id == "ws-1"


@pytest.mark.asyncio
async def test_org_sync_preserves_audience_and_reuses_live_publish(artifact, monkeypatch):
    folder, _metadata = artifact
    _publish(folder, {
        "mode": "restricted",
        "emails": ["viewer@example.com"],
        "org_allowed": False,
        "owner_only": False,
    })
    calls = []
    revoked = []

    class _Key:
        async def get(self):
            return "turn-key"

        async def revoke(self):
            revoked.append(True)

    monkeypatch.setattr(
        workspace,
        "_owner_publish_context",
        lambda _session, _folder: (folder.parent, "https://api.staging.example", _Key()),
    )

    def fake_publish(artifact_path, **kwargs):
        calls.append((artifact_path, kwargs))
        return {"status": "ok", "url": "https://view.example/report-1"}

    monkeypatch.setattr("cowork.services.publish.publish_artifact", fake_publish)

    result = await workspace._sync_live_artifact(ORG_SCOPE, folder, project_id="project-1")

    assert result is True
    assert calls[0][0] == folder
    assert calls[0][1]["artifacts_base"] == folder.parent
    assert calls[0][1]["api_key"] == "turn-key"
    assert calls[0][1]["publish_url"] == "https://api.staging.example"
    # The restricted mode, naming nobody: the publish reads who the artifact
    # is shared with from MindsHub's rule, never from the entry an
    # agent can write (cowork.services.publish._plan_access).
    assert calls[0][1]["access"].publisher_access() == {"mode": "restricted", "owner_only": True}
    assert calls[0][1]["scope"] is ORG_SCOPE
    assert revoked == [True]
    assert calls[0][1]["project_id"] == "project-1"


@pytest.mark.asyncio
async def test_unpublished_draft_does_not_resolve_publish_credentials(artifact, monkeypatch):
    folder, _metadata = artifact

    def unexpected_context(*_args):
        raise AssertionError("draft saves must not mint publish credentials")

    monkeypatch.setattr(workspace, "_owner_publish_context", unexpected_context)

    assert await workspace._sync_live_artifact(ORG_SCOPE, folder) is None


@pytest.mark.asyncio
async def test_desktop_save_uses_the_configured_publish_environment(artifact, monkeypatch):
    folder, _metadata = artifact
    _publish(folder, {"mode": "public"})
    calls = []

    monkeypatch.setattr(
        "cowork.services.publish.desktop_publish_credential",
        lambda: ("desktop-key", "https://api.desktop.example"),
    )

    def fake_publish(artifact_path, **kwargs):
        calls.append((artifact_path, kwargs))
        return {"status": "ok"}

    monkeypatch.setattr("cowork.services.publish.publish_artifact", fake_publish)

    result = await workspace._sync_live_artifact(LOCAL_SCOPE, folder)

    assert result is True
    assert calls[0][1]["api_key"] == "desktop-key"
    assert calls[0][1]["publish_url"] == "https://api.desktop.example"
    assert calls[0][1]["access"].publisher_access() == {"mode": "public"}
    assert calls[0][1]["scope"] is LOCAL_SCOPE


@pytest.mark.asyncio
async def test_an_accepted_publish_job_restarts_the_lock_ttl(artifact, monkeypatch):
    folder, _metadata = artifact
    _publish(folder, {"mode": "public"})
    lock_file = folder.parent / artifact_locks.LOCKS_DIRNAME / f"{folder.name}.lock"
    ages = []

    monkeypatch.setattr(
        "cowork.services.publish.desktop_publish_credential",
        lambda: ("desktop-key", "https://api.desktop.example"),
    )

    def accepted_after_a_slow_upload(artifact_path, **kwargs):
        old = time.time() - workspace._LIVE_PUBLISH_LOCK_TTL_S + 10
        os.utime(lock_file, (old, old))
        kwargs["on_job_accepted"]({"job_id": "j"})
        ages.append(time.time() - lock_file.stat().st_mtime)
        return {"status": "ok"}

    monkeypatch.setattr("cowork.services.publish.publish_artifact", accepted_after_a_slow_upload)

    assert await workspace._sync_live_artifact(LOCAL_SCOPE, folder) is True
    assert ages and ages[0] < 5


@pytest.mark.asyncio
async def test_timed_out_publish_keeps_its_lock_and_key(artifact, monkeypatch):
    folder, _metadata = artifact
    _publish(folder, {"mode": "public"})
    publish_started = threading.Event()
    finish_publish = threading.Event()
    revoked = []

    class _Key:
        async def get(self):
            return "turn-key"

        async def revoke(self):
            revoked.append(True)

    monkeypatch.setattr(workspace, "_LIVE_PUBLISH_TIMEOUT_S", 0.01)
    monkeypatch.setattr(
        workspace,
        "_owner_publish_context",
        lambda _session, _folder: (folder.parent, "https://api.staging.example", _Key()),
    )

    def slow_publish(*_args, **_kwargs):
        publish_started.set()
        finish_publish.wait(timeout=1)
        return {"status": "ok"}

    monkeypatch.setattr("cowork.services.publish.publish_artifact", slow_publish)

    try:
        assert await workspace._sync_live_artifact(ORG_SCOPE, folder) is False
        assert publish_started.is_set()
        assert revoked == []
        assert artifact_locks.acquire(folder.parent, folder.name, ttl_s=60) is False
    finally:
        finish_publish.set()


@pytest.mark.asyncio
async def test_publish_failure_does_not_undo_the_source_save(artifact, monkeypatch):
    folder, metadata = artifact
    source = current_source(folder, metadata, ARTIFACT_ID)
    monkeypatch.setattr(
        workspace,
        "_owner_workspace",
        awaitable(lambda *_args: (_source_for(folder), folder, metadata, {})),
    )

    async def failed_sync(*_args, **_kwargs):
        return False

    monkeypatch.setattr(workspace, "_sync_live_artifact", failed_sync)

    saved = await workspace.update_artifact_source(
        "project-1",
        ARTIFACT_ID,
        workspace._SourceUpdateBody(
            content="<html>saved locally</html>",
            expectedRevisionId=source["revision"]["id"],
            path="report.html",
        ),
        ORG_SCOPE,
    )

    assert saved["content"] == "<html>saved locally</html>"
    assert (folder / "report.html").read_text(encoding="utf-8") == "<html>saved locally</html>"


@pytest.mark.parametrize("status", [403, 503])
async def test_source_save_survives_live_publish_authority_failure(artifact, monkeypatch, status):
    from cowork.services.product_permissions import ProductPermissionDenied, ProductPermissionUnavailable

    folder, metadata = artifact
    _publish(folder, {"mode": "public"})
    original = current_source(folder, metadata, ARTIFACT_ID)
    monkeypatch.setattr(
        workspace, "_owner_workspace",
        awaitable(lambda *_args: (_source_for(folder), folder, metadata, {})),
    )

    async def reject(**kwargs):
        raise (ProductPermissionDenied if status == 403 else ProductPermissionUnavailable)()

    monkeypatch.setattr("cowork.services.artifact_publish_key.mint_turn_key", reject)
    saved = await workspace.update_artifact_source(
        "project-1", ARTIFACT_ID,
        workspace._SourceUpdateBody(
            content="<html>saved locally</html>",
            expectedRevisionId=original["revision"]["id"], path="report.html",
        ),
        ORG_SCOPE,
    )
    assert saved["content"] == "<html>saved locally</html>"
    assert (folder / "report.html").read_text() == "<html>saved locally</html>"
    assert artifact_locks.acquire(folder.parent, folder.name, ttl_s=60)
    artifact_locks.release(folder.parent, folder.name)


pytestmark = pytest.mark.usefixtures("granted_product_permissions")


@pytest.mark.asyncio
async def test_another_owners_report_fails_the_sync_without_a_traceback(artifact, monkeypatch, caplog):
    """The edit stays saved, and a refusal that repeats on every save logs no stack."""
    import logging

    from cowork.services.publish import PublishOwnedByOtherUser

    folder, _metadata = artifact
    _publish(folder, {"mode": "public"})
    monkeypatch.setattr(
        "cowork.services.publish.desktop_publish_credential",
        lambda: ("desktop-key", "https://api.desktop.example"),
    )

    def owned_elsewhere(*_args, **_kwargs):
        raise PublishOwnedByOtherUser()

    monkeypatch.setattr("cowork.services.publish.publish_artifact", owned_elsewhere)

    with caplog.at_level(logging.WARNING, logger=workspace.logger.name):
        assert await workspace._sync_live_artifact(LOCAL_SCOPE, folder) is False

    record = next(r for r in caplog.records if "Could not synchronize live artifact" in r.getMessage())
    assert "another account owns its report" in record.getMessage()
    assert record.exc_info is None
    assert artifact_locks.acquire(folder.parent, folder.name, ttl_s=60) is True


@pytest.mark.asyncio
async def test_a_too_large_artifact_stops_live_sync_without_a_traceback(artifact, monkeypatch, caplog):
    """The edit stays saved, and a 413 that repeats on every save logs no stack."""
    import logging

    from cowork.services.publish import PublishTooLarge

    folder, _metadata = artifact
    _publish(folder, {"mode": "public"})
    monkeypatch.setattr(
        "cowork.services.publish.desktop_publish_credential",
        lambda: ("desktop-key", "https://api.desktop.example"),
    )

    def too_large(*_args, **_kwargs):
        raise PublishTooLarge()

    monkeypatch.setattr("cowork.services.publish.publish_artifact", too_large)

    with caplog.at_level(logging.WARNING, logger=workspace.logger.name):
        assert await workspace._sync_live_artifact(LOCAL_SCOPE, folder) is False

    record = next(r for r in caplog.records if "Could not synchronize live artifact" in r.getMessage())
    assert "too large to publish" in record.getMessage()
    assert record.exc_info is None
    assert artifact_locks.acquire(folder.parent, folder.name, ttl_s=60) is True


@pytest.mark.asyncio
async def test_a_server_with_no_publish_url_stops_live_sync_without_a_traceback(artifact, monkeypatch, caplog):
    """A self-hosted server without ANTON_PUBLISH_URL refuses every save's publish, so no stack."""
    import logging

    from cowork.services.publish import PublishUrlMissing

    folder, _metadata = artifact
    _publish(folder, {"mode": "public"})

    def no_publisher():
        raise PublishUrlMissing()

    monkeypatch.setattr("cowork.services.publish.desktop_publish_credential", no_publisher)

    with caplog.at_level(logging.WARNING, logger=workspace.logger.name):
        assert await workspace._sync_live_artifact(LOCAL_SCOPE, folder) is False

    record = next(r for r in caplog.records if "Could not synchronize live artifact" in r.getMessage())
    assert "no publish URL" in record.getMessage()
    assert record.exc_info is None
    assert artifact_locks.acquire(folder.parent, folder.name, ttl_s=60) is True


@pytest.mark.asyncio
async def test_a_refused_share_with_everyone_stops_live_sync_with_one_warning(artifact, monkeypatch, caplog):
    """A desktop entry still asks for everyone after the rule stopped sharing
    with everyone, and MindsHub refuses the re-publish. The edit stays saved,
    and the refusal, which repeats on every save, is the upload classifier's
    one warning: the sync adds no second record and no stack."""
    import io
    import logging
    import urllib.error

    from cowork.services.publish import ShareOrgRequired, classify_upload_error

    folder, _metadata = artifact
    _publish(folder, {"mode": "restricted", "emails": [], "org_allowed": True})
    monkeypatch.setattr(
        "cowork.services.publish.desktop_publish_credential",
        lambda: ("desktop-key", "https://api.desktop.example"),
    )
    body = json.dumps({
        "error": "Sharing an artifact with everyone in the organization needs the artifacts.share_org permission.",
        "code": "share_org_required",
    }).encode()

    def refused(*_args, **_kwargs):
        classify_upload_error(urllib.error.HTTPError(
            "https://publish.example/upload", 403, "Forbidden", {}, io.BytesIO(body),
        ))

    monkeypatch.setattr("cowork.services.publish.publish_artifact", refused)

    with caplog.at_level(logging.WARNING):
        assert await workspace._sync_live_artifact(LOCAL_SCOPE, folder) is False

    assert [(r.name, r.levelno, r.exc_info) for r in caplog.records] == [
        ("cowork.services.publish", logging.WARNING, None),
    ]
    assert ShareOrgRequired.code == caplog.records[0].reason
    assert artifact_locks.acquire(folder.parent, folder.name, ttl_s=60) is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("refusal", "said"),
    [
        ("not_publishable", "its page can't be rendered"),
        ("busy", "another conversion runs"),
    ],
)
async def test_a_markdown_page_the_conversion_refuses_stops_live_sync_without_a_traceback(
    artifact, monkeypatch, caplog, refusal, said
):
    """A stopped render repeats on every save until the Markdown changes, and a
    busy slot clears on the next save: neither needs a stack."""
    import logging

    from cowork.services.publish import (
        MARKDOWN_NOT_CONVERTED_MESSAGE,
        MarkdownNotPublishable,
        MarkdownRenderBusy,
    )

    folder, _metadata = artifact
    _publish(folder, {"mode": "public"})
    monkeypatch.setattr(
        "cowork.services.publish.desktop_publish_credential",
        lambda: ("desktop-key", "https://api.desktop.example"),
    )
    raised = {
        "not_publishable": MarkdownNotPublishable(MARKDOWN_NOT_CONVERTED_MESSAGE),
        "busy": MarkdownRenderBusy(),
    }[refusal]

    def refuse(*_args, **_kwargs):
        raise raised

    monkeypatch.setattr("cowork.services.publish.publish_artifact", refuse)

    with caplog.at_level(logging.WARNING, logger=workspace.logger.name):
        assert await workspace._sync_live_artifact(LOCAL_SCOPE, folder) is False

    record = next(r for r in caplog.records if "Could not synchronize live artifact" in r.getMessage())
    assert said in record.getMessage()
    assert record.exc_info is None
    assert artifact_locks.acquire(folder.parent, folder.name, ttl_s=60) is True


# An inline html-app's state.json (ENG-4684): the renderer reads it through
# the workspace GET and saves it through the PUT, which creates it.
def _read_state(folder, metadata, path="state.json"):
    """What GET /workspace/{project}/{artifact}?path=state.json answers from
    the folder, in its one file store hop."""
    return workspace._workspace_state(
        _source_for(folder), folder, metadata, ARTIFACT_ID, path, with_export=False
    ).result


async def _save_state(folder, metadata, content, expected, path="state.json"):
    return await workspace.update_artifact_source(
        "project-1",
        ARTIFACT_ID,
        workspace._SourceUpdateBody(
            content=content, expectedRevisionId=expected, path=path, summary="Inline state",
        ),
        ORG_SCOPE,
    )


@pytest.fixture
def owned(artifact, monkeypatch):
    folder, metadata = artifact
    monkeypatch.setattr(
        workspace,
        "_owner_workspace",
        awaitable(lambda *_args: (_source_for(folder), folder, metadata, {})),
    )

    async def unexpected_sync(*_args, **_kwargs):
        raise AssertionError("saving the inline state must not re-publish the page")

    monkeypatch.setattr(workspace, "_sync_live_artifact", unexpected_sync)
    return folder, metadata


@pytest.mark.asyncio
async def test_the_put_creates_an_html_apps_state_json_and_the_get_reads_it_back(owned):
    folder, metadata = owned
    _publish(folder, {})

    # Not saved yet: the GET answers 404, which the renderer takes as no state.
    with pytest.raises(FileNotFoundError):
        _read_state(folder, metadata)
    assert not (folder / "state.json").exists()

    # The first save expects no revision, and creates the file.
    state = json.dumps({"people": [{"name": "Ana", "contact": True}]})
    saved = await _save_state(folder, metadata, state, None)

    assert (folder / "state.json").read_text(encoding="utf-8") == state
    assert saved["path"] == "state.json"
    assert saved["revision"]["summary"] == "Inline state"
    assert saved["revision"]["actor"]["kind"] == "manual"
    again = _read_state(folder, metadata)
    assert (again["content"], again["contentType"]) == (state, "json")
    assert again["revision"]["id"] == saved["revision"]["id"]
    assert [r["summary"] for r in again["revisions"]] == ["Inline state"]

    # Then it is an ordinary optimistic edit: a stale token, or a second
    # "first" save, answers 409 with the current revision.
    newer = await _save_state(folder, metadata, "{}", saved["revision"]["id"])
    for stale_token in (saved["revision"]["id"], None):
        with pytest.raises(workspace.HTTPException) as stale:
            await _save_state(folder, metadata, '{"late": 1}', stale_token)
        assert stale.value.status_code == 409
        assert stale.value.detail["currentRevision"]["id"] == newer["revision"]["id"]
    assert (folder / "state.json").read_text(encoding="utf-8") == "{}"

    # The page's own history is untouched.
    page = _read_state(folder, metadata, path=None)
    assert page["path"] == "report.html"
    assert all(r["path"] == "report.html" for r in page["revisions"])


@pytest.mark.asyncio
async def test_a_first_state_save_with_a_token_conflicts(owned):
    folder, metadata = owned
    with pytest.raises(workspace.HTTPException) as stale:
        await _save_state(folder, metadata, "{}", "some-revision")
    assert stale.value.status_code == 409
    assert stale.value.detail["currentRevision"] is None
    assert not (folder / "state.json").exists()


@pytest.mark.asyncio
async def test_a_state_over_32_kb_is_refused(owned):
    folder, metadata = owned
    with pytest.raises(workspace.HTTPException) as refused:
        await _save_state(folder, metadata, json.dumps("x" * (32 * 1024)), None)
    assert refused.value.status_code == 422
    assert not (folder / "state.json").exists()


@pytest.mark.asyncio
async def test_a_state_save_does_not_move_the_card_off_its_page(owned):
    from cowork.services.artifacts import _pick_primary, _user_files

    folder, metadata = owned
    await _save_state(folder, metadata, '{"a": 1}', None)

    # state.json is the newest file, and is still not what opens or publishes.
    assert _pick_primary(folder, _user_files(folder), primary_hint=metadata.primary).name == "report.html"
    assert _pick_primary(folder, _user_files(folder)).name == "report.html"


def test_with_no_html_page_state_json_is_still_not_the_primary(tmp_path):
    from cowork.services.artifacts import _pick_primary, _user_files

    (tmp_path / "page.htm").write_text("<p>page</p>", encoding="utf-8")
    time.sleep(0.01)
    (tmp_path / "state.json").write_text("{}", encoding="utf-8")

    assert _pick_primary(tmp_path, _user_files(tmp_path)).name == "page.htm"


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["data.json", "sub/state.json", "State.json", "state.json.html"])
async def test_only_a_top_level_state_json_may_be_created(owned, path):
    folder, metadata = owned
    (folder / "sub").mkdir()

    with pytest.raises(workspace.HTTPException) as refused:
        _read_state(folder, metadata, path=path)
    assert refused.value.status_code == 404
    with pytest.raises(workspace.HTTPException) as refused:
        await _save_state(folder, metadata, "{}", None, path=path)
    assert refused.value.status_code == 404
    assert sorted(p.name for p in folder.iterdir() if not p.name.startswith(".")) == [
        "metadata.json", "report.html", "sub",
    ]


@pytest.mark.asyncio
async def test_a_state_json_is_refused_for_any_other_artifact_type(owned, monkeypatch):
    folder, _metadata = owned
    document = ArtifactMetadata.model_validate({"slug": "report", "type": "document", "primary": "report.html"})
    monkeypatch.setattr(
        workspace,
        "_owner_workspace",
        awaitable(lambda *_args: (_source_for(folder), folder, document, {})),
    )

    with pytest.raises(FileNotFoundError):
        _read_state(folder, document)
    with pytest.raises(workspace.HTTPException) as refused:
        await _save_state(folder, document, "{}", None)
    assert refused.value.status_code == 404
    assert not (folder / "state.json").exists()

    # One that exists is no editable source there either.
    (folder / "state.json").write_text("{}", encoding="utf-8")
    with pytest.raises(workspace.HTTPException) as refused:
        await _save_state(folder, document, "{}", "any")
    assert refused.value.status_code == 422


@pytest.mark.asyncio
async def test_a_state_json_link_is_refused(owned, tmp_path):
    folder, metadata = owned
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    os.symlink(outside, folder / "state.json")

    with pytest.raises(workspace.HTTPException) as refused:
        await _save_state(folder, metadata, '{"x": 1}', None)
    assert refused.value.status_code == 404
    assert outside.read_text(encoding="utf-8") == "{}"


# The page's form snapshot (ENG-4684): the preview shim reports every page's
# controls, and the app saves them as snapshot.json beside state.json, under
# the very same rules.
_SNAPSHOT = json.dumps({
    "controls": [{"label": "Threshold", "name": "thr", "type": "range", "value": "0.47"}],
    "text": "Threshold 0.47",
})


@pytest.mark.asyncio
async def test_the_put_creates_an_html_apps_snapshot_json_beside_its_state(owned):
    folder, metadata = owned
    with pytest.raises(FileNotFoundError):
        _read_state(folder, metadata, path="snapshot.json")

    snap = await _save_state(folder, metadata, _SNAPSHOT, None, path="snapshot.json")
    state = await _save_state(folder, metadata, '{"a": 1}', None)

    assert (folder / "snapshot.json").read_text(encoding="utf-8") == _SNAPSHOT
    assert snap["path"] == "snapshot.json" and state["path"] == "state.json"
    again = _read_state(folder, metadata, path="snapshot.json")
    assert (again["content"], again["contentType"]) == (_SNAPSHOT, "json")
    # Each file keeps its own head: a second "first" save conflicts.
    with pytest.raises(workspace.HTTPException) as stale:
        await _save_state(folder, metadata, "{}", None, path="snapshot.json")
    assert stale.value.status_code == 409
    assert stale.value.detail["currentRevision"]["id"] == snap["revision"]["id"]
    newer = await _save_state(folder, metadata, "{}", snap["revision"]["id"], path="snapshot.json")
    assert newer["revision"]["id"] != snap["revision"]["id"]

    # Neither is what opens or publishes.
    from cowork.services.artifacts import _pick_primary, _user_files

    assert _pick_primary(folder, _user_files(folder)).name == "report.html"


@pytest.mark.asyncio
async def test_a_snapshot_over_32_kb_is_refused(owned):
    folder, metadata = owned
    with pytest.raises(workspace.HTTPException) as refused:
        await _save_state(folder, metadata, json.dumps("x" * (32 * 1024)), None, path="snapshot.json")
    assert refused.value.status_code == 422
    assert not (folder / "snapshot.json").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["sub/snapshot.json", "Snapshot.json", "snapshot.json.html", "snapshots.json"])
async def test_only_a_top_level_snapshot_json_may_be_created(owned, path):
    folder, metadata = owned
    (folder / "sub").mkdir()
    with pytest.raises(workspace.HTTPException) as refused:
        await _save_state(folder, metadata, "{}", None, path=path)
    assert refused.value.status_code == 404
    assert sorted(p.name for p in folder.iterdir() if not p.name.startswith(".")) == [
        "metadata.json", "report.html", "sub",
    ]


@pytest.mark.asyncio
async def test_a_snapshot_json_is_refused_for_any_other_artifact_type(owned, monkeypatch):
    folder, _metadata = owned
    document = ArtifactMetadata.model_validate({"slug": "report", "type": "document", "primary": "report.html"})
    monkeypatch.setattr(
        workspace,
        "_owner_workspace",
        awaitable(lambda *_args: (_source_for(folder), folder, document, {})),
    )
    with pytest.raises(workspace.HTTPException) as refused:
        await _save_state(folder, document, "{}", None, path="snapshot.json")
    assert refused.value.status_code == 404
    assert not (folder / "snapshot.json").exists()


def test_with_no_html_page_snapshot_json_is_still_not_the_primary(tmp_path):
    from cowork.services.artifacts import _pick_primary, _user_files

    (tmp_path / "page.htm").write_text("<p>page</p>", encoding="utf-8")
    time.sleep(0.01)
    (tmp_path / "state.json").write_text("{}", encoding="utf-8")
    (tmp_path / "snapshot.json").write_text("{}", encoding="utf-8")

    assert _pick_primary(tmp_path, _user_files(tmp_path)).name == "page.htm"


@pytest.mark.asyncio
@pytest.mark.parametrize("path", sorted(INLINE_PAGE_FILES))
async def test_only_the_owner_may_save_an_inline_pages_state_or_snapshot(artifact, monkeypatch, path):
    """A reviewer the owner granted the draft to, or anyone in the org who can
    see it, is refused before anything is written: the inline files go through
    the same owner gate as every other source write."""
    folder, metadata = artifact

    def not_the_owner(*_args):
        raise workspace.HTTPException(status_code=403, detail="Only the artifact owner can change this draft")

    monkeypatch.setattr(
        workspace,
        "review_artifact_for_request",
        awaitable(lambda *_args: (_source_for(folder), folder, metadata, False)),
    )
    monkeypatch.setattr(workspace, "require_artifact_owner", not_the_owner)
    monkeypatch.setattr(workspace, "run_db", awaitable(lambda fn, **_kw: fn(_Session())))

    with pytest.raises(workspace.HTTPException) as refused:
        await _save_state(folder, metadata, "{}", None, path=path)
    assert refused.value.status_code == 403
    assert not (folder / path).exists()
