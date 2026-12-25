"""Publish takes its credential and its root from the caller.

In org mode there is no stored provider key (a turn key is minted per turn) and
the module-level FS scan finds no artifact roots, so neither the key nor the root
can be discovered inside these functions.
"""
from __future__ import annotations

import inspect
import io
import json
from urllib.error import HTTPError

import pytest

from cowork.schemas.artifact_access import ArtifactAccessRequest
from cowork.services import publish as p

# What the autopublish reconciler will publish a NEW artifact with. `owner_only`
# is not optional decoration: `resolve_access` degrades a `restricted` request
# with neither emails, nor org, nor owner_only to `public`
# (anton/publish_access.py), so without it every auto-published artifact would be
# world-readable. It is what makes "only the owner" expressible at all, and an
# artifact stays private until its owner shares it.
AUTOPUBLISH_ACCESS = ArtifactAccessRequest(mode="restricted", allowed_emails=[], owner_only=True)


def test_installed_publisher_accepts_stable_artifact_key():
    """Pin the cross-repository contract that publish_artifact relies on.

    Most publish tests replace Anton with a ``**kwargs`` fake, which cannot
    detect a stale lockfile resolving a publisher that rejects this argument.
    """
    from anton.publisher import publish

    assert "artifact_key" in inspect.signature(publish).parameters


def test_installed_publisher_accepts_a_title_and_sets_one():
    """Pin the contract the link title relies on (see the test above for why)."""
    from anton import publisher

    assert "title" in inspect.signature(publisher.publish).parameters
    assert {"artifact_key", "api_key", "publish_url"} <= set(inspect.signature(publisher.set_title).parameters)


def _make_artifact(base, slug, *, files: dict[str, str], meta: dict):
    folder = base / slug
    folder.mkdir(parents=True, exist_ok=True)
    for rel, body in files.items():
        path = folder / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
    (folder / "metadata.json").write_text(json.dumps(meta))
    return folder


@pytest.fixture
def artifact(tmp_path):
    base = tmp_path / "org-1" / "proj" / ".anton" / "artifacts"
    folder = _make_artifact(base, "rep", files={"report.html": "<html>v1</html>"},
                            meta={"slug": "rep", "name": "Rep", "type": "html-app"})
    return folder, base


@pytest.mark.parametrize("options", [{}, {"job_budget_s": 0.0}, {"job_budget_s": 17.5}])
def test_publish_passes_caller_key_and_url_to_publisher(artifact, monkeypatch, options):
    from anton.publisher import PUBLISH_JOB_BUDGET_S

    folder, base = artifact
    seen = {}

    def fake_publish(file_path, **kwargs):
        seen.update(kwargs)
        seen["file_path"] = file_path
        return {"view_url": "https://view.example/r/1", "report_id": "rid-1",
                "md5": "deadbeef", "artifact_key": "u/rid-1"}

    monkeypatch.setattr("anton.publisher.publish", fake_publish)

    out = p.publish_artifact(
        folder, artifacts_base=base,
        api_key="turnkey-abc", publish_url="https://api.staging.mindshub.ai",
        access=AUTOPUBLISH_ACCESS,
        **options,
    )

    assert out["url"] == "https://view.example/r/1"
    assert seen["api_key"] == "turnkey-abc"
    assert seen["job_budget_s"] == options.get("job_budget_s", PUBLISH_JOB_BUDGET_S)
    assert seen["publish_url"] == "https://api.staging.mindshub.ai"
    # Asserted on what the PUBLISHER receives, not on what we passed in:
    # `resolve_access` rewrites the request on the way through, and a mode that
    # silently became `public` there is exactly the failure this pins down.
    # `owner_only` is an OWNER-SIDE flag: resolve_access consumes it to avoid the
    # degrade-to-public path and emits an effective access with no positive grant
    # beyond the owner's own FK condition in auth. That asymmetry is the contract
    # — the request carries owner_only, the publisher never sees it.
    assert seen["access"] == {"mode": "restricted", "emails": [], "org_allowed": False}


def test_publish_writes_published_json_with_report_id(artifact, monkeypatch):
    folder, base = artifact
    monkeypatch.setattr(
        "anton.publisher.publish",
        lambda file_path, **kw: {"view_url": "https://view.example/r/1",
                                 "report_id": "rid-1", "md5": "deadbeef",
                                 "artifact_key": "u/rid-1"},
    )

    p.publish_artifact(folder, artifacts_base=base, api_key="k",
                       publish_url="https://api.staging.mindshub.ai",
                       access=AUTOPUBLISH_ACCESS)

    entry = json.loads((folder / ".published.json").read_text())["report.html"]
    assert entry["report_id"] == "rid-1"
    assert entry["published"] is True
    assert entry["mode"] == "restricted"
    # Owner-side record keeps the flag, so a later "keep" re-publish can rebuild
    # the same private selection instead of degrading it to public.
    assert entry["owner_only"] is True
    assert entry["org_allowed"] is False


def test_republish_reuses_stored_report_id(artifact, monkeypatch):
    folder, base = artifact
    calls = []

    def fake_publish(file_path, **kwargs):
        calls.append(kwargs.get("report_id"))
        return {"view_url": "https://view.example/r/1", "report_id": "rid-1",
                "md5": "beef", "artifact_key": "u/rid-1"}

    monkeypatch.setattr("anton.publisher.publish", fake_publish)
    kw = dict(artifacts_base=base, api_key="k",
              publish_url="https://api.staging.mindshub.ai",
              access=ArtifactAccessRequest(mode="restricted", allowed_emails=[]))

    p.publish_artifact(folder, **kw)
    p.publish_artifact(folder, **kw)

    assert calls == [None, "rid-1"]


def test_published_json_write_is_atomic_no_tmp_left_behind(artifact, monkeypatch):
    folder, base = artifact
    monkeypatch.setattr(
        "anton.publisher.publish",
        lambda file_path, **kw: {"view_url": "u", "report_id": "rid-1",
                                 "md5": "m", "artifact_key": "k"},
    )

    p.publish_artifact(folder, artifacts_base=base, api_key="k",
                       publish_url="https://api.staging.mindshub.ai",
                       access=AUTOPUBLISH_ACCESS)

    leftovers = [x.name for x in folder.iterdir() if x.name.startswith(".published.json.")]
    assert leftovers == []


def test_restricted_without_org_or_emails_degrades_to_public(artifact, monkeypatch):
    """Why AUTOPUBLISH_ACCESS carries org_allowed.

    `resolve_access` treats "restricted with nothing selected" as a caller
    mistake and falls back to public — a safety net for programmatic callers.
    Auto-publishing with `{"mode": "restricted", "emails": []}` would therefore
    make every artifact world-readable. Pinned here so the flag cannot be
    dropped as redundant.
    """
    folder, base = artifact
    seen = {}
    monkeypatch.setattr(
        "anton.publisher.publish",
        lambda file_path, **kw: seen.update(kw) or {
            "view_url": "u", "report_id": "rid-1", "md5": "m", "artifact_key": "k",
        },
    )

    p.publish_artifact(folder, artifacts_base=base, api_key="k",
                       publish_url="https://api.staging.mindshub.ai",
                       access=ArtifactAccessRequest(mode="restricted", allowed_emails=[]))

    assert seen["access"] == {"mode": "public"}


def test_publish_without_api_key_raises(artifact):
    folder, base = artifact

    with pytest.raises(ValueError):
        p.publish_artifact(folder, artifacts_base=base, api_key="",
                           publish_url="https://api.staging.mindshub.ai")


def test_unpublish_uses_caller_key_and_soft_deletes(artifact, monkeypatch):
    folder, base = artifact
    monkeypatch.setattr(
        "anton.publisher.publish",
        lambda file_path, **kw: {"view_url": "u", "report_id": "rid-1",
                                 "md5": "m", "artifact_key": "k"},
    )
    p.publish_artifact(folder, artifacts_base=base, api_key="k",
                       publish_url="https://api.staging.mindshub.ai",
                       access=AUTOPUBLISH_ACCESS)

    seen = {}
    monkeypatch.setattr("anton.publisher.unpublish",
                        lambda ident, **kw: seen.update({"ident": ident, **kw}))

    p.unpublish_artifact(folder, artifacts_base=base, api_key="turnkey-xyz",
                         publish_url="https://api.staging.mindshub.ai")

    assert seen["ident"] == "rid-1"
    assert seen["api_key"] == "turnkey-xyz"
    entry = json.loads((folder / ".published.json").read_text())["report.html"]
    assert entry["published"] is False
    assert entry["report_id"] == "rid-1"  # kept so a re-publish reuses the URL


def test_unpublish_404_is_treated_as_already_gone_and_logs_orphan(artifact, monkeypatch, caplog):
    folder, base = artifact
    monkeypatch.setattr(
        "anton.publisher.publish",
        lambda file_path, **kw: {"view_url": "https://view.example/r/1",
                                 "report_id": "rid-1", "md5": "m", "artifact_key": "k"},
    )
    p.publish_artifact(folder, artifacts_base=base, api_key="k",
                       publish_url="https://api.staging.mindshub.ai",
                       access=AUTOPUBLISH_ACCESS)

    def boom(ident, **kw):
        raise RuntimeError("HTTP Error 404: Not Found")

    monkeypatch.setattr("anton.publisher.unpublish", boom)

    with caplog.at_level("WARNING"):
        out = p.unpublish_artifact(folder, artifacts_base=base, api_key="k",
                                   publish_url="https://api.staging.mindshub.ai")

    assert out["status"] == "ok"
    # The remote object may still exist under a DIFFERENT owner prefix; the log
    # line is the only trace left once the local record is cleared.
    assert "orphaned_publish" in caplog.text
    assert "rid-1" in caplog.text


def test_desktop_remembers_the_original_publisher_after_restart(
    artifact, private_inference_launch, offline_publisher_transport, monkeypatch,
):
    folder, base = artifact
    viewer = "https://viewer.example/report/one"
    monkeypatch.setattr("anton.publisher.publish", lambda *a, **kw: {"view_url": viewer, "report_id": "one"})
    p.publish_artifact(folder, artifacts_base=base, api_key="k", publish_url=private_inference_launch)
    record = folder / ".published.json"
    previous = record.read_text()
    assert json.loads(previous)["report.html"]["publisher_origin"] == private_inference_launch

    other = "https://other.example"
    monkeypatch.setattr(p, "desktop_publish_url", lambda: other)
    monkeypatch.setattr("anton.publisher.unpublish", lambda *a, **kw: pytest.fail("contacted a different publisher"))
    with pytest.raises(ValueError, match="current publisher"):
        p.unpublish_artifact(folder, artifacts_base=base, api_key="k", publish_url=other)
    assert record.read_text() == previous


@pytest.mark.parametrize(("listed_link", "can_confirm_absence"), [
    ("https://viewer.example/report/one", True), ("https://different-viewer.example/report/one", False),
])
def test_legacy_take_down_confirms_the_link_with_the_current_account(
    artifact, private_inference_launch, offline_publisher_transport, monkeypatch, listed_link, can_confirm_absence,
):
    folder, base = artifact
    entry = {"url": "https://viewer.example/report/one", "report_id": "one", "published": True}
    record = folder / ".published.json"
    record.write_text(json.dumps({"report.html": entry}))
    calls = []

    def list_pages(*, api_key, publish_url, ssl_verify):
        calls.append(("list", publish_url))
        return [{"report_id": "one", "view_url": listed_link}]

    def removed_before_delete(identifier, *, api_key, publish_url, ssl_verify):
        calls.append(("delete", publish_url))
        raise HTTPError(f"{publish_url}/delete/{identifier}", 404, "Not Found", {}, io.BytesIO(b"Report not found"))

    monkeypatch.setattr("anton.publisher.list_published", list_pages)
    monkeypatch.setattr("anton.publisher.unpublish", removed_before_delete)
    args = dict(artifacts_base=base, api_key="key", publish_url=private_inference_launch)
    if can_confirm_absence:
        assert p.unpublish_artifact(folder, **args)["takenDown"]
        assert p.unpublish_artifact(folder, **args)["takenDown"]
        assert calls == [("list", private_inference_launch), ("delete", private_inference_launch)]
    else:
        with pytest.raises(ValueError, match="link may still be live"):
            p.unpublish_artifact(folder, **args)
        assert calls == [("list", private_inference_launch)]
    assert json.loads(record.read_text())["report.html"] == {**entry, "published": not can_confirm_absence}


@pytest.mark.parametrize(("answer", "error"), [
    (b'{"detail":"Not Found"}', p.PublisherUnavailable),
    (b'{"error":"Report not found"}', RuntimeError),
    (b"unrecognized response", RuntimeError),
])
def test_unconfirmed_desktop_take_down_keeps_the_share_and_its_folder(
    artifact, private_inference_launch, offline_publisher_transport, monkeypatch, answer, error,
):
    from cowork.services.artifacts import delete_artifact

    folder, base = artifact
    entry = {"url": f"{private_inference_launch}/view/one", "report_id": "one",
             "published": True, "publisher_origin": private_inference_launch}
    record = folder / ".published.json"
    record.write_text(json.dumps({"report.html": entry}))

    def refused(identifier, *, api_key, publish_url, ssl_verify):
        assert publish_url == private_inference_launch
        raise HTTPError(f"{publish_url}/delete/{identifier}", 404, "Not Found", {}, io.BytesIO(answer))

    monkeypatch.setattr("anton.publisher.unpublish", refused)
    args = dict(artifacts_base=base, api_key="key", publish_url=private_inference_launch)
    with pytest.raises(error):
        p.unpublish_artifact(folder, **args)
    # Removing a folder whose primary has gone takes the recorded-id path.
    (folder / "report.html").unlink()
    with pytest.raises(error):
        delete_artifact(folder, **args)
    assert json.loads(record.read_text()) == {"report.html": entry}


@pytest.mark.parametrize("answer", [
    {}, {"deleted": False}, {"deleted": True}, {"deleted": True, "md5": "unrelated-version"},
    {"deleted": True, "report_id": "some-other-report"},
])
def test_desktop_requires_confirmation_of_the_requested_deletion(
    artifact, private_inference_launch, offline_publisher_transport, monkeypatch, answer,
):
    folder, base = artifact
    entry = {"url": "https://viewer.example/link", "report_id": "one", "published": True,
             "publisher_origin": private_inference_launch}
    record = folder / ".published.json"
    record.write_text(json.dumps({"report.html": entry}))
    monkeypatch.setattr("anton.publisher.unpublish", lambda *a, **kw: answer)
    with pytest.raises(RuntimeError, match="Could not confirm removal"):
        p.unpublish_artifact(folder, artifacts_base=base, api_key="key", publish_url=private_inference_launch)
    assert json.loads(record.read_text()) == {"report.html": entry}


def test_unpublish_other_error_propagates(artifact, monkeypatch):
    folder, base = artifact
    monkeypatch.setattr(
        "anton.publisher.publish",
        lambda file_path, **kw: {"view_url": "u", "report_id": "rid-1",
                                 "md5": "m", "artifact_key": "k"},
    )
    p.publish_artifact(folder, artifacts_base=base, api_key="k",
                       publish_url="https://api.staging.mindshub.ai",
                       access=AUTOPUBLISH_ACCESS)

    def boom(ident, **kw):
        raise RuntimeError("HTTP Error 500: Server Error")

    monkeypatch.setattr("anton.publisher.unpublish", boom)

    with pytest.raises(RuntimeError):
        p.unpublish_artifact(folder, artifacts_base=base, api_key="k",
                             publish_url="https://api.staging.mindshub.ai")


@pytest.mark.parametrize("status", [403, 503])
def test_unpublish_preserves_authority_status_and_the_publish_record(artifact, monkeypatch, status):
    import io
    from urllib.error import HTTPError
    from fastapi import HTTPException

    folder, base = artifact
    record = {"report.html": {"report_id": "rid", "published": True}}
    (folder / ".published.json").write_text(json.dumps(record))

    def reject(*args, **kwargs):
        body = (
            {"code": "permission_denied"} if status == 403
            else {"error": "Auth unavailable", "code": "auth_unavailable"}
        )
        raise HTTPError("https://publish.example/delete/rid", status, "Rejected", {},
                        io.BytesIO(json.dumps(body).encode()))

    monkeypatch.setattr("anton.publisher.unpublish", reject)
    with pytest.raises(HTTPException) as error:
        p.unpublish_artifact(folder, artifacts_base=base, api_key="k",
                             publish_url="https://publish.example")
    assert error.value.status_code == status
    assert json.loads((folder / ".published.json").read_text()) == record


def test_agent_publish_tool_wrapper_still_works(artifact, monkeypatch):
    """The agent's publish_or_preview tool goes through this wrapper.

    Existing harness tests patch the wrapper itself, so a signature change here
    would break the tool in production while the suite stayed green. This test
    calls the real wrapper with only the HTTP layer mocked.
    """
    folder, base = artifact
    from cowork.harnesses.anton_harness import tools as htools

    monkeypatch.setattr(
        "anton.publisher.publish",
        lambda file_path, **kw: {"view_url": "u", "report_id": "rid-1",
                                 "md5": "m", "artifact_key": "k"},
    )
    monkeypatch.setattr(
        p, "desktop_publish_context",
        lambda raw, *, scope: (folder, base, "desktop-key", "https://api.staging.mindshub.ai"),
    )

    out = htools._publish_artifact(str(folder), access=ArtifactAccessRequest(mode="public"))

    assert out["status"] == "ok"
