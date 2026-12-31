"""publish_artifact's failure-message classification (ENG-1547 review follow-up).

Two things the ad-hoc string-matching used to get wrong:

1. The `/publish` endpoints mapped a RuntimeError to 503 whenever its message
   happened to contain the substring "unavailable" — meant for the two local
   "X is unavailable" import guards, but upstream error text can contain that
   word too (an HTTP 503 reason phrase, or the timeout advice string), which
   silently flipped an ordinary upstream failure from 502 to 503.
2. `publish_artifact` wrapped anton.publisher.publish()'s entire call
   (including local file/zip/vault work that happens before any network
   request) in a handler that always framed the failure as "Connection
   failed", misattributing local errors to the network.
"""
from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from anton.publisher import PublishJobFailed, PublishJobTimeout

from cowork.api.v1.endpoints import publish as publish_ep
from cowork.services import publish
from cowork.services.publish import PublisherUnavailable, PublishOwnedByOtherUser
from tests.anton_minds_fake import fake_minds_requests


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(publish_ep.router, prefix="/api/v1/publish")
    return TestClient(app)


def _patch_context():
    """The endpoint resolves the artifact + credential before publishing, so the
    exception-mapping tests below must get past that step to reach `_publish`."""
    return patch.object(
        publish_ep, "_desktop_context",
        lambda raw, *, scope, adopted=(): (Path(raw), Path(raw).parent, "key", "https://4nton.ai"),
    )


@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError("Publishing failed: connection reset"),
        RuntimeError(
            "Publishing failed. Connection failed because the request timed out. "
            "Common reasons: the server is slow or unavailable, the URL is wrong, "
            "or there is a network path issue."
        ),
        RuntimeError("Publishing failed. Connection failed (HTTP 503: Service Unavailable). "
                     "The server returned an error. Common reasons: server-side failure or a temporary outage."),
    ],
)
def test_upstream_runtime_error_always_maps_to_502(exc):
    """An upstream/transport failure is a 502 regardless of what words end up
    in its message — including the two cases whose text happens to contain
    "unavailable" (a timeout's advice string, and a real HTTP 503 reason
    phrase) that used to flip this to 503 via substring matching."""
    with _patch_context(), patch.object(publish_ep, "_publish", side_effect=exc):
        res = _client().post("/api/v1/publish/", json={"path": "/some/art"})
    assert res.status_code == 502
    assert res.json()["detail"] == str(exc)


@pytest.mark.parametrize("route, target", [
    ("/api/v1/publish/", "_publish"),
    ("/api/v1/publish/update", "_update"),
])
def test_a_report_owned_by_another_account_is_409_with_its_code(route, target):
    """An HTTPException passes the RuntimeError -> 502 ladder untouched, so the
    client gets the code it matches on instead of a 502."""
    with _patch_context(), patch.object(publish_ep, target, side_effect=PublishOwnedByOtherUser()):
        res = _client().post(route, json={"path": "/some/art"})
    assert res.status_code == 409
    assert res.json()["detail"] == {
        "code": "artifact_owned_by_other_user",
        "message": "This artifact was published by another owner.",
    }


def test_publisher_unavailable_maps_to_503():
    """The local "a publish dependency didn't import" case is still a 503,
    now via the exception type instead of message sniffing."""
    exc = PublisherUnavailable("Anton publisher is unavailable")
    with _patch_context(), patch.object(publish_ep, "_publish", side_effect=exc):
        res = _client().post("/api/v1/publish/", json={"path": "/some/art"})
    assert res.status_code == 503
    assert res.json()["detail"] == "Anton publisher is unavailable"


def _wire_publish(monkeypatch, tmp_path, target: Path, key: str, *, publish_side_effect):
    monkeypatch.setenv("ANTON_COWORK_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(
        publish, "get_user_settings",
        lambda: SimpleNamespace(
            minds_api_key="key",
            minds_url="https://api.mindshub.ai/v1",
            openai_base_url="",
            openai_api_key=None,
            publish_url="",
        ),
    )
    monkeypatch.setattr(
        publish, "get_app_settings",
        lambda: SimpleNamespace(
            tenancy_mode="local", publish_token="", protect_desktop_project_dirs=False,
            connector=SimpleNamespace(vault_dir=str(tmp_path / "vault")),
        ),
    )
    monkeypatch.setattr(
        publish, "resolve_artifact_path", lambda raw, *, scope, allow_dir=True, adopted=(): target
    )
    monkeypatch.setattr(
        publish, "_resolve_publish_target",
        lambda a, container_dirs=None: (target, target.parent, key, False),
    )

    def fake_publish(src, **kw):
        raise publish_side_effect

    monkeypatch.setattr("anton.publisher.publish", fake_publish)
    monkeypatch.setattr("anton.core.datasources.data_vault.LocalDataVault", lambda *a, **k: object())


def test_local_failure_before_any_request_is_not_framed_as_connection_failure(tmp_path, monkeypatch):
    """anton.publisher.publish() does local file/zip/vault work before it ever
    opens a socket. A failure from that stage (simulated here — the real
    OSError/FileNotFoundError would come from _zip_html/_zip_fullstack) must
    not be told to the user as a network problem."""
    art = tmp_path / "art"
    art.mkdir()
    page = art / "dashboard.html"
    page.write_text("<h1>dash</h1>")

    local_exc = FileNotFoundError(str(tmp_path / "art" / "some-referenced-asset.js"))
    _wire_publish(monkeypatch, tmp_path, page, "dashboard.html", publish_side_effect=local_exc)

    with pytest.raises(RuntimeError) as exc_info:
        publish.publish_artifact(page, artifacts_base=tmp_path, api_key="key", publish_url="https://4nton.ai")

    msg = str(exc_info.value)
    assert "Connection failed" not in msg
    assert str(tmp_path / "art" / "some-referenced-asset.js") in msg


def test_real_gateway_timeout_is_still_framed_as_connection_failure(tmp_path, monkeypatch):
    """The actual transport failure (ENG-1580: API Gateway's 504 while a
    fullstack artifact's deps are still installing) keeps its
    connection-oriented message — only local, pre-request failures lose it."""
    art = tmp_path / "art"
    art.mkdir()
    page = art / "dashboard.html"
    page.write_text("<h1>dash</h1>")

    upstream_exc = urllib.error.HTTPError("https://api.mindshub.ai/v1/upload", 504, "Gateway Timeout", {}, None)
    _wire_publish(monkeypatch, tmp_path, page, "dashboard.html", publish_side_effect=upstream_exc)

    with pytest.raises(RuntimeError) as exc_info:
        publish.publish_artifact(page, artifacts_base=tmp_path, api_key="key", publish_url="https://4nton.ai")

    msg = str(exc_info.value)
    assert "Connection failed" in msg
    assert "504" in msg


@pytest.mark.parametrize("body", [b'{"code":"internal_secret_invalid"}', b'not json', b'[]'])
def test_an_unconfirmed_publisher_403_is_not_a_permission_denial(tmp_path, monkeypatch, body):
    import io

    page = tmp_path / "report.html"
    page.write_text("<html></html>")
    upstream = urllib.error.HTTPError("https://publish.example/upload", 403, "Forbidden", {}, io.BytesIO(body))
    _wire_publish(monkeypatch, tmp_path, page, "report.html", publish_side_effect=upstream)
    with pytest.raises(RuntimeError) as error:
        publish.publish_artifact(page, artifacts_base=tmp_path, api_key="key", publish_url="https://4nton.ai")
    assert "HTTP 403" in str(error.value)


def _upstream(status: int, body, reason: str = "Rejected") -> urllib.error.HTTPError:
    import io
    import json

    raw = body if isinstance(body, bytes) else json.dumps(body).encode()
    return urllib.error.HTTPError("https://publish.example/upload", status, reason, {}, io.BytesIO(raw))


def _publish_failing_with(tmp_path, monkeypatch, exc):
    page = tmp_path / "report.html"
    page.write_text("<html></html>")
    _wire_publish(monkeypatch, tmp_path, page, "report.html", publish_side_effect=exc)
    return lambda: publish.publish_artifact(
        page, artifacts_base=tmp_path, api_key="key", publish_url="https://4nton.ai",
    )


def test_a_413_is_too_large_not_a_runtime_error(tmp_path, monkeypatch):
    run = _publish_failing_with(
        tmp_path, monkeypatch, _upstream(413, {"message": "Request Too Long"}, "Payload Too Large"),
    )
    with pytest.raises(publish.PublishTooLarge):
        run()


def test_a_4xx_shows_the_upload_service_text(tmp_path, monkeypatch):
    run = _publish_failing_with(tmp_path, monkeypatch, _upstream(
        403, {"code": "organization_inactive", "error": "This organization is archived or still being provisioned."},
    ))
    with pytest.raises(publish.PublishRejected) as error:
        run()
    assert str(error.value) == "Publishing failed: This organization is archived or still being provisioned."


def test_a_401_keeps_the_credentials_advice_instead_of_the_server_text(tmp_path, monkeypatch):
    run = _publish_failing_with(tmp_path, monkeypatch, _upstream(401, {"error": "Invalid token"}, "Unauthorized"))
    with pytest.raises(publish.PublishRejected) as error:
        run()
    msg = str(error.value)
    assert "Invalid token" not in msg
    assert "invalid or expired credentials" in msg


@pytest.mark.parametrize(("status", "body", "expected_type", "message"), [
    (404, {"error": "Not Found"}, publish.PublisherUnavailable, "Publishing is unavailable on this MindsHub deployment"),
    (404, {"detail": "Not Found"}, publish.PublisherUnavailable, "Publishing is unavailable on this MindsHub deployment"),
    (404, b"404 page not found\n", publish.PublisherUnavailable, "Publishing is unavailable on this MindsHub deployment"),
    (405, {}, publish.PublisherUnavailable, "Publishing is unavailable on this MindsHub deployment"),
    (404, {"error": "Report does not exist"}, publish.PublishRejected, "Report does not exist"),
    (404, {"detail": "Report does not exist"}, publish.PublishRejected, "Report does not exist"),
    (404, b"Report does not exist\n", publish.PublishRejected, "Report does not exist"),
    (404, {"message": "Report does not exist"}, publish.PublishRejected, "Report does not exist"),
    (401, {}, publish.PublishRejected, "invalid or expired credentials"),
    (500, {}, publish.PublishRejected, "500"),
])
def test_private_publisher_reports_its_own_upload_result(
    tmp_path, monkeypatch, private_inference_launch, offline_publisher_transport, status, body, expected_type, message,
):
    page = tmp_path / "report.html"
    page.write_text("<html></html>")
    _wire_publish(monkeypatch, tmp_path, page, "report.html", publish_side_effect=None)
    attempted = []

    def private_upload(_source, *, api_key, publish_url, **kwargs):
        attempted.append((publish_url, api_key))
        response = io.BytesIO(body if isinstance(body, bytes) else json.dumps(body).encode())
        raise urllib.error.HTTPError(f"{publish_url}/upload", status, "Rejected", {}, response)

    monkeypatch.setattr("anton.publisher.publish", private_upload)
    key, destination = publish.desktop_publish_credential()
    with pytest.raises(expected_type, match=message):
        publish.publish_artifact(page, artifacts_base=tmp_path, api_key=key, publish_url=destination)
    assert attempted == [(private_inference_launch, "key")]


def test_long_server_text_keeps_its_end_where_pip_names_the_cause(tmp_path, monkeypatch):
    text = "pip install failed: " + "x" * 1000 + " ERROR: No matching distribution found for foo"
    run = _publish_failing_with(tmp_path, monkeypatch, _upstream(400, {"error": text}))
    with pytest.raises(publish.PublishRejected) as error:
        run()
    msg = str(error.value)
    assert msg.startswith("Publishing failed: pip install failed: ")
    assert msg.endswith("ERROR: No matching distribution found for foo")
    assert " … " in msg
    assert len(msg) == len("Publishing failed: ") + 100 + len(" … ") + 400


def test_a_5xx_without_server_text_is_framed_as_a_connection_failure(tmp_path, monkeypatch):
    run = _publish_failing_with(tmp_path, monkeypatch, _upstream(500, b"boom", "Internal Server Error"))
    with pytest.raises(publish.PublishRejected) as error:
        run()
    assert "Connection failed (HTTP 500" in str(error.value)


def test_a_blocked_state_publish_is_shown_to_the_user(tmp_path, monkeypatch):
    from anton.publisher import StatePublishBlocked

    blocked = StatePublishBlocked("Collections ['notes'] exist in the published version")
    run = _publish_failing_with(tmp_path, monkeypatch, blocked)
    with pytest.raises(publish.PublishRejected) as error:
        run()
    assert str(error.value) == "Publishing failed: Collections ['notes'] exist in the published version"


def test_a_local_failure_stays_a_plain_runtime_error(tmp_path, monkeypatch):
    run = _publish_failing_with(tmp_path, monkeypatch, FileNotFoundError("/data/org-1/proj/missing.js"))
    with pytest.raises(RuntimeError) as error:
        run()
    assert not isinstance(error.value, publish.PublishRejected)
    assert str(error.value) == "Publishing failed: /data/org-1/proj/missing.js"


def test_clip_keeps_short_text_and_the_end_of_long_text():
    assert publish._clip("a" * 500) == "a" * 500
    # Up to the clipped length itself, clipping would only lose text.
    assert publish._clip("a" * 503) == "a" * 503
    assert publish._clip("H" * 100 + "M" * 4 + "T" * 400) == "H" * 100 + " … " + "T" * 400


def test_a_connection_failure_without_an_http_answer_is_shown_to_the_user(tmp_path, monkeypatch):
    run = _publish_failing_with(tmp_path, monkeypatch, urllib.error.URLError(ConnectionRefusedError()))
    with pytest.raises(publish.PublishRejected) as error:
        run()
    assert str(error.value).startswith("Publishing failed. Connection failed")


def test_a_throttled_publish_shows_the_gateway_text(tmp_path, monkeypatch):
    run = _publish_failing_with(
        tmp_path, monkeypatch, _upstream(429, {"message": "Too Many Requests"}, "Too Many Requests"),
    )
    with pytest.raises(publish.PublishRejected) as error:
        run()
    assert str(error.value) == "Publishing failed: Too Many Requests"


def test_a_missing_gateway_route_keeps_the_wrong_endpoint_advice(tmp_path, monkeypatch):
    run = _publish_failing_with(
        tmp_path, monkeypatch, _upstream(403, {"message": "Missing Authentication Token"}, "Forbidden"),
    )
    with pytest.raises(publish.PublishRejected) as error:
        run()
    assert "Missing Authentication Token" not in str(error.value)
    assert "wrong server/endpoint" in str(error.value)


# MindsHub's reason for refusing a share with everyone, as the upload service
# passes it on. Written here because neither of them can be imported.
SHARE_ORG_REASON = "Sharing an artifact with everyone in the organization needs the artifacts.share_org permission."
SHARE_ORG_REFUSAL = {"detail": SHARE_ORG_REASON, "code": "share_org_required"}


def _upload_refusing_the_share(monkeypatch, tmp_path) -> Path:
    """A desktop publish through anton's own publisher, whose upload the
    upload service answers with MindsHub's 403 share_org_required."""
    import anton.publisher

    page = tmp_path / "report.html"
    page.write_text("<html><body>report</body></html>")
    real_publish = anton.publisher.publish
    _wire_publish(monkeypatch, tmp_path, page, "report.html", publish_side_effect=None)
    monkeypatch.setattr("anton.publisher.publish", real_publish)

    def refuse(*args, **kwargs):
        raise _upstream(403, {"error": SHARE_ORG_REASON, "code": "share_org_required"}, "Forbidden")

    fake_minds_requests(monkeypatch, refuse)
    return page


EVERYONE = {"mode": "restricted", "emails": [], "org_allowed": True}


def test_a_refused_share_with_everyone_is_mindshubs_reason_not_a_failed_publish(tmp_path, monkeypatch, caplog):
    """anton's publisher passes the upload service's 403 on, and the publish
    raises ShareOrgRequired with MindsHub's reason, with no "Publishing
    failed:" in front. It is a refusal, so the failure log's traceback never
    records it."""
    import logging

    from cowork.schemas.artifact_access import ArtifactAccessRequest

    page = _upload_refusing_the_share(monkeypatch, tmp_path)
    with caplog.at_level(logging.WARNING, logger="cowork.services.publish"):
        with pytest.raises(publish.ShareOrgRequired) as error:
            publish.publish_artifact(
                page, artifacts_base=tmp_path, api_key="key", publish_url="https://4nton.ai",
                access=ArtifactAccessRequest.of_publisher(EVERYONE),
            )
    assert str(error.value) == SHARE_ORG_REASON
    records = [r for r in caplog.records if r.name == "cowork.services.publish"]
    assert [(r.levelno, r.exc_info is None) for r in records] == [(logging.WARNING, True)]
    assert not (tmp_path / ".published.json").exists()


def test_the_desktop_publish_answers_a_refused_share_with_everyone_403_with_its_code(tmp_path, monkeypatch):
    """POST /publish answers MindsHub's refusal as it gave it, with the code
    the app branches on: never the 502 that reads as a retryable failure."""
    page = _upload_refusing_the_share(monkeypatch, tmp_path)
    with _patch_context():
        res = _client().post("/api/v1/publish/", json={"path": str(page), "access": EVERYONE})
    assert (res.status_code, res.json()) == (403, SHARE_ORG_REFUSAL)


@pytest.mark.parametrize("route, target", [
    ("/api/v1/publish/", "_publish"),
    ("/api/v1/publish/update", "_update"),
])
def test_both_desktop_publish_routes_answer_a_refused_share_403_with_its_code(route, target):
    """An update republishes with the access the artifact keeps, so it can
    meet the same refusal."""
    refused = publish.ShareOrgRequired(SHARE_ORG_REASON)
    with _patch_context(), patch.object(publish_ep, target, side_effect=refused):
        res = _client().post(route, json={"path": "/some/art"})
    assert (res.status_code, res.json()) == (403, SHARE_ORG_REFUSAL)


def test_job_failed_503_is_the_upload_service_not_an_auth_outage():
    exc = PublishJobFailed(503, "publish worker did not start", job_id="a" * 32, report_id="r")
    with pytest.raises(publish.UploadServiceUnavailable):
        publish.classify_upload_error(exc)


def test_other_job_failures_come_back_as_upload_errors():
    exc = PublishJobFailed(400, "pip install failed: x", job_id="a" * 32, report_id="r")
    assert publish.classify_upload_error(exc) == publish.UploadError(400, None, "pip install failed: x")
    assert publish.classify_upload_error(PublishJobTimeout(job_id="a" * 32, report_id="r", waited_s=180)) is None


def test_job_failed_400_shows_the_server_text(tmp_path, monkeypatch):
    exc = PublishJobFailed(400, "pip install failed: no wheel", job_id="a" * 32, report_id="r")
    run = _publish_failing_with(tmp_path, monkeypatch, exc)
    with pytest.raises(publish.PublishRejected) as error:
        run()
    assert str(error.value) == "Publishing failed: pip install failed: no wheel"


@pytest.mark.parametrize("exc", [
    PublishJobFailed(504, "publish worker timed out", job_id="b" * 32, report_id="r"),
    PublishJobTimeout(job_id="b" * 32, report_id="r", waited_s=180),
])
def test_job_5xx_and_timeout_show_the_job_id(tmp_path, monkeypatch, exc):
    run = _publish_failing_with(tmp_path, monkeypatch, exc)
    with pytest.raises(publish.PublishRejected) as error:
        run()
    assert "b" * 32 in str(error.value)


def test_a_first_publish_whose_job_outlives_the_poll_keeps_its_report(tmp_path, monkeypatch):
    """The server named the report when it accepted the job; the retry must
    republish that report, not mint another one."""
    timeout = PublishJobTimeout(job_id="c" * 32, report_id="r-building", waited_s=135)
    run = _publish_failing_with(tmp_path, monkeypatch, timeout)
    with pytest.raises(publish.PublishRejected):
        run()

    entry = json.loads((tmp_path / ".published.json").read_text())["report.html"]
    assert entry["report_id"] == "r-building"
    assert entry["url"] == "" and entry["published"] is True
    assert "last_md5" not in entry

    sent = {}

    def lands(src, **kw):
        sent.update(kw)
        return {"view_url": "https://view.example/a/r-building", "report_id": "r-building", "md5": "m1"}

    monkeypatch.setattr("anton.publisher.publish", lands)
    run()
    assert sent["report_id"] == "r-building"


def test_a_timed_out_republish_leaves_the_entry_as_it_was(tmp_path, monkeypatch):
    page = tmp_path / "report.html"
    page.write_text("<html></html>")
    before = {"report.html": {"report_id": "r-live", "url": "https://view.example/a/r-live", "published": True,
                              "last_md5": "m0", "mode": "public"}}
    (tmp_path / ".published.json").write_text(json.dumps(before))
    timeout = PublishJobTimeout(job_id="d" * 32, report_id="r-live", waited_s=135)
    run = _publish_failing_with(tmp_path, monkeypatch, timeout)
    with pytest.raises(publish.PublishRejected):
        run()
    assert json.loads((tmp_path / ".published.json").read_text()) == before


def test_a_kept_report_gets_its_owner_record_before_the_entry(tmp_path):
    recorded = []

    class Owner:
        def record(self, report_id):
            recorded.append(report_id)

    published_json = tmp_path / ".published.json"
    publish._keep_timed_out_report(
        "r-building", ownership=Owner(), published_json=published_json, published_map={},
        published_key="report.html", artifact_key="k", owner_side={"mode": "restricted"},
    )
    assert recorded == ["r-building"]
    entry = json.loads(published_json.read_text())["report.html"]
    assert entry["mode"] == "restricted" and entry["artifact_key"] == "k"


def test_a_report_the_owner_record_refuses_is_logged_orphaned_and_not_kept(tmp_path, caplog):
    class Owner:
        def record(self, report_id):
            raise RuntimeError("database unavailable")

    published_json = tmp_path / ".published.json"
    with caplog.at_level("WARNING", logger="cowork.services.publish"):
        publish._keep_timed_out_report(
            "r-building", ownership=Owner(), published_json=published_json, published_map={},
            published_key="report.html", artifact_key="k", owner_side={},
        )
    assert not published_json.exists()
    assert any("orphaned_publish" in r.getMessage() for r in caplog.records)


def test_a_refused_website_on_the_desktop_update_route_is_409_with_its_code():
    from cowork.services.publish import WEBSITE_REFUSALS, WEBSITE_REQUIRES_PUBLISH_KEY_CODE, WebsiteRefused

    refused = WebsiteRefused(WEBSITE_REQUIRES_PUBLISH_KEY_CODE)
    with _patch_context(), patch.object(publish_ep, "_update", side_effect=refused):
        res = _client().post("/api/v1/publish/update", json={"path": "/some/art"})
    assert res.status_code == 409
    assert res.json() == {
        "detail": WEBSITE_REFUSALS[WEBSITE_REQUIRES_PUBLISH_KEY_CODE], "code": WEBSITE_REQUIRES_PUBLISH_KEY_CODE,
    }


def test_the_desktop_publish_route_takes_no_website_mode():
    with _patch_context(), patch.object(publish_ep, "_publish") as published:
        res = _client().post("/api/v1/publish/", json={"path": "/some/art", "access": {"mode": "website"}})
    assert res.status_code == 422
    published.assert_not_called()
