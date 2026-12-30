"""The draft-preview host's app.

The boot-time route walker does not see this app, so these tests are what
pins its surface: one route on the draft hosts only, identity from the token
only, fixed headers.
"""
from __future__ import annotations

import json
import time

import httpx
import pytest
from starlette.testclient import TestClient

import cowork.db.session as db_session
from cowork.common.structured_logging import make_formatter
from cowork.db import units
from cowork.db.scoped import LOCAL_SCOPE, TenantScope
from cowork.draft_host import app as draft_app_module
from cowork.api.v1.artifact_preview import HTML_SANDBOX_CSP
from cowork.draft_host.app import DRAFT_ROUTE, DRAFT_SANDBOX, EXPIRED_MESSAGE, create_draft_app, request_host
from cowork.draft_host.token import DRAFT_TTL_SECONDS
from cowork.services.comments_layer import ACTIVATION_PARAM
from cowork.services.preview_html import prepare_preview_html

from cowork.common.settings.app_settings import get_app_settings

from draft_host_support import (
    ARTIFACT,
    DOC,
    DRAFT_CSP,
    DRAFT_HOST,
    FETCH,
    KEYS,
    ORG,
    PROJECT,
    USER,
    draft_env,  # noqa: F401  (fixture)
    draft_token,
    events,
    fake_review,
    forge_identity,
    make_artifact,
    reviewed_and_read,
    sign_claims,
)
from test_run_efs import holding


@pytest.fixture
def seen(tmp_path, monkeypatch):
    calls: dict = {}
    source, folder, metadata = make_artifact(tmp_path)
    monkeypatch.setattr(
        draft_app_module, "review_artifact_and_read", reviewed_and_read(fake_review(source, folder, metadata, calls))
    )
    return calls


@pytest.fixture
def client(draft_env):
    return TestClient(create_draft_app(), base_url=f"https://{DRAFT_HOST}")


def _assert_draft_headers(response):
    headers = response.headers
    assert headers.get_list("content-security-policy") == [DRAFT_CSP]
    assert "allow-same-origin" not in headers["content-security-policy"]
    assert headers["referrer-policy"] == "no-referrer"
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["origin-agent-cluster"] == "?1"
    assert headers["access-control-allow-origin"] == "*"
    assert headers["cache-control"] == "private, no-store"
    assert "set-cookie" not in headers
    assert "access-control-allow-credentials" not in headers


def test_the_draft_sandbox_is_the_preview_iframe_sandbox_without_a_shared_origin():
    # A change to the iframe's sandbox must be a decision for this host too.
    assert DRAFT_SANDBOX == HTML_SANDBOX_CSP
    assert "allow-same-origin" not in DRAFT_SANDBOX


def test_a_web_origin_that_is_not_bare_never_reaches_the_csp(draft_env, monkeypatch):
    monkeypatch.setenv("COWORK_WEB_ORIGIN", "https://cowork.staging.mindshub.ai; script-src *")
    get_app_settings.cache_clear()
    client = TestClient(create_draft_app(), base_url=f"https://{DRAFT_HOST}")

    response = client.get(f"/_t/{draft_token()}/index.html", headers=FETCH)

    assert response.status_code == 404
    csp = response.headers["content-security-policy"]
    assert csp.endswith("frame-ancestors 'none'")
    assert "script-src" not in csp


def test_serves_the_draft_document_with_the_shim_and_the_draft_headers(client, seen):
    token = draft_token()
    response = client.get(f"/_t/{token}/index.html", headers=FETCH)

    assert response.status_code == 200
    assert response.text == prepare_preview_html(DOC, comment_layer=None, pdf_assets=f"/_t/{token}/_anton_pdf/")
    assert response.headers["content-type"].startswith("text/html")
    _assert_draft_headers(response)


def test_the_comment_layer_follows_the_activation_flag(client, seen):
    token = draft_token()
    response = client.get(f"/_t/{token}/index.html?{ACTIVATION_PARAM}=1", headers=FETCH)

    assert response.status_code == 200
    assert response.text == prepare_preview_html(DOC, comment_layer=1, pdf_assets=f"/_t/{token}/_anton_pdf/")


def test_relative_assets_load_with_the_same_token(client, seen):
    response = client.get(f"/_t/{draft_token()}/assets/app.js", headers=FETCH)

    assert response.status_code == 200
    assert response.text == "console.log('draft');"
    _assert_draft_headers(response)


def test_head_answers_with_the_same_headers(client, seen):
    response = client.head(f"/_t/{draft_token()}/index.html", headers=FETCH)

    assert response.status_code == 200
    _assert_draft_headers(response)


def test_the_identity_comes_from_the_token_and_forged_headers_are_ignored(client, seen, monkeypatch):
    principals = []
    real_flag = draft_app_module.comment_layer_version

    def capture(request):
        principals.append(getattr(request.state, "principal", None))
        return real_flag(request)

    monkeypatch.setattr(draft_app_module, "comment_layer_version", capture)
    forged = {
        "X-User-Id": "99999999-9999-4999-8999-999999999999",
        "X-Organization-Id": "88888888-8888-4888-8888-888888888888",
        "X-User-Email": "attacker@example.com",
        "X-User-Roles": "admin",
        "X-Forwarded-User": "attacker",
        "X-Cowork-Expected-Organization-Id": "88888888-8888-4888-8888-888888888888",
    }

    response = client.get(f"/_t/{draft_token()}/index.html", headers={**FETCH, **forged})

    assert response.status_code == 200
    assert seen["scope"] == TenantScope(org_mode=True, org_id=ORG, user_id=USER)
    assert seen["project_ref"] == PROJECT
    assert seen["artifact_id"] == ARTIFACT
    # Nothing on this host sets a request principal, so shared code that asked
    # for one would find none rather than whatever the headers claimed.
    assert principals == [None]


def test_an_expired_link_shows_the_open_again_page(client, seen):
    stale = draft_token(now=int(time.time()) - DRAFT_TTL_SECONDS - 1)

    response = client.get(f"/_t/{stale}/index.html", headers=FETCH)

    assert response.status_code == 401
    assert EXPIRED_MESSAGE in response.text
    assert EXPIRED_MESSAGE == "This preview link has expired. Open the preview again."
    assert seen == {}
    _assert_draft_headers(response)


def test_a_subresource_with_an_expired_token_gets_a_short_401(client, seen):
    stale = draft_token(now=int(time.time()) - DRAFT_TTL_SECONDS - 1)

    response = client.get(
        f"/_t/{stale}/assets/app.js",
        headers={"Sec-Fetch-Site": "same-origin", "Sec-Fetch-Mode": "no-cors", "Sec-Fetch-Dest": "script"},
    )

    assert response.status_code == 401
    assert response.text == "Unauthorized"


@pytest.mark.parametrize(
    "token, headers, reason",
    [
        # A link unfurler or a mail link scanner: no Sec-Fetch-* at all.
        pytest.param(draft_token, {}, "draft_no_fetch_metadata", id="no-fetch-metadata"),
        pytest.param(lambda: "v1.garbage.sig", FETCH, "draft_token_malformed", id="malformed"),
        pytest.param(
            lambda: draft_token(keys={"k9": "other"}, kid="k9"), FETCH, "draft_token_kid", id="other-key"
        ),
        pytest.param(
            lambda: forge_identity(draft_token(), sub="99999999-9999-4999-8999-999999999999"),
            FETCH,
            "draft_token_signature",
            id="tampered",
        ),
        pytest.param(
            lambda: sign_claims(
                {
                    "p": "published", "env": "staging", "sub": USER, "org": ORG, "proj": PROJECT,
                    "art": ARTIFACT, "exp": int(time.time()) + 600, "kid": "k1",
                },
                KEYS["k1"],
            ),
            FETCH,
            "draft_token_purpose",
            id="other-purpose",
        ),
        pytest.param(lambda: draft_token(env="dev"), FETCH, "draft_token_env", id="other-env"),
        pytest.param(lambda: draft_token(env="pr-cowork-server-42"), FETCH, "draft_token_env", id="pr-env"),
        pytest.param(
            lambda: draft_token(now=int(time.time()) - DRAFT_TTL_SECONDS - 1),
            FETCH,
            "draft_token_expired",
            id="expired",
        ),
        pytest.param(lambda: draft_token(sub="not-a-uuid"), FETCH, "draft_token_identity", id="bad-identity"),
    ],
)
def test_a_refused_token_is_a_401_that_names_its_reason_and_reviews_nothing(
    client, seen, caplog, token, headers, reason
):
    with caplog.at_level("WARNING", logger="cowork.common.request_logging"):
        response = client.get(f"/_t/{token()}/index.html", headers=headers)

    assert response.status_code == 401
    assert [record.reason for record in events(caplog, "request_refused")] == [reason]
    assert seen == {}
    _assert_draft_headers(response)


@pytest.mark.parametrize("query", ["download=1", "download=0", "download"])
def test_download_is_refused_on_this_host(client, seen, query):
    response = client.get(f"/_t/{draft_token()}/index.html?{query}", headers=FETCH)

    assert response.status_code == 400
    assert seen == {}


@pytest.mark.parametrize(
    "path",
    ["/", "/index.html", "/api/v1/health/", "/api/v1/artifacts/", "/_t", "/_t/", "/_t/tok", "/x/_t/tok/index.html"],
)
def test_every_other_path_is_404(client, seen, path):
    response = client.get(path, headers=FETCH)

    assert response.status_code == 404
    _assert_draft_headers(response)


def test_only_get_and_head_are_served(client, seen):
    response = client.post(f"/_t/{draft_token()}/index.html", headers=FETCH)

    assert response.status_code == 405
    assert seen == {}


def test_private_entries_stay_private(client, seen):
    response = client.get(f"/_t/{draft_token()}/metadata.json", headers=FETCH)

    assert response.status_code == 404


async def _asgi_get(app, path: str) -> tuple[int, bytes]:
    """Drive the app with a raw path, as a server would pass it on unnormalized."""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "https",
        "path": path,
        "raw_path": path.encode("latin-1"),
        "query_string": b"",
        "root_path": "",
        "headers": [(b"host", DRAFT_HOST.encode())]
        + [(name.lower().encode(), value.encode()) for name, value in FETCH.items()],
        "client": ("203.0.113.9", 50000),
        "server": (DRAFT_HOST, 443),
    }
    messages = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        messages.append(message)

    await app(scope, receive, send)
    start = next(m for m in messages if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in messages if m["type"] == "http.response.body")
    return start["status"], body


@pytest.mark.parametrize(
    "rel, expected",
    [
        ("../secret.txt", 400),
        ("assets/../../secret.txt", 400),
        ("..\\secret.txt", 400),
        ("/etc/passwd", 400),
        # Encoded dots reach the app undecoded here: a name no file has.
        ("%2e%2e/secret.txt", 404),
        ("..%2fsecret.txt", 404),
        ("assets/%2e%2e/%2e%2e/secret.txt", 404),
    ],
)
async def test_paths_outside_the_artifact_are_refused(draft_env, seen, rel, expected):
    # make_artifact puts secret.txt exactly where "../secret.txt" leads.
    status, body = await _asgi_get(create_draft_app(), f"/_t/{draft_token()}/{rel}")

    assert status == expected
    assert b"outside the artifact" not in body


def test_nothing_is_served_while_draft_links_are_off(client, seen, monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()

    response = client.get(f"/_t/{draft_token()}/index.html", headers=FETCH)

    assert response.status_code == 404
    assert seen == {}


def test_the_refusal_log_names_the_reason_and_never_the_token(client, seen, caplog):
    token = draft_token(env="dev")

    with caplog.at_level("WARNING", logger="cowork.common.request_logging"):
        response = client.get(f"/_t/{token}/index.html", headers=FETCH)

    [record] = events(caplog, "request_refused")
    assert (record.reason, record.status_code, record.route) == ("draft_token_env", 401, DRAFT_ROUTE)
    line = make_formatter().format(record)
    assert (json.loads(line)["reason"], json.loads(line)["route"]) == ("draft_token_env", DRAFT_ROUTE)
    assert token not in line
    assert token not in " ".join(str(value) for value in vars(record).values())
    assert response.headers["x-request-id"]


def test_a_host_outside_the_draft_hosts_is_logged_as_such(client, seen, caplog):
    with caplog.at_level("WARNING", logger="cowork.common.request_logging"):
        response = client.get(
            f"/_t/{draft_token()}/index.html", headers={**FETCH, "Host": "evil.example"}
        )

    assert response.status_code == 404
    assert [record.reason for record in events(caplog, "request_refused")] == ["draft_host_unknown"]


def test_switched_off_draft_links_are_logged_as_such(client, seen, monkeypatch, caplog):
    # What the network check sees before the key is in the pod.
    monkeypatch.delenv("COWORK_DRAFT_LINK_KEYS")
    get_app_settings.cache_clear()

    with caplog.at_level("WARNING", logger="cowork.common.request_logging"):
        response = client.get(f"/_t/{draft_token()}/index.html", headers=FETCH)

    assert response.status_code == 404
    assert response.text == "Not Found"
    assert [record.reason for record in events(caplog, "request_refused")] == ["draft_links_disabled"]


def test_a_failure_is_logged_by_its_event_and_without_the_token(client, monkeypatch, caplog):
    token = draft_token()

    def broken(*_args):
        raise RuntimeError(f"broken while reading /_t/{token}/index.html")

    monkeypatch.setattr(draft_app_module, "review_artifact_and_read", reviewed_and_read(broken))
    with caplog.at_level("WARNING"):
        response = client.get(f"/_t/{token}/index.html", headers=FETCH)

    assert response.status_code == 500
    assert response.headers["x-request-id"]
    events = {getattr(record, "event", None): record for record in caplog.records}
    assert events["draft_host_failed"].name == "cowork.draft_host.app"
    assert events["request_failed"].reason == "internal_server_error"
    for event in ("draft_host_failed", "request_failed"):
        assert token not in make_formatter().format(events[event])


async def _get_on_this_loop(path: str) -> httpx.Response:
    """A draft request served on the test's own loop, where the test holds
    the file store and database slots (each loop has its own)."""
    transport = httpx.ASGITransport(app=create_draft_app())
    async with httpx.AsyncClient(transport=transport, base_url=f"https://{DRAFT_HOST}") as client:
        return await client.get(path, headers=FETCH)


def _assert_busy(response, caplog):
    assert response.status_code == 503
    assert response.headers["retry-after"] == "1"
    _assert_draft_headers(response)
    assert events(caplog, "draft_host_failed") == []
    [busy] = events(caplog, "draft_host_busy")
    assert busy.levelname == "WARNING"
    assert busy.exc_info is None


@pytest.mark.parametrize(
    "held, scope",
    [
        pytest.param("efs_share", TenantScope(org_mode=True, org_id=ORG, user_id=USER), id="own-share"),
        pytest.param("efs_slots", LOCAL_SCOPE, id="every-slot"),
    ],
)
async def test_a_busy_file_store_answers_503_with_retry_after(
    draft_env, seen, monkeypatch, caplog, held, scope
):
    # The draft host is its own app, so cowork.server's busy handlers never
    # see its refusals. The file read waits in the real run_efs.
    monkeypatch.setattr(db_session.settings.database, "pool_timeout", 1)

    async with holding(getattr(db_session.settings.storage, held), scope):
        with caplog.at_level("WARNING"):
            response = await _get_on_this_loop(f"/_t/{draft_token()}/index.html")

    _assert_busy(response, caplog)
    assert events(caplog, "draft_host_busy")[0].error_type == "FilesystemBusy"


async def test_a_busy_database_answers_503_with_retry_after(draft_env, monkeypatch, caplog):
    # The real lookup reads its plan in run_db first; SQLite has one unit slot.
    monkeypatch.setattr(db_session.settings.database, "pool_timeout", 1)

    async with units._slots(units._engine()):
        with caplog.at_level("WARNING"):
            response = await _get_on_this_loop(f"/_t/{draft_token()}/index.html")

    _assert_busy(response, caplog)
    assert events(caplog, "draft_host_busy")[0].error_type == "DatabaseBusy"


def test_a_path_outside_the_route_is_logged_without_a_route(client, seen, caplog):
    with caplog.at_level("WARNING", logger="cowork.common.request_logging"):
        client.get("/", headers=FETCH)

    [record] = events(caplog, "request_refused")
    assert (record.status_code, record.reason, record.route) == (404, "not_found", None)


def test_a_stall_line_names_a_draft_request_by_its_route_never_by_its_token(client, seen, monkeypatch):
    """The loop watchdog's stall line lists the requests in flight. A draft
    link's path carries its signed token, its organization and its artifact,
    so the line names the request by the route's template instead."""
    from cowork.common import request_logging

    summaries = []
    real_flag = draft_app_module.comment_layer_version

    def while_in_flight(request):
        summaries.append(request_logging.in_flight_summary())
        return real_flag(request)

    monkeypatch.setattr(draft_app_module, "comment_layer_version", while_in_flight)
    token = draft_token()

    response = client.get(f"/_t/{token}/index.html", headers=FETCH)

    assert response.status_code == 200
    [summary] = summaries
    assert f"GET {DRAFT_ROUTE} (" in summary
    for secret in (token, *token.split("."), ORG, ARTIFACT):
        assert secret not in summary


def test_a_missing_file_is_404(client, seen):
    response = client.get(f"/_t/{draft_token()}/assets/missing.js", headers=FETCH)

    assert response.status_code == 404
    _assert_draft_headers(response)


def test_a_fullstack_draft_serves_only_its_public_subtree(client, tmp_path, monkeypatch):
    calls: dict = {}
    source, folder, metadata = make_artifact(
        tmp_path,
        metadata={"type": "fullstack-app", "primary": "static/index.html"},
        files={"static/index.html": DOC, "backend.py": "SECRET = 1"},
    )
    monkeypatch.setattr(
        draft_app_module, "review_artifact_and_read", reviewed_and_read(fake_review(source, folder, metadata, calls))
    )
    token = draft_token()

    assert client.get(f"/_t/{token}/static/index.html", headers=FETCH).status_code == 200
    backend = client.get(f"/_t/{token}/backend.py", headers=FETCH)
    assert backend.status_code == 404
    assert "SECRET" not in backend.text


@pytest.mark.parametrize(
    "host, expected",
    [
        ("draft-staging.artifacts.test", "draft-staging.artifacts.test"),
        ("Draft-Staging.Artifacts.Test:443", "draft-staging.artifacts.test"),
        ("draft.mindshub.co.", "draft.mindshub.co"),
        ("[::1]:9011", "[::1]"),
        (None, ""),
    ],
)
def test_the_host_is_read_from_the_header_lower_cased_without_port(host, expected):
    headers = [] if host is None else [(b"host", host.encode("latin-1"))]

    assert request_host({"type": "http", "headers": headers, "path": "/"}) == expected


@pytest.mark.parametrize("host", ["cowork.staging.mindshub.ai", "draft-dev.artifacts.test", "evil.example"])
def test_a_host_other_than_the_draft_host_is_404(client, seen, host):
    # The draft Ingress pins Host. Anything else did not come through it, and
    # X-Forwarded-Host is never read in its place.
    response = client.get(
        f"/_t/{draft_token()}/index.html",
        headers={**FETCH, "Host": host, "X-Forwarded-Host": DRAFT_HOST},
    )

    assert response.status_code == 404
    assert seen == {}
    _assert_draft_headers(response)
