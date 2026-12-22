import httpx
import pytest
from starlette.responses import HTMLResponse, PlainTextResponse, Response

from cowork.api.v1.artifact_preview import HTML_SANDBOX_CSP
from cowork.preview_host import app as preview_app_module
from cowork.preview_host.app import create_preview_app
from cowork.preview_host.capability import CapabilityKeys

from draft_host_support import events

PORT = 41000
KEYS = CapabilityKeys(b"k" * 32)
LABEL, TOKEN = KEYS.issue("draft", {"proj": "local", "art": "a" * 32})
FETCH = {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "cors", "Sec-Fetch-Dest": "empty"}


def client():
    app = create_preview_app(KEYS, lambda: PORT)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=f"http://{LABEL}.localhost:{PORT}")


def serving(monkeypatch, response: Response):
    async def fake_read(cap, token, rel_path, request):
        return response

    monkeypatch.setattr(preview_app_module, "read_source", fake_read)


async def test_serves_and_stamps_headers(monkeypatch):
    serving(monkeypatch, PlainTextResponse("ok", headers={"Set-Cookie": "a=b", "Service-Worker-Allowed": "/"}))
    async with client() as c:
        r = await c.get(f"/_t/{TOKEN}/data.txt", headers=FETCH)
    assert r.status_code == 200 and r.text == "ok"
    assert r.headers["content-security-policy"] == "sandbox"
    assert r.headers["cache-control"] == "private, no-store"
    assert r.headers["referrer-policy"] == "no-referrer"
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["access-control-allow-origin"] == "*"
    assert "set-cookie" not in r.headers and "service-worker-allowed" not in r.headers


async def test_pages_get_the_script_sandbox(monkeypatch):
    serving(monkeypatch, Response(b"x", media_type="text/html; charset=utf-8"))
    async with client() as c:
        r = await c.get(f"/_t/{TOKEN}/index.html", headers=FETCH)
    assert r.headers["content-security-policy"] == HTML_SANDBOX_CSP


async def test_pdfs_get_no_csp_but_the_other_headers(monkeypatch):
    serving(monkeypatch, Response(b"x", media_type="application/pdf"))
    async with client() as c:
        r = await c.get(f"/_t/{TOKEN}/a.pdf", headers=FETCH)
    assert "content-security-policy" not in r.headers
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["cache-control"] == "private, no-store"


async def test_revision_files_get_the_strict_sandbox(monkeypatch):
    rev_label, rev_token = KEYS.issue("revision", {"proj": "local", "art": "a" * 32, "rev": "r1"})
    serving(monkeypatch, Response(b"x", media_type="text/html"))
    async with client() as c:
        r = await c.get(
            f"/_t/{rev_token}/index.html", headers={**FETCH, "Host": f"{rev_label}.localhost:{PORT}"}
        )
    assert r.status_code == 200
    assert r.headers["content-security-policy"] == "sandbox"


async def test_head_gets_the_headers_too(monkeypatch):
    serving(monkeypatch, HTMLResponse("<p>x</p>"))
    async with client() as c:
        r = await c.head(f"/_t/{TOKEN}/index.html", headers=FETCH)
    assert r.status_code == 200
    assert r.headers["content-security-policy"] == HTML_SANDBOX_CSP


async def test_a_response_without_content_type_gets_the_strict_sandbox(monkeypatch):
    serving(monkeypatch, Response(status_code=204))
    async with client() as c:
        r = await c.get(f"/_t/{TOKEN}/empty", headers=FETCH)
    assert "content-type" not in r.headers
    assert r.headers["content-security-policy"] == "sandbox"


async def test_refuses_another_label(monkeypatch):
    serving(monkeypatch, PlainTextResponse("ok"))
    other_label, _ = KEYS.issue("draft", {"proj": "local", "art": "b" * 32})
    async with client() as c:
        r = await c.get(f"/_t/{TOKEN}/index.html", headers={**FETCH, "Host": f"{other_label}.localhost:{PORT}"})
    assert r.status_code == 404


@pytest.mark.parametrize("host", [f"{LABEL}.localhost:{PORT + 1}", f"127.0.0.1:{PORT}", f"{LABEL}.localhost.:{PORT}"])
async def test_refuses_another_host(monkeypatch, host):
    serving(monkeypatch, PlainTextResponse("ok"))
    async with client() as c:
        r = await c.get(f"/_t/{TOKEN}/index.html", headers={**FETCH, "Host": host})
    assert r.status_code == 404


async def test_needs_fetch_metadata(monkeypatch):
    serving(monkeypatch, PlainTextResponse("ok"))
    async with client() as c:
        r = await c.get(f"/_t/{TOKEN}/index.html")
    assert r.status_code == 401


async def test_refuses_download(monkeypatch):
    serving(monkeypatch, PlainTextResponse("ok"))
    async with client() as c:
        r = await c.get(f"/_t/{TOKEN}/index.html?download=1", headers=FETCH)
    assert r.status_code == 400


@pytest.mark.parametrize("token", ["v1.x.y", "v1.%C3%A9.x"])
async def test_a_bad_token_on_navigation_shows_the_expired_page(monkeypatch, token):
    serving(monkeypatch, PlainTextResponse("ok"))
    async with client() as c:
        r = await c.get(f"/_t/{token}/index.html", headers={**FETCH, "Sec-Fetch-Mode": "navigate"})
    assert r.status_code == 401 and "expired" in r.text
    assert r.headers["content-security-policy"] == HTML_SANDBOX_CSP


async def test_csp_on_a_404(monkeypatch):
    serving(monkeypatch, PlainTextResponse("ok"))
    async with client() as c:
        r = await c.get("/nothing", headers=FETCH)
    assert r.status_code == 404
    assert r.headers["content-security-policy"] == "sandbox"


async def test_a_foreign_host_is_logged_as_such_and_never_with_the_token(monkeypatch, caplog):
    serving(monkeypatch, PlainTextResponse("ok"))
    async with client() as c:
        with caplog.at_level("WARNING", logger="cowork.common.request_logging"):
            r = await c.get(f"/_t/{TOKEN}/index.html", headers={**FETCH, "Host": f"127.0.0.1:{PORT}"})
    assert r.status_code == 404
    [record] = events(caplog, "request_refused")
    assert record.reason == "preview_host_mismatch"
    assert TOKEN not in " ".join(str(value) for value in vars(record).values())
