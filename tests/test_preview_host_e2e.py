from types import SimpleNamespace
from urllib.parse import urlsplit

import httpx
import pytest

from cowork.api.v1.endpoints import artifacts as artifacts_ep
from cowork.preview_host import listener as L
from cowork.preview_host.app import create_preview_app
from cowork.preview_host.capability import CapabilityKeys
from cowork.services import artifacts as artifacts_service

PORT = 41001
FETCH = {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "cors", "Sec-Fetch-Dest": "empty"}


async def test_a_minted_link_serves_its_page_and_nothing_else(monkeypatch, tmp_path):
    keys = CapabilityKeys(b"e" * 32)
    folder = tmp_path / ".anton" / "artifacts"
    folder.mkdir(parents=True)
    (folder / "page.html").write_text("<p>hello</p>", encoding="utf-8")
    (folder / "metadata.json").write_text("{}", encoding="utf-8")
    token = "e2e-token"
    artifacts_service._register_preview(token, folder, None)
    monkeypatch.setattr(
        L, "_current", SimpleNamespace(port=PORT, keys=keys, task=SimpleNamespace(done=lambda: False))
    )
    try:
        payload = {"kind": "static", "token": token, "entry": "page.html"}
        artifacts_ep._add_preview_url(payload, folder / "page.html", snapshot=None)
        parts = urlsplit(payload["previewUrl"])
        host = parts.netloc
        app = create_preview_app(keys, lambda: PORT)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=f"http://{host}") as c:
            page = await c.get(parts.path, headers=FETCH)
            sibling = await c.get(parts.path.rsplit("/", 1)[0] + "/metadata.json", headers=FETCH)
            other = await c.get(parts.path, headers={**FETCH, "Host": f"other{host}"})
    finally:
        artifacts_service._PREVIEW_MOUNTS.pop(token, None)
    assert page.status_code == 200 and "hello" in page.text
    assert sibling.status_code == 404
    assert other.status_code == 404
