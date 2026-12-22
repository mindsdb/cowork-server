"""The artifact preview's image proxy (ENG-5493): https only, public
addresses only, a few vetted redirects, and only bytes that are an image."""

from __future__ import annotations

import socket

import httpx
import pytest

from cowork.services import image_proxy
from cowork.services.connectors import egress
from cowork.services.image_proxy import ImageProxyError, fetch_image, sniff_image_type

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


def _resolver(*addresses):
    def resolver(host, port, type=None):
        return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", (a, 443)) for a in addresses]

    return resolver


@pytest.fixture(autouse=True)
def _fresh_cache():
    image_proxy._cache.clear()
    yield
    image_proxy._cache.clear()


@pytest.fixture
def web(monkeypatch):
    def use(handler, *, address="93.184.216.34"):
        seen = []

        def record(request):
            seen.append(request)
            return handler(request)

        monkeypatch.setattr(egress, "_RESOLVER", _resolver(address))
        monkeypatch.setattr(egress, "_TRANSPORT", httpx.MockTransport(record))
        return seen

    return use


async def test_an_image_comes_back_with_the_type_its_bytes_say(web):
    seen = web(lambda r: httpx.Response(200, stream=httpx.ByteStream(PNG), headers={"content-type": "text/html"}))
    image = await fetch_image("https://example.com/logo.png")
    assert image.media_type == "image/png" and image.body == PNG
    assert seen[0].headers["host"] == "example.com"


async def test_a_second_ask_is_served_from_the_cache(web):
    seen = web(lambda r: httpx.Response(200, stream=httpx.ByteStream(PNG)))
    await fetch_image("https://example.com/logo.png")
    await fetch_image("https://example.com/logo.png")
    assert len(seen) == 1


async def test_a_redirect_is_followed_and_vetted(web):
    def handler(request):
        if request.url.path == "/old.png":
            return httpx.Response(302, stream=httpx.ByteStream(b""), headers={"location": "/new.png"})
        return httpx.Response(200, stream=httpx.ByteStream(PNG))

    seen = web(handler)
    image = await fetch_image("https://example.com/old.png")
    assert image.media_type == "image/png"
    assert [r.url.path for r in seen] == ["/old.png", "/new.png"]


async def test_a_redirect_to_plain_http_is_refused(web):
    web(lambda r: httpx.Response(301, stream=httpx.ByteStream(b""), headers={"location": "http://example.com/x.png"}))
    with pytest.raises(ImageProxyError) as err:
        await fetch_image("https://example.com/x.png")
    assert err.value.status_code == 403


async def test_endless_redirects_stop(web):
    web(lambda r: httpx.Response(302, stream=httpx.ByteStream(b""), headers={"location": "/again"}))
    with pytest.raises(ImageProxyError) as err:
        await fetch_image("https://example.com/again")
    assert err.value.status_code == 502


@pytest.mark.parametrize("address", ["127.0.0.1", "10.0.0.5", "169.254.169.254", "192.168.1.1"])
async def test_a_private_address_is_never_dialed(web, address):
    seen = web(lambda r: httpx.Response(200, stream=httpx.ByteStream(PNG)), address=address)
    with pytest.raises(ImageProxyError) as err:
        await fetch_image("https://internal.example.com/x.png")
    assert err.value.status_code == 403 and seen == []


@pytest.mark.parametrize("url", ["http://example.com/x.png", "file:///etc/passwd", "https://u:p@example.com/x.png", ""])
async def test_only_plain_https_addresses_are_taken(url):
    with pytest.raises(ImageProxyError) as err:
        await fetch_image(url)
    assert err.value.status_code == 400


async def test_a_page_is_not_passed_off_as_an_image(web):
    web(lambda r: httpx.Response(200, stream=httpx.ByteStream(b"<html><body>hi</body></html>"), headers={"content-type": "image/png"}))
    with pytest.raises(ImageProxyError) as err:
        await fetch_image("https://example.com/x.png")
    assert err.value.status_code == 415


async def test_a_huge_image_is_refused(web, monkeypatch):
    monkeypatch.setattr(image_proxy, "MAX_IMAGE_BYTES", 16)
    web(lambda r: httpx.Response(200, stream=httpx.ByteStream(PNG)))
    with pytest.raises(ImageProxyError) as err:
        await fetch_image("https://example.com/big.png")
    assert err.value.status_code == 413


def test_sniffing_knows_the_usual_formats():
    assert sniff_image_type(b"\xff\xd8\xff\xe0rest") == "image/jpeg"
    assert sniff_image_type(b"GIF89a....") == "image/gif"
    assert sniff_image_type(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == "image/webp"
    assert sniff_image_type(b"\x00\x00\x00\x1cftypavif") == "image/avif"
    assert sniff_image_type(b'\xef\xbb\xbf<?xml version="1.0"?><svg xmlns="x"/>'.decode("utf-8").encode()) == "image/svg+xml"
    assert sniff_image_type(b"  <svg viewBox='0 0 1 1'/>") == "image/svg+xml"
    assert sniff_image_type(b"%PDF-1.7") is None


def _client() -> httpx.AsyncClient:
    from cowork.server import create_app

    transport = httpx.ASGITransport(app=create_app(), raise_app_exceptions=False)
    return httpx.AsyncClient(transport=transport, base_url="http://testserver")


async def test_the_route_answers_the_bytes_with_a_locked_down_type(web, monkeypatch):
    async def fake(url):
        return image_proxy.ProxiedImage(media_type="image/svg+xml", body=b"<svg/>")

    from cowork.api.v1.endpoints import asset_images

    monkeypatch.setattr(asset_images, "fetch_image", fake)
    async with _client() as client:
        answer = await client.get("/api/v1/assets/image", params={"url": "https://example.com/logo.svg"})
    assert answer.status_code == 200
    assert answer.headers["content-type"].startswith("image/svg+xml")
    assert "sandbox" in answer.headers["content-security-policy"]
    assert answer.headers["x-content-type-options"] == "nosniff"


async def test_the_route_answers_a_refusal_as_json():
    async with _client() as client:
        answer = await client.get("/api/v1/assets/image", params={"url": "http://example.com/x.png"})
    assert answer.status_code == 400
    assert "https" in answer.json()["detail"]
