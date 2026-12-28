"""view_artifact (ENG-5493): the agent sees its artifact as the preview shows it."""

from __future__ import annotations

import base64
from types import SimpleNamespace

import pytest

from anton.core.artifacts import render_check
from anton.core.tools import tool_handlers

from cowork.harnesses.anton_harness import view_tools
from cowork.services import image_proxy

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8


class _Store:
    def __init__(self, folder, primary="index.html"):
        self.folder = folder
        self.primary = primary

    def read_metadata(self, slug):
        return SimpleNamespace(slug=slug, primary=self.primary) if slug == "deck" else None

    def folder_for(self, slug):
        return self.folder


@pytest.fixture
def page(tmp_path, monkeypatch):
    folder = tmp_path / "deck"
    folder.mkdir()
    index = folder / "index.html"
    index.write_text('<html><body><img src="https://example.com/logo.png"><h1>Q4</h1></body></html>')
    monkeypatch.setattr(tool_handlers, "resolve_artifact_store", lambda session: _Store(folder))
    monkeypatch.setattr(tool_handlers, "render_screenshots_refused", lambda session: False)
    monkeypatch.setenv(render_check.RENDER_CHECK_ENV_VAR, "http://render.test")
    return index


async def test_online_images_are_embedded_before_rendering(monkeypatch):
    async def fake(url):
        if url.endswith("logo.png"):
            return image_proxy.ProxiedImage(media_type="image/png", body=PNG)
        raise image_proxy.ImageProxyError(415, "not an image")

    monkeypatch.setattr(image_proxy, "fetch_image", fake)
    html = (
        '<img src="https://example.com/logo.png"><a href="https://example.com/page">x</a>'
        '<div style="background:url(https://example.com/logo.png)"></div>'
    )
    out = await view_tools.embed_online_images(html)
    uri = "data:image/png;base64," + base64.b64encode(PNG).decode()
    assert f'src="{uri}"' in out
    assert f'url("{uri}")' in out
    # A link that isn't an image stays as written.
    assert 'href="https://example.com/page"' in out


async def test_without_a_render_service_it_says_so(page, monkeypatch):
    monkeypatch.delenv(render_check.RENDER_CHECK_ENV_VAR, raising=False)
    out = await view_tools.run_view_artifact(SimpleNamespace(), {"slug": "deck"})
    assert out.ok is True and "isn't available" in out.content


async def test_it_returns_the_screenshot_and_what_the_check_found(page, monkeypatch):
    sent = {}

    async def fake_fetch(url):
        return image_proxy.ProxiedImage(media_type="image/png", body=PNG)

    def fake_check(html, *, screenshot=True, **_):
        sent["html"], sent["screenshot"] = html, screenshot
        return render_check.RenderCheckResult(
            status="failed",
            findings=[render_check.RenderFinding(kind="overflow", viewport="desktop", detail="title cut off")],
            screenshot=render_check.RenderScreenshot(media_type="image/png", data=base64.b64encode(PNG).decode()),
        )

    monkeypatch.setattr(image_proxy, "fetch_image", fake_fetch)
    monkeypatch.setattr(render_check, "check_html", fake_check)
    monkeypatch.setattr(render_check, "read_page_bytes", lambda path, cell_sandbox: path.read_bytes())
    out = await view_tools.run_view_artifact(SimpleNamespace(), {"slug": "deck"})
    assert out.ok is True
    text, caption, image = out.content
    assert '"status": "failed"' in text["text"] and "title cut off" in text["text"]
    assert caption["text"].startswith(render_check.SCREENSHOT_CAPTION)
    assert image["type"] == "image"
    assert "data:image/png;base64," in sent["html"] and sent["screenshot"] is True


async def test_an_unknown_artifact_is_an_error(page):
    out = await view_tools.run_view_artifact(SimpleNamespace(), {"slug": "nope"})
    assert out.ok is False


def test_the_tool_tells_the_agent_online_images_are_fine():
    tool = view_tools.build_view_tool()
    assert tool.name == "view_artifact"
    assert "https" in tool.prompt and "overrides" in tool.prompt


def test_the_tool_says_images_go_in_through_generate_artifact():
    prompt = view_tools.build_view_tool().prompt
    # A page is one file: images go in through generate_artifact, also for an
    # artifact that exists, never by relative path or edit_artifact.
    assert "ONE self-contained file" in prompt
    assert "ALREADY EXISTS, add the user's attached images with add_images_to_artifact" in prompt
    assert "re-upload" in prompt
    assert 'src="assets/' not in prompt

def test_an_asset_saved_in_the_artifacts_folder_is_one_the_page_builder_takes(tmp_path):
    # Where the prompt says to save it: inside the artifacts root anton owns.
    from anton.core.tools.generate_artifact.attachments import resolve_attachments

    project = tmp_path / "project"
    artifacts = project / ".anton" / "artifacts"
    logo = artifacts / "q4-deck" / "assets" / "logo.png"
    logo.parent.mkdir(parents=True)
    logo.write_bytes(PNG)
    kept, dropped = resolve_attachments([str(logo)], workspace=project, owned_roots=(artifacts,))
    assert [a.name for a in kept] == ["logo.png"] and dropped == []
    # What the agent did before: a temp folder outside the project is refused.
    stray = tmp_path / "tmp" / "logo.png"
    stray.parent.mkdir()
    stray.write_bytes(PNG)
    kept, dropped = resolve_attachments([str(stray)], workspace=project, owned_roots=(artifacts,))
    assert kept == [] and dropped
