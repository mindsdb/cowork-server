"""add_images_to_artifact (ENG-5493): attached images reach an existing
artifact through anton's own generate_artifact, so "add a slide with the
screenshots" never ends in "please re-upload them"."""

from __future__ import annotations

from types import SimpleNamespace

from anton.core.tools import tool_handlers

from cowork.harnesses.anton_harness import images_tool
from cowork.harnesses.anton_harness.images_tool import AttachedImages, generate_input


def _images(tmp_path):
    images = AttachedImages()
    rows = []
    for fid, name in (("f1", "image-aaaa1111.webp"), ("f2", "image-bbbb2222.png")):
        path = tmp_path / fid / name
        path.parent.mkdir(parents=True)
        path.write_bytes(b"x")
        rows.append(SimpleNamespace(file_id=fid, usable_path=str(path), filename="image.png"))
    rows.append(SimpleNamespace(file_id="f3", usable_path=str(tmp_path / "notes.pdf"), filename="notes.pdf"))
    images.fill(rows)
    return images


def test_the_call_becomes_generate_artifact_on_the_existing_slug_with_the_images(tmp_path):
    images = _images(tmp_path)
    built = generate_input(
        {"slug": "deck", "request": "add a Reference slide with [image 2]", "user_language": "English", "file_ids": ["f2"]},
        images,
    )
    assert built["slug"] == "deck"
    assert built["attachments"] == [images.by_id["f2"][0]]
    assert built["user_request"] == "add a Reference slide with [image 2]"
    assert "`image-bbbb2222.png`" in built["agent_understanding"]


def test_all_images_takes_every_image_and_no_other_file(tmp_path):
    images = _images(tmp_path)
    built = generate_input({"slug": "deck", "request": "r", "user_language": "en", "all_images": True}, images)
    assert sorted(p.split("/")[-1] for p in built["attachments"]) == ["image-aaaa1111.webp", "image-bbbb2222.png"]


def test_only_this_conversations_images_can_be_given(tmp_path):
    images = _images(tmp_path)
    out = generate_input({"slug": "deck", "request": "r", "user_language": "en", "file_ids": ["/etc/passwd"]}, images)
    assert isinstance(out, str) and "not an image attached" in out
    assert isinstance(generate_input({"slug": "deck", "request": "r", "user_language": "en", "file_ids": ["f3"]}, images), str)
    assert isinstance(generate_input({"slug": "deck", "request": "r", "user_language": "en"}, images), str)
    assert isinstance(generate_input({"slug": "deck", "request": "r", "all_images": True}, AttachedImages()), str)


async def test_the_tool_runs_antons_generate_artifact_and_passes_its_stream_through(tmp_path, monkeypatch):
    images = _images(tmp_path)
    seen = {}

    async def fake_generate(session, tc_input):
        seen.update(tc_input)
        yield "progress"
        yield "generated"

    monkeypatch.setattr(tool_handlers, "handle_generate_artifact", fake_generate)
    tool = images_tool.build_images_tool(images)
    assert tool.name == "add_images_to_artifact"
    out = [item async for item in tool.handler(SimpleNamespace(), {
        "slug": "deck", "request": "add them", "user_language": "English", "all_images": True,
    })]
    assert out == ["progress", "generated"]
    assert seen["slug"] == "deck" and len(seen["attachments"]) == 2


def test_the_tool_says_never_edit_artifact_or_a_reupload():
    tool = images_tool.build_images_tool(AttachedImages())
    assert "never edit_artifact" in tool.description
    assert "re-upload" in tool.prompt
