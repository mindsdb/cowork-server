"""Library image projection, persistence and private signed uploads."""

from unittest.mock import MagicMock

import pytest

from cowork.factory import library_linear_images as images
from cowork.factory.library import LibraryError
from cowork.factory.library_files import PageImage
from cowork.factory.linear_contracts import LinearRefusal


ASSET = "https://uploads.linear.app/workspace/image"
PAGE = "findings/report.md"


def prepare(body):
    return images.prepare_images(db_uri="unused", owner_user_id="owner", page_id="page", page_path=PAGE, markdown=body)


def test_page_reader_bytes_freeze_at_preview_and_references_round_trip(monkeypatch):
    body = ("# Plan\n\nOne ![shot][fig] and ![again](../images/shot%20one.png).\n\n"
            "![remote](https://outside.example/never-fetch)\n\n"
            "[fig]: <../images/shot one.png> \"Library image\"\n\n"
            "`![example](https://keep.example)`\n")
    reader = MagicMock(return_value=PageImage(data=b"image-one", media_type="image/png"))
    monkeypatch.setattr(images, "read_page_image", reader)
    manifest = prepare(body)
    assert manifest.paths == ["images/shot one.png"]
    assert manifest.image_count == 1
    reader.assert_called_once_with(db_uri="unused", owner_user_id="owner", page_id="page", path="images/shot one.png")
    reader.return_value = PageImage(data=b"changed", media_type="image/png")
    assert prepare(body).digest != manifest.digest
    receipts = {}
    uploader = MagicMock(return_value=ASSET)
    sent = manifest.project(receipts=receipts, upload=uploader, remember=receipts.__setitem__)
    assert len(receipts) == 1
    assert sent.count(ASSET) == 2 and "never-fetch" not in sent and "remote\n" in sent
    assert "`![example](https://keep.example)`" in sent and "[fig]:" not in sent
    assert manifest.project(receipts=receipts, upload=uploader, remember=receipts.__setitem__) == sent
    uploader.assert_called_once_with(name="shot one.png", media_type="image/png", data=b"image-one")
    assert images.restore_images(markdown=sent, receipts=receipts, page_path=PAGE, base_markdown=body) == body
    edited = sent.replace("# Plan", "# Decision").replace("![again]", "![corrected]").replace(f"<{ASSET}>", ASSET)
    local = images.restore_images(markdown=edited, receipts=receipts, page_path=PAGE, base_markdown=body)
    assert local.startswith("# Decision\n")
    assert "![corrected](<../images/shot%20one.png>)" in local
    assert "https://outside.example/never-fetch" in local


def test_escaped_html_fences_and_shared_definitions(monkeypatch):
    monkeypatch.setattr(images, "read_page_image", lambda **_: pytest.fail("no local image"))
    body = ("before\n\n[link][a] ![label][a]\n\n[a]: https://outside.example/img\n\n"
            "```html\n<img src='x'>\n![a](https://stay.example)\n```\n")
    projected = prepare(body).project(receipts={}, upload=None, remember=None)
    assert "![label]" not in projected
    assert "label\n" in projected and "[link][a]" in projected and "[a]: https://outside.example/img" in projected
    assert "<img src='x'>" in projected and "![a](https://stay.example)" in projected


@pytest.mark.parametrize("body", [
    "![a](/absolute.png)", "![a](../../../out.png)", "![a](..%2Foutside.png)",
    "![a](data:image/png;base64,abcd)", "![a](file:///other.png)", "![a](//example.org/file.png)",
    "<picture><img src='https://outside.example/picture.png'></picture>",
    "inline <img SRC='https://outside.example/foo.png'>.",
])
def test_unsupported_images_refuse_without_reads(monkeypatch, body):
    monkeypatch.setattr(images, "read_page_image", lambda **_: pytest.fail("outside path read"))
    with pytest.raises(LinearRefusal, match="unsupported_image"):
        prepare(body)


def test_missing_image_fails_before_upload(monkeypatch):
    def read(**args):
        if args["path"] == "images/missing.png":
            raise LibraryError("not_found")
        return PageImage(media_type="image/png", data=b"ok")
    monkeypatch.setattr(images, "read_page_image", read)
    with pytest.raises(LinearRefusal, match="image_unavailable"):
        prepare("![a](../images/ok.png) and ![b](../images/missing.png)")


def test_repeated_quoted_images_and_remote_insert_in_table(monkeypatch):
    monkeypatch.setattr(images, "read_page_image", lambda **_: PageImage(data=b"x", media_type="image/png"))
    page = "> ![logo](../images/a.png)\n> ![logo](../images/a.png)\n\n| x | y |\n| - | - |\n| ![L][l] | ![L][l] |\n\n[l]: ../images/a.png\n"
    receipts = {}
    sent = prepare(page).project(receipts=receipts, upload=lambda **_: ASSET, remember=receipts.__setitem__)
    assert sent.count(ASSET) == 4 and len(receipts) == 1
    added = "![Whiteboard](https://uploads.linear.app/workspace/whiteboard)"
    restored = images.restore_images(markdown=sent + added, receipts=receipts, page_path=PAGE, base_markdown=page)
    assert "https://uploads.linear.app/workspace/whiteboard" in restored
    again = prepare(restored).project(receipts=receipts, upload=lambda **_: pytest.fail("duplicate"), remember=receipts.__setitem__)
    assert "![Whiteboard](<https://uploads.linear.app/workspace/whiteboard>)" in again


def test_a_failed_second_upload_reuses_first_receipt(monkeypatch):
    reader = lambda **x: PageImage(data=x["path"].encode(), media_type="image/png")
    monkeypatch.setattr(images, "read_page_image", reader)
    body = "![a](../images/a.png) ![b](../images/b.png)"
    uploader = MagicMock(side_effect=[ASSET, LinearRefusal("image_upload_failed"), ASSET + "b"])
    receipts = {}
    with pytest.raises(LinearRefusal):
        prepare(body).project(receipts=receipts, upload=uploader, remember=receipts.__setitem__)
    assert len(receipts) == 1
    prepare(body).project(receipts=receipts, upload=uploader, remember=receipts.__setitem__)
    assert [args.kwargs["name"] for args in uploader.call_args_list] == ["a.png", "b.png", "b.png"]


@pytest.mark.parametrize("status,valid", [(200, True), (301, False), (403, False)])
def test_signed_put_uses_only_storage_headers_and_never_follows_redirects(monkeypatch, status, valid):
    parent = MagicMock()
    parent._mutate.return_value = {"uploadFile": {
        "uploadUrl": "https://storage.example/upload?capability=private",
        "assetUrl": ASSET, "headers": [{"key": "x-signed", "value": "required"}],
    }}
    connect = MagicMock()
    connect.return_value.getresponse.return_value.__enter__.return_value.status = status
    monkeypatch.setattr(images, "HTTPSConnection", connect)
    args = dict(provider=parent, name="x.png", media_type="image/png", data=b"PNG")
    if valid:
        assert images.upload_image(**args) == ASSET
    else:
        with pytest.raises(LinearRefusal, match="^image_upload_failed$"):
            images.upload_image(**args)
    graph = parent._mutate.call_args
    assert "fileUpload" in graph.args[0] and "makePublic" not in graph.args[0]
    assert graph.kwargs == {"type": "image/png", "name": "x.png", "size": 3}
    connect.assert_called_once_with("storage.example", port=None, timeout=30)
    connect.return_value.request.assert_called_once_with("PUT", "/upload?capability=private", body=b"PNG",
            headers={"Content-Type":"image/png", "Cache-Control":"public, max-age=31536000", "x-signed":"required"})
    connect.return_value.close.assert_called_once()


def test_external_caption_survives_neighboring_text_change_but_not_remote_rewrite():
    body = "Old prefix, ![a caption](https://example.invalid/asset.png), suffix."
    sent = prepare(body).project(receipts={}, upload=None, remember=None)
    restored = images.restore_images(markdown=sent.replace("Old", "New"), receipts={}, page_path=PAGE, base_markdown=body)
    assert restored == "New prefix, ![a caption](<https://example.invalid/asset.png>), suffix."
    changed = sent.replace("a caption", "revised")
    assert images.restore_images(markdown=changed, receipts={}, page_path=PAGE, base_markdown=body) == changed


def test_projection_uses_library_image_reader_and_paste_path(factory_home, write_report):
    from cowork.factory.library_files import store_pasted_image

    page = write_report()
    png = b"\x89PNG\r\n\x1a\n" + bytes(120)
    pasted = store_pasted_image(db_uri=factory_home.db_uri, owner_user_id="owner", page_id=page.page_id, data=png)
    root = factory_home.home / "library" / "alpha"
    (root / "diagrams").mkdir()
    (root / "diagrams" / "Diagram One.png").write_bytes(png + b"diagram")
    (root / "diagrams" / "Unselected.png").write_bytes(png + b"sibling")
    markdown = f"![pasted]({pasted.link})\n\n![design](<../diagrams/Diagram One.png>)\n"
    upload = MagicMock(side_effect=[ASSET, ASSET+"2"])
    receipts = {}
    with images.prepare_images(db_uri=factory_home.db_uri, owner_user_id="owner", page_id=page.page_id,
                               page_path=PAGE, markdown=markdown) as manifest:
        assert manifest.paths == [pasted.path, "diagrams/Diagram One.png"]
        manifest.project(receipts=receipts, upload=upload, remember=receipts.__setitem__)
    assert [args.kwargs["data"] for args in upload.call_args_list] == [png, png+b"diagram"]


def test_table_with_escaped_pipe_preserves_ordinary_text_and_returns_image_projection(monkeypatch):
    monkeypatch.setattr(images, "read_page_image", lambda **_: PageImage(data=b"x", media_type="image/png"))
    body = "| Image | Other |\n| - | - |\n| a \\| ![small \\| large](../images/a.png) | plain |\n"
    sent = prepare(body).project(receipts={}, upload=lambda **_: ASSET, remember=lambda *_: None)
    assert sent == body.replace("../images/a.png", f"<{ASSET}>")


def test_commonmark_unicode_line_separator_is_not_an_extra_block_line(monkeypatch):
    monkeypatch.setattr(images, "read_page_image", lambda **_: PageImage(data=b"x", media_type="image/png"))
    body = "left\u2028right\r\n\r\n![x](../images/photo.png)\r\n"
    sent = prepare(body).project(receipts={}, upload=lambda **_: ASSET, remember=lambda *_: None)
    assert sent == body.replace("../images/photo.png", f"<{ASSET}>")


def test_a_remote_relative_path_cannot_read_a_new_local_image_on_a_later_save(monkeypatch):
    body = "![shot](../images/shot.png)"
    receipts = {"digest:images/shot.png": ASSET}
    remote = f"![shot]({ASSET})\n\nAdded on Linear: ![board](../images/elsewhere.png)"
    local = images.restore_images(markdown=remote, receipts=receipts, page_path=PAGE, base_markdown=body)
    assert local.endswith("Added on Linear: board")
    captured = []

    def read(**args):
        captured.append(args["path"])
        return PageImage(data=b"x", media_type="image/png")

    monkeypatch.setattr(images, "read_page_image", read)
    with prepare(local + "\nEdited locally.") as manifest:
        assert captured == manifest.paths == ["images/shot.png"]


def test_removing_an_empty_external_caption_cannot_turn_an_ordinary_link_into_a_fetched_image():
    with pytest.raises(LinearRefusal, match="unsupported_image"):
        prepare("!![](https://outside.example/a.png)[link](https://other.example/image.png)")
