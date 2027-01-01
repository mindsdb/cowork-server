"""Library image projection, persistence and private signed uploads."""

from unittest.mock import MagicMock

import httpx
import pytest

from cowork.coding.integrations import DeveloperIntegrationService
from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory import library_linear_images as images
from cowork.factory.library import LibraryError
from cowork.factory.library_files import PageImage
from cowork.factory.library_linear_markdown import ImageRefusal, inline_references, parse_page
from cowork.factory.linear_contracts import LinearRefusal
from cowork.factory.linear_library_provider import LibraryDocumentProvider


ASSET = "https://uploads.linear.app/workspace/image"
PAGE = "findings/report.md"


def prepare(body, **options):
    return images.prepare_images(db_uri="unused", owner_user_id="owner", page_id="page", page_path=PAGE, markdown=body, **options)


def restore(markdown, base, *, receipts=None, sent=None):
    return images.restore_images(markdown=markdown, receipts=receipts or {}, page_path=PAGE, base_markdown=base, sent=sent)


@pytest.fixture
def library_images(monkeypatch):
    """Every image path of the page holds its own bytes, except those the test takes out."""
    gone = set()

    def read(*, path, **_):
        if path in gone:
            raise LibraryError("not_found")
        return PageImage(data=path.encode(), media_type="image/png")

    monkeypatch.setattr(images, "read_page_image", read)
    return gone


@pytest.fixture
def linear(monkeypatch):
    """A real provider that answers from `graph`, so an upload goes through the provider's own mutation call."""
    monkeypatch.setattr("cowork.factory.linear_provider.DeveloperIntegrationService", MagicMock())
    provider = LibraryDocumentProvider(project=None, team="ENG", connection="tracker", sources=[])
    graph = MagicMock()
    monkeypatch.setattr(provider, "_graphql", graph)
    yield provider, graph
    provider.integrations.close()


def test_page_reader_bytes_freeze_at_preview_and_references_round_trip(monkeypatch):
    body = ("# Plan\n\nOne ![shot][fig] and ![again](../images/shot%20one.png).\n\n"
            "![remote](https://outside.example/never-fetch)\n\n"
            "[fig]: <../images/shot one.png> \"Library image\"\n\n"
            "`![example](https://keep.example)`\n")
    reader = MagicMock(return_value=PageImage(data=b"image-one", media_type="image/png"))
    monkeypatch.setattr(images, "read_page_image", reader)
    manifest = prepare(body)
    assert manifest.paths == ["images/shot one.png"]
    reader.assert_called_once_with(db_uri="unused", owner_user_id="owner", page_id="page", path="images/shot one.png")
    reader.return_value = PageImage(data=b"changed", media_type="image/png")
    assert prepare(body).digest != manifest.digest
    receipts = {}
    uploader = MagicMock(return_value=ASSET)
    sent = manifest.project(receipts=receipts, upload=uploader, remember=receipts.__setitem__).body
    assert len(receipts) == 1
    assert sent.count(ASSET) == 2 and "\n[remote](<https://outside.example/never-fetch>)\n" in sent
    assert "`![example](https://keep.example)`" in sent and "[fig]:" not in sent
    assert manifest.project(receipts=receipts, upload=uploader, remember=receipts.__setitem__).body == sent
    uploader.assert_called_once_with(path="images/shot one.png", media_type="image/png", data=b"image-one")
    assert restore(sent, body, receipts=receipts).text == body.replace("![shot][fig]", '![shot](<../images/shot%20one.png> "Library image")').replace(
        "(../images/shot%20one.png)", "(<../images/shot%20one.png>)").replace('[fig]: <../images/shot one.png> "Library image"\n\n', "\n")
    edited = sent.replace("# Plan", "# Decision").replace("![again]", "![corrected]").replace(f"<{ASSET}>", ASSET)
    local = restore(edited, body, receipts=receipts).text
    assert local.startswith("# Decision\n")
    assert "![corrected](<../images/shot%20one.png>)" in local
    assert "![remote](https://outside.example/never-fetch)" in local


def test_escaped_html_fences_and_shared_definitions(monkeypatch):
    monkeypatch.setattr(images, "read_page_image", lambda **_: pytest.fail("no local image"))
    body = ("before\n\n[link][a] ![label][a]\n\n[a]: https://outside.example/img\n\n"
            "```html\n<img src='x'>\n![a](https://stay.example)\n```\n")
    projected = prepare(body).project(receipts={}, upload=None, remember=None).body
    assert "![label]" not in projected
    assert "[label](<https://outside.example/img>)\n" in projected and "[link][a]" in projected and "[a]: https://outside.example/img" in projected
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
    sent = prepare(page).project(receipts=receipts, upload=lambda **_: ASSET, remember=receipts.__setitem__).body
    assert sent.count(ASSET) == 4 and len(receipts) == 1
    added = "![Whiteboard](https://uploads.linear.app/workspace/whiteboard)"
    restored = restore(sent + added, page, receipts=receipts).text
    assert "https://uploads.linear.app/workspace/whiteboard" in restored
    again = prepare(restored).project(receipts=receipts, upload=lambda **_: pytest.fail("duplicate"), remember=receipts.__setitem__).body
    assert "![Whiteboard](<https://uploads.linear.app/workspace/whiteboard>)" in again


def test_a_failed_second_upload_reuses_first_receipt(monkeypatch):
    reader = lambda **x: PageImage(data=x["path"].encode(), media_type="image/png")
    monkeypatch.setattr(images, "read_page_image", reader)
    body = "![a](../images/a.png) ![b](../images/b.png)"
    uploader = MagicMock(side_effect=[ASSET, ImageRefusal("image_upload_failed", image="images/b.png"), ASSET + "b"])
    receipts = {}
    with pytest.raises(LinearRefusal):
        prepare(body).project(receipts=receipts, upload=uploader, remember=receipts.__setitem__)
    assert len(receipts) == 1
    prepare(body).project(receipts=receipts, upload=uploader, remember=receipts.__setitem__)
    assert [args.kwargs["path"] for args in uploader.call_args_list] == ["images/a.png", "images/b.png", "images/b.png"]


@pytest.mark.parametrize("status,valid", [(200, True), (301, False), (403, False)])
def test_signed_put_uses_only_storage_headers_and_never_follows_redirects(monkeypatch, linear, status, valid):
    provider, graph = linear
    graph.return_value = {"fileUpload": {"success": True, "uploadFile": {
        "uploadUrl": "https://storage.example/upload?capability=private",
        "assetUrl": ASSET, "headers": [{"key": "x-signed", "value": "required"}],
    }}}
    puts, client = [], httpx.Client

    def store(request):
        puts.append(request)
        return httpx.Response(status, headers={"location": "https://elsewhere.example/"})

    monkeypatch.setattr(images.httpx, "Client", lambda **options: client(transport=httpx.MockTransport(store), **options))
    args = dict(provider=provider, path="images/x.png", media_type="image/png", data=b"PNG")
    if valid:
        assert images.upload_image(**args) == ASSET
    else:
        with pytest.raises(ImageRefusal, match="^image_upload_failed$") as refused:
            images.upload_image(**args)
        assert refused.value.image == "images/x.png"
    query, variables = graph.call_args.args
    assert "fileUpload" in query and "makePublic" not in query
    assert variables == {"type": "image/png", "name": "x.png", "size": 3}
    (put,) = puts
    assert (put.method, str(put.url), put.content) == ("PUT", "https://storage.example/upload?capability=private", b"PNG")
    assert (put.headers["content-type"], put.headers["x-signed"]) == ("image/png", "required")
    assert "authorization" not in put.headers


@pytest.mark.parametrize("url", ["https://storage.example:99999/upload?capability=private", "https://storage.example/upload?capability=private"])
def test_a_failed_put_never_names_the_signed_address(monkeypatch, linear, url):
    (provider, graph), client = linear, httpx.Client
    graph.return_value = {"fileUpload": {"success": True, "uploadFile": {"uploadUrl": url, "assetUrl": ASSET, "headers": []}}}

    def away(request):
        raise httpx.ConnectError(f"no route to {request.url}", request=request)

    monkeypatch.setattr(images.httpx, "Client", lambda **options: client(transport=httpx.MockTransport(away), **options))
    with pytest.raises(ImageRefusal, match="^image_upload_failed$") as refused:
        images.upload_image(provider=provider, path="images/x.png", media_type="image/png", data=b"PNG")
    assert refused.value.__suppress_context__ and refused.value.__cause__ is None


@pytest.mark.parametrize("answer,code,image", [
    (httpx.Response(200, json={"errors": [{"message": "File type not allowed"}]}), "image_upload_failed", "images/x.png"),
    (httpx.Response(200, json={"data": {"fileUpload": {"success": False}}}), "image_upload_failed", "images/x.png"),
    (httpx.Response(401, json={"errors": [{"message": "Authentication required"}]}), "linear_failed", None),
    (httpx.Response(500), "linear_failed", None),
    (httpx.ReadTimeout("no answer"), "linear_failed", None),
])
def test_only_a_file_linear_refuses_is_the_images_own_problem(monkeypatch, linear, answer, code, image):
    def respond(request):
        if isinstance(answer, Exception):
            raise answer
        return answer

    provider, _ = linear
    service = DeveloperIntegrationService(LOCAL_SCOPE, transport=httpx.MockTransport(respond))
    monkeypatch.setattr(provider, "_graphql", lambda query, variables: service._linear_graphql(
        authorization="key", query=query, variables=variables))
    with pytest.raises(LinearRefusal, match=f"^{code}") as refused:
        images.upload_image(provider=provider, path="images/x.png", media_type="image/png", data=b"PNG")
    assert getattr(refused.value, "image", None) == image
    service.close()


def test_a_new_caption_in_linear_stays_on_the_external_image():
    body = "Old prefix, ![a caption](https://example.invalid/asset.png), suffix."
    sent = prepare(body).project(receipts={}, upload=None, remember=None).body
    assert restore(sent.replace("Old", "New"), body).text == body.replace("Old", "New")
    assert restore(sent.replace("a caption", "revised"), body).text == (
        "Old prefix, ![revised](<https://example.invalid/asset.png>), suffix.")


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
    sent = prepare(body).project(receipts={}, upload=lambda **_: ASSET, remember=lambda *_: None).body
    assert sent == body.replace("../images/a.png", f"<{ASSET}>")


def test_commonmark_unicode_line_separator_is_not_an_extra_block_line(monkeypatch):
    monkeypatch.setattr(images, "read_page_image", lambda **_: PageImage(data=b"x", media_type="image/png"))
    body = "left\u2028right\r\n\r\n![x](../images/photo.png)\r\n"
    sent = prepare(body).project(receipts={}, upload=lambda **_: ASSET, remember=lambda *_: None).body
    assert sent == body.replace("../images/photo.png", f"<{ASSET}>")


def test_a_remote_relative_path_cannot_read_a_new_local_image_on_a_later_save(monkeypatch):
    body = "![shot](../images/shot.png)"
    receipts = {"digest:images/shot.png": ASSET}
    remote = f"![shot]({ASSET})\n\nAdded on Linear: ![board](../images/elsewhere.png)"
    local = restore(remote, body, receipts=receipts).text
    assert local.endswith("Added on Linear: board")
    captured = []

    def read(**args):
        captured.append(args["path"])
        return PageImage(data=b"x", media_type="image/png")

    monkeypatch.setattr(images, "read_page_image", read)
    with prepare(local + "\nEdited locally.") as manifest:
        assert captured == manifest.paths == ["images/shot.png"]


@pytest.mark.parametrize("body", [
    "!![](https://outside.example/a.png)[link](https://other.example/image.png)",
    "Done!![chart](https://outside.example/a.png)\n",
])
def test_an_external_image_after_an_exclamation_mark_goes_as_a_link(body):
    sent = prepare(body).project(receipts={}, upload=None, remember=None).body
    assert "! [" in sent and not parse_page(body=sent, outbound=True).images
    assert [image.href for image in parse_page(body=restore("New.\n\n" + sent, body).text, outbound=False).images] == [
        "https://outside.example/a.png"]


@pytest.mark.parametrize("body", [
    "![](https://o.example/a.png)\n\n![](https://o.example/b.png)\n",
    "![chart](https://o.example/a.png) and ![chart](https://o.example/b.png)\n",
    "- ![one](https://o.example/a.png)\n- ![two](https://o.example/b.png)\n",
    "[![build](https://o.example/badge.svg)](https://ci.example/run)\n",
    "[the picture](https://o.example/a.png) shows ![the chart](https://o.example/a.png)\n",
    "| a |\n| - |\n| ![x \\| y](https://o.example/a.png) |\n",
])
def test_external_images_go_as_links_and_come_back_after_any_edit(body):
    sent = prepare(body).project(receipts={}, upload=None, remember=None).body
    assert not parse_page(body=sent, outbound=True).images
    assert all(image.href in sent for image in parse_page(body=body, outbound=True).images if image.link is None)
    # Linear writes its own bullets, and a teammate adds a passage above.
    edited = "A new opening.\n\n" + sent.replace("- !", "* !")
    back = restore(edited, body)
    shown = [(image.href, image.text) for image in parse_page(body=back.text, outbound=True).images]
    assert shown == [(image.href, image.text) for image in parse_page(body=body, outbound=True).images]
    assert not back.unplaced


def test_an_image_that_reads_like_an_ordinary_link_is_not_guessed():
    body = "![plan](https://o.example/a.png)\n\n[plan](https://o.example/a.png)\n"
    sent = prepare(body).project(receipts={}, upload=None, remember=None).body
    assert restore(sent, body).text == body
    link = "[plan](https://o.example/a.png)\n"
    # The text arrives as Linear has it, with the other reading beside it.
    assert restore("Theirs.\n\n" + link, body) == images.RestoredPage(
        "Theirs.\n\n" + link, {}, "Theirs.\n\n![plan](https://o.example/a.png)\n")


def test_an_external_image_from_linear_stays_an_image_there():
    body = "![theirs](https://o.example/theirs.png) ![ours](https://o.example/ours.png)"
    shown = images.external_images(markdown="Pasted ![theirs](<https://o.example/theirs.png>)")
    sent = prepare(body).project(receipts={}, upload=None, remember=None, shown=shown).body
    assert sent == "![theirs](<https://o.example/theirs.png>) [ours](<https://o.example/ours.png>)"


def test_a_form_feed_or_line_separator_never_moves_an_image_into_other_text():
    body = "one\x0ctwo\u2028three\n\nkeep this line\n\n![x](https://o.example/a.png)\n"
    sent = prepare(body).project(receipts={}, upload=None, remember=None).body
    assert restore(sent.replace("one", "ONE"), body).text == body.replace("one", "ONE")


def test_a_linked_page_sends_a_missing_image_by_name_and_gets_it_back(library_images):
    body = "See `plan.png`.\n\n![The plan](../images/plan.png)\n\n![ok](../images/ok.png)\n"
    library_images.add("images/plan.png")
    with pytest.raises(ImageRefusal, match="image_unavailable") as refused:
        prepare(body)
    assert refused.value.image == "images/plan.png"
    receipts = {}
    sent = prepare(body, approved=False).project(receipts=receipts, upload=lambda **_: ASSET, remember=receipts.__setitem__, sent={})
    assert sent.body == f"See `plan.png`.\n\n`plan.png`\n\n![ok](<{ASSET}>)\n"
    assert sent.images["images/plan.png"] is None and sent.images["images/ok.png"]
    assert sent.problem.image == "images/plan.png"
    back = restore("New.\n\n" + sent.body, body, receipts=receipts, sent=sent.images)
    assert back.text == "New.\n\n" + body.replace("(../images/ok.png)", "(<../images/ok.png>)")
    assert back.images == sent.images


def test_an_image_that_left_the_disk_keeps_the_picture_linear_has(library_images):
    body = "![plan](../images/plan.png)"
    receipts = {}
    first = prepare(body).project(receipts=receipts, upload=lambda **_: ASSET, remember=receipts.__setitem__)
    library_images.add("images/plan.png")
    again = prepare(body, approved=False).project(receipts=receipts, upload=None, remember=None, sent=first.images)
    assert (again.body, again.images) == (first.body, first.images)
    assert str(again.problem) == "image_unavailable"


@pytest.mark.parametrize("body", [
    "-\tone\n\n\t![x](../images/a.png)\n",
    "1.\tone\n\t- two ![x](../images/a.png)\n",
    "- one\n\t- two\n\t\t- ![x](../images/a.png)\n",
])
def test_an_image_in_a_list_indented_with_tabs_goes(library_images, body):
    sent = prepare(body).project(receipts={}, upload=lambda **_: ASSET, remember=lambda *_: None).body
    assert sent == body.replace("../images/a.png", f"<{ASSET}>")


@pytest.mark.parametrize("body", [
    "Text[^1]\n\n[^1]: ![x](../images/a.png)\n",
    "Text[^1]\n\n[^1]: Note\n\n    ![x](../images/a.png)\n",
    "".join("  " * depth + "- item\n" for depth in range(24)) + "  " * 24 + "- ![x](../images/a.png)\n",
])
def test_an_image_in_a_footnote_or_a_deep_list_is_named_and_sent(library_images, body):
    files = prepare(body)
    assert files.paths == ["images/a.png"]
    assert files.project(receipts={}, upload=lambda **_: ASSET, remember=lambda *_: None).body == body.replace(
        "../images/a.png", f"<{ASSET}>")


def test_a_comment_is_counted_and_what_it_holds_is_not_an_image():
    body = "<!-- ![old](../images/gone.png) <img src='x.png'> -->\n\nText <!-- inline --> here.\n"
    files = prepare(body)
    assert (files.paths, files.page.comments) == ([], 2)
    assert files.project(receipts={}, upload=None, remember=None).body == body


def test_a_title_with_a_pipe_keeps_its_table_row(library_images):
    body = "| a | b |\n| - | - |\n| ![x](../images/a.png \"left \\| R&amp;D\") | text |\n"
    sent = prepare(body).project(receipts={}, upload=lambda **_: ASSET, remember=lambda *_: None).body
    (image,) = parse_page(body=sent, outbound=True).images
    assert image.title == "left | R&D" and sent.count("\n") == 3 and sent.rstrip().endswith("| text |")


def test_a_merge_sees_each_image_with_its_address():
    body = "Before ![x][fig] and [link][fig] ![y][only].\n\n[fig]: a.png\n[only]: b.png 'B'\n"
    assert inline_references(markdown=body) == 'Before ![x](<a.png>) and [link][fig] ![y](<b.png> "B").\n\n[fig]: a.png\n'


def test_only_an_image_file_one_side_showed_survives_a_merge():
    merged = "![kept](../images/a.png)\n\n![from a code block](../images/private.png)\n\n![web](https://o.example/a.png)\n"
    assert images.keep_shared_images(markdown=merged, shared=["![kept](../images/a.png)", "`![x](../images/private.png)`"], page_path=PAGE) == (
        "![kept](../images/a.png)\n\nfrom a code block\n\n![web](https://o.example/a.png)\n")


def test_a_disk_error_names_the_image(monkeypatch):
    monkeypatch.setattr(images, "read_page_image", MagicMock(side_effect=OSError(5, "Input/output error")))
    with pytest.raises(ImageRefusal, match="image_unavailable") as refused:
        prepare("![x](../images/a.png)")
    assert refused.value.image == "images/a.png"


def _missing(body, *, sent=None):
    """What a linked page sends when none of its image files can be read."""
    return prepare(body, approved=False).project(receipts={}, upload=None, remember=None, sent=sent or {})


@pytest.mark.parametrize(("body", "sent"), [
    ("a ` ![x](../images/a.png) b\n", "a ` ``a.png`` b\n"),
    ("a `![x](../images/a.png) b\n", "a ` ``a.png`` b\n"),
    ("![x](../images/a.png)![y](../images/a.png)\n", "`a.png` `a.png`\n"),
    ("a ` b `` c ![x](../images/a.png)\n", "a ` b `` c ```a.png```\n"),
])
def test_a_name_never_pairs_with_a_backtick_of_the_page(library_images, body, sent):
    library_images.add("images/a.png")
    assert _missing(body).body == sent
    assert [image.href for image in parse_page(body=restore("New.\n\n" + sent, body).text, outbound=False).images] == (
        ["../images/a.png"] * body.count("!["))


@pytest.mark.parametrize("href", ["file:///Users/me/private.png", "../images/private.png"])
def test_an_image_without_a_caption_never_brings_the_next_link_to_life(href):
    # With nothing in its place, the "!" before it would make an image of the link after it.
    text = f"!![]({href})[go](../images/other.png)"
    assert not parse_page(body=restore(text, "").text, outbound=False).images
    assert not parse_page(body=images.keep_shared_images(markdown=text, shared=[], page_path=PAGE), outbound=False).images


@pytest.mark.parametrize(("local", "edited", "back"), [
    # A teammate writes the image's name or address once more, before or after the image's own.
    ("![x](../images/a.png)\n", "See `a.png` first.\n\n`a.png`\n", "See `a.png` first.\n\n![x](../images/a.png)\n"),
    ("![x](https://o.example/a.png)\n", "See [x](<https://o.example/a.png>).\n\n[x](<https://o.example/a.png>)\n",
     "See [x](<https://o.example/a.png>).\n\n![x](https://o.example/a.png)\n"),
    # They delete one of two like images, or give one of them another caption.
    ("One ![x](../images/a.png)\n\nTwo ![x](../images/a.png)\n", "Two `a.png`\n", "Two ![x](../images/a.png)\n"),
    ("![x](https://o.example/a.png)\n\n![x](https://o.example/a.png)\n", "[x](<https://o.example/a.png>)\n\n[new](<https://o.example/a.png>)\n",
     "![x](https://o.example/a.png)\n\n[new](<https://o.example/a.png>)\n"),
    # They delete the image.
    ("Text\n\n![x](../images/a.png)\n", "Text\n", "Text\n"),
])
def test_each_mark_in_linear_stands_for_one_image_at_most(local, edited, back):
    assert restore(edited, local) == images.RestoredPage(back, {"images/a.png": None} if "../images" in back else {})


A, B = "![](data:image/png;base64,AAAA)", "![](data:image/png;base64,BBBB)"


@pytest.mark.parametrize(("local", "sent", "edited", "back"), [
    # Images that would share a name get different ones, so a move or a deletion never swaps them.
    (f"Before:\n\n{A}\n\nAfter:\n\n{B}\n", "Before:\n\n`image`\n\nAfter:\n\n`image 2`\n",
     "After:\n\n`image 2`\n\nBefore:\n\n`image`\n", f"After:\n\n{B}\n\nBefore:\n\n{A}\n"),
    ("![x](../a/plan.png)\n\n![y](../b/plan.png)\n", "`plan.png`\n\n`plan.png 2`\n", "`plan.png 2`\n", "![y](../b/plan.png)\n"),
    # One file shown twice keeps its name. The words beside each tell the captions apart.
    ("One ![x](../a/plan.png)\n\nTwo ![y](../a/plan.png)\n", "One `plan.png`\n\nTwo `plan.png`\n",
     "Two `plan.png`\n\nOne `plan.png`\n", "Two ![y](../a/plan.png)\n\nOne ![x](../a/plan.png)\n"),
])
def test_images_that_move_in_linear_keep_their_places(library_images, local, sent, edited, back):
    library_images.update({"a/plan.png", "b/plan.png"})
    assert _missing(local).body == sent
    restored = restore(edited, local)
    assert (restored.text, restored.unplaced) == (back, None)


PLAN = "https://o.example/plan.png"


@pytest.mark.parametrize(("local", "edited", "back"), [
    # Linear writes its own bullet, and shows another image on the line as a link or a name.
    (f"Steps:\n\n- ![The plan]({PLAN})\n- two\n", f"See [The plan](<{PLAN}>) below.\n\nSteps:\n\n* [The plan](<{PLAN}>)\n* two\n",
     f"See [The plan](<{PLAN}>) below.\n\nSteps:\n\n* ![The plan]({PLAN})\n* two\n"),
    ("- ![x](../images/plan.png) now\n", "See `plan.png` below.\n\n* `plan.png` now\n",
     "See `plan.png` below.\n\n* ![x](../images/plan.png) now\n"),
    (f"![A](https://o.example/a.png) ![B]({PLAN})\n", f"See [B](<{PLAN}>).\n\n[A](<https://o.example/a.png>) [B](<{PLAN}>)\n",
     f"See [B](<{PLAN}>).\n\n![A](https://o.example/a.png) ![B]({PLAN})\n"),
])
def test_a_mention_on_another_line_never_becomes_the_image(local, edited, back):
    restored = restore(edited, local)
    assert (restored.text, restored.unplaced) == (back, None)


def test_a_mention_that_reads_like_the_image_is_offered_and_not_guessed():
    # Neither line reads as the image's own did.
    restored = restore("One `a.png` here.\n\nTwo `a.png` there.\n", "![x](../images/a.png)\n")
    assert restored.text == "One `a.png` here.\n\nTwo `a.png` there.\n"
    assert restored.unplaced == "One ![x](../images/a.png) here.\n\nTwo `a.png` there.\n"


def test_a_link_to_an_image_that_linear_shows_stays_a_link():
    local = f"![chart](<{PLAN}>)\n"
    edited = f"{local}\n[Full size](<{PLAN}>)\n"
    assert restore(edited, local) == images.RestoredPage(edited)


def test_many_images_on_one_line_are_matched_quickly():
    import time

    body = f"![x]({PLAN}) " * 3000 + "\n"
    sent = prepare(body).project(receipts={}, upload=None, remember=None).body
    started = time.monotonic()
    assert restore("New.\n\n" + sent, body).text.count("![x]") == 3000
    assert time.monotonic() - started < 5


@pytest.mark.parametrize("body", [
    "<details>\n![shot](data:image/png;base64,iVBORw0KGgo)\n</details>", "<img src=' data:image/png;base64,iVBORw0KGgo'>",
    "<img src='da\nta:image/png;base64,iVBORw0KGgo'>",
])
def test_a_refusal_never_carries_an_images_bytes(body):
    with pytest.raises(ImageRefusal) as refused:
        prepare(body)
    assert refused.value.image is None


def test_a_refusal_cuts_a_very_long_address():
    with pytest.raises(ImageRefusal) as refused:
        prepare(f"<img src='https://o.example/{'a' * 5000}.png'>")
    assert len(refused.value.image) == 300


@pytest.mark.parametrize("body", [
    "| a | b |\n| - | - |\n| ![x](../images/a.png)\\|tail | two |\n",
    "\u00a0\n![x](../images/a.png)\n", "Intro\n\x0c\n![x](../images/a.png)\n", "\u3000\n\u2028\n![x](../images/a.png)\n",
])
def test_an_image_beside_an_escaped_pipe_or_an_odd_blank_line_keeps_its_place(library_images, body):
    sent = prepare(body).project(receipts={}, upload=lambda **_: ASSET, remember=lambda *_: None).body
    assert sent == body.replace("../images/a.png", f"<{ASSET}>")


@pytest.mark.parametrize(("body", "sent"), [
    ("- [fig]: ../images/a.png\n  text ![x][fig] here\n- two\n", f"- [fig]: ../images/a.png\n  text ![x](<{ASSET}>) here\n- two\n"),
    ("[^1]: [fig]: ../images/a.png\n\n    ![x][fig]\n", f"[^1]: [fig]: ../images/a.png\n\n    ![x](<{ASSET}>)\n"),
    ("> [fig]: ../images/a.png\n> text ![x][fig] here\n", f"> text ![x](<{ASSET}>) here\n"),
])
def test_a_definition_never_takes_the_list_item_it_opens_with_it(library_images, body, sent):
    assert prepare(body).project(receipts={}, upload=lambda **_: ASSET, remember=lambda *_: None).body == sent


@pytest.mark.parametrize(("href", "text", "named", "image"), [
    ("http://localhost:3000/chart.png", "", "chart.png", "http://localhost:3000/chart.png"),
    ("/Users/me/chart.png", "Chart", "chart.png", "/Users/me/chart.png"),
    ("data:image/png;base64,AAAA", "Chart", "Chart", None),
    ("data:image/png;base64,AAAA", "", "image", None),
])
def test_a_linked_page_sends_its_text_beside_an_image_linear_cannot_take(library_images, href, text, named, image):
    body = f"Text ![{text}]({href}) and ![ok](../images/ok.png)\n"
    receipts = {}
    with pytest.raises(ImageRefusal, match="unsupported_image") as refused:
        prepare(body)
    assert refused.value.image == image
    sent = prepare(body, approved=False).project(
        receipts=receipts, upload=lambda **_: ASSET, remember=receipts.__setitem__, sent={})
    assert sent.body == f"Text `{named}` and ![ok](<{ASSET}>)\n"
    assert (str(sent.problem), sent.problem.image) == ("unsupported_image", image)
    back = restore("New.\n\n" + sent.body, body, receipts=receipts, sent=sent.images)
    assert back.text == "New.\n\n" + body.replace("(../images/ok.png)", "(<../images/ok.png>)")
    assert back.images == sent.images
