"""An image the user pastes into a Library page's editor: stored under ``images/`` in the page's project
Library folder, named by the sidecar alone, and refused whole for every other case."""

import os
import re
import shutil
import sys
import uuid
from collections import namedtuple

import pytest

from cowork import app_secret
from cowork.factory import library
from cowork.factory.library_files import LIBRARY_MAX_FILE_BYTES
from tests._launch_handoff import PROOF

PAGES = "/api/v1/factory/library/pages"
WINDOW = {app_secret.WINDOW_PROOF_HEADER: PROOF}
POSIX_ONLY = pytest.mark.skipif(sys.platform == "win32", reason="links on POSIX")

#: A 300 KB PNG: the signature, then bytes no sniff reads.
PNG = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 1200
OTHER_PNG = b"\x89PNG\r\n\x1a\n" + bytes(reversed(range(256))) * 1200
JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00" + bytes(64)
GIF = b"GIF89a\x01\x00\x01\x00\x80\x00\x00" + bytes(32)
WEBP = b"RIFF\x24\x00\x00\x00WEBPVP8 " + bytes(32)
SVG = b'<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"><rect width="8" height="8"/></svg>\n'
HTML = b"<!doctype html><script>alert(1)</script>"
AVIF = b"\x00\x00\x00\x1cftypavif\x00\x00\x00\x00avifmif1miaf" + bytes(32)
BMP = b"BM" + (58).to_bytes(4, "little") + bytes(4) + (54).to_bytes(4, "little") + (40).to_bytes(4, "little") + bytes(36)

STORED_NAME = re.compile(r"[0-9a-f]{32}\.(png|jpg|gif|webp)")

DiskUsage = namedtuple("DiskUsage", "total used free")


@pytest.fixture
def page(write_report, library_api):
    """A findings page the owner's agent wrote in project alpha."""
    return write_report().page_id


def _library(*, factory_home):
    return factory_home.home / "library"


def _images(*, factory_home):
    return _library(factory_home=factory_home) / "alpha" / "images"


def _files(*, factory_home):
    """Every file under the store's Library folder, by its path there."""
    root = _library(factory_home=factory_home)
    return {
        os.path.relpath(os.path.join(folder, name), root)
        for folder, _, names in os.walk(root)
        for name in names
    }


def _paste(*, library_api, page_id, data, name="ci-trace.png", content_type="image/png", headers=WINDOW):
    return library_api.post(f"{PAGES}/{page_id}/images", files={"file": (name, data, content_type)}, headers=headers)


def _version_count(*, factory_home, page_id):
    ((count,),) = factory_home.rows(
        sql="SELECT count(*) FROM page_versions WHERE page_id = ?", parameters=(page_id,)
    )
    return count


@pytest.mark.usefixtures("handoff_held")
def test_a_pasted_png_is_stored_under_images_by_a_uuid4_hex_and_linked_from_the_page_folder(
    factory_home, library_api, page,
):
    before = _files(factory_home=factory_home)

    response = _paste(library_api=library_api, page_id=page, data=PNG)

    assert response.status_code == 201
    stored = response.json()
    name = stored["path"].removeprefix("images/")
    assert STORED_NAME.fullmatch(name)
    assert uuid.UUID(hex=name.removesuffix(".png")).version == 4
    assert stored == {"path": f"images/{name}", "link": f"../images/{name}", "size": len(PNG), "media_type": "image/png"}
    assert _files(factory_home=factory_home) - before == {f"alpha/images/{name}"}
    assert (_images(factory_home=factory_home) / name).read_bytes() == PNG
    assert _version_count(factory_home=factory_home, page_id=page) == 1


@pytest.mark.usefixtures("handoff_held")
def test_the_stored_image_reads_back_through_the_page_file_route(library_api, page):
    stored = _paste(library_api=library_api, page_id=page, data=PNG).json()

    served = library_api.get(f"{PAGES}/{page}/files/{stored['path']}")

    assert (served.status_code, served.headers["content-type"], served.content) == (200, "image/png", PNG)


@pytest.mark.usefixtures("handoff_held")
@pytest.mark.parametrize(
    ("data", "claimed", "media_type", "extension"),
    [
        pytest.param(JPEG, "image/jpeg", "image/jpeg", "jpg", id="jpeg"),
        pytest.param(GIF, "image/gif", "image/gif", "gif", id="gif"),
        pytest.param(WEBP, "image/webp", "image/webp", "webp", id="webp"),
        # The type and the extension come from the bytes, never from the upload.
        pytest.param(PNG, "image/jpeg", "image/png", "png", id="png-sent-as-jpeg"),
    ],
)
def test_the_extension_is_the_type_the_bytes_show(factory_home, library_api, page, data, claimed, media_type, extension):
    response = _paste(library_api=library_api, page_id=page, data=data, name="shot.jpeg", content_type=claimed)

    assert response.status_code == 201
    assert response.json()["media_type"] == media_type
    assert response.json()["path"].endswith(f".{extension}")


@pytest.mark.usefixtures("handoff_held")
@pytest.mark.parametrize(
    "name",
    ["../../cowork.db", "a/b.png", "/etc/hosts", "..", ".hidden.png", "images/../../escape.png", "x\\..\\..\\y.png"],
)
def test_a_name_in_the_request_never_chooses_where_the_image_is_written(factory_home, library_api, page, name):
    database = factory_home.home / "cowork.db"
    database_before = database.read_bytes()
    before = _files(factory_home=factory_home)

    response = _paste(library_api=library_api, page_id=page, data=PNG, name=name)

    assert response.status_code == 201
    stored = response.json()["path"]
    assert STORED_NAME.fullmatch(stored.removeprefix("images/"))
    assert _files(factory_home=factory_home) - before == {f"alpha/{stored}"}
    assert database.read_bytes() == database_before
    assert not (factory_home.home / "b.png").exists()
    assert not (factory_home.home / "escape.png").exists()


@pytest.mark.usefixtures("handoff_held")
def test_two_images_with_one_clipboard_name_are_two_files(factory_home, library_api, page):
    first = _paste(library_api=library_api, page_id=page, data=PNG, name="ci-failure.png").json()
    second = _paste(library_api=library_api, page_id=page, data=OTHER_PNG, name="ci-failure.png").json()

    assert first["path"] != second["path"]
    images = _images(factory_home=factory_home)
    assert sorted(os.listdir(images)) == sorted(
        path.removeprefix("images/") for path in (first["path"], second["path"])
    )
    assert (images / first["path"].removeprefix("images/")).read_bytes() == PNG
    assert (images / second["path"].removeprefix("images/")).read_bytes() == OTHER_PNG


@pytest.mark.usefixtures("handoff_held")
@pytest.mark.parametrize(
    ("data", "content_type"),
    [
        pytest.param(SVG, "image/svg+xml", id="svg"),
        pytest.param(HTML, "image/png", id="html-sent-as-png"),
        pytest.param(AVIF, "image/avif", id="avif"),
        pytest.param(BMP, "image/bmp", id="bmp"),
        pytest.param(b"", "image/png", id="empty"),
        pytest.param(b"\x89PNG", "image/png", id="a-cut-signature"),
    ],
)
def test_bytes_that_are_no_png_jpeg_gif_or_webp_are_refused_and_write_nothing(
    factory_home, library_api, page, data, content_type,
):
    before = _files(factory_home=factory_home)

    response = _paste(library_api=library_api, page_id=page, data=data, name="diagram.svg", content_type=content_type)

    assert (response.status_code, response.json()) == (415, {"detail": {"error": "unsupported_image"}})
    assert _files(factory_home=factory_home) == before
    assert not _images(factory_home=factory_home).exists()


@pytest.mark.usefixtures("handoff_held")
def test_an_image_over_10_mb_is_refused_with_the_limit_and_writes_nothing(factory_home, library_api, page):
    before = _files(factory_home=factory_home)
    data = PNG + bytes(LIBRARY_MAX_FILE_BYTES + 1 - len(PNG))

    response = _paste(library_api=library_api, page_id=page, data=data)

    assert (response.status_code, response.json()) == (
        413, {"detail": {"error": "too_large", "max_bytes": 10 * 1024 * 1024}},
    )
    assert _files(factory_home=factory_home) == before


@pytest.mark.usefixtures("handoff_held")
def test_an_image_of_exactly_10_mb_is_stored(library_api, page):
    data = PNG + bytes(LIBRARY_MAX_FILE_BYTES - len(PNG))

    response = _paste(library_api=library_api, page_id=page, data=data)

    assert (response.status_code, response.json()["size"]) == (201, LIBRARY_MAX_FILE_BYTES)


@pytest.mark.parametrize("held", [True, False], ids=["handoff-held", "no-handoff"])
def test_a_paste_without_the_window_proof_is_403_and_writes_nothing(factory_home, library_api, page, request, held):
    if held:
        request.getfixturevalue("handoff_held")
    before = _files(factory_home=factory_home)
    for headers in ({}, {app_secret.WINDOW_PROOF_HEADER: "incorrect"}):
        refused = _paste(library_api=library_api, page_id=page, data=PNG, headers=headers)
        assert refused.status_code == 403
        assert refused.json()["detail"] == "window_proof_required"
    assert _files(factory_home=factory_home) == before


@pytest.mark.usefixtures("handoff_held")
def test_a_paste_into_a_page_the_owner_lacks_or_moved_to_the_trash_is_404_and_writes_nothing(
    factory_home, write_report, library_api,
):
    others = write_report(owner="someone-else", title="Not yours", project="beta").page_id
    trashed = write_report(title="Trashed").page_id
    library.trash_page(db_uri=factory_home.db_uri, owner_user_id="owner", page_id=trashed)
    before = _files(factory_home=factory_home)

    for page_id in (others, trashed, "pg_" + "0" * 32, "..", "pg_x%2F..%2F.."):
        response = _paste(library_api=library_api, page_id=page_id, data=PNG)
        assert response.status_code == 404, page_id

    assert _files(factory_home=factory_home) == before


@POSIX_ONLY
@pytest.mark.usefixtures("handoff_held")
@pytest.mark.parametrize("link", ["images", "project"])
def test_a_link_in_place_of_a_folder_is_refused_and_nothing_is_written_through_it(
    factory_home, library_api, page, tmp_path, link,
):
    outside = tmp_path / "outside"
    outside.mkdir()
    project = _library(factory_home=factory_home) / "alpha"
    if link == "images":
        (project / "images").symlink_to(outside, target_is_directory=True)
    else:
        moved = tmp_path / "moved-alpha"
        shutil.move(project, moved)
        project.symlink_to(moved, target_is_directory=True)

    response = _paste(library_api=library_api, page_id=page, data=PNG)

    assert (response.status_code, response.json()) == (409, {"detail": {"error": "images_folder_link"}})
    assert list(outside.iterdir()) == []
    if link == "project":
        assert not (tmp_path / "moved-alpha" / "images").exists()


@pytest.mark.usefixtures("handoff_held")
def test_a_paste_on_a_full_disk_is_507_and_writes_nothing(factory_home, library_api, page, monkeypatch):
    monkeypatch.setattr(library.shutil, "disk_usage", lambda _: DiskUsage(total=1, used=1, free=0))

    response = _paste(library_api=library_api, page_id=page, data=PNG)

    assert (response.status_code, response.json()) == (507, {"detail": {"error": "disk_full"}})
    assert not any(_images(factory_home=factory_home).iterdir())


@pytest.mark.usefixtures("handoff_held")
def test_the_next_save_keeps_the_link_in_one_new_version_and_the_image_adds_no_version(
    factory_home, library_api, page,
):
    stored = _paste(library_api=library_api, page_id=page, data=PNG).json()
    assert _version_count(factory_home=factory_home, page_id=page) == 1
    body = f"First version\n\n![ci-trace]({stored['link']})\n"

    saved = library_api.post(
        f"{PAGES}/{page}/versions",
        json={"base_version": 1, "body_markdown": body, "save_id": str(uuid.uuid4())},
        headers=WINDOW,
    )

    assert saved.status_code == 201, saved.text
    assert _version_count(factory_home=factory_home, page_id=page) == 2
    detail = library_api.get(f"{PAGES}/{page}").json()
    assert detail["body_markdown"] == body


def test_a_name_already_in_images_is_never_overwritten(factory_home, page, monkeypatch):
    from cowork.factory import library_files

    fixed = uuid.UUID("3f9c2a7d-0e4b-4c1f-a6d8-5b2e9c71a0d4")
    monkeypatch.setattr(library_files.uuid, "uuid4", lambda: fixed)
    first = library_files.store_pasted_image(
        db_uri=factory_home.db_uri, owner_user_id="owner", page_id=page, data=PNG,
    )

    with pytest.raises(FileExistsError):
        library_files.store_pasted_image(
            db_uri=factory_home.db_uri, owner_user_id="owner", page_id=page, data=OTHER_PNG,
        )

    assert first.path == f"images/{fixed.hex}.png"
    assert (_images(factory_home=factory_home) / f"{fixed.hex}.png").read_bytes() == PNG
    assert os.listdir(_images(factory_home=factory_home)) == [f"{fixed.hex}.png"]
