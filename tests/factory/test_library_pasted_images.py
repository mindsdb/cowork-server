"""An image the user pastes into a Library page's editor, or where no page exists yet, such as the Start box or an
agent's terminal: stored under ``images/`` in the project's Library folder, named by the sidecar alone, and refused
whole for every other case."""

import errno
import os
import re
import shutil
import stat
import sys
import uuid
from collections import namedtuple
from pathlib import Path

import pytest
from sqlmodel import Session, SQLModel, create_engine

from cowork import app_secret
from cowork.common import paths
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import library, library_files
from cowork.factory.contract import LIBRARY_MAX_FILE_BYTES
from cowork.models.project import Project
from cowork.models.project_repository import ProjectRepository
from cowork.models.setting import Setting
from tests._launch_handoff import PROOF
from tests.factory.conftest import _set_folder

PAGES = "/api/v1/factory/library/pages"
PROJECTS = "/api/v1/factory/library/projects"
WINDOW = {app_secret.WINDOW_PROOF_HEADER: PROOF}
POSIX_ONLY = pytest.mark.skipif(sys.platform == "win32", reason="links, FIFOs and folder modes on POSIX")
#: A folder's mode stops every account but root.
NOT_ROOT = pytest.mark.skipif(sys.platform != "win32" and os.geteuid() == 0, reason="root writes any folder")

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
        os.path.relpath(os.path.join(folder, name), root).replace(os.sep, "/")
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
def test_a_paste_into_a_page_the_owner_lacks_or_archived_is_404_and_writes_nothing(
    factory_home, write_report, library_api,
):
    others = write_report(owner="someone-else", title="Not yours", project="beta").page_id
    archived = write_report(title="Archived").page_id
    library.trash_page(db_uri=factory_home.db_uri, owner_user_id="owner", page_id=archived)
    before = _files(factory_home=factory_home)

    # httpx leaves an encoded ``..`` as it is, so the route takes it as the page id.
    for page_id in (others, archived, "pg_" + "0" * 32, "%2E%2E"):
        response = _paste(library_api=library_api, page_id=page_id, data=PNG)
        assert (response.status_code, response.json()) == (404, {"detail": "not_found"}), page_id

    assert _files(factory_home=factory_home) == before


@POSIX_ONLY
@pytest.mark.usefixtures("handoff_held")
@pytest.mark.parametrize("link", ["images", "project", "library"])
def test_a_link_in_place_of_a_folder_is_refused_and_nothing_is_written_through_it(
    factory_home, library_api, page, tmp_path, monkeypatch, link,
):
    """The volume the link leads to has no room, so a room check that followed the link would answer 507
    before the walk refused it."""
    outside = tmp_path / "outside"
    outside.mkdir()
    moved = tmp_path / "moved"
    library_folder = _library(factory_home=factory_home)
    project = library_folder / "alpha"
    if link == "images":
        (project / "images").symlink_to(outside, target_is_directory=True)
    else:
        linked = project if link == "project" else library_folder
        shutil.move(linked, moved)
        linked.symlink_to(moved, target_is_directory=True)
    full = [os.path.realpath(outside), os.path.realpath(moved)]
    disk_usage = library.shutil.disk_usage

    def full_past_the_link(folder):
        real = os.path.realpath(folder)
        if any(os.path.commonpath([real, root]) == root for root in full):
            return DiskUsage(total=1, used=1, free=0)
        return disk_usage(folder)

    monkeypatch.setattr(library.shutil, "disk_usage", full_past_the_link)

    response = _paste(library_api=library_api, page_id=page, data=PNG)

    assert (response.status_code, response.json()) == (409, {"detail": {"error": "images_folder_link"}})
    assert list(outside.iterdir()) == []
    if link == "project":
        assert not (tmp_path / "moved" / "images").exists()
    if link == "library":
        assert not (tmp_path / "moved" / "alpha" / "images").exists()


@pytest.mark.usefixtures("handoff_held")
@pytest.mark.parametrize(
    "standing",
    [
        pytest.param("file-at-images", id="file-at-images"),
        pytest.param("file-at-project", id="file-at-project"),
        pytest.param("fifo-at-images", id="fifo-at-images", marks=POSIX_ONLY),
    ],
)
def test_a_file_in_place_of_a_folder_is_refused_as_not_a_folder_and_stays(
    factory_home, library_api, page, tmp_path, standing,
):
    project = _library(factory_home=factory_home) / "alpha"
    if standing == "file-at-project":
        shutil.move(project, tmp_path / "moved-alpha")
        project.write_bytes(b"not a folder")
        planted = project
    elif standing == "file-at-images":
        planted = project / "images"
        planted.write_bytes(b"not a folder")
    else:
        planted = project / "images"
        os.mkfifo(planted)
    before = _files(factory_home=factory_home)

    response = _paste(library_api=library_api, page_id=page, data=PNG)

    assert (response.status_code, response.json()) == (409, {"detail": {"error": "images_folder_not_a_folder"}})
    assert _files(factory_home=factory_home) == before
    if standing == "fifo-at-images":
        assert stat.S_ISFIFO(planted.lstat().st_mode)
    else:
        assert planted.read_bytes() == b"not a folder"


@POSIX_ONLY
@NOT_ROOT
@pytest.mark.usefixtures("handoff_held")
@pytest.mark.parametrize("read_only", ["images", "project-without-images"])
def test_a_folder_the_sidecar_may_not_write_is_refused_as_read_only_and_writes_nothing(
    factory_home, library_api, page, read_only,
):
    project = _library(factory_home=factory_home) / "alpha"
    images = _images(factory_home=factory_home)
    if read_only == "images":
        images.mkdir()
        locked = images
    else:
        locked = project
    before = _files(factory_home=factory_home)
    locked.chmod(0o555)
    try:
        response = _paste(library_api=library_api, page_id=page, data=PNG)
    finally:
        locked.chmod(0o755)

    assert (response.status_code, response.json()) == (409, {"detail": {"error": "images_folder_read_only"}})
    assert _files(factory_home=factory_home) == before
    if read_only == "images":
        assert list(images.iterdir()) == []
    else:
        assert not images.exists()


@pytest.mark.usefixtures("handoff_held")
@pytest.mark.parametrize("code", [errno.EACCES, errno.EPERM, errno.EROFS], ids=["EACCES", "EPERM", "EROFS"])
def test_a_write_that_the_folder_or_volume_refuses_is_read_only(factory_home, library_api, page, monkeypatch, code):
    """A mode that refuses the write, a locked folder and a read-only volume, as the write's own errors."""

    def refuse(*_, **__):
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(library_files, "dir_open", refuse)
    before = _files(factory_home=factory_home)

    response = _paste(library_api=library_api, page_id=page, data=PNG)

    assert (response.status_code, response.json()) == (409, {"detail": {"error": "images_folder_read_only"}})
    assert _files(factory_home=factory_home) == before


@pytest.mark.usefixtures("handoff_held")
def test_a_volume_without_hard_links_still_takes_the_paste(factory_home, library_api, page, monkeypatch):
    """exFAT and FAT32 refuse both a hard link and an exclusive rename with ENOTSUP, so the paste uses
    neither: it creates the file exclusively at its name."""

    def unsupported(*_):
        raise OSError(errno.ENOTSUP, os.strerror(errno.ENOTSUP))

    monkeypatch.setattr(paths, "dir_link", unsupported)
    monkeypatch.setattr(paths, "dir_rename_exclusively", unsupported)

    response = _paste(library_api=library_api, page_id=page, data=PNG)

    assert response.status_code == 201, response.text
    name = response.json()["path"].removeprefix("images/")
    assert os.listdir(_images(factory_home=factory_home)) == [name]
    assert (_images(factory_home=factory_home) / name).read_bytes() == PNG


@pytest.mark.usefixtures("handoff_held")
def test_a_home_relative_library_folder_stores_under_the_expanded_folder(
    factory_home, library_api, write_report, monkeypatch, tmp_path,
):
    user_home = tmp_path / "user"
    user_home.mkdir()
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setenv("USERPROFILE", str(user_home))
    get_app_settings.cache_clear()
    monkeypatch.setenv("COWORK_LIBRARY_DIR", "~/Factory Library")
    get_app_settings.cache_clear()
    page_id = write_report().page_id
    project = user_home / "Factory Library" / "alpha"
    checked = []
    disk_usage = library.shutil.disk_usage
    monkeypatch.setattr(library.shutil, "disk_usage", lambda folder: checked.append(folder) or disk_usage(folder))

    response = _paste(library_api=library_api, page_id=page_id, data=PNG)

    assert response.status_code == 201, response.text
    name = response.json()["path"].removeprefix("images/")
    assert (project / "images" / name).read_bytes() == PNG
    # The room check reads the expanded project folder, the nearest one that exists before the walk.
    assert checked == [project]
    assert not (factory_home.home / "library").exists()


@pytest.mark.usefixtures("handoff_held")
def test_a_write_that_fails_partway_removes_its_file(factory_home, library_api, page, monkeypatch):
    def full_on_sync(_fd):
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    monkeypatch.setattr(library_files.os, "fsync", full_on_sync)

    response = _paste(library_api=library_api, page_id=page, data=PNG)

    assert (response.status_code, response.json()) == (507, {"detail": {"error": "disk_full"}})
    assert os.listdir(_images(factory_home=factory_home)) == []


@pytest.mark.usefixtures("handoff_held")
def test_a_paste_on_a_full_disk_is_507_and_writes_nothing(factory_home, library_api, page, monkeypatch):
    monkeypatch.setattr(library.shutil, "disk_usage", lambda _: DiskUsage(total=1, used=1, free=0))

    response = _paste(library_api=library_api, page_id=page, data=PNG)

    assert (response.status_code, response.json()) == (507, {"detail": {"error": "disk_full"}})
    assert not _images(factory_home=factory_home).exists()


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


def test_the_link_never_reads_the_working_folder(factory_home, page, monkeypatch):
    """A dev sidecar whose checkout was deleted under it has no working folder, and the link still comes out."""

    def no_working_folder():
        raise FileNotFoundError(errno.ENOENT, "the working folder is gone")

    monkeypatch.setattr(os, "getcwd", no_working_folder)

    stored = library_files.store_pasted_image(
        db_uri=factory_home.db_uri, owner_user_id="owner", page_id=page, data=PNG,
    )

    assert stored.link == f"../{stored.path}"
    assert (_images(factory_home=factory_home) / stored.path.removeprefix("images/")).read_bytes() == PNG


# --- An image for a project with no page yet ------------------------------------


@pytest.fixture
def project(factory_work_item_project, library_api):
    """The Cowork project alpha, which no page links yet, with its Library in the store's Library folder."""
    return factory_work_item_project


def _project_images(*, factory_home, project_id):
    return _library(factory_home=factory_home) / project_id / "images"


def _paste_into_project(*, library_api, project_id, data, content_type="image/png", headers=WINDOW):
    return library_api.post(
        f"{PROJECTS}/{project_id}/images", files={"file": ("ci-trace.png", data, content_type)}, headers=headers,
    )


@pytest.mark.usefixtures("handoff_held")
def test_a_project_image_is_stored_under_images_by_a_uuid4_hex_and_answers_its_note_link_and_absolute_path(
    factory_home, library_api, project,
):
    before = _files(factory_home=factory_home)

    response = _paste_into_project(library_api=library_api, project_id=project, data=PNG)

    assert response.status_code == 201, response.text
    stored = response.json()
    name = stored["path"].removeprefix("images/")
    assert STORED_NAME.fullmatch(name)
    assert uuid.UUID(hex=name.removesuffix(".png")).version == 4
    image = _project_images(factory_home=factory_home, project_id=project) / name
    # The link is the one a work item's note page, at ``note/<day>-<slug>-<page id>.md``, gives the image.
    assert stored == {
        "path": f"images/{name}", "link": f"../images/{name}", "size": len(PNG), "media_type": "image/png",
        "absolute_path": str(image),
    }
    assert Path(stored["absolute_path"]).is_absolute()
    assert Path(stored["absolute_path"]).read_bytes() == PNG
    assert _files(factory_home=factory_home) - before == {f"{project}/images/{name}"}


@pytest.mark.usefixtures("handoff_held")
def test_a_project_image_lands_in_the_projects_own_library_folder_whose_path_holds_a_space(
    factory_home, library_api, project, tmp_path,
):
    own = tmp_path / "Team notes é"
    own.mkdir()
    _set_folder(db_uri=factory_home.db_uri, project_id=project, folder=own)

    response = _paste_into_project(library_api=library_api, project_id=project, data=PNG)

    assert response.status_code == 201, response.text
    stored = response.json()
    assert stored["absolute_path"] == str(own / stored["path"])
    assert os.path.commonpath([stored["absolute_path"], str(own)]) == str(own)
    assert Path(stored["absolute_path"]).read_bytes() == PNG
    assert stored["link"] == f"../{stored['path']}"
    assert not _project_images(factory_home=factory_home, project_id=project).exists()


@pytest.mark.usefixtures("handoff_held")
def test_a_project_image_under_a_home_relative_library_folder_answers_the_expanded_path(
    factory_home, library_api, project, monkeypatch, tmp_path,
):
    user_home = tmp_path / "user"
    user_home.mkdir()
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setenv("USERPROFILE", str(user_home))
    monkeypatch.setenv("COWORK_LIBRARY_DIR", "~/Factory Library")
    get_app_settings.cache_clear()

    response = _paste_into_project(library_api=library_api, project_id=project, data=PNG)

    assert response.status_code == 201, response.text
    stored = response.json()
    image = user_home / "Factory Library" / project / stored["path"]
    assert stored["absolute_path"] == str(image)
    assert image.read_bytes() == PNG
    assert not (factory_home.home / "library").exists()


@pytest.mark.usefixtures("handoff_held")
def test_a_project_image_under_a_linked_folder_answers_the_real_path_the_launch_grants(
    factory_home, library_api, project, monkeypatch, tmp_path,
):
    # A Claude Code tab's Read rule names the folder the launch grants (``agent_images_folder``), by its real path,
    # so the path an agent gets must take the same form, or the rule never matches it.
    real = tmp_path / "real home"
    real.mkdir()
    linked = tmp_path / "linked home"
    linked.symlink_to(real, target_is_directory=True)
    monkeypatch.setenv("COWORK_LIBRARY_DIR", str(linked / "library"))
    get_app_settings.cache_clear()

    response = _paste_into_project(library_api=library_api, project_id=project, data=PNG)

    assert response.status_code == 201, response.text
    stored = response.json()
    granted = library.agent_images_folder(db_uri=factory_home.db_uri, project_id=project)
    assert granted == Path(os.path.realpath(real)) / "library" / project / "images"
    assert stored["absolute_path"] == str(granted / stored["path"].removeprefix("images/"))
    assert Path(stored["absolute_path"]).read_bytes() == PNG


#: Each refusal a project image answers, with its status and details, as the page route answers it.
PROJECT_IMAGE_REFUSALS = {
    "too_large": (413, {"error": "too_large", "max_bytes": 10 * 1024 * 1024}),
    "unsupported_image": (415, {"error": "unsupported_image"}),
    "images_folder_link": (409, {"error": "images_folder_link"}),
    "images_folder_not_a_folder": (409, {"error": "images_folder_not_a_folder"}),
    "images_folder_read_only": (409, {"error": "images_folder_read_only"}),
    "images_folder_missing": (409, {"error": "images_folder_missing"}),
    "disk_full": (507, {"error": "disk_full"}),
}


def test_every_pasted_image_refusal_is_posted_to_the_project_route():
    from cowork.factory.library_routes import _PASTED_IMAGE_REFUSALS

    assert {code: status for code, (status, _) in PROJECT_IMAGE_REFUSALS.items()} == _PASTED_IMAGE_REFUSALS


@pytest.mark.usefixtures("handoff_held")
@pytest.mark.parametrize(
    "code",
    [
        pytest.param(code, id=code, marks=POSIX_ONLY if code == "images_folder_link" else ())
        for code in PROJECT_IMAGE_REFUSALS
    ],
)
def test_a_project_image_the_page_route_would_refuse_is_refused_alike_and_writes_nothing(
    factory_home, library_api, project, tmp_path, monkeypatch, code,
):
    images = _project_images(factory_home=factory_home, project_id=project)
    data, content_type = PNG, "image/png"
    outside = tmp_path / "outside"
    outside.mkdir()
    if code == "too_large":
        data = PNG + bytes(LIBRARY_MAX_FILE_BYTES + 1 - len(PNG))
    elif code == "unsupported_image":
        data, content_type = SVG, "image/svg+xml"
    elif code == "images_folder_link":
        images.parent.mkdir(parents=True)
        images.symlink_to(outside, target_is_directory=True)
    elif code == "images_folder_not_a_folder":
        images.parent.mkdir(parents=True)
        images.write_bytes(b"not a folder")
    elif code == "images_folder_read_only":
        def refuse(*_, **__):
            raise OSError(errno.EACCES, os.strerror(errno.EACCES))

        monkeypatch.setattr(library_files, "dir_open", refuse)
    elif code == "images_folder_missing":
        # A project's own Library folder on a drive that is away, which Cowork never makes.
        _set_folder(db_uri=factory_home.db_uri, project_id=project, folder=tmp_path / "Team notes (away)")
    else:
        monkeypatch.setattr(library.shutil, "disk_usage", lambda _: DiskUsage(total=1, used=1, free=0))
    before = _files(factory_home=factory_home)

    response = _paste_into_project(library_api=library_api, project_id=project, data=data, content_type=content_type)

    status, detail = PROJECT_IMAGE_REFUSALS[code]
    assert (response.status_code, response.json()) == (status, {"detail": detail})
    assert _files(factory_home=factory_home) == before
    assert list(outside.iterdir()) == []
    assert not (tmp_path / "Team notes (away)").exists()
    if code == "images_folder_not_a_folder":
        assert images.read_bytes() == b"not a folder"
    elif code == "images_folder_read_only":
        # The walk made ``images/`` before the file's create was refused.
        assert list(images.iterdir()) == []
    elif code != "images_folder_link":
        assert not images.exists()


def _project_in_another_store(*, folder):
    """The id of a project that only another account's store holds. The desktop opens one store per signed-in
    account, so a project of another account's is never in the store this sidecar serves."""
    folder.mkdir()
    engine = create_engine(f"sqlite:///{folder / 'cowork.db'}")
    try:
        SQLModel.metadata.create_all(engine, tables=[Project.__table__, ProjectRepository.__table__, Setting.__table__])
        with Session(engine) as session:
            other = Project(name="beta", path=str(folder / "projects" / "beta"))
            session.add(other)
            session.commit()
            return str(other.id)
    finally:
        engine.dispose()


@pytest.mark.usefixtures("handoff_held", "project")
def test_an_image_for_a_project_that_is_not_the_owners_is_404_and_writes_nothing(
    factory_home, library_api, write_report, tmp_path,
):
    # A page's project id that names no Cowork project, as the page fixtures write.
    write_report()
    before = _files(factory_home=factory_home)
    others = _project_in_another_store(folder=tmp_path / "other-account")

    # httpx leaves an encoded ``..`` as it is, so the route takes it as the project id.
    for project_id in (others, str(uuid.uuid4()), "alpha", "%2E%2E"):
        response = _paste_into_project(library_api=library_api, project_id=project_id, data=PNG)
        assert (response.status_code, response.json()) == (404, {"detail": "not_found"}), project_id

    assert _files(factory_home=factory_home) == before
    assert not (_library(factory_home=factory_home) / "alpha" / "images").exists()


@pytest.mark.parametrize("held", [True, False], ids=["handoff-held", "no-handoff"])
def test_a_project_image_without_the_window_proof_is_403_and_writes_nothing(
    factory_home, library_api, project, request, held,
):
    if held:
        request.getfixturevalue("handoff_held")
    before = _files(factory_home=factory_home)
    for headers in ({}, {app_secret.WINDOW_PROOF_HEADER: "incorrect"}):
        refused = _paste_into_project(library_api=library_api, project_id=project, data=PNG, headers=headers)
        assert refused.status_code == 403
        assert refused.json()["detail"] == "window_proof_required"
    assert _files(factory_home=factory_home) == before
