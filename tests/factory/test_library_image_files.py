"""The image files of a project's own Library folder as pages of kind ``image``: how the folder's listing finds them,
that no step but the file route opens one, that none ever has a version, and what every other view and the agents see
beside them, which is what they saw before."""

import os
import stat
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import quote
from uuid import UUID, uuid4

import pytest

from cowork.factory import library, library_folder, library_text_index, library_watcher
from cowork.factory.contract import (
    FACTORY_LIBRARY_FOLDER_TREE_PATH,
    FACTORY_LIBRARY_PAGES_PATH,
    LIBRARY_MAX_FILE_BYTES,
)
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.library import LibraryError
from cowork.factory.library_contracts import PAGE_KINDS, names_image_file
from cowork.factory.library_files import PAGE_IMAGE_HEADERS
from cowork.factory.models import FactoryProjectLibraryFolder, LibraryPageRow
from cowork.factory.notifier import notifier_for
from cowork.factory.search import FACTORY_SEARCH_PATH
from cowork.factory.write_path import write_transaction
from tests.factory.test_library_folder import (  # noqa: F401  (fixtures)
    PERMISSION_BITS,
    _look,
    _pages,
    _paste,
    _save,
    folder_api,
    notes,
)
from tests.factory.test_library_own_folder_files import _edit, _own_folder
from tests.factory.test_library_page_files import AVIF, GIF, JPEG, PNG, SVG, WEBP
from tests.factory.test_library_project_folder import OWNER, _put, _store_page
from tests.factory.test_library_unread_pages import _page, _stamp
from tests.factory.test_library_watcher import _configured

POSIX_ONLY = pytest.mark.skipif(sys.platform == "win32", reason="links on POSIX, and names a Windows volume refuses")

#: Text a Markdown page could hold, under an image's name. Only an image's guards keep it out of a version and the
#: word index, since its bytes are valid UTF-8.
TEXT = b"# Kingfisher\n\nWords under an image's name.\n"

#: One file of each image suffix, in mixed case, at more than one depth.
IMAGES = {
    "Shot.PNG": PNG, "photo.Jpg": JPEG, "scans/old scan.JPEG": JPEG, "loop.gIf": GIF, "ui/2026/Home.WebP": WEBP,
    # Where a paste stores an image in the project's own folder.
    "images/0123456789abcdef0123456789abcdef.png": PNG,
}


def _opened_images(monkeypatch) -> list[str]:
    """The name of each image file opened from here on, by whichever helper opens it."""
    opened: list[str] = []
    os_open = os.open

    def recorded(path, flags, *args, **options):
        if names_image_file(path=os.fsdecode(path)):
            opened.append(os.fsdecode(path))
        return os_open(path, flags, *args, **options)

    monkeypatch.setattr(os, "open", recorded)
    return opened


def _count(home, table: str) -> int:
    (count,), = home.rows(sql=f"SELECT COUNT(*) FROM {table}")  # noqa: S608 (a table this module names)
    return count


def _dated(file: Path, at: datetime) -> Path:
    os.utime(file, (at.timestamp(), at.timestamp()))
    return file


def _url(page_id: str) -> str:
    return f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}"


def _file_response(client, *, page_id: str, path: str):
    return client.get(f"{_url(page_id)}/files/{quote(path)}")


@pytest.fixture
def listed(folder_api, factory_home, factory_work_item_project, notes) -> Callable[..., dict[str, str]]:  # noqa: F811
    """Put files in the project's own Library folder and list them, by the Save the first time and by Look for new
    files after it. Answers each page's id by its path."""

    def put_and_list(files: dict[str, bytes]) -> dict[str, str]:
        for path, data in files.items():
            _put(folder=notes, path=path, body=data)
        saved = folder_api.get(f"/api/v1/factory/projects/{factory_work_item_project}/library-folder").json()["folder"]
        if saved is None:
            response = _save(folder_api, project_id=factory_work_item_project, folder=notes)
        else:
            response = _look(folder_api, project_id=factory_work_item_project)
        assert response.status_code == 200, response.text
        pages = _pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)
        return {path: page.page_id for path, page in pages.items()}

    return put_and_list


# --- The listing ---------------------------------------------------------------


def test_a_save_lists_each_image_suffix_in_any_case_by_its_whole_name_and_skips_what_it_skips_for_a_note(
    folder_api, factory_home, factory_work_item_project, notes, tmp_path,  # noqa: F811
):
    for path, data in {**IMAGES, "plan.md": b"# Plan\n"}.items():
        _dated(_put(folder=notes, path=path, body=data), datetime(2026, 12, 4, 9, 30, tzinfo=UTC))
    for path in (".hidden.png", ".git/shot.png", "node_modules/pkg/logo.png", "_cowork-factory/wt/shot.png",
                 "chart.svg", "photo.avif", "shot.png.bak", "png"):
        _put(folder=notes, path=path, body=PNG)
    if sys.platform != "win32":
        elsewhere = _put(folder=tmp_path / "elsewhere", path="secret.png", body=PNG)
        (notes / "linked.png").symlink_to(elsewhere)
        (notes / "linked folder").symlink_to(elsewhere.parent)

    saved = _save(folder_api, project_id=factory_work_item_project, folder=notes).json()

    assert (saved["listed"], saved["unlisted_files"], saved["skipped_files"]) == (len(IMAGES) + 1, 0, [])
    pages = _pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)
    assert sorted(pages) == sorted([*IMAGES, "plan.md"])
    assert pages["plan.md"].kind == "source"
    for path in IMAGES:
        page = pages[path]
        assert (page.kind, page.file_origin, page.head_version, page.title) == (
            "image", "folder", 0, path.rsplit("/", 1)[-1],
        )
        assert page.read_at is not None
        assert page.updated_at == datetime(2026, 12, 4, 9, 30, tzinfo=UTC)
        assert library.stored_file_stamp(page=page) == _stamp(notes / path)


def test_look_for_new_files_and_the_start_listing_each_add_a_new_image(
    listed, factory_home, factory_work_item_project, notes,  # noqa: F811
):
    listed({"first.png": PNG})
    assert set(listed({"looked.png": PNG})) == {"first.png", "looked.png"}
    _put(folder=notes, path="started.png", body=PNG)

    library_folder.list_library_folders_at_start(db_uri=factory_home.db_uri)

    pages = _pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)
    assert {path: page.kind for path, page in pages.items()} == dict.fromkeys(
        ("first.png", "looked.png", "started.png"), "image",
    )


@pytest.mark.parametrize("ignored", [False, True])
def test_a_pasted_image_the_save_copies_into_the_folder_lists_at_that_save_unless_it_is_ignored(
    folder_api, factory_home, factory_work_item_project, notes, ignored,  # noqa: F811
):
    """The Save copies the image after it walked the folder, so only a second walk finds it."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    pasted = _paste(folder_api, page_id=_store_page(db_uri=db_uri, project_id=project), data=PNG)
    _put(folder=notes, path="plan.md", body=b"# Plan\n")
    if ignored:
        _put(folder=notes, path=".gitignore", body=b"images/\n")

    saved = _save(folder_api, project_id=project, folder=notes).json()

    assert (notes / pasted["path"]).read_bytes() == PNG
    assert (pasted["path"] in _pages(db_uri=db_uri, project_id=project)) == (not ignored)
    assert (saved["listed"], saved["run"]["total"]) == ((1, 1) if ignored else (2, 2))
    assert _look(folder_api, project_id=project).json()["listed"] == 0


def test_no_listing_start_check_index_pass_level_read_or_open_opens_an_image(
    listed, folder_api, factory_home, factory_work_item_project, notes, monkeypatch,  # noqa: F811
):
    """The start check here finds one image replaced while the sidecar was down, so its stamp differs, and it still
    opens none. That image's date follows its file."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    opened = _opened_images(monkeypatch)

    pages = listed({**IMAGES, "note.png": TEXT, "plan.md": b"# Plan\n"})
    listed({"later.png": PNG})
    replaced = _dated(_put(folder=notes, path="Shot.PNG", body=PNG + b"!"), datetime(2026, 12, 9, tzinfo=UTC))
    library_folder.list_library_folders_at_start(db_uri=db_uri)
    library.capture_outside_edits(db_uri=db_uri)
    library_text_index.index_page_texts(db_uri=db_uri)
    for kind in ("source", "image"):
        params = {"project_id": project, "kind": kind}
        assert folder_api.get(FACTORY_LIBRARY_FOLDER_TREE_PATH, params=params).status_code == 200
    assert folder_api.get(_url(pages["note.png"])).status_code == 200

    assert opened == [], "a step that lists, checks, indexes or shows a level opened an image"
    shot = _page(db_uri=db_uri, page_id=pages["Shot.PNG"])
    assert shot.updated_at == datetime(2026, 12, 9, tzinfo=UTC)
    assert library.stored_file_stamp(page=shot) == _stamp(replaced)
    assert _count(factory_home, "page_versions") == 0
    # The recorder does see an image's open, which only the file route makes.
    assert _file_response(folder_api, page_id=pages["Shot.PNG"], path="Shot.PNG").status_code == 200
    assert [Path(name).name for name in opened] == ["Shot.PNG"]


def test_images_past_their_own_limit_are_named_and_every_note_still_lists(
    folder_api, factory_home, factory_work_item_project, notes, monkeypatch,  # noqa: F811
):
    """The two limits never count each other's files: five images are over theirs and count nothing toward the
    Markdown limit of three, which the three notes meet exactly. An image over the size a note may have lists."""
    monkeypatch.setattr(library_folder, "LIBRARY_FOLDER_IMAGE_LIMIT", 2)
    monkeypatch.setattr(library_folder, "LIBRARY_FOLDER_FILE_LIMIT", 3)
    monkeypatch.setattr(library, "LIBRARY_MAX_BODY_BYTES", 8)
    images = {f"a/{index}.png" for index in range(5)}
    for path in images:
        _put(folder=notes, path=path, body=PNG)
    for path, body in {"a/one.md": b"# One\n", "z/two.md": b"# Two\n", "z/zz huge.md": b"# Past the limit\n"}.items():
        _put(folder=notes, path=path, body=body)

    saved = _save(folder_api, project_id=factory_work_item_project, folder=notes).json()

    pages = _pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)
    taken = {path for path, page in pages.items() if page.kind == "image"}
    assert (len(taken), set(pages) - taken) == (2, {"a/one.md", "z/two.md"})
    assert (saved["over_limit"], saved["listed"], saved["unlisted_files"]) == (None, 4, 4)
    # The image limit's files come last, so they never push another reason out of a capped list.
    assert saved["skipped_files"] == [
        {"path": "z/zz huge.md", "reason": "too_large"},
        *({"path": path, "reason": "too_many_images"} for path in sorted(images - taken)),
    ]
    monkeypatch.setattr(library_folder, "LIBRARY_SKIPPED_FILES_LIMIT", 2)
    look = _look(folder_api, project_id=factory_work_item_project).json()
    assert look["unlisted_files"] == 4
    assert [file["reason"] for file in look["skipped_files"]] == ["too_large", "too_many_images"]


def test_a_listed_image_a_new_one_pushes_past_the_limit_keeps_its_page_and_the_new_one_is_left_out(
    listed, folder_api, factory_home, factory_work_item_project, notes, monkeypatch,  # noqa: F811
):
    """The walk visits ``a`` before ``b``, so the new image takes a place under the limit and one of the listed two
    falls past it."""
    monkeypatch.setattr(library_folder, "LIBRARY_FOLDER_IMAGE_LIMIT", 2)
    kept = listed({"b/one.png": PNG, "b/two.png": PNG})
    assert set(kept) == {"b/one.png", "b/two.png"}
    _put(folder=notes, path="a/new.png", body=PNG)

    look = _look(folder_api, project_id=factory_work_item_project).json()

    assert (look["listed"], look["unlisted_files"], look["skipped_files"]) == (
        0, 1, [{"path": "a/new.png", "reason": "too_many_images"}],
    )
    pages = _pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)
    assert {path: page.page_id for path, page in pages.items()} == kept


def test_the_ignore_files_name_images_as_they_name_notes(
    listed, factory_home, factory_work_item_project, notes, monkeypatch,  # noqa: F811
):
    """An ignored image neither lists nor counts toward the image limit, and one a listing made a page for goes once
    the ignore files name it, while its file stays."""
    monkeypatch.setattr(library_folder, "LIBRARY_FOLDER_IMAGE_LIMIT", 3)
    _put(folder=notes, path=".gitignore", body=b"build/\n*.tmp.png\n")
    kept = listed({
        "build/out.png": PNG, "a.tmp.png": PNG, "keep.png": PNG, "raw/scan.png": PNG, "drop.webp": WEBP,
    })
    assert set(kept) == {"keep.png", "raw/scan.png", "drop.webp"}

    left = listed({".coworkignore": b"raw/\n/drop.webp\n"})

    assert left == {"keep.png": kept["keep.png"]}
    assert ((notes / "raw/scan.png").read_bytes(), (notes / "drop.webp").read_bytes()) == (PNG, WEBP)


@pytest.mark.parametrize(("path", "kind", "body"), [
    ("shot.png", "source", None), ("plan.md", "image", None), ("shot.PNG", "user_story", None),
    # A body would become version 1, which an image never has.
    ("shot.png", "image", TEXT),
])
def test_a_listing_pairs_an_images_kind_with_an_images_suffix_and_no_body(
    listed, factory_home, factory_work_item_project, path, kind, body,
):
    listed({"first.md": b"# First\n"})
    at = datetime.now(UTC)

    with pytest.raises(LibraryError) as refused, write_transaction(db_uri=factory_home.db_uri) as session:
        library.list_folder_file_in_transaction(
            session=session, owner_user_id=OWNER, project_id=factory_work_item_project, path=path, kind=kind,
            title=path, body=body, changed_at=at, at=at,
        )

    assert refused.value.code == "invalid_argument"
    assert _count(factory_home, "page_versions") == 0
    assert set(_pages(db_uri=factory_home.db_uri, project_id=factory_work_item_project)) == {"first.md"}


# --- No version, and no words ----------------------------------------------------


@pytest.mark.parametrize("on_disk", ["there", "missing"])
def test_nothing_ever_makes_a_version_of_an_image_though_its_file_holds_text(
    listed, factory_home, notes, on_disk, monkeypatch,  # noqa: F811
):
    """The file holds valid UTF-8 text, so only the guard keeps it from becoming version 1. The check before a read
    takes no writer, which another process may hold."""
    db_uri = factory_home.db_uri
    page_id = listed({"note.png": TEXT})["note.png"]
    if on_disk == "missing":
        (notes / "note.png").unlink()

    def no_write(**_):
        raise AssertionError("a check of an image took the writer")

    with monkeypatch.context() as patch:
        patch.setattr(library, "write_transaction", no_write)
        assert library.check_page_file(db_uri=db_uri, page_id=page_id) == "not_text"
    attempts = {
        "read": lambda: library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id),
        "save": lambda: library.save_page_version(
            db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, base_version=0, markdown="Typed text.\n", summary=None,
            save_id=str(uuid4()),
        ),
        "restore file": lambda: library.restore_page_file(
            db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, confirmed=True,
        ),
    }
    refusals = {}
    for name, attempt in attempts.items():
        with pytest.raises(LibraryError) as refused:
            attempt()
        refusals[name] = refused.value.code
    # No save has a version of an image to start from, so it refuses before it looks at the file.
    assert refusals == {
        "read": "page_file_not_text", "save": "invalid_argument", "restore file": "page_file_not_text",
    }

    assert _page(db_uri=db_uri, page_id=page_id).head_version == 0
    assert (_count(factory_home, "page_versions"), _count(factory_home, "page_blobs")) == (0, 0)
    assert (notes / "note.png").exists() == (on_disk == "there")


def test_the_index_pass_leaves_images_out_and_search_finds_one_by_its_name_alone(
    listed, folder_api, factory_home,  # noqa: F811
):
    pages = listed({"note.png": TEXT, "kingfisher.md": TEXT})

    library_text_index.index_page_texts(db_uri=factory_home.db_uri)

    assert factory_home.rows(sql="SELECT page_id FROM library_page_texts") == [(pages["kingfisher.md"],)]

    def found(q: str) -> list[str]:
        response = folder_api.get(FACTORY_SEARCH_PATH, params={"q": q})
        assert response.status_code == 200, response.text
        return [hit["id"] for hit in response.json()["results"] if hit["type"] == "page"]

    assert found("Words") == [pages["kingfisher.md"]]
    assert found("note.png") == [pages["note.png"]]


def test_search_answers_every_note_before_any_image_under_its_limit(listed, folder_api, notes):  # noqa: F811
    """30 images newer than both notes match the same word. The limit of 25 keeps both notes, first, and fills with
    images, newest first."""
    old = datetime(2026, 12, 1, tzinfo=UTC)
    for index, path in enumerate(("shot list.md", "shot plan.md")):
        _dated(_put(folder=notes, path=path, body=b"# Kept\n"), old + timedelta(minutes=index))
    for index in range(30):
        _dated(_put(folder=notes, path=f"shot {index:02}.png", body=PNG), old + timedelta(days=1, minutes=index))
    listed({})

    response = folder_api.get(FACTORY_SEARCH_PATH, params={"q": "shot"})

    hits = [hit for hit in response.json()["results"] if hit["type"] == "page"]
    assert [hit["title"] for hit in hits] == [
        "shot plan", "shot list", *(f"shot {index:02}.png" for index in range(29, 6, -1)),
    ]


# --- What the window reads ---------------------------------------------------------


def test_the_window_opens_an_image_as_version_0_with_no_text_and_the_state_of_its_file(
    listed, folder_api, notes, tmp_path,  # noqa: F811
):
    page_id = listed({"ui/note.png": TEXT})["ui/note.png"]

    def opened() -> tuple:
        page = folder_api.get(_url(page_id))
        assert page.status_code == 200, page.text
        body = page.json()
        assert (body["kind"], body["title"], body["version"], body["head_version"], body["body_markdown"]) == (
            "image", "note.png", 0, 0, "",
        )
        return body["file_state"], body["file_missing"], body["file_link"]

    assert opened() == ("ok", False, False)
    (notes / "ui/note.png").unlink()
    assert opened() == ("missing", True, False)
    if sys.platform != "win32":
        (notes / "ui/note.png").symlink_to(_put(folder=tmp_path / "elsewhere", path="shot.png", body=PNG))
        assert opened() == ("link", False, True)


def test_version_0_marks_an_image_read(listed, folder_api, factory_home):  # noqa: F811
    page_id = listed({"shot.png": PNG})["shot.png"]
    assert folder_api.post(f"{_url(page_id)}/unread").status_code == 204
    assert _page(db_uri=factory_home.db_uri, page_id=page_id).read_at is None

    assert folder_api.post(f"{_url(page_id)}/read", json={"version": 0}).status_code == 204

    assert _page(db_uri=factory_home.db_uri, page_id=page_id).read_at is not None


def test_the_list_holds_an_image_only_in_archived_in_reminders_or_when_asked_for(
    listed, folder_api, factory_work_item_project,  # noqa: F811
):
    pages = listed({"plan.md": b"# Plan\n", "shown.png": PNG, "archived.png": PNG, "later.png": PNG})

    def ids(**params) -> set[str]:
        response = folder_api.get(
            FACTORY_LIBRARY_PAGES_PATH, params={"project_id": factory_work_item_project, **params},
        )
        assert response.status_code == 200, response.text
        return {page["page_id"] for page in response.json()["pages"]}

    assert folder_api.delete(_url(pages["archived.png"])).status_code == 204
    reminder = folder_api.post(f"{FACTORY_LIBRARY_PAGES_PATH}/actions", json={
        "request_id": str(uuid4()), "project_id": factory_work_item_project, "action": "remind",
        "until": (datetime.now(UTC) + timedelta(days=3)).isoformat(),
        "pages": [{"page_id": pages["later.png"], "head_version": 0}],
    })
    assert reminder.status_code == 200, reminder.text

    assert ids() == {pages["plan.md"]}
    assert ids(q="shown") == set()
    assert ids(kind="source") == {pages["plan.md"]}
    assert ids(include_trashed=True) == {pages["plan.md"], pages["archived.png"]}
    assert ids(include_reminded=True) == {pages["plan.md"], pages["later.png"]}
    assert ids(kind="image") == {pages["shown.png"]}
    assert ids(path="shown.png") == {pages["shown.png"]}


def test_the_agents_library_answers_no_image(listed, factory_home, factory_work_item_project):
    page_id = listed({"note.png": TEXT})["note.png"]

    with pytest.raises(LibraryError) as refused:
        library.get_agent_page(
            db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=factory_work_item_project, page_id=page_id,
            session_id="start-12", work_item_id=None, coordinator=True,
        )

    assert refused.value.code == "not_found"
    # ``library_write`` and the kinds its refusal names read this tuple.
    assert "image" not in PAGE_KINDS


# --- An image's own file ------------------------------------------------------------


@pytest.mark.parametrize("path", list(IMAGES))
def test_an_images_page_serves_its_own_file(listed, folder_api, path):  # noqa: F811
    page_id = listed(IMAGES)[path]

    response = _file_response(folder_api, page_id=page_id, path=path)

    assert (response.status_code, response.content) == (200, IMAGES[path])
    assert response.headers["content-type"] == {
        PNG: "image/png", JPEG: "image/jpeg", GIF: "image/gif", WEBP: "image/webp",
    }[IMAGES[path]]
    for name, value in PAGE_IMAGE_HEADERS.items():
        assert response.headers[name] == value


def test_an_images_page_serves_no_other_path(listed, folder_api):  # noqa: F811
    """Each path but the last names an image that is there, which a note's page would serve."""
    pages = listed({"ui/shot.png": PNG, "ui/other.png": PNG, "top.png": PNG, "plan.md": b"# Plan\n"})
    assert _file_response(folder_api, page_id=pages["plan.md"], path="ui/other.png").status_code == 200

    for path in ("ui/other.png", "top.png", "ui//shot.png", "shot.png", "plan.md"):
        refused = _file_response(folder_api, page_id=pages["ui/shot.png"], path=path)
        assert (refused.status_code, refused.json()) == (404, {"detail": "not_found"}), path


def test_an_images_file_is_404_for_another_owner_and_once_archived_or_gone(
    listed, folder_api, notes, monkeypatch,  # noqa: F811
):
    pages = listed({"archived.png": PNG, "gone.png": PNG, "shown.png": PNG})
    assert folder_api.delete(_url(pages["archived.png"])).status_code == 204
    (notes / "gone.png").unlink()

    for path in ("archived.png", "gone.png"):
        assert _file_response(folder_api, page_id=pages[path], path=path).status_code == 404, path
    assert _file_response(folder_api, page_id=pages["shown.png"], path="shown.png").status_code == 200
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "someone-else")
    assert _file_response(folder_api, page_id=pages["shown.png"], path="shown.png").status_code == 404
    assert folder_api.get(_url(pages["shown.png"])).status_code == 404


@POSIX_ONLY
def test_an_images_file_replaced_by_a_link_is_404(listed, folder_api, notes, tmp_path):  # noqa: F811
    page_id = listed({"ui/shot.png": PNG})["ui/shot.png"]
    elsewhere = _put(folder=tmp_path / "elsewhere", path="shot.png", body=PNG)
    (notes / "ui/shot.png").unlink()
    (notes / "ui/shot.png").symlink_to(elsewhere)
    assert _file_response(folder_api, page_id=page_id, path="ui/shot.png").status_code == 404

    (notes / "ui/shot.png").unlink()
    (notes / "ui").rmdir()
    (notes / "ui").symlink_to(elsewhere.parent)
    assert _file_response(folder_api, page_id=page_id, path="ui/shot.png").status_code == 404


@PERMISSION_BITS
@pytest.mark.parametrize(("locked", "file_state"), [("ui/shot.png", "ok"), ("ui", "unreadable")])
def test_an_image_the_sidecar_may_not_read_is_404_and_its_page_never_calls_it_missing(
    listed, folder_api, notes, locked, file_state,  # noqa: F811
):
    """The page looks the file up and opens nothing, so it can't tell that the file's own bits keep the sidecar out,
    and a folder it may not search is ``unreadable``. A deleted image answers ``missing`` instead."""
    page_id = listed({"ui/shot.png": PNG})["ui/shot.png"]
    entry = notes / locked
    mode = stat.S_IMODE(entry.stat().st_mode)
    entry.chmod(0o000)
    try:
        page, file = folder_api.get(_url(page_id)), _file_response(folder_api, page_id=page_id, path="ui/shot.png")
    finally:
        entry.chmod(mode)

    assert (page.status_code, page.json()["file_state"], page.json()["file_missing"]) == (200, file_state, False)
    assert (file.status_code, file.json()) == (404, {"detail": "not_found"})


def test_an_image_whose_path_no_library_folder_holds_is_404_and_unreadable(
    listed, folder_api, factory_home, factory_work_item_project,  # noqa: F811
):
    """The project's folder row is gone, and the store's own Library folder holds no image page."""
    page_id = listed({"ui/shot.png": PNG})["ui/shot.png"]
    with write_transaction(db_uri=factory_home.db_uri) as session:
        session.delete(session.get(FactoryProjectLibraryFolder, UUID(factory_work_item_project)))

    assert folder_api.get(_url(page_id)).json()["file_state"] == "unreadable"
    assert _file_response(folder_api, page_id=page_id, path="ui/shot.png").status_code == 404


@pytest.mark.parametrize("data", [TEXT, SVG, AVIF, b""], ids=["text", "svg", "avif", "empty"])
def test_a_file_named_png_whose_bytes_are_no_such_image_is_415(listed, folder_api, data):  # noqa: F811
    page_id = listed({"note.png": data})["note.png"]

    refused = _file_response(folder_api, page_id=page_id, path="note.png")

    assert (refused.status_code, refused.json()) == (415, {"detail": {"error": "unsupported_image"}})


def test_an_image_over_10_mib_lists_and_its_file_is_413(listed, folder_api):  # noqa: F811
    at_the_limit = PNG + bytes(LIBRARY_MAX_FILE_BYTES - len(PNG))
    pages = listed({"huge.png": at_the_limit + b"!", "limit.png": at_the_limit})

    refused = _file_response(folder_api, page_id=pages["huge.png"], path="huge.png")

    assert (refused.status_code, refused.json()) == (
        413, {"detail": {"error": "too_large", "max_bytes": LIBRARY_MAX_FILE_BYTES}},
    )
    assert _file_response(folder_api, page_id=pages["limit.png"], path="limit.png").status_code == 200


@POSIX_ONLY
@pytest.mark.parametrize("path", ["Is this right?.png", 'a "b" <c>|d*.png'])
def test_an_image_whose_name_windows_refuses_opens_where_the_volume_holds_it(listed, folder_api, path):  # noqa: F811
    page_id = listed({path: PNG})[path]

    response = _file_response(folder_api, page_id=page_id, path=path)

    assert (response.status_code, response.content) == (200, PNG)


# --- A change on disk -------------------------------------------------------------


def test_the_image_revision_follows_a_same_size_replacement_that_keeps_the_date(
    listed, folder_api, notes, monkeypatch,  # noqa: F811
):
    page_id = listed({"shot.png": PNG})["shot.png"]
    path = notes / "shot.png"
    original = path.stat()
    before = folder_api.get(_url(page_id)).json()
    assert before["image_revision"]
    assert folder_api.get(_url(page_id)).json()["image_revision"] == before["image_revision"]

    replacement = notes / "replacement"
    replacement.write_bytes(PNG[:-1] + bytes([PNG[-1] ^ 1]))
    os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
    replacement.replace(path)
    opened = _opened_images(monkeypatch)
    after = folder_api.get(_url(page_id)).json()
    assert after["updated_at"] == before["updated_at"]
    assert after["image_revision"] != before["image_revision"]
    assert after["version"] == 0
    path.unlink()
    missing = folder_api.get(_url(page_id)).json()
    assert missing["file_state"] == "missing"
    assert "image_revision" not in missing
    assert opened == []


def test_open_and_look_refresh_image_dates_without_a_watcher(
    listed, factory_home, factory_work_item_project, folder_api, notes, monkeypatch,  # noqa: F811
):
    """No watcher notification arrives. Open gets a live date and Look also updates the stored sort key."""
    page_id = listed({"shot.png": PNG})["shot.png"]
    db_uri = factory_home.db_uri
    file = notes / "shot.png"
    prior = _page(db_uri=db_uri, page_id=page_id).updated_at.replace(microsecond=0)
    opened = _opened_images(monkeypatch)
    for at in (prior + timedelta(days=1), prior - timedelta(days=1)):
        _dated(file, at)
        detail = folder_api.get(_url(page_id)).json()
        assert datetime.fromisoformat(detail["updated_at"]) == at
        assert _look(folder_api, project_id=factory_work_item_project).json()["listed"] == 0
        page = _page(db_uri=db_uri, page_id=page_id)
        assert page.updated_at == at
        assert library.stored_file_stamp(page=page) == _stamp(file)
        assert folder_api.get(_url(page_id)).json()["image_revision"] == detail["image_revision"]
    assert opened == []
    assert _count(factory_home, "page_versions") == 0


@pytest.mark.skipif(os.name != "posix", reason="Uses a second hard link on case-sensitive volumes")
def test_look_refreshes_an_image_after_a_case_only_rename(
    listed, factory_home, factory_work_item_project, folder_api, notes,  # noqa: F811
):
    page_id = listed({"Čas.png": PNG})["Čas.png"]
    db_uri = factory_home.db_uri
    at = _page(db_uri=db_uri, page_id=page_id).updated_at.replace(microsecond=0) + timedelta(days=1)
    os.rename(notes / "Čas.png", notes / "čas.png")
    if not os.path.lexists(notes / "Čas.png"):
        os.link(notes / "čas.png", notes / "Čas.png")
    _dated(notes / "čas.png", at)
    assert _look(folder_api, project_id=factory_work_item_project).json()["listed"] == 0
    assert _page(db_uri=db_uri, page_id=page_id).updated_at == at


@pytest.mark.sqlite_only
def test_the_watcher_dates_a_replaced_image_marks_a_deleted_one_missing_and_reads_neither(
    watched_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """Each change tells an open Library, which then asks for the picture again, though the image is over the size a
    note may have. A look that finds nothing changed tells it nothing. A link in the image's place never dates its
    page."""
    monkeypatch.setattr(library, "LIBRARY_MAX_BODY_BYTES", 8)
    home = watched_home
    folder = _own_folder(db_uri=home.db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    file = _put(folder=folder, path="ui/shot.png", body=TEXT)
    library_folder.list_library_folder(
        db_uri=home.db_uri, project_id=UUID(factory_work_item_project), owner_user_id=OWNER,
    )
    page_id = _pages(db_uri=home.db_uri, project_id=factory_work_item_project)["ui/shot.png"].page_id
    watcher = _configured(home=home, monkeypatch=monkeypatch)
    told: list[str] = []
    monkeypatch.setattr(notifier_for(db_uri=home.db_uri), "publish_state_change", lambda: told.append("state"))
    opened = _opened_images(monkeypatch)

    def looked() -> LibraryPageRow:
        told.clear()
        watcher._process(changes={(library_watcher.Change.modified, os.fspath(file))})
        return _page(db_uri=home.db_uri, page_id=page_id)

    for hour in (8, 9):
        _edit(file=file, body=TEXT + f"Replaced at {hour}.\n".encode())
        replaced_at = datetime(2026, 12, 10, hour, 0, tzinfo=UTC)
        _dated(file, replaced_at)
        page = looked()
        assert (page.updated_at, page.head_version, library.stored_file_stamp(page=page)) == (
            replaced_at, 0, _stamp(file),
        )
        assert told == ["state"]
        looked()
        assert told == []

    file.unlink()
    page = looked()
    assert (page.updated_at, library.stored_file_stamp(page=page)) == (replaced_at, None)
    assert (told, watcher.page_states[page_id]) == (["state"], "missing")
    shown = library.get_window_page(db_uri=home.db_uri, owner_user_id=OWNER, page_id=page_id)
    assert (shown.file_state, shown.file_missing) == ("missing", True)

    _dated(_put(folder=folder, path="ui/shot.png", body=TEXT), replaced_at)
    looked()
    assert told == ["state"]

    if sys.platform != "win32":
        elsewhere = _put(folder=tmp_path / "elsewhere", path="shot.png", body=PNG)
        file.unlink()
        file.symlink_to(elsewhere)
        page = looked()
        assert (told, watcher.page_states[page_id], page.updated_at) == (["state"], "link", replaced_at)
    assert opened == []
    assert _count(home, "page_versions") == 0


# --- Archive, Undo, Restore and Delete ---------------------------------------------


def test_archive_undo_restore_and_delete_leave_an_images_file_as_it_is(
    listed, folder_api, factory_home, factory_work_item_project, notes,  # noqa: F811
):
    project = factory_work_item_project
    page_id = listed({"ui/shot.png": PNG})["ui/shot.png"]
    file = notes / "ui/shot.png"
    before = _stamp(file)

    def level_images() -> int:
        return folder_api.get(FACTORY_LIBRARY_FOLDER_TREE_PATH, params={"project_id": project}).json()["images"]

    request_id = str(uuid4())
    actions = f"{FACTORY_LIBRARY_PAGES_PATH}/actions"
    archived = folder_api.post(actions, json={
        "request_id": request_id, "project_id": project, "action": "trash",
        "pages": [{"page_id": page_id, "head_version": 0}],
    })
    assert (archived.status_code, archived.json()["changed_page_ids"]) == (200, [page_id]), archived.text
    assert (level_images(), _stamp(file)) == (0, before)
    undone = folder_api.post(f"{actions}/{request_id}/undo", json={"project_id": project})
    assert (undone.status_code, undone.json()["changed_page_ids"]) == (200, [page_id]), undone.text
    assert (level_images(), _stamp(file)) == (1, before)

    assert folder_api.delete(_url(page_id)).status_code == 204
    assert folder_api.post(f"{_url(page_id)}/restore").status_code == 204
    assert (level_images(), _stamp(file)) == (1, before)

    assert folder_api.delete(_url(page_id)).status_code == 204
    deleted = folder_api.post(f"{_url(page_id)}/delete", json={"keep_file": True})
    assert deleted.status_code == 204, deleted.text
    assert (file.read_bytes(), _stamp(file)) == (PNG, before)
    assert _pages(db_uri=factory_home.db_uri, project_id=project) == {}
    # A deleted image stays unlisted, as a deleted note does.
    assert _look(folder_api, project_id=project).json()["listed"] == 0
