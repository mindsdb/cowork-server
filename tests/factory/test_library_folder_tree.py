"""The Library list's folder group: a project's own Library folder read one
level at a time (``GET /library/folder-tree``), and the list route's
``folder_tree`` and ``path`` reads beside it."""

import base64
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import event
from sqlalchemy.dialects import sqlite

from cowork.factory import library, library_folder_tree
from cowork.factory.contract import (
    FACTORY_LIBRARY_FOLDER_TREE_PATH,
    FACTORY_LIBRARY_PAGES_PATH,
    LIBRARY_FOLDER_LEVEL_MAX,
    LIBRARY_FOLDER_LEVEL_PART,
)
from cowork.factory.library_action_contracts import LibraryActionPage, LibraryActionRequest
from cowork.factory.library_actions import apply_action
from cowork.factory.library_contracts import FolderLevel, NameFolding, PageListItem
from cowork.factory.models import LibraryPageRow
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item
from cowork.factory.write_path import _engines_for, write_transaction
from tests.factory.conftest import _set_folder
from tests.factory.test_library_own_folder_files import _pending
from tests.factory.test_library_project_folder import OWNER, PNG, _list_file, _put, _row, _store_page

#: The day the tests' pages last changed, before each one's own offset.
DAY = datetime(2026, 12, 4, 9, 30, tzinfo=UTC)


@dataclass(frozen=True)
class Own:
    """A project whose Library folder is a folder of the person's own."""

    db_uri: str
    project_id: str
    folder: Path
    #: How the folder's volume compares names, as its Save found it.
    names: NameFolding


def _own(*, factory_home, project_id: str, folder: Path, names: NameFolding = NameFolding()) -> Own:
    folder.mkdir(parents=True)
    _set_folder(db_uri=factory_home.db_uri, project_id=project_id, folder=folder, names=names)
    return Own(db_uri=factory_home.db_uri, project_id=project_id, folder=folder, names=names)


@pytest.fixture
def own(factory_home, factory_work_item_project, tmp_path) -> Own:
    """A project with its own Library folder on a volume that folds case and normalization, as APFS does."""
    return _own(factory_home=factory_home, project_id=factory_work_item_project, folder=tmp_path / "Team notes")


def _listed(own: Own, path: str, *, minutes: int = 0, unread: bool = False, kind: str = "source") -> str:
    """A file the person keeps at ``path``, and the page a listing made for it, last changed ``minutes`` after DAY."""
    body = f"# {path}\n".encode()
    _put(folder=own.folder, path=path, body=body)
    page_id = _list_file(
        db_uri=own.db_uri, project_id=own.project_id, path=path, body=body, kind=kind,
        changed_at=DAY + timedelta(minutes=minutes),
    )
    if unread:
        library.set_page_read_state(db_uri=own.db_uri, owner_user_id=OWNER, page_id=page_id, opened_version=None)
    return page_id


def _many(
    own: Own, paths: Sequence[str], *, at: Callable[[int], datetime], unread: Callable[[int], bool], kind: str = "source",
) -> list[str]:
    """A folder group page for each of ``paths``, stored in one write as a listing stores it, with no file."""
    with write_transaction(db_uri=own.db_uri) as session:
        pages = []
        for index, path in enumerate(paths):
            page = library._new_page(
                owner_user_id=OWNER, project_id=own.project_id, work_item_id=None, title=path, kind=kind,
                at=at(index), path=path, file_origin="folder", names=own.names,
            )
            page.head_version = 0 if kind == "image" else 1
            page.read_at = None if unread(index) else at(index)
            pages.append(page)
        session.add_all(pages)
        return [page.page_id for page in pages]


def _remind(own: Own, page_id: str) -> None:
    apply_action(db_uri=own.db_uri, owner=OWNER, request=LibraryActionRequest(
        request_id=uuid4(), project_id=own.project_id, action="remind", until=datetime.now(UTC) + timedelta(days=3),
        pages=[LibraryActionPage(page_id=page_id, head_version=_row(db_uri=own.db_uri, page_id=page_id).head_version)],
    ))


def _pages(own: Own, **filters) -> list[PageListItem]:
    return library.list_pages(db_uri=own.db_uri, owner_user_id=OWNER, project_id=own.project_id, **filters)


def _ids(pages: Sequence[PageListItem]) -> list[str]:
    return [page.page_id for page in pages]


def _level(client, own: Own, **params) -> FolderLevel:
    response = client.get(FACTORY_LIBRARY_FOLDER_TREE_PATH, params={"project_id": own.project_id, **params})
    assert response.status_code == 200, response.text
    return FolderLevel.model_validate(response.json())


def _refusal(client, own: Own, **params) -> tuple[int, object]:
    response = client.get(FACTORY_LIBRARY_FOLDER_TREE_PATH, params={"project_id": own.project_id, **params})
    return response.status_code, response.json()["detail"]


def _counts(level: FolderLevel) -> dict[str, tuple[str, int, int]]:
    return {node.name: (node.path, node.total, node.unread) for node in level.folders}


def _library_logs(caplog) -> list[str]:
    """The event of each record the Library logged, as a publish that fails logs one."""
    return [record.event for record in caplog.records if record.name == library.__name__]


def _sort_key(page: PageListItem) -> tuple[bool, datetime, str]:
    """A level part's order: unread first, then the newest change, then the larger page id, as a descending sort."""
    return page.read_at is None, page.updated_at, page.page_id


# --- The list's folder_tree read ----------------------------------------------


def test_the_list_with_folder_tree_leaves_out_exactly_the_folder_groups_pages(own):
    """The folder group holds the folder's listed Sources with no work item
    and no reminder. Cowork's own Sources, the handed-over project pages, an
    archived or a reminded folder Source and one on a work item stay in the
    list, and without the flag the list is as it was."""
    tree = {_listed(own, "Inbox.md", minutes=1), _listed(own, "notes/plan.md", minutes=2)}
    intake = _store_page(db_uri=own.db_uri, project_id=own.project_id, kind="source")
    handed_over = [_listed(own, f"{kind}.md", minutes=3, kind=kind) for kind in ("readme", "context", "state", "log")]
    archived = _listed(own, "old/gone.md", minutes=4)
    library.trash_page(db_uri=own.db_uri, owner_user_id=OWNER, page_id=archived)
    reminded = _listed(own, "later.md", minutes=5)
    _remind(own, reminded)
    on_item = _listed(own, "item/notes.md", minutes=6)
    item = create_work_item(
        db_uri=own.db_uri, owner_user_id=OWNER, project_id=own.project_id, item=WorkItemCreate(title="Fix the login"),
    )
    with write_transaction(db_uri=own.db_uri) as session:
        session.get(LibraryPageRow, on_item).work_item_id = item.id

    everything = {"include_trashed": True, "include_reminded": True}
    for filters in ({}, everything):
        before = _pages(own, **filters)
        after = _pages(own, folder_tree=True, **filters)
        assert after == [page for page in before if page.page_id not in tree]
        assert tree <= set(_ids(before))
    assert set(_ids(_pages(own, folder_tree=True))) == {intake, *handed_over, on_item, item.findings_page_id}
    assert set(_ids(_pages(own, folder_tree=True, **everything))) == {
        intake, *handed_over, on_item, item.findings_page_id, archived, reminded,
    }


def test_the_list_with_folder_tree_publishes_a_folder_group_pages_pending_write(own):
    page_id = _listed(own, "notes/plan.md")
    _pending(db_uri=own.db_uri, page_id=page_id, body=b"# Plan\n\nThe window's line.\n")

    assert page_id not in _ids(_pages(own, folder_tree=True))
    assert _row(db_uri=own.db_uri, page_id=page_id).pending_version is None
    assert (own.folder / "notes" / "plan.md").read_bytes() == b"# Plan\n\nThe window's line.\n"


def test_the_list_with_folder_tree_leaves_a_pending_write_while_the_folder_is_away(
    factory_home, factory_work_item_project, tmp_path, caplog,
):
    """The list tries no publish of a folder group page while the folder
    is away, so it logs nothing, and the first list after it is back
    publishes it."""
    drive = tmp_path / "Work SSD"
    own = _own(factory_home=factory_home, project_id=factory_work_item_project, folder=drive / "Team notes")
    page_id = _listed(own, "notes/plan.md")
    unplugged = drive.rename(tmp_path / "Work SSD, unplugged")
    _pending(db_uri=own.db_uri, page_id=page_id, body=b"# Plan\n\nThe window's line.\n")

    with caplog.at_level(logging.WARNING, logger=library.__name__):
        _pages(own, folder_tree=True)
    assert _library_logs(caplog) == []
    assert _row(db_uri=own.db_uri, page_id=page_id).pending_version is not None
    unplugged.rename(drive)
    _pages(own, folder_tree=True)
    assert _row(db_uri=own.db_uri, page_id=page_id).pending_version is None


# --- The list's path read ------------------------------------------------------


def _at_path(client, own: Own, path: str, **params) -> list[str]:
    response = client.get(FACTORY_LIBRARY_PAGES_PATH, params={"project_id": own.project_id, "path": path, **params})
    assert response.status_code == 200, response.text
    return [page["page_id"] for page in response.json()["pages"]]


def test_a_path_finds_the_page_there_as_the_folders_volume_compares_names(own, library_api):
    plan = _listed(own, "Notes/Plan.md")
    resume = _listed(own, "Re\u0301sume\u0301.md")
    later = _listed(own, "later.md")
    _remind(own, later)

    assert _at_path(library_api, own, "Notes/Plan.md") == [plan]
    assert _at_path(library_api, own, "notes/PLAN.md") == [plan]
    assert _at_path(library_api, own, "R\u00e9sum\u00e9.md") == [resume]
    # A link finds a folder group page that the folder_tree list leaves out.
    assert _at_path(library_api, own, "Notes/Plan.md", folder_tree=True) == [plan]
    assert _at_path(library_api, own, "Notes/Other.md") == []
    assert _at_path(library_api, own, "Notes") == []
    assert _at_path(library_api, own, "later.md") == []
    assert _at_path(library_api, own, "later.md", include_reminded=True) == [later]


def test_a_path_on_a_volume_that_keeps_case_finds_only_its_own_spelling(
    factory_home, factory_work_item_project, tmp_path, library_api,
):
    own = _own(
        factory_home=factory_home, project_id=factory_work_item_project, folder=tmp_path / "Team notes",
        names=NameFolding(case=False, normalization=True),
    )
    plan = _listed(own, "Notes/Plan.md")
    assert _at_path(library_api, own, "Notes/Plan.md") == [plan]
    assert _at_path(library_api, own, "notes/plan.md") == []


def test_a_path_needs_a_project(own, library_api):
    _listed(own, "Notes/Plan.md")
    response = library_api.get(FACTORY_LIBRARY_PAGES_PATH, params={"path": "Notes/Plan.md"})
    assert (response.status_code, response.json()) == (422, {"detail": "project_required"})


# --- A level ---------------------------------------------------------------------


def test_the_root_counts_the_whole_tree_and_lists_its_own_files_unread_first_then_newest(own, library_api):
    """Two spellings of one folder on a volume that folds case count as one
    folder, named as the first of its pages in key order spells it:
    ``notes/deep/r.md`` before ``Notes/p.md``."""
    old_unread = _listed(own, "a.md", minutes=1, unread=True)
    new_read = _listed(own, "b.md", minutes=9)
    new_unread = _listed(own, "c.md", minutes=5, unread=True)
    old_read = _listed(own, "d.md", minutes=2)
    _listed(own, "Notes/p.md", minutes=3, unread=True)
    _listed(own, "notes/q.md", minutes=4)
    _listed(own, "notes/deep/r.md", minutes=6, unread=True)
    _listed(own, "Archive/2019/s.md", minutes=7)
    _store_page(db_uri=own.db_uri, project_id=own.project_id, kind="source")

    root = _level(library_api, own)

    assert (root.dir, root.folder_name, root.total, root.unread, root.away) == ("", "Team notes", 8, 4, False)
    assert [(node.name, node.path, node.total, node.unread) for node in root.folders] == [
        ("Archive", "Archive", 1, 0), ("notes", "notes", 3, 2),
    ]
    assert _ids(root.pages) == [new_unread, old_unread, new_read, old_read]
    assert root.next is None
    notes = _level(library_api, own, dir="notes")
    assert (notes.dir, notes.total, notes.unread, _counts(notes)) == ("notes", 3, 2, {"deep": ("notes/deep", 1, 1)})
    assert [page.path for page in notes.pages] == ["Notes/p.md", "notes/q.md"]


def test_a_level_on_a_volume_that_keeps_case_holds_each_spelling_apart(
    factory_home, factory_work_item_project, tmp_path, library_api,
):
    own = _own(
        factory_home=factory_home, project_id=factory_work_item_project, folder=tmp_path / "Team notes",
        names=NameFolding(case=False, normalization=True),
    )
    _many(own, ["Notes/p.md", "notes/q.md", "notes/r.md"], at=lambda index: DAY, unread=lambda index: False)
    root = _level(library_api, own)
    assert _counts(root) == {"Notes": ("Notes", 1, 0), "notes": ("notes", 2, 0)}
    assert _level(library_api, own, dir="Notes").total == 1


def test_a_project_with_no_folder_of_its_own_answers_an_empty_level(factory_work_item_project, library_api):
    response = library_api.get(FACTORY_LIBRARY_FOLDER_TREE_PATH, params={"project_id": factory_work_item_project})
    assert response.status_code == 200
    assert response.json() == {
        "dir": "", "folder_name": None, "total": 0, "unread": 0, "images": 0, "away": False, "folders": [], "pages": [],
        "next": None,
    }


# --- Images beside the notes ---------------------------------------------------------


def _image(own: Own, path: str, *, minutes: int = 0) -> str:
    """An image the person keeps at ``path``, and the page a listing made for it, last changed ``minutes`` after DAY."""
    _put(folder=own.folder, path=path, body=PNG)
    return _list_file(
        db_uri=own.db_uri, project_id=own.project_id, path=path, body=None, kind="image",
        changed_at=DAY + timedelta(minutes=minutes),
    )


def test_each_kind_answers_its_own_files_and_folders_and_neither_changes_a_count(own, library_api):
    """A folder with only images is in no answer about notes, and one with only notes in none about images, while
    ``total``, ``unread`` and ``images`` stay the same whichever kind is asked for."""
    note = _listed(own, "plan.md", unread=True)
    older, newer = _image(own, "a.png", minutes=1), _image(own, "b.png", minutes=2)
    library.set_page_read_state(db_uri=own.db_uri, owner_user_id=OWNER, page_id=older, opened_version=None)
    _listed(own, "both/deep/notes.md", unread=True)
    _image(own, "both/deep/shot.png")
    _listed(own, "notes only/n.md")
    _image(own, "images only/deep/shot.png")

    notes, images = (_level(library_api, own, kind=kind) for kind in ("source", "image"))

    assert _level(library_api, own) == notes
    for level in (notes, images):
        assert (level.total, level.unread, level.images) == (3, 2, 4)
    assert [(node.name, node.total, node.unread, node.images) for node in notes.folders] == [
        ("both", 1, 1, 1), ("notes only", 1, 0, 0),
    ]
    assert [(node.name, node.total, node.unread, node.images) for node in images.folders] == [
        ("both", 1, 1, 1), ("images only", 0, 0, 1),
    ]
    assert (_ids(notes.pages), _ids(images.pages)) == ([note], [older, newer])
    assert {page.kind for page in images.pages} == {"image"}


def test_an_images_cursor_reads_the_next_part_of_the_images_alone(own, library_api):
    images = [_image(own, f"{index}.png", minutes=index) for index in range(3)]
    _listed(own, "between.md", minutes=1)

    first = _level(library_api, own, kind="image", limit=2)
    second = _level(library_api, own, kind="image", limit=2, after=first.next)

    assert (_ids(first.pages), _ids(second.pages), second.next) == ([images[2], images[1]], [images[0]], None)


def test_the_notes_answers_are_the_same_with_and_without_images(own, library_api):
    """``notes/a.png`` comes before ``Notes/p.md`` in key order and spells the folder another way, and the folder of
    notes keeps its own spelling."""
    _listed(own, "a.md", minutes=1, unread=True)
    _listed(own, "b.md", minutes=9)
    _listed(own, "Notes/p.md", minutes=3)
    _listed(own, "Notes/deep/q.md", minutes=4, unread=True)
    archived = _listed(own, "old.md")
    library.trash_page(db_uri=own.db_uri, owner_user_id=OWNER, page_id=archived)
    _store_page(db_uri=own.db_uri, project_id=own.project_id, kind="source")

    def answers() -> list:
        levels = [
            _level(library_api, own, **params).model_dump(
                exclude={"images": True, "folders": {"__all__": {"images"}}},
            )
            for params in ({}, {"limit": 1}, {"dir": "notes"}, {"dir": "Notes/deep"}, {"dir": "ui"})
        ]
        everything = {"include_trashed": True, "include_reminded": True}
        lists = [
            _pages(own, **filters)
            for filters in ({}, {"folder_tree": True}, everything, {"folder_tree": True, **everything},
                            {"kinds": ["source"]}, {"unread_only": True}, {"q": "p"})
        ]
        return [*levels, *lists]

    before = answers()
    for path in ("0.png", "zz.png", "notes/a.png", "Notes/deep/p.png", "ui/p.png"):
        _image(own, path, minutes=60)
    assert answers() == before


def _big_folder(own: Own) -> list[str]:
    """450 of the folder's own files in ``big``, every fourth unread, three to
    each change time, each time a microsecond after the one before, and one
    file in a folder below it."""
    _many(own, ["big/below/x.md"], at=lambda index: DAY, unread=lambda index: True)
    return _many(
        own, [f"big/{index:03}.md" for index in range(450)],
        at=lambda index: DAY + timedelta(microseconds=index // 3), unread=lambda index: index % 4 == 0,
    )


def test_a_long_level_answers_in_parts_with_no_repeat_and_no_gap(own, library_api):
    _big_folder(own)
    parts, after = [], None
    while True:
        level = _level(library_api, own, dir="big", **({"after": after} if after else {}))
        parts.append(level.pages)
        assert (level.total, level.unread, _counts(level)) == (451, 114, {"below": ("big/below", 1, 1)})
        after = level.next
        if after is None:
            break
    assert [len(part) for part in parts] == [LIBRARY_FOLDER_LEVEL_PART, LIBRARY_FOLDER_LEVEL_PART, 50]
    pages = [page for part in parts for page in part]
    assert pages == sorted(pages, key=_sort_key, reverse=True)
    assert len(set(_ids(pages))) == 450
    every = _level(library_api, own, dir="big", limit=LIBRARY_FOLDER_LEVEL_MAX)
    assert (every.pages, every.next) == (pages, None)


def test_a_part_boundary_between_two_changes_a_microsecond_apart_keeps_each_page(own, library_api):
    """The cursor's change time binds through the column's own type, so a
    boundary between two pages a microsecond apart, or between two pages of
    one change time, splits them as the order does."""
    _many(
        own, [f"big/{index}.md" for index in range(6)], at=lambda index: DAY + timedelta(microseconds=index // 2),
        unread=lambda index: False,
    )
    every = _ids(_level(library_api, own, dir="big").pages)
    for size in range(1, 6):
        seen, after = [], None
        while True:
            level = _level(library_api, own, dir="big", limit=size, **({"after": after} if after else {}))
            seen += _ids(level.pages)
            if (after := level.next) is None:
                break
        assert seen == every, size


def _rest(client, own: Own, *, level: str, after: str | None) -> list[PageListItem]:
    """Every part of a level from ``after`` on, one after the other."""
    pages = []
    while after is not None:
        part = _level(client, own, dir=level, after=after)
        pages += part.pages
        after = part.next
    return pages


def test_a_refresh_of_the_loaded_rows_shows_a_page_whose_read_state_changed_once(own, library_api):
    """A page the person reads after the first part moves after the cursor,
    so a later part shows it again, and a page marked unread moves before
    it, so no later part shows it. The window's refresh reads the loaded
    rows again in one read, with no cursor, which holds each page once."""
    _big_folder(own)
    order = _level(library_api, own, dir="big", limit=LIBRARY_FOLDER_LEVEL_MAX).pages
    first = _level(library_api, own, dir="big")
    read = [page for page in first.pages if page.read_at is None][-1]
    library.set_page_read_state(
        db_uri=own.db_uri, owner_user_id=OWNER, page_id=read.page_id, opened_version=read.head_version,
    )
    marked_unread = order[300]
    assert marked_unread.read_at is not None
    library.set_page_read_state(db_uri=own.db_uri, owner_user_id=OWNER, page_id=marked_unread.page_id, opened_version=None)

    rest = _ids(_rest(library_api, own, level="big", after=first.next))
    assert (read.page_id in rest, marked_unread.page_id in rest) == (True, False)
    refreshed = _level(library_api, own, dir="big", limit=len(first.pages) + len(rest))
    ids = _ids(refreshed.pages)
    assert (ids.count(read.page_id), ids.count(marked_unread.page_id), len(set(ids))) == (1, 1, 450)
    assert refreshed.pages == sorted(refreshed.pages, key=_sort_key, reverse=True)


def test_a_level_checks_the_files_of_the_part_it_answers_only(own, library_api, monkeypatch):
    _big_folder(own)
    _listed(own, "a.md")
    checked = []

    def counted(*, roots, pages):
        checked.append(len(pages))
        return states(roots=roots, pages=pages)

    states = library_folder_tree._file_states
    monkeypatch.setattr(library_folder_tree, "_file_states", counted)
    _level(library_api, own, dir="big", limit=7)
    _level(library_api, own)
    assert checked == [7, 1]


def _plan(factory_home, own: Own, *, key: str) -> list[str]:
    """Each step of SQLite's plan for the subtree read of the level whose folded path is ``key``."""
    query = library_folder_tree.subtree_query(owner_user_id=OWNER, project_id=own.project_id, key=key)
    sql = query.compile(dialect=sqlite.dialect(), compile_kwargs={"literal_binds": True})
    return [step for *_, step in factory_home.rows(sql=f"EXPLAIN QUERY PLAN {sql}")]


@pytest.mark.sqlite_only
def test_a_level_reads_its_subtree_as_a_range_on_the_projects_path_key_index(factory_home, own):
    _big_folder(own)
    for key in ("big", "big/below", ""):
        plan = _plan(factory_home, own, key=key)
        assert any("ux_library_pages_project_path_key" in step for step in plan), (key, plan)
    assert any("path_key>? AND path_key<?" in step for step in _plan(factory_home, own, key="big"))


def test_a_level_of_a_folder_that_is_away_says_so_and_publishes_nothing(
    factory_home, factory_work_item_project, tmp_path, library_api, caplog,
):
    """The level tries no publish while the folder is away, so it logs
    nothing, and the first level read after it is back publishes it."""
    drive = tmp_path / "Work SSD"
    own = _own(factory_home=factory_home, project_id=factory_work_item_project, folder=drive / "Team notes")
    page_id = _listed(own, "plan.md")
    unplugged = drive.rename(tmp_path / "Work SSD, unplugged")
    _pending(db_uri=own.db_uri, page_id=page_id, body=b"# Plan\n\nThe window's line.\n")

    with caplog.at_level(logging.WARNING, logger=library.__name__):
        level = _level(library_api, own)
    assert _library_logs(caplog) == []
    assert (level.away, _ids(level.pages)) == (True, [page_id])
    assert _row(db_uri=own.db_uri, page_id=page_id).pending_version is not None
    unplugged.rename(drive)
    assert not _level(library_api, own).away
    assert _row(db_uri=own.db_uri, page_id=page_id).pending_version is None
    assert (own.folder / "plan.md").read_bytes() == b"# Plan\n\nThe window's line.\n"


@pytest.mark.parametrize("level", ["..", ".", "/notes", "notes/", "notes//deep", "notes/../x", "/"])
def test_a_level_path_that_names_no_folder_below_the_root_is_refused(own, library_api, level):
    assert _refusal(library_api, own, dir=level) == (422, "invalid_dir")


def _encoded(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


@pytest.mark.parametrize("after", [
    "!!!", "é", _encoded(b"not json"), _encoded(b"[1, 2]"), _encoded(b'[1, "2026-12-04T09:30:00Z", "pg_1"]'),
    _encoded(b'[true, "2026-12-04T09:30:00", "pg_1"]'), _encoded(b'[true, "2026-12-04T09:30:00Z", "pg_1", 4]'),
    _encoded(b'{"unread": true, "updated_at": "2026-12-04T09:30:00Z", "page_id": "pg_1"}'),
])
def test_an_after_that_no_part_answered_is_refused(own, library_api, after):
    _listed(own, "notes/plan.md")
    assert _refusal(library_api, own, dir="notes", after=after) == (422, "invalid_cursor")


@pytest.mark.parametrize("limit", [0, LIBRARY_FOLDER_LEVEL_MAX + 1])
def test_a_limit_out_of_range_is_refused(own, library_api, limit):
    response = library_api.get(
        FACTORY_LIBRARY_FOLDER_TREE_PATH, params={"project_id": own.project_id, "limit": limit},
    )
    assert response.status_code == 422


def test_a_level_that_holds_no_page_answers_empty(own, library_api):
    _listed(own, "notes/plan.md")
    level = _level(library_api, own, dir="notes/gone")
    assert (level.dir, level.total, level.unread, level.folders, level.pages, level.next) == (
        "notes/gone", 0, 0, [], [], None,
    )
    assert level.folder_name == "Team notes"


@pytest.mark.parametrize("move", ["archive", "remind"])
def test_an_archived_or_reminded_page_leaves_its_level_for_the_main_list(own, library_api, move):
    page_id = _listed(own, "notes/plan.md", unread=True)
    _listed(own, "notes/other.md")
    if move == "archive":
        library.trash_page(db_uri=own.db_uri, owner_user_id=OWNER, page_id=page_id)
    else:
        _remind(own, page_id)

    root = _level(library_api, own)
    notes = _level(library_api, own, dir="notes")
    assert (root.total, root.unread, _counts(root)) == (1, 0, {"notes": ("notes", 1, 0)})
    assert (notes.total, page_id in _ids(notes.pages)) == (1, False)
    listed = _ids(_pages(own, folder_tree=True, include_trashed=True, include_reminded=True))
    assert page_id in listed


# --- A notes folder's size -------------------------------------------------------------


def _notes_folder_paths() -> list[str]:
    """8,900 Markdown paths shaped like a notes folder kept for years: 16
    entries at the root, an Inbox of 618 files, a chain of folders 15 deep,
    and ten areas of nine topics each."""
    paths = [f"{name}.md" for name in ("README", "Todo", "Ideas", "Journal")]
    paths += [f"Inbox/{index:04} note.md" for index in range(618)]
    chain = "Archive"
    for depth in range(1, 15):
        chain += f"/d{depth:02}"
        paths += [f"{chain}/{index}.md" for index in range(10)]
    paths += [f"Archive/{index}.md" for index in range(8)]
    for area in range(10):
        paths += [f"Area {area:02}/{index}.md" for index in range(3)]
        paths += [f"Area {area:02}/Topic {topic}/{index:02}.md" for topic in range(9) for index in range(90)]
    assert len(paths) == 8_900 and len({path.split("/")[0] for path in paths}) == 16
    return paths


#: The most SQL statements one level read runs, whatever the level holds. A level read runs 6, so a read that asks
#: once per page (200 more in the Inbox's first part) fails here even when it stays fast.
LEVEL_READ_STATEMENTS_MAX = 10
#: Each level's best read time. A level read takes 10 to 50 ms on a laptop and about 0.1 s on a loaded CI runner.
LEVEL_READ_SECONDS_MAX = 1.5


def test_a_notes_folder_of_thousands_of_pages_answers_each_level_quickly(own, library_api, capsys):
    """Each level reads in a fixed number of statements and in well under the Library's one-second open.

    Each level is read three times, and the time that counts is the fastest. One read on a CI runner can land in a
    pause that has nothing to do with the read, such as a full garbage collection of a worker that has run thousands
    of tests, and one such Inbox read took 1.6 s while the root read beside it took 0.12 s. A slower read path makes
    every one of the three reads slower, so the fastest still catches it.

    The folder holds two images beside each note, and each level is read for its notes and for its images."""
    paths = _notes_folder_paths()
    _many(own, paths, at=lambda index: DAY + timedelta(seconds=index), unread=lambda index: index % 5 == 0)
    images = [f"{path.removesuffix('.md')} {number}.png" for path in paths for number in (1, 2)]
    _many(own, images, at=lambda index: DAY + timedelta(seconds=index), unread=lambda index: False, kind="image")
    for path in (*paths[:4 + 618], *images[:2 * (4 + 618)]):
        _put(folder=own.folder, path=path, body=b"# A note\n")

    readers = _engines_for(db_uri=own.db_uri).readers
    executed: list[str] = []

    def record(connection, cursor, statement, parameters, context, executemany):
        executed.append(statement)

    timings: dict[str, float] = {}
    statements: dict[str, int] = {}
    part = LIBRARY_FOLDER_LEVEL_PART
    for level, kind, own_files in (
        ("", "source", 4), ("", "image", 8), ("Inbox", "source", part), ("Inbox", "image", part),
    ):
        for _ in range(3):
            executed.clear()
            event.listen(readers, "before_cursor_execute", record)
            try:
                started = time.perf_counter()
                answer = _level(library_api, own, dir=level, kind=kind)
                seconds = time.perf_counter() - started
            finally:
                event.remove(readers, "before_cursor_execute", record)
            assert len(answer.pages) == own_files
            name = f"{level or 'root'} {kind}"
            timings[name] = min(timings.get(name, seconds), seconds)
            statements[name] = max(statements.get(name, 0), len(executed))
    with capsys.disabled():
        print(f"\nfolder tree level reads over {len(paths) + len(images)} pages, best of three: " + ", ".join(
            f"{level} {seconds * 1000:.0f} ms in {statements[level]} statements" for level, seconds in timings.items()
        ))
    root = _level(library_api, own)
    assert (root.total, root.images, len(root.folders)) == (8_900, 17_800, 12)
    assert all(count <= LEVEL_READ_STATEMENTS_MAX for count in statements.values()), statements
    assert all(seconds < LEVEL_READ_SECONDS_MAX for seconds in timings.values()), timings
