"""One level of a project's own Library folder, as the Library list's folder
group reads it when a folder opens: how many of the group's notes and images
the level holds at any depth, each folder in it with its own counts, and a
part of the level's own files (``FolderLevel``). The group's pages are
``folder_tree_page``'s, and the main list leaves them out with its
``folder_tree`` read (``cowork.factory.library.list_pages``)."""

import base64
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

from pydantic import AwareDatetime, ConfigDict, TypeAdapter
from sqlalchemy import ColumnElement, func, tuple_
from sqlmodel import Session, col, select
from sqlmodel.sql.expression import Select

from cowork.factory.dialect import in_byte_order, on_postgresql
from cowork.factory.library import (
    LibraryError,
    _file_states,
    _list_items,
    _own_folder_is_away,
    _page_query,
    library_roots,
    own_folder_row,
    page_names,
    publish_pending_page,
)
from cowork.factory.library_contracts import IMAGE_KIND, FolderLevel, FolderNode, ListedFileKind
from cowork.factory.library_listing import folder_tree_page
from cowork.factory.models import LibraryPageRow
from cowork.factory.write_path import read_transaction


class _LevelCursor(NamedTuple):
    """Where the next part of a level's own files starts: the sort values of
    the last file the part before answered, in the part's order."""

    unread: bool
    updated_at: datetime
    page_id: str


#: A cursor's JSON: a list of the unread mark, the change time with its zone, and the page id, each of its own type.
_CURSOR_JSON = TypeAdapter(tuple[bool, AwareDatetime, str], config=ConfigDict(strict=True))


def _cursor(*, page: LibraryPageRow) -> str:
    """The opaque ``next`` of a part that ends with ``page``: its sort values as URL-safe base64 of a JSON list."""
    raw = _CURSOR_JSON.dump_json((page.read_at is None, page.updated_at, page.page_id))
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _after(*, cursor: str) -> _LevelCursor:
    """The sort values ``cursor`` holds. Raises ``LibraryError``
    ``invalid_cursor`` for a cursor that isn't base64 of that JSON list."""
    try:
        raw = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4))
        return _LevelCursor(*_CURSOR_JSON.validate_json(raw))
    except ValueError as error:
        # A pydantic ValidationError, a binascii.Error and a non-ASCII cursor are each a ValueError.
        raise LibraryError("invalid_cursor") from error


def _level_parts(*, level: str) -> tuple[str, ...]:
    """The names on a level's path from the Library folder's root, none for
    the root (``""``). Raises ``LibraryError`` ``invalid_dir`` for a path
    with a leading or a trailing ``/``, an empty part, or a ``.`` or ``..``
    part."""
    if not level:
        return ()
    parts = tuple(level.split("/"))
    if any(part in {"", ".", ".."} for part in parts):
        raise LibraryError("invalid_dir")
    return parts


def _below(*, key: str) -> list[ColumnElement[bool]]:
    """The pages at any depth below the level whose folded path is ``key``,
    as a range on ``ux_library_pages_project_path_key``: each key that starts
    with ``key/`` sorts from ``key/`` up to ``key0``, since ``0`` is the
    character after ``/`` in byte order (``in_byte_order``). Every page is
    below the root (``key`` empty)."""
    if not key:
        return []
    path_key = in_byte_order(LibraryPageRow.path_key)
    return [path_key >= f"{key}/", path_key < f"{key}0"]


def _directly_in(*, session: Session, key: str) -> ColumnElement[bool]:
    """The pages below the level whose folded path is ``key`` with no ``/``
    after the level's own path: the level's own files. SQLite and PostgreSQL
    count ``substr`` in characters, as ``len`` does, and PostgreSQL spells
    ``instr`` as ``strpos``."""
    start = len(key) + 2 if key else 1
    position = func.strpos if on_postgresql(session) else func.instr
    return position(func.substr(LibraryPageRow.path_key, start), "/") == 0


def subtree_query(*, owner_user_id: str, project_id: str, key: str) -> Select:
    """The path, the key, the unread mark and whether it is an image of each
    folder group page of the project below the level whose folded path is
    ``key``, in key order, by bytes (``in_byte_order``). It reads no whole
    row, so a level over thousands of pages stays cheap."""
    return select(
        LibraryPageRow.path, LibraryPageRow.path_key, col(LibraryPageRow.read_at).is_(None),
        LibraryPageRow.kind == IMAGE_KIND,
    ).where(
        LibraryPageRow.owner_user_id == owner_user_id, LibraryPageRow.project_id == project_id, folder_tree_page(),
        *_below(key=key),
    ).order_by(in_byte_order(LibraryPageRow.path_key))


def read_folder_level(
    *, db_uri: str, owner_user_id: str, project_id: str, level: str, limit: int, after: str | None,
    kind: ListedFileKind = "source",
) -> FolderLevel:
    """The level of the project's own Library folder at ``level``, its path
    from the folder's root (``""`` for the root), with up to ``limit`` of its
    own files of ``kind`` from ``after``, the ``next`` of the part before of
    that kind, on.

    ``kind`` picks the files and the folders the level answers, and changes
    no count: ``total`` and ``unread`` count the notes and ``images`` the
    images whichever kind is asked for. A folder is answered while it holds a
    page of ``kind`` at any depth.

    The level's path folds as its folder's volume compares names
    (``page_names``), so two spellings of a folder the volume opens as one
    count as one folder, named as the first of its pages of ``kind`` in key
    order spells it on disk. A level that holds no page answers empty, as a folder whose
    last page left does. Once the level is read, each answered page's
    pending write is published, except while the folder is away, as
    ``list_pages`` does. Raises ``LibraryError`` ``invalid_dir`` for a path
    ``_level_parts`` refuses and ``invalid_cursor`` for an ``after`` that
    ``_after`` refuses."""
    parts = _level_parts(level=level)
    cursor = _after(cursor=after) if after is not None else None
    with read_transaction(db_uri=db_uri) as session:
        folder = own_folder_row(session=session, project_id=project_id)
        folder_name = Path(folder.folder).name if folder is not None else None
        key = page_names(folder=folder).key(path=level)
        total = unread = images = 0
        folders: dict[str, FolderNode] = {}
        subtree = subtree_query(owner_user_id=owner_user_id, project_id=project_id, key=key)
        for path, path_key, page_unread, is_image in session.exec(subtree):
            if is_image:
                images += 1
            else:
                total += 1
                unread += page_unread
            keys = path_key.split("/", len(parts) + 1)
            if len(keys) == len(parts) + 1:
                continue
            node = folders.get(keys[len(parts)])
            asked = is_image == (kind == IMAGE_KIND)
            # The folder's first page of the asked kind names it, so an image never respells a folder of notes.
            if node is None or (asked and not (node.images if is_image else node.total)):
                name = path.split("/", len(parts) + 1)[len(parts)]
                node = folders[keys[len(parts)]] = FolderNode(
                    name=name, path="/".join((*parts, name)), total=node.total if node else 0,
                    unread=node.unread if node else 0, images=node.images if node else 0,
                )
            if is_image:
                node.images += 1
            else:
                node.total += 1
                node.unread += page_unread
        is_unread = col(LibraryPageRow.read_at).is_(None)
        query = _page_query(owner_user_id=owner_user_id, project_id=project_id).where(
            folder_tree_page(), LibraryPageRow.kind == kind, *_below(key=key),
            _directly_in(session=session, key=key),
        )
        if cursor is not None:
            query = query.where(
                tuple_(is_unread, LibraryPageRow.updated_at, LibraryPageRow.page_id) < tuple(cursor),
            )
        rows = session.exec(query.order_by(
            is_unread.desc(), col(LibraryPageRow.updated_at).desc(), col(LibraryPageRow.page_id).desc(),
        ).limit(limit + 1)).all()
        part = rows[:limit]
        pages = [page for page, _, _ in part]
        next_part = _cursor(page=pages[-1]) if len(rows) > limit else None
        roots = library_roots(session=session, db_uri=db_uri)
        away = _own_folder_is_away(roots=roots, project_id=project_id)
        pending = [] if away else [page.page_id for page in pages if page.pending_version is not None]
        items = _list_items(
            session=session, rows=part, owner_user_id=owner_user_id, include_note_body=False,
            # No folder group page is archived, so no Delete dialog reads this.
            file_states=_file_states(roots=roots, pages=pages), keeps_file=set(),
        )
    for page_id in pending:
        publish_pending_page(db_uri=db_uri, page_id=page_id)
    shown = [node for node in folders.values() if (node.images if kind == IMAGE_KIND else node.total)]
    return FolderLevel(
        dir=level, folder_name=folder_name, total=total, unread=unread, images=images, away=away,
        folders=sorted(shown, key=lambda node: (node.name.casefold(), node.name)), pages=items,
        next=next_part,
    )
