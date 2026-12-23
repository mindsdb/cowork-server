"""Which Library pages are listed. It sits below ``library`` and
``session_launches``, which both read it, since ``library`` reaches
``session_launches`` through the event stream."""

from sqlalchemy import ColumnElement, and_
from sqlmodel import col

from cowork.factory.library_contracts import LISTED_FILE_KINDS
from cowork.factory.models import LibraryPageRow


def listed() -> ColumnElement[bool]:
    """The listed pages, not archived. Every read and write path but Archived's
    own selects only these, in ``library`` and in
    ``session_launches.latest_page_ids_in_transaction``, so an archived
    page is out of every list and agent read, and no save, pending
    publish or outside-change check touches it."""
    return col(LibraryPageRow.trashed_at).is_(None)


def folder_tree_page() -> ColumnElement[bool]:
    """The pages the Library list shows in its folder group, one folder at a
    time (``cowork.factory.library_folder_tree``): the listed Sources and
    images that a listing found in the project's own Library folder, that
    belong to no work item and that wait for no reminder. The list's
    ``folder_tree`` read leaves these out (``cowork.factory.library.list_pages``). An archived
    folder page shows in Archived and a reminded one in Reminders, so the
    list keeps both, and its moves, Restore and Delete reach them as before."""
    return and_(
        listed(), col(LibraryPageRow.kind).in_(LISTED_FILE_KINDS), LibraryPageRow.file_origin == "folder",
        col(LibraryPageRow.work_item_id).is_(None), col(LibraryPageRow.remind_later).is_(None),
    )
