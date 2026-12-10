"""Which Library pages are listed. It sits below ``library`` and
``session_launches``, which both read it, since ``library`` reaches
``session_launches`` through the event stream."""

from sqlalchemy import ColumnElement
from sqlmodel import col

from cowork.factory.models import LibraryPageRow


def listed() -> ColumnElement[bool]:
    """The pages outside the Trash. Every read and write path but the Trash's
    own selects only these, in ``library`` and in
    ``session_launches.latest_findings_page_ids_in_transaction``, so a page in
    the Trash is out of every list and agent read, and no save, pending
    publish or outside-change check touches it."""
    return col(LibraryPageRow.trashed_at).is_(None)
