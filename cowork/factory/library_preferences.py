"""The signed-in user's saved view of the Library in this store."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlmodel import Session

from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.library_contracts import LibraryPreferences
from cowork.factory.library_routes import library_owner
from cowork.factory.models import LibraryViewRow, LibraryWorkItemFilterRow
from cowork.factory.work_items import owned_work_item_id
from cowork.factory.write_path import read_transaction, write_transaction

router = APIRouter(prefix="/library/preferences")
ProjectId = Annotated[str, Query(min_length=1)]


def _saved(*, session: Session, owner: str, project_id: str) -> LibraryPreferences:
    view = session.get(LibraryViewRow, owner)
    selection = session.get(LibraryWorkItemFilterRow, (owner, project_id))
    work_item_id = selection.work_item_id if selection else None
    if view is None:
        return LibraryPreferences(work_item_id=work_item_id)
    return LibraryPreferences(unread_only=view.unread_only, kind_tab=view.kind_tab, work_item_id=work_item_id)


@router.get("")
def read_library_preferences(*, project_id: ProjectId) -> LibraryPreferences:
    owner = library_owner()
    with read_transaction(db_uri=get_app_settings().database.uri) as session:
        return _saved(session=session, owner=owner, project_id=project_id)


@router.patch("", dependencies=[Depends(require(WindowProof))])
def save_library_preferences(*, project_id: ProjectId, patch: LibraryPreferences) -> LibraryPreferences:
    owner = library_owner()
    with write_transaction(db_uri=get_app_settings().database.uri) as session:
        fields = patch.model_fields_set
        if fields & {"unread_only", "kind_tab"}:
            view = session.get(LibraryViewRow, owner)
            if view is None:
                session.add(LibraryViewRow(owner_user_id=owner, unread_only=patch.unread_only, kind_tab=patch.kind_tab))
            else:
                if "unread_only" in fields:
                    view.unread_only = patch.unread_only
                if "kind_tab" in fields:
                    view.kind_tab = patch.kind_tab
        if "work_item_id" in fields:
            selection = session.get(LibraryWorkItemFilterRow, (owner, project_id))
            # A filter is kept only on one of the owner's work items in this
            # project, so a window restored with an ID the store no longer
            # holds clears the filter rather than saving that ID back.
            work_item_id = None if patch.work_item_id is None else owned_work_item_id(
                session=session, owner_user_id=owner, work_item_id=patch.work_item_id, project_id=project_id,
            )
            if work_item_id is None:
                if selection:
                    session.delete(selection)
            elif selection:
                selection.work_item_id = work_item_id
            else:
                session.add(LibraryWorkItemFilterRow(
                    owner_user_id=owner, project_id=project_id, work_item_id=work_item_id,
                ))
        session.flush()
        return _saved(session=session, owner=owner, project_id=project_id)
