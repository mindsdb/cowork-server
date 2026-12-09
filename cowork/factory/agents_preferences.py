"""The signed-in user's saved view of the Agents list in this store."""

from typing import Annotated

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field
from sqlmodel import Session

from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.library_routes import library_owner
from cowork.factory.models import AgentsViewRow
from cowork.factory.session_state import AgentHarness
from cowork.factory.write_path import read_transaction, write_transaction

router = APIRouter(prefix="/agents/preferences")


class AgentsPreferences(BaseModel):
    """The Agents list's saved filters and whether it shows each agent's cost.
    cowork's Agents list reads and sends this body; change both sides together."""

    model_config = ConfigDict(extra="forbid", strict=True)

    #: The work item the list shows; None shows all of them.
    work_item_id: Annotated[str, Field(min_length=1)] | None = None
    #: The harness the list shows, any harness a launch makes an agent row for; None shows every harness.
    harness: AgentHarness | None = None
    show_cost: bool = False


def _saved(*, session: Session, owner: str) -> AgentsPreferences:
    view = session.get(AgentsViewRow, owner)
    if view is None:
        return AgentsPreferences()
    return AgentsPreferences(work_item_id=view.work_item_id, harness=view.harness, show_cost=view.show_cost)


@router.get("")
def read_agents_preferences() -> AgentsPreferences:
    owner = library_owner()
    with read_transaction(db_uri=get_app_settings().database.uri) as session:
        return _saved(session=session, owner=owner)


@router.patch("")
def save_agents_preferences(*, patch: AgentsPreferences) -> AgentsPreferences:
    """Change the fields the body names and keep the others."""
    owner = library_owner()
    with write_transaction(db_uri=get_app_settings().database.uri) as session:
        saved = _saved(session=session, owner=owner).model_copy(
            update=patch.model_dump(include=patch.model_fields_set),
        )
        session.merge(AgentsViewRow(owner_user_id=owner, **saved.model_dump()))
        return saved
