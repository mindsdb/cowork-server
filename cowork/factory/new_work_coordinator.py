"""Whether the Start box starts the project's coordinator before new work, kept in the sidecar's user settings.

On until the person turns it off. With it on, the window's Start box starts the
Cowork project's coordinator, or resumes a Stopped one on its own conversation,
before Start work, through the coordinator's own routes. The sidecar keeps the
choice and starts nothing for it.
"""

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict

from cowork.api.v1.endpoints.guards import require_single_user
from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.user_settings import UserSettings
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.db.units import run_db
from cowork.factory.contract import FACTORY_NEW_WORK_COORDINATOR_PATH
from cowork.factory.launch_routes import factory_route
from cowork.services.settings import unit_setting_service

NEW_WORK_COORDINATOR_SETTING = "factory_new_work_coordinator"

router = APIRouter()


class FactoryNewWorkCoordinator(BaseModel):
    """The body and answer of the setting's routes. Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(extra="forbid", strict=True)

    use_coordinator: bool


def _read(session: ScopedSession) -> bool:
    # Reads this one row, as the branch prefix reads its own, so another
    # setting's secret the key can't open never fails this read.
    stored = unit_setting_service(session).get_setting(NEW_WORK_COORDINATOR_SETTING).value
    return UserSettings.model_validate({NEW_WORK_COORDINATOR_SETTING: stored}).factory_new_work_coordinator


def _write(session: ScopedSession, *, use_coordinator: bool) -> bool:
    unit_setting_service(session).upsert_setting(NEW_WORK_COORDINATOR_SETTING, str(use_coordinator))
    return _read(session)


@router.get(
    factory_route(FACTORY_NEW_WORK_COORDINATOR_PATH), dependencies=[Depends(require_single_user)],
    response_model=FactoryNewWorkCoordinator,
)
async def get_new_work_coordinator() -> FactoryNewWorkCoordinator:
    """True when nothing is stored."""
    return FactoryNewWorkCoordinator(use_coordinator=await run_db(_read, scope=LOCAL_SCOPE))


@router.put(
    factory_route(FACTORY_NEW_WORK_COORDINATOR_PATH),
    dependencies=[Depends(require(WindowProof)), Depends(require_single_user)],
    response_model=FactoryNewWorkCoordinator,
)
async def put_new_work_coordinator(body: FactoryNewWorkCoordinator) -> FactoryNewWorkCoordinator:
    stored = await run_db(lambda session: _write(session, use_coordinator=body.use_coordinator), scope=LOCAL_SCOPE)
    return FactoryNewWorkCoordinator(use_coordinator=stored)
