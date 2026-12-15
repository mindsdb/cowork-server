"""Which layer each Factory skill comes from, and what a team Git skill source's fetched update changes. Both routes
read and change nothing, so neither asks for the window proof."""

import logging
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException

from cowork.api.v1.endpoints.guards import require_single_user
from cowork.coding.skill_layers import EXHAUSTED_ERRNOS
from cowork.coding.workspace import WorkspaceError
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.launch_routes import factory_route
from cowork.factory.launches import desktop_skill_library
from cowork.factory.skill_layer_contract import (
    FACTORY_SKILL_LAYERS_PATH,
    FACTORY_SKILL_SOURCE_UPDATE_PATH,
    FactorySkillLayers,
    SkillSourceUpdate,
)
from cowork.factory.skill_layer_reads import read_skill_layers
from cowork.factory.write_path import read_transaction
from cowork.services.projects import ProjectNotFoundError

logger = logging.getLogger(__name__)

router = APIRouter(dependencies=[Depends(require_single_user)])


@router.get(factory_route(FACTORY_SKILL_LAYERS_PATH))
def skill_layers(project_id: UUID | None = None) -> FactorySkillLayers:
    """Each Factory skill's layer for a new Project, and for each Project the person sees, or only for
    ``project_id``."""
    library = desktop_skill_library()
    with read_transaction(db_uri=get_app_settings().database.uri) as session:
        try:
            return read_skill_layers(session=session, library=library, project_id=project_id)
        except ProjectNotFoundError:
            raise HTTPException(status_code=404, detail="project_not_found") from None


@router.get(factory_route(FACTORY_SKILL_SOURCE_UPDATE_PATH))
def skill_source_update(source_id: str) -> SkillSourceUpdate:
    """The unified diff of a team Git skill source from the revision its Projects read to the one its last refresh
    fetched. A source whose clone is gone answers 409 ``skill_source_unavailable``, which reconnecting it in Code's
    Skills Library fixes, and a catalog the server can't open or parse answers 409 ``team_sources_unreadable``, as
    a go does (``launches.team_layer_sources``). The server's own exhaustion stays its error."""
    try:
        source, patch, truncated = desktop_skill_library().update_patch(source_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="skill_source_not_found") from None
    except WorkspaceError:
        raise HTTPException(status_code=409, detail="skill_source_unavailable") from None
    # ``GitRunner.run`` raises Git's own OSError as a ``WorkspaceError``, a ``RuntimeError``, so an OSError here comes
    # from the catalog (``SkillSourceStore``).
    except (OSError, ValueError) as error:
        if isinstance(error, OSError) and error.errno in EXHAUSTED_ERRNOS:
            raise
        logger.warning(
            "The catalog of team skill sources can't be read, so the source's update can't be shown",
            extra={"event": "factory_team_sources_unreadable", "source_id": source_id,
                   "error_class": type(error).__name__},
        )
        raise HTTPException(status_code=409, detail="team_sources_unreadable") from None
    return SkillSourceUpdate(
        source_id=source.id, name=source.name, applied_revision=source.applied_revision,
        available_revision=source.available_revision, patch=patch, truncated=truncated,
    )
