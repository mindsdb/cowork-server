"""Which layer each Factory skill comes from, and what a team Git skill source's fetched update changes. Both routes
read and change nothing, so neither asks for the window proof."""

import logging
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException

from cowork.api.v1.endpoints.guards import require_single_user
from cowork.coding.skill_layers import EXHAUSTED_ERRNOS, SkillUnavailable, pinned_manifest
from cowork.coding.skill_runtime import FactorySkillPreview, resolve_factory_graph
from cowork.coding.workspace import WorkspaceError
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory.ask_records import Harness
from cowork.factory.contract import SessionIdText
from cowork.factory.environment import factory_owner_user_id
from cowork.factory.launch_routes import factory_route
from cowork.factory.launches import (
    TeamSourcesUnreadable, dependency_layers, desktop_skill_library, hosted_skill_runtime, new_project_skill_layers,
    skill_refusal_headers,
)
from cowork.factory.skill_layer_contract import (
    FACTORY_SESSION_SKILLS_PATH,
    FACTORY_SKILL_DEPENDENCIES_PATH,
    FACTORY_SKILL_LAYERS_PATH,
    FactoryPinnedSkill,
    FactorySessionSkills,
    FACTORY_SKILL_SOURCE_UPDATE_PATH,
    FactorySkillLayers,
    SkillSourceUpdate,
)
from cowork.factory.skill_layer_reads import read_skill_layers
from cowork.factory.models import FactoryHostedTab, FactoryWorkItemRow
from cowork.factory.session_launches import ended_by_user_in_transaction, last_launch_state_in_transaction
from cowork.factory.work_item_contracts import FlowAgent, WorkKind
from cowork.factory.write_path import read_transaction
from cowork.services.projects import ProjectNotFoundError, ProjectService

logger = logging.getLogger(__name__)

router = APIRouter(dependencies=[Depends(require_single_user)])


@router.get(factory_route(FACTORY_SKILL_DEPENDENCIES_PATH))
def skill_dependencies(flow_agent: FlowAgent, harness: Harness, project_id: UUID | None = None,
                       work_kind: WorkKind | None = None) -> FactorySkillPreview:
    with read_transaction(db_uri=get_app_settings().database.uri) as session:
        try:
            if project_id is None:
                layers = new_project_skill_layers(session=session)
            else:
                ProjectService(ScopedSession(session, LOCAL_SCOPE)).get_project(project_id)
                layers = dependency_layers(session=session, project_id=str(project_id))
            return resolve_factory_graph(layers=layers, flow_agent=flow_agent, work_kind=work_kind, harness=harness).preview
        except ProjectNotFoundError:
            raise HTTPException(status_code=404, detail="project_not_found") from None
        except TeamSourcesUnreadable:
            raise HTTPException(status_code=409, detail="team_sources_unreadable") from None
        except SkillUnavailable as error:
            raise HTTPException(status_code=409, detail="skill_unavailable", headers=skill_refusal_headers(error=error)) from None


@router.get(factory_route(FACTORY_SESSION_SKILLS_PATH))
def session_skills(session_id: SessionIdText) -> FactorySessionSkills:
    owner = factory_owner_user_id()
    if owner is None:
        raise HTTPException(status_code=401, detail="signed_in_account_required")
    with read_transaction(db_uri=get_app_settings().database.uri) as session:
        state = last_launch_state_in_transaction(session=session, session_id=session_id)
        if state is None or state[0].user_id != owner:
            raise HTTPException(status_code=404, detail="session_not_found")
        launch = state[0]
        tab = session.get(FactoryHostedTab, session_id)
        if launch.skill_bundle_digest == "" or (tab is not None and tab.project_skills_off):
            return FactorySessionSkills(skills=[])
        try:
            snapshot = hosted_skill_runtime().snapshots / session_id
            bundle, _ = pinned_manifest(snapshot, launch.skill_bundle_digest,
                                        verify_files=launch.harness == "codex_engine" and launch.skill_bundle_digest is not None)
        except FileNotFoundError:
            # A closed work item or an ended agent deliberately releases its snapshot.
            item = session.get(FactoryWorkItemRow, launch.work_item_id) if launch.work_item_id else None
            if (launch.skill_bundle_digest is None or ended_by_user_in_transaction(session=session, launch=launch)
                    or (item is not None and item.closed_reason in ("done", "dropped"))):
                return FactorySessionSkills(skills=[])
            raise HTTPException(status_code=409, detail="skill_unavailable") from None
        except (ValueError, OSError) as error:
            if isinstance(error, OSError) and error.errno in EXHAUSTED_ERRNOS:
                raise
            raise HTTPException(status_code=409, detail="skill_unavailable") from None
    return FactorySessionSkills(skills=[FactoryPinnedSkill.model_validate(item, from_attributes=True) for item in bundle.skills])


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
