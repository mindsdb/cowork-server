"""Each kind of work's stages in Settings, and the person's changes to them."""

from collections.abc import Iterator
from contextlib import contextmanager
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from pydantic import ValidationError
from sqlmodel import Session

from cowork.api.v1.endpoints.guards import require_single_user
from cowork.api.v1.endpoints.skills import adaptation_refusals
from cowork.api.v1.permissions import WindowProof, require
from cowork.coding.skill_layers import SkillUnavailable
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory.kind_of_work import SHIPPED_PICKS, save_kind_of_work
from cowork.factory.kind_of_work_routes import WindowOwner
from cowork.factory.kind_stage_contract import FACTORY_KIND_STAGES_PATH, FactoryKindStages, KindStageWrite
from cowork.factory.kind_stages import (
    KindStageRefused, project_layers, read_kind_stages, reset_kind_skill, save_kind_stage,
)
from cowork.factory.launch_routes import factory_route
from cowork.factory.launches import TeamSourcesUnreadable, skill_refusal_headers
from cowork.factory.stage_steps import StepsError
from cowork.factory.work_item_contracts import FlowAgent, WorkKind
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.services.projects import ProjectNotFoundError
from cowork.services.skills import one_local_save

router = APIRouter(dependencies=[Depends(require_single_user)])
_STAGES = factory_route(FACTORY_KIND_STAGES_PATH)
_WINDOW = [Depends(require(WindowProof))]


@contextmanager
def _refusals() -> Iterator[None]:
    try:
        with adaptation_refusals():
            yield
    except ProjectNotFoundError:
        raise HTTPException(status_code=404, detail="project_not_found") from None
    except TeamSourcesUnreadable:
        raise HTTPException(status_code=409, detail="team_sources_unreadable") from None
    except SkillUnavailable as error:
        raise HTTPException(status_code=409, detail="skill_unavailable",
                            headers=skill_refusal_headers(error=error)) from None
    except KindStageRefused as error:
        raise HTTPException(status_code=error.status_code, detail=error.code) from None
    except StepsError as error:
        raise HTTPException(status_code=422, detail=f"stage_steps_{error.code}") from None
    except ValidationError as error:
        # The saved keys take the checks a save in Skills takes, whose type names the reason.
        raise HTTPException(status_code=422, detail=error.errors()[0]["type"]) from None


def _read(session: Session, project_id: UUID | None) -> FactoryKindStages:
    return read_kind_stages(session=session, project_id=project_id)


@router.get(_STAGES)
def kind_stages(project_id: UUID | None = None) -> FactoryKindStages:
    with _refusals(), read_transaction(db_uri=get_app_settings().database.uri) as session:
        return _read(session, project_id)


@router.put(_STAGES + "/{work_kind}/{flow_agent}", dependencies=_WINDOW)
def edit_kind_stage(work_kind: WorkKind, flow_agent: FlowAgent, body: KindStageWrite,
                    project_id: UUID | None = None) -> FactoryKindStages:
    with _refusals(), read_transaction(db_uri=get_app_settings().database.uri) as session:
        save_kind_stage(session=session, project_id=project_id, work_kind=work_kind, flow_agent=flow_agent, write=body)
        return _read(session, project_id)


@router.post(_STAGES + "/{work_kind}/reset", dependencies=_WINDOW)
def reset_kind_stages(work_kind: WorkKind, owner: WindowOwner, project_id: UUID | None = None) -> FactoryKindStages:
    """Bring back Factory's kind: the picks of the row in ``project_id``, or of the person's own row, and the
    person's version of the kind's skill, which every Project shares."""
    with _refusals():
        with read_transaction(db_uri=get_app_settings().database.uri) as session:
            # The answer reads the Project's layers, so one whose sources can't be read refuses before the reset.
            project_layers(session=session, project_id=project_id)
        # The save's turn comes before the write lock, so a reset that waits for another save holds up no agent.
        with one_local_save(LOCAL_SCOPE), write_transaction(db_uri=get_app_settings().database.uri) as session:
            save_kind_of_work(session=session, owner=owner, project_id=project_id, work_kind=work_kind,
                              pick=SHIPPED_PICKS[work_kind])
            # Inside the transaction, so a version that can't be removed leaves the picks as they were.
            reset_kind_skill(session=session, work_kind=work_kind)
        with read_transaction(db_uri=get_app_settings().database.uri) as session:
            return _read(session, project_id)
