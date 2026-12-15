"""The active desktop owner's kind rows, defaults, and first-agent prefill."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import ValidationError
from sqlmodel import Session, select

from cowork.api.v1.endpoints.guards import require_single_user
from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.ask_records import harness_offers
from cowork.factory.contract import StartHarness
from cowork.factory.environment import factory_owner_user_id
from cowork.factory.kind_of_work import (
    SHIPPED_PICKS, EngineStartEfforts, kind_row_for_edit, list_kind_of_work, resolve_start_prefill, save_kind_of_work,
    starting_mode,
)
from cowork.factory.kind_pick_contract import (
    FACTORY_DEFAULT_PICKS_PATH, FACTORY_KIND_OF_WORK_PATH, FACTORY_START_PREFILL_PATH,
    DefaultFamily, DefaultPickWrite, KindOfWorkPick, KindPickWrite, StartPrefill, UserDefaultPick,
)
from cowork.factory.launch_routes import factory_route
from cowork.factory.models import UserDefaultPickRow
from cowork.factory.start_routes import start_owner
from cowork.factory.work_item_contracts import WorkKind
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.services.projects import ProjectNotFoundError

router = APIRouter(dependencies=[Depends(require_single_user)])
_KIND = factory_route(FACTORY_KIND_OF_WORK_PATH) + "/{work_kind}"
_DEFAULTS = factory_route(FACTORY_DEFAULT_PICKS_PATH)
_WINDOW = [Depends(require(WindowProof))]
WindowOwner = Annotated[str, Depends(start_owner)]


def _owner() -> str:
    owner = factory_owner_user_id()
    if owner is None:
        raise HTTPException(status_code=401, detail="signed_in_account_required")
    return owner


@router.get(FACTORY_KIND_OF_WORK_PATH.removeprefix("/api/v1/factory"))
def kind_of_work_rows(project_id: UUID | None = None) -> list[KindOfWorkPick]:
    with read_transaction(db_uri=get_app_settings().database.uri) as session:
        return list_kind_of_work(session=session, owner=_owner(), project_id=str(project_id) if project_id else None)


@router.get(FACTORY_START_PREFILL_PATH.removeprefix("/api/v1/factory"))
def start_prefill(
    work_kind: WorkKind | None = None, project_id: UUID | None = None, harness: StartHarness | None = None,
) -> StartPrefill:
    owner = _owner()
    project = str(project_id) if project_id else None
    with read_transaction(db_uri=get_app_settings().database.uri) as session:
        try:
            # The mode the Start's work item starts in, which the Start reads the same way (``start_box``).
            mode = starting_mode(session=session, owner=owner, project_id=project, work_kind=work_kind)
            return resolve_start_prefill(session=session, owner=owner, project_id=project, work_kind=work_kind,
                                         mode=mode, harness=harness)
        except ProjectNotFoundError:
            raise HTTPException(status_code=404, detail="project_not_found") from None


@contextmanager
def _edit_kinds() -> Iterator[Session]:
    try:
        with write_transaction(db_uri=get_app_settings().database.uri) as session:
            yield session
    except ProjectNotFoundError:
        raise HTTPException(status_code=404, detail="project_not_found") from None


def _check_effort(session: Session, harness: str, body: DefaultPickWrite) -> None:
    """``harness`` is a kind's harness or a default's family. The user's own Codex takes ``CodexEffort``."""
    if harness in {"codex_engine", "codex"} and not EngineStartEfforts(session).offers(body.model, body.effort):
        raise HTTPException(status_code=422, detail="The Codex engine model does not offer this effort")
    if harness == "codex_tab" and not harness_offers(harness="codex_tab", effort=body.effort):
        raise HTTPException(status_code=422, detail="Codex does not offer this effort")


@router.put(_KIND, dependencies=_WINDOW)
def edit_kind(work_kind: WorkKind, body: KindPickWrite, owner: WindowOwner, project_id: UUID | None = None) -> KindOfWorkPick:
    with _edit_kinds() as session:
        _check_effort(session, body.harness, body)
        return save_kind_of_work(session=session, owner=owner, project_id=project_id, work_kind=work_kind, pick=body)


@router.post(_KIND + "/reset", dependencies=_WINDOW)
def reset_kind(work_kind: WorkKind, owner: WindowOwner, project_id: UUID | None = None) -> KindOfWorkPick:
    with _edit_kinds() as session:
        return save_kind_of_work(session=session, owner=owner, project_id=project_id, work_kind=work_kind,
                                 pick=SHIPPED_PICKS[work_kind])


@router.delete(_KIND, dependencies=_WINDOW, status_code=204)
def remove_kind(work_kind: WorkKind, owner: WindowOwner, project_id: UUID | None = None) -> Response:
    with _edit_kinds() as session:
        row = kind_row_for_edit(session=session, owner=owner, project_id=project_id, work_kind=work_kind)
        if row is not None:
            session.delete(row)
    return Response(status_code=204)


def _global_defaults(request: Request) -> None:
    if "project_id" in request.query_params:
        raise HTTPException(status_code=422, detail="Default picks apply to all projects")


defaults = APIRouter(prefix=_DEFAULTS)
_DEFAULT_WRITE = [*_WINDOW, Depends(_global_defaults)]


@defaults.get("", dependencies=[Depends(_global_defaults)])
def default_picks() -> list[UserDefaultPick]:
    with read_transaction(db_uri=get_app_settings().database.uri) as session:
        rows = session.exec(select(UserDefaultPickRow).where(UserDefaultPickRow.owner_user_id == _owner())
                            .order_by(UserDefaultPickRow.harness))
        return [UserDefaultPick.model_validate(row, from_attributes=True) for row in rows]


@defaults.put("/{harness}", dependencies=_DEFAULT_WRITE)
def edit_default(harness: DefaultFamily, body: DefaultPickWrite, owner: WindowOwner) -> UserDefaultPick:
    try:
        pick = UserDefaultPick(harness=harness, **body.model_dump())
    except ValidationError as error:
        raise HTTPException(status_code=422, detail=error.errors(include_context=False, include_input=False)) from None
    with write_transaction(db_uri=get_app_settings().database.uri) as session:
        _check_effort(session, harness, pick)
        session.merge(UserDefaultPickRow(owner_user_id=owner, **pick.model_dump()))
    return pick


@defaults.delete("/{harness}", dependencies=_DEFAULT_WRITE, status_code=204)
def remove_default(harness: DefaultFamily, owner: WindowOwner) -> Response:
    with write_transaction(db_uri=get_app_settings().database.uri) as session:
        row = session.get(UserDefaultPickRow, (owner, harness))
        if row is not None:
            session.delete(row)
    return Response(status_code=204)


router.include_router(defaults)
