"""The repository facts and saved project lessons Cowork's Memories page lists and removes."""

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import JSONResponse

from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.ask_answers import AskError
from cowork.factory.repository_facts import (
    RepositoryFactList, RepositoryFactRemoval, RepositoryFactRemoved, list_repository_facts, remove_repository_fact,
)
from cowork.factory.start_routes import start_owner

router = APIRouter(prefix="/memory/repositories")


@router.get("", dependencies=[Depends(require(WindowProof))], response_model=RepositoryFactList)
def read_repository_facts(request: Request, response: Response) -> RepositoryFactList:
    owner = start_owner(request=request)
    response.headers["Cache-Control"] = "no-store"
    return list_repository_facts(db_uri=get_app_settings().database.uri, owner=owner)


@router.post("/remove", dependencies=[Depends(require(WindowProof))], response_model=RepositoryFactRemoved)
def remove_fact(body: RepositoryFactRemoval, request: Request) -> RepositoryFactRemoved | JSONResponse:
    owner = start_owner(request=request)
    try:
        return remove_repository_fact(db_uri=get_app_settings().database.uri, owner=owner, removal=body)
    except AskError as error:
        return JSONResponse(error.body, status_code=error.status_code)
