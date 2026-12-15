"""A person's saved doc themes: list, save, overwrite and delete.

Each person reads and writes only their own (cowork.services.doc_themes). The
body of a save or an overwrite is a doc theme (cowork.docs.theme), checked by
the validator set_theme uses.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, Depends, HTTPException, Response, status

from cowork.api.v1.permissions import AuthenticatedInOrgMode, WindowProof, require
from cowork.db.scoped import ScopedSessionDep
from cowork.schemas.doc_themes import DocThemeResponse
from cowork.services.doc_themes import DocThemeRefusal, DocThemeService

router = APIRouter(dependencies=[Depends(require(AuthenticatedInOrgMode))])


def _refused(err: DocThemeRefusal) -> HTTPException:
    return HTTPException(status_code=err.status, detail={"code": err.code, "message": err.message})


@router.get("/")
def list_doc_themes(scoped: ScopedSessionDep) -> list[dict[str, Any]]:
    return [DocThemeResponse.serialize(row) for row in DocThemeService(scoped).list_themes()]


@router.post("/", status_code=status.HTTP_201_CREATED, dependencies=[Depends(require(WindowProof))])
def save_doc_theme(scoped: ScopedSessionDep, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    try:
        row = DocThemeService(scoped).create(body)
    except DocThemeRefusal as err:
        raise _refused(err) from None
    return DocThemeResponse.serialize(row)


@router.put("/{theme_id}", dependencies=[Depends(require(WindowProof))])
def overwrite_doc_theme(theme_id: str, scoped: ScopedSessionDep, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    try:
        row = DocThemeService(scoped).update(theme_id, body)
    except DocThemeRefusal as err:
        raise _refused(err) from None
    return DocThemeResponse.serialize(row)


@router.delete(
    "/{theme_id}", status_code=status.HTTP_204_NO_CONTENT, dependencies=[Depends(require(WindowProof))]
)
def delete_doc_theme(theme_id: str, scoped: ScopedSessionDep) -> Response:
    try:
        DocThemeService(scoped).delete(theme_id)
    except DocThemeRefusal as err:
        raise _refused(err) from None
    return Response(status_code=status.HTTP_204_NO_CONTENT)
