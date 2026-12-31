"""Publish API endpoints — publish/unpublish HTML artifacts to MindsHub.

Ported from cowork/server/routes/utilities.py (publish section).
"""
from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, StrictBool, model_validator

from cowork.api.v1.artifact_scope import AdoptedRowsDep
from cowork.api.v1.endpoints.connectors.connections import require_app_secret
from cowork.api.v1.permissions import DesktopOnly, WindowProof, require
from cowork.db.scoped import TenantScope, get_tenant_scope
from cowork.schemas.artifact_access import ArtifactAccessRequest
from cowork.services.datasource_approval import DatasourceApprovalUnavailable, DatasourceKey

from cowork.services import artifact_stats as _stats
from cowork.services.publish import (
    PublisherUnavailable,
    PublishUrlMissing,
    ShareOrgRequired,
    WebsiteRefused,
    activate_version as _activate_version,
    desktop_artifact_and_base as _desktop_artifact,
    desktop_publish_context as _desktop_context,
    desktop_publish_credential as _desktop_credential,
    list_publishable,
    list_versions as _list_versions,
    pending_datasources as _pending,
    publish_artifact as _publish,
    unpublish_artifact as _unpublish,
    update_artifact as _update,
)

# The whole publish surface is desktop-only: it addresses artifacts by absolute
# server path and resolves the credential from stored provider settings, neither of
# which exists in an org deployment. Auto-publish is the org path instead. Every
# route resolves paths, and reads publish history, only inside the caller's own
# scope: a person's partition where projects are personal.
router = APIRouter(dependencies=[Depends(require(DesktopOnly))])
ScopeDep = Annotated[TenantScope, Depends(get_tenant_scope)]


class _AccessBody(BaseModel):
    # Mutually exclusive publish modes (ENG-322):
    #   public     — anyone with the link
    #   password   — visitors must enter `password`
    #   restricted — only `emails` and/or everyone in the owner's org, or the
    #                owner alone when `owner_only` is set
    mode: Literal["public", "password", "restricted"] = "public"
    password: str | None = None
    emails: list[str] = []
    org_allowed: bool = False
    # Explicit "only me": a restricted publish with no emails and no org.
    # Without this flag that combination degrades to public (ENG-1769).
    owner_only: bool = False


class _ApprovedDatasource(BaseModel):
    engine: str
    name: str


def _approved(items: list[_ApprovedDatasource], request: Request) -> frozenset[DatasourceKey] | None:
    """The connections this request approves sending credentials for. An
    approval carries the desktop app's secret: agent code on the same machine
    can call this route too."""
    if not items:
        return None
    require_app_secret(request)
    return frozenset(DatasourceKey(item.engine, item.name) for item in items)


class _PublishBody(BaseModel):
    path: str
    # Back-compat: a bare top-level password still publishes password-protected.
    # New clients send the structured `access` object instead. Only a hash (and,
    # for restricted, the email list) leaves this machine; plaintext stays in
    # .published.json for the in-app reveal.
    password: str | None = None
    access: _AccessBody | None = None
    approved_datasources: list[_ApprovedDatasource] = []


class _UpdateBody(BaseModel):
    path: str
    approved_datasources: list[_ApprovedDatasource] = []


class _ActivateBody(BaseModel):
    path: str
    md5: str


class _StatsTrackingBody(BaseModel):
    """At least one setting; an omitted one stays as it is."""

    path: str
    enabled: StrictBool | None = None
    require_email: StrictBool | None = None

    @model_validator(mode="after")
    def _one_setting(self):
        if self.enabled is None and self.require_email is None:
            raise ValueError("Send enabled, require_email or both")
        return self


# Plain `def`: the first look at a project's .anton walks it.
@router.get("/")
def list_publishable_endpoint(scope: ScopeDep, adopted: AdoptedRowsDep):
    return list_publishable(scope=scope, adopted=adopted)


# Plain `def`: it reads the approval table and the vault.
@router.get("/datasources")
def pending_datasources_endpoint(scope: ScopeDep, adopted: AdoptedRowsDep, path: str = Query(...)):
    try:
        return {"pending": _pending(path, scope=scope, adopted=adopted)}
    except FileNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ValueError as e:
        # ensure_full_id: metadata.json can't be read.
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except DatasourceApprovalUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))


# Plain `def`: publishing renders a Markdown page in the conversion process
# and uploads the bundle, both blocking, so FastAPI runs it in its threadpool,
# off the event loop. A typed refusal (an HTTPException) answers with its own
# status: 413, 429 or 500 for a Markdown page, 413 for a bundle too large.
@router.post("/", dependencies=[Depends(require(WindowProof))])
def publish_artifact(req: _PublishBody, request: Request, scope: ScopeDep, adopted: AdoptedRowsDep):
    try:
        approved = _approved(req.approved_datasources, request)
        artifact, artifacts_base, api_key, publish_url = _desktop_context(
            req.path, scope=scope, adopted=adopted
        )
        # The publisher resolves datasource secrets from the connector vault,
        # which is keyed by the scope wherever connections are partitioned;
        # without it the publisher would look in the shared root. This router
        # is local-only, so the scope is LOCAL_SCOPE (the unkeyed vault) or a
        # person's own partition.
        return _publish(
            artifact,
            artifacts_base=artifacts_base,
            api_key=api_key,
            publish_url=publish_url,
            password=req.password,
            access=ArtifactAccessRequest.of_publisher(req.access.model_dump()) if req.access else None,
            scope=scope,
            approved_datasources=approved,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except (PublisherUnavailable, DatasourceApprovalUnavailable) as e:
        raise HTTPException(status_code=503, detail=str(e))
    except (ShareOrgRequired, WebsiteRefused) as e:
        # Refused before anything was published; the app reads the code.
        return JSONResponse(e.refusal().model_dump(), status_code=e.status_code)
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e))


@router.post("/update", dependencies=[Depends(require(WindowProof))])
def update_artifact(req: _UpdateBody, request: Request, scope: ScopeDep, adopted: AdoptedRowsDep):
    try:
        return _update(
            req.path, scope=scope,
            approved_datasources=_approved(req.approved_datasources, request),
            adopted=adopted,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except (PublisherUnavailable, DatasourceApprovalUnavailable) as e:
        raise HTTPException(status_code=503, detail=str(e))
    except (ShareOrgRequired, WebsiteRefused) as e:
        # Refused before anything was published; the app reads the code.
        return JSONResponse(e.refusal().model_dump(), status_code=e.status_code)
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e))


# Plain `def`: it waits for the folder's publish lock, which a publish
# running in the threadpool may hold.
@router.delete("/", dependencies=[Depends(require(WindowProof))])
def unpublish_artifact(
    scope: ScopeDep,
    adopted: AdoptedRowsDep,
    path: str = Query(..., description="Absolute path to the published HTML artifact"),
):
    try:
        try:
            artifact, artifacts_base, api_key, publish_url = _desktop_context(
                path, scope=scope, adopted=adopted
            )
        except PublishUrlMissing:
            # No publisher: the unpublish still answers 404 for an artifact with no publish record.
            found = _desktop_artifact(path, scope=scope, adopted=adopted)
            artifact, artifacts_base, api_key, publish_url = found.artifact, found.artifacts_base, "", ""
        return _unpublish(
            artifact, artifacts_base=artifacts_base,
            api_key=api_key, publish_url=publish_url, scope=scope,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except PublisherUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e))


# Plain `def`: it looks through project folders, then calls the publishing service.
@router.get("/versions")
def list_versions_endpoint(
    scope: ScopeDep,
    adopted: AdoptedRowsDep,
    path: str = Query(..., description="Absolute path to the published artifact"),
):
    try:
        return _list_versions(path, scope=scope, adopted=adopted)
    except FileNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except PublisherUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e))


# A plain `def`: the rollback waits for its folder's publish lock and calls
# the publishing service, both off the event loop.
@router.post("/activate", dependencies=[Depends(require(WindowProof))])
def activate_version_endpoint(req: _ActivateBody, scope: ScopeDep, adopted: AdoptedRowsDep):
    try:
        return _activate_version(req.path, req.md5, scope=scope, adopted=adopted)
    except FileNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except PublisherUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e))


def _stats_credential() -> tuple[str, str]:
    """(api_key, publish_url), or the code the stats panel shows as "Reconnect".

    Only the credential lookup's ValueError gets the code; a ValueError from
    path resolution stays an ordinary 400.
    """
    try:
        return _desktop_credential()
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": _stats.PUBLISH_CREDENTIAL_MISSING_CODE, "message": str(e)},
        ) from e


# Plain `def` routes: FastAPI runs them in its threadpool, so the call to the
# publishing service does not block the event loop.
@router.get("/stats")
def artifact_stats_endpoint(
    scope: ScopeDep,
    adopted: AdoptedRowsDep,
    path: str = Query(..., description="Absolute path to the published artifact"),
):
    api_key, publish_url = _stats_credential()
    try:
        report_id = _stats.report_id_for_path(path, scope=scope, adopted=adopted)
        return _stats.fetch_stats(publish_url=publish_url, key=api_key, report_id=report_id)
    except _stats.STATS_ROUTE_ERRORS as e:
        raise _stats.stats_http_exception(e, desktop=True) from e


@router.put("/stats/tracking", dependencies=[Depends(require(WindowProof))])
def set_stats_tracking_endpoint(req: _StatsTrackingBody, scope: ScopeDep, adopted: AdoptedRowsDep):
    api_key, publish_url = _stats_credential()
    try:
        report_id = _stats.report_id_for_path(req.path, scope=scope, adopted=adopted)
        return _stats.set_tracking(
            publish_url=publish_url, key=api_key, report_id=report_id,
            enabled=req.enabled, require_email=req.require_email,
        )
    except _stats.STATS_ROUTE_ERRORS as e:
        raise _stats.stats_http_exception(e, desktop=True) from e


@router.get("/stats/viewers/{viewer_id}")
def artifact_stats_viewer_endpoint(
    viewer_id: str,
    scope: ScopeDep,
    adopted: AdoptedRowsDep,
    path: str = Query(..., description="Absolute path to the published artifact"),
):
    """One viewer's visits and per-section times, as the publishing service returns them."""
    api_key, publish_url = _stats_credential()
    try:
        report_id = _stats.report_id_for_path(path, scope=scope, adopted=adopted)
        return _stats.fetch_viewer(
            publish_url=publish_url, key=api_key, report_id=report_id, viewer_id=viewer_id,
        )
    except _stats.STATS_ROUTE_ERRORS as e:
        raise _stats.stats_http_exception(e, desktop=True) from e


@router.delete("/stats", status_code=status.HTTP_204_NO_CONTENT, dependencies=[Depends(require(WindowProof))])
def delete_artifact_stats_endpoint(
    scope: ScopeDep,
    adopted: AdoptedRowsDep,
    path: str = Query(..., description="Absolute path to the published artifact"),
):
    """Delete the artifact's viewer analytics: views, visits and viewers."""
    api_key, publish_url = _stats_credential()
    try:
        report_id = _stats.report_id_for_path(path, scope=scope, adopted=adopted, allow_website=True)
        _stats.delete_stats(publish_url=publish_url, key=api_key, report_id=report_id)
    except _stats.STATS_ROUTE_ERRORS as e:
        raise _stats.stats_http_exception(e, desktop=True) from e
    return Response(status_code=status.HTTP_204_NO_CONTENT)
