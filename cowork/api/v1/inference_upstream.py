"""What the routes that call MindsHub inference as the person share: the
videos (ENG-6075), the voice picker (ENG-6108) and the speech relay
(ENG-6109). The caller's settings, inference's base and the caller's
credential, the request headers, and inference's refusals as ``{code,
message}``."""
from __future__ import annotations

import logging

import httpx
from fastapi import HTTPException, Request, status

from cowork.db.scoped import TenantScope
from cowork.db.units import run_db

logger = logging.getLogger(__name__)

#: Inference's statuses for a gateway that may have started the job before it
#: failed to answer: a create that ends in one of them is listed, not resent.
MAY_HAVE_STARTED = frozenset({502, 503, 504})
MAYBE_STARTED_MESSAGE = (
    "The video may have started anyway. List your videos (GET /api/v1/videos) before you send it again."
)


async def load_settings(scope: TenantScope):
    """The caller's settings, read on the database's threads."""
    from cowork.services.settings import unit_setting_service

    return await run_db(lambda session: unit_setting_service(session).load(), scope=scope)


def upstream(request: Request) -> tuple[str, str]:
    """Inference's base and the caller's credential, as the comments proxy
    resolves them: the person's stored key and endpoint on a desktop, their
    own bearer on this deployment's inference in org mode."""
    from cowork.services.comments_proxy import resolve_comments_upstream

    base, credential = resolve_comments_upstream(request)
    if not base:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Inference isn't configured.")
    if not credential:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Sign in to MindsHub to use this.")
    return base, credential


def headers(credential: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {credential}", "Accept": "application/json"}


def upstream_error(
    response: httpx.Response, *, creating: bool = False,
    refused: str = "video_refused", refused_message: str = "Inference refused the video.",
) -> HTTPException:
    """Inference's refusal, as ``{code, message}`` with its own status: its
    codes (``content_policy_violation``, ``service_overloaded``,
    ``rate_limited``, ``zdr_restricted``, ``video_not_ready``,
    ``video_not_found``, ``video_expired``) pass through. A 502/503/504 keeps
    its status; on a create it also says the job may have started
    (``mayHaveStarted``), since a gateway can fail after inference accepted
    it. Any other server error, or an answer that isn't JSON, is a 502.
    *refused* and *refused_message* name a refusal that says nothing itself."""
    try:
        payload = response.json()
    except ValueError:
        payload = None
    code_status = response.status_code
    error = payload.get("error") if isinstance(payload, dict) and isinstance(payload.get("error"), dict) else payload
    if not isinstance(error, dict):
        error = {}
    if code_status >= 500:
        logger.warning("inference answered %s", code_status)
        if code_status not in MAY_HAVE_STARTED:
            code_status = status.HTTP_502_BAD_GATEWAY
    # deny_detail first: a gateway refusal's specific reason (zdr_restricted)
    # rides there, under a generic code.
    detail = {
        "code": str(error.get("deny_detail") or error.get("code") or error.get("type") or ("inference_unavailable" if code_status >= 500 else refused))[:100],
        "message": str(error.get("message") or ("Inference couldn't be reached." if code_status >= 500 else refused_message))[:500],
    }
    if creating and code_status in MAY_HAVE_STARTED:
        detail["mayHaveStarted"] = True
        detail["message"] = f"{detail['message']} {MAYBE_STARTED_MESSAGE}"
    return HTTPException(status_code=code_status, detail=detail)


def unreachable(exc: httpx.RequestError, *, creating: bool = False) -> HTTPException:
    """Inference didn't answer. A create that timed out may still have started."""
    logger.warning("couldn't reach inference: %s", type(exc).__name__)
    detail: dict = {"code": "inference_unavailable", "message": "Couldn't reach inference."}
    if creating and not isinstance(exc, httpx.ConnectError):
        detail["mayHaveStarted"] = True
        detail["message"] = f"{detail['message']} {MAYBE_STARTED_MESSAGE}"
    return HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=detail)
