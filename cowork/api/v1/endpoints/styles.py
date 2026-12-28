"""GET /styles: anton's catalog of page styles, for the app's pickers
(ENG-5738): org branding's Advanced section (house style, allowed styles)
and the style gallery.

Each entry is ``{slug, name, family, tier, page_kinds, one_line}``, in the
catalog's order (``anton.core.artifacts.styles.catalog.summary``). An anton
that predates the catalog answers an empty list, which the app shows as no
choice to make.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends

from cowork.api.v1.permissions import AuthenticatedInOrgMode, require
from cowork.services.org_branding import style_catalog

logger = logging.getLogger(__name__)

router = APIRouter(dependencies=[Depends(require(AuthenticatedInOrgMode))])


@router.get("")
def list_styles() -> list[dict[str, Any]]:
    catalog = style_catalog()
    if catalog is None:
        return []
    try:
        return list(catalog.summary())
    except Exception:
        logger.exception("Could not read anton's style catalog", extra={"event": "styles_catalog_failed"})
        return []
