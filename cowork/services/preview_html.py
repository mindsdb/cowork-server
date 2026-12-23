"""What an HTML artifact preview gets injected, and in what order.

Kept in services rather than beside the HTTP helpers, because preview_proxy
imports it too and cowork/services/ holds no imports from cowork.api today.
"""
from __future__ import annotations

from cowork.services.comments_layer import inject_layer
from cowork.services.preview_shim import inject_shim


def prepare_preview_html(html: str, *, comment_layer: int | None, pdf_assets: str | None = None) -> str:
    """The shim first, then the comment layer of ``comment_layer``'s version
    when the renderer asked for one (``None``: no layer).

    Order matters in both directions: the shim has to precede the page's own
    scripts, and the layer has to sit at the end of the body where its
    absolutely positioned nodes belong. ``pdf_assets`` goes to the shim (see
    inject_shim).
    """
    prepared = inject_shim(html, pdf_assets=pdf_assets)
    return inject_layer(prepared, comment_layer) if comment_layer else prepared
