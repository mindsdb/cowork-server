"""Artifact capabilities derived from each artifact's recorded owner."""
from __future__ import annotations

from fastapi import HTTPException, status

from cowork.principal import Principal, can_manage_org
from cowork.services.artifact_export import ExportSource, deck_export_formats, offered_export_formats
from cowork.services.artifact_metadata import is_widget
from cowork.services.product_permissions import has_product_permission
from cowork.services.sharing_contract import ShareRole

_OWNER_ONLY = "Only the artifact owner can change this draft"
_OWNER_UNKNOWN = "Artifact owner is unknown"


def artifact_capabilities(
    session,
    source,
    slug: str,
    *,
    resolution=None,
    export_source: ExportSource | None = None,
    display: str | None = None,
) -> dict:
    """Return the permissions the API will enforce for this artifact.

    Desktop is a single-user boundary. In organization mode the owner is a
    property of each ARTIFACT, not of its root: a project-level root is shared
    by every member of the project (ENG-2056), so the owner is the artifact's
    recorded attribution (legacy per-conversation roots: the conversation's
    creator). Project visibility grants review, never source mutation: a
    member of the project who doesn't own the artifact is a ``commenter``
    (cowork.services.sharing_contract.ShareRole), which is known here
    without asking MindsHub for the artifact's rule. An
    artifact nobody is recorded as owning says so with ``ownerUnknown``; one
    whose owner is known carries it as ``ownerUserId``.

    With ``export_source``, ``exportFormats`` lists the formats the export
    route accepts from this caller, from ``offered_export_formats`` alone:
    none for a caller who can't edit, and none in organization mode while
    org export is off.

    ``display`` is the artifact's metadata.json ``display``: a widget's
    capabilities say it can't be published or shared (with_display_limits).
    """
    scope = getattr(session, "scope", None)
    if not scope or not scope.org_mode:
        capabilities = {
            "role": ShareRole.OWNER.value,
            "canPreview": True,
            "canComment": True,
            "canEdit": True,
            "canAddressWithAgent": True,
            "canResolveComments": True,
        }
    else:
        if resolution is None:
            from cowork.services.artifact_ownership import resolve_artifact_owner

            resolution = resolve_artifact_owner(session, source, slug)
        owner_id = resolution.owner_user_id
        is_owner = bool(owner_id and scope.user_id and str(owner_id) == str(scope.user_id))
        capabilities = {
            "role": (ShareRole.OWNER if is_owner else ShareRole.COMMENTER).value,
            "canPreview": True,
            "canComment": True,
            "canEdit": is_owner,
            "canAddressWithAgent": is_owner,
            "canResolveComments": is_owner,
        }
        if resolution.unknown:
            capabilities["ownerUnknown"] = True
        elif owner_id:
            # Lets a member's client name the owner ("Shared by ...") instead
            # of a generic label. Every caller here is a member of the scope's
            # org, so the owner's id is theirs to see.
            capabilities["ownerUserId"] = str(owner_id)
    if export_source is not None:
        capabilities = with_export_formats(scope, capabilities, export_source)
    return with_display_limits(capabilities, display)


def with_display_limits(capabilities: dict, display: str | None) -> dict:
    """*capabilities* with ``canPublish`` and ``canShare`` false for a widget
    (metadata.json ``display: "widget"``, ENG-4684), which the publish and
    access routes refuse. Any other artifact's capabilities leave both keys
    out, and a missing key means the route decides as before."""
    if not is_widget(display):
        return capabilities
    return {**capabilities, "canPublish": False, "canShare": False}


def with_export_formats(scope, capabilities: dict, export_source: ExportSource) -> dict:
    """*capabilities* with ``exportFormats`` added, as ``artifact_capabilities`` adds it.

    The workspace response already holds its owner's capabilities, so it adds
    the field through this instead of resolving the owner again. Both answers
    then decide the list in this one place.
    """
    return {
        **capabilities,
        "exportFormats": offered_export_formats(
            source=export_source,
            can_edit=capabilities["canEdit"],
            org_mode=bool(scope and scope.org_mode),
        ),
        "deckExports": deck_export_formats(source=export_source, can_edit=capabilities["canEdit"]),
    }


def require_artifact_owner(session, source, slug: str, *, resolution=None) -> dict:
    capabilities = artifact_capabilities(session, source, slug, resolution=resolution)
    if not capabilities["canEdit"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=_OWNER_UNKNOWN if capabilities.get("ownerUnknown") else _OWNER_ONLY,
        )
    return capabilities


def may_delete_ownerless_artifact(
    session, source, slug: str, principal, *, resolution=None
) -> bool:
    """D7: an org admin may delete an artifact whose owner is unknown.

    The only thing `unknown` grants anyone. The principal must be the request's
    own (same user and org as the scope), and `can_manage_org` alone is not
    enough: without a principal there is no admin exception at all.

    ``resolution`` lets a caller that also checks ownership resolve once.
    """
    scope = getattr(session, "scope", None)
    if not scope or not scope.org_mode or not isinstance(principal, Principal):
        return False
    if principal.user_id != scope.user_id or principal.org_id != scope.org_id:
        return False
    if not can_manage_org(principal):
        return False
    if resolution is None:
        from cowork.services.artifact_ownership import resolve_artifact_owner

        resolution = resolve_artifact_owner(session, source, slug)
    return resolution.unknown


async def current_capabilities(scope, capabilities: dict) -> dict:
    """``capabilities`` narrowed to what the caller's product permissions allow right now."""
    if not capabilities["canEdit"]:
        return capabilities
    can_edit = await has_product_permission(scope, "artifact.manage")
    can_execute = await has_product_permission(scope, "product.execute")
    current = {
        **capabilities,
        "canEdit": can_edit,
        "canAddressWithAgent": capabilities["canAddressWithAgent"] and can_edit and can_execute,
        "canResolveComments": capabilities["canResolveComments"] and can_edit,
    }
    # The export route needs `artifact.manage` too, so it offers nothing here.
    if not can_edit and "exportFormats" in capabilities:
        current["exportFormats"] = []
    return current
