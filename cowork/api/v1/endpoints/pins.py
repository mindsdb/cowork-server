from fastapi import APIRouter, Depends, HTTPException, status

from cowork.api.v1.permissions import AuthenticatedInOrgMode, WindowProof, require
from cowork.db.scoped import ScopedSessionDep
from cowork.schemas.pins import PinRequest
from cowork.services.pins import PinService


# AuthenticatedInOrgMode, declared explicitly: ScopedSessionDep already fails
# closed on its own (MissingTenantScopeError -> 401, cowork/db/scoped.py)
# whenever org mode has no org in scope. Declaring it too makes the
# requirement visible to a route walker instead of something only
# discoverable by reading scoped.py.
router = APIRouter(dependencies=[Depends(require(AuthenticatedInOrgMode))])

_SUPPORTED_TYPES = {"project", "conversation", "schedule"}


@router.get("/")
def list_pins(scoped: ScopedSessionDep):
    return {"pins": PinService(scoped).list_pins()}


@router.post("/", status_code=status.HTTP_201_CREATED, dependencies=[Depends(require(WindowProof))])
def pin_item(body: PinRequest, scoped: ScopedSessionDep):
    if body.item_type not in _SUPPORTED_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported pin type. Must be one of: {sorted(_SUPPORTED_TYPES)}",
        )
    pin = PinService(scoped).pin_item(body.item_type, body.item_id, body.title)
    return {"pin": pin}


@router.post("/{item_id}/visit", dependencies=[Depends(require(WindowProof))])
def record_visit(item_id: str, scoped: ScopedSessionDep, auto_pin: bool = False, title: str | None = None):
    """Record that a conversation was opened. Used for recents ordering."""
    if auto_pin:
        PinService(scoped).pin_item("conversation", item_id, title)
    return {"ok": True}


@router.delete("/{item_id}", dependencies=[Depends(require(WindowProof))])
def unpin_item(item_id: str, scoped: ScopedSessionDep, item_type: str = "conversation"):
    if not PinService(scoped).unpin_item(item_type, item_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Pin not found.")
    return {"ok": True}
