"""Desktop main registers the hashes of a hosted session's capabilities after each start."""

from collections.abc import Callable, Coroutine
from typing import Annotated, Any, cast

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import Field, RootModel, StringConstraints
from sqlmodel import col, select

from cowork import app_secret, capability_tokens
from cowork.api.v1.endpoints.guards import require_single_user
from cowork.api.v1.permissions import LoopbackDesktopOnly, WindowProof, require
from cowork.capability_tokens import CapabilityPurpose, HashConflict, LaunchClosed, SessionScope
from cowork.coding import anthropic_access
from cowork.common.settings.runtime_credential import missing_minds_key_message
from cowork.factory.contract import HOSTED_HARNESSES, LAUNCH_SEQ_HEADER
from cowork.factory.events import Harness, SessionLaunchingData
from cowork.factory.models import FactoryEventRow
from cowork.factory.session_launches import LaunchSequenceError, launch_for_sequence
from cowork.factory.write_path import read_transaction, writer_lock

SHA256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9A-Fa-f]{64}$")]


class SessionHashes(RootModel[dict[CapabilityPurpose, SHA256Hex]]):
    root: dict[CapabilityPurpose, SHA256Hex] = Field(min_length=1)


def _registration_store(request: Request) -> str:
    db_uri = getattr(request.state, "factory_registration_store", None)
    if db_uri is None:
        raise HTTPException(status_code=401, detail="Unauthorized")
    return db_uri


RegistrationStore = Annotated[str, Depends(_registration_store)]
LaunchSequence = Annotated[int | None, Header(
    alias=LAUNCH_SEQ_HEADER, gt=0,
    description="The seq of this process's recorded session.launching event. Required after a relaunch.",
)]


class _RegistrationRoute(APIRoute):
    """FastAPI normally includes rejected inputs in a 422, even an accidentally supplied raw token."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def register(request: Request) -> Response:
            try:
                return await handler(request)
            except RequestValidationError as error:
                if any(issue["loc"][0] == "header" for issue in error.errors()):
                    raise HTTPException(status_code=422, detail="expected a positive X-Cowork-Launch-Seq") from None
                raise HTTPException(status_code=422, detail="expected SHA-256 hashes keyed by purpose") from None

        return register


router = APIRouter(route_class=_RegistrationRoute, dependencies=[
    Depends(require(LoopbackDesktopOnly)), Depends(require_single_user),
])


def _last_launch(*, db_uri: str, session_id: str, expected_seq: int | None, open_only: bool) -> FactoryEventRow | None:
    with read_transaction(db_uri=db_uri) as db:
        try:
            row = launch_for_sequence(session=db, session_id=session_id, expected_seq=expected_seq)
        except LaunchSequenceError as error:
            raise HTTPException(status_code=error.status_code, detail=str(error)) from None
        if row is None:
            return None
        if open_only:
            # The hook adapter confirms the process exit for /exit. In-process
            # /clear and /resume end a conversation and keep the same launch.
            ended = db.exec(select(FactoryEventRow.seq).where(
                FactoryEventRow.session_id == session_id, FactoryEventRow.seq > row.seq,
                FactoryEventRow.kind == "session.ended", col(FactoryEventRow.source).in_(("launcher", "hook")),
            ).limit(1)).first()
            if ended is not None:
                return None
        return row


def _session_scope(*, db_uri: str, session_id: str, expected_seq: int | None) -> SessionScope:
    row = _last_launch(db_uri=db_uri, session_id=session_id, expected_seq=expected_seq, open_only=True)
    if row is None:
        raise HTTPException(status_code=404, detail="unknown session")
    # Only the desktop's launcher registers hashes via HTTP. Engine tokens are minted in process.
    if row.harness not in HOSTED_HARNESSES:
        raise HTTPException(status_code=403, detail="session is not hosted")
    launch = SessionLaunchingData.model_validate(row.data)
    return SessionScope(
        db_uri=db_uri, user_id=row.user_id, project_id=row.project_id, work_item_id=row.work_item_id,
        harness=cast(Harness, row.harness), flow_agent=launch.flow_agent, launch_mode=launch.launch_mode,
        launch_seq=row.seq,
    )


@router.put("/sessions/{session_id}/tokens", status_code=204)
def put_tokens(
    session_id: str, body: SessionHashes, request: Request, db_uri: RegistrationStore, launch_seq: LaunchSequence = None,
) -> Response:
    hashes = {purpose: bytes.fromhex(value) for purpose, value in body.root.items()}
    tab = None
    if "inference" in hashes:
        if not app_secret.window_proof_matches(given=request.headers.get(app_secret.WINDOW_PROOF_HEADER)):
            raise WindowProof.refusal(request=request)
        tab = anthropic_access.desktop_access.tab(session_id)
        if tab is None:
            raise HTTPException(status_code=403, detail=missing_minds_key_message())
    # A replacement launch must wait until the registry has installed these hashes.
    with writer_lock(db_uri=db_uri):
        scope = _session_scope(db_uri=db_uri, session_id=session_id, expected_seq=launch_seq)
        try:
            capability_tokens.register_hashes(session_id=session_id, scope=scope, hashes=hashes, anthropic_tab=tab)
        except LaunchClosed:
            raise HTTPException(status_code=404, detail="unknown session") from None
        except HashConflict as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except PermissionError as error:
            raise HTTPException(status_code=403, detail=str(error)) from error
    return Response(status_code=204)


@router.delete("/sessions/{session_id}/tokens", status_code=204)
def delete_tokens(session_id: str, db_uri: RegistrationStore, launch_seq: LaunchSequence = None) -> Response:
    with writer_lock(db_uri=db_uri):
        row = _last_launch(db_uri=db_uri, session_id=session_id, expected_seq=launch_seq, open_only=False)
        # Engines can have store-bound credentials without a recorded launch.
        # Keep that cleanup ordered before a new launch publishes its credentials.
        if row is None:
            capability_tokens.revoke_session(session_id=session_id, db_uri=db_uri, engine_only=True)
        else:
            capability_tokens.revoke_session(session_id=session_id, db_uri=db_uri, launch_seq=row.seq)
    return Response(status_code=204)
