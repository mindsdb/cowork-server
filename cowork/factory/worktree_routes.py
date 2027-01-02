"""Desktop main prepares, transfers, restores and removes Factory working folders.

Setup runs the Project's commands in the user's repositories with the
environment the caller sends. So each route takes desktop main's bearer token
even on a server started with authentication off, where no token exists and
every request is refused (``FactoryBearerTokenMiddleware``). Each also takes
the window proof, and runs only on a server that holds a launch hand-off:
without one the proof checks nothing, and agent code that read the token from
cowork home's ``.env`` could call these routes.
"""

from functools import partial
from typing import Annotated, Literal, Self

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, StringConstraints, model_validator

from cowork import app_secret
from cowork.coding.control_errors import EngineRecordsDeleted
from cowork.coding.workspace import WorkspaceError
from cowork.factory.anton_launch import (
    AntonReopenReason, AntonTooOld, refuse_an_old_anton_opening, reopen_refused_anton_go,
)
from cowork.factory.branch_names import is_factory_branch_key
from cowork.factory import branch_worktrees, work_item_cleanup_stops
from cowork.factory.cloud import FactoryCaller
from cowork.factory.contract import ERROR_CODE_HEADER
from cowork.factory.write_path import read_transaction
from cowork.api.v1.endpoints.guards import require_single_user
from cowork.api.v1.permissions import WindowProof, require
from cowork.factory.environment import factory_owner_user_id
from cowork.factory.session_launches import LaunchSequenceError
from cowork.factory.setup_threads import off_the_shared_threads
from cowork.factory.sub_sessions import withdraw_refused_start
from cowork.factory.token_routes import LaunchSequence, RegistrationStore
from cowork.factory.work_item_contracts import FlowAgent
from cowork.factory.work_items import WorkItemNotFound
from cowork.factory.worktrees import (
    PreparedFolders,
    RefusalCode,
    SessionNotFound,
    WorktreeNotFound,
    WorktreeRefused,
    prepare_worktrees,
    release_worktrees,
    remove_worktree,
    restore_worktrees,
    worktree_key,
)


def _session_name(value: str) -> str:
    if is_factory_branch_key(value):
        raise ValueError("This name is reserved for branch worktrees")
    return value


SessionId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,128}$"), AfterValidator(_session_name)]
#: A name the OS can set: not empty, with no "=" and no NUL.
EnvironmentName = Annotated[str, StringConstraints(min_length=1, pattern=r"^[^=\x00]+$")]
EnvironmentValue = Annotated[str, StringConstraints(pattern=r"^[^\x00]*$")]

router = APIRouter(
    dependencies=[Depends(require(FactoryCaller)), Depends(require(WindowProof)), Depends(require_single_user)],
)


class PrepareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: SessionId
    #: Null only for the coordinator, which works on no work item. Its open
    #: launch names its project, and it gets each of the project's repositories.
    work_item_id: str | None
    flow_agent: FlowAgent
    retry_setup: bool = False
    part_label: str | None = None
    ask_id: str | None = None
    opened_seq: int | None = None
    expected_holder_session_id: SessionId | None = None
    #: The person's Start takes the folder from an agent that left a task running, which the start ends.
    take_background: bool = False
    env: dict[EnvironmentName, EnvironmentValue]

    @model_validator(mode="after")
    def _only_the_coordinator_has_no_work_item(self) -> Self:
        if (self.flow_agent == "coordinator") != (self.work_item_id is None):
            raise ValueError("the coordinator prepares on no work item, and every other agent on one")
        return self


class PreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ask_id: str
    opened_seq: int
    work_item_id: str
    flow_agent: FlowAgent
    part_label: str | None = None
    #: As ``PrepareRequest.take_background``, for the folder that Start would read.
    take_background: bool = False


class ReacquireRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: SessionId
    expected_holder_session_id: SessionId | None


class Acquired(BaseModel):
    acquired: bool


class Held(BaseModel):
    """The 409 when another agent holds the branch's folder or the opening moved on."""

    error: branch_worktrees.HeldCode
    #: The holding agents' names, set only for ``worktree_held``.
    held_by: str | None
    holder_session_id: str | None


class RestoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: SessionId
    env: dict[EnvironmentName, EnvironmentValue]


class ReleaseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: SessionId
    closed_work_item_id: str | None = None
    stopped_since: AwareDatetime | None = None

    @model_validator(mode="after")
    def _stopped_writer(self) -> Self:
        supplied_condition = self.model_fields_set & {"closed_work_item_id", "stopped_since"}
        if supplied_condition and (not self.closed_work_item_id or self.stopped_since is None):
            raise ValueError("a conditional release requires the closed item and the stopped timestamp")
        return self


class Removed(BaseModel):
    removed: bool


class Released(BaseModel):
    #: The IDs of the folders removed by this call.
    removed: list[str]


class WorktreeRefusal(BaseModel):
    """The 422 a refused prepare or restore answers."""

    error: RefusalCode
    git: str | None


class WorktreeMissing(BaseModel):
    """The 404 for a work item, session or worktree the owner doesn't have."""

    error: Literal["work_item_not_found", "session_not_found", "worktree_not_found"]


_REFUSALS = {409: {"model": Held}, 404: {"model": WorktreeMissing}, 422: {"model": WorktreeRefusal}}

def _owner() -> str:
    # Unlike edit_work_item, these routes don't ask for X-Cowork-Factory-Signed-In:
    # a local factory has no signed-in account to check.
    owner = factory_owner_user_id()
    if owner is None or app_secret.held_handoff() is None:
        raise HTTPException(status_code=401, detail="signed_in_account_required")
    return owner


def _refusal(error: WorktreeRefused) -> JSONResponse:
    return JSONResponse(status_code=422, content=WorktreeRefusal(error=error.code, git=error.git).model_dump())


def _missing(error: Literal["work_item_not_found", "session_not_found", "worktree_not_found"]) -> JSONResponse:
    return JSONResponse(status_code=404, content=WorktreeMissing(error=error).model_dump())


def _held(error: branch_worktrees.WorktreeHeld) -> JSONResponse:
    return JSONResponse(status_code=409, content=Held(
        error=error.code, held_by=error.holder.held_by, holder_session_id=error.holder.holder_session_id,
    ).model_dump())


#: Reacquire also answers 409 for a Codex · MindsHub agent whose records were deleted (``_records_deleted``).
_REACQUIRE_REFUSALS = {**_REFUSALS, 409: {"model": Held, "description": (
    "Another agent holds the branch's folder or the opening moved on. For a Codex · MindsHub agent whose records "
    'were deleted, the body holds only "detail", and X-MindsHub-Error-Code is records_deleted.'
)}}

#: Prepare also answers the go check's 409 ``anton_too_old`` (``cowork.factory.anton_launch.AntonTooOld``), before
#: it makes anything, for an opening whose recorded go picked Anton when this sidecar's Anton can't run a Factory
#: agent. That refusal, and the 422 ``anton_git_source_unwritable`` and ``anton_port_name_not_supported``, reopen
#: the opening's ask for a new pick (``cowork.factory.anton_launch.reopen_refused_anton_go``).
_PREPARE_REFUSALS = {**_REFUSALS, 409: {"model": Held, "description": (
    "Another agent holds the branch's folder or the opening moved on. For an opening whose recorded go picked "
    'Anton, the body holds only "detail", anton_too_old, with the go check\'s X-Cowork-Anton headers.'
)}}


def _records_deleted(error: EngineRecordsDeleted) -> JSONResponse:
    """The refusal Code's routes answer for the same agent (``cowork.api.v1.endpoints.coding._http_error``)."""
    return JSONResponse(status_code=409, content={"detail": EngineRecordsDeleted.message}, headers={ERROR_CODE_HEADER: EngineRecordsDeleted.code})


@router.post("/worktrees/preview", response_model=branch_worktrees.WorktreePreview, responses=_REFUSALS)
async def preview(body: PreviewRequest, db_uri: RegistrationStore):
    try:
        return await off_the_shared_threads(partial(branch_worktrees.preview, db_uri=db_uri, owner=_owner(), **body.model_dump()))
    except WorkItemNotFound:
        return _missing("work_item_not_found")
    except branch_worktrees.WorktreeHeld as error:
        return _held(error)
    except WorktreeRefused as error:
        return _refusal(error)
    except (WorkspaceError, OSError) as error:
        return _refusal(WorktreeRefused("checkout_failed", str(error)))


@router.get("/worktrees/authority/{session_id}", response_model=branch_worktrees.Authority,
            responses={404: {"model": WorktreeMissing}})
def authority(session_id: SessionId, db_uri: RegistrationStore):
    try:
        with read_transaction(db_uri=db_uri) as session:
            return branch_worktrees.authority(session=session, db_uri=db_uri, owner=_owner(), session_id=session_id)
    except SessionNotFound:
        return _missing("session_not_found")


@router.post("/worktrees/reacquire", response_model=Acquired, responses=_REACQUIRE_REFUSALS)
async def reacquire(body: ReacquireRequest, db_uri: RegistrationStore):
    """Give a stopped or idle agent its branch's folders back, stopping the idle agent that holds them.

    A Codex · MindsHub agent whose records were deleted gets 409 with
    ``X-MindsHub-Error-Code: records_deleted``, as Code answers its turns,
    and the holder keeps the folders.
    """
    try:
        await off_the_shared_threads(partial(
            branch_worktrees.reacquire, db_uri=db_uri, owner=_owner(), session_id=body.session_id,
            expected=body.expected_holder_session_id,
        ))
        return Acquired(acquired=True)
    except EngineRecordsDeleted as error:
        return _records_deleted(error)
    except WorktreeRefused as error:
        return _refusal(error)
    except (WorkspaceError, OSError) as error:
        return _refusal(WorktreeRefused("checkout_failed", str(error)))
    except branch_worktrees.WorktreeHeld as error:
        return _held(error)
    except SessionNotFound:
        return _missing("session_not_found")


@router.post("/worktrees", response_model=PreparedFolders, responses=_PREPARE_REFUSALS)
async def prepare(body: PrepareRequest, db_uri: RegistrationStore) -> PreparedFolders | JSONResponse:
    owner = _owner()
    try:
        if body.ask_id is not None and body.opened_seq is not None:
            await off_the_shared_threads(partial(
                refuse_an_old_anton_opening, db_uri=db_uri, owner=owner, ask_id=body.ask_id, opened_seq=body.opened_seq,
            ))
        return await off_the_shared_threads(partial(
            prepare_worktrees, db_uri=db_uri, owner_user_id=owner, session_id=body.session_id,
            work_item_id=body.work_item_id, flow_agent=body.flow_agent, environment=body.env, retry_setup=body.retry_setup,
            part_label=body.part_label, ask_id=body.ask_id, opened_seq=body.opened_seq,
            expected_holder_session_id=body.expected_holder_session_id, take_background=body.take_background,
        ))
    except AntonTooOld as refusal:
        await _reopen_refused_anton_go(body=body, owner=owner, db_uri=db_uri, reason="anton_too_old")
        return JSONResponse(status_code=refusal.status_code, content={"detail": refusal.detail}, headers=refusal.headers)
    except WorkItemNotFound:
        return _missing("work_item_not_found")
    except SessionNotFound:
        return _missing("session_not_found")
    except WorktreeRefused as error:
        if error.code == "anton_git_source_unwritable" or error.code == "anton_port_name_not_supported":
            await _reopen_refused_anton_go(body=body, owner=owner, db_uri=db_uri, reason=error.code)
        else:
            await _withdraw_refused_start(body=body, owner=owner, db_uri=db_uri)
        return _refusal(error)
    except (WorkspaceError, OSError) as error:
        await _withdraw_refused_start(body=body, owner=owner, db_uri=db_uri)
        return _refusal(WorktreeRefused("checkout_failed", str(error)))
    except branch_worktrees.WorktreeHeld as error:
        return _held(error)


async def _withdraw_refused_start(*, body: PrepareRequest, owner: str, db_uri: str) -> None:
    """Withdraw the ask of a sub-session whose folders could not be made (``sub_sessions.withdraw_refused_start``)."""
    if body.ask_id is not None:
        await off_the_shared_threads(partial(
            withdraw_refused_start, db_uri=db_uri, owner=owner, ask_id=body.ask_id, opened_seq=body.opened_seq,
        ))


async def _reopen_refused_anton_go(*, body: PrepareRequest, owner: str, db_uri: str, reason: AntonReopenReason) -> None:
    """Reopen the ask of the opening the prepare names, when its unused go picked Anton
    (``reopen_refused_anton_go``)."""
    if body.ask_id is not None:
        await off_the_shared_threads(partial(
            reopen_refused_anton_go, db_uri=db_uri, owner=owner, ask_id=body.ask_id, opened_seq=body.opened_seq,
            reason=reason,
        ))


@router.post("/worktrees/restore", response_model=PreparedFolders, responses=_REFUSALS)
async def restore(body: RestoreRequest, db_uri: RegistrationStore) -> PreparedFolders | JSONResponse:
    owner = _owner()
    try:
        return await off_the_shared_threads(partial(
            restore_worktrees, db_uri=db_uri, owner_user_id=owner, session_id=body.session_id, environment=body.env,
        ))
    except branch_worktrees.WorktreeHeld as error:
        return _held(error)
    except (SessionNotFound, WorkItemNotFound):
        return _missing("session_not_found")
    except (WorkspaceError, OSError) as error:
        return _refusal(WorktreeRefused("checkout_failed", str(error)))
    except WorktreeRefused as error:
        return _refusal(error)


@router.post("/worktrees/release", response_model=Released, responses={
    404: {"model": WorktreeMissing}, 409: {"description": "Closed work item or stopped writer changed"},
    503: {"description": "Stopped writer still has an admitted engine operation"},
    422: {"model": WorktreeRefusal}, 412: {"description": "Obsolete launch"}, 428: {"description": "Launch sequence required"},
})
def release(body: ReleaseRequest, db_uri: RegistrationStore, launch_seq: LaunchSequence = None) -> Released | JSONResponse:
    """Release the agent's ports and branch holds, or remove its private detached folders."""
    owner = _owner()
    try:
        if body.closed_work_item_id is not None and body.stopped_since is not None:
            work_item_cleanup_stops.release_stopped_writer(
                registered_store=db_uri, owner=owner, session_id=body.session_id, item_id=body.closed_work_item_id,
                seq=launch_seq, stopped_since=body.stopped_since,
            )
            return Released(removed=[])
        return Released(removed=release_worktrees(
            db_uri=db_uri, owner_user_id=owner, session_id=body.session_id, expected_seq=launch_seq,
        ))
    except LaunchSequenceError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from None
    except SessionNotFound:
        return _missing("session_not_found")
    except WorktreeRefused as error:
        return _refusal(error)
    except (WorkspaceError, OSError) as error:
        return _refusal(WorktreeRefused("checkout_failed", str(error)))


@router.delete("/worktrees/{worktree_id}", response_model=Removed, responses=_REFUSALS)
def remove(worktree_id: str, db_uri: RegistrationStore) -> Removed | JSONResponse:
    # A worktree id is a database key (``wt_`` and a uuid hex), never a path or
    # an argument to git. The key is rebuilt from its number, so no request
    # text reaches the row that feeds git; any other text matches no row.
    owner = _owner()
    key = worktree_key(worktree_id)
    if key is None:
        return _missing("worktree_not_found")
    try:
        return Removed(removed=remove_worktree(db_uri=db_uri, owner_user_id=owner, worktree_id=key))
    except branch_worktrees.WorktreeHeld as error:
        return _held(error)
    except WorktreeNotFound:
        return _missing("worktree_not_found")
    except WorktreeRefused as error:
        return _refusal(error)
    except (WorkspaceError, OSError) as error:
        return _refusal(WorktreeRefused("checkout_failed", str(error)))
