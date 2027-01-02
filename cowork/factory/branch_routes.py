"""The branch prefix setting, and the work item's branch check and creation.

The window reads and sets the prefix. Desktop main checks the branch name
while the next-agent ask shows, and makes the branch at the first start of an
agent that writes code, before it records the go. Both branch routes run Git
in the user's repositories with the environment desktop main sends, so, like
the worktree routes, each takes desktop main's bearer token even on a server
started with authentication off (cowork/factory/credentials.py), and the
window's proof, and runs only on a server that holds a launch hand-off. Both
run Git on the setup threads, so a remote that hangs holds none of the
threads the other routes share. While a creation runs, the window reads where
it stands in each repository from the run route, which runs no Git.
"""

import asyncio
from functools import partial
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from cowork import app_secret
from cowork.api.v1.endpoints.guards import require_single_user
from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.ask_answers import AskError
from cowork.factory.auto_mode import AUTO_DECLINED
from cowork.factory.branch_names import is_valid_prefix, normalize_prefix, proposed_name
from cowork.factory.branch_prefix import read_branch_prefix, save_branch_prefix, stored_branch_prefix
from cowork.factory.branch_runs import BranchRun, last_branch_run
from cowork.factory.contract import ASK_ID_MAX_CHARS
from cowork.factory.environment import factory_owner_user_id, require_factory_owner
from cowork.factory.handoff_answers import HandoffStart
from cowork.factory.setup_threads import off_the_shared_threads
from cowork.factory.start_routes import start_owner
from cowork.factory.token_routes import RegistrationStore
from cowork.factory.work_item_branch import (
    AskChanged,
    BlockedError,
    BranchBlocked,
    BranchCheck,
    BranchResult,
    GitFailed,
    GitFailure,
    InvalidBranchName,
    NoRepository,
    NoRepositoryReason,
    RepositoryCheck,
    branch_name_for,
    check_branch,
    create_branch,
)
from cowork.factory.work_item_contracts import FlowAgent, makes_branch
from cowork.factory.work_items import WorkItemNotFound, get_work_item, owned_work_item_id
from cowork.factory.worktree_routes import EnvironmentName, EnvironmentValue
from cowork.factory.write_path import read_transaction

router = APIRouter()
_GIT_ROUTE = [Depends(require(WindowProof)), Depends(require_single_user)]


class BranchPrefix(BaseModel):
    #: Null until it is filled; empty when the person cleared it.
    branch_prefix: str | None


class BranchPrefixUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    branch_prefix: str


class BranchRequest(BaseModel):
    """The body of a branch check and a branch creation."""

    model_config = ConfigDict(extra="forbid")

    flow_agent: FlowAgent
    #: Null asks for the proposed name.
    name: str | None = None
    environment: dict[EnvironmentName, EnvironmentValue]


class BranchCreateRequest(BranchRequest):
    """The body of a branch creation: a check's, and the ask the start answers."""

    ask_id: str = Field(min_length=1, max_length=ASK_ID_MAX_CHARS)
    approval: HandoffStart | None = None
    resume_opened_seq: int | None = Field(default=None, gt=0, strict=True)


class BranchRefusal(BaseModel):
    error: Literal["invalid_branch_prefix", "invalid_branch_name", "work_item_not_found"]


class AskChangedRefusal(BaseModel):
    """The ask isn't a next-agent ask for this work item and agent, or it closed."""

    error: Literal["ask_changed"]


class WorktreeUnavailableRefusal(BaseModel):
    error: Literal["code_worktree_unavailable"]


class AutoDeclinedRefusal(BaseModel):
    """Auto's start of an ask its rules don't cover, which waits on the user's Start (``cowork.factory.auto_mode``)."""

    error: Literal["auto_declined"]


class QueueWaitsRefusal(BaseModel):
    """A queued Start whose folder isn't free yet, so it still waits (``cowork.factory.queued_starts``)."""

    error: Literal["queue_waits"]


class NoRepositoryRefusal(BaseModel):
    """An agent that writes code, on a work item with no repository."""

    error: NoRepositoryReason


class BranchBlockedRefusal(BaseModel):
    """``branch_taken`` when a repository holds the name; for Fix my PR's head branch, ``branch_checked_out`` when a
    folder has it checked out and ``branch_diverged`` when it has commits the PR lacks; else ``repository_missing``
    when a repository is no longer in the Project or has no checkout on this computer."""

    error: BlockedError
    repositories: list[RepositoryCheck]


class GitFailedRefusal(BaseModel):
    """Git failed in each repository of ``failures``, in the work item's order: every one whose remote didn't answer
    the check, every one whose base couldn't be fetched, or the one where the branch or its record failed."""

    error: Literal["git_failed"]
    failures: list[GitFailure] = Field(min_length=1)


class BranchRunAnswer(BaseModel):
    #: Null while each Start of the work item since the sidecar started was refused for its ask, its branch name or
    #: having no repository. One refused for a repository with no checkout here leaves a run.
    run: BranchRun | None


def _refusal(status: int, error: str) -> JSONResponse:
    return JSONResponse(status_code=status, content=BranchRefusal.model_validate({"error": error}).model_dump())


def _owner() -> str:
    # As the worktree routes do: without a hand-off the window's proof checks nothing.
    owner = factory_owner_user_id()
    if owner is None or app_secret.held_handoff() is None:
        raise HTTPException(status_code=401, detail="signed_in_account_required")
    return owner


@router.get("/branch-prefix", dependencies=[Depends(require_single_user)], response_model=BranchPrefix)
async def get_branch_prefix() -> BranchPrefix:
    """The prefix, filled once from the GitHub login when it was never filled."""
    return BranchPrefix(branch_prefix=await read_branch_prefix())


@router.put(
    "/branch-prefix", dependencies=[Depends(require(WindowProof)), Depends(require_single_user)],
    response_model=BranchPrefix, responses={422: {"model": BranchRefusal}},
)
async def put_branch_prefix(body: BranchPrefixUpdate) -> BranchPrefix | JSONResponse:
    prefix = normalize_prefix(body.branch_prefix)
    if not is_valid_prefix(prefix):
        return _refusal(422, "invalid_branch_prefix")
    return BranchPrefix(branch_prefix=await save_branch_prefix(prefix))


@router.post(
    "/work-items/{work_item_id}/branch-check", dependencies=_GIT_ROUTE, response_model=BranchCheck,
    responses={404: {"model": BranchRefusal}, 422: {"model": BranchRefusal}},
)
async def post_branch_check(
    work_item_id: str, body: BranchRequest, db_uri: RegistrationStore,
) -> BranchCheck | JSONResponse:
    owner = _owner()
    try:
        item = await asyncio.to_thread(get_work_item, db_uri=db_uri, owner_user_id=owner, work_item_id=work_item_id)
    except WorkItemNotFound:
        return _refusal(404, "work_item_not_found")
    if not makes_branch(flow_agent=body.flow_agent, work_kind=item.work_kind):
        # This agent makes no branch, so its name is only shown: no GitHub call and no refusal.
        name = item.branch or body.name or proposed_name(item=item, prefix=await stored_branch_prefix())
    else:
        prefix = await read_branch_prefix() if item.branch is None and body.name is None else None
        try:
            name = branch_name_for(item=item, requested=body.name, prefix=prefix)
        except InvalidBranchName:
            return _refusal(422, "invalid_branch_name")
    try:
        return await off_the_shared_threads(partial(
            check_branch, db_uri=db_uri, item=item, flow_agent=body.flow_agent, name=name, environment=body.environment,
        ))
    except WorkItemNotFound:
        # The work item's Project went while the check ran.
        return _refusal(404, "work_item_not_found")


@router.post(
    "/work-items/{work_item_id}/branch", dependencies=_GIT_ROUTE, response_model=BranchResult,
    responses={
        404: {"model": BranchRefusal}, 409: {"model": BranchBlockedRefusal | NoRepositoryRefusal | AskChangedRefusal | WorktreeUnavailableRefusal | AutoDeclinedRefusal | QueueWaitsRefusal},
        422: {"model": BranchRefusal}, 503: {"model": GitFailedRefusal},
    },
)
async def post_branch(
    work_item_id: str, body: BranchCreateRequest, db_uri: RegistrationStore, request: Request,
) -> BranchResult | JSONResponse:
    owner = start_owner(request=request) if body.approval is not None or body.resume_opened_seq is not None else _owner()
    # A Start never waits on GitHub, so a name left to the server takes the stored prefix as it is.
    prefix = await stored_branch_prefix() if body.name is None else None
    try:
        return await off_the_shared_threads(partial(
            create_branch, db_uri=db_uri, owner_user_id=owner, work_item_id=work_item_id, ask_id=body.ask_id,
            flow_agent=body.flow_agent, name=body.name, prefix=prefix, environment=body.environment, approval=body.approval,
            resume_opened_seq=body.resume_opened_seq,
        ))
    except WorkItemNotFound:
        return _refusal(404, "work_item_not_found")
    except InvalidBranchName:
        return _refusal(422, "invalid_branch_name")
    except AskError as error:
        reason = error.body.get("reason")
        refusal: AutoDeclinedRefusal | WorktreeUnavailableRefusal | QueueWaitsRefusal | AskChangedRefusal
        if reason == AUTO_DECLINED:
            refusal = AutoDeclinedRefusal(error="auto_declined")
        elif reason == "code_worktree_unavailable":
            refusal = WorktreeUnavailableRefusal(error="code_worktree_unavailable")
        elif reason == "queue_waits":
            refusal = QueueWaitsRefusal(error="queue_waits")
        else:
            refusal = AskChangedRefusal(error="ask_changed")
        return JSONResponse(status_code=error.status_code, content=refusal.model_dump())
    except AskChanged:
        return JSONResponse(status_code=409, content=AskChangedRefusal(error="ask_changed").model_dump())
    except NoRepository as refusal:
        return JSONResponse(status_code=409, content=NoRepositoryRefusal(error=refusal.reason).model_dump())
    except BranchBlocked as blocked:
        return JSONResponse(status_code=409, content=BranchBlockedRefusal(
            error=blocked.error, repositories=blocked.repositories,
        ).model_dump())
    except GitFailed as failure:
        return JSONResponse(status_code=503, content=GitFailedRefusal(
            error="git_failed", failures=failure.failures,
        ).model_dump())


@router.get(
    "/work-items/{work_item_id}/branch-run", dependencies=[Depends(require_single_user)], response_model=BranchRunAnswer,
)
def get_branch_run(work_item_id: str, owner: str = Depends(require_factory_owner)) -> BranchRunAnswer:
    """Where the newest branch creation of one of the signed-in person's work items stands. It writes nothing, so it
    needs no window proof."""
    db_uri = get_app_settings().database.uri
    with read_transaction(db_uri=db_uri) as session:
        owned = owned_work_item_id(session=session, owner_user_id=owner, work_item_id=work_item_id)
    if owned is None:
        raise HTTPException(status_code=404, detail="work_item_not_found")
    return BranchRunAnswer(run=last_branch_run(work_item_id=owned))
