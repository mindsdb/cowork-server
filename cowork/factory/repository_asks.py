"""``repository_add``: a running agent adds one of the Project's repositories to its work item, only on the person's
Allow once in Cowork's window.

The call checks its arguments before any ask opens: the name must name one of the Project's repositories a work item
can take, with a checkout on this computer, the work item must be open, and the repository must not be one of the
work item's already. A Claude Code agent's repository must not be one the Project declined for Claude Code
(``claude_trust.declines_repository``): that answer outweighs an Allow once, as each relaunch leaves a declined
repository's folder off the agent's folders. Its ask, of kind ``repository_add``, holds the call until the window's
Allow once or Deny, or until its deadline, as a draft PR's ask does (``cowork.factory.draft_prs``). No terminal prompt
answers it.

The Allow adds the repository after the work item's last one, at its default branch, and gives the asking agent a
folder there. Once the work item's branch exists, the Allow also makes it in the added repository, so every later
writer finds it there. An agent that writes no code gets a detached worktree (``worktrees.add_reader_worktree``),
and a writer gets the branch's folder, held as its other folders are (``branch_worktrees.add_branch_folder``).
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections import OrderedDict
from concurrent.futures import Future
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from threading import Lock
from typing import Literal

from pydantic import BaseModel
from sqlmodel import col, select

from cowork.capability_tokens import SessionScope
from cowork.coding.project_models import RepositoryResource
from cowork.coding.redaction import sanitize
from cowork.coding.workspace import WorkspaceError
from cowork.factory.ask_answers import ReachesPeopleAnswer, WindowAnswer, prepare_opening
from cowork.factory.ask_broker import AskHold, HoldLost, call_cancel_reason, get_ask_broker
from cowork.factory.ask_records import Ask, RepositoryAddRequest
from cowork.factory.claude_trust import declines_repository
from cowork.factory.contract import REPOSITORY_ADD_TOOL
from cowork.factory.mcp_questions import QuestionRequest
from cowork.factory.models import FactoryWorktree
from cowork.factory.notifier import notifier_for
from cowork.factory.work_item_contracts import (
    CLOSED_WORK_ITEM_STATES, NO_CODE_AGENTS, PR_FIX, WRITERS, WorkItem, WorkItemRepository,
)
from cowork.factory.work_item_lock import work_item_lock
from cowork.factory.work_item_repositories import (
    UnknownRepositoryName, WorkItemProjectNotFound, WorkItemRepositoryError, resources_by_name, work_item_repository,
)
from cowork.factory.work_items import (
    WorkItemClosed, WorkItemNotFound, add_repository_in_transaction, get_work_item, get_work_item_in_transaction,
)
from cowork.factory.worktrees import AddedFolder, WorktreeRefused, checkout_problem
from cowork.factory.write_path import read_transaction, write_transaction, writer_lock

logger = logging.getLogger(__name__)

#: How long before the harness's tool timeout the call's ask closes unanswered. A late Allow once then still has this
#: long to fetch the base, make the branch and the folder, and answer before the harness gives up on the call.
FOLDER_ALLOWANCE_SECONDS = 60
#: The window's two answers to a repository ask. Only Allow once adds the repository.
RepositoryAddDecision = Literal["allow_once", "deny"]


class RepositoryAddRefusal(Exception):
    """A refusal the agent reads: a code, and after it the words that say what to do."""


class RepositoryAdded(BaseModel):
    """What the Allow once did: the repository the work item has now, as owner/name, and the caller's folder there."""

    repository: str
    folder: AddedFolder


@dataclass(frozen=True)
class _Target:
    """What the checks found for one call, before its ask opens."""

    item: WorkItem
    repository: WorkItemRepository
    request: RepositoryAddRequest


@dataclass(frozen=True)
class _Wait:
    ask_id: str
    hold: RepositoryAddHold
    expires_at: datetime


class RepositoryAddHold(AskHold):
    """The call's own wait: the window's decision, or None when the ask closed without one."""

    def __init__(self) -> None:
        self.answer: Future[RepositoryAddDecision | None] = Future()

    def deliver(self, *, answer: WindowAnswer) -> None:
        if self.answer.done() or not isinstance(answer, ReachesPeopleAnswer):
            raise HoldLost
        # ``validate_answer`` takes only Allow once or Deny on this ask, and anything else reads as Deny.
        self.answer.set_result("allow_once" if answer.decision == "allow_once" else "deny")

    def release(self) -> None:
        if not self.answer.done():
            self.answer.set_result(None)


def _session_folder(*, db_uri: str, session_id: str, resource_id: str) -> str | None:
    """The caller's own folder of one repository: its detached worktree, or the branch's folder it holds."""
    from cowork.factory.branch_worktrees import branch_leases

    with read_transaction(db_uri=db_uri) as session:
        held = next((entry.folder.path for entry in branch_leases(session=session, session_id=session_id)
                     if entry.folder.resource_id == resource_id and entry.folder.removed_at is None), None)
        if held is not None:
            return held
        return session.exec(select(FactoryWorktree.path).where(
            FactoryWorktree.session_id == session_id, FactoryWorktree.resource_id == resource_id,
            col(FactoryWorktree.removed_at).is_(None),
        )).first()


def _already_added(*, db_uri: str, session_id: str, repository: WorkItemRepository) -> RepositoryAddRefusal:
    folder = _session_folder(db_uri=db_uri, session_id=session_id, resource_id=repository.resource_id)
    if folder is not None:
        return RepositoryAddRefusal(
            f"already_added: {repository.repo} is already one of the work item's repositories, and your folder there"
            f" is {folder}. Work there by that absolute path."
        )
    return RepositoryAddRefusal(
        f"already_added: {repository.repo} is already one of the work item's repositories, but you have no folder"
        " there. work_item_get's repositories lists the work item's repositories; work in the folders you started with."
    )


def _writer_on_its_branch(*, db_uri: str, session_id: str, item: WorkItem) -> bool:
    """Whether a writer holds the work item's own branch's folders, as every writer but a Build part does."""
    from cowork.factory.branch_worktrees import branch_leases

    with read_transaction(db_uri=db_uri) as session:
        leases = branch_leases(session=session, session_id=session_id)
    return bool(leases) and all(entry.tree.branch == item.branch for entry in leases)


def _check(*, session_id: str, scope: SessionScope, item: WorkItem, repository: str, reason: str) -> _Target:
    """The repository the call names, once every check that needs no ask passes."""
    if item.state in CLOSED_WORK_ITEM_STATES:
        raise RepositoryAddRefusal("work_item_closed: the work item is closed, so it takes no repository.")
    with read_transaction(db_uri=scope.db_uri) as session:
        try:
            [resource] = resources_by_name(session=session, project_id=item.project_id, names=[repository])
        except UnknownRepositoryName as error:
            raise RepositoryAddRefusal(f"invalid_argument: {error}") from None
        except WorkItemProjectNotFound:
            raise RepositoryAddRefusal("not_your_work_item") from None
        declined = scope.harness == "claude_code" and declines_repository(
            session=session, project_id=item.project_id, resource_id=resource.id,
        )
    listed = next((repo for repo in item.repositories if repo.resource_id == resource.id), None)
    if listed is not None:
        raise _already_added(db_uri=scope.db_uri, session_id=session_id, repository=listed)
    added = _repository(resource=resource)
    if declined:
        raise RepositoryAddRefusal(
            f"claude_trust_declined: the person answered Don't trust for {added.repo} for this Project's Claude Code"
            " agents, so Cowork gives you no folder there. Ask the person to trust it with Trust on the Repositories"
            " card first, then call again."
        )
    if scope.flow_agent in WRITERS and item.work_kind == PR_FIX:
        raise RepositoryAddRefusal(
            "not_allowed: a Fix my PR work item's branch is its PR's head branch, which no other repository has."
            " Tell the person which repository the fix needs."
        )
    if scope.flow_agent in WRITERS and not _writer_on_its_branch(db_uri=scope.db_uri, session_id=session_id, item=item):
        raise RepositoryAddRefusal(
            "not_allowed: you hold no folder on the work item's own branch, as a Build part, which works only in its"
            " part's repositories. Tell the person which repository the part needs."
        )
    request = RepositoryAddRequest(resource_id=resource.id, name=resource.name, repo=added.repo, reason=reason)
    shown = prepare_opening(ask=_ask(ask_id="check", session_id=session_id, scope=scope, request=request,
                                     expires_at=datetime.now(UTC)))
    if "inbox" not in shown.answerable_in:
        raise RepositoryAddRefusal(
            "invalid_argument: the reason holds text that Cowork hides, such as a credential. Write it again in plain"
            " words."
        )
    return _Target(item=item, repository=added, request=request)


def _repository(*, resource: RepositoryResource) -> WorkItemRepository:
    """The work item's record of ``resource``, once it has what a folder needs: a remote, a default branch and a
    checkout on this computer."""
    try:
        repository = work_item_repository(resource=resource)
    except WorkItemRepositoryError as error:
        raise RepositoryAddRefusal(f"repository_unavailable: {error}. Tell the person to fix it in Project settings.") from None
    if (problem := checkout_problem(resource)) is not None:
        raise RepositoryAddRefusal(f"repository_unavailable: {problem}. Tell the person to clone it in Project settings.")
    return repository


def _ask(*, ask_id: str, session_id: str, scope: SessionScope, request: RepositoryAddRequest,
         expires_at: datetime) -> Ask:
    return Ask(
        ask_id=ask_id, kind="repository_add", session_id=session_id, work_item_id=scope.work_item_id,
        harness=scope.harness, summary=f"Add {request.repo} to this work item: {request.reason}",
        repository_add=request, answerable_in=["inbox"], expires_at=expires_at, expiry_effect="no_answer",
    )


def _make_branch(*, db_uri: str, item: WorkItem, repository: WorkItemRepository, ask_id: str) -> None:
    """Make the work item's branch in the added repository from its base, as Build's branch step does, in a run of its
    own, so nobody takes the repository off meanwhile (``branch_runs.branch_run``)."""
    from cowork.factory.branch_runs import branch_run
    from cowork.factory.branch_worktrees import branch_operation_lock
    from cowork.factory.work_item_branch import create_repository_branches

    assert item.branch is not None
    with (work_item_lock(item.id), branch_operation_lock(db_uri=db_uri, work_item_id=item.id),
          branch_run(work_item_id=item.id, ask_id=ask_id, repositories=[repository]) as report):
        # The MCP call carries no environment of desktop main's, so Git runs in the sidecar's own.
        create_repository_branches(db_uri=db_uri, item=item, branch=item.branch, repositories=[repository],
                                   environment=dict(os.environ), report=report)


def _add(*, session_id: str, scope: SessionScope, target: _Target, ask_id: str) -> RepositoryAdded:
    """Add the repository to the work item, make its branch there once the work item has one, and give the caller its
    folder. ``ask_id`` is the ask the person allowed."""
    db_uri = scope.db_uri
    with write_transaction(db_uri=db_uri) as session:
        item = get_work_item_in_transaction(session=session, owner_user_id=scope.user_id, work_item_id=target.item.id)
        # Another call or the person may have added it while the ask waited.
        if all(repo.resource_id != target.repository.resource_id for repo in item.repositories):
            item = add_repository_in_transaction(session=session, owner_user_id=scope.user_id,
                                                 work_item_id=target.item.id, repository=target.repository)
    notifier_for(db_uri=db_uri).publish()
    from cowork.factory.library import publish_auto_log

    publish_auto_log(db_uri=db_uri, owner_user_id=scope.user_id, work_item_id=item.id)
    repository = next(repo for repo in item.repositories if repo.resource_id == target.repository.resource_id)
    writer = scope.flow_agent not in NO_CODE_AGENTS
    if item.branch is not None and repository.branch_created_at is None and item.work_kind != PR_FIX and (
        writer or any(repo.branch_created_at for repo in item.repositories)
    ):
        try:
            _make_branch(db_uri=db_uri, item=item, repository=repository, ask_id=ask_id)
        except Exception:
            if writer:
                raise
            # Only a later writer needs the branch there, and its own start makes or refuses it.
            logger.warning("Could not make the work item's branch in an added repository",
                           extra={"work_item_id": item.id, "resource_id": repository.resource_id}, exc_info=True)
    if writer:
        from cowork.factory.branch_worktrees import add_branch_folder

        folder = add_branch_folder(db_uri=db_uri, owner=scope.user_id, session_id=session_id, work_item_id=item.id,
                                   resource_id=repository.resource_id)
    else:
        from cowork.factory.worktrees import add_reader_worktree

        folder = add_reader_worktree(db_uri=db_uri, owner_user_id=scope.user_id, session_id=session_id,
                                     work_item_id=item.id, resource_id=repository.resource_id)
    return RepositoryAdded(repository=repository.repo, folder=folder)


def _folder_refusal(*, repo: str, words: str) -> RepositoryAddRefusal:
    """The refusal of an Allow once whose folder failed after the repository joined the work item. ``words`` say why,
    with any credential removed."""
    shown = sanitize(words)
    return RepositoryAddRefusal(
        f"folder_failed: the person allowed it, and {repo} is one of the work item's repositories now, but Cowork"
        f" couldn't make your folder there: {shown if isinstance(shown, str) and shown.strip() else 'Git failed'}."
        " Tell the person; the next agent's start makes its folders there."
    )


class RepositoryAddCalls:
    """The broker's writer lock orders a call's admission, the window's answer and a cancel."""

    def __init__(self, *, db_uri: str) -> None:
        self.db_uri = db_uri
        self.broker = get_ask_broker(db_uri=db_uri)
        #: The ask each waiting call holds, by its request's identity, and whether a Codex engine's call holds it.
        self._live: dict[str, tuple[str, bool]] = {}
        #: The calls whose checks run before any ask opens: True once a cancel reached the call.
        self._checking: dict[str, bool] = {}
        #: The cancels that reached the listener before their call, each kept 30 seconds.
        self._cancelled: OrderedDict[str, float] = OrderedDict()

    def cancel(self, *, call_id: str, disconnected: bool) -> None:
        """The MCP client's cancel of the call, or the bridge's exit when ``disconnected``."""
        with writer_lock(db_uri=self.db_uri):
            held = self._live.get(call_id)
            if held is not None:
                ask_id, engine = held
                self.broker.withdraw(ask_id=ask_id, reason=call_cancel_reason(engine=engine, disconnected=disconnected))
                return
            if call_id in self._checking:
                self._checking[call_id] = True
                return
            now = time.monotonic()
            while self._cancelled and (len(self._cancelled) >= 1024 or next(iter(self._cancelled.values())) <= now):
                self._cancelled.popitem(last=False)
            self._cancelled[call_id] = now + 30
            self._cancelled.move_to_end(call_id)

    def _begin(self, *, call_id: str) -> None:
        with writer_lock(db_uri=self.db_uri):
            cancelled_until = self._cancelled.pop(call_id, None)
            self._checking[call_id] = cancelled_until is not None and cancelled_until > time.monotonic()

    def _end(self, *, call_id: str) -> None:
        with writer_lock(db_uri=self.db_uri):
            self._checking.pop(call_id, None)

    def _admit(self, *, session_id: str, scope: SessionScope, request: QuestionRequest, target: _Target,
               call_id: str) -> _Wait:
        with writer_lock(db_uri=self.db_uri):
            if self._checking.pop(call_id, False):
                raise RepositoryAddRefusal("no_answer")
            now = datetime.now(UTC)
            expires_at = request.deadline(now=now, scope=scope) - timedelta(seconds=FOLDER_ALLOWANCE_SECONDS)
            if expires_at <= now:
                raise RepositoryAddRefusal("no_answer")
            hold = RepositoryAddHold()
            ask_id = f"mcp-repository-add-{call_id.removeprefix('mcp-question-')}"
            admitted = self.broker.open(
                ask=_ask(ask_id=ask_id, session_id=session_id, scope=scope, request=target.request,
                         expires_at=expires_at),
                user_id=scope.user_id, project_id=scope.project_id, source="mcp", launch_seq=scope.launch_seq,
                hold=hold, tool_name=REPOSITORY_ADD_TOOL,
            )
            if admitted is None:
                raise RepositoryAddRefusal("unknown_session")
            self._live[call_id] = (ask_id, scope.harness == "codex_engine")
            return _Wait(ask_id=ask_id, hold=hold, expires_at=expires_at)

    async def _answer(self, *, wait: _Wait, call_id: str) -> RepositoryAddDecision | None:
        result = asyncio.wrap_future(wait.hold.answer)
        remaining = max(0.0, (wait.expires_at - datetime.now(UTC)).total_seconds())
        try:
            try:
                decision = await asyncio.wait_for(asyncio.shield(result), timeout=remaining)
            except TimeoutError:
                # The writer lock picks the winner when the window reserved an answer just as the timer fired.
                await asyncio.to_thread(self.broker.settle_deadlines, ask_ids=[wait.ask_id], now=wait.expires_at)
                decision = await result
            if decision is None:
                return None
            # A cancel, a relaunch or the agent's end can withdraw the ask after the answer reached this wait and
            # before the record keeps it. The call acts only on the answer the record keeps.
            kept = await asyncio.to_thread(self.broker.confirm, ask_id=wait.ask_id)
            if kept.state != "answered" or kept.decision != decision:
                return None
            return decision
        finally:
            if self._live.get(call_id, (None,))[0] == wait.ask_id:
                self._live.pop(call_id, None)

    async def add(self, *, session_id: str, scope: SessionScope, request: QuestionRequest, item: WorkItem,
                  repository: str, reason: str) -> RepositoryAdded:
        call_id = request.ask_id(scope=scope, session_id=session_id)
        try:
            await asyncio.to_thread(self._begin, call_id=call_id)
            target = await asyncio.to_thread(
                _check, session_id=session_id, scope=scope, item=item, repository=repository, reason=reason,
            )
            wait = await asyncio.to_thread(
                self._admit, session_id=session_id, scope=scope, request=request, target=target, call_id=call_id,
            )
        finally:
            await asyncio.to_thread(self._end, call_id=call_id)
        decision = await self._answer(wait=wait, call_id=call_id)
        if decision is None:
            raise RepositoryAddRefusal(
                "no_answer: nobody answered in time, so the work item's repositories stay as they were."
            )
        if decision != "allow_once":
            raise RepositoryAddRefusal(
                "ask_denied: the person denied it, so the work item's repositories stay as they were. Don't ask for"
                " this repository again unless the person asks for it."
            )
        from cowork.factory.branch_worktrees import WorktreeHeld
        from cowork.factory.work_item_branch import BranchBlocked, GitFailed

        try:
            return await asyncio.to_thread(_add, session_id=session_id, scope=scope, target=target,
                                           ask_id=wait.ask_id)
        except (WorkItemClosed, WorkItemNotFound):
            raise RepositoryAddRefusal("work_item_closed: the work item closed while the ask waited.") from None
        except (WorktreeRefused, WorktreeHeld, GitFailed, BranchBlocked, WorkspaceError, OSError) as error:
            raise _folder_refusal(repo=target.repository.repo, words=str(error)) from None
        except Exception:
            logger.exception("A repository_add's Allow once failed after the ask",
                             extra={"session_id": session_id, "ask_id": wait.ask_id})
            raise _folder_refusal(repo=target.repository.repo, words="Cowork hit an unexpected error") from None


_stores: dict[str, RepositoryAddCalls] = {}
_stores_lock = Lock()


def repository_add_calls(*, db_uri: str) -> RepositoryAddCalls:
    with _stores_lock:
        if db_uri not in _stores:
            _stores[db_uri] = RepositoryAddCalls(db_uri=db_uri)
        return _stores[db_uri]
